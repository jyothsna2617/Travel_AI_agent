import os
import re
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from graph.state import TripState
from rag.policy_retriever import query_policies
from mcp_servers.travel_mcp import search_transport, search_hotels, get_attractions
from mcp_servers.workspace_mcp import save_trip_to_excel, send_trip_email

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )


def extract_text(content) -> str:
    """Safely convert Gemini str or list-of-blocks response content to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def _to_number(value, default: float = 0.0) -> float:
    """Safely convert strings like '₹1,500' or 1500 into a float."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.]", "", value.replace(",", ""))
        try:
            return float(cleaned) if cleaned else default
        except ValueError:
            return default
    return default


def supervisor_node(state: TripState) -> dict:
    """Extracts structured constraints from the user's natural language query."""
    llm = get_llm()
    prompt = f"""
    Extract travel constraints from this request and return ONLY valid JSON with keys:
    origin (string, standard English spelling, default "Hyderabad"),
    destination (string, standard English spelling — fix typos like "Shiridi" to "Shirdi" or "Kakinda" to "Kakinada", default "Goa"),
    days (integer, default 4),
    budget (number in INR, default 25000).

    User request: "{state['user_query']}"
    """
    response = extract_text(llm.invoke(prompt).content)
    if response.startswith("```"):
        response = response.strip("`").replace("json", "", 1).strip()

    try:
        constraints = json.loads(response)
    except Exception:
        constraints = {"origin": "Hyderabad", "destination": "Goa", "days": 4, "budget": 25000}

    # Ensure days and budget are always numeric
    constraints["days"] = max(1, int(_to_number(constraints.get("days", 4), 4)))
    constraints["budget"] = _to_number(constraints.get("budget", 25000), 25000.0)

    return {"constraints": constraints}


def transport_node(state: TripState) -> dict:
    """Fetches transport options via travel_mcp."""
    c = state["constraints"]
    budget = _to_number(c.get("budget", 25000), 25000.0)
    max_price = budget * (0.4 if state.get("retry_count", 0) == 0 else 0.2)
    options = search_transport(c["origin"], c["destination"], max_price=max_price)
    if not options:
        options = search_transport(c["origin"], c["destination"], max_price=50000)
    return {"transport_options": options}


def stay_attractions_node(state: TripState) -> dict:
    """Fetches hotels and tourist attractions via travel_mcp."""
    c = state["constraints"]
    days = max(1, int(_to_number(c.get("days", 4), 4)))
    nights = max(1, days - 1)
    budget = _to_number(c.get("budget", 25000), 25000.0)
    max_per_night = (budget * 0.5) / nights
    if state.get("retry_count", 0) > 0:
        max_per_night = min(max_per_night, 2500)

    hotels = search_hotels(c["destination"], max_price_per_night=max_per_night)
    if not hotels:
        hotels = search_hotels(c["destination"], max_price_per_night=20000)

    attractions = get_attractions(c["destination"])
    return {"hotel_options": hotels, "attractions": attractions}


def policy_rag_node(state: TripState) -> dict:
    """Retrieves relevant cancellation and refund rules from RAG."""
    tiers = set()
    for t in state.get("transport_options", []):
        tiers.add(t.get("cancellation_tier", "Standard"))
    for h in state.get("hotel_options", []):
        tiers.add(h.get("cancellation_tier", "Standard"))

    query = f"What are the cancellation and refund policies for {', '.join(tiers)} bookings?"
    notes = query_policies(query, k=3)
    return {"policy_notes": notes}


def budget_itinerary_node(state: TripState) -> dict:
    """Calculates total trip budget and generates a day-wise itinerary."""
    c = state["constraints"]
    days = max(1, int(_to_number(c.get("days", 4), 4)))
    nights = max(1, days - 1)
    user_budget = _to_number(c.get("budget", 25000), 25000.0)

    best_transport = state["transport_options"][0] if state.get("transport_options") else {"price": 0, "provider": "N/A", "type": "N/A"}
    chosen_hotel = state["hotel_options"][0] if state.get("hotel_options") else {"price_per_night": 0, "name": "N/A"}

    transport_cost = int(_to_number(best_transport.get("price", 0)))
    hotel_per_night = int(_to_number(chosen_hotel.get("price_per_night", 0)))
    hotel_cost = hotel_per_night * nights
    local_cost = min(days * 800, int(user_budget * 0.25))
    total_cost = transport_cost + hotel_cost + local_cost

    budget_breakdown = {
        "transport": transport_cost,
        "hotel": hotel_cost,
        "local_estimate": local_cost,
        "total": total_cost,
        "user_budget": user_budget
    }

    llm = get_llm()
    prompt = f"""
    Create a clear, concise {days}-day travel itinerary for {c['destination']} starting from {c['origin']}.
    Use these options:
- Transport: {best_transport.get('provider')} {best_transport.get('type')} (₹{transport_cost})
- Hotel: {chosen_hotel.get('name')} (₹{hotel_per_night}/night for {nights} nights)
- Attractions available: {state.get('attractions', [])}
- Total Estimated Cost: ₹{total_cost} (Budget: ₹{int(user_budget)})

    Format it cleanly by Day 1, Day 2, etc.
    """
    itinerary = extract_text(llm.invoke(prompt).content)

    retry_count = state.get("retry_count", 0)
    if total_cost > user_budget:
        retry_count += 1

    return {
        "budget_breakdown": budget_breakdown,
        "itinerary": itinerary,
        "retry_count": retry_count
    }


def export_and_email_node(state: TripState) -> dict:
    """Runs ONLY after explicit user approval: saves to Excel and sends confirmation email."""
    if not state.get("user_approved"):
        return {
            "excel_path": "",
            "email_status": "Cancelled by user. Nothing saved or emailed."
        }

    c = state["constraints"]
    selected_hotel = state.get("selected_hotel") or (
        state["hotel_options"][0]["name"] if state.get("hotel_options") else "N/A"
    )
    transport = state["transport_options"][0] if state.get("transport_options") else {}
    t_price = int(_to_number(transport.get("price", 0)))
    transport_summary = f"{transport.get('provider', 'N/A')} {transport.get('type', '')} (₹{t_price})"
    total_cost = _to_number(state.get("budget_breakdown", {}).get("total", 0))

    excel_path = save_trip_to_excel(
        origin=c.get("origin", ""),
        destination=c.get("destination", ""),
        selected_hotel=selected_hotel,
        transport_summary=transport_summary,
        total_cost=total_cost,
        policy_notes=state.get("policy_notes", "")[:300],
        itinerary_summary=state.get("itinerary", "")[:500]
    )

    email_body = f"""Hello,

Your approved travel plan is saved!

Trip: {c.get('origin')} -> {c.get('destination')} ({c.get('days')} days)
Selected Hotel: {selected_hotel}
Transport: {transport_summary}
Estimated Total Cost: ₹{int(total_cost)}

--- Itinerary ---
{state.get('itinerary', '')}

--- Cancellation & Refund Policy Notes ---
{state.get('policy_notes', '')}

The Excel summary is attached to this email.
"""
    email_status = send_trip_email(
        to_email=state.get("user_email", ""),
        subject=f"Your Approved Travel Plan: {c.get('origin')} to {c.get('destination')}",
        body=email_body,
        attachment_path=excel_path
    )

    return {"excel_path": excel_path, "email_status": email_status}