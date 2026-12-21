import os
import re
import uuid
import shutil
import streamlit as st
from urllib.parse import quote_plus
from graph.workflow import build_graph
from mcp_servers.travel_mcp import get_restaurants
from graph.nodes import get_llm, extract_text
from mcp_servers.workspace_mcp import save_trip_to_excel, send_trip_email

st.set_page_config(page_title="AI Travel Planner Agent", page_icon="✈️", layout="wide")
st.title("✈️ Multi-Agent Travel Planning Assistant")
st.caption("Powered by LangChain, LangGraph (HITL), RAG (ChromaDB), MCP & Gemini")

HOTEL_IMAGES = [
    "https://images.unsplash.com/photo-1566073771259-6a8506099945?w=500",
    "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?w=500",
    "https://images.unsplash.com/photo-1542314831-068cd1dbfeeb?w=500",
    "https://images.unsplash.com/photo-1520250497591-112f2f40a3f4?w=500",
]

RESTAURANT_IMAGES = [
    "https://images.unsplash.com/photo-1555396273-367ea4eb4db5?w=500",
    "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?w=500",
    "https://images.unsplash.com/photo-1552566626-52f8b828add9?w=500",
    "https://images.unsplash.com/photo-1414235077428-338989a2e8c0?w=500",
]


def clean_url(url: str) -> str:
    """Unwrap any accidental Markdown [text](url) link into a plain URL string."""
    if not url:
        return ""
    match = re.search(r"\((https?://[^)]+)\)", str(url))
    return match.group(1).strip() if match else str(url).strip()


def cached_restaurants(city: str):
    """Cache only non-empty restaurant results in session_state."""
    key = f"rest_cache_{city.strip().lower()}"
    if key in st.session_state and st.session_state[key]:
        return st.session_state[key]
    data = get_restaurants(city)
    if data:
        st.session_state[key] = data
    return data


def generate_custom_itinerary(origin, destination, days, nights, transport_summary, hotel_summary, food_budget, total_cost, attractions):
    """Generate a tailored day-wise itinerary based on the user's selected choices."""
    llm = get_llm()
    prompt = f"""
    Create a practical, well-structured {days}-day ({nights}-night) travel itinerary for a trip from {origin} to {destination}.
    Base the plan strictly on the user's selected choices:
    - Transport: {transport_summary}
    - Hotel: {hotel_summary}
    - Local Food & Sightseeing Budget: ₹{food_budget}
    - Total Trip Cost: ₹{total_cost}
    - Key Attractions to cover: {attractions}

    Format each day cleanly with:
    ### Day X: [Theme]
    - **Morning:** ...
    - **Afternoon:** ...
    - **Evening:** ...
    - **Tip / Estimated local spend:** ...
    """
    return extract_text(llm.invoke(prompt).content)


# Initialize session state
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "plan_ready" not in st.session_state:
    st.session_state.plan_ready = False
if "completed" not in st.session_state:
    st.session_state.completed = False

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Trip Settings")
    user_email = st.text_input("Your Email (for approved plan)", value="arunaramu2003@gmail.com")

    st.divider()
    st.subheader("📄 Upload Policy PDF / TXT")
    uploaded_file = st.file_uploader("Add refund/cancellation policy", type=["pdf", "txt"])
    if uploaded_file is not None:
        os.makedirs("data/policies", exist_ok=True)
        save_path = os.path.join("data/policies", uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        if os.path.exists("chroma_db"):
            shutil.rmtree("chroma_db")
        st.success(f"Uploaded: {uploaded_file.name}")

    st.divider()
    if st.button("🔄 Start New Trip"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.plan_ready = False
        st.session_state.completed = False
        st.rerun()

# ---------------- Main Input ----------------
user_query = st.text_input(
    "Describe your trip:",
    value="Plan a 4-day trip from Hyderabad to Araku under 25000"
)

if st.button("🔍 Plan My Trip", type="primary"):
    st.session_state.thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    st.session_state.completed = False

    initial_state = {
        "user_query": user_query,
        "user_email": user_email,
        "retry_count": 0,
        "user_approved": False,
        "selected_hotel": "",
    }
    with st.spinner("Researching flights, trains, hotels, restaurants & policies..."):
        st.session_state.graph.invoke(initial_state, config=config)

    st.session_state.plan_ready = True
    st.rerun()

# ---------------- Structured Results View ----------------
if st.session_state.plan_ready:
    snapshot = st.session_state.graph.get_state(config)
    state = snapshot.values
    c = state.get("constraints", {})
    days = max(1, int(c.get("days", 4)))
    nights = max(1, days - 1)
    user_budget = float(c.get("budget", 25000))
    destination = c.get("destination", "Araku")

    st.caption(f"Showing results for: **{destination}**")

    transports = state.get("transport_options", [])
    hotels = state.get("hotel_options", [])
    restaurants = cached_restaurants(destination)

    # 1. Flights & Trains Available
    st.header("1. ✈️ Available Flights & 🚆 Trains")
    if transports:
        flights = [t for t in transports if str(t.get("type", "")).lower() == "flight"]
        trains = [t for t in transports if str(t.get("type", "")).lower() == "train"]

        col_f, col_t = st.columns(2)
        with col_f:
            st.subheader("Flights")
            if flights:
                for f in flights:
                    provider = f.get("provider", f.get("name", f.get("operator", "Flight")))
                    price = f.get("price", 0)
                    duration = f.get("duration", "N/A")
                    tier = f.get("cancellation_tier", "Standard")
                    st.markdown(f"- **{provider}** — **₹{price}** ({duration}, {tier})")
            else:
                st.info("No flights found for this route.")
        with col_t:
            st.subheader("Trains")
            if trains:
                for t in trains:
                    provider = t.get("provider", t.get("name", t.get("operator", "Train")))
                    price = t.get("price", 0)
                    duration = t.get("duration", "N/A")
                    tier = t.get("cancellation_tier", "Standard")
                    st.markdown(f"- **{provider}** — **₹{price}** ({duration}, {tier})")
            else:
                st.info("No trains found for this route.")

        st.subheader("🚆 Train Details & Schedules")
        for t in trains:
            provider = t.get("provider", t.get("name", t.get("operator", "Train")))
            price = t.get("price", 0)
            duration = t.get("duration", "N/A")
            details = t.get("details", "Standard rail route")
            tier = t.get("cancellation_tier", "Standard")
            st.info(
                f"**{provider}** | Price: **₹{price}** | Duration: {duration}\n\n"
                f"Route Details: {details} | Cancellation: **{tier}**"
            )
    else:
        st.warning("No transport options found.")

    st.divider()

    # 2. Hotels & Restaurants Cards
    st.header(f"2. 🏨 Hotel & Stay Options ({nights} Nights)")
    if hotels:
        for i, h in enumerate(hotels):
            h_name = h.get("name", "Hotel")
            h_price = h.get("price_per_night", 0) or 0
            total_h = h_price * nights
            col_img, col_info = st.columns([1, 3])
            with col_img:
                img_url = HOTEL_IMAGES[i % len(HOTEL_IMAGES)]
                st.image(img_url, width="stretch")
            with col_info:
                st.subheader(h_name)
                st.caption(f"⭐ {h.get('rating') or 'N/A'} | 📍 {h.get('area', destination)} | Source: {h.get('source', 'Verified DB')}")
                if h_price > 0:
                    st.markdown(f"- **Price:** :green[**₹{h_price}/night (₹{total_h} total for {nights} nights)**]")
                else:
                    st.markdown("- **Price:** *Price unavailable (check Maps link below for live rates)*")
                hl = h.get("highlights", "Comfortable stay near key attractions.")
                hl_text = ", ".join(hl) if isinstance(hl, list) else str(hl)
                st.markdown(f"- **Highlights:** {hl_text}")
                q_hotel = quote_plus(f"{h_name} {destination} hotel")
                g_link = f"https://www.google.com/maps/search/?api=1&query={q_hotel}"
                st.markdown(f"- **Link:** [View {h_name} on Maps]({g_link})")
    else:
        st.warning(f"No live hotels returned from OpenStreetMap for **{destination}** (server busy or city name misspelled).")
        q_fallback = quote_plus(f"hotels in {destination}")
        st.markdown(f"[🔍 Search Hotels in {destination} on Google Maps](https://www.google.com/maps/search/?api=1&query={q_fallback})")

    st.subheader("🍽️ Recommended Restaurants")
    if restaurants:
        for i, r in enumerate(restaurants):
            col_img, col_info = st.columns([1, 3])
            with col_img:
                r_img_url = RESTAURANT_IMAGES[i % len(RESTAURANT_IMAGES)]
                st.image(r_img_url, width="stretch")
            with col_info:
                r_name = r.get("name", "Local Restaurant")
                r_rating = r.get("rating") or "N/A"
                r_cost = r.get("avg_cost_for_two") or r.get("cost_for_two")
                cost_str = f"₹{r_cost}" if r_cost else "N/A"
                st.subheader(r_name)
                st.caption(f"⭐ {r_rating} | Avg Cost for 2: **{cost_str}** | Source: {r.get('source', 'Verified DB')}")
                hl = r.get("highlights", "Popular local dining spot.")
                hl_text = ", ".join(hl) if isinstance(hl, list) else str(hl)
                st.markdown(f"- **Highlights:** {hl_text}")
                q_rest = quote_plus(f"{r_name} {destination} restaurant")
                g_link = f"https://www.google.com/maps/search/?api=1&query={q_rest}"
                st.markdown(f"- **Link:** [View {r_name} on Maps]({g_link})")
    else:
        st.warning(f"No live restaurants returned from OpenStreetMap for **{destination}** (server busy or city name misspelled).")
        q_fallback = quote_plus(f"restaurants in {destination}")
        st.markdown(f"[🔍 Search Restaurants in {destination} on Google Maps](https://www.google.com/maps/search/?api=1&query={q_fallback})")

    st.divider()

    # 3. Budget Summary of Different Combinations
    st.header("3. 💰 Budget Summary — All Combinations")
    local_est = min(days * 800, int(user_budget * 0.25))
    combos = []
    for t in transports:
        t_provider = t.get("provider", t.get("name", t.get("operator", "Transport")))
        t_type = t.get("type", "Train")
        t_price = t.get("price", 0)
        for h in hotels:
            h_name = h.get("name", "Hotel")
            h_total = (h.get("price_per_night", 0) or 0) * nights
            grand_total = t_price + h_total + local_est
            combos.append({
                "Transport": f"{t_provider} ({t_type})",
                "Hotel": h_name,
                "Transport (₹)": t_price,
                "Hotel Total (₹)": h_total,
                "Food/Local (₹)": local_est,
                "Grand Total (₹)": grand_total,
                "Within Budget": "✅ Yes" if grand_total <= user_budget else "❌ Over Budget",
            })
    if combos:
        under_budget = [row for row in combos if row["Within Budget"] == "✅ Yes"]
        if under_budget:
            st.success(f"Found {len(under_budget)} combination(s) under ₹{int(user_budget)}!")
            st.dataframe(sorted(under_budget, key=lambda x: x["Grand Total (₹)"]), width="stretch")
        else:
            st.warning(f"No combination fits under ₹{int(user_budget)}. Showing cheapest options:")
            st.dataframe(sorted(combos, key=lambda x: x["Grand Total (₹)"]), width="stretch")
    else:
        st.info("Add a hotel or wait for OpenStreetMap to return stays to compare budget combinations.")

    st.divider()

    # 4. Refund & Cancellation Terms
    st.header("4. 📜 Refund & Cancellation Terms (RAG)")
    st.info(state.get("policy_notes", "No policy notes available."))

    st.divider()

    # 5. User Selection Boxes & Confirm Booking
    st.header("5. ✅ Customize & Confirm Your Booking")
    t_labels = [
        f"{t.get('provider', t.get('name', 'Transport'))} ({t.get('type', 'Train')}) — ₹{t.get('price', 0)}"
        for t in transports
    ] or ["N/A — ₹0"]
    h_labels = [
        f"{h.get('name', 'Hotel')} — ₹{(h.get('price_per_night', 0) or 0) * nights} ({nights} nights)"
        for h in hotels
    ] or ["N/A — ₹0"]

    s1, s2, s3 = st.columns(3)
    with s1:
        sel_t_label = st.selectbox("Select Transport", t_labels)
    with s2:
        sel_h_label = st.selectbox("Select Hotel", h_labels)
    with s3:
        food_budget = st.number_input("Local Food & Sightseeing Allocation (₹)", min_value=0, value=int(local_est), step=500)

    sel_t_obj = next(
        (t for t in transports if f"{t.get('provider', t.get('name', 'Transport'))} ({t.get('type', 'Train')}) — ₹{t.get('price', 0)}" == sel_t_label),
        {"provider": "N/A", "type": "", "price": 0, "cancellation_tier": "Standard"}
    )
    sel_h_obj = next(
        (h for h in hotels if f"{h.get('name', 'Hotel')} — ₹{(h.get('price_per_night', 0) or 0) * nights} ({nights} nights)" == sel_h_label),
        {"name": "N/A", "price_per_night": 0, "cancellation_tier": "Standard"}
    )

    selected_total = sel_t_obj.get("price", 0) + ((sel_h_obj.get("price_per_night", 0) or 0) * nights) + food_budget
    st.metric("Your Selected Total Cost", f"₹{selected_total}", delta=f"Remaining from ₹{int(user_budget)}: ₹{int(user_budget - selected_total)}")

    st.divider()

    # 6. Places to Visit & Day-Wise Itinerary
    st.header("6. 🗺️ Places to Visit & Day-Wise Itinerary")

    attractions = state.get("attractions", [])
    if attractions:
        with st.expander("📍 Top Places to Visit", expanded=True):
            for a in attractions:
                a_name = a.get("name", "Attraction")
                a_cat = a.get("category", "Sightseeing")
                a_fee = a.get("entry_fee", 0)
                a_hours = a.get("hours", "Check locally")
                st.markdown(f"- **{a_name}** ({a_cat}) — Entry: **₹{a_fee}** | Hours: {a_hours}")

    transport_summary = f"{sel_t_obj.get('provider', 'N/A')} ({sel_t_obj.get('type', '')}) — ₹{sel_t_obj.get('price', 0)}"
    hotel_summary = f"{sel_h_obj.get('name', 'N/A')} — ₹{(sel_h_obj.get('price_per_night', 0) or 0) * nights} ({nights} nights)"

    plan_key = f"custom_plan_{st.session_state.thread_id}"
    if st.button("🗓️ Generate Day-Wise Plan for My Selection"):
        with st.spinner("Creating your personalized day-wise itinerary..."):
            st.session_state[plan_key] = generate_custom_itinerary(
                origin=c.get("origin", ""),
                destination=destination,
                days=days,
                nights=nights,
                transport_summary=transport_summary,
                hotel_summary=hotel_summary,
                food_budget=food_budget,
                total_cost=selected_total,
                attractions=attractions,
            )

    displayed_itinerary = st.session_state.get(plan_key) or state.get("itinerary", "")
    if displayed_itinerary:
        st.markdown(displayed_itinerary)
    else:
        st.info("Click the button above to generate a day-wise plan for your selected transport and hotel.")

    st.divider()

    if st.button("✅ Confirm Booking, Save to Excel & Email Selected Summary", type="primary"):
        policy_summary = f"Transport Tier: {sel_t_obj.get('cancellation_tier', 'Standard')} | Hotel Tier: {sel_h_obj.get('cancellation_tier', 'Standard')}"

        excel_path = save_trip_to_excel(
            origin=c.get("origin", ""),
            destination=destination,
            selected_hotel=hotel_summary,
            transport_summary=transport_summary,
            total_cost=selected_total,
            policy_notes=policy_summary,
            itinerary_summary=displayed_itinerary[:500]
        )

        email_body = f"""Hello,

Your selected booking summary is confirmed and saved to Excel!

Trip: {c.get('origin')} -> {destination} ({days} days / {nights} nights)
Selected Transport: {transport_summary}
Selected Hotel: {hotel_summary}
Local Food & Sightseeing Budget: ₹{food_budget}
Total Cost: ₹{selected_total}

--- Day-Wise Itinerary ---
{displayed_itinerary}

--- Cancellation & Refund Terms ---
{policy_summary}

{state.get('policy_notes', '')}

The Excel record is attached.
"""
        email_status = send_trip_email(
            to_email=user_email,
            subject=f"Booking Confirmed: {c.get('origin')} to {destination} (₹{selected_total})",
            body=email_body,
            attachment_path=excel_path
        )
        st.success(f"🎉 **Booking Confirmed!** Saved to `{excel_path}`")
        st.info(f"📧 **Email Status:** {email_status}")