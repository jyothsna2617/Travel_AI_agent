from typing import TypedDict, List, Dict, Any

class TripState(TypedDict):
    user_query: str
    user_email: str
    constraints: Dict[str, Any]          # origin, destination, days, budget
    transport_options: List[Dict]        # from travel_mcp
    hotel_options: List[Dict]            # from travel_mcp
    attractions: List[Dict]              # from travel_mcp
    policy_notes: str                    # from RAG policy_retriever
    budget_breakdown: Dict[str, float]   # transport, hotel, local, total
    itinerary: str                       # generated day-wise plan
    retry_count: int                     # loop guard if over budget
    selected_hotel: str                  # chosen by user during approval
    user_approved: bool                  # HITL approval flag
    excel_path: str                      # returned by workspace_mcp
    email_status: str                    # returned by workspace_mcp