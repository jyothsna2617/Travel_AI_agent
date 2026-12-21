import sqlite3
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from graph.state import TripState
from graph.nodes import (
    supervisor_node,
    transport_node,
    stay_attractions_node,
    policy_rag_node,
    budget_itinerary_node,
    export_and_email_node,
)

def budget_router(state: TripState) -> str:
    """Loop back to supervisor if over budget (max 2 retries), else pause for approval."""
    breakdown = state.get("budget_breakdown", {})
    total = breakdown.get("total", 0)
    user_budget = breakdown.get("user_budget", float("inf"))
    retries = state.get("retry_count", 0)

    if total > user_budget and retries < 2:
        return "retry_cheaper"
    return "ready_for_approval"

def build_graph():
    builder = StateGraph(TripState)

    # Register nodes
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("transport", transport_node)
    builder.add_node("stay_attractions", stay_attractions_node)
    builder.add_node("policy_rag", policy_rag_node)
    builder.add_node("budget_itinerary", budget_itinerary_node)
    builder.add_node("export_and_email", export_and_email_node)

    # Connect flow
    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", "transport")
    builder.add_edge("transport", "stay_attractions")
    builder.add_edge("stay_attractions", "policy_rag")
    builder.add_edge("policy_rag", "budget_itinerary")

    # Conditional loop for budget check
    builder.add_conditional_edges(
        "budget_itinerary",
        budget_router,
        {
            "retry_cheaper": "supervisor",
            "ready_for_approval": "export_and_email",
        },
    )

    builder.add_edge("export_and_email", END)

    # Persistent SQLite checkpointer for HITL pause/resume
    conn = sqlite3.connect("travel_state.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    # Hard stop right before saving to Excel & emailing
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["export_and_email"],
    )

if __name__ == "__main__":
    app = build_graph()
    config = {"configurable": {"thread_id": "test-trip-1"}}

    initial_state = {
        "user_query": "Plan a 4-day trip from Hyderabad to Goa under 25000",
        "user_email": "test@example.com",
        "retry_count": 0,
        "user_approved": False,
        "selected_hotel": "",
    }

    # Run until the HITL interrupt
    result = app.invoke(initial_state, config=config)
    snapshot = app.get_state(config)

    print("=== PAUSED AT NEXT NODE:", snapshot.next, "===")
    print("Budget Breakdown:", result.get("budget_breakdown"))
    print("Hotels Found:", [h["name"] for h in result.get("hotel_options", [])])
    print("\nItinerary Preview:\n", result.get("itinerary", "")[:300], "...")