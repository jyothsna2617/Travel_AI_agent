import os
import smtplib
from datetime import datetime
from email.message import EmailMessage
from dotenv import load_dotenv
from openpyxl import Workbook, load_workbook
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("WorkspaceActionServer")

load_dotenv()



EXPORTS_DIR = "exports"
EXCEL_FILE = os.path.join(EXPORTS_DIR, "saved_trips.xlsx")

@mcp.tool()
def save_trip_to_excel(
    origin: str,
    destination: str,
    selected_hotel: str,
    transport_summary: str,
    total_cost: float,
    policy_notes: str,
    itinerary_summary: str
) -> str:
    """Save approved trip details into exports/saved_trips.xlsx and return the file path."""
    os.makedirs(EXPORTS_DIR, exist_ok=True)

    if os.path.exists(EXCEL_FILE):
        wb = load_workbook(EXCEL_FILE)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Saved Trips"
        ws.append([
            "Saved At",
            "Origin",
            "Destination",
            "Selected Hotel",
            "Transport",
            "Total Cost (INR)",
            "Policy Notes",
            "Itinerary Summary"
        ])

    ws.append([
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        origin,
        destination,
        selected_hotel,
        transport_summary,
        total_cost,
        policy_notes,
        itinerary_summary
    ])

    wb.save(EXCEL_FILE)
    return EXCEL_FILE

@mcp.tool()
def send_trip_email(
    to_email: str,
    subject: str,
    body: str,
    attachment_path: str = ""
) -> str:
    """Send a trip confirmation email to the user with the Excel file attached."""
    sender_email = os.getenv("SENDER_EMAIL")
    app_password = os.getenv("GMAIL_APP_PASSWORD")

    if not sender_email or not app_password:
        return "Email skipped: SENDER_EMAIL or GMAIL_APP_PASSWORD not set in .env"

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = to_email
    msg.set_content(body)

    if attachment_path and os.path.exists(attachment_path):
        with open(attachment_path, "rb") as f:
            file_data = f.read()
        msg.add_attachment(
            file_data,
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=os.path.basename(attachment_path)
        )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender_email, app_password)
        smtp.send_message(msg)

    return f"Email sent successfully to {to_email}"

if __name__ == "__main__":
    mcp.run()