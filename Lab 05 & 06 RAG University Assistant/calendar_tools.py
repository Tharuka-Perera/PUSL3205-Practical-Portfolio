
import os
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.tools import tool


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

TIMEZONE = ZoneInfo("Asia/Colombo")

SCOPES = [
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events"
]


# ==========================================
# GOOGLE CALENDAR AUTHENTICATION
# ==========================================

def get_calendar_service():

    credentials = None

    if TOKEN_FILE.exists():
        credentials = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    if not credentials or not credentials.valid:

        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())

        else:

            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(
                    "credentials.json was not found in the project folder."
                )

            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE),
                SCOPES
            )

            credentials = flow.run_local_server(port=0)

        with open(TOKEN_FILE, "w", encoding="utf-8") as token:
            token.write(credentials.to_json())

    service = build(
        "calendar",
        "v3",
        credentials=credentials
    )

    return service


# ==========================================
# TOOL 1 - CHECK TODAY'S SCHEDULE
# ==========================================

@tool
def check_today_schedule() -> str:
    """
    Retrieve today's events from the user's primary Google Calendar.
    Use this tool when the user asks about today's schedule,
    meetings or calendar events.
    """

    try:

        service = get_calendar_service()

        now = datetime.now(TIMEZONE)

        start_of_day = now.replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        end_of_day = start_of_day + timedelta(days=1)

        events_result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            singleEvents=True,
            orderBy="startTime",
            maxResults=50
        ).execute()

        events = events_result.get("items", [])

        if not events:
            return "There are no events scheduled for today."

        output = ["Today's Google Calendar Schedule:"]

        for event in events:

            title = event.get("summary", "Untitled event")

            start = event.get("start", {})
            end = event.get("end", {})

            start_time = start.get(
                "dateTime", start.get("date", "Unknown")
            )

            end_time = end.get(
                "dateTime", end.get("date", "Unknown")
            )

            output.append(
                f"\nEvent: {title}\n"
                f"Start: {start_time}\n"
                f"End: {end_time}"
            )

        return "\n".join(output)

    except Exception as error:
        return f"Calendar error: {error}"


# ==========================================
# TOOL 2 - CREATE CALENDAR EVENT
# ==========================================

@tool
def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
    description: str = ""
) -> str:
    """
    Create a Google Calendar event.
    Datetime format: YYYY-MM-DD HH:MM.
    """

    try:
        start = datetime.strptime(
            start_datetime, "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        end = datetime.strptime(
            end_datetime, "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        now = datetime.now(TIMEZONE)

        if start < now:
            return (
                f"Error: This event is in the past. "
                f"Current date and time: {now.strftime('%Y-%m-%d %H:%M')}. "
                "Please provide a future date and time."
            )

        if end <= start:
            return "Error: Event end time must be after start time."

        print("\n========== EVENT DETAILS ==========")
        print("Title:", title)
        print("Start:", start.strftime("%Y-%m-%d %H:%M"))
        print("End:", end.strftime("%Y-%m-%d %H:%M"))
        print("Description:", description or "None")

        confirmation = input(
            "\nDo you approve creating this event? (yes/no): "
        ).strip().lower()

        if confirmation not in ["yes", "y"]:
            return "Event creation cancelled."

        service = get_calendar_service()

        event = {
            "summary": title,
            "description": description,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": "Asia/Colombo"
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": "Asia/Colombo"
            }
        }

        created_event = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        return (
            "Event created successfully!\n"
            f"Title: {title}\n"
            f"Event link: {created_event.get('htmlLink')}"
        )

    except Exception as error:
        return f"Error creating calendar event: {error}"


# ==========================================
# TOOL 3 - DELETE CALENDAR EVENT
# ==========================================

@tool
def delete_calendar_event(
    event_title: str = "",
    event_date: str = ""
) -> str:
    """
    Delete a Google Calendar event.

    If title and date are provided, find that specific event.
    If they are omitted, search today's events.
    Always request confirmation before deleting.
    """

    try:
        service = get_calendar_service()

        # Use today's date when no date is provided
        if event_date:
            target_date = datetime.strptime(
                event_date, "%Y-%m-%d"
            ).date()
        else:
            target_date = datetime.now(TIMEZONE).date()

        start_of_day = datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            tzinfo=TIMEZONE
        )

        end_of_day = start_of_day + timedelta(days=1)

        events_result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            singleEvents=True,
            orderBy="startTime",
            maxResults=100
        ).execute()

        events = events_result.get("items", [])

        # Filter by title if one was provided
        if event_title.strip():
            matching_events = [
                event for event in events
                if event_title.lower() in event.get(
                    "summary", ""
                ).lower()
            ]
        else:
            matching_events = events

        if not matching_events:
            return (
                f"No matching events found on "
                f"{target_date.strftime('%Y-%m-%d')}."
            )

        # Never guess when multiple events match
        if len(matching_events) > 1:
            output = [
                "Multiple events found. Please specify which event to delete:"
            ]

            for index, event in enumerate(matching_events, start=1):
                start = event.get("start", {})
                output.append(
                    f"{index}. {event.get('summary', 'Untitled')} "
                    f"- {start.get('dateTime', start.get('date'))}"
                )

            return "\n".join(output)

        event = matching_events[0]

        print("\n========== EVENT TO DELETE ==========")
        print("Title:", event.get("summary", "Untitled"))

        start = event.get("start", {})
        end = event.get("end", {})

        print("Start:", start.get("dateTime", start.get("date")))
        print("End:", end.get("dateTime", end.get("date")))

        confirmation = input(
            "\nAre you sure you want to delete this event? (yes/no): "
        ).strip().lower()

        if confirmation not in ["yes", "y"]:
            return "Event deletion cancelled."

        service.events().delete(
            calendarId="primary",
            eventId=event["id"]
        ).execute()

        return (
            "Event deleted successfully!\n"
            f"Title: {event.get('summary', 'Untitled')}"
        )

    except Exception as error:
        return f"Error deleting calendar event: {error}"

# ==========================================
# TEST GOOGLE CALENDAR CONNECTION
# ==========================================

if __name__ == "__main__":

    print("\n====================================")
    print(" GOOGLE CALENDAR CONNECTION TEST")
    print("====================================")

    try:

        service = get_calendar_service()

        print("\n[SUCCESS] Google Calendar connected!")

        calendar = service.calendars().get(
            calendarId="primary"
        ).execute()

        print("Connected calendar:", calendar.get("summary"))

        print("\n[TODAY'S SCHEDULE]")
        print(check_today_schedule.invoke({}))

    except Exception as error:

        print("\n[ERROR]", error)