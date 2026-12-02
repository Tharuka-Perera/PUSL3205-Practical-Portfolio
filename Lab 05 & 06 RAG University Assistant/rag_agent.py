
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from ingest import get_vectorstore
from calculator_agent import calculator_tool
from memory_agent import search_student_memory, initialize_database
from calendar_tools import (
    check_today_schedule,
    create_calendar_event,
    delete_calendar_event
)
from datetime import datetime
from calendar_tools import TIMEZONE
from calendar_tools import delete_calendar_event


# ==========================================
# MODEL CONFIGURATION
# ==========================================

LLM_MODEL = "llama3.2:3b"
RETRIEVAL_COUNT = 8

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)

vectorstore = get_vectorstore()


# ==========================================
# TOOL 1 - UNIVERSITY RAG SEARCH
# ==========================================

@tool
def university_rag_search(question: str) -> str:
    """
    Search the university handbook and retrieve relevant
    information about degree programmes, modules, credits,
    academic requirements and other university information.
    Use this tool for questions about university documents.
    """

    results = vectorstore.similarity_search_with_score(
        question,
        k=RETRIEVAL_COUNT
    )

    if not results:
        return "No relevant information was found in the university knowledge base."

    retrieved_context = []

    for i, (doc, score) in enumerate(results, start=1):

        filename = doc.metadata.get("filename", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        retrieved_context.append(
            f"Chunk {i}\n"
            f"Source: {filename}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}"
        )

    return "\n\n".join(retrieved_context)


# ==========================================
# REGISTER ALL THREE TOOLS
# ==========================================

tools = [
    calculator_tool,
    search_student_memory,
    university_rag_search,
    check_today_schedule,
    create_calendar_event,
    delete_calendar_event
]

tool_map = {
    tool.name: tool
    for tool in tools
}

llm_with_tools = llm.bind_tools(tools)


# ==========================================
# SYSTEM INSTRUCTIONS
# ==========================================


SYSTEM_PROMPT = """
You are an intelligent University AI Assistant.

You have access to five tools:

1. calculator_tool:
   Performs mathematical calculations.
   Use for mathematical questions.

2. search_student_memory:
   Retrieves previously stored user information.
   Use when users ask about personal information
   or previously shared facts.

3. university_rag_search:
   Retrieves information from the university handbook.
   Use for university-related questions.

4. check_today_schedule:
   Retrieves today's events from Google Calendar.
   Use when users ask about today's schedule,
   meetings or calendar events.

5. create_calendar_event:
   Creates a new event in Google Calendar.
   Use when users request a calendar event.

6. GOOGLE CALENDAR EVENT DELETION:

- Use delete_calendar_event when the user wants to delete an event.
- Identify the exact event title and date.
- Never guess the event date.
- If the date or title is missing, ask the user.
- The deletion tool will display the event and request confirmation.
- Never claim an event was deleted unless the tool confirms success.

CALENDAR DELETION CONTEXT RULES:

- When the user says "delete it", "remove it" or similar,
  refer to the event discussed in the recent conversation.
- Reuse the event title and date from previous calendar
  tool results whenever available.
- If the user refers to today's schedule and does not
  specify a date, use today's date.
- If the event title and date are missing, call the
  deletion tool with empty strings to search today's events.
- Never invent an event title or date.
- Always wait for confirmation before deleting.

IMPORTANT RULES:

- Select the appropriate tool for each request.
- Always use tools when required.
- Carefully read tool results.
- Never invent information.
- For university questions, use retrieved handbook content.
- For personal memories, use retrieved memory results.
- For calendar questions, use Google Calendar results.
- Never claim an event was created unless the tool
  confirms successful creation.
- Before creating an event, collect its title,
  start date/time, end date/time and description if needed.
- Always obtain explicit user approval before creating
  a calendar event.
- If required event details are missing, ask the user.
- Use Asia/Colombo as the calendar timezone.

Respond naturally, clearly and accurately.
"""

# ==========================================
# AGENT EXECUTION LOOP
# ==========================================

def run_agent(user_input):

    current_datetime = datetime.now(TIMEZONE)
    date_context = f"""
    CURRENT DATE AND TIME:

    Today: {current_datetime.strftime("%Y-%m-%d")}
    Current time: {current_datetime.strftime("%H:%M")}
    Timezone: Asia/Colombo
    
    IMPORTANT DATE RULES:
    1. Today's date is the date provided above.
    2. Never use an assumed, historical or hardcoded date.
    3. "Today" means the current date above.
    4. "Tomorrow" means the next calendar day.
    5. "Yesterday" means the previous calendar day.
    6. Resolve relative dates using the current date.
    7. Always use YYYY-MM-DD HH:MM when calling calendar tools.
    8. Before creating an event, confirm the resolved date and time
    with the user.
    """

    messages = [
        SystemMessage(content=SYSTEM_PROMPT + "\n\n" + date_context),
        HumanMessage(content=user_input)
    ]

    max_iterations = 5

    for _ in range(max_iterations):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        # Check whether the LLM selected any tools
        if not response.tool_calls:
            return response.content

        # Execute selected tools
        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_args}")

            selected_tool = tool_map.get(tool_name)

            if selected_tool:

                try:
                    result = selected_tool.invoke(tool_args)

                except Exception as error:
                    result = f"Tool execution error: {error}"

            else:
                result = f"Unknown tool: {tool_name}"

            print(f"[TOOL RESULT]\n{result}")

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                )
            )

    return "I could not complete the request within the allowed tool execution steps."


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    initialize_database()

    print("\n========================================")
    print("    Welcome to UNIVERSITY AI AGENT")
    print("========================================")
    print("Available tools:")
    print("1. Calculator")
    print("2. SQLite Memory Search")
    print("3. University RAG Search")
    print("4. Check Today's Google Calendar Schedule")
    print("5. Create Google Calendar Event")
    print("\nType 'bye' to quit.")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nAgent: See you Later!")
            break

        if not user_input:
            continue

        try:
            answer = run_agent(user_input)

            print("\nAgent:", answer)

        except Exception as error:
            print(f"\nError: {error}")
