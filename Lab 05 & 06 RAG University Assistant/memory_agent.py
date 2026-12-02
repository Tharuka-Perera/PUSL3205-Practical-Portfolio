
import re
import sqlite3

from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

from calculator_agent import calculator_tool


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "agent_memory.db"

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# ==========================================
# SQLITE DATABASE
# ==========================================

def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

    print("[MEMORY] SQLite database ready.")


def save_memory(memory):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            "INSERT INTO memories (memory) VALUES (?)",
            (memory,)
        )


def get_all_memories():

    with sqlite3.connect(DB_PATH) as conn:

        return conn.execute(
            "SELECT memory FROM memories ORDER BY id DESC"
        ).fetchall()


# ==========================================
# SIMPLE MEMORY DETECTION
# ==========================================

def detect_and_save_memory(user_input):

    text = user_input.strip()

    # Detect statements such as:
    # My name is Alex
    # I am Alex

    name_match = re.search(
        r"\bmy name is ([A-Za-z][A-Za-z '-]{0,49})[.!]?$",
        text,
        re.IGNORECASE
    )

    if name_match:

        name = name_match.group(1).strip()

        save_memory(f"The user's name is {name}.")

        print("[MEMORY] User name saved.")

        return

    # Detect explicit remember requests

    remember_match = re.search(
        r"\bremember that\s+(.+)",
        text,
        re.IGNORECASE
    )

    if remember_match:

        fact = remember_match.group(1).strip()

        if fact:
            save_memory(fact)

            print("[MEMORY] New information saved.")


# ==========================================
# MEMORY SEARCH TOOL
# ==========================================

@tool
def search_student_memory(query: str) -> str:
    """
    Search previously stored user information
    in the SQLite memory database.
    """

    memories = get_all_memories()

    if not memories:
        return "Ohh No saved memories are available..."

    query_words = set(
        re.findall(r"\w+", query.lower())
    )

    matches = []

    for row in memories:

        memory = row[0]

        memory_words = set(
            re.findall(r"\w+", memory.lower())
        )

        if query_words.intersection(memory_words):
            matches.append(memory)

    if not matches:
        return "No matching memories found..."

    return "\n".join(matches)


# ==========================================
# REGISTER TWO TOOLS
# ==========================================

tools = [
    calculator_tool,
    search_student_memory
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}


# ==========================================
# AGENT EXECUTION
# ==========================================

def run_agent(user_input):

    # Save simple facts before the agent responds
    detect_and_save_memory(user_input)

    messages = [
        (
            """
You are an intelligent AI assistant with persistent memory.

You have access to two tools:

1. calculator_tool:
   Use this for mathematical calculations.

2. search_student_memory:
   Use this to retrieve previously stored user information.

IMPORTANT MEMORY RULES:

- When the user asks about previously shared information,
  call search_student_memory.
- Carefully read the complete tool result.
- If the tool returns a matching memory, use that information
  directly in your answer.
- Never claim that information is unavailable when the
  tool has returned it.
- Never invent memories.
- If the tool explicitly returns no matching memories,
  tell the user that you could not find the information.

Answer naturally and clearly.
"""
        ),
        ("human", user_input)
    ]

    for _ in range(5):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:
            return response.content

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_args}")

            result = tool_map[tool_name].invoke(tool_args)

            print(f"[TOOL RESULT] {result}")

            messages.append(
                ToolMessage(
                content=str(result),
                tool_call_id=tool_id
                )
            )

    return "Maximum tool execution steps reached :("


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    initialize_database()

    print("\n====================================")
    print("  Welcome to INTELLIGENT AI AGENT")
    print("====================================")

    print("SQLite Memory Enabled")
    print("Type 'bye' to quit.")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["bye", "quit"]:
            print("See you Later!")
            break

        if not user_input:
            continue

        try:

            answer = run_agent(user_input)

            print("\nAgent:", answer)

        except Exception as error:

            print("\nError:", error)