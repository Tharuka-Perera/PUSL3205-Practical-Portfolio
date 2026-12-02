
from langchain_ollama import ChatOllama
from ingest import get_vectorstore


# ==========================================
# MODEL CONFIGURATION
# ==========================================

LLM_MODEL = "llama3.2:3b"
RETRIEVAL_COUNT = 8


# ==========================================
# INITIALIZE RAG COMPONENTS
# ==========================================

vectorstore = get_vectorstore()

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)


# ==========================================
# RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(question):

    results = vectorstore.similarity_search_with_score(
        question,
        k=RETRIEVAL_COUNT
    )

    print("\n--- RETRIEVED DOCUMENT CHUNKS ---")

    for i, (doc, score) in enumerate(results, start=1):

        print(f"\nChunk {i}")
        print(f"Similarity distance: {score}")
        print(f"Programme/source: {doc.metadata.get('filename', 'Unknown')}")
        print(f"Page: {doc.metadata.get('page', 'Unknown')}")
        print(f"Content:\n{doc.page_content}")

    return [doc for doc, score in results]


# ==========================================
# GENERATE ANSWER
# ==========================================

def generate_answer(question):

    documents = retrieve_documents(question)

    if not documents:
        return {
            "answer": "No relevant information was found.",
            "sources": []
        }

    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('filename', 'Unknown')}\n"
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"Content: {doc.page_content}"
            for doc in documents
        ]
    )

    prompt = f"""
You are a document-based University AI Assistant.

Answer the user's question using ONLY the DOCUMENT CONTEXT.

RULES:
1. Use only information explicitly available in the context.
2. Do not use external knowledge or invent information.
3. Extract relevant details from tables, lists and paragraphs.
4. When a question asks for module codes, names or credits,
   extract the exact values from the context.
5. If multiple degree programmes are present and the question
   does not identify which programme, explain the ambiguity.
6. If the required information is genuinely absent from the
   context, respond exactly:
   "I could not find an explicit answer to this question
   in the provided handbook."
7. Keep answers clear and concise.
8. Do not invent page numbers or references.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    sources = [
        {
            "filename": doc.metadata.get("filename", "Unknown"),
            "page": doc.metadata.get("page", "Unknown")
        }
        for doc in documents
    ]

    return {
        "answer": response.content,
        "sources": sources
    }


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print(" Welcome to UNIVERSITY AI ASSISTANT")
    print("================================")

    print("Type 'exit' to quit.")

    while True:

        question = input(
            "\nAsk a university question: "
        ).strip()

        if question.lower() in ["bye", "quit"]:
            print("Goodbye!")
            break

        if not question:
            print("Please enter your question.")
            continue

        try:

            result = generate_answer(question)

            print("\nAI ANSWER:")
            print(result["answer"])

            print("\nSOURCES:")

            for source in result["sources"]:
                print(
                    f"- {source['filename']} "
                    f"(Page {source['page']})"
                )

        except Exception as error:

            print(f"\nError: {error}")
