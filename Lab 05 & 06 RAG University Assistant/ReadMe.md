# Lab 05 – University AI Assistant (RAG)

## Objective
To develop a University AI Assistant that can answer questions using information extracted from university documents through Retrieval-Augmented Generation (RAG).

## Implementation
- Set up the Python environment and required libraries.
- Used Ollama to run local language models.
- Loaded university PDF documents into the system.
- Processed and split documents into chunks.
- Generated embeddings using an embedding model.
- Stored document embeddings in ChromaDB.
- Retrieved relevant document chunks based on user queries.
- Generated responses using the retrieved information and a local LLM.

## Technologies Used
- Python
- Ollama
- Llama 3.2
- Qwen3 Embedding Model
- ChromaDB
- LangChain
- Retrieval-Augmented Generation (RAG)

## Results
The system successfully retrieved relevant information from the ingested university documents and generated responses to user queries using the RAG pipeline.

## Observations
- Document chunking affects the relevance of retrieved information.
- Embeddings help retrieve semantically relevant content.
- RAG helps ground responses in the supplied documents.
- Response quality depends on the quality of the source documents and retrieval results.
- Local LLMs enable document-based AI assistance without relying entirely on cloud-based models.

## Learning Outcomes
- Understanding the RAG architecture.
- Working with document ingestion and processing.
- Generating and storing embeddings.
- Implementing vector-based retrieval using ChromaDB.
- Connecting retrieved context with an LLM.
- Building and testing a local AI assistant.

## Evidence
Screenshots of the environment, ingestion process, retrieval results, generated answers, and chat interface are available in:

`Screenshots/Lab_05/`

# Lab 06 – AI Agents and Automation

## Objective
To explore AI agents, tool integration, memory, and workflow automation by developing components for the University AI Assistant.

## Implementation
- Developed a calculator agent for mathematical calculations.
- Implemented a memory agent using SQLite to store and retrieve information.
- Integrated the RAG agent with additional tools.
- Explored Google Calendar integration for event-related operations.
- Set up n8n using Docker.
- Created a basic workflow using a Manual Trigger and Edit Fields node.
- Developed an AI agent workflow using a Chat Trigger, AI Agent, Ollama Chat Model, Simple Memory, and Calendar tools.

## Technologies Used
- Python
- SQLite
- Ollama
- n8n
- Docker
- Google Calendar API
- AI Agents
- Tool Calling
- Memory

## Results
The calculator and memory agents were tested. The RAG agent was integrated with tools, and Google Calendar functionality was explored. n8n workflows were configured, including a basic workflow and an AI agent workflow connected to a local Ollama model.

## Observations
- AI agents can perform tasks by interacting with tools.
- Memory enables agents to retain and retrieve information.
- Tool integration expands the functionality of an AI assistant.
- Workflow automation simplifies the connection between different components.
- External integrations require proper configuration and authorization.

## Learning Outcomes
- Understanding AI agent architecture.
- Developing tool-enabled agents.
- Implementing persistent memory using SQLite.
- Integrating AI with external services.
- Building AI workflows using n8n.
- Connecting local LLMs with automation systems.

## Evidence
Screenshots of the calculator, memory, RAG agent, Google Calendar integration, and n8n workflows are available in:

`Screenshots/Lab_06/`
