# Jarvis Enterprise AI Assistant

A self-hosted, simplified enterprise AI assistant implementing RAG (Retrieval-Augmented Generation) using LLaMA, Pinecone, FastAPI, and Streamlit.

## 🏗 Architecture Overview

The system follows a standard RAG pipeline:
1.  **Ingestion/Knowledge Base**: Text documents are chunked and embedded using **Ollama** (locally hosted LLaMA model).
2.  **Vector Store**: Embeddings are stored in **Pinecone**, allowing for fast semantic search.
3.  **Backend (FastAPI)**:
    -   Receives user queries.
    -   Converts the query into an embedding.
    -   Retrieves top-k relevant context chunks from Pinecone.
    -   Constructs a prompt (Context + Question).
    -   Sends the prompt to the mocked LLM (Ollama) for a final answer.
4.  **Frontend (Streamlit)**: A clean chat interface for user interaction.

## 🚀 Setup & Run

### Prerequisites
1.  **Python 3.10+**
2.  **Ollama**: Installed and running (`ollama serve`).
    -   Pull the model: `ollama pull llama3`
3.  **Pinecone Account**: Get an API Key and create an index (dimension depends on model, usually 4096 for LLaMA 3 or 768 for generic BERT). *Note: llama3 uses 4096 dims by default if using its own embeddings, or check specific embedding model used.*

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Rename `.env.example` to `.env` and fill in your details:
```bash
PINECONE_API_KEY=your_key_here
PINECONE_INDEX_NAME=your_index_name
OLLAMA_BASE_URL=http://localhost:11434
MODEL_NAME=llama3
```

### 3. Ingest Data
Add `.txt` files to a `data/` folder (created automatically if run once) and run:
```bash
python backend/ingestion.py
```
*Note: This creates a sample file in `data/` if one doesn't exist.*

### 4. Run Backend
```bash
uvicorn backend.main:app --reload
```
API running at `http://localhost:8000`.

### 5. Run Frontend
In a new terminal:
```bash
streamlit run frontend/app.py
```
App running at `http://localhost:8501`.

## 🔮 Future Improvements
1.  **Multi-turn Memory**: Pass chat history to the LLM to support follow-up questions effectively.
2.  **Hybrid Search**: Combine vector search with keyword search (BM25) for better retrieval accuracy.
3.  **Document Parsers**: Support PDF, Docx, and Web scraping for ingestion.
4.  **Streaming**: Implement streaming responses (Server-Sent Events) for a faster "typing" feel.
5.  **Auth**: Add user authentication (OAuth2) for enterprise security.
