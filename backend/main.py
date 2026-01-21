from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.models import ChatRequest, ChatResponse
from backend.rag_service import RAGService
import uvicorn
import os

app = FastAPI(title="Jarvis AI API", version="1.0")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Service
try:
    rag_service = RAGService()
except Exception as e:
    print(f"Warning: RAG Service failed to initialize (likely missing Env Vars): {e}")
    rag_service = None

@app.get("/")
def read_root():
    return {"message": "Jarvis AI Backend is running"}

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    if not rag_service:
        raise HTTPException(status_code=500, detail="RAG Service not initialized")
    
    try:
        response_text, sources = rag_service.generate_response(request.message)
        return ChatResponse(response=response_text, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
