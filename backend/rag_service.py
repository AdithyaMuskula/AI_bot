import os
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3")

class RAGService:
    def __init__(self):
        # Initialize Embeddings
        self.embeddings = OllamaEmbeddings(
            base_url=OLLAMA_BASE_URL,
            model=MODEL_NAME
        )
        
        # Initialize Vector Store
        # Check if index exists and create if not
        from pinecone import Pinecone, ServerlessSpec
        import time
        
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
        if PINECONE_INDEX_NAME not in [index.name for index in pc.list_indexes()]:
             print(f"Index '{PINECONE_INDEX_NAME}' not found. Creating it...")
             try:
                 pc.create_index(
                    name=PINECONE_INDEX_NAME,
                    dimension=4096,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                 )
                 time.sleep(10) # Wait for initialization
             except Exception as e:
                 print(f"Error creating index: {e}")

        # Note: Ensure PINECONE_API_KEY is in env
        self.vectorstore = PineconeVectorStore(
            index_name=PINECONE_INDEX_NAME,
            embedding=self.embeddings
        )
        
        # Initialize LLM
        self.llm = ChatOllama(
            base_url=OLLAMA_BASE_URL,
            model=MODEL_NAME
        )
        
        # Define RAG Prompt
        self.prompt = ChatPromptTemplate.from_template("""
        You are a helpful enterprise AI assistant named Jarvis.
        Answer the following question based ONLY on the provided context.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.

        Context:
        {context}

        Question:
        {question}
        """)

    def get_context(self, query: str, k=3):
        """Retrieve relevant documents from Pinecone."""
        results = self.vectorstore.similarity_search(query, k=k)
        context_text = "\n\n".join([doc.page_content for doc in results])
        sources = [doc.metadata.get("source", "Unknown") for doc in results]
        return context_text, list(set(sources))

    def generate_response(self, question: str):
        """Full RAG pipeline: Retrieve -> Generate."""
        context_text, sources = self.get_context(question)
        
        chain = (
            self.prompt 
            | self.llm 
            | StrOutputParser()
        )
        
        response = chain.invoke({
            "context": context_text,
            "question": question
        })
        
        return response, sources
