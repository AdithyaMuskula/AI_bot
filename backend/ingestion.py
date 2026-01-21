import os
import time
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3")

def ingest_docs(directory_path: str):
    """
    Ingests all text files from a directory into the Pinecone index.
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Directory {directory_path} created. Please add text files there to ingest.")
        # Create a sample file
        with open(os.path.join(directory_path, "sample_knowledge.txt"), "w") as f:
            f.write("Jarvis is an enterprise AI assistant built with LLaMA and Pinecone.\nIt helps users find information quickly using RAG technology.\nThe project was built by a team of developers.\n")
        print("Created sample_knowledge.txt")

    print(f"Loading documents from {directory_path}...")
    loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    
    if not docs:
        print("No documents found.")
        return

    print(f"Loaded {len(docs)} documents.")
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    print(f"Split into {len(splits)} chunks.")

    # Initialize Embeddings
    embeddings = OllamaEmbeddings(
        base_url=OLLAMA_BASE_URL,
        model=MODEL_NAME
    )

    # Initialize Pinecone Client to check/create index
    from pinecone import Pinecone, ServerlessSpec
    
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
    
    if PINECONE_INDEX_NAME not in [index.name for index in pc.list_indexes()]:
        print(f"Index '{PINECONE_INDEX_NAME}' does not exist. Creating it...")
        try:
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=4096, # LLaMA 3 Embedding Dimension
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                ) 
            )
            print(f"Index '{PINECONE_INDEX_NAME}' created successfully.")
            # Wait a moment for index to be ready
            time.sleep(10)
        except Exception as e:
            print(f"Failed to create index: {e}")
            return

    # Ingest into Pinecone
    print("Ingesting into Pinecone... (This might take a moment to generate embeddings)")
    PineconeVectorStore.from_documents(
        splits, 
        embeddings, 
        index_name=PINECONE_INDEX_NAME
    )
    print("Ingestion complete!")

if __name__ == "__main__":
    # Ingest files from the 'data' directory in the project root
    # Adjust path relative to where you run this script
    # Assuming running from project root: python backend/ingestion.py
    data_dir = os.path.join(os.getcwd(), "data")
    ingest_docs(data_dir)
