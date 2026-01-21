from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")

try:
    pc = Pinecone(api_key=api_key)
    print("Successfully connected to Pinecone!")
    print("Available Indexes:")
    for index in pc.list_indexes():
        print(f" - Name: {index['name']}, Dimension: {index['dimension']}, Status: {index['status']['state']}")
except Exception as e:
    print(f"Error connecting to Pinecone: {e}")
