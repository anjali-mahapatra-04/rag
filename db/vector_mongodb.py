# db/vector_mongodb.py

import os
from dotenv import load_dotenv
from pymongo import MongoClient
from langchain_community.vectorstores import MongoDBAtlasVectorSearch
from langchain_ollama import OllamaEmbeddings

# Load environment variables
load_dotenv()

def get_mongodb_vectorstore():
    # Environment variables
    mongo_uri = os.getenv("MONGODB_URI")
    db_name = os.getenv("MONGODB_DB_NAME")
    collection_name = os.getenv("MONGODB_COLLECTION_NAME")
    embedding_model = os.getenv("EMBEDDING_MODEL", "embeddinggemma")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # MongoDB client
    client = MongoClient(mongo_uri)
    collection = client[db_name][collection_name]

    # Initialize Ollama embeddings
    embeddings = OllamaEmbeddings(
        model=embedding_model,
        base_url=base_url
    )

    # Initialize MongoDB vector store
    vectorstore = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings
    )

    return vectorstore