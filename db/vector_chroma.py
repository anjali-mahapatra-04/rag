# db/vector_chroma.py

import os
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_chroma_vectorstore():
    # Get model name and persistence directory
    embedding_model = os.getenv("EMBEDDING_MODEL", "embeddinggemma")
    persist_directory = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")

    # Initialize Ollama embeddings
    embeddings = OllamaEmbeddings(
        model=embedding_model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )

    # Initialize Chroma vector store
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )

    return vectorstore