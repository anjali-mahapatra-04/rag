from db.vector_mongodb import MongoVectorStore
from db.vector_pinecone import PineconeVectorDB
from db.vector_chroma import ChromaStore
import logging
logger = logging.getLogger(__name__)
from config.settings import Settings
VECTORDB_TYPE = Settings().VECTORDB_TYPE

def get_vector_store():
    vector_db = VECTORDB_TYPE

    if vector_db == "mongodb":
        store = MongoVectorStore()
    elif vector_db == "pinecone":
        store = PineconeVectorDB()
    elif vector_db == "chroma":
        store = ChromaStore()
    else:
        logger.error(f"Unknown VECTOR_DB '{vector_db}'")
        raise ValueError(f"Unknown VECTOR_DB '{vector_db}'")

    return store.get_store()