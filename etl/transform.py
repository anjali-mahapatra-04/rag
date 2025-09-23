import os
from pymongo import MongoClient
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# import your config and logger
from config.settings import Settings
from utils.logger import logger


def transform_and_ingest(docs):
    vector_db = "mongodb"
    embedding_model_name = Settings.OLLAMA_EMBEDDING_MODEL
    embeddings = OllamaEmbeddings(model=embedding_model_name)

    # split docs passed from main
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    logger.info(f"Split into {len(chunks)} chunks")

    if vector_db == "mongodb":
        client = MongoClient(Settings.MONGODB_URI, serverSelectionTimeoutMS=5000)
        db_name = Settings.MONGODB_DB_NAME
        collection_name = Settings.MONGODB_COLLECTION_NAME
        my_collection = client[db_name][collection_name]

        # Optional: clear old records
        my_collection.delete_many({})

        records = []
        for chunk in chunks:
            vectors = embeddings.embed_documents([chunk.page_content])
            embedding_vector = vectors[0]  # take first since we pass one text
            record = {
                "text": chunk.page_content,
                "metadata": chunk.metadata,
                "embedding": embedding_vector
            }
            records.append(record)

        my_collection.insert_many(records, ordered=False)
        logger.info(f"Inserted {len(records)} documents with embeddings into MongoDB")

    else:
        logger.error(f"Unknown VECTOR_DB '{vector_db}'. Please set VECTOR_DB properly.")
        raise ValueError(f"Unknown VECTOR_DB '{vector_db}'.")