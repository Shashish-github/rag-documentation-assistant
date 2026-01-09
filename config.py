EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4

# Paths
RAW_DATA_PATH = "data/raw_docs/fastapi_docs.txt"
INDEX_PATH = "data/faiss_index/index.bin"
CHUNKS_PATH = "data/faiss_index/chunks.pkl"
