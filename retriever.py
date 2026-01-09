import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import torch
import config

_model = None
_index = None
_chunks = None

def get_resources():
    global _model, _index, _chunks
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(config.EMBEDDING_MODEL, device=device)
    if _index is None:
        if not os.path.exists(config.INDEX_PATH):
            raise FileNotFoundError(f"Index not found at {config.INDEX_PATH}. Run ingest.py first.")
        _index = faiss.read_index(config.INDEX_PATH)
    if _chunks is None:
        if not os.path.exists(config.CHUNKS_PATH):
            raise FileNotFoundError(f"Chunks path not found at {config.CHUNKS_PATH}. Run ingest.py first.")
        with open(config.CHUNKS_PATH, "rb") as f:
            _chunks = pickle.load(f)
    return _model, _index, _chunks

def retrieve(query, k=None):
    if k is None:
        k = config.TOP_K
        
    model, index, chunks = get_resources()
    query_embedding = model.encode([query])
    _, indices = index.search(query_embedding, k)
    
    # Filter out -1 indices which FAISS returns if not enough matches are found
    valid_indices = [i for i in indices[0] if i != -1]
    return [chunks[i] for i in valid_indices]
