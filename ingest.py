import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer
import torch
import config

# Load embedding model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(config.EMBEDDING_MODEL, device=device)

# Load documentation text
if not os.path.exists(config.RAW_DATA_PATH):
    print(f"❌ Error: {config.RAW_DATA_PATH} not found.")
    exit(1)

with open(config.RAW_DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# -------- IMPROVED CHUNKING --------
def chunk_text(text, chunk_size=500, overlap=100):
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk_size to avoid infinite loops.")
    
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks

chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

# Generate embeddings
print(f"Generating embeddings for {len(chunks)} chunks...")
embeddings = model.encode(chunks)

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

os.makedirs(os.path.dirname(config.INDEX_PATH), exist_ok=True)

# Save index and chunks
faiss.write_index(index, config.INDEX_PATH)
with open(config.CHUNKS_PATH, "wb") as f:
    pickle.dump(chunks, f)

print("✅ Documents ingested successfully!")
