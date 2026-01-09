# RAG Documentation Assistant

A Retrieval-Augmented Generation (RAG) system built with Streamlit that allows users to query FastAPI documentation using semantic search and LLM-powered answers.

## Features

- 📘 Interactive chat interface for querying technical documentation
- 🔍 Semantic search using sentence transformers
- 🤖 LLM-powered answer generation
- 📊 Source attribution with expandable context
- ⚡ Fast retrieval using FAISS vector database

## Tech Stack

- **Frontend**: Streamlit
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Database**: FAISS
- **LLM**: Mistral-7B-Instruct-v0.2
- **ML Framework**: PyTorch, Transformers

## Setup

1. Clone the repository:
```bash
git clone https://github.com/Shashish-github/rag-documentation-assistant.git
cd rag-documentation-assistant
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Ingest the documentation (if not already done):
```bash
python ingest.py
```

5. Run the Streamlit app:
```bash
streamlit run app.py
```

## Project Structure

```
├── app.py              # Main Streamlit application
├── config.py           # Configuration settings
├── ingest.py           # Document processing and indexing
├── llm.py              # LLM integration
├── retriever.py        # Vector search functionality
├── requirements.txt    # Python dependencies
└── data/
    ├── raw_docs/       # Source documentation files
    └── faiss_index/    # Generated vector index and chunks
```

## Usage

1. Start the application with `streamlit run app.py`
2. Ask questions about the FastAPI documentation in the text input
3. View generated answers with source attribution
4. Expand "See Sources" to view the retrieved document chunks

## Configuration

Modify `config.py` to adjust:
- Embedding model
- LLM model
- Chunk size and overlap
- Number of retrieved documents (TOP_K)
- File paths