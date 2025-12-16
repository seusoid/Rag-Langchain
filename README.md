# Insurellm RAG Assistant

A small Retrieval-Augmented Generation demo that answers questions about Insurellm’s products, contracts, and team. It uses a local markdown knowledge base, embeds it, and serves a Gradio chat UI.

## What’s inside
- Gradio chat app (`app.py`) with streamed context display
- RAG pipeline (`implementation/answer.py`) using Chroma + HuggingFace embeddings + Ollama (`llama3.2`)
- Ingestion script (`implementation/ingest.py`) to rebuild the vector store from `knowledge-base/`

## Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/) installed with the `llama3.2` model pulled
- Git + SSH set up (already working)

## Quickstart
```bash
git clone git@github.com:seusoid/Rag-Langchain.git
cd Rag-Langchain
python -m venv .venv
.\.venv\Scripts\activate          # on Windows
pip install -r requirements.txt
python implementation/ingest.py   # builds vector_db/ from knowledge-base/
python app.py                     # launches Gradio UI in browser
```

## Notes and customization
- Add or edit markdown files in `knowledge-base/`, then rerun `implementation/ingest.py` to refresh the vector store.
- `vector_db/` is ignored in Git; anyone cloning should run the ingest step before using the app.
- `.env` is loaded if present—handy for API keys or model tweaks (none are required by default).

## Troubleshooting
- If Gradio doesn’t open automatically, check the console for the local URL.
- If Ollama isn’t reachable, ensure the Ollama service is running and `ollama run llama3.2` succeeds.
