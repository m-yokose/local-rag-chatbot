# Local RAG Chatbot

A privacy-first Q&A chatbot that runs entirely on your local machine — no API keys, no cloud, no data leaks.
Built for learning purposes, targeting internal helpdesk automation with company documents.

```
User Question
     │
     ▼
┌─────────────┐    similarity search    ┌──────────────┐
│  Gradio UI  │ ──────────────────────► │   ChromaDB   │
│  (chat UI)  │                         │ (vector store)│
└─────────────┘ ◄── relevant chunks ─── └──────────────┘
     │                                         ▲
     │ question + context + history             │ embed
     ▼                                         │
┌─────────────┐                        ┌──────────────┐
│   Ollama    │                        │  HuggingFace │
│ qwen2.5:3b  │                        │ multilingual │
│  (local LLM)│                        │  embeddings  │
└─────────────┘                        └──────────────┘
```

## Why Local LLM?

When handling internal company documents — HR policies, manuals, trade secrets — sending data to cloud LLM APIs is a security risk.
This project keeps everything on your machine: the model, the embeddings, and the vector database.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM inference | [Ollama](https://ollama.com) with `qwen2.5:3b` |
| RAG pipeline | [LangChain](https://python.langchain.com) 1.x (LCEL) |
| Vector store | [ChromaDB](https://www.trychroma.com) (local persistent) |
| Embeddings | `intfloat/multilingual-e5-base` via sentence-transformers |
| Document loading | pypdf, python-docx |
| Web UI | [Gradio](https://gradio.app) |
| Package manager | [uv](https://docs.astral.sh/uv/) |

> **Model license**: qwen2.5:3b is distributed under Apache 2.0. This project code is MIT licensed.

## Quick Start

**Prerequisites:**
- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com)

**1. Pull the LLM (approx. 2 GB)**
```bash
ollama pull qwen2.5:3b
```

**2. Clone and install**
```bash
git clone https://github.com/deltasoul1977/local-rag-chatbot
cd local-rag-chatbot
uv sync
```

> First run downloads the embedding model (~500 MB).

**3. Add your documents**

Place `.pdf` or `.docx` files in `data/documents/`.
To try without your own files, use the included sample generator:
```bash
uv run python data/sample/generate_samples.py
```

**4. Index the documents**
```bash
# Index your own documents (full rebuild)
uv run python -m src.ingest

# Or index the sample data
uv run python -m src.ingest --docs data/sample

# Re-run later with only added/changed/removed files re-indexed,
# based on a file-hash manifest (vectorstore/manifest.json)
uv run python -m src.ingest --incremental
```

**5. Launch the chatbot**
```bash
uv run python main.py
# Open http://localhost:7860
```

**CLI mode (single question)**
```bash
uv run python main.py --cli "How do I request paid leave?"
```

## Project Structure

```
├── main.py               # Entry point (UI or CLI mode)
├── config.yaml           # Model name, chunk size, paths
├── src/
│   ├── ingest.py         # Document loading → chunking → ChromaDB
│   ├── chain.py          # RAG chain (LCEL: retriever + LLM + history)
│   └── ui.py             # Gradio chat UI
├── data/
│   ├── documents/        # Your documents here (git-ignored)
│   └── sample/           # Demo documents and generator script
├── tests/                # Unit tests (pytest, no Ollama required)
└── docs/
    └── design-decisions.md  # Architecture rationale (Japanese)
```

## Configuration

Edit `config.yaml` to change the model or tune chunking:

```yaml
llm:
  model: "qwen2.5:3b"   # Switch to "gemma2:2b" for lighter use

splitter:
  chunk_size: 500        # Increase for longer context, decrease for precision
  chunk_overlap: 50
```

## Production / Enterprise Deployment

By default, the embedding model loader contacts Hugging Face Hub to check for updates even when the model is already cached locally. On a learning/dev machine with normal internet access this is harmless, but on a corporate server behind a restrictive firewall or proxy, that call can hang indefinitely instead of failing — and it's an unnecessary outbound connection from a server handling internal documents.

For production, set `embeddings.offline: true` in `config.yaml`. This forces `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`, so the app never contacts Hugging Face Hub at runtime — if the model isn't cached, it fails immediately with a clear error instead of hanging.

Recommended rollout:

1. **On a machine with internet access** (your dev box or a build/staging server), download and cache the embedding model once:
   ```bash
   uv run python -m src.ingest --download-model
   ```
2. Ship that Hugging Face cache (`~/.cache/huggingface/hub` by default, or bake it into a container image) to the production/restricted-network server, along with the rest of the project.
3. On the production server, set `embeddings.offline: true` in `config.yaml`, then run `main.py` / `src.ingest` as usual — no network access required at runtime.

## Running Tests

```bash
uv run pytest tests/ -v
```

Tests run without Ollama or internet access (LLM and embeddings are mocked).

## Known Limitations

- **Scanned PDFs (image-based)** are not supported — text extraction requires OCR
- **Single user only** — no session isolation between concurrent users
- **CPU inference is slow** — expect a few seconds per response on CPU-only machines

## License

MIT — see [LICENSE](LICENSE)
