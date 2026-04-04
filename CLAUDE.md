# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

Shore-RAG is a Retrieval-Augmented Generation (RAG) pipeline that loads PDF documents from `./papers/`, builds a FAISS vector store using OpenAI embeddings, and answers questions strictly grounded in the retrieved context via an interactive CLI loop.

## Running the pipeline

**Locally (requires system deps: `poppler-utils`, `libmagic-dev`, `libgl1`):**
```bash
pip install -r requirements.txt
python main.py
```

**Via Docker (recommended — handles all system dependencies):**
```bash
docker build -t shore-rag .
docker run -it --env-file .env shore-rag
```

## Configuration

All tuneable parameters are read from environment variables (with defaults). Set them in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. OpenAI API key |
| `PAPERS_DIR` | `./papers` | Directory of PDFs to index |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model for answers |
| `LLM_TEMPERATURE` | `0` | LLM temperature |
| `CHUNK_SIZE` | `1200` | Token chunk size for splitting |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVER_K` | `5` | Number of chunks to retrieve |
| `SCORE_THRESHOLD` | `0.2` | Minimum cosine similarity to include a chunk |

## Architecture

The pipeline is entirely in `main.py` and runs sequentially at startup:

1. **`load_documents()`** — Uses `UnstructuredFileLoader` via `DirectoryLoader` to extract text from all PDFs in `PAPERS_DIR`. Surrogate characters (common in Vietnamese/non-ASCII PDFs) are stripped via `sanitize_text()`.
2. **`split_documents()`** — `RecursiveCharacterTextSplitter` with Markdown-aware separators and `add_start_index=True` for chunk provenance.
3. **`build_vectorstore()`** — Embeds all chunks with `OpenAIEmbeddings` and indexes them in an in-memory FAISS store (cosine distance). The vector store is rebuilt fresh on every run — there is no persistence.
4. **`build_rag_chain()`** — Assembles a LangChain LCEL chain: `retriever | prompt | ChatOpenAI | StrOutputParser`. The retriever uses `similarity_score_threshold` so low-confidence chunks are excluded. The system prompt enforces citation-only answers and refuses to use outside knowledge.
5. **Interactive loop** — `main()` runs a `while True` REPL reading from stdin. `sys.stdin.reconfigure(errors='replace')` prevents crashes from non-ASCII terminal input (e.g. Option+Space on macOS).

## Key constraints

- The vector store is **in-memory only** — it is rebuilt each run. To add persistence, save/load the FAISS index with `vectorstore.save_local()` / `FAISS.load_local()`.
- Adding new PDFs requires restarting the process.
- The LLM is instructed to answer only from context; if no chunks pass the score threshold, the retriever returns an empty list and the LLM will say it doesn't know.
