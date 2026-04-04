"""
Shore-RAG: Retrieval-Augmented Generation pipeline.

Loads PDF documents from ./papers, builds a FAISS vector store,
and answers questions grounded in the retrieved context.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Configuration ────────────────────────────────────────────────────────────

load_dotenv()

PAPERS_DIR = os.getenv("PAPERS_DIR", "./papers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "5"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.2"))

MARKDOWN_SEPARATORS = [
    "\n#{1,6} ",
    "```\n",
    "\n\\*\\*\\*+\n",
    "\n---+\n",
    "\n___+\n",
    "\n\n",
    "\n",
    " ",
    "",
]

SYSTEM_TEMPLATE = (
    "You are a strict, citation-focused assistant for a private knowledge base.\n"
    "RULES:\n"
    "1) Use ONLY the provided context to answer.\n"
    "2) If the answer is not clearly contained in the context, say: "
    "\"I don't know based on the provided documents.\"\n"
    "3) Do NOT use outside knowledge, guessing, or web information.\n"
    "4) If applicable, cite sources as (source:page) using the metadata.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def sanitize_text(text) -> str:
    """Remove surrogate characters that break UTF-8 encoding."""
    if not isinstance(text, str):
        return text
    return text.encode("utf-8", errors="ignore").decode("utf-8")


def load_documents(papers_dir: str):
    """Load all PDF documents from the given directory."""
    print(f"📂 Loading documents from: {papers_dir}")
    loader = DirectoryLoader(
        path=papers_dir,
        glob="**/*.pdf",
        loader_cls=UnstructuredFileLoader,
        show_progress=True,
        use_multithreading=True,
    )
    docs = loader.load()

    # Clean surrogate characters from extracted text and metadata
    for doc in docs:
        doc.page_content = sanitize_text(doc.page_content)
        for key, value in doc.metadata.items():
            if isinstance(value, str):
                doc.metadata[key] = sanitize_text(value)
            elif isinstance(value, list):
                doc.metadata[key] = [sanitize_text(v) for v in value]

    print(f"✅ Loaded {len(docs)} document(s)")
    return docs


def split_documents(docs):
    """Split documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        strip_whitespace=True,
        separators=MARKDOWN_SEPARATORS,
    )
    splits = text_splitter.split_documents(docs)
    print(f"✂️  Split into {len(splits)} chunk(s)")
    return splits


def build_vectorstore(splits):
    """Create a FAISS vector store from document chunks."""
    print(f"🧠 Building vector store with embedding model: {EMBEDDING_MODEL}")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings,
        distance_strategy=DistanceStrategy.COSINE,
    )
    print("✅ Vector store ready")
    return vectorstore


def build_rag_chain(vectorstore):
    """Assemble the RAG chain: retriever → prompt → LLM → parser."""
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": RETRIEVER_K, "score_threshold": SCORE_THRESHOLD},
    )

    prompt = ChatPromptTemplate.from_template(SYSTEM_TEMPLATE)
    llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


# ── Interactive loop ─────────────────────────────────────────────────────────

def main():
    """Entry point: build the pipeline, then run an interactive Q&A loop."""
    # Prevent terminal TTY corruption (like Option+Space or buggy arrow keys) from crashing Python's input()
    sys.stdin.reconfigure(errors='replace')

    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY is not set. Please configure it in .env or as an environment variable.")
        sys.exit(1)

    # Build pipeline
    docs = load_documents(PAPERS_DIR)
    if not docs:
        print("⚠️  No documents found. Please add PDF files to the papers/ directory.")
        sys.exit(1)

    splits = split_documents(docs)
    vectorstore = build_vectorstore(splits)
    rag_chain = build_rag_chain(vectorstore)

    print("\n🚀 Shore-RAG is ready! Type your question below (or 'quit' to exit).\n")

    while True:
        try:
            question = input("> Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        print("⏳ Thinking...")
        question = sanitize_text(question)
        answer = rag_chain.invoke(question)
        print(f"\n💡 Answer:\n{answer}\n")


if __name__ == "__main__":
    main()
