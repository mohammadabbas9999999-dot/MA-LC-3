"""
Car Manual RAG Application
Compatible with Python 3.13 + LangChain 0.3.x
Uses modern LCEL pipeline — no deprecated RetrievalQA or langchain_core.memory.
"""

import sys
from pathlib import Path

# ── Core imports ──────────────────────────────────────────────────────────────
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import pipeline as hf_pipeline


# ── Configuration ─────────────────────────────────────────────────────────────
CHROMA_DIR      = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL       = "google/flan-t5-base"

CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150
TOP_K           = 4


# ── 1. Document Loading ───────────────────────────────────────────────────────
def load_document(file_path: str):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    print(f"[1/4] Loading document: {path.name}")
    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    elif path.suffix.lower() in (".txt", ".md"):
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported format: {path.suffix}. Use .pdf or .txt")

    docs = loader.load()
    print(f"      Loaded {len(docs)} page(s).")
    return docs


# ── 2. Text Chunking ──────────────────────────────────────────────────────────
def chunk_documents(docs):
    print(f"[2/4] Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) …")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"      Created {len(chunks)} chunk(s).")
    return chunks


# ── 3 & 4. Embedding + Chroma ─────────────────────────────────────────────────
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(chunks):
    print(f"[3/4] Generating embeddings with '{EMBEDDING_MODEL}' …")
    embeddings = get_embeddings()

    print(f"[4/4] Storing vectors in Chroma at '{CHROMA_DIR}' …")
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"      Done. {len(chunks)} vectors saved.\n")
    return vs


def load_vector_store():
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())


# ── 5. LCEL QA Chain ──────────────────────────────────────────────────────────
def build_qa_chain(vector_store):
    print(f"Loading LLM '{LLM_MODEL}' (first run downloads ~300 MB) …")

    pipe = hf_pipeline(
        "text2text-generation",
        model=LLM_MODEL,
        max_new_tokens=256,
        do_sample=False,
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

    prompt = PromptTemplate.from_template(
        "Use the following excerpts from a car manual to answer the question.\n"
        "If the answer is not in the excerpts, say \"I don't have that information.\"\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Modern LCEL pipeline — replaces deprecated RetrievalQA
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# ── Interactive Query Loop ────────────────────────────────────────────────────
def query_loop(chain, retriever):
    print("\n" + "="*60)
    print("  Car Manual RAG — Ready for Questions!")
    print("  Type 'quit' or 'exit' to stop.")
    print("="*60 + "\n")

    while True:
        try:
            question = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        answer  = chain.invoke(question)
        sources = retriever.invoke(question)

        print(f"\nAnswer: {answer}")

        if sources:
            print("\n--- Retrieved Chunks ---")
            for i, doc in enumerate(sources, 1):
                meta    = doc.metadata
                loc     = meta.get("page", meta.get("source", "?"))
                preview = doc.page_content[:200].replace("\n", " ")
                print(f"  [{i}] (page/source: {loc}) {preview}…")
        print()


# ── Entry Point ───────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) == 3 and sys.argv[1] == "ingest":
        docs   = load_document(sys.argv[2])
        chunks = chunk_documents(docs)
        vs     = build_vector_store(chunks)
        chain, retriever = build_qa_chain(vs)
        query_loop(chain, retriever)

    elif len(sys.argv) == 2 and sys.argv[1] == "query":
        if not Path(CHROMA_DIR).exists():
            print("No Chroma DB found. Run: python rag_app.py ingest <manual.pdf>")
            sys.exit(1)
        vs = load_vector_store()
        chain, retriever = build_qa_chain(vs)
        query_loop(chain, retriever)

    else:
        candidates = list(Path(".").glob("*.pdf")) + list(Path(".").glob("*.txt"))
        if candidates:
            chosen = candidates[0]
            print(f"Auto-detected manual: {chosen}")
            docs   = load_document(str(chosen))
            chunks = chunk_documents(docs)
            vs     = build_vector_store(chunks)
            chain, retriever = build_qa_chain(vs)
            query_loop(chain, retriever)
        else:
            print("Usage:")
            print("  python rag_app.py ingest <path/to/manual.pdf>")
            print("  python rag_app.py query")


if __name__ == "__main__":
    main()
