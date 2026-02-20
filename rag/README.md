# 🚗 Car Manual RAG Application

A complete **Retrieval-Augmented Generation** system that lets you ask natural-language questions about any car manual. Built with LangChain, Chroma, and Sentence Transformers — **no API key required** for the default version.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Car Manual (PDF / TXT)                                     │
│         │                                                   │
│         ▼                                                   │
│  [1] Document Loader  ──► Raw text pages                   │
│         │                                                   │
│         ▼                                                   │
│  [2] Text Chunker     ──► 800-char chunks (150 overlap)    │
│         │                                                   │
│         ▼                                                   │
│  [3] Embedding Model  ──► 384-dim vectors (MiniLM-L6)      │
│  (Sentence Transformers, runs locally)                      │
│         │                                                   │
│         ▼                                                   │
│  [4] Chroma DB        ──► Persisted vector store           │
│         │                                                   │
│   Query time:                                               │
│         │                                                   │
│  User Question ──► Embed ──► Similarity Search             │
│                                    │                        │
│                                    ▼                        │
│                             Top-K Chunks                    │
│                                    │                        │
│                                    ▼                        │
│                          [5] LLM (Flan-T5)                 │
│                                    │                        │
│                                    ▼                        │
│                               Answer ✅                     │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start (Windows 11)

### Step 1 — Create a Virtual Environment

Open **PowerShell** or **CMD** in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

> If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### Step 2 — Install Dependencies

```powershell
pip install -r requirements.txt
```

> First run downloads ~500 MB of models (MiniLM + Flan-T5). They are cached locally afterward.

### Step 3 — Ingest Your Manual

Place your car manual (`manual.pdf` or `manual.txt`) in the project folder, then:

```powershell
# Ingest a PDF and start the query loop
python rag_app.py ingest manual.pdf

# Or ingest a plain-text file
python rag_app.py ingest manual.txt
```

A `chroma_db/` folder is created with your persisted vectors.

### Step 4 — Query Without Re-Ingesting

```powershell
python rag_app.py query
```

### Step 5 — Try the Sample Manual

A ready-to-use sample manual is included:

```powershell
python rag_app.py ingest sample_manual.txt
```

**Example questions to try:**
- `What type of fuel does the car use?`
- `How do I jump start the battery?`
- `What are the tyre pressure recommendations for a full load?`
- `When should I change the spark plugs?`
- `How does the adaptive cruise control work?`
- `What does a flashing red warning light mean?`

---

## OpenAI Variant (Better Answers)

If you have an OpenAI API key, the GPT-powered variant gives more fluent answers:

```powershell
# Set your API key
$env:OPENAI_API_KEY = "sk-..."

# Ingest
python rag_app_openai.py ingest manual.pdf

# Query
python rag_app_openai.py query
```

Costs: ~$0.001 per query (uses `gpt-4o-mini` + `text-embedding-3-small`).

---

## File Structure

```
car_manual_rag/
├── rag_app.py            ← Main app (offline, no API key needed)
├── rag_app_openai.py     ← OpenAI-powered variant
├── requirements.txt      ← Python dependencies
├── sample_manual.txt     ← Demo car manual (Apex X5 2024)
├── README.md             ← This file
└── chroma_db/            ← Created after first ingest (gitignore this)
```

---

## Configuration

Edit the constants at the top of `rag_app.py` to tune the system:

| Constant | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | 800 | Larger = more context per chunk, fewer chunks |
| `CHUNK_OVERLAP` | 150 | Higher = less info lost at chunk boundaries |
| `TOP_K` | 4 | More chunks retrieved = richer context, slower |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Swap for a larger model for better recall |
| `LLM_MODEL` | `google/flan-t5-base` | Swap for `flan-t5-large` for better answers |

---

## Troubleshooting

### ❌ `Failed to build installable wheels … tokenizers`

`tokenizers` is written in Rust. When no pre-built wheel exists for your Python version, pip tries to compile it from source — and fails because Rust isn't installed.

**Fix A — force pre-built binary (fastest)**
```powershell
pip install tokenizers --prefer-binary
pip install -r requirements.txt
```

**Fix B — upgrade pip + use binary flag for everything**
```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --prefer-binary
```

**Fix C — install Rust (if you want to compile from source)**
```powershell
# 1. Download and run rustup from https://rustup.rs
# 2. After install, restart your terminal, then:
pip install -r requirements.txt
```

**Fix D — mismatch between Python version and available wheel**  
`tokenizers==0.19.1` has pre-built wheels for Python 3.8–3.11.  
Check your version with `python --version`. If you're on 3.12+, try:
```powershell
pip install tokenizers==0.20.0 --prefer-binary
```
Then re-run `pip install -r requirements.txt`.

---

### ❌ `torch` install fails or takes forever

Install the CPU-only wheel directly from PyTorch's index (much smaller, more reliable):
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

### ❌ `ModuleNotFoundError` at runtime
Make sure your venv is active before running anything:
```powershell
.venv\Scripts\activate
```
You should see `(.venv)` at the start of your prompt.

---

### ❌ `chromadb` import errors or version conflicts
```powershell
pip install chromadb==0.4.24 --force-reinstall
```

---

### ⚠️ Slow first run
Models are downloading from HuggingFace (~500 MB total). Subsequent runs are instant — they're cached in `~/.cache/huggingface/`.

---

### ⚠️ Answers seem vague or generic
Flan-T5-base is intentionally small to run on any CPU. For better answers:
- Use the OpenAI variant (`rag_app_openai.py`)
- Or change `LLM_MODEL = "google/flan-t5-large"` in `rag_app.py` (needs ~3 GB RAM)

---

### ❌ PDF not loading
```powershell
pip install pypdf --upgrade
```

---

## How It Works — RAG Explained

1. **Ingestion**: The manual is split into 800-character chunks with 150-character overlap so no sentence is cut off at a boundary.
2. **Embedding**: Each chunk is converted to a 384-dimensional vector by MiniLM. Similar text produces similar vectors.
3. **Storage**: Vectors are stored in Chroma, a lightweight local vector database.
4. **Retrieval**: At query time, your question is embedded, and the 4 most similar chunks are retrieved via cosine similarity.
5. **Generation**: The retrieved chunks are prepended to the question as context, and Flan-T5 generates an answer grounded in that context.
