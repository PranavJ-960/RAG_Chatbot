"""
GroqLPU RAG backend.

Endpoints:
  POST /upload      -> multipart file upload (PDF). Parses, chunks, indexes it.
  POST /query        -> { "question": str } -> retrieves relevant chunks across
                         ALL uploaded docs, asks Groq, returns an answer.
  POST /cheatsheet    -> { "pages": int, "focus": str|null, "sources": [str]|null }
                         Builds a condensed study sheet, optionally scoped to
                         specific uploaded filenames and steered by free-text
                         "focus" instructions.

Run:
  pip install fastapi uvicorn python-multipart pypdf scikit-learn groq python-dotenv
  Create a .env file in this directory containing: GROQ_API_KEY=your_key_here
  uvicorn backend:app --reload --port 8000
"""

import os
import uuid
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from groq import Groq
except ImportError:  # pragma: no cover
    Groq = None

load_dotenv()  # reads .env in the current working directory into os.environ

# ---------------------------------------------------------------------------
# App + client setup
# ---------------------------------------------------------------------------

app = FastAPI(title="GroqLPU RAG Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY) if (Groq and GROQ_API_KEY) else None
MODEL_NAME = "llama-3.3-70b-versatile"

CHUNK_WORDS = 250
CHUNK_OVERLAP_WORDS = 40
TOP_K = 6

# ---------------------------------------------------------------------------
# In-memory store
# Each chunk: { "id": str, "source": filename, "chunk_index": int, "text": str }
# A fresh TF-IDF index is rebuilt after every upload. Swap this for a real
# vector DB (pgvector, Chroma, Pinecone, etc.) if you need persistence or scale.
# ---------------------------------------------------------------------------

CHUNKS: List[dict] = []
_vectorizer: Optional[TfidfVectorizer] = None
_doc_matrix = None


def _rebuild_index():
    global _vectorizer, _doc_matrix
    if not CHUNKS:
        _vectorizer, _doc_matrix = None, None
        return
    _vectorizer = TfidfVectorizer(stop_words="english")
    _doc_matrix = _vectorizer.fit_transform([c["text"] for c in CHUNKS])


def _chunk_text(text: str, source: str) -> List[dict]:
    words = text.split()
    chunks = []
    start = 0
    idx = 0
    while start < len(words):
        end = start + CHUNK_WORDS
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append({
            "id": str(uuid.uuid4()),
            "source": source,
            "chunk_index": idx,
            "text": " ".join(chunk_words),
        })
        idx += 1
        start = end - CHUNK_OVERLAP_WORDS  # overlap for context continuity
    return chunks


def _retrieve(query: str, k: int, sources: Optional[List[str]] = None) -> List[dict]:
    """Return top-k chunks by TF-IDF cosine similarity, optionally scoped to
    a subset of source filenames."""
    pool = CHUNKS if not sources else [c for c in CHUNKS if c["source"] in sources]
    if not pool:
        return []

    # Score against the full index, then filter to the pool, to reuse one vectorizer.
    if _vectorizer is None:
        return pool[:k]

    q_vec = _vectorizer.transform([query])
    sims = cosine_similarity(q_vec, _doc_matrix)[0]
    scored = list(zip(CHUNKS, sims))
    scored = [(c, s) for c, s in scored if (not sources or c["source"] in sources)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:k]]


def _call_groq(system_prompt: str, user_prompt: str) -> str:
    if groq_client is None:
        raise HTTPException(
            status_code=500,
            detail="Groq client not configured. Set GROQ_API_KEY.",
        )
    try:
        resp = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception as e:  # pragma: no cover
        print(f"[Groq error] {type(e).__name__}: {e}")  # shows up in the uvicorn terminal
        raise HTTPException(status_code=502, detail=f"Groq inference failed: {e}")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str


class CheatsheetRequest(BaseModel):
    pages: int = 1
    focus: Optional[str] = None
    sources: Optional[List[str]] = None  # filenames to scope to; None/[] = all docs


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if file.content_type != "application/pdf" and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        reader = PdfReader(file.file)
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse PDF: {e}")

    if not full_text.strip():
        raise HTTPException(status_code=400, detail="No extractable text found in PDF.")

    new_chunks = _chunk_text(full_text, source=file.filename)
    CHUNKS.extend(new_chunks)
    _rebuild_index()

    return {"filename": file.filename, "chunks_processed": len(new_chunks)}


@app.post("/query")
async def query(req: QueryRequest):
    if not CHUNKS:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload a PDF first.")

    relevant = _retrieve(req.question, k=TOP_K)
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']} | chunk {c['chunk_index']}]\n{c['text']}" for c in relevant
    )

    system_prompt = (
        "You are a precise research assistant. Answer strictly using the "
        "provided context. If the answer isn't in the context, say so plainly. "
        "Cite the source filename when relevant."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {req.question}"

    answer = _call_groq(system_prompt, user_prompt)
    return {"answer": answer, "sources_used": sorted({c["source"] for c in relevant})}


@app.post("/cheatsheet")
async def cheatsheet(req: CheatsheetRequest):
    if not CHUNKS:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload a PDF first.")

    sources = req.sources or None
    pool = [c for c in CHUNKS if not sources or c["source"] in sources]
    if not pool:
        raise HTTPException(status_code=400, detail="None of the requested sources are indexed.")

    # If the user gave focus instructions, use them as the retrieval query too,
    # so we pull the chunks most relevant to what they actually want emphasized.
    if req.focus:
        pool = _retrieve(req.focus, k=min(len(pool), 40), sources=sources) or pool

    context = "\n\n---\n\n".join(
        f"[Source: {c['source']} | chunk {c['chunk_index']}]\n{c['text']}" for c in pool
    )

    focus_clause = (
        f"The user wants the sheet focused specifically on: {req.focus}\n"
        "Prioritize this over generic full-document coverage — omit material "
        "that doesn't serve this focus, even if it appears in the source."
        if req.focus else
        "No specific focus was given — cover the most important, exam-relevant "
        "material across the whole document."
    )

    system_prompt = (
        "You are an expert study-guide writer. Produce a dense, well-organized "
        "cheat sheet in Markdown using '#' for the title, '##' for section "
        "headers, '**bold**' for key terms, and '-' bullet lists for facts. "
        f"The output must fit comfortably on {req.pages} page(s) when printed "
        "in a 2-column layout — be concise, use fragments over full sentences "
        "where possible, and cut anything non-essential."
    )
    user_prompt = f"{focus_clause}\n\nSource material:\n{context}"

    sheet_md = _call_groq(system_prompt, user_prompt)
    return {"cheatsheet": sheet_md, "sources_used": sorted({c["source"] for c in pool})}


@app.get("/health")
async def health():
    return {"status": "ok", "documents_indexed": len({c["source"] for c in CHUNKS}), "chunks": len(CHUNKS)}