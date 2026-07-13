import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pypdf
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# 1. Load environment variables
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("CRITICAL ERROR: GEMINI_API_KEY is not set in your .env file!")

app = FastAPI(title="RAG Document Codex Engine — Gemini Edition")

# Explicit CORS handling to prevent pipeline routing blocks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the Gemini Client
client = genai.Client()

# Initialize Local Vector DB (Chroma)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="document_chunks")

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        pdf_reader = pypdf.PdfReader(file.file)
        full_text = ""
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
        
        if not full_text.strip():
            raise HTTPException(status_code=400, detail="PDF is empty or unscannable.")

        chunks = chunk_text(full_text)
        
        # Clear collection context reset
        global collection
        try:
            chroma_client.delete_collection("document_chunks")
        except:
            pass
        collection = chroma_client.get_or_create_collection(name="document_chunks")
        
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": file.filename} for _ in chunks]
        
        collection.add(
            ids=ids,
            documents=chunks,
            metadatas=metadatas
        )
        
        return {"status": "success", "chunks_processed": len(chunks), "filename": file.filename}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class QueryRequest(BaseModel):
    question: str

@app.post("/query")
async def query_document(request: QueryRequest):
    try:
        results = collection.query(
            query_texts=[request.question],
            n_results=4
        )
        
        retrieved_chunks = results['documents'][0]
        context = "\n---\n".join(retrieved_chunks)
        
        system_instruction = "You are a precise academic assistant. Answer the question using ONLY the provided context blocks. If the answer cannot be found in the context, say 'I cannot find that information in the uploaded document.'"
        prompt = f"Context:\n{context}\n\nQuestion: {request.question}"
        
        # FIXED: Explicit configuration targeting for newest google-genai structural format
        response = client.models.generate_content(
            model='gemini-3.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
            )
        )
        
        return {
            "answer": response.text if response.text else "No content returned from Gemini.",
            "sources": retrieved_chunks
        }
        
    except Exception as e:
        # Pushes error logs directly onto the uvicorn terminal console for debugging
        print(f"Backend Exception details: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

class CheatSheetRequest(BaseModel):
    pages: int

@app.post("/cheatsheet")
async def generate_cheatsheet(request: CheatSheetRequest):
    try:
        all_docs = collection.get()
        chunks = all_docs['documents']
        
        if not chunks:
            raise ValueError("No vector chunks found in collection storage.")

        step = max(1, len(chunks) // 15)
        summary_context = "\n".join(chunks[::step])
        
        page_constraint = "EXACTLY 1 page" if request.pages == 1 else "EXACTLY 2 pages"
        
        prompt = f"""You are creating a highly condensed, ultra-dense, print-ready cheat sheet from the provided document context.
        It MUST be tailored to fit perfectly within {page_constraint} when rendered in a standard 2-column study layout.
        
        Requirements:
        - Output Markdown format ONLY. No conversational text or preamble.
        - Start with `# [Title of Document]`
        - Followed by `*Course/Document Summary Study Guide*`
        - Use `## Section Headings` matching core logical divisions.
        - Use concise bullet points with key terms **bolded**.
        
        Context Data:
        {summary_context}
        """
        
        response = client.models.generate_content(
            model='gemini-3.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.4)
        )
        
        return {"cheatsheet": response.text if response.text else "Compilation missing."}
        
    except Exception as e:
        print(f"Backend CheatSheet Exception: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)