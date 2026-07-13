# 🚀 GroqLPU Core

**A High-Speed Retrieval-Augmented Generation (RAG) Platform for Academic Learning**

GroqLPU Core is a Retrieval-Augmented Generation (RAG) application designed to help students study more efficiently using their own academic materials. Instead of relying on a language model's general knowledge, the application retrieves relevant information directly from uploaded lecture notes and uses that context to generate accurate, grounded responses.

The project was built to address two common challenges faced by students:

* Quickly finding answers buried inside lengthy lecture notes.
* Creating concise revision materials before examinations.

By combining document retrieval with Groq's ultra-low latency inference, GroqLPU Core delivers near real-time responses while ensuring answers remain grounded in the uploaded documents.

---

# 📖 Table of Contents

* Overview
* Features
* Motivation
* System Architecture
* Technology Stack
* Project Structure
* How It Works
* Installation
* Running the Application
* API Overview
* RAG Pipeline
* Design Decisions
* Current Limitations
* Future Improvements
* Screenshots
* License

---

# 📚 Overview

Traditional AI chatbots answer questions primarily from their pretrained knowledge. While this is useful for general questions, it becomes problematic when studying because:

* Lecture content differs across universities.
* Professors emphasize different concepts.
* Hallucinated information can lead to incorrect revision.

GroqLPU Core solves this problem using Retrieval-Augmented Generation (RAG).

Instead of asking the language model to remember everything, the application:

1. Reads uploaded lecture notes.
2. Splits the notes into manageable chunks.
3. Stores those chunks inside a vector database.
4. Retrieves only the most relevant sections for each query.
5. Sends the retrieved context to the LLM.
6. Generates answers strictly based on the retrieved material.

This approach significantly improves factual accuracy while reducing hallucinations.

---

# ✨ Features

## 📄 PDF Upload & Processing

* Upload lecture notes in PDF format
* Automatic text extraction
* Handles multi-page lecture slides
* Preserves document flow for semantic retrieval

---

## 🔍 Retrieval-Augmented Chat

Students can ask natural language questions such as:

* "Explain Dijkstra's Algorithm."
* "What is Bellman-Ford used for?"
* "Summarize Lecture 5."
* "What are the assumptions behind linear regression?"

Instead of searching manually through hundreds of pages, the application retrieves the most relevant sections before generating an answer.

---

## 📝 Dynamic Cheat Sheet Generator

One of the core features of the project is automatic study guide generation.

Users can generate:

* 1-page revision sheets
* 2-page revision sheets

The application compresses the lecture content into concise, high-density notes suitable for last-minute revision while maintaining readability and logical organization.

Unlike generic summarization, the prompt explicitly constrains the model to fit within the requested page limit.

---

## ⚡ High-Speed Inference with Groq

The project uses Groq's inference platform running **Llama 3.3 70B Versatile**.

Benefits include:

* Extremely low response latency
* Fast iterative questioning
* Smooth conversational experience
* Minimal waiting time during revision sessions

Fast responses encourage students to ask follow-up questions and interact naturally with the material.

---

## 📚 Source-Grounded Responses

Responses are generated only from retrieved document chunks.

This helps:

* Reduce hallucinations
* Improve factual consistency
* Keep explanations aligned with lecture content

---

# 💡 Motivation

Students often spend more time searching through lecture notes than actually learning.

Large lecture PDFs can exceed hundreds of pages, making revision inefficient.

GroqLPU Core aims to improve this workflow by providing:

* Instant semantic search
* Interactive explanations
* Automatically generated revision notes
* Efficient exam preparation

Instead of replacing lecture notes, the application transforms them into an intelligent study assistant.

---

# 🏗️ System Architecture

```
                 Academic PDF
                      │
                      ▼
          Text Extraction (PyPDF)
                      │
                      ▼
       Recursive Character Splitting
        (1000-character overlap chunks)
                      │
                      ▼
        ChromaDB Vector Storage
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
  Chat Query                  Cheat Sheet Request
        │                           │
        ▼                           ▼
Similarity Search           Retrieve Relevant Chunks
        │                           │
        └─────────────┬─────────────┘
                      ▼
            Prompt Construction
                      │
                      ▼
         Groq Llama-3.3-70B-Versatile
                      │
                      ▼
          Markdown Response Output
```

---

# ⚙️ Technology Stack

| Component             | Technology              |
| --------------------- | ----------------------- |
| Frontend              | HTML5, CSS3, JavaScript |
| Backend               | FastAPI                 |
| Language              | Python                  |
| PDF Parsing           | PyPDF                   |
| Vector Database       | ChromaDB                |
| Environment Variables | python-dotenv           |
| LLM Provider          | Groq                    |
| Model                 | Llama-3.3-70B-Versatile |

---

# 📂 Project Structure

```
groqlpu-core/
│
├── app.py
├── index.html
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── chroma_db/
│
└── uploads/
```

### app.py

Implements the FastAPI backend, PDF processing pipeline, ChromaDB integration, retrieval logic, and Groq API communication.

### index.html

Simple frontend interface allowing users to:

* Upload lecture notes
* Chat with uploaded documents
* Generate revision sheets
* Display markdown responses

### chroma_db/

Stores the persistent local vector database generated after document ingestion.

### uploads/

Temporary storage for uploaded PDF files.

---

# 🔄 How the RAG Pipeline Works

## Step 1 — PDF Upload

Users upload a lecture note or textbook in PDF format.

---

## Step 2 — Text Extraction

PyPDF extracts all readable text from the document.

---

## Step 3 — Chunking

The extracted text is divided into overlapping chunks using recursive character splitting.

Chunking improves retrieval accuracy because semantic search performs better on focused passages than entire documents.

---

## Step 4 — Vector Embedding

Each chunk is stored in ChromaDB.

Instead of keyword matching, the application performs semantic similarity search.

---

## Step 5 — Retrieval

When the user asks a question:

* the question is embedded,
* similar chunks are retrieved,
* the top matching chunks become context.

---

## Step 6 — Prompt Construction

Retrieved context is inserted into a carefully structured prompt.

The model is instructed to answer using only the provided information.

---

## Step 7 — Response Generation

Groq processes the prompt using Llama 3.3 70B Versatile and returns a formatted markdown response.

---

# 🚀 Installation

## 1. Clone Repository

```bash
git clone <repository-url>

cd groqlpu-core
```

---

## 2. Create Virtual Environment

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

Mac/Linux

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install fastapi uvicorn groq chromadb pypdf python-dotenv python-multipart
```

---

## 4. Configure Environment Variables

Create a `.env` file.

```text
GROQ_API_KEY=your_groq_api_key
```

---

## 5. Run Backend

```bash
python app.py
```

or

```bash
uvicorn app:app --reload
```

---

## 6. Launch Frontend

Open `index.html` in your preferred browser.

---

# 📡 API Overview

## POST `/upload`

Uploads and processes a PDF.

---

## POST `/chat`

Accepts a user query.

Returns an answer generated from retrieved document context.

---

## POST `/cheatsheet`

Generates either a one-page or two-page revision guide based on the uploaded material.

---

# 🧠 Design Decisions

## Why RAG?

Without retrieval, language models rely heavily on pretrained knowledge, which may not align with course-specific content.

RAG allows the application to:

* retrieve relevant lecture material,
* reduce hallucinations,
* improve factual consistency,
* provide answers tailored to the uploaded documents.

---

## Why ChromaDB?

ChromaDB provides:

* lightweight deployment
* local persistence
* efficient semantic similarity search
* simple Python integration

making it well suited for academic document retrieval.

---

## Why Groq?

The application emphasizes rapid interaction.

Students frequently ask multiple follow-up questions while studying.

Groq's low-latency inference allows responses to be generated almost instantly, creating a smoother learning experience compared to traditional inference providers.

---

# ⚠️ Current Limitations

The current implementation is intended as a proof of concept and has several limitations.

* Supports one uploaded document at a time.
* Does not maintain separate course collections.
* Retrieval quality depends on extracted PDF text.
* Image-based PDFs require OCR before ingestion.
* Generated cheat sheets may still require minor formatting adjustments.

---

# 🚀 Future Improvements

## 📚 Multi-File Upload

Support uploading an entire semester's worth of lecture notes simultaneously.

```
Lecture 1
Lecture 2
Lecture 3
Tutorial Notes
Textbook
        │
        ▼
Unified Course Collection
```

Students will no longer need to upload documents individually before asking questions.

---

## 🏷 Metadata Filtering

Each uploaded document will include metadata such as:

* course code
* lecture number
* tutorial
* textbook chapter
* semester

This enables targeted retrieval from specific sources.

---

## 🧩 Cross-Lecture Retrieval

Future versions will retrieve concepts spanning multiple lectures, allowing students to ask questions such as:

> "Compare DFS from Week 3 with Dijkstra's Algorithm from Week 8."

---

## 📄 Intelligent Semester Cheat Sheets

Rather than summarizing a single PDF, future versions will generate comprehensive one-page or two-page revision sheets that combine content from multiple lecture notes into a unified study guide for an entire course.

---

## 📈 Improved Ranking

Potential future enhancements include:

* reranking retrieved chunks
* hybrid keyword + semantic search
* metadata-aware retrieval
* adaptive chunk sizing

to further improve answer relevance.

---

# 📸 Screenshots

Add screenshots of:

* Upload interface
* Chat interface
* Generated cheat sheet
* Example conversation
* Print-ready study guide

---

# 🎯 Learning Outcomes

This project demonstrates practical implementation of:

* Retrieval-Augmented Generation (RAG)
* Semantic Search
* Vector Databases
* FastAPI Backend Development
* Prompt Engineering
* LLM Integration
* Document Processing
* Information Retrieval
* AI-assisted Educational Tools

---

# 📄 License

This project is intended for educational purposes. Feel free to modify and extend it for academic or personal learning.
