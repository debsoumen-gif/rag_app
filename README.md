# Soumen’s Hybrid RAG System (PDF + Audio + Semantic Search + BM25)

A full production‑grade Retrieval‑Augmented Generation (RAG) system that ingests
PDFs and MP3s, performs semantic chunking, builds FAISS + BM25 indexes, and
answers questions using a hybrid retrieval pipeline with an Ollama LLM backend.

---

## 🚀 Features

### 📄 PDF Ingestion
- Text extraction using **PyMuPDF**
- OCR fallback using **Tesseract**
- Sentence‑aware chunking
- Heading detection
- JSON output with metadata

### 🎧 Audio Ingestion
- Whisper transcription (GPU or CPU)
- Audio validation (duration + volume)
- FFmpeg repair + normalization
- WAV conversion (16kHz mono)
- JSON transcripts with timestamps

### 🔍 Hybrid Retrieval
- **FAISS** semantic search (gte‑large embeddings)
- **BM25** keyword search (rank‑bm25)
- Score normalization + hybrid fusion
- Optional reranking layer

### 🧠 RAG Pipeline
- Semantic chunking (paragraph‑aware)
- Local embeddings (`thenlper/gte-large`)
- Context builder with deduplication
- Dynamic prompt templates:
  - summary
  - bullet
  - compare
  - devotional
  - scholarly
  - simple
  - neutral

### 🌐 Web API (FastAPI)
- `/ask` endpoint for QA
- CORS enabled for frontend
- Ready for Render deployment

### 🖥 Frontend
- Minimal HTML/JS UI
- Sends questions to `/ask`
- Displays model answers

---

## 📁 Project Structure

