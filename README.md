# ImmigrationIQ 🏛

> A production-grade RAG system for USCIS immigration documents.
> Ask questions, get cited answers grounded in official docs.

**Live Demo:** [your-vercel-url.vercel.app](https://your-vercel-url.vercel.app)  
**API Docs:** [your-render-url.onrender.com/docs](https://your-render-url.onrender.com/docs)

---

## What This Is

ImmigrationIQ is a full-stack Retrieval-Augmented Generation (RAG) application built to demonstrate production AI engineering skills. It answers U.S. immigration questions by retrieving relevant passages from USCIS official documents and generating cited, grounded answers using Claude.

This is **Phase 1 of 3** in a portfolio project series:
- ✅ **Phase 1** — End-to-end RAG with hybrid retrieval + citations *(this)*
- 🔜 **Phase 2** — Cross-encoder re-ranking + citation enforcement
- 🔜 **Phase 3** — RAGAS evaluation pipeline + CI gating

---

## Architecture

```
User (React UI)
      │
      ▼
FastAPI Backend
      │
  ┌───┴────────────────┐
  ▼                    ▼
Hybrid Retrieval    Claude API
(BM25 + ChromaDB)   (Answer + Citations)
      │
  ┌───┴──────────┐
  ▼              ▼
ChromaDB      BM25 Index
(embeddings)  (keyword)
      │
  Re-ranker
(cross-encoder)
```

**Key design decisions:**
- **Hybrid retrieval** (BM25 + vector): BM25 handles exact keyword matches (form numbers like "I-485"), vector search handles semantic meaning ("how do I get a green card")
- **Cross-encoder re-ranking**: Initial retrieval casts a wide net (top 10), re-ranker picks the 4 most relevant — consistently improves precision
- **Citation enforcement**: System prompt instructs the LLM to refuse if context doesn't support the answer — no hallucinations
- **Chunking with overlap**: 600-token chunks with 100-token overlap so no sentence is lost at a boundary

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Axios, React Markdown |
| Backend | Python, FastAPI, Uvicorn |
| Orchestration | LangChain |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Keyword Search | BM25Okapi (rank-bm25) |
| Re-ranking | CrossEncoder (ms-marco-MiniLM-L-6-v2) |
| LLM | Anthropic Claude API |
| PDF Parsing | PyPDF |
| Deploy (frontend) | Vercel |
| Deploy (backend) | Render |

---

## Local Setup

### Prerequisites
- Python 3.10+
- Node.js 18+
- An Anthropic API key ([get one here](https://console.anthropic.com))

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# Add USCIS PDFs to backend/data/docs/
# Download from https://www.uscis.gov/forms

uvicorn main:app --reload
# API is live at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### Ingest documents

```bash
# Option 1: via API (after placing PDFs in data/docs/)
curl -X POST http://localhost:8000/api/ingest/local

# Option 2: upload via the UI (sidebar → "+ Add Documents")

# Option 3: Python script
python -c "from app.core.ingestion import ingest_documents; ingest_documents(force=True)"
```

### Frontend

```bash
cd frontend
npm install
npm start
# App is live at http://localhost:3000
```

---

## Deploying to Production

### Backend → Render

1. Push the `backend/` folder to a GitHub repo
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your repo, set root directory to `backend/`
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Add environment variable: `ANTHROPIC_API_KEY=sk-ant-...`
7. Deploy — note your URL (e.g. `https://immigrationiq-api.onrender.com`)

### Frontend → Vercel

1. Push the `frontend/` folder to a GitHub repo
2. Go to [vercel.com](https://vercel.com) → New Project → Import repo
3. Add environment variable:
   `REACT_APP_API_URL=https://immigrationiq-api.onrender.com/api`
4. Deploy

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check status + collection size |
| POST | `/api/query` | Ask a question, get cited answer |
| POST | `/api/ingest` | Upload PDF files |
| POST | `/api/ingest/local` | Ingest PDFs already in `data/docs/` |

### Example query

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What documents are required for Form I-485?"}'
```

```json
{
  "answer": "Based on the USCIS instructions, Form I-485 requires...\n\n[Source: i-485instr.pdf, chunk #12]",
  "citations": [
    {
      "source": "i-485instr.pdf",
      "chunk_index": 12,
      "preview": "Supporting documents include...",
      "rerank_score": 4.821,
      "retrieval_method": "vector"
    }
  ],
  "chunks_used": 4,
  "model": "claude-opus-4-5"
}
```

---

## Suggested USCIS PDFs to Download

Get these free from [uscis.gov/forms](https://www.uscis.gov/forms):

| Form | Description |
|---|---|
| I-485 Instructions | Adjustment of Status (Green Card) |
| I-130 Instructions | Petition for Alien Relative |
| I-765 Instructions | Employment Authorization (EAD) |
| N-400 Instructions | Application for Naturalization |
| I-129 Instructions | H-1B Petition |
| I-131 Instructions | Travel Document |

---

## Project Structure

```
immigrationiq/
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # FastAPI endpoints
│   │   ├── core/
│   │   │   ├── config.py          # Settings (env vars)
│   │   │   ├── ingestion.py       # PDF → chunks → ChromaDB
│   │   │   ├── retrieval.py       # Hybrid BM25 + vector + re-rank
│   │   │   └── rag_chain.py       # LLM call + citation enforcement
│   │   └── models/schemas.py      # Pydantic request/response models
│   ├── data/
│   │   ├── docs/                  # Put your PDFs here
│   │   └── chroma/                # ChromaDB persisted index
│   ├── main.py                    # FastAPI app entry
│   ├── requirements.txt
│   └── render.yaml                # Render deployment config
└── frontend/
    ├── src/
    │   ├── App.js                 # Main React app
    │   └── App.css                # Styles
    ├── public/index.html
    ├── package.json
    └── vercel.json                # Vercel deployment config
```

---

## What's Next (Phase 2 & 3)

- [ ] RAGAS evaluation dataset (50 Q&A pairs)
- [ ] Offline eval script measuring faithfulness + answer relevance
- [ ] GitHub Actions CI: eval runs on every PR, fails if quality drops
- [ ] Prompt versioning in config files
- [ ] Latency tracking per request (retrieval / rerank / LLM)
- [ ] LangFuse observability integration

---

## Author

Built by [Your Name] as part of an AI engineering portfolio.  
Inspired by production RAG patterns used at enterprise AI teams.
