# 📄 Resume + JD Analyzer (RAG)

A **Retrieval-Augmented Generation** system that compares resumes with job descriptions to provide skill gap analysis, match scoring, ATS compatibility checks, and AI-powered bullet point improvements.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                        │
│   Upload PDF │ Paste JD │ View Results │ Download Report    │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────────────────┐
│                  FastAPI Backend                             │
│  /analyze  /extract-skills  /keyword-gap  /multi-jd-compare │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
   ┌─────────┐  ┌───────────┐  ┌──────────┐
   │ Parser  │  │ Embeddings│  │   Skill  │
   │ (pypdf) │  │(FAISS +   │  │Extractor │
   │         │  │ HuggingFace│  │(regex +  │
   └────┬────┘  │  or OpenAI)│  │ keywords)│
        │       └─────┬─────┘  └────┬─────┘
        │             │             │
        └──────┬──────┘─────────────┘
               ▼
        ┌─────────────┐
        │ RAG Pipeline│
        │ (LangChain +│
        │  OpenAI LLM)│
        └──────┬──────┘
               ▼
        JSON Analysis Result
```

## 📁 Project Structure

```
/app
   __init__.py
   config.py           # Settings, env loading, logging
   parser.py           # PDF text extraction & cleaning
   embeddings.py       # FAISS vector store, text chunking
   skill_extractor.py  # Keyword/skill extraction
   rag_pipeline.py     # RAG chain: retrieval + LLM analysis
   evaluator.py        # Evaluation metrics
   main.py             # FastAPI REST API
   streamlit_app.py    # Streamlit UI
/data
   /sample_resumes     # 5 sample resumes
   /sample_jds         # 5 sample JDs
   ground_truth.json   # Expected skills per resume
/tests
   test_parser.py
   test_skill_extractor.py
   test_rag_pipeline.py
.env.example
requirements.txt
Dockerfile
README.md
```

## 🚀 Setup

### 1. Clone and install

```bash
cd "Resume + JD Analyzer"
python -m venv venv
source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run the application

**FastAPI backend:**
```bash
uvicorn app.main:app --reload --port 8000
```

**Streamlit frontend (separate terminal):**
```bash
streamlit run app/streamlit_app.py
```

### 4. Run tests

```bash
python -m pytest tests/ -v
```

---

## 🐳 Docker

```bash
docker build -t resume-analyzer .
docker run -p 8000:8000 -p 8501:8501 --env-file .env resume-analyzer
```

---

## ☁️ Streamlit Cloud Deployment

1. Push repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file: `app/streamlit_app.py`
5. Add `OPENAI_API_KEY` in Secrets settings
6. Deploy

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/analyze` | POST | Upload PDF + JD text → full analysis |
| `/analyze-text` | POST | Resume text + JD text → full analysis |
| `/extract-skills` | POST | Extract skills from text |
| `/keyword-gap` | POST | Compare resume vs JD keywords |
| `/multi-jd-compare` | POST | Compare one resume against multiple JDs |

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required for LLM analysis |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model (free) or `text-embedding-ada-002` |
| `LLM_MODEL` | `gpt-3.5-turbo` | OpenAI model for analysis |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 📊 Features

- **Skill Gap Analysis** — Identifies matched, missing, and extra skills
- **Match Percentage** — Overall resume-JD fit score
- **ATS Compatibility Score** — How ATS-friendly the resume is
- **Resume Bullet Enhancement** — AI-rewritten bullets with quantified achievements
- **Explainability Layer** — Shows which resume section matched which JD requirement
- **Multi-Job Comparison** — Compare one resume against multiple JDs
- **Downloadable Reports** — JSON analysis and improved bullet text files

---

## 📜 License

MIT
