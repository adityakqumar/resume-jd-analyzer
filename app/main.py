"""
FastAPI application — production-grade REST API with:
  - Request ID tracking
  - Timing middleware
  - Structured error responses
  - Input validation
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import get_settings, logger
from app.parser import parse_resume, parse_text_input
from app.rag_pipeline import AnalysisResult, analyze_resume, analyze_resume_multi_jd
from app.skill_extractor import extract_skills, keyword_gap_analysis


# ──────────────────────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    logger.info("Resume Analyzer API starting…")
    settings = get_settings()
    logger.info(f"LLM: {settings.LLM_MODEL} | Embeddings: {settings.EMBEDDING_MODEL}")
    yield
    logger.info("Resume Analyzer API shutting down.")


app = FastAPI(
    title="Resume + JD Analyzer",
    description="Production RAG-powered resume analysis — skill gaps, match scoring, and improvement suggestions.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────
# Middleware — request ID + timing
# ──────────────────────────────────────────────────────────────

@app.middleware("http")
async def request_tracking_middleware(request: Request, call_next):
    """Add request ID and log request duration."""
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start_time = time.time()

    logger.info(f"[{request_id}] {request.method} {request.url.path}")

    try:
        response = await call_next(request)
        duration = time.time() - start_time
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time"] = f"{duration:.3f}s"
        logger.info(f"[{request_id}] → {response.status_code} in {duration:.3f}s")
        return response
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"[{request_id}] → ERROR in {duration:.3f}s: {e}")
        raise


# ──────────────────────────────────────────────────────────────
# Structured error response
# ──────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str = ""


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    request_id = getattr(request.state, "request_id", "unknown")
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=f"HTTP {exc.status_code}",
            detail=str(exc.detail),
            request_id=request_id,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"[{request_id}] Unhandled: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail="An unexpected error occurred. Check server logs.",
            request_id=request_id,
        ).model_dump(),
    )


# ──────────────────────────────────────────────────────────────
# Request / Response models
# ──────────────────────────────────────────────────────────────

class SkillsRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Text to extract skills from")


class KeywordGapRequest(BaseModel):
    resume_text: str = Field(..., min_length=10, description="Resume text")
    jd_text: str = Field(..., min_length=10, description="Job description text")


class MultiJDRequest(BaseModel):
    resume_text: str = Field(..., min_length=10, description="Resume text")
    jd_texts: list[str] = Field(
        ...,
        min_length=2,
        max_length=10,
        description="2–10 job description texts",
    )


class HealthResponse(BaseModel):
    status: str
    version: str
    model: str
    embedding_model: str
    structured_output: bool


class SkillsResponse(BaseModel):
    skills: list[str]
    count: int


class KeywordGapResponse(BaseModel):
    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]


# ──────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check with config details."""
    settings = get_settings()
    return HealthResponse(
        status="healthy",
        version="2.0.0",
        model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        structured_output=settings.USE_STRUCTURED_OUTPUT,
    )


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(
    resume: UploadFile = File(..., description="Resume PDF file"),
    jd_text: str = Form(..., description="Job description text", min_length=10),
):
    """
    Analyze a resume PDF against a job description.
    Returns structured analysis with retry logic and graceful degradation.
    """
    try:
        if not resume.filename or not resume.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

        file_bytes = await resume.read()
        if len(file_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")
        if len(file_bytes) > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="File too large. Max 10MB.")

        resume_text = parse_resume(file_bytes)
        jd_clean = parse_text_input(jd_text)

        result = analyze_resume(resume_text, jd_clean)
        return result

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze-text", response_model=AnalysisResult)
async def analyze_text(request: KeywordGapRequest):
    """Analyze resume text (not PDF) against a job description."""
    try:
        resume_text = parse_text_input(request.resume_text)
        jd_clean = parse_text_input(request.jd_text)
        result = analyze_resume(resume_text, jd_clean)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Text analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/extract-skills", response_model=SkillsResponse)
async def extract_skills_endpoint(request: SkillsRequest):
    """Extract technical skills from text."""
    try:
        text = parse_text_input(request.text)
        skills = extract_skills(text)
        return SkillsResponse(skills=sorted(skills), count=len(skills))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/keyword-gap", response_model=KeywordGapResponse)
async def keyword_gap(request: KeywordGapRequest):
    """Compare skills between resume and JD text."""
    try:
        resume_text = parse_text_input(request.resume_text)
        jd_text = parse_text_input(request.jd_text)
        gap = keyword_gap_analysis(resume_text, jd_text)
        return KeywordGapResponse(**gap)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/multi-jd-compare")
async def multi_jd_compare(request: MultiJDRequest):
    """Compare a resume against multiple JDs."""
    try:
        resume_text = parse_text_input(request.resume_text)
        jd_texts = [parse_text_input(jd) for jd in request.jd_texts]
        results = analyze_resume_multi_jd(resume_text, jd_texts)
        return {"comparisons": results}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Multi-JD comparison failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")
