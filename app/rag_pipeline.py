"""
RAG pipeline — production-grade resume-JD analysis with:
  - Advanced prompt engineering (persona grounding, structured CoT, few-shot, negative constraints)
  - Structured JSON output via Pydantic-generated schema + OpenAI function calling / JSON mode
  - Retry logic with circuit breaker, exponential backoff + jitter, JSON repair
  - Graceful degradation on LLM failure
  - Full retry telemetry per call
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, get_settings, logger
from app.embeddings import build_faiss_index, chunk_text, get_embedding_model, query_faiss
from app.retry import (
    CircuitBreakerOpenError,
    RetryTelemetry,
    call_with_retry,
    get_circuit_breaker,
    repair_json,
)
from app.skill_extractor import keyword_gap_analysis


# ──────────────────────────────────────────────────────────────
# Pydantic models — structured output schema
# ──────────────────────────────────────────────────────────────

class SectionMatch(BaseModel):
    """Maps a JD requirement to the resume section that matches it."""
    jd_requirement: str = Field(description="Specific requirement extracted from the JD")
    resume_section: str = Field(description="Resume text that addresses this requirement")
    similarity_score: float = Field(
        description="How well the resume section addresses this requirement (0.0–1.0)",
        ge=0.0, le=1.0,
    )


class AnalysisResult(BaseModel):
    """Full structured analysis returned by the RAG pipeline."""
    match_percentage: float = Field(
        description="Overall match percentage between resume and JD (0–100)",
        ge=0.0, le=100.0,
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Technical skills present in BOTH resume and JD",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Skills required by JD but NOT found in the resume",
    )
    extra_skills: list[str] = Field(
        default_factory=list,
        description="Skills in the resume not mentioned in the JD",
    )
    recommended_improvements: list[str] = Field(
        default_factory=list,
        description="Specific, actionable improvement suggestions",
    )
    improved_resume_bullets: list[str] = Field(
        default_factory=list,
        description="ATS-optimized rewritten bullet points with quantified achievements",
    )
    ats_compatibility_score: float = Field(
        default=0.0,
        description="ATS compatibility score (0–100)",
        ge=0.0, le=100.0,
    )
    confidence_score: float = Field(
        default=0.0,
        description="Model confidence in the analysis (0.0–1.0)",
        ge=0.0, le=1.0,
    )
    section_matches: list[SectionMatch] = Field(
        default_factory=list,
        description="Detailed mapping of JD requirements to resume sections",
    )
    reasoning: str = Field(
        default="",
        description="Chain-of-thought reasoning behind the analysis",
    )
    retry_count: int = Field(
        default=0,
        description="Number of LLM retries needed (0 = success on first attempt)",
    )
    prompt_version: str = Field(
        default="v2",
        description="Version of the prompt template used",
    )

    @field_validator("match_percentage", "ats_compatibility_score", mode="before")
    @classmethod
    def clamp_percentage(cls, v: Any) -> float:
        """Clamp percentage values to valid 0–100 range."""
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(100.0, v))

    @field_validator("confidence_score", mode="before")
    @classmethod
    def clamp_confidence(cls, v: Any) -> float:
        """Clamp confidence to valid 0–1 range."""
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, v))


# ──────────────────────────────────────────────────────────────
# Auto-generated OpenAI function schema from Pydantic
# ──────────────────────────────────────────────────────────────

def _build_function_schema() -> dict:
    """
    Auto-generate the OpenAI function calling schema from the Pydantic model.

    This ensures the schema is always in sync with AnalysisResult fields.
    We exclude internal-only fields (retry_count, prompt_version) since
    those are set by the pipeline, not the LLM.
    """
    # Get auto-generated JSON schema from Pydantic
    full_schema = AnalysisResult.model_json_schema()

    # Remove pipeline-internal fields that the LLM should NOT generate
    internal_fields = {"retry_count", "prompt_version"}
    properties = {
        k: v for k, v in full_schema.get("properties", {}).items()
        if k not in internal_fields
    }

    # Ensure reasoning is always required (forces CoT)
    required = [
        k for k in properties.keys()
        if k in {"reasoning", "match_percentage", "matched_skills", "missing_skills",
                  "recommended_improvements", "improved_resume_bullets",
                  "ats_compatibility_score", "confidence_score", "section_matches"}
    ]

    return {
        "name": "submit_resume_analysis",
        "description": (
            "Submit the structured analysis comparing a resume against a job description. "
            "You MUST fill the 'reasoning' field FIRST with step-by-step analysis before "
            "filling other fields."
        ),
        "parameters": {
            "type": "object",
            "required": required,
            "properties": properties,
            # Propagate nested definitions (e.g., SectionMatch)
            **({"$defs": full_schema["$defs"]} if "$defs" in full_schema else {}),
        },
    }


ANALYSIS_FUNCTION_SCHEMA = _build_function_schema()


# ──────────────────────────────────────────────────────────────
# Prompt templates — v2 production prompt engineering
# ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are **ResumeGPT v2**, a career intelligence system combining the expertise of:
- A **senior technical recruiter** with 15 years at FAANG companies
- An **ATS (Applicant Tracking System) engineer** who designed keyword-matching algorithms
- A **professional resume writer** certified by NRWA and PARWCC

## Your Analysis Methodology (follow this exact order)

### Stage 1: Requirement Decomposition
Parse the JD into discrete, testable requirements. Classify each as:
- **MUST-HAVE** (explicitly stated as "required", appears in first 3 bullets, or mentioned multiple times)
- **NICE-TO-HAVE** (stated as "preferred", "bonus", "plus", or appears only once in lower sections)

### Stage 2: Resume-to-Requirement Mapping
For EACH requirement identified in Stage 1:
- Find the BEST matching resume section (quote the exact text)
- If no match exists, explicitly state "NO MATCH FOUND"
- Rate similarity 0.0–1.0 based on: exact keyword match (0.9+), related technology (0.5–0.8), transferable skill (0.2–0.4), no match (0.0)

### Stage 3: Quantitative Scoring
Calculate match_percentage using this formula:
- Sum of (requirement_weight × similarity_score) / Sum of (requirement_weight)
- MUST-HAVE requirements have weight = 2.0
- NICE-TO-HAVE requirements have weight = 1.0
- Scale to 0–100

### Stage 4: Skill Gap Analysis
- **matched_skills**: Only include skills where the EXACT term (or its standard alias) appears in BOTH documents
- **missing_skills**: Skills in JD but genuinely absent from resume (not just differently worded)
- **extra_skills**: Skills in resume with no JD mention

### Stage 5: ATS Compatibility Assessment
Score 0–100 based on these factors (each worth up to 20 points):
1. Keyword density: JD keywords found in resume ÷ total JD keywords × 20
2. Standard section headings: (Experience, Education, Skills, Projects, Summary) → +4 each
3. Format compatibility: No tables, graphics, columns → +20, else deduct
4. Date consistency: Consistent MM/YYYY or YYYY format → +20, mixed → +10
5. Action verbs: Percentage of bullets starting with strong action verbs × 20

### Stage 6: Improvement Generation
Each suggestion MUST follow this template:
"[SECTION: {section_name}] {specific_action} to address {JD_requirement}. Example: '{concrete_example}'"

### Stage 7: Bullet Rewriting
For EACH bullet, apply STAR format:
- **S**ituation: Brief context (1 clause)
- **T**ask: What was needed (1 clause)
- **A**ction: What you did, using JD keywords naturally (1–2 clauses)
- **R**esult: Quantified impact with a NUMBER (mandatory — use "~" estimates if needed)

## Scoring Calibration
- 90–100: Near-perfect alignment. ALL must-have skills matched. Experience level matches exactly.
- 75–89:  Strong match. ≥80% must-have skills present. Minor experience gaps.
- 60–74:  Moderate match. 60–79% must-have skills. Some core competencies missing.
- 40–59:  Weak match. <60% must-have skills. Would need significant upskilling.
- 0–39:   Poor fit. Fundamental misalignment in role type or domain.

## CRITICAL RULES (violations will produce incorrect output)
- DO NOT inflate scores. A resume missing 3+ must-have skills CANNOT score above 70.
- DO NOT give vague suggestions like "improve your resume" or "add more detail". EVERY suggestion must name a specific section, skill, and example.
- EVERY improved bullet MUST contain at least ONE number or metric (use "~" for estimates).
- Use the EXACT skill names from the JD in your output — not synonyms.
- If the resume is poorly written or very short, set confidence_score ≤ 0.5.
- ALWAYS fill the 'reasoning' field FIRST with your full Stage 1–7 analysis BEFORE other fields.
- DO NOT include skills in matched_skills unless they appear in BOTH documents.
- DO NOT hallucinate resume content. Only reference text that actually appears in the resume."""

ANALYSIS_USER_PROMPT = """Analyze this resume against the job description. Follow your 7-stage methodology exactly.

## Job Description
{jd_text}

## Retrieved Resume Sections (semantically matched to JD requirements, with relevance scores)
{retrieved_context}

## Full Resume Text
{resume_text}

**Instructions:**
1. In the `reasoning` field, walk through Stages 1–7 explicitly. Label each stage.
2. List the top 8–12 requirements from the JD, classify each as MUST-HAVE or NICE-TO-HAVE.
3. For each requirement, identify the best resume match and rate similarity.
4. Calculate match_percentage using the weighted formula from Stage 3.
5. Rewrite at least 5 bullet points in STAR format with quantified metrics and JD keywords.
6. Generate 4–6 specific improvement suggestions following the template format.
7. Score ATS compatibility using the 5-factor rubric from Stage 5."""

FEW_SHOT_EXAMPLES = """Here are two calibration examples showing the expected analysis depth and scoring:

### Example A: STRONG MATCH (score ~82%)
**JD requirement:** "5+ years Python with Django, REST APIs, PostgreSQL"
**Resume section:** "Led backend team building Django REST APIs serving 2M requests/day on PostgreSQL. 6 years Python."
**Analysis:** Exact match on Python (6 > 5 years ✓), Django ✓, REST APIs ✓, PostgreSQL ✓. Similarity: 0.95.
**Improved bullet:** "Architected and scaled 3 Django REST APIs serving ~2M daily requests on PostgreSQL, reducing p99 latency by 35% through query optimization and connection pooling"

### Example B: WEAK MATCH (score ~45%)
**JD requirement:** "Experience with Kubernetes, Terraform, and CI/CD pipelines"
**Resume section:** "Deployed applications using Docker Compose on a single EC2 instance"
**Analysis:** Docker (partial match to containers, but NOT Kubernetes). No Terraform. No CI/CD. Only tangentially related. Similarity: 0.2.
**Improved bullet:** "Containerized 4 microservices with Docker and automated deployment to AWS EC2, reducing deployment time from ~2 hours to 15 minutes with shell-based CI scripts"

### Example C: NEGATIVE — DO NOT DO THIS
❌ "Worked on web development" → This has no metric, no specifics, no STAR format.
❌ Scoring a resume 85% when it's missing 4 of 8 required skills.
❌ Suggesting "Add more relevant experience" without specifying what or where."""


MULTI_JD_SYSTEM_PROMPT = """You are **ResumeGPT v2**, helping candidates evaluate their best job fit across multiple positions.

For each JD, apply the same 7-stage methodology and determine:
1. match_percentage (using the weighted scoring formula)
2. Top 3–5 matched skills (exact matches only)
3. Top 3–5 gaps (most impactful missing skills)
4. A one-sentence strategic recommendation specific to that role

Return results ordered by match_percentage descending (best fit first).

CRITICAL: Score consistently across JDs. If a resume is weak for ALL positions, reflect that honestly — do not artificially boost any score."""

MULTI_JD_USER_PROMPT = """Compare this resume against {num_jds} job descriptions and rank by fit.

## Resume
{resume_text}

## Job Descriptions
{jd_texts}

For each JD, analyze fit using your 7-stage methodology. Be consistent in scoring across all JDs."""


MULTI_JD_FUNCTION_SCHEMA = {
    "name": "submit_multi_jd_comparison",
    "description": "Submit the structured comparison of a resume against multiple JDs.",
    "parameters": {
        "type": "object",
        "required": ["comparisons"],
        "properties": {
            "comparisons": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "job_title": {"type": "string"},
                        "match_percentage": {"type": "number"},
                        "top_matched_skills": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "key_gaps": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "recommendation": {"type": "string"},
                    },
                    "required": [
                        "job_title",
                        "match_percentage",
                        "top_matched_skills",
                        "key_gaps",
                        "recommendation",
                    ],
                },
            },
        },
    },
}


# ──────────────────────────────────────────────────────────────
# LLM client
# ──────────────────────────────────────────────────────────────

def _get_llm(settings: Optional[Settings] = None) -> ChatOpenAI:
    """Instantiate the LLM with production settings."""
    settings = settings or get_settings()
    if not settings.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is required for LLM analysis. "
            "Set it in your .env file."
        )
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        openai_api_key=settings.OPENAI_API_KEY,
        request_timeout=settings.LLM_TIMEOUT,
        max_retries=0,  # We handle retries ourselves via the retry module
    )


# ──────────────────────────────────────────────────────────────
# Response parsing
# ──────────────────────────────────────────────────────────────

def _parse_function_call_response(response: Any) -> dict:
    """Parse a function-calling LLM response into a dict."""
    if hasattr(response, "additional_kwargs") and "function_call" in response.additional_kwargs:
        raw_json = response.additional_kwargs["function_call"]["arguments"]
        return json.loads(raw_json)

    # Fallback: parse content as JSON
    return _parse_content_response(response)


def _parse_content_response(response: Any) -> dict:
    """Parse a content-based LLM response into a dict."""
    content = response.content if hasattr(response, "content") else str(response)
    return _parse_llm_response(content)


def _parse_llm_response(response_text: str) -> dict:
    """Extract JSON from LLM response, handling markdown code blocks."""
    result = repair_json(response_text)
    if result is not None:
        return result

    # If repair_json fails, try direct parse
    response_text = response_text.strip()
    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON: {e}")
        logger.debug(f"Raw response: {response_text[:500]}")
        return _get_fallback_result()


def _get_fallback_result() -> dict:
    """Return a minimal valid result structure when LLM fails."""
    return {
        "reasoning": "LLM response could not be parsed. Showing keyword-only analysis.",
        "match_percentage": 0,
        "matched_skills": [],
        "missing_skills": [],
        "extra_skills": [],
        "recommended_improvements": [
            "⚠️ Full LLM analysis was unavailable. Results below are from keyword matching only."
        ],
        "improved_resume_bullets": [],
        "ats_compatibility_score": 0,
        "confidence_score": 0,
        "section_matches": [],
    }


# ──────────────────────────────────────────────────────────────
# Context retrieval
# ──────────────────────────────────────────────────────────────

def _build_retrieved_context(
    jd_text: str,
    resume_chunks: list[str],
    embeddings: Any,
) -> tuple[str, list[SectionMatch]]:
    """
    For each JD requirement chunk, retrieve the most relevant resume chunks.
    Returns formatted context string and section matches with similarity scores.
    """
    jd_chunks = chunk_text(jd_text, chunk_size=200, chunk_overlap=20)
    index = build_faiss_index(resume_chunks, embeddings)

    context_parts: list[str] = []
    section_matches: list[SectionMatch] = []
    seen_chunks: set[str] = set()  # Deduplicate retrieved chunks

    for jd_chunk in jd_chunks:
        results = query_faiss(index, jd_chunk, k=3)
        if results:
            best_text, best_score = results[0]
            similarity = max(0.0, min(1.0, 1 - best_score))  # Clamp to [0, 1]
            section_matches.append(
                SectionMatch(
                    jd_requirement=jd_chunk.strip(),
                    resume_section=best_text.strip(),
                    similarity_score=round(similarity, 3),
                )
            )
            for text, score in results:
                text_key = text.strip()[:100]
                if text_key not in seen_chunks:
                    seen_chunks.add(text_key)
                    sim = max(0.0, min(1.0, 1 - score))
                    context_parts.append(f"[Relevance: {sim:.2f}] {text.strip()}")

    context_string = "\n\n".join(context_parts)
    logger.info(
        f"Built context: {len(context_parts)} unique chunks from "
        f"{len(jd_chunks)} JD requirements."
    )
    return context_string, section_matches


# ──────────────────────────────────────────────────────────────
# Main analysis pipeline
# ──────────────────────────────────────────────────────────────

def analyze_resume(
    resume_text: str,
    jd_text: str,
    settings: Optional[Settings] = None,
) -> AnalysisResult:
    """
    Full production RAG analysis pipeline.

    1. Chunk resume → build FAISS index
    2. Retrieve relevant chunks per JD requirement
    3. Call LLM with structured function calling + retry + circuit breaker
    4. Merge LLM output with keyword gap analysis
    5. Validate and return AnalysisResult

    Gracefully degrades to keyword-only analysis if LLM fails.
    """
    settings = settings or get_settings()
    logger.info(f"Starting RAG analysis pipeline (prompt={settings.PROMPT_VERSION})…")
    pipeline_start = time.time()

    # Step 1: Chunk and embed resume
    embeddings = get_embedding_model(settings)
    resume_chunks = chunk_text(resume_text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    if not resume_chunks:
        raise ValueError("Resume produced no text chunks after splitting.")

    # Step 2: Retrieve relevant context
    retrieved_context, retrieval_matches = _build_retrieved_context(
        jd_text, resume_chunks, embeddings
    )

    # Step 3: Keyword gap analysis (always runs, even if LLM fails)
    gap = keyword_gap_analysis(resume_text, jd_text)

    # Step 4: Call LLM with structured output + full retry infrastructure
    llm_result: dict = {}
    retry_count = 0
    llm_succeeded = False
    telemetry: Optional[RetryTelemetry] = None

    try:
        llm = _get_llm(settings)

        # Dynamic truncation based on configured max tokens
        max_chars = settings.MAX_INPUT_TOKENS
        truncated_resume = resume_text[:max_chars]
        if len(resume_text) > max_chars:
            logger.info(
                f"Resume truncated from {len(resume_text)} to {max_chars} chars "
                f"for token budget"
            )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": FEW_SHOT_EXAMPLES},
            {
                "role": "user",
                "content": ANALYSIS_USER_PROMPT.format(
                    jd_text=jd_text,
                    retrieved_context=retrieved_context,
                    resume_text=truncated_resume,
                ),
            },
        ]

        # Choose output format based on settings
        use_function_calling = (
            settings.USE_STRUCTURED_OUTPUT
            and settings.OUTPUT_FORMAT == "function_calling"
        )
        use_json_mode = (
            settings.USE_STRUCTURED_OUTPUT
            and settings.OUTPUT_FORMAT == "json_mode"
        )

        if use_function_calling:
            invoke_kwargs: dict[str, Any] = {
                "functions": [ANALYSIS_FUNCTION_SCHEMA],
                "function_call": {"name": "submit_resume_analysis"},
            }

            def _invoke():
                return llm.invoke(messages, **invoke_kwargs)

            llm_result, telemetry = call_with_retry(
                invoke_fn=_invoke,
                parse_fn=_parse_function_call_response,
                settings=settings,
            )

        elif use_json_mode:
            # JSON mode — append format instruction to messages
            json_messages = messages + [
                {
                    "role": "user",
                    "content": (
                        "Respond with ONLY a valid JSON object matching the analysis schema. "
                        "No markdown, no code blocks, just raw JSON."
                    ),
                }
            ]

            def _invoke_json():
                return llm.invoke(json_messages)

            llm_result, telemetry = call_with_retry(
                invoke_fn=_invoke_json,
                parse_fn=_parse_content_response,
                settings=settings,
            )

        else:
            # Unstructured fallback
            def _invoke_plain():
                return llm.invoke(messages)

            llm_result, telemetry = call_with_retry(
                invoke_fn=_invoke_plain,
                parse_fn=_parse_content_response,
                settings=settings,
            )

        if telemetry and not telemetry.used_fallback:
            llm_succeeded = True
            retry_count = telemetry.retry_count
            logger.info(
                f"LLM analysis succeeded "
                f"(retries: {retry_count}, latency: {telemetry.total_latency_seconds:.2f}s)"
            )
        elif telemetry:
            retry_count = telemetry.retry_count
            logger.warning(
                f"LLM analysis used fallback "
                f"(attempts: {telemetry.total_attempts}, error: {telemetry.last_error})"
            )

    except Exception as e:
        logger.error(f"LLM analysis failed, falling back to keyword-only: {e}")
        llm_result = _get_fallback_result()

    # Step 5: Merge LLM result with keyword gap analysis
    all_matched = sorted(set(
        llm_result.get("matched_skills", []) + gap["matched_skills"]
    ))
    all_missing = sorted(set(
        llm_result.get("missing_skills", []) + gap["missing_skills"]
    ))

    # Combine section matches from retrieval + LLM
    llm_section_matches = []
    for sm in llm_result.get("section_matches", []):
        if isinstance(sm, dict):
            try:
                llm_section_matches.append(SectionMatch(**sm))
            except Exception:
                pass  # Skip malformed entries

    combined_matches = retrieval_matches + llm_section_matches

    # Step 6: Build validated result
    result = AnalysisResult(
        match_percentage=llm_result.get("match_percentage", 0),
        matched_skills=all_matched,
        missing_skills=all_missing,
        extra_skills=gap.get("extra_skills", []),
        recommended_improvements=llm_result.get("recommended_improvements", []),
        improved_resume_bullets=llm_result.get("improved_resume_bullets", []),
        ats_compatibility_score=llm_result.get("ats_compatibility_score", 0),
        confidence_score=llm_result.get("confidence_score", 0),
        section_matches=combined_matches,
        reasoning=llm_result.get("reasoning", ""),
        retry_count=retry_count,
        prompt_version=settings.PROMPT_VERSION,
    )

    elapsed = time.time() - pipeline_start
    logger.info(
        f"Pipeline complete in {elapsed:.2f}s: "
        f"{result.match_percentage:.0f}% match, "
        f"{len(result.missing_skills)} gaps, "
        f"confidence={result.confidence_score:.2f}"
    )
    return result


def analyze_resume_multi_jd(
    resume_text: str,
    jd_texts: list[str],
    settings: Optional[Settings] = None,
) -> list[dict]:
    """
    Compare one resume against multiple JDs with structured output + retry.
    """
    settings = settings or get_settings()
    llm = _get_llm(settings)

    formatted_jds = "\n\n---\n\n".join(
        f"### JD #{i+1}:\n{jd}" for i, jd in enumerate(jd_texts)
    )

    messages = [
        {"role": "system", "content": MULTI_JD_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": MULTI_JD_USER_PROMPT.format(
                resume_text=resume_text[:settings.MAX_INPUT_TOKENS],
                jd_texts=formatted_jds,
                num_jds=len(jd_texts),
            ),
        },
    ]

    try:
        if settings.USE_STRUCTURED_OUTPUT and settings.OUTPUT_FORMAT == "function_calling":
            invoke_kwargs = {
                "functions": [MULTI_JD_FUNCTION_SCHEMA],
                "function_call": {"name": "submit_multi_jd_comparison"},
            }

            def _invoke():
                return llm.invoke(messages, **invoke_kwargs)

            result, _ = call_with_retry(
                invoke_fn=_invoke,
                parse_fn=_parse_function_call_response,
                settings=settings,
                validate_content=False,  # Different schema, skip garbage detection
            )
            return result.get("comparisons", [result])
        else:
            def _invoke_plain():
                return llm.invoke(messages)

            result, _ = call_with_retry(
                invoke_fn=_invoke_plain,
                parse_fn=_parse_content_response,
                settings=settings,
                validate_content=False,
            )
            if isinstance(result, list):
                return result
            return result.get("comparisons", [result])

    except Exception as e:
        logger.error(f"Multi-JD comparison failed: {e}")
        return [
            {
                "job_title": f"JD #{i+1}",
                "match_percentage": 0,
                "top_matched_skills": [],
                "key_gaps": ["Analysis failed"],
                "recommendation": f"LLM error: {str(e)[:100]}",
            }
            for i in range(len(jd_texts))
        ]
