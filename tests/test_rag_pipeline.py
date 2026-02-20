"""
Tests for the RAG pipeline — production-grade version.
Tests chunking, LLM response parsing, retry infrastructure,
Pydantic model validation, and auto-generated schema.
Does NOT call the actual LLM.
"""

import json

import pytest

from app.embeddings import chunk_text
from app.rag_pipeline import (
    AnalysisResult,
    SectionMatch,
    _parse_llm_response,
    _get_fallback_result,
    ANALYSIS_FUNCTION_SCHEMA,
    SYSTEM_PROMPT,
    ANALYSIS_USER_PROMPT,
    FEW_SHOT_EXAMPLES,
)


class TestChunking:
    """Tests for text chunking."""

    def test_basic_chunking(self):
        text = "This is a test sentence. " * 50  # ~1250 chars
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=30)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 400  # Allow some leeway

    def test_small_text_single_chunk(self):
        text = "Short text."
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == "Short text."

    def test_empty_text(self):
        chunks = chunk_text("", chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 0

    def test_preserves_content(self):
        text = "Hello World. This is important content."
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        combined = " ".join(chunks)
        assert "Hello World" in combined
        assert "important content" in combined


class TestParseLLMResponse:
    """Tests for LLM response parsing."""

    def test_valid_json(self):
        response = '{"match_percentage": 75, "matched_skills": ["python"]}'
        result = _parse_llm_response(response)
        assert result["match_percentage"] == 75
        assert "python" in result["matched_skills"]

    def test_json_in_code_block(self):
        response = '```json\n{"match_percentage": 80}\n```'
        result = _parse_llm_response(response)
        assert result["match_percentage"] == 80

    def test_malformed_json_returns_fallback(self):
        response = "This is not JSON at all"
        result = _parse_llm_response(response)
        assert result["match_percentage"] == 0
        assert isinstance(result["matched_skills"], list)
        assert "reasoning" in result  # Fallback includes reasoning

    def test_full_response_structure(self):
        response = """{
            "match_percentage": 85,
            "matched_skills": ["python", "react"],
            "missing_skills": ["go"],
            "recommended_improvements": ["Add Go experience"],
            "improved_resume_bullets": ["Developed X using Y, achieving Z"],
            "ats_compatibility_score": 70,
            "confidence_score": 0.8,
            "section_matches": [],
            "reasoning": "Step-by-step analysis here."
        }"""
        result = _parse_llm_response(response)
        assert result["match_percentage"] == 85
        assert len(result["matched_skills"]) == 2
        assert result["reasoning"] != ""

    def test_json_with_trailing_comma(self):
        """Should handle trailing commas via repair_json."""
        response = '{"match_percentage": 80, "matched_skills": ["python",],}'
        result = _parse_llm_response(response)
        assert result["match_percentage"] == 80

    def test_json_embedded_in_text(self):
        response = 'Here is the analysis: {"match_percentage": 65} Done!'
        result = _parse_llm_response(response)
        assert result["match_percentage"] == 65


class TestFallbackResult:
    """Tests for graceful degradation fallback."""

    def test_fallback_structure(self):
        fallback = _get_fallback_result()
        assert fallback["match_percentage"] == 0
        assert isinstance(fallback["matched_skills"], list)
        assert isinstance(fallback["missing_skills"], list)
        assert isinstance(fallback["extra_skills"], list)
        assert isinstance(fallback["recommended_improvements"], list)
        assert "reasoning" in fallback

    def test_fallback_is_valid_for_pydantic(self):
        """Fallback dict must be parseable into AnalysisResult."""
        fallback = _get_fallback_result()
        result = AnalysisResult(**fallback)
        assert result.match_percentage == 0
        assert result.confidence_score == 0


class TestAnalysisResultModel:
    """Tests for the AnalysisResult pydantic model with validators."""

    def test_default_values(self):
        result = AnalysisResult(match_percentage=50)
        assert result.match_percentage == 50
        assert result.matched_skills == []
        assert result.missing_skills == []
        assert result.ats_compatibility_score == 0.0
        assert result.retry_count == 0
        assert result.reasoning == ""
        assert result.prompt_version == "v2"

    def test_score_clamping_upper(self):
        """Percentages > 100 should be clamped to 100."""
        result = AnalysisResult(match_percentage=150, ats_compatibility_score=200)
        assert result.match_percentage == 100.0
        assert result.ats_compatibility_score == 100.0

    def test_score_clamping_lower(self):
        """Percentages < 0 should be clamped to 0."""
        result = AnalysisResult(match_percentage=-10, confidence_score=-0.5)
        assert result.match_percentage == 0.0
        assert result.confidence_score == 0.0

    def test_score_clamping_invalid_type(self):
        """Non-numeric values should default to 0."""
        result = AnalysisResult(
            match_percentage="invalid",
            confidence_score="not_a_number",
        )
        assert result.match_percentage == 0.0
        assert result.confidence_score == 0.0

    def test_full_model(self):
        result = AnalysisResult(
            match_percentage=85.5,
            matched_skills=["python", "react"],
            missing_skills=["go"],
            extra_skills=["docker"],
            recommended_improvements=["Add Go"],
            improved_resume_bullets=["Bullet 1"],
            ats_compatibility_score=75.0,
            confidence_score=0.9,
            reasoning="Detailed chain-of-thought analysis",
            retry_count=1,
            prompt_version="v2",
            section_matches=[
                SectionMatch(
                    jd_requirement="Need Python",
                    resume_section="5 years Python",
                    similarity_score=0.95,
                )
            ],
        )
        assert result.match_percentage == 85.5
        assert len(result.section_matches) == 1
        assert result.reasoning != ""
        assert result.retry_count == 1
        assert result.prompt_version == "v2"

    def test_json_serialization(self):
        result = AnalysisResult(
            match_percentage=50,
            matched_skills=["python"],
            reasoning="test reasoning",
        )
        json_str = result.model_dump_json()
        parsed = json.loads(json_str)
        assert "match_percentage" in parsed
        assert "reasoning" in parsed
        assert parsed["retry_count"] == 0
        assert parsed["prompt_version"] == "v2"


class TestFunctionSchema:
    """Tests for the auto-generated OpenAI function calling schema."""

    def test_schema_has_required_fields(self):
        params = ANALYSIS_FUNCTION_SCHEMA["parameters"]
        required = params["required"]
        assert "reasoning" in required
        assert "match_percentage" in required
        assert "matched_skills" in required
        assert "missing_skills" in required
        assert "section_matches" in required

    def test_schema_is_valid_json(self):
        """Schema must be JSON-serializable."""
        json_str = json.dumps(ANALYSIS_FUNCTION_SCHEMA)
        parsed = json.loads(json_str)
        assert parsed["name"] == "submit_resume_analysis"

    def test_schema_excludes_internal_fields(self):
        """Internal fields (retry_count, prompt_version) should NOT be in schema."""
        properties = ANALYSIS_FUNCTION_SCHEMA["parameters"]["properties"]
        assert "retry_count" not in properties
        assert "prompt_version" not in properties

    def test_schema_includes_extra_skills(self):
        """extra_skills should be in the schema (was missing in v1)."""
        properties = ANALYSIS_FUNCTION_SCHEMA["parameters"]["properties"]
        assert "extra_skills" in properties

    def test_schema_properties_match_model(self):
        """All non-internal model fields should have schema entries."""
        model_fields = set(AnalysisResult.model_fields.keys())
        schema_fields = set(ANALYSIS_FUNCTION_SCHEMA["parameters"]["properties"].keys())
        internal = {"retry_count", "prompt_version"}

        # Schema should have all model fields except internal ones
        expected = model_fields - internal
        assert expected == schema_fields


class TestPromptTemplates:
    """Tests for prompt template content and structure."""

    def test_system_prompt_has_methodology(self):
        assert "Stage 1" in SYSTEM_PROMPT
        assert "Stage 7" in SYSTEM_PROMPT

    def test_system_prompt_has_negative_constraints(self):
        assert "DO NOT" in SYSTEM_PROMPT

    def test_system_prompt_has_scoring_calibration(self):
        assert "90–100" in SYSTEM_PROMPT
        assert "0–39" in SYSTEM_PROMPT

    def test_user_prompt_has_placeholders(self):
        assert "{jd_text}" in ANALYSIS_USER_PROMPT
        assert "{resume_text}" in ANALYSIS_USER_PROMPT
        assert "{retrieved_context}" in ANALYSIS_USER_PROMPT

    def test_user_prompt_renders_without_error(self):
        rendered = ANALYSIS_USER_PROMPT.format(
            jd_text="Sample JD",
            resume_text="Sample Resume",
            retrieved_context="Sample Context",
        )
        assert "Sample JD" in rendered
        assert "Sample Resume" in rendered

    def test_few_shot_has_calibration_examples(self):
        assert "STRONG MATCH" in FEW_SHOT_EXAMPLES
        assert "WEAK MATCH" in FEW_SHOT_EXAMPLES
        assert "DO NOT DO THIS" in FEW_SHOT_EXAMPLES
