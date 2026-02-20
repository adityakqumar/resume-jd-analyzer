"""
Tests for the skill extractor module.
"""

import pytest
from app.skill_extractor import extract_skills, keyword_gap_analysis


class TestExtractSkills:
    """Tests for skill extraction."""

    def test_finds_python(self):
        skills = extract_skills("Experience with Python programming")
        assert "python" in skills

    def test_finds_multiple_skills(self):
        text = "Built applications using React, Node.js, PostgreSQL, and Docker"
        skills = extract_skills(text)
        assert "react" in skills
        assert "docker" in skills
        assert "postgresql" in skills or "postgres" in skills

    def test_case_insensitive(self):
        skills = extract_skills("PYTHON and JAVASCRIPT and DOCKER")
        assert "python" in skills
        assert "javascript" in skills
        assert "docker" in skills

    def test_multi_word_skills(self):
        text = "Experience with machine learning and deep learning models"
        skills = extract_skills(text)
        assert "machine learning" in skills
        assert "deep learning" in skills

    def test_empty_text(self):
        skills = extract_skills("")
        assert len(skills) == 0

    def test_no_skills_in_text(self):
        skills = extract_skills("I like to eat pizza and play football")
        # Should find very few or no skills
        assert len(skills) < 3

    def test_framework_variations(self):
        text = "Used React.js and Node.js, also Vue.js"
        skills = extract_skills(text)
        # Should find at least some of these
        assert len(skills) >= 2

    def test_cloud_skills(self):
        text = "Deployed on AWS with Docker and Kubernetes"
        skills = extract_skills(text)
        assert "aws" in skills
        assert "docker" in skills
        assert "kubernetes" in skills


class TestKeywordGapAnalysis:
    """Tests for keyword gap analysis."""

    def test_finds_matched_skills(self):
        resume = "Experience with Python, React, Docker"
        jd = "Required: Python, React, AWS"
        gap = keyword_gap_analysis(resume, jd)
        assert "python" in gap["matched_skills"]
        assert "react" in gap["matched_skills"]

    def test_finds_missing_skills(self):
        resume = "Experience with Python"
        jd = "Required: Python, React, Docker, Kubernetes"
        gap = keyword_gap_analysis(resume, jd)
        assert "docker" in gap["missing_skills"]
        assert "kubernetes" in gap["missing_skills"]

    def test_finds_extra_skills(self):
        resume = "Experience with Python, React, Docker, Redis, MongoDB"
        jd = "Required: Python, React"
        gap = keyword_gap_analysis(resume, jd)
        extra = gap["extra_skills"]
        assert len(extra) > 0

    def test_empty_texts(self):
        gap = keyword_gap_analysis("no skills here today", "no skills here either")
        assert len(gap["matched_skills"]) == 0 or len(gap["missing_skills"]) == 0

    def test_return_structure(self):
        gap = keyword_gap_analysis("Python developer", "Need Python and Java skills")
        assert "matched_skills" in gap
        assert "missing_skills" in gap
        assert "extra_skills" in gap
        assert isinstance(gap["matched_skills"], list)
        assert isinstance(gap["missing_skills"], list)
        assert isinstance(gap["extra_skills"], list)
