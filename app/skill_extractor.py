"""
Skill and keyword extraction from resumes and job descriptions.
"""

import re
from typing import Optional

from app.config import logger


# ──────────────────────────────────────────────────────────────
# Curated technical skills set (~150 common skills)
# ──────────────────────────────────────────────────────────────
TECH_SKILLS: set[str] = {
    # Programming Languages
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
    "golang", "rust", "ruby", "php", "swift", "kotlin", "scala", "r",
    "matlab", "perl", "lua", "dart", "elixir", "haskell", "clojure",
    "objective-c", "shell", "bash", "powershell", "sql", "nosql", "graphql",

    # Web Frameworks
    "react", "reactjs", "react.js", "angular", "angularjs", "vue", "vuejs",
    "vue.js", "nextjs", "next.js", "nuxt", "nuxtjs", "svelte", "django",
    "flask", "fastapi", "express", "expressjs", "spring", "spring boot",
    "rails", "ruby on rails", "laravel", "asp.net", "node", "nodejs",
    "node.js", "deno",

    # Data & ML
    "pandas", "numpy", "scipy", "scikit-learn", "sklearn", "tensorflow",
    "pytorch", "keras", "xgboost", "lightgbm", "catboost", "opencv",
    "nltk", "spacy", "huggingface", "transformers", "langchain",
    "llamaindex", "openai", "gpt", "llm", "machine learning",
    "deep learning", "natural language processing", "nlp",
    "computer vision", "data science", "data analysis", "data engineering",
    "mlops", "feature engineering", "model deployment",

    # Databases
    "mysql", "postgresql", "postgres", "mongodb", "redis", "elasticsearch",
    "cassandra", "dynamodb", "sqlite", "oracle", "sql server", "mariadb",
    "neo4j", "firebase", "firestore", "supabase", "cockroachdb",

    # Cloud & DevOps
    "aws", "amazon web services", "azure", "gcp", "google cloud",
    "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins",
    "ci/cd", "github actions", "gitlab ci", "circleci", "travis ci",
    "helm", "prometheus", "grafana", "datadog", "nginx", "apache",
    "linux", "unix",

    # Tools & Platforms
    "git", "github", "gitlab", "bitbucket", "jira", "confluence",
    "slack", "figma", "postman", "swagger", "rest", "restful",
    "rest api", "grpc", "microservices", "serverless", "lambda",
    "kafka", "rabbitmq", "celery", "airflow", "spark", "hadoop",
    "databricks", "snowflake", "bigquery",

    # Testing
    "pytest", "junit", "jest", "mocha", "cypress", "selenium",
    "playwright", "unit testing", "integration testing", "tdd", "bdd",

    # Misc
    "agile", "scrum", "kanban", "devops", "sre", "api design",
    "system design", "distributed systems", "event-driven",
    "html", "css", "sass", "tailwind", "tailwindcss", "bootstrap",
    "webpack", "vite", "babel", "oauth", "jwt", "authentication",
    "authorization", "security", "encryption",
}

# Multi-word skills for phrase matching (sorted longest first)
_MULTI_WORD_SKILLS = sorted(
    [s for s in TECH_SKILLS if " " in s or "." in s or "/" in s],
    key=len,
    reverse=True,
)

# Single-word skills
_SINGLE_WORD_SKILLS = {s for s in TECH_SKILLS if " " not in s and "." not in s and "/" not in s}


def extract_skills(text: str) -> set[str]:
    """
    Extract technical skills mentioned in the text.

    Uses phrase matching for multi-word skills and word-boundary
    regex for single-word skills.

    Args:
        text: Input text (resume or JD).

    Returns:
        Set of matched skill names (lowercased).
    """
    text_lower = text.lower()
    found: set[str] = set()

    # Match multi-word phrases first
    for phrase in _MULTI_WORD_SKILLS:
        if phrase in text_lower:
            found.add(phrase)

    # Match single-word skills with word boundaries
    for skill in _SINGLE_WORD_SKILLS:
        pattern = rf"\b{re.escape(skill)}\b"
        if re.search(pattern, text_lower):
            found.add(skill)

    logger.info(f"Extracted {len(found)} skills from text.")
    return found


def _normalize_skill(skill: str) -> str:
    """Normalize skill name for dedup (e.g., 'react.js' → 'react')."""
    aliases: dict[str, str] = {
        "reactjs": "react", "react.js": "react",
        "vuejs": "vue", "vue.js": "vue",
        "angularjs": "angular",
        "nextjs": "next.js",
        "nuxtjs": "nuxt",
        "expressjs": "express",
        "nodejs": "node.js", "node": "node.js",
        "golang": "go",
        "sklearn": "scikit-learn",
        "postgres": "postgresql",
        "k8s": "kubernetes",
        "amazon web services": "aws",
        "google cloud": "gcp",
        "ruby on rails": "rails",
    }
    return aliases.get(skill, skill)


def keyword_gap_analysis(
    resume_text: str,
    jd_text: str,
) -> dict[str, list[str]]:
    """
    Compare skills found in resume vs job description.

    Returns:
        Dict with keys: matched, missing, extra.
        - matched: skills in both resume and JD
        - missing: skills in JD but not in resume
        - extra:   skills in resume but not in JD
    """
    resume_skills_raw = extract_skills(resume_text)
    jd_skills_raw = extract_skills(jd_text)

    # Normalize for comparison
    resume_normalized = {_normalize_skill(s) for s in resume_skills_raw}
    jd_normalized = {_normalize_skill(s) for s in jd_skills_raw}

    matched = sorted(resume_normalized & jd_normalized)
    missing = sorted(jd_normalized - resume_normalized)
    extra = sorted(resume_normalized - jd_normalized)

    logger.info(
        f"Gap analysis: {len(matched)} matched, "
        f"{len(missing)} missing, {len(extra)} extra."
    )

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
    }
