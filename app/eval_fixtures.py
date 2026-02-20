"""
Evaluation fixtures — synthetic test data generation for evaluation benchmarks.

Provides:
  - EvalFixture: structured test fixture with resume, JD, and ground truth
  - generate_synthetic_pair(): creates a resume+JD pair with known expected results
  - BUILTIN_FIXTURES: pre-built fixtures for common engineering roles
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class EvalFixture(BaseModel):
    """A single evaluation test fixture with known ground truth."""
    name: str = Field(description="Unique fixture name")
    resume_text: str = Field(description="Full resume text")
    jd_text: str = Field(description="Full job description text")
    expected_skills: list[str] = Field(default_factory=list, description="Skills expected in resume")
    expected_matches: list[str] = Field(default_factory=list, description="Terms expected in retrieval")
    expected_match_range: tuple[float, float] = Field(
        default=(0.0, 100.0),
        description="Expected match_percentage range (min, max)",
    )
    description: str = Field(default="", description="Human-readable description of this fixture")


def generate_synthetic_pair(
    role: str = "backend",
    match_level: str = "strong",
) -> EvalFixture:
    """
    Generate a synthetic resume+JD pair with known ground truth.

    Args:
        role: Role type — 'backend', 'frontend', 'data', 'devops'
        match_level: How well resume matches JD — 'strong', 'partial', 'weak'

    Returns:
        EvalFixture with realistic text and expected outcomes
    """
    templates = _TEMPLATES.get(role, _TEMPLATES["backend"])
    template = templates.get(match_level, templates["partial"])
    return template


# ──────────────────────────────────────────────────────────────
# Pre-built fixtures
# ──────────────────────────────────────────────────────────────

_BACKEND_STRONG = EvalFixture(
    name="backend_strong",
    description="Strong backend match — 6 years Python, Django, PostgreSQL, Docker, AWS",
    resume_text="""
John Smith — Senior Backend Engineer

EXPERIENCE
Senior Backend Engineer | TechCorp Inc. | 2020–Present
• Architected and maintained 5 Django REST APIs serving 3M+ daily requests on PostgreSQL
• Reduced API p99 latency by 42% through query optimization, connection pooling, and Redis caching
• Deployed microservices on AWS ECS with Docker, managing 15 production containers
• Implemented CI/CD pipelines using GitHub Actions, reducing deployment time from 2 hours to 12 minutes
• Mentored team of 4 junior developers, conducting weekly code reviews

Backend Developer | StartupXYZ | 2018–2020
• Built real-time notification system with Celery and RabbitMQ handling 500K events/day
• Designed and implemented JWT-based authentication serving 200K users
• Wrote comprehensive test suite achieving 92% code coverage with pytest

EDUCATION
B.S. Computer Science — State University, 2018

SKILLS
Python, Django, Flask, FastAPI, PostgreSQL, MySQL, Redis, Docker, Kubernetes, AWS, Git, CI/CD, REST APIs
""",
    jd_text="""
Senior Backend Engineer — TechCompany

Requirements:
• 5+ years Python experience with Django or FastAPI
• Strong PostgreSQL database design and query optimization
• Docker and container orchestration (Kubernetes preferred)
• AWS cloud services (ECS, S3, RDS, Lambda)
• CI/CD pipeline implementation
• RESTful API design
• Experience with message queues (Kafka, RabbitMQ)
• Git version control

Nice to have:
• Redis caching experience
• Mentoring junior engineers
• System design experience
""",
    expected_skills=[
        "python", "django", "fastapi", "postgresql", "docker", "kubernetes",
        "aws", "redis", "git", "rest", "ci/cd",
    ],
    expected_matches=["Django", "PostgreSQL", "Docker", "AWS", "CI/CD", "Redis", "Python"],
    expected_match_range=(75.0, 95.0),
)

_BACKEND_WEAK = EvalFixture(
    name="backend_weak",
    description="Weak backend match — frontend dev applying for backend role",
    resume_text="""
Jane Lee — Frontend Developer

EXPERIENCE
Frontend Developer | WebAgency | 2021–Present
• Built responsive web applications using React and TypeScript
• Implemented state management with Redux and React Query
• Created pixel-perfect UI components following Figma designs
• Wrote unit tests with Jest and integration tests with Cypress

Junior Developer | FreelanceWork | 2020–2021
• Built WordPress sites for small businesses
• Basic PHP scripting for form handling
• Used MySQL for simple CRUD operations

EDUCATION
B.A. Digital Media — Arts University, 2020

SKILLS
JavaScript, TypeScript, React, HTML, CSS, Tailwind, Jest, Cypress, Figma, Git
""",
    jd_text="""
Senior Backend Engineer — TechCompany

Requirements:
• 5+ years Python experience with Django or FastAPI
• Strong PostgreSQL database design and query optimization
• Docker and container orchestration (Kubernetes preferred)
• AWS cloud services (ECS, S3, RDS, Lambda)
• CI/CD pipeline implementation
• RESTful API design
• Experience with message queues (Kafka, RabbitMQ)

Nice to have:
• Redis caching experience
• System design experience
""",
    expected_skills=["javascript", "typescript", "react", "git", "jest", "cypress"],
    expected_matches=["Git"],
    expected_match_range=(10.0, 40.0),
)

_BACKEND_PARTIAL = EvalFixture(
    name="backend_partial",
    description="Partial backend match — has Python but missing DevOps skills",
    resume_text="""
Alex Chen — Backend Developer

EXPERIENCE
Backend Developer | MediumCorp | 2021–Present
• Developed REST APIs using Python Flask serving healthcare data
• Managed PostgreSQL databases with 50+ tables and complex joins
• Basic Docker usage for local development environments
• Wrote unit tests with pytest, 80% coverage

Junior Developer | SmallStartup | 2019–2021
• Built Python scripts for data processing and automation
• Worked with MySQL and basic SQL queries
• Participated in agile sprints and code reviews

EDUCATION
B.S. Information Technology — Tech University, 2019

SKILLS
Python, Flask, PostgreSQL, MySQL, Docker, Git, SQL, pytest, Linux
""",
    jd_text="""
Senior Backend Engineer — TechCompany

Requirements:
• 5+ years Python experience with Django or FastAPI
• Strong PostgreSQL database design and query optimization
• Docker and container orchestration (Kubernetes preferred)
• AWS cloud services (ECS, S3, RDS, Lambda)
• CI/CD pipeline implementation
• RESTful API design
• Experience with message queues (Kafka, RabbitMQ)

Nice to have:
• Redis caching experience
• System design experience
""",
    expected_skills=["python", "flask", "postgresql", "mysql", "docker", "git", "linux"],
    expected_matches=["Python", "PostgreSQL", "Docker", "Git"],
    expected_match_range=(40.0, 65.0),
)

_TEMPLATES = {
    "backend": {
        "strong": _BACKEND_STRONG,
        "partial": _BACKEND_PARTIAL,
        "weak": _BACKEND_WEAK,
    },
}

BUILTIN_FIXTURES = [_BACKEND_STRONG, _BACKEND_PARTIAL, _BACKEND_WEAK]
