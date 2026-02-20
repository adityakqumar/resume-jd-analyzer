"""
Streamlit UI — Resume + JD Analyzer frontend.
"""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_settings, logger
from app.parser import parse_resume, parse_text_input
from app.rag_pipeline import analyze_resume, analyze_resume_multi_jd
from app.skill_extractor import extract_skills, keyword_gap_analysis


# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Resume + JD Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Dark premium theme overrides */
    .main .block-container { padding-top: 2rem; max-width: 1200px; }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: transform 0.2s ease;
    }
    .metric-card:hover { transform: translateY(-2px); }

    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #e94560 0%, #0f3460 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #8892b0;
        margin-top: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .skill-tag {
        display: inline-block;
        padding: 4px 12px;
        margin: 3px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .skill-matched { background: #1b4332; color: #95d5b2; border: 1px solid #2d6a4f; }
    .skill-missing { background: #3d0000; color: #ff6b6b; border: 1px solid #c92a2a; }
    .skill-extra   { background: #1a1a3e; color: #748ffc; border: 1px solid #364fc7; }

    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #0f3460;
    }

    .bullet-card {
        background: #0d1117;
        border-left: 3px solid #e94560;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0;
        border-radius: 0 10px 10px 0;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .explainability-row {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    .stDownloadButton > button {
        background: linear-gradient(135deg, #e94560, #0f3460) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # API Key
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Required for LLM analysis",
    )
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    st.divider()

    # Model selection
    llm_model = st.selectbox(
        "LLM Model",
        ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini"],
        index=0,
    )

    embedding_model = st.selectbox(
        "Embedding Model",
        ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "text-embedding-ada-002"],
        index=0,
    )

    st.divider()

    # Chunking params
    chunk_size = st.slider("Chunk Size", 200, 1000, 500, 50)
    chunk_overlap = st.slider("Chunk Overlap", 0, 200, 50, 10)

    st.divider()
    st.markdown("### 📊 About")
    st.caption(
        "RAG-powered resume analyzer. Compares your resume against job descriptions "
        "using semantic search and LLM reasoning."
    )
    st.caption("Built with LangChain, FAISS, and OpenAI.")


# ──────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────

def render_skill_tags(skills: list[str], css_class: str) -> str:
    """Render a list of skills as colored tags."""
    return " ".join(
        f'<span class="skill-tag {css_class}">{s}</span>' for s in skills
    )


def render_metric_card(value: str, label: str) -> str:
    """Render a metric card."""
    return f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def get_match_color(pct: float) -> str:
    """Get color based on match percentage."""
    if pct >= 80:
        return "#2ecc71"
    elif pct >= 60:
        return "#f39c12"
    elif pct >= 40:
        return "#e67e22"
    return "#e74c3c"


# ──────────────────────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────────────────────

st.markdown("# 📄 Resume + JD Analyzer")
st.markdown("*RAG-powered resume analysis with skill gap detection, ATS scoring, and bullet improvement*")

# Tabs
tab_single, tab_multi, tab_skills, tab_eval = st.tabs([
    "🔍 Single Analysis",
    "📋 Multi-JD Compare",
    "🏷️ Skill Extractor",
    "📊 Evaluation",
])


# ── Tab 1: Single Analysis ──────────────────────────────────

with tab_single:
    col_upload, col_jd = st.columns(2)

    with col_upload:
        st.markdown("### 📎 Upload Resume (PDF)")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            label_visibility="collapsed",
        )
        if uploaded_file:
            st.success(f"✅ {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

    with col_jd:
        st.markdown("### 📝 Job Description")
        jd_text = st.text_area(
            "Paste the job description here",
            height=250,
            label_visibility="collapsed",
            placeholder="Paste the full job description here...",
        )

    # Analyze button
    if st.button("🚀 Analyze Resume", type="primary", use_container_width=True):
        if not uploaded_file:
            st.error("Please upload a resume PDF.")
        elif not jd_text:
            st.error("Please paste a job description.")
        elif not api_key:
            st.error("Please enter your OpenAI API key in the sidebar.")
        else:
            with st.spinner("🔄 Analyzing resume with RAG pipeline…"):
                try:
                    # Override settings
                    os.environ["LLM_MODEL"] = llm_model
                    os.environ["EMBEDDING_MODEL"] = embedding_model
                    os.environ["CHUNK_SIZE"] = str(chunk_size)
                    os.environ["CHUNK_OVERLAP"] = str(chunk_overlap)

                    # Clear settings cache
                    get_settings.cache_clear()

                    # Parse resume
                    file_bytes = uploaded_file.read()
                    resume_text = parse_resume(file_bytes)

                    # Run analysis
                    result = analyze_resume(resume_text, parse_text_input(jd_text))

                    # Store in session state
                    st.session_state["result"] = result
                    st.session_state["resume_text"] = resume_text
                    st.session_state["jd_text"] = jd_text

                except Exception as e:
                    st.error(f"❌ Analysis failed: {e}")
                    logger.error(f"Analysis error: {e}", exc_info=True)

    # ── Display results ──
    if "result" in st.session_state:
        result = st.session_state["result"]
        st.divider()

        # Metric cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                render_metric_card(f"{result.match_percentage:.0f}%", "Match Score"),
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                render_metric_card(f"{result.ats_compatibility_score:.0f}%", "ATS Score"),
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                render_metric_card(f"{result.confidence_score:.1%}", "Confidence"),
                unsafe_allow_html=True,
            )
        with col4:
            st.markdown(
                render_metric_card(f"{len(result.matched_skills)}/{len(result.matched_skills) + len(result.missing_skills)}", "Skills Match"),
                unsafe_allow_html=True,
            )

        st.markdown("")

        # Retry indicator
        if hasattr(result, 'retry_count') and result.retry_count > 0:
            st.warning(f"⚠️ Analysis required {result.retry_count} retry attempt(s) due to API issues.")

        # Progress bar for match
        match_color = get_match_color(result.match_percentage)
        st.progress(min(result.match_percentage / 100, 1.0))

        # Skills section
        col_matched, col_missing = st.columns(2)

        with col_matched:
            st.markdown('<div class="section-header">✅ Matched Skills</div>', unsafe_allow_html=True)
            if result.matched_skills:
                st.markdown(render_skill_tags(result.matched_skills, "skill-matched"), unsafe_allow_html=True)
            else:
                st.info("No matched skills found.")

        with col_missing:
            st.markdown('<div class="section-header">❌ Missing Skills</div>', unsafe_allow_html=True)
            if result.missing_skills:
                st.markdown(render_skill_tags(result.missing_skills, "skill-missing"), unsafe_allow_html=True)
            else:
                st.success("No missing skills! Great match.")

        # Extra skills
        if result.extra_skills:
            st.markdown('<div class="section-header">🔵 Extra Skills (in resume, not in JD)</div>', unsafe_allow_html=True)
            st.markdown(render_skill_tags(result.extra_skills, "skill-extra"), unsafe_allow_html=True)

        st.divider()

        # Improvements
        st.markdown('<div class="section-header">💡 Recommended Improvements</div>', unsafe_allow_html=True)
        for idx, imp in enumerate(result.recommended_improvements, 1):
            st.markdown(f"**{idx}.** {imp}")

        st.divider()

        # Improved bullets
        st.markdown('<div class="section-header">✍️ Enhanced Resume Bullets</div>', unsafe_allow_html=True)
        improved_text_parts = []
        for bullet in result.improved_resume_bullets:
            st.markdown(f'<div class="bullet-card">• {bullet}</div>', unsafe_allow_html=True)
            improved_text_parts.append(f"• {bullet}")

        # Download improved bullets
        if improved_text_parts:
            improved_text = "\n".join(improved_text_parts)
            st.download_button(
                "📥 Download Improved Bullets",
                data=improved_text,
                file_name="improved_resume_bullets.txt",
                mime="text/plain",
            )

        st.divider()

        # Chain-of-thought reasoning
        if hasattr(result, 'reasoning') and result.reasoning:
            st.markdown('<div class="section-header">🧠 Analysis Reasoning (Chain-of-Thought)</div>', unsafe_allow_html=True)
            with st.expander("View full reasoning", expanded=False):
                st.markdown(result.reasoning)

            st.divider()

        # Explainability
        st.markdown('<div class="section-header">🔬 Explainability — Section Matches</div>', unsafe_allow_html=True)
        if result.section_matches:
            for sm in result.section_matches[:10]:
                st.markdown(f"""
                <div class="explainability-row">
                    <strong>JD Requirement:</strong> {sm.jd_requirement[:200]}
                    <br><strong>Resume Match:</strong> {sm.resume_section[:200]}
                    <br><strong>Similarity:</strong> {sm.similarity_score:.2f}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No section-level matches available.")

        st.divider()

        # Full JSON download
        result_json = result.model_dump_json(indent=2)
        st.download_button(
            "📥 Download Full Analysis (JSON)",
            data=result_json,
            file_name="analysis_result.json",
            mime="application/json",
        )


# ── Tab 2: Multi-JD Compare ────────────────────────────────

with tab_multi:
    st.markdown("### 📋 Compare Resume Against Multiple Jobs")
    st.caption("Upload your resume once and compare against several job descriptions.")

    multi_resume_file = st.file_uploader(
        "Upload Resume PDF",
        type=["pdf"],
        key="multi_resume",
    )

    num_jds = st.number_input("Number of Job Descriptions", min_value=2, max_value=10, value=3)

    multi_jds = []
    for i in range(int(num_jds)):
        jd = st.text_area(f"Job Description #{i+1}", key=f"multi_jd_{i}", height=150)
        multi_jds.append(jd)

    if st.button("🔄 Compare All", type="primary"):
        if not multi_resume_file:
            st.error("Please upload a resume.")
        elif not all(jd.strip() for jd in multi_jds):
            st.error("Please fill in all job descriptions.")
        elif not api_key:
            st.error("Please enter your OpenAI API key in the sidebar.")
        else:
            with st.spinner("Comparing against all JDs…"):
                try:
                    os.environ["LLM_MODEL"] = llm_model
                    os.environ["EMBEDDING_MODEL"] = embedding_model
                    get_settings.cache_clear()

                    file_bytes = multi_resume_file.read()
                    resume_text = parse_resume(file_bytes)

                    comparisons = analyze_resume_multi_jd(
                        resume_text, multi_jds
                    )

                    st.markdown("### 📊 Results (ranked by match)")
                    for idx, comp in enumerate(comparisons, 1):
                        with st.expander(
                            f"#{idx} — {comp.get('job_title', 'Unknown')} "
                            f"({comp.get('match_percentage', 0)}% match)",
                            expanded=(idx == 1),
                        ):
                            st.progress(min(comp.get("match_percentage", 0) / 100, 1.0))
                            st.markdown(f"**Top Skills:** {', '.join(comp.get('top_matched_skills', []))}")
                            st.markdown(f"**Key Gaps:** {', '.join(comp.get('key_gaps', []))}")
                            st.markdown(f"**Recommendation:** {comp.get('recommendation', 'N/A')}")

                except Exception as e:
                    st.error(f"❌ Comparison failed: {e}")


# ── Tab 3: Skill Extractor ──────────────────────────────

with tab_skills:
    st.markdown("### 🏷️ Quick Skill Extraction")
    st.caption("Extract technical skills from any text.")

    skill_text = st.text_area("Paste text to extract skills from", height=200, key="skill_input")

    if st.button("Extract Skills"):
        if skill_text.strip():
            skills = extract_skills(skill_text)
            st.markdown(f"**Found {len(skills)} skills:**")
            st.markdown(render_skill_tags(sorted(skills), "skill-matched"), unsafe_allow_html=True)
        else:
            st.warning("Please enter some text.")

    st.divider()

    st.markdown("### 🔀 Quick Keyword Gap")
    col_r, col_j = st.columns(2)
    with col_r:
        gap_resume = st.text_area("Resume Text", height=150, key="gap_resume")
    with col_j:
        gap_jd = st.text_area("JD Text", height=150, key="gap_jd")

    if st.button("Analyze Gap"):
        if gap_resume.strip() and gap_jd.strip():
            gap = keyword_gap_analysis(gap_resume, gap_jd)
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown("**✅ Matched**")
                st.markdown(render_skill_tags(gap["matched_skills"], "skill-matched"), unsafe_allow_html=True)
            with col_b:
                st.markdown("**❌ Missing**")
                st.markdown(render_skill_tags(gap["missing_skills"], "skill-missing"), unsafe_allow_html=True)
            with col_c:
                st.markdown("**🔵 Extra**")
                st.markdown(render_skill_tags(gap["extra_skills"], "skill-extra"), unsafe_allow_html=True)
        else:
            st.warning("Please enter both resume and JD text.")


# ── Tab 4: Evaluation ──────────────────────────────────────

with tab_eval:
    st.markdown("### 📊 Evaluation Metrics")
    st.caption("Run evaluation on sample data to measure retrieval accuracy and skill extraction precision.")

    if st.button("🧪 Run Evaluation"):
        with st.spinner("Running evaluation on sample data…"):
            try:
                from app.evaluator import run_evaluation
                aggregate = run_evaluation()

                if aggregate.num_pairs == 0:
                    st.warning("No sample data found. Add files to `data/sample_resumes/` and `data/sample_jds/`.")
                else:
                    # Aggregate metrics
                    st.markdown("#### 📈 Aggregate Metrics (Macro-Average)")
                    cols = st.columns(5)
                    if aggregate.avg_skill_precision is not None:
                        cols[0].metric("Precision", f"{aggregate.avg_skill_precision:.1%}")
                        cols[1].metric("Recall", f"{aggregate.avg_skill_recall:.1%}")
                        cols[2].metric("F1", f"{aggregate.avg_skill_f1:.1%}")
                    cols[3].metric("Avg Similarity", f"{aggregate.avg_retrieval_similarity:.3f}")
                    cols[4].metric("NDCG@5", f"{aggregate.avg_ndcg:.3f}")

                    st.divider()
                    st.markdown("#### 📄 Per-Pair Results")

                    for pr in aggregate.per_pair:
                        with st.expander(f"📄 {pr.pair_name}", expanded=True):
                            if pr.skill_extraction:
                                se = pr.skill_extraction
                                st.markdown("**Skill Extraction:**")
                                col1, col2, col3 = st.columns(3)
                                col1.metric("Precision", f"{se.precision:.1%}")
                                col2.metric("Recall", f"{se.recall:.1%}")
                                col3.metric("F1 Score", f"{se.f1:.1%}")

                            rt = pr.retrieval
                            st.markdown("**Retrieval Quality:**")
                            col1, col2, col3 = st.columns(3)
                            col1.metric("Avg Similarity", f"{rt.avg_similarity:.3f}")
                            col2.metric("NDCG@5", f"{rt.ndcg_at_k:.3f}")
                            col3.metric("JD Requirements", rt.num_jd_requirements)

                            if rt.hit_rate is not None:
                                st.metric("Hit Rate", f"{rt.hit_rate:.1%}")

            except Exception as e:
                st.error(f"Evaluation failed: {e}")
