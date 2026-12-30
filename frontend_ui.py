from html import escape

import streamlit as st

from analysis_schema import EnhancedProfile, InterviewQuestion, JDAnalysis
from frontend_results import COVERAGE_NOTE


def feature_highlights():
    features = [
        ("description", "Resume Intelligence", "See the experience and projects your resume communicates."),
        ("fact_check", "Skill Matching", "Compare your skills with the requirements of a target role."),
        ("quiz", "Personalized Questions", "Practice with questions grounded in your background."),
    ]
    cards = "".join(
        f'<article class="iai-feature iai-card"><span class="iai-icon" aria-hidden="true">{icon}</span>'
        f'<div><h2>{name}</h2><p>{description}</p></div></article>'
        for icon, name, description in features
    )
    st.html(f'<div class="iai-features">{cards}</div>')


def sidebar(has_results: bool):
    with st.sidebar:
        st.markdown("### InterviewAI")
        results_link = '<a href="#interview-results">Interview preparation</a>' if has_results else ""
        st.html(f"""
            <nav class="iai-nav" aria-label="InterviewAI workspace">
              <a href="#start-analysis">Start an analysis</a>
              {results_link}
            </nav>
        """)
        st.markdown("#### How the agents work")
        st.markdown(
            "1. Extract your candidate profile.\n"
            "2. Separate explicit and inferred skills.\n"
            "3. Compare skills with your job description, if supplied.\n"
            "4. Generate interview questions.\n"
            "5. Review the questions and retain validated drafts if needed."
        )
        st.markdown("#### Technology")
        st.html(tags(["Streamlit", "FastAPI", "LangGraph", "Groq"]))


def tags(values: list[str], tone: str = "neutral") -> str:
    if not values:
        return '<p class="iai-muted">None listed.</p>'
    items = "".join(f'<li class="iai-tag iai-{tone}">{escape(value)}</li>' for value in values)
    return f'<ul class="iai-tags" role="list">{items}</ul>'


def overview(profile: EnhancedProfile):
    sections = [
        ("Education", [(item, "") for item in profile.education]),
        ("Work experience", [
            (entry.role, " · ".join(filter(None, [entry.company, entry.summary])))
            for entry in profile.work_experience
        ]),
        ("Projects", [(entry.name, entry.summary) for entry in profile.projects]),
        ("Certifications", [(item, "") for item in profile.certifications]),
    ]
    cards = []
    for title, entries in sections:
        rows = []
        for name, detail in entries:
            description = f'<p class="iai-muted">{escape(detail)}</p>' if detail else ""
            rows.append(f"<li><strong>{escape(name)}</strong>{description}</li>")
        body = f'<ul class="iai-entries">{"".join(rows)}</ul>' if rows else '<p class="iai-muted">None listed.</p>'
        cards.append(f'<section class="iai-card"><h3>{title}</h3>{body}</section>')

    st.html(
        f'<section class="iai-card iai-profile"><h3>{escape(profile.name or "Candidate overview")}</h3>'
        f'<p>{escape(profile.professional_summary or "No professional summary was available.")}</p></section>'
        f'<div class="iai-grid">{"".join(cards)}</div>'
    )


def skills(profile: EnhancedProfile):
    inferred = "".join(
        f'<li><strong>{escape(item.skill)}</strong><p>{escape(item.evidence)}</p>'
        f'<p class="iai-muted iai-reference">{escape(item.evidence_reference)}</p></li>'
        for item in profile.inferred_skills
    )
    evidence = (
        f'<ul class="iai-entries iai-evidence">{inferred}</ul>'
        if inferred else '<p class="iai-muted">No inferred skills were returned.</p>'
    )
    st.html(f"""
        <div class="iai-grid iai-skill-grid">
          <section class="iai-card">
            <h3>Explicit technical skills</h3>
            {tags(profile.explicit_skills, "blue")}
          </section>
          <section class="iai-card">
            <h3>Inferred skills</h3>
            <p class="iai-muted">The resume suggests these skills. They are not confirmed experience.</p>
            {evidence}
          </section>
        </div>
    """)


def jd_match(jd: JDAnalysis | None):
    if jd is None:
        st.html("""
            <section class="iai-card">
              <h3>No job description provided</h3>
              <p>Add a job description to compare required and preferred skills with your resume.</p>
              <a class="iai-link" href="#start-analysis">Add a job description</a>
            </section>
        """)
        return

    value = jd.required_skill_coverage_percent
    if value is None:
        coverage = '<p class="iai-muted">Coverage is unavailable because the JD had no identifiable required skills.</p>'
    else:
        coverage = (
            '<div class="iai-coverage"><span id="coverage-label">Required-skill coverage</span>'
            f'<strong>{value:g}%</strong><progress aria-labelledby="coverage-label" max="100" value="{value:g}">'
            f'{value:g}%</progress></div>'
        )
    groups = [
        ("Required skills", jd.required_skills, "neutral"),
        ("Preferred skills", jd.preferred_skills, "blue"),
        ("Confirmed matches", jd.matched_skills, "green"),
        ("Skills with insufficient evidence", jd.insufficient_evidence_skills, "amber"),
        ("Potential inferred matches", jd.potential_matches, "blue"),
    ]
    cards = "".join(
        f'<section class="iai-card"><h3>{title}</h3>{tags(values, tone)}</section>'
        for title, values, tone in groups
    )
    st.html(
        f'<section class="iai-card iai-profile"><h3>{escape(jd.job_title or "Target role")}</h3>'
        f'<p>{escape(jd.jd_summary)}</p>{coverage}<p class="iai-muted">{escape(COVERAGE_NOTE)}</p></section>'
        f'<div class="iai-grid">{cards}</div>'
    )


def interview_questions(items: list[InterviewQuestion], facts: dict[str, str]):
    if not items:
        st.html('<p class="iai-muted">No validated questions were available in this category.</p>')
        return
    rows = []
    for number, question in enumerate(items, 1):
        reference = question.grounding_reference
        evidence = facts.get(reference)
        grounding = f"{reference} — {evidence}" if evidence else reference
        tone = {"beginner": "green", "intermediate": "blue", "advanced": "amber"}[question.difficulty]
        rows.append(f"""
            <li class="iai-question">
              <span class="iai-question-number" aria-hidden="true">{number:02}</span>
              <div>
                <p class="iai-question-text"><strong>{escape(question.text)}</strong></p>
                <p class="iai-question-meta">
                  <span class="iai-tag iai-{tone}">{question.difficulty.title()}</span>
                  <span class="iai-reference">{escape(grounding)}</span>
                </p>
              </div>
            </li>
        """)
    st.html(f'<ol class="iai-questions" role="list">{"".join(rows)}</ol>')
