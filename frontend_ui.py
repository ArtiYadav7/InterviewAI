from html import escape

import streamlit as st

from analysis_schema import EnhancedProfile, InterviewQuestion, JDAnalysis
from frontend_results import (
    ATS_NOTE,
    COVERAGE_NOTE,
    EVALUATION_SECTIONS,
    EVALUATION_UNAVAILABLE,
    NO_EVIDENCE,
    RESUME_SCORE_NOTE,
    criterion_label,
    evaluation_findings,
    ordered_recommendations,
)
from resume_evaluation import Recommendation, ResumeEvaluation, UnavailableEvaluation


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
            "5. Review the questions and retain validated drafts if needed.\n"
            "6. Evaluate how the resume presents its evidence."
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


def evidence_list(excerpts: list[str]) -> str:
    if not excerpts:
        return f'<p class="iai-muted">{NO_EVIDENCE}</p>'
    items = "".join(f"<li>{escape(excerpt)}</li>" for excerpt in excerpts)
    return f'<ul class="iai-excerpts" aria-label="Supporting evidence">{items}</ul>'


def score_indicator(label: str, points: int, maximum: int) -> str:
    return (
        f'<span class="iai-coverage iai-score"><span>{escape(label)}</span>'
        f'<strong>{points}/{maximum}</strong>'
        f'<progress aria-label="{escape(label)}" value="{points}" max="{maximum}">'
        f'{points}/{maximum}</progress></span>'
    )


def evaluation_scores(evaluation: ResumeEvaluation):
    st.html(
        '<section class="iai-card iai-evaluation-summary">'
        f'{score_indicator("Overall resume quality", evaluation.overall_score, 100)}'
        f'<p><strong>{escape(evaluation.score_interpretation)}</strong></p>'
        f'<p class="iai-muted">{RESUME_SCORE_NOTE}</p></section>'
    )
    st.subheader("Section scores", anchor="resume-section-scores")
    st.caption("Open a score to inspect the checks and supporting evidence.")
    rows = []
    for key, label in EVALUATION_SECTIONS.items():
        section = evaluation.section_scores[key]
        checks = "".join(
            f'<li><strong>{check.points}/{check.max_points}</strong> · {escape(check.criterion)}'
            f'{evidence_list(check.evidence)}</li>'
            for check in section.checks.values()
        )
        rows.append(
            '<details class="iai-card iai-score-detail">'
            f'<summary>{score_indicator(label, section.score, section.max_points)}</summary>'
            f'<ul class="iai-entries" role="list">{checks}</ul></details>'
        )
    st.html(f'<div class="iai-stack">{"".join(rows)}</div>')


def recommendation_cards(items: list[Recommendation], empty: str) -> str:
    if not items:
        return f'<p class="iai-muted">{escape(empty)}</p>'
    cards = []
    for item in ordered_recommendations(items):
        tone = {"high": "amber", "medium": "blue", "low": "neutral"}[item.priority]
        cards.append(
            f'<article class="iai-card iai-recommendation"><h4>{escape(item.title)}</h4>'
            f'<p class="iai-recommendation-meta"><span class="iai-tag iai-{tone}">'
            f'{item.priority.title()} priority</span> {escape(item.section)} · '
            f'{escape(criterion_label(item.criterion))}</p>'
            f'<p>{escape(item.issue)}</p><p><strong>Action</strong> · {escape(item.action)}</p>'
            f'{evidence_list(item.evidence)}</article>'
        )
    return f'<div class="iai-stack">{"".join(cards)}</div>'


def resume_evaluation(evaluation: ResumeEvaluation | UnavailableEvaluation | None):
    with st.container(key="iai-evaluation"):
        st.subheader("Resume evaluation", anchor="resume-evaluation")
        if not isinstance(evaluation, ResumeEvaluation):
            st.info(EVALUATION_UNAVAILABLE)
            return
        evaluation_scores(evaluation)

        for title, items, empty in evaluation_findings(evaluation):
            st.subheader(title)
            findings = "".join(
                f'<li><strong>{escape(item.message)}</strong>'
                + (f'<p>{escape(item.suggestion)}</p>' if item.suggestion else "")
                + (evidence_list(item.evidence) if item.evidence else "")
                + "</li>" for item in items
            )
            st.html(f'<div class="iai-card"><ul class="iai-entries" role="list">{findings}</ul></div>' if items
                    else f'<p class="iai-muted">{escape(empty)}</p>')

        st.subheader("Prioritized improvement recommendations", anchor="resume-recommendations")
        st.html(recommendation_cards(evaluation.recommendations, "No improvement recommendations were listed."))

        st.subheader("ATS readability assessment", anchor="resume-ats")
        ats = evaluation.ats_readability
        st.html(
            '<section class="iai-card iai-evaluation-summary">'
            f'{score_indicator("ATS readability estimate", ats.score, ats.max_points)}'
            f'<p class="iai-muted">{ATS_NOTE}</p></section>'
        )
        st.markdown("#### Detected parsing issues")
        if ats.detected_issues:
            st.html(recommendation_cards(ats.detected_issues, "No parsing issues were reported."))
        elif ats.potential_parsing_issues:
            st.html(evidence_list(ats.potential_parsing_issues))
        else:
            st.caption("No parsing issues were reported.")
        st.markdown("#### General ATS best practices")
        practices = "".join(f"<li>{escape(practice)}</li>" for practice in ats.best_practices)
        if practices:
            st.html(f'<ul class="iai-ats-practices">{practices}</ul>')
        else:
            st.caption("No general guidance was listed.")
        st.caption("Assessment limits are explained below.")

        st.subheader("Suggested resume bullet improvements", anchor="resume-bullets")
        if evaluation.bullet_improvements:
            st.caption("Review suggested wording against your resume before using it. Your uploaded file is unchanged.")
        else:
            st.caption("No bullet improvements were listed.")
        for item in evaluation.bullet_improvements:
            with st.container(border=True):
                st.html(f'<p class="iai-evaluation-text"><strong>Issue</strong> · {escape(item.issue)}</p>')
                original, suggested = st.columns(2)
                with original:
                    st.markdown("#### Original excerpt")
                    st.html(f'<p class="iai-evaluation-text">{escape(item.original_excerpt)}</p>')
                with suggested:
                    st.markdown("#### Suggested wording")
                    st.code(item.improved_wording, language=None, wrap_lines=True)
                st.html(f'<p class="iai-evaluation-text"><strong>Why</strong> · {escape(item.explanation)}</p>')
                if item.candidate_question:
                    st.html(
                        '<p class="iai-evaluation-text"><strong>Question for you</strong> · '
                        f'{escape(item.candidate_question)}</p>'
                    )

        with st.expander("Evaluation limitations"):
            limitations = "".join(f"<li>{escape(item)}</li>" for item in evaluation.limitations)
            if limitations:
                st.html(f'<ul class="iai-ats-practices">{limitations}</ul>')
            else:
                st.caption("No additional evaluation limitations were listed.")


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
