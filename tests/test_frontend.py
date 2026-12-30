from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import pytest
import requests
from streamlit.testing.v1 import AppTest

import frontend
import frontend_ui
from analysis_schema import CandidateProfile
from frontend_results import AnalysisResult, REVIEW_LABELS, jd_markdown, metrics, preparation_report
from resume_evaluation import evaluate_resume


QUESTION = {
    "id": "technical-1",
    "text": "How did you use Python in the Beacon project?",
    "category": "technical",
    "difficulty": "intermediate",
    "grounding_reference": "project:1",
}
JD_QUESTION = {
    **QUESTION, "text": "How would you deploy the service using Docker?", "id": "jd_specific-1",
    "category": "jd_specific", "grounding_reference": "jd:required:2",
}
RESULT = {
    "success": True,
    "candidate_profile": {
        "name": "Alex Example",
        "projects": [{"name": "Beacon", "summary": "A Python API project."}],
        "explicit_skills": ["Python"],
        "inferred_skills": [{
            "skill": "API design", "evidence": "A Python API project.", "evidence_reference": "project:1",
        }],
    },
    "jd_analysis": {
        "job_title": "Software Engineer", "required_skills": ["Python", "Docker"],
        "preferred_skills": ["SQL"], "matched_skills": ["Python"],
        "insufficient_evidence_skills": ["Docker", "SQL"], "potential_matches": [],
        "required_skill_coverage_percent": 50.0, "jd_summary": "Develop services.",
    },
    "interview_questions": {
        "technical": [QUESTION], "behavioral": [], "project_based": [], "jd_specific": [JD_QUESTION],
    },
    "review_status": "fallback",
}

EVALUATION_RESUME = """Alex Example
Skills: Python, SQL
Education: Diploma in Community Data, Example College
Projects:
Successfully created a transit dashboard using Python and grouped SQL queries to summarize daily ridership.
I prepared a short guide for the reporting team.
Created a summary report for the weekly review.
Created a summary report for the weekly review.
"""


def evaluation_payload(*, with_jd=True):
    payload = deepcopy(RESULT)
    if not with_jd:
        payload["jd_analysis"] = None
        del payload["interview_questions"]["jd_specific"]
    payload["resume_evaluation"] = evaluate_resume(
        EVALUATION_RESUME,
        CandidateProfile(name="Alex Example", technical_skills=["Python", "SQL"]),
        lambda *args, **kwargs: {"clear_activity": ["activity:1"], "improve_activity": ["activity:2"]},
    ).model_dump()
    return payload


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Frontend tests must not make real HTTP requests.")

    monkeypatch.setattr(requests.sessions.Session, "request", fail)


def fake_response(data, status=200, headers=None):
    return SimpleNamespace(status_code=status, json=lambda: data, headers=headers or {})


def test_metrics_and_markdown_use_actual_counts_and_readable_evidence():
    result = AnalysisResult.model_validate(RESULT)
    assert metrics(result) == {
        "Explicit skills": "1", "Inferred skills": "1", "Validated questions": "2",
        "Required-skill coverage": "50%",
    }
    report = preparation_report(result)
    for expected in (
        "# InterviewAI preparation report", "Alex Example", "API design", "50% required-skill coverage",
        "Technical (1)", "Project-based (0)", "JD-specific (1)", JD_QUESTION["text"],
        "Intermediate", "project:1 — Beacon | A Python API project.".replace("|", r"\|"),
        REVIEW_LABELS["fallback"], "## Limitations",
    ):
        assert expected in report


def test_no_jd_and_missing_optional_resume_fields_have_empty_states():
    payload = deepcopy(RESULT)
    payload["candidate_profile"] = {"explicit_skills": [], "inferred_skills": []}
    payload["jd_analysis"] = None
    payload["interview_questions"] = {"technical": [], "behavioral": [], "project_based": []}
    result = AnalysisResult.model_validate(payload)
    assert "Required-skill coverage" not in metrics(result)
    assert metrics(result)["Validated questions"] == "0"
    report = preparation_report(result)
    assert "No professional summary" in report
    assert "Certifications" in report
    assert "JD-specific" not in report
    assert "Add a job description" in jd_markdown(None)


def test_unknown_required_coverage_is_distinct_from_zero():
    payload = deepcopy(RESULT)
    payload["jd_analysis"]["required_skill_coverage_percent"] = None
    result = AnalysisResult.model_validate(payload)
    assert "Required-skill coverage" not in metrics(result)
    assert "Coverage unavailable" in jd_markdown(result.jd_analysis)
    payload["jd_analysis"]["required_skill_coverage_percent"] = 0
    assert metrics(AnalysisResult.model_validate(payload))["Required-skill coverage"] == "0%"


@pytest.mark.parametrize(("status", "detail", "expected"), [
    (400, "private data", "upload could not be read"),
    (413, "Job description exceeds the limit", "15,000 characters"),
    (413, "Resume upload exceeds the limit", "10 MiB"),
    (415, "private data", "PDF and DOCX"),
    (422, "The PDF has insufficient readable text. Scanned or image-only.", "text-based PDF"),
    (422, "private data", "valid PDF or DOCX"),
    (429, "private data", "Wait 23 seconds"),
    (502, "private data", "did not return a usable analysis"),
    (503, "private data", "GROQ_API_KEY"),
    (504, "private data", "too long"),
    (500, "private data", "server could not complete"),
])
def test_api_errors_are_mapped_without_echoing_response(status, detail, expected):
    response = fake_response({"detail": detail}, status, {"Retry-After": "23"})
    message = frontend.backend_error(response)
    assert expected in message
    assert "private data" not in message


@pytest.mark.parametrize(("failure", "expected"), [
    (requests.ConnectionError("private URL"), "Start FastAPI"),
    (requests.Timeout("private URL"), "timed out"),
    (ValueError("private data"), "invalid analysis response"),
])
def test_request_failure_is_sanitized(monkeypatch, failure, expected):
    def post(*args, **kwargs):
        if isinstance(failure, ValueError):
            def invalid_json():
                raise failure

            return SimpleNamespace(status_code=200, json=invalid_json)
        raise failure

    monkeypatch.setattr(frontend.requests, "post", post)
    resume = SimpleNamespace(name="synthetic.pdf", getvalue=lambda: b"test", type="application/pdf")
    with pytest.raises(frontend.FrontendError, match=expected) as error:
        frontend.request_analysis(resume, "")
    assert "private" not in str(error.value)


def test_input_limits_and_signature_cover_file_bytes_and_jd():
    def resume(name, content, *, size=None):
        stream = BytesIO(content)
        stream.name = name
        stream.size = len(content) if size is None else size
        return stream

    a = resume("same.PDF", b"content a")
    b = resume("same.PDF", b"content b")
    assert frontend.validate_inputs(a, "") is None
    assert frontend.input_signature(a, "") != frontend.input_signature(b, "")
    assert frontend.input_signature(a, "one") != frontend.input_signature(a, "two")
    assert "PDF or DOCX" in frontend.validate_inputs(resume("wrong.txt", b"x"), "")
    assert "10 MiB" in frontend.validate_inputs(resume("same.pdf", b"x", size=11 * 1024 * 1024), "")
    assert "15,000" in frontend.validate_inputs(a, "x" * 15_001)
    assert "empty" in frontend.validate_inputs(resume("empty.docx", b""), "")


def test_redesigned_cards_escape_candidate_text_and_number_questions(monkeypatch):
    payload = deepcopy(RESULT)
    payload["candidate_profile"]["name"] = "<img src=test>"
    payload["candidate_profile"]["explicit_skills"] = ["Python", "<script>"]
    payload["interview_questions"]["technical"].append({
        **QUESTION, "id": "technical-2", "text": "How would you validate input with < and > characters?",
    })
    result = AnalysisResult.model_validate(payload)
    rendered = []
    monkeypatch.setattr(frontend_ui.st, "html", rendered.append)

    frontend_ui.overview(result.candidate_profile)
    frontend_ui.skills(result.candidate_profile)
    frontend_ui.interview_questions(result.interview_questions["technical"], {"project:1": "Beacon"})

    assert "&lt;img src=test&gt;" in rendered[0]
    assert "&lt;script&gt;" in rendered[1]
    assert all("<script>" not in html and "<img src=test>" not in html for html in rendered)
    assert ">01</span>" in rendered[2] and ">02</span>" in rendered[2]
    assert "Intermediate" in rendered[2] and "project:1 — Beacon" in rendered[2]
    assert "&lt; and &gt;" in rendered[2]


def test_redesigned_jd_coverage_and_no_jd_navigation(monkeypatch):
    result = AnalysisResult.model_validate(RESULT)
    rendered = []
    monkeypatch.setattr(frontend_ui.st, "html", rendered.append)
    frontend_ui.jd_match(result.jd_analysis)
    frontend_ui.jd_match(None)
    assert 'max="100" value="50"' in rendered[0]
    assert "Confirmed matches" in rendered[0] and "Skills with insufficient evidence" in rendered[0]
    assert 'href="#start-analysis"' in rendered[1]
    assert "<progress" not in rendered[1]


def test_apptest_renders_results_and_clears_stale_input_without_extra_requests(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return fake_response(RESULT)

    monkeypatch.setattr(frontend.requests, "post", post)
    app = AppTest.from_file(frontend.__file__, default_timeout=10).run()
    assert not app.exception
    assert app.title[0].value == "InterviewAI"
    assert app.button[0].proto.disabled
    assert not calls

    app.file_uploader[0].upload("synthetic.docx", b"synthetic", "application/octet-stream").run()
    app.text_area[0].set_value("Fictional software role").run()
    assert not calls
    app.button[0].click().run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Resume Evaluation", "Skill Analysis", "JD Match", "Interview Questions",
    ]
    assert {metric.label: metric.value for metric in app.metric}["Validated questions"] == "2"
    assert REVIEW_LABELS["fallback"] in [caption.value for caption in app.caption]
    assert len(app.download_button) == 1
    assert calls[0][0].endswith("/analyze")
    assert calls[0][1]["files"]["file"][1] == b"synthetic"
    assert calls[0][1]["data"] == {"job_description": "Fictional software role"}
    assert calls[0][1]["timeout"] == frontend.REQUEST_TIMEOUT

    app.download_button[0].click().run()
    assert len(calls) == 1
    app.text_area[0].set_value("Different fictional role").run()
    assert not app.tabs
    assert len(calls) == 1

    app.button[0].click().run()
    next(button for button in app.button if button.label == "Clear results").click().run()
    assert not app.tabs
    assert len(calls) == 2


@pytest.mark.parametrize("status", ["reviewed", "partial"])
def test_apptest_renders_review_status_without_jd(monkeypatch, status):
    payload = deepcopy(RESULT)
    payload["review_status"] = status
    payload["jd_analysis"] = None
    del payload["interview_questions"]["jd_specific"]
    monkeypatch.setattr(frontend.requests, "post", lambda *args, **kwargs: fake_response(payload))
    app = AppTest.from_file(frontend.__file__, default_timeout=10).run()
    app.file_uploader[0].upload("synthetic.pdf", b"synthetic").run()
    app.button[0].click().run()
    assert not app.exception
    assert REVIEW_LABELS[status] in [caption.value for caption in app.caption]
    assert "Required-skill coverage" not in [metric.label for metric in app.metric]
    assert not any("JD-specific" in item.label for item in app.expander)


@pytest.mark.parametrize("with_jd", [False, True])
def test_completed_evaluation_renders_and_uses_current_session(monkeypatch, with_jd):
    payload = evaluation_payload(with_jd=with_jd)
    evaluation = payload["resume_evaluation"]
    calls = []

    def post(*args, **kwargs):
        calls.append(kwargs)
        return fake_response(payload)

    monkeypatch.setattr(frontend.requests, "post", post)
    app = AppTest.from_file(frontend.__file__, default_timeout=10).run()
    app.file_uploader[0].upload("synthetic.pdf", b"synthetic resume").run()
    if with_jd:
        app.text_area[0].set_value("Fictional role").run()
    app.button[0].click().run()
    assert not app.exception
    evaluation_tab = app.tabs[1]
    assert evaluation_tab.label == "Resume Evaluation"
    summary = {item.label: item.value for item in app.metric}
    assert summary["Resume quality"] == f'{evaluation["overall_score"]}/100'
    assert summary["ATS readability estimate"] == f'{evaluation["ats_readability"]["score"]}/20'
    assert ("Required-skill coverage" in summary) == with_jd
    html = "\n".join(item.proto.body for item in evaluation_tab.get("html"))
    assert evaluation["score_interpretation"] in html
    assert html.count("<details ") == 6
    for key, label in frontend_ui.EVALUATION_SECTIONS.items():
        section = evaluation["section_scores"][key]
        assert f'aria-label="{label}" value="{section["score"]}" max="{section["max_points"]}"' in html
    assert "I prepared a short guide" in html
    assert any("Prepared a short guide" in item.value for item in evaluation_tab.code)

    app.download_button[0].click().run()
    app.run()  # A regular widget rerun also reuses the cached result.
    assert len(calls) == 1
    app.file_uploader[0].upload("synthetic.pdf", b"different resume").run()
    assert not app.tabs
    assert "analysis_result" not in app.session_state
    assert len(calls) == 1
    app.button[0].click().run()
    next(button for button in app.button if button.label == "Clear results").click().run()
    assert not app.tabs
    assert len(calls) == 2


@pytest.mark.parametrize("state", ["legacy", "unavailable", "malformed"])
def test_optional_evaluation_failure_keeps_questions_and_avoids_fake_score(monkeypatch, state):
    payload = deepcopy(RESULT)
    if state == "unavailable":
        payload["resume_evaluation"] = {"status": "unavailable", "overall_score": None}
    elif state == "malformed":
        payload["resume_evaluation"] = {"status": "completed", "overall_score": 100}
    monkeypatch.setattr(frontend.requests, "post", lambda *args, **kwargs: fake_response(payload))
    app = AppTest.from_file(frontend.__file__, default_timeout=10).run()
    app.file_uploader[0].upload("synthetic.pdf", b"fixture").run()
    app.button[0].click().run()
    assert not app.exception
    assert "unavailable" in app.tabs[1].info[0].value
    assert all(metric.label != "Resume quality" for metric in app.metric)
    assert "unavailable" in preparation_report(AnalysisResult.model_validate(payload))
    assert QUESTION["text"] in preparation_report(AnalysisResult.model_validate(payload))


def test_report_contains_evaluation_sections_and_orders_recommendations():
    payload = evaluation_payload()
    evaluation = payload["resume_evaluation"]
    high = {**evaluation["recommendations"][0], "title": "Check evidence first", "priority": "high"}
    low = {**evaluation["recommendations"][0], "title": "Review wording later", "priority": "low"}
    evaluation["recommendations"] = [low, high]
    report = preparation_report(AnalysisResult.model_validate(payload))
    assert report.index("Check evidence first") < report.index("Review wording later")
    for text in (
        "Candidate overview", "Skill analysis", "JD match", "Interview questions",
        "Resume evaluation", "Section scores", "Strengths", "Weaknesses", "Missing or incomplete information",
        "ATS readability assessment", "Detected parsing issues", "General ATS best practices",
        "Supporting evidence", "Suggested resume bullet improvements", "Evaluation limitations",
        "I prepared a short guide", "Prepared a short guide", "Question for you", "50% required-skill coverage",
        *frontend_ui.EVALUATION_SECTIONS.values(),
    ):
        assert text in report


def test_empty_evaluation_lists_and_missing_optional_fields(monkeypatch):
    payload = evaluation_payload()
    evaluation = payload["resume_evaluation"]
    evaluation["recommendations"] = []
    evaluation["bullet_improvements"] = []
    for finding in evaluation["strengths"]:
        finding.pop("suggestion", None)
    result = AnalysisResult.model_validate(payload)
    report = preparation_report(result)
    assert "No improvement recommendations were listed" in report
    assert "No bullet improvements were listed" in report
    rendered = []
    monkeypatch.setattr(frontend_ui.st, "html", rendered.append)
    frontend_ui.resume_evaluation(result.resume_evaluation)
    assert any("No improvement recommendations were listed" in html for html in rendered)


def test_evaluation_renders_escaped_text_and_uses_literal_code_for_copy(monkeypatch):
    payload = evaluation_payload()
    evaluation = payload["resume_evaluation"]
    unsafe = '<svg onload="alert(1)"><script>alert(1)</script>'
    evaluation["recommendations"][0].update(title=unsafe, issue=unsafe, action=unsafe, evidence=[unsafe])
    edited = evaluation["bullet_improvements"][0]
    edited["original_excerpt"] = f"I {unsafe}"
    edited["improved_wording"] = unsafe
    edited.pop("candidate_question", None)
    result = AnalysisResult.model_validate(payload)
    assert isinstance(result.resume_evaluation, frontend_ui.ResumeEvaluation)
    rendered, code = [], []
    monkeypatch.setattr(frontend_ui.st, "html", rendered.append)
    monkeypatch.setattr(frontend_ui.st, "code", lambda text, **kwargs: code.append((text, kwargs)))
    frontend_ui.resume_evaluation(result.resume_evaluation)
    assert "&lt;svg" in "".join(rendered)
    assert unsafe not in "".join(rendered)
    assert any(text == unsafe and options["wrap_lines"] for text, options in code)
    report = preparation_report(result)
    assert unsafe not in report and r"\<svg" in report
