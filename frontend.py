from hashlib import sha256
from pathlib import Path, PureWindowsPath

import requests
import streamlit as st

from analysis_schema import grounding_facts
from frontend_results import (
    AnalysisResult,
    LIMITATIONS,
    REVIEW_LABELS,
    metrics,
    preparation_report,
    question_groups,
)
from frontend_ui import feature_highlights, interview_questions, jd_match, overview, resume_evaluation, sidebar, skills
from llm import retry_after_header


ANALYZE_URL = "http://127.0.0.1:8000/analyze"
MAX_RESUME_MIB = 10
MAX_JD_CHARS = 15_000
REQUEST_TIMEOUT = (5, 480)


class FrontendError(ValueError):
    """A safe, actionable message for the Streamlit interface."""


def validate_inputs(resume, job_description: str) -> str | None:
    if len(job_description) > MAX_JD_CHARS:
        return f"Shorten the job description to {MAX_JD_CHARS:,} characters."
    if resume is None:
        return None
    if PureWindowsPath(resume.name).suffix.lower() not in {".pdf", ".docx"}:
        return "Select a PDF or DOCX resume."
    if resume.size > MAX_RESUME_MIB * 1024 * 1024:
        return f"Select a resume no larger than {MAX_RESUME_MIB} MiB."
    if resume.size == 0:
        return "The selected resume is empty."
    return None


def input_signature(resume, job_description: str):
    if resume is None:
        return None
    return (
        resume.name,
        sha256(resume.getbuffer()).digest(),
        sha256(job_description.strip().encode("utf-8")).digest(),
    )


def backend_error(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    hint = detail.casefold() if isinstance(detail, str) else ""
    status = response.status_code
    if status == 429:
        retry_after = retry_after_header(response.headers.get("Retry-After"))
        if retry_after and retry_after.isdecimal():
            return f"Groq is rate limiting requests. Wait {retry_after} seconds before trying again."
        if retry_after:
            return f"Groq is rate limiting requests. Try again after {retry_after}."
        return "Groq is rate limiting requests. Wait for your quota to reset before trying again."
    if status == 503:
        return "Groq is unavailable or missing configuration. Check GROQ_API_KEY in the backend environment."
    if status == 504:
        return "Groq took too long to respond. Wait a moment before starting another analysis."
    if status == 415:
        return "The backend accepts PDF and DOCX resumes."
    if status == 413:
        if "job description" in hint:
            return f"Shorten the job description to {MAX_JD_CHARS:,} characters."
        if "page" in hint or "resume text" in hint or "expanded docx" in hint:
            return "The resume exceeds a document processing limit. Upload a shorter or smaller document."
        return f"The upload is too large. Use a resume up to {MAX_RESUME_MIB} MiB and a shorter job description."
    if status == 422:
        if "image-only" in hint or "scanned" in hint:
            return "This PDF has insufficient readable text. Export a text-based PDF or upload a DOCX."
        if "unlock" in hint or "protected" in hint:
            return "The resume is locked or unreadable. Upload a valid, unlocked PDF or DOCX."
        if "insufficient readable text" in hint:
            return "The resume has too little readable text. Upload a copy with selectable text."
        return "The resume or form could not be read. Check the document and upload a valid PDF or DOCX."
    if status == 400:
        return "The upload could not be read. Select the document again and resubmit."
    if status == 502:
        if "credentials" in hint:
            return "Groq rejected the backend credentials. Check GROQ_API_KEY and the configured model."
        return "The AI service did not return a usable analysis. Try again after a short wait."
    return "The server could not complete the analysis. Try again after a short wait."


def request_analysis(resume, job_description: str) -> AnalysisResult:
    try:
        response = requests.post(
            ANALYZE_URL,
            files={"file": (resume.name, resume.getvalue(), resume.type or "application/octet-stream")},
            data={"job_description": job_description.strip()},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.Timeout:
        raise FrontendError("The analysis request timed out. Wait before trying again.") from None
    except requests.ConnectionError:
        raise FrontendError("Could not connect to the analysis backend. Start FastAPI and try again.") from None
    except requests.RequestException:
        raise FrontendError("Could not reach the analysis backend. Check that it is running and try again.") from None

    if response.status_code != 200:
        raise FrontendError(backend_error(response))
    try:
        return AnalysisResult.model_validate(response.json())
    except ValueError:
        raise FrontendError("The backend returned an invalid analysis response. Try again after a short wait.") from None


def clear_results():
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("analysis_input", None)


def show_results(result: AnalysisResult):
    with st.container(key="iai-results"):
        st.header("Interview preparation", anchor="interview-results")
        with st.container(horizontal=True, key="iai-actions"):
            st.download_button(
                "Download preparation report",
                preparation_report(result),
                file_name="interviewai-preparation.md",
                mime="text/markdown",
                on_click="ignore",
                icon=":material/download:",
            )
            st.button("Clear results", on_click=clear_results, icon=":material/restart_alt:")

        summary = metrics(result)
        with st.container(key="iai-metrics"):
            for column, (label, value) in zip(st.columns(len(summary)), summary.items()):
                column.metric(label, value, border=True)

        overview_tab, evaluation_tab, skills_tab, jd_tab, questions_tab = st.tabs(
            ["Overview", "Resume Evaluation", "Skill Analysis", "JD Match", "Interview Questions"],
        )
        with overview_tab:
            overview(result.candidate_profile)
        with evaluation_tab:
            resume_evaluation(result.resume_evaluation)
        with skills_tab:
            skills(result.candidate_profile)
        with jd_tab:
            jd_match(result.jd_analysis)
        with questions_tab:
            st.caption(REVIEW_LABELS[result.review_status])
            facts = grounding_facts(result.candidate_profile, result.jd_analysis)
            for label, items in question_groups(result):
                with st.expander(f"{label} ({len(items)})", expanded=label == "Technical"):
                    interview_questions(items, facts)
            st.caption(LIMITATIONS)


def main():
    st.set_page_config(
        page_title="InterviewAI", page_icon=":material/work:", layout="wide", initial_sidebar_state="auto",
    )
    st.html(Path(__file__).with_name(".streamlit") / "interviewai.css")
    with st.container(key="iai-brand", gap="xxsmall"):
        st.title("InterviewAI")
        st.html("""
            <p class="iai-tagline">AI-powered personalized interview preparation.</p>
            <p class="iai-intro">Build a practice plan around your experience and the skills your target role calls for.</p>
        """)
    feature_highlights()

    with st.container(border=True, key="iai-setup"):
        st.subheader("Start an analysis", anchor="start-analysis")
        upload_column, jd_column = st.columns([1, 1.3], gap="medium")
        with upload_column:
            resume = st.file_uploader(
                "Resume", type=["pdf", "docx"], max_upload_size=MAX_RESUME_MIB,
                help="Upload a text-based PDF or DOCX up to 10 MiB.",
            )
        with jd_column:
            job_description = st.text_area(
                "Job description (optional)", height=135, max_chars=MAX_JD_CHARS,
                placeholder="Paste the job description, including any required and preferred skills.",
                help="Up to 15,000 characters.",
            )
        st.caption(
            "Groq processes the extracted resume text and any job description you submit. "
            "Remove sensitive details you don’t want to share."
        )
        error = validate_inputs(resume, job_description)
        if error:
            st.error(error)
        signature = input_signature(resume, job_description) if not error else None
        if st.session_state.get("analysis_result") is not None and st.session_state.get("analysis_input") != signature:
            clear_results()

        if st.button(
            "Analyze and Generate Interview Questions", type="primary", icon=":material/auto_awesome:",
            disabled=signature is None or st.session_state.get("analyzing", False),
        ):
            clear_results()
            st.session_state["analyzing"] = True
            try:
                with st.spinner(
                    "Preparing your interview questions. This may take one to two minutes or longer "
                    "because of Groq’s free-tier limits."
                ):
                    result = request_analysis(resume, job_description)
                st.session_state["analysis_result"] = result
                st.session_state["analysis_input"] = signature
            except FrontendError as exc:
                st.error(str(exc))
            finally:
                st.session_state["analyzing"] = False

    result = st.session_state.get("analysis_result")
    if result is not None:
        show_results(result)
    sidebar(has_results=result is not None)


if __name__ == "__main__":
    main()
