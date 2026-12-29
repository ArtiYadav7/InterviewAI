import shutil

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from analysis_schema import AnalysisOutputError, EnhancedProfile, JDAnalysis, validate_output, validate_questions
from graph import build_graph, require_object
from resume_parser import extract_text
from state import ResumeState

app = FastAPI()

workflow = build_graph()


@app.get("/")
def home():
    return {"status": "AI LangGraph system running"}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    job_description: str = Form("")
):

    path = f"temp_{file.filename}"

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text(path)

    jd = job_description.strip()
    initial_state: ResumeState = {
        "resume_text": text,
        "job_description": jd,
        "profile": {},
        "enhanced_profile": {},
        "jd_analysis": None,
        "questions": {},
        "final_output": {},
        "review_status": None,
    }

    try:
        result = require_object(workflow.invoke(initial_state), "Analysis workflow")
        profile = validate_output(EnhancedProfile, result.get("enhanced_profile"), "Candidate profile")
        jd_analysis = validate_output(JDAnalysis, result.get("jd_analysis"), "JD analysis") if jd else None
        questions = validate_questions(result.get("final_output"), profile, jd_analysis, "Interview questions")
        status = result.get("review_status")
        if status not in ("reviewed", "partial", "fallback"):
            raise AnalysisOutputError("Analysis workflow did not return a valid review status.")
    except AnalysisOutputError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "success": True,
        "candidate_profile": profile.model_dump(),
        "jd_analysis": jd_analysis.model_dump() if jd_analysis else None,
        "interview_questions": questions,
        "review_status": status,
    }
