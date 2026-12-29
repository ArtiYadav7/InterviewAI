import shutil

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from graph import AnalysisOutputError, build_graph, require_object, require_questions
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
        "final_output": {}
    }

    try:
        result = require_object(workflow.invoke(initial_state), "Analysis workflow")
        profile = require_object(result.get("enhanced_profile"), "Candidate profile")
        questions = require_questions(result.get("final_output"), bool(jd), "Interview questions")
        jd_analysis = require_object(result.get("jd_analysis"), "JD analysis") if jd else None
    except AnalysisOutputError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "success": True,
        "candidate_profile": profile,
        "jd_analysis": jd_analysis,
        "interview_questions": questions,
    }
