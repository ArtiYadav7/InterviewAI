from fastapi import FastAPI, UploadFile, File
import shutil
from fastapi import Form
from graph import build_graph
from resume_parser import extract_text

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

    result = workflow.invoke({
        "resume_text": text,
        "job_description": job_description,
        "profile": {},
        "enhanced_profile": {},
        "questions": {},
        "final_output": {}
    })

    return {
        "success": True,
        "candidate_profile": result["enhanced_profile"],
        "interview_questions": result["final_output"]
    }
