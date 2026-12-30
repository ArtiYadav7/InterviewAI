import re
from io import BytesIO

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from analysis_schema import AnalysisOutputError, EnhancedProfile, JDAnalysis, validate_output, validate_questions
from graph import build_graph, require_object
from llm import LLMError
from resume_evaluation import ResumeEvaluation, UnavailableEvaluation
from resume_parser import DocumentError, document_extension, extract_text
from state import ResumeState


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_JD_CHARS = 15_000
MULTIPART_OVERHEAD_BYTES = 64 * 1024

EMAIL = re.compile(r"(?<![\w.!#$%&'*+/=?^_{|}~-])[\w.!#$%&'*+/=?^_{|}~-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+")
LABELED_PHONE = re.compile(
    r"(\b(?:phone|mobile|cell|tel(?:ephone)?)[ \t]*:[ \t]*)\+?\d{8,15}\b"
    r"(?:[ \t]*(?:ext\.?|x)[ \t]*\d{1,6}\b)?",
    re.IGNORECASE,
)
FORMATTED_PHONE = re.compile(
    r"(?<!\w)(?:\+\d(?:[ \t().-]*\d){7,14}|"
    r"(?:1[ .-])?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]\d{4})"
    r"(?:[ \t]*(?:ext\.?|x)[ \t]*\d{1,6})?(?!\w)",
    re.IGNORECASE,
)


def redact_contacts(text: str) -> str:
    text = EMAIL.sub("[email omitted]", text)
    text = LABELED_PHONE.sub(r"\1[phone omitted]", text)
    return FORMATTED_PHONE.sub("[phone omitted]", text)


class AnalyzeBodyLimit:
    """Bound multipart input before FastAPI can spool the entire upload."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].removeprefix(scope.get("root_path", "")) != "/analyze"
        ):
            await self.app(scope, receive, send)
            return

        received = 0
        # Include the file, up to four UTF-8 bytes per JD character, and multipart headers.
        max_body_bytes = MAX_UPLOAD_BYTES + 4 * MAX_JD_CHARS + MULTIPART_OVERHEAD_BYTES

        async def receive_bounded():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_body_bytes:
                    raise HTTPException(413, "The multipart request exceeds the upload size limit.")
            return message

        await self.app(scope, receive_bounded, send)


app = FastAPI()
app.add_middleware(AnalyzeBodyLimit)
workflow = build_graph()


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": "Provide a resume in the file field and an optional text job_description."},
    )


@app.exception_handler(StarletteHTTPException)
async def sanitize_http_error(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 400 and request.method == "POST" and request.url.path == "/analyze":
        if isinstance(exc.detail, str) and exc.detail.startswith("Part exceeded maximum size"):
            return JSONResponse(
                status_code=413,
                content={"detail": f"Job descriptions are limited to {MAX_JD_CHARS:,} characters."},
            )
        return JSONResponse(status_code=400, content={"detail": "The multipart upload could not be read."})
    return await http_exception_handler(request, exc)


@app.get("/")
def home():
    return {"status": "AI LangGraph system running"}


@app.post("/analyze")
def analyze(file: UploadFile = File(...), job_description: str = Form("")):
    try:
        with file.file as upload:
            filename = file.filename or ""
            document_extension(filename)
            if len(job_description) > MAX_JD_CHARS:
                raise HTTPException(413, f"Job description exceeds the {MAX_JD_CHARS:,}-character limit.")
            upload_limit = f"Resume upload exceeds the {MAX_UPLOAD_BYTES / (1024 ** 2):g} MB limit."
            if file.size is not None and file.size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, upload_limit)
            payload = upload.read(MAX_UPLOAD_BYTES + 1)
            if len(payload) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, upload_limit)

        with BytesIO(payload) as document:
            text = redact_contacts(extract_text(document, filename))
        del payload

        jd = redact_contacts(job_description.strip())
        initial_state: ResumeState = {
            "resume_text": text,
            "job_description": jd,
            "profile": {},
            "enhanced_profile": {},
            "jd_analysis": None,
            "questions": {},
            "final_output": {},
            "review_status": None,
            "resume_evaluation": None,
        }
        result = require_object(workflow.invoke(initial_state), "Analysis workflow")
        profile = validate_output(EnhancedProfile, result.get("enhanced_profile"), "Candidate profile")
        jd_analysis = validate_output(JDAnalysis, result.get("jd_analysis"), "JD analysis") if jd else None
        questions = validate_questions(
            result.get("final_output"), profile, jd_analysis, "Interview questions", resume_text=text,
        )
        status = result.get("review_status")
        if status not in ("reviewed", "partial", "fallback"):
            raise AnalysisOutputError("Analysis workflow did not return a valid review status.")
    except DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    except LLMError as exc:
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(exc.status_code, str(exc), headers=headers) from None
    except AnalysisOutputError as exc:
        raise HTTPException(502, str(exc)) from None
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(500, "An unexpected error prevented analysis. Please try again.") from None

    try:
        evaluation = validate_output(ResumeEvaluation, result.get("resume_evaluation"), "Resume evaluation")
    except AnalysisOutputError:
        evaluation = UnavailableEvaluation()

    return {
        "success": True,
        "candidate_profile": profile.model_dump(),
        "jd_analysis": jd_analysis.model_dump() if jd_analysis else None,
        "interview_questions": questions,
        "review_status": status,
        "resume_evaluation": evaluation.model_dump(),
    }
