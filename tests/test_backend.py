import json
from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile
from types import SimpleNamespace

import pytest
import requests
from docx import Document
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfplumber.utils.exceptions import PdfminerException
from starlette import formparsers

import app
import graph
import llm
import resume_parser as parser
from analysis_schema import question_draft_schema


PRIVATE_MARKER = "SYNTHETIC_PRIVATE_VALUE"


def pdf_bytes(*pages):
    """Build a small text PDF, with a one-pixel image on any page set to None."""
    kids = " ".join(f"{3 + index * 2} 0 R" for index in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {len(pages)} /Kids [{kids}] >>".encode(),
    ]
    for lines in pages:
        if lines is None:
            stream = b"q 12 0 0 12 20 720 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x80 EI Q"
        else:
            commands = [b"BT /F1 12 Tf 20 720 Td"]
            for index, line in enumerate(lines):
                value = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if index:
                    commands.append(b"0 -16 Td")
                commands.append(f"({value}) Tj".encode())
            stream = b"\n".join([*commands, b"ET"])
        content_id = len(objects) + 2
        objects.extend([
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
                "/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            ).encode(),
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        ])

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, content in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + content + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(pdf)


def docx_bytes(*paragraphs, with_table=False):
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if with_table:
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).merge(table.cell(0, 1)).text = "Technical skills"
        table.cell(1, 0).text = "Python and PostgreSQL"
        table.cell(1, 1).text = "Beacon project"
        nested = table.cell(1, 1).add_table(rows=1, cols=1)
        nested.cell(0, 0).text = "REST API design"
        document.add_paragraph("Bachelor of Engineering")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def prevent_real_requests(monkeypatch):
    monkeypatch.setenv("GROQ_PACING_ENABLED", "false")
    def forbidden(*args, **kwargs):
        pytest.fail("This test attempted a real LLM or HTTP request.")

    monkeypatch.setattr(graph, "call_llm", forbidden)
    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)


@pytest.fixture
def client(tmp_path, monkeypatch):
    workspace = tmp_path / "request-workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    with TestClient(app.app) as test_client:
        yield test_client


def upload(client, name, document, jd="", mime="application/octet-stream"):
    return client.post("/analyze", files={"file": (name, document, mime)}, data={"job_description": jd})


def test_extract_pdf_preserves_lines_and_page_breaks():
    contents = pdf_bytes(["Skills: Python", "Project: Beacon"], ["Education: Engineering"])
    assert parser.extract_text(BytesIO(contents), "resume.PDF") == (
        "Skills: Python\nProject: Beacon\n\nEducation: Engineering"
    )


def test_extract_docx_preserves_table_order_and_avoids_merged_cell_duplicates():
    document = docx_bytes("Experience: Platform Engineer", with_table=True)
    assert parser.extract_text(BytesIO(document), "resume.DoCx").splitlines() == [
        "Experience: Platform Engineer",
        "Technical skills",
        "Python and PostgreSQL",
        "Beacon project",
        "REST API design",
        "Bachelor of Engineering",
    ]


def test_pdf_page_limit(monkeypatch):
    monkeypatch.setattr(parser, "MAX_PDF_PAGES", 1)
    with pytest.raises(parser.DocumentError, match="1-page limit") as error:
        parser.extract_text(BytesIO(pdf_bytes(["Skills: Python"], ["Project: Beacon"])), "resume.pdf")
    assert error.value.status_code == 413


def test_password_protected_pdf_error(monkeypatch):
    def locked(*args, **kwargs):
        raise PdfminerException(PDFPasswordIncorrect(PRIVATE_MARKER))

    monkeypatch.setattr(parser.pdfplumber, "open", locked)
    with pytest.raises(parser.DocumentError, match="password-protected") as error:
        parser.extract_text(BytesIO(b"%PDF-1.4\n"), "resume.pdf")
    assert PRIVATE_MARKER not in str(error.value)


@pytest.mark.parametrize(
    ("filename", "document", "status", "message"),
    [
        ("resume.txt", lambda: b"private text", 415, "PDF or DOCX"),
        ("resume.PDF", lambda: b"%PDF-1.4\nbroken", 422, "PDF could not be read"),
        ("resume.docx", lambda: b"PK\x03\x04broken", 422, "DOCX could not be read"),
        ("resume.pdf", lambda: docx_bytes("Skills: Python"), 422, "not a readable PDF"),
        ("resume.docx", lambda: pdf_bytes(["Skills: Python"]), 422, "not a readable DOCX"),
        ("resume.docx", lambda: b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", 422, "unlocked DOCX"),
        ("empty.docx", lambda: docx_bytes("   "), 422, "insufficient readable text"),
        ("empty.pdf", lambda: pdf_bytes([]), 422, "insufficient readable text"),
        ("short.docx", lambda: docx_bytes("CV"), 422, "insufficient readable text"),
        ("scan.pdf", lambda: pdf_bytes(None), 422, "scanned or image-only"),
    ],
)
def test_unacceptable_documents(client, filename, document, status, message):
    response = upload(client, filename, document(), mime="application/pdf")
    assert response.status_code == status
    assert message in response.json()["detail"]


def test_rejects_oversized_extracted_text_without_truncating(client):
    document = docx_bytes("P" * (parser.MAX_TEXT_CHARS + 1))
    response = upload(client, "resume.docx", document)
    assert response.status_code == 413
    assert "50,000-character" in response.json()["detail"]


def test_rejects_oversized_expanded_docx_before_parsing(client, monkeypatch):
    document = docx_bytes("Candidate built the Beacon project with Python.")
    monkeypatch.setattr(parser, "MAX_DOCX_EXPANDED_BYTES", 1024)
    response = upload(client, "resume.docx", document)
    assert response.status_code == 413
    assert "expanded DOCX" in response.json()["detail"]


def test_file_limit_is_enforced_separately_from_multipart_envelope(client, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 1024)
    response = upload(client, "resume.pdf", b"%PDF-1.4\n" + b"x" * 1024)
    assert response.status_code == 413
    assert "Resume upload exceeds" in response.json()["detail"]


def test_bounded_upload_read_when_size_is_unknown(monkeypatch):
    class RecordedRead(BytesIO):
        def read(self, size=-1):
            assert size == 1025
            return super().read(size)

    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 1024)
    stream = RecordedRead(b"x" * 2048)
    with pytest.raises(HTTPException) as error:
        app.analyze(UploadFile(stream, filename="resume.pdf"), "")
    assert error.value.status_code == 413
    assert stream.closed


def test_envelope_limit_without_a_content_length(client, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(app, "MAX_JD_CHARS", 100)
    monkeypatch.setattr(app, "MULTIPART_OVERHEAD_BYTES", 1024)
    headers = {"Content-Type": "multipart/form-data; boundary=test-boundary"}
    chunks = [
        b'--test-boundary\r\nContent-Disposition: form-data; name="file"; filename="resume.pdf"\r\n\r\n',
        b"%PDF-1.4\n" + b"x" * 3000,
        b"\r\n--test-boundary--\r\n",
    ]
    request = client.build_request("POST", "/analyze", content=iter(chunks), headers=headers)
    assert "content-length" not in request.headers
    response = client.send(request)
    assert response.status_code == 413
    assert "multipart request" in response.json()["detail"]


@pytest.mark.parametrize("jd", ["x" * 15001, " " * 15001, "x" * (1024 * 1024 + 1)])
def test_oversized_job_description_is_rejected(client, jd):
    response = upload(client, "resume.pdf", pdf_bytes(["Skills: Python"]), jd=jd)
    assert response.status_code == 413
    assert "15,000-character" in response.text or "15,000 characters" in response.text


def test_invalid_file_form_value_does_not_echo_private_input(client):
    response = client.post("/analyze", files={"file": (None, PRIVATE_MARKER)})
    assert response.status_code == 422
    assert PRIVATE_MARKER not in response.text


def test_malformed_multipart_is_sanitized(client):
    response = client.post(
        "/analyze", content=PRIVATE_MARKER.encode(),
        headers={"Content-Type": "multipart/form-data"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "The multipart upload could not be read."


def workflow_result(state):
    questions = {
        "technical": [{
            "id": "technical-1",
            "text": "How would you test a Python endpoint?",
            "category": "technical",
            "difficulty": "beginner",
            "grounding_reference": "skill:1",
        }],
        "behavioral": [],
        "project_based": [],
    }
    jd_analysis = None
    if state["job_description"]:
        questions["jd_specific"] = []
        jd_analysis = {
            "required_skills": [],
            "preferred_skills": [],
            "jd_summary": "Platform team.",
            "matched_skills": [],
            "insufficient_evidence_skills": [],
            "potential_matches": [],
            "required_skill_coverage_percent": None,
        }
    return {
        "enhanced_profile": {
            "technical_skills": ["Python"],
            "explicit_skills": ["Python"],
            "inferred_skills": [],
        },
        "final_output": questions,
        "jd_analysis": jd_analysis,
        "review_status": "reviewed",
    }


@pytest.mark.parametrize(
    ("filename", "document", "expected_status"),
    [
        ("../../outside.PDF", lambda: pdf_bytes(["Skills: Python"]), 200),
        (r"C:\unusual path\resume.DoCx", lambda: docx_bytes("Skills: Python"), 200),
        ("same name.pdf", lambda: b"%PDF-1.4\nbroken file", 422),
    ],
)
def test_upload_cleanup_for_success_and_failure(client, filename, document, expected_status, monkeypatch):
    spooled = []

    def track_spool(*args, **kwargs):
        file = SpooledTemporaryFile(*args, **kwargs)
        spooled.append(file)
        return file

    monkeypatch.setattr(formparsers.MultiPartParser, "spool_max_size", 1)
    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_spool)
    monkeypatch.setattr(app, "workflow", SimpleNamespace(invoke=workflow_result))

    workspace = Path.cwd()
    initial_paths = set(workspace.parent.rglob("*"))
    for _ in range(2):
        response = upload(client, filename, document(), mime="text/plain")
        assert response.status_code == expected_status
    assert len(spooled) == 2
    assert all(resource.closed for resource in spooled)
    assert set(workspace.parent.rglob("*")) == initial_paths


def test_contact_details_are_omitted_without_removing_resume_facts(client, monkeypatch):
    received = []

    def invoke(state):
        received.append(state)
        return workflow_result(state)

    monkeypatch.setattr(app, "workflow", SimpleNamespace(invoke=invoke))
    document = docx_bytes(
        "Jules Example | jules@example.test | +1 (202) 555-0199",
        "Phone: 2025550150",
        "Platform Engineer, 2021-2024. Built Beacon with Python 3.10 and PostgreSQL.",
    )
    response = upload(client, "resume.docx", document, jd="Platform team. Contact recruiting@example.test.")
    assert response.status_code == 200
    text = received[0]["resume_text"]
    for private in ("jules@example.test", "555-0199", "2025550150"):
        assert private not in text
    assert "Jules Example" in text
    assert "Platform Engineer, 2021-2024. Built Beacon with Python 3.10 and PostgreSQL." in text
    assert "recruiting@example.test" not in received[0]["job_description"]


def test_unexpected_api_error_is_sanitized(client, monkeypatch, caplog, capsys):
    def failure(state):
        raise RuntimeError(PRIVATE_MARKER)

    monkeypatch.setattr(app, "workflow", SimpleNamespace(invoke=failure))
    response = upload(client, "resume.pdf", pdf_bytes(["Skills: Python"]))
    assert response.status_code == 500
    assert response.json()["detail"] == "An unexpected error prevented analysis. Please try again."
    assert PRIVATE_MARKER not in caplog.text
    assert capsys.readouterr() == ("", "")


@pytest.fixture
def fake_credentials(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)


def response_with(status, body, headers=None):
    response = requests.Response()
    response.status_code = status
    response.url = "https://example.test"
    response._content = body
    response.headers.update(headers or {})
    return response


def test_provider_missing_credentials_before_any_http_call(fake_credentials, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(llm.LLMError, match="GROQ_API_KEY") as error:
        llm.call_llm("synthetic prompt")
    assert error.value.status_code == 503


@pytest.mark.parametrize(
    ("status", "body", "headers", "kind", "api_status", "retry_after"),
    [
        (401, b"SYNTHETIC_PRIVATE_VALUE", {}, "authentication", 502, None),
        (403, b"SYNTHETIC_PRIVATE_VALUE", {}, "authentication", 502, None),
        (429, b"SYNTHETIC_PRIVATE_VALUE", {"Retry-After": "25"}, "rate_limit", 429, "25"),
        (429, b"SYNTHETIC_PRIVATE_VALUE", {"Retry-After": "Thu, 01 Jan 2037 00:00:00 GMT"},
         "rate_limit", 429, "Thu, 01 Jan 2037 00:00:00 GMT"),
        (429, b"SYNTHETIC_PRIVATE_VALUE", {"Retry-After": "SYNTHETIC_PRIVATE_VALUE"},
         "rate_limit", 429, None),
        (500, b"SYNTHETIC_PRIVATE_VALUE", {}, "provider", 502, None),
        (400, b'{"error":{"param":"response_format","message":"SYNTHETIC_PRIVATE_VALUE"}}',
         {}, "json_mode_unsupported", 502, None),
        (400, b'{"error":{"code":"json_validate_failed","failed_generation":"SYNTHETIC_PRIVATE_VALUE"}}',
         {}, "json_mode_rejected", 502, None),
        (200, b"SYNTHETIC_PRIVATE_VALUE", {}, "malformed", 502, None),
        (200, b'{"choices":[]}', {}, "malformed", 502, None),
        (200, b'{"error":"SYNTHETIC_PRIVATE_VALUE"}', {}, "malformed", 502, None),
        (200, b'{"choices":[{"message":{"content":[]}}]}', {}, "malformed", 502, None),
    ],
)
def test_provider_failure_classification(
    fake_credentials, monkeypatch, capsys, status, body, headers, kind, api_status, retry_after
):
    calls = []

    def post(*args, **kwargs):
        calls.append(kwargs)
        return response_with(status, body, headers)

    monkeypatch.setattr(llm.requests, "post", post)
    with pytest.raises(llm.LLMError) as error:
        llm.call_llm("synthetic prompt")
    assert error.value.status_code == api_status
    assert error.value.kind == kind
    assert error.value.retry_after == retry_after
    assert PRIVATE_MARKER not in str(error.value)
    assert "synthetic-test-key" not in str(error.value)
    assert len(calls) == 1
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(("model", "expected"), [
    (None, "openai/gpt-oss-120b"),
    ("  alternate-model  ", "alternate-model"),
])
def test_configurable_groq_model(fake_credentials, monkeypatch, model, expected):
    if model is not None:
        monkeypatch.setenv("GROQ_MODEL", model)

    def post(*args, **kwargs):
        assert kwargs["json"]["model"] == expected
        assert kwargs["json"]["response_format"] == {"type": "json_object"}
        assert "JSON" in kwargs["json"]["messages"][0]["content"]
        assert kwargs["timeout"] == (5, 45)
        return response_with(200, b'{"choices":[{"message":{"content":"{}"}}]}')

    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.call_llm("synthetic prompt") == {}


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_completion_failure_diagnostics_are_sanitized(fake_credentials, monkeypatch, caplog, finish_reason):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    content = f'{{"field": {PRIVATE_MARKER}'
    if finish_reason == "length":
        content = '{"field":"valid JSON even though the completion was cut off"}'
    response = response_with(200, json.dumps({"choices": [{
            "finish_reason": finish_reason,
            "message": {"content": content, "reasoning": PRIVATE_MARKER},
    }]}).encode())
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: response)

    expected = llm.LLMError if finish_reason == "length" else llm.AnalysisOutputError
    with pytest.raises(expected) as error:
        llm.call_llm(PRIVATE_MARKER, stage="JD analyzer")

    assert "stage=JD analyzer model=openai/gpt-oss-20b" in caplog.text
    assert f"http_status=200 finish_reason={finish_reason} response_length={len(content)}" in caplog.text
    assert PRIVATE_MARKER not in caplog.text
    assert PRIVATE_MARKER not in str(error.value)
    assert "synthetic-test-key" not in caplog.text
    if finish_reason == "length":
        assert error.value.kind == "truncated"
        assert "truncated=True" in caplog.text
    else:
        assert "json_error=JSONDecodeError json_position=10 truncated=False" in caplog.text


@pytest.mark.parametrize("failure", ["unsupported", "truncated", None])
def test_strict_schema_request_has_no_unconstrained_fallback(fake_credentials, monkeypatch, failure):
    schema = question_draft_schema(("technical", "behavioral", "project_based", "jd_specific"))
    calls = []

    def post(*args, **kwargs):
        calls.append(kwargs["json"])
        if failure == "unsupported":
            return response_with(400, b'{"error":{"message":"This model does not support json_schema"}}')
        finish = "length" if failure == "truncated" else "stop"
        return response_with(200, json.dumps({
            "choices": [{"finish_reason": finish, "message": {"content": json.dumps({
                "technical": [], "behavioral": [], "project_based": [], "jd_specific": [],
            })}}]
        }).encode())

    monkeypatch.setattr(llm.requests, "post", post)
    if failure:
        with pytest.raises(llm.LLMError) as error:
            llm.call_llm("Return JSON.", output_schema=schema, max_completion_tokens=4096)
        assert error.value.kind == ("schema_unsupported" if failure == "unsupported" else "truncated")
    else:
        result = llm.call_llm("Return JSON.", output_schema=schema, max_completion_tokens=4096)
        assert result["project_based"] == []
    assert len(calls) == 1
    assert calls[0]["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "agent_output", "strict": True, "schema": schema},
    }
    assert calls[0]["max_completion_tokens"] == 4096


@pytest.mark.parametrize(("kind", "status", "retry_after"), [
    ("configuration", 503, None),
    ("authentication", 502, None),
    ("timeout", 504, None),
    ("rate_limit", 429, "15"),
    ("malformed", 502, None),
])
def test_required_provider_errors_survive_compiled_workflow(client, monkeypatch, kind, status, retry_after):
    def provider_failure(prompt, *, stage):
        raise llm.LLMError(kind, retry_after=retry_after)

    monkeypatch.setattr(graph, "call_llm", provider_failure)
    response = upload(client, "resume.pdf", pdf_bytes(["Skills: Python"]))
    assert response.status_code == status
    assert response.headers.get("Retry-After") == retry_after
    assert "Resume parser" in response.json()["detail"]
