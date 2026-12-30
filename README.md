# InterviewAI

InterviewAI turns a PDF or DOCX resume into a personalized interview preparation plan. Upload a resume, optionally add a job description, and explore candidate evidence, role requirements, skill gaps, and practice questions in a Streamlit dashboard.

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-26446B)
![Groq GPT-OSS 120B](https://img.shields.io/badge/Groq-GPT--OSS_120B-334155)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic-951A71)

[Local setup](#local-setup) · [Architecture](#architecture) · [API](#api) · [Verification](#verification) · [Privacy and security](#privacy-and-security)

## Why InterviewAI

Generic interview questions rarely help a candidate practice for their own experience or a specific role. InterviewAI explores how to turn unstructured resumes and job descriptions into traceable questions with evidence references, difficulty levels, and explicit distinctions between stated skills, inferred skills, and gaps.

The project demonstrates a six-agent workflow that separates model extraction and generation from Python-based skill matching, resume scoring, schema validation, question filtering, and review fallback.

## Features

- Upload a **PDF or DOCX** resume and optionally paste a job description (JD).
- Extract a candidate profile with education, work experience, projects, certifications, and technical skills.
- Separate **explicit skills** listed in the resume from **inferred skills** supported by an evidence excerpt.
- Compare candidates against required and preferred JD skills and calculate required-skill coverage in Python.
- Practice with technical, behavioral, project-based, and role-specific questions. Each displayed question has a category, difficulty, and grounding reference.
- Review proposed edits while retaining the validated draft if the critic response is unusable.
- Inspect resume presentation scores, section evidence, ATS readability guidance, and suggested bullet edits with or without a job description.
- Browse a responsive light or dark dashboard and download a Markdown report with resume evaluation and interview preparation from the current session.

## Screenshots

The v1 screenshots below use a fictional candidate and mocked API responses.

- [Phase 6C mocked fixture screenshots](screenshots/phase6c/) include the unavailable evaluation state.
- [Phase 6D live synthetic screenshots](screenshots/phase6d/) show actual Groq responses for fictional resumes, including [the score breakdown](screenshots/phase6d/live-synthetic-score-breakdown.png), [fresher recommendations](screenshots/phase6d/live-synthetic-weak-resume-recommendations.png), and [the mobile dark view](screenshots/phase6d/live-synthetic-mobile-dark-evaluation.png).
- The final post-patch run has two live synthetic screenshots showing [the fresher evaluation](screenshots/v2-final/live-synthetic-fresher-evaluation.png) and [prioritized recommendations](screenshots/v2-final/live-synthetic-fresher-recommendations.png).

![Desktop candidate overview with profile, experience, projects, and preparation metrics](screenshots/phase4a/desktop-light-overview.png)

*Desktop overview. Results group candidate evidence and make the preparation report available near the summary metrics.*

<details>
<summary>Upload, JD matching, skills, and mobile questions</summary>

![Desktop upload interface with resume and optional job description inputs](screenshots/phase4a/desktop-light-upload.png)

*Desktop upload. Resume and optional JD inputs appear side by side.*

![Dark desktop JD dashboard with 50 percent coverage and grouped skills](screenshots/phase4a/desktop-dark-results.png)

*Dark JD view. Required skills, preferred skills, confirmed matches, and gaps are grouped separately.*

![Mobile dark skill analysis with explicit skill tags and inferred evidence](screenshots/phase4a/mobile-dark-skills.png)

*Mobile skill analysis. Explicit skills appear as tags, with supporting evidence below the inferred skills.*

![Mobile dark interview questions with difficulty labels and grounding references](screenshots/phase4a/mobile-dark-results.png)

*Mobile questions. Expandable categories contain numbered questions, difficulty labels, and grounding references.*

![Mobile light upload screen with stacked inputs](screenshots/phase4a/mobile-light-upload.png)

*Mobile upload. The inputs stack and the sidebar collapses.*

</details>

## Architecture

```mermaid
flowchart LR
    User["Candidate"] --> UI["Streamlit upload and session UI"]
    UI -->|Multipart POST| API["FastAPI /analyze"]
    API --> Input["Bounded upload, extraction, and contact redaction"]
    Input -->|Resume text and optional JD| Flow["LangGraph six-agent workflow"]
    Flow --> Client["Groq client and process-local pacing"]
    Client -->|Chat completions| Model["Groq · GPT-OSS 120B by default"]
    Model -->|JSON Object Mode or strict JSON Schema| Client
    Client -->|Decoded stage output| Flow
    Flow --> Response["FastAPI response validation"]
    Response -->|Structured JSON| Dashboard["Five-tab Streamlit dashboard"]
    Dashboard --> Report["Markdown report download"]
```

The Streamlit frontend submits a single multipart request. The backend validates and extracts the document before invoking LangGraph. Overview, Resume Evaluation, Skill Analysis, JD Match, and Interview Questions all use the response already in Streamlit session memory. Expanding evidence and downloading the Markdown report reuse that response.

### Six-agent workflow

```mermaid
flowchart TD
    Input["ResumeState with resume_text and job_description"]
    Parser["1. Resume Parser · JSON Object Mode and Pydantic"]
    Skills["2. Skill Analyzer · JSON Object Mode and evidence checks"]
    HasJD{"JD supplied?"}
    JD["3. JD Analyzer · strict JSON Schema and Pydantic"]
    Match["Validate title and skill evidence<br/>Reconcile labeled lists<br/>Calculate coverage in Python"]
    Generate["4. Interview Generator · strict JSON Schema"]
    Validate["Pydantic, grounding checks, normalization, and filtering<br/>Assign IDs to accepted drafts"]
    Critic["5. Critic · JSON Object Mode<br/>Suggest edits by question ID"]
    Review{"Any proposed edits accepted?"}
    Apply["Apply accepted edits"]
    FinalCheck{"Edited set passes validation?"}
    Keep["Retain validated drafts<br/>reviewed for a valid empty edit list<br/>fallback for failed or unusable review"]
    Evaluate["6. Resume Evaluator · deterministic scoring and optional clarity review"]
    API["Validate final state and return API response"]

    Input --> Parser
    Parser -->|"profile"| Skills
    Skills -->|"enhanced_profile"| HasJD
    HasJD -->|Yes| JD
    JD --> Match
    Match -->|"jd_analysis"| Generate
    HasJD -->|No, jd_analysis stays null| Generate
    Generate --> Validate
    Validate -->|"questions"| Critic
    Critic --> Review
    Review -->|Yes| Apply
    Review -->|No| Keep
    Apply --> FinalCheck
    FinalCheck -->|Yes, reviewed or partial| Evaluate
    FinalCheck -->|No| Keep
    Keep -->|"final_output and review_status"| Evaluate
    Evaluate -->|"completed or unavailable resume_evaluation"| API
```

| Agent | Responsibility and state handoff |
|---|---|
| Resume Parser | Turns `resume_text` into a structured `profile`. |
| Skill Analyzer | Preserves the original profile and builds `enhanced_profile` with explicit and evidence-backed inferred skills. |
| JD Analyzer | Runs when `job_description` is non-empty. Validates the extracted title and skills, reconciles simple labeled requirement lists, and writes `jd_analysis`. |
| Interview Generator | Uses the enhanced profile and available JD facts. Pydantic and grounding checks validate and filter drafts before they become `questions`. |
| Critic | Proposes small wording edits by question ID. Validation preserves categories, difficulty, and grounding metadata. The node writes `final_output` and `review_status`. |
| Resume Evaluator | Reuses the redacted `resume_text` and original validated `profile` on either route. Calculates presentation scores in Python and optionally asks Groq to review selected excerpts for clarity. Writes `resume_evaluation`. |

The provider schema constrains the shape of the JD, generator, and resume clarity outputs. The backend separately checks source evidence, workflow invariants, and whether applicable question categories have usable entries.

## Technology stack

| Layer | Technologies |
|---|---|
| Runtime | Python 3.10, verified on 3.10.11 |
| Interface | Streamlit, HTML, CSS, and Streamlit session state |
| Backend | FastAPI, Uvicorn, Requests, python-multipart, and python-dotenv |
| Workflow and validation | LangGraph, Pydantic, and JSON Schema |
| Model inference | Groq Chat Completions API with `openai/gpt-oss-120b` by default |
| Document extraction | pdfplumber for PDF and python-docx for DOCX |
| Tests | Pytest, FastAPI TestClient with HTTPX, and Streamlit AppTest |
| Version control and publication | Git and GitHub |

### Repository structure

```text
InterviewAI/
├── app.py                    # FastAPI endpoints and upload guards
├── analysis_schema.py        # Models, JD reconciliation, matching, and validation
├── graph.py                  # Agent prompts, conditional routing, and critic
├── state.py                  # LangGraph state contract
├── llm.py                    # Groq requests and sanitized provider diagnostics
├── groq_pacing.py             # Local token pacing
├── resume_parser.py           # PDF and DOCX text extraction
├── frontend.py                # Streamlit entry point, API requests, and session state
├── frontend_ui.py             # Dashboard rendering
├── frontend_results.py        # Response model, metrics, and Markdown report
├── tools.py                   # Retained legacy extraction wrapper
├── .streamlit/                # Theme and interface styles
├── screenshots/phase4a/       # Synthetic UI captures
├── tests/                     # Offline workflow, API, pacing, and UI tests
├── .env.example               # Safe environment template
├── Requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Runtime plus test dependencies
└── PUBLISHING.md              # Publication checklist and Git commands
```

## Local setup

Install Git and Python **3.10**. Development and verification used **3.10.11**. After the project is published, replace `<repository-clone-url>` with the actual clone URL from GitHub.

```shell
git clone "<repository-clone-url>" InterviewAI
cd InterviewAI
```

### Windows PowerShell

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Requirements.txt
if (!(Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

Use a `python` command that resolves to Python 3.10. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` directly in place of `python` after creating the environment.

### macOS or Linux

```bash
python3.10 --version
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r Requirements.txt
test -e .env || cp .env.example .env
```

For tests, install [requirements-dev.txt](requirements-dev.txt) inside the same environment. It includes the runtime requirements.

```shell
python -m pip install -r requirements-dev.txt
```

### Configure Groq

Create an API key in the [Groq Console](https://console.groq.com/keys) and replace the **placeholder value** of `GROQ_API_KEY` in the local `.env`. The server reads the key and sends it to Groq. The frontend uses the local API. [Groq Quickstart](https://console.groq.com/docs/quickstart)

| Environment variable | Default | Behavior |
|---|---|---|
| `GROQ_API_KEY` | Required | Backend credential. The placeholder in `.env.example` is rejected. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model ID for all agent calls. A replacement needs Groq access and support for the JSON modes used by the workflow. |
| `GROQ_PACING_ENABLED` | `true` | Enables process-local pacing. Values `false`, `0`, `off`, or `no` disable it. |
| `GROQ_PACING_TPM` | `8000` | Local token-per-minute estimate. `0` bypasses pacing. When pacing is enabled, an invalid value falls back to 8,000. |

Existing environment variables take precedence over `.env`. Pacing uses recent token usage and available Groq token headers to decide when to wait before a request. Quotas and model availability can change by account, so check the applicable [Groq rate limits](https://console.groq.com/docs/rate-limits) and [supported models](https://console.groq.com/docs/models).

### Start the application

Use two terminals in the repository root with the virtual environment active.

```shell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

```shell
python -m streamlit run frontend.py --server.address 127.0.0.1 --server.port 8501
```

Open [InterviewAI](http://127.0.0.1:8501) and [Swagger UI](http://127.0.0.1:8000/docs). Start with a fictional or redacted text-based resume. To evaluate a role, paste its JD before selecting **Analyze and Generate Interview Questions**. Open **Interview Questions** to review the accepted draft and download the preparation report.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Local health check. Returns `{"status":"AI LangGraph system running"}`. This does not call Groq. |
| `POST` | `/analyze` | Runs an analysis from a `multipart/form-data` request. |

`POST /analyze` requires a PDF or DOCX file in the `file` field. The `job_description` form field is optional. A blank JD skips the JD Analyzer and JD-specific questions.

| Input | Limit |
|---|---:|
| Resume upload | 10 MiB |
| Extracted resume text | At least 10 alphanumeric characters and at most 50,000 total characters |
| Job description | 15,000 characters |
| PDF | 50 pages |
| Expanded DOCX | 30 MiB and 1,000 archive entries |

### Example requests

Replace `path/to/synthetic-resume.pdf` with the path to a fictional or redacted test file. On Windows PowerShell, use `curl.exe`. On macOS and Linux, use `curl`.

```powershell
curl.exe --fail-with-body "http://127.0.0.1:8000/"
curl.exe --fail-with-body -F "file=@path/to/synthetic-resume.pdf" "http://127.0.0.1:8000/analyze"
curl.exe --fail-with-body -F "file=@path/to/synthetic-resume.pdf" --form-string "job_description=Job title: API Engineer. Required skills: Python, Docker. Preferred skills: SQL." "http://127.0.0.1:8000/analyze"
```

### Synthetic success response

This example illustrates the response shape. Generated text and question counts vary by input.

```json
{
  "success": true,
  "candidate_profile": {
    "name": "Alex Example",
    "professional_summary": "Built a small Python API and prepared internship reports.",
    "education": ["B.S. in Data Science, Example Institute, 2026"],
    "work_experience": [
      {"role": "Data Analytics Intern", "company": "Example Analytics", "summary": "Prepared weekly dashboard reports."}
    ],
    "technical_skills": ["Python", "FastAPI"],
    "projects": [{"name": "Beacon API", "summary": "Built REST endpoints with FastAPI."}],
    "certifications": [],
    "explicit_skills": ["Python", "FastAPI"],
    "inferred_skills": [
      {"skill": "API design", "evidence_reference": "project:1", "evidence": "Built REST endpoints with FastAPI."}
    ]
  },
  "jd_analysis": {
    "job_title": "API Engineer",
    "required_skills": ["Python", "Docker"],
    "preferred_skills": ["SQL"],
    "jd_summary": "Develop and deploy APIs.",
    "matched_skills": ["Python"],
    "insufficient_evidence_skills": ["Docker", "SQL"],
    "potential_matches": [],
    "required_skill_coverage_percent": 50.0
  },
  "interview_questions": {
    "technical": [
      {"id": "technical-1", "text": "How would you test a Python data-cleaning function?", "category": "technical", "difficulty": "beginner", "grounding_reference": "skill:1"}
    ],
    "behavioral": [
      {"id": "behavioral-1", "text": "How would you explain a weekly dashboard to a new teammate?", "category": "behavioral", "difficulty": "beginner", "grounding_reference": "work:1"}
    ],
    "project_based": [
      {"id": "project_based-1", "text": "For the Beacon API project, how would you handle an invalid input?", "category": "project_based", "difficulty": "intermediate", "grounding_reference": "project:1"}
    ],
    "jd_specific": [
      {"id": "jd_specific-1", "text": "How would you package the FastAPI service in Docker?", "category": "jd_specific", "difficulty": "intermediate", "grounding_reference": "jd:required:2"}
    ]
  },
  "review_status": "fallback",
  "resume_evaluation": {"status": "unavailable", "overall_score": null}
}
```

- `success` marks a validated response. Errors return an HTTP status and a sanitized `detail`.
- `candidate_profile` contains the parsed resume profile. Explicit skills appear in the resume. Inferred skills include a source reference and excerpt, and should be treated as tentative.
- `jd_analysis` contains the role, requirements, and skill evidence, or `null` when no JD was supplied. Coverage divides confirmed required skills by identifiable required skills. It is `null` when the denominator is empty. **Required-skill coverage is not an ATS score, a hiring probability, or a candidate suitability score.**
- `interview_questions` groups accepted questions by category. A question includes an ID, text, category, difficulty (`beginner`, `intermediate`, or `advanced`), and a grounding reference such as `project:1` or `jd:required:2`. A project-free resume can have an empty project category.
- `review_status` is `reviewed` when automated review completed, `partial` when only some suggested edits were accepted, or `fallback` when the validated original questions were retained after an unusable or failed review.
- A completed `resume_evaluation` includes the score and interpretation, six section scores with evidence, strengths, weaknesses, missing information, ATS readability, prioritized recommendations, grounded bullet edits, and limitations. The dashboard uses the raw ATS estimate out of 20. If evaluation fails, the API returns `{"status":"unavailable","overall_score":null}` for that field and preserves interview results. [Scoring rules, calibration audit, and response example](docs/resume-evaluation.md)

| Status | Meaning |
|---|---|
| `400` | Malformed multipart request. |
| `413` | Upload, text, JD, or document-processing limit exceeded. |
| `415` | Unsupported file extension. |
| `422` | Invalid input, unreadable or locked document, or insufficient readable text. |
| `429` | Groq rate limit. A valid `Retry-After` is forwarded when available for the failure. |
| `502` | Provider rejection or failure, malformed output, or failed required-stage validation. |
| `503` | Missing backend Groq configuration. |
| `504` | Provider timeout. |
| `500` | Unexpected server error with a generic response. |

## Verification

Run the offline suite and dependency check from the repository root.

```shell
python -m pytest -q -o faulthandler_timeout=20
python -m pip check
```

**243 tests passed** on Python 3.10.11. The suite uses synthetic inputs and mocks provider completions and frontend API responses. It covers LangGraph state handoffs, conditional JD routing, structured output, resume extraction, skill evidence, JD matching, question premise filtering, critic fallback, provider errors, pacing, upload safeguards, frontend session state, report generation, and resume evaluation calibration, presentation, and fallback.

### Phase 6D live browser verification

These observations predate the Phase 6E semantic grounding patch. The final post-patch run is reported separately below.

Three consecutive Chrome workflows used the configured GPT-OSS 120B model and one backend process. All returned HTTP 200 and completed evaluation. The same technical resume scored **100/100** with and without the JD. A fresher resume with limited evidence scored **35/100**. The JD returned **50% required-skill coverage**. The run used **16 completion calls** and **26,138 reported tokens**. Browser times were **6.597 s**, **59.504 s**, and **80.286 s**. The longer runs included observable pacing waits across analyses.

Manual review identified unsupported premises in several structurally valid questions, particularly for the fresher fixture. It also found that the qualitative evaluator sometimes treated a project title as a bullet to improve. [Detailed measurements and findings](docs/resume-evaluation.md#live-verification)

### Final v2 live verification

One post-patch browser submission reused the Phase 6D fresher DOCX without a job description. It returned **HTTP 200**, completed evaluation at **35/100** with **16/20** ATS readability, and produced **10 validated questions**. The run used **5 Groq completions** and **6,954 reported tokens**. Browser response time was **7.153 s** with no pacing wait. Opening the results tabs and downloading the Markdown report used the existing session result.

The Python and collaboration assumptions observed in Phase 6D did not recur. One behavioral question still presupposed an undocumented rapidly learned technology, which illustrates a gap in the heuristic checks. Bullet improvements omitted the standalone project title, and the overlapping project advice was consolidated. [Post-patch measurements and semantic review](docs/resume-evaluation.md#final-v2-live-verification)

### Observed v1 live browser tests

Both tests used the fictional Alex Morgan resume and GPT-OSS 120B. The JD case reported **50% required-skill coverage**, matching the expected three confirmed skills out of six.

| Metric | Resume only | Resume + JD |
|---|---:|---:|
| HTTP status | 200 | 200 |
| Browser end-to-end time | 13.109 s | 34.344 s |
| Backend response time | 10.953 s | 33.343 s |
| Provider latency | 6.578 s | 10.093 s |
| Application pacing | 0 s | 23.110 s |
| Completion calls | 4 | 5 |
| Reported tokens | 6,681 | 9,727 |
| Validated questions | 12 | 14 |
| Critic status | `reviewed` | `fallback` |

These are observations from two synthetic runs. Timings vary with document size, provider latency, and account quota. The runs used separate backend instances, so they verified pacing within an analysis without establishing continuity across consecutive analyses in one process.

Chrome checks covered desktop and mobile layouts plus light and dark themes. The enabled Analyze button measured **6.44:1** contrast in light mode and **6.33:1** in dark mode.

## Privacy and security

- The API bounds multipart streaming and file reads, checks extensions and document readability, and rejects corrupt, locked, or unsupported documents. The app parses accepted files in memory without using user filenames as local paths. FastAPI may temporarily spool multipart uploads, and request resources are closed.
- Common email addresses and phone numbers are redacted from extracted resume text and the JD before inference. **The resulting resume text and JD are processed by Groq.** Resume evaluation can send a capped sample of resume excerpts for clarity review. Remove sensitive details before submitting.
- The API key lives in the backend environment or ignored `.env`. The tracked template contains placeholders. Provider diagnostics use sanitized messages and metadata instead of completion bodies.
- Prompts treat resume and JD content as untrusted data. JSON response modes, Pydantic validation, evidence checks, and critic fallback reduce malformed and unsupported outputs.
- Groq requests have 5-second connection and 45-second read timeouts. The frontend allows up to 480 seconds for a paced backend response. The application does not automatically retry a complete analysis.

## Known limitations

- Recognized past-experience questions must match concrete evidence in the relevant activity description and the extracted resume. Listed, inferred, and JD-required skills alone are insufficient. The lexical check can miss unusual premises or filter defensible paraphrases. A question can still overlap with another question.
- The clarity review samples contribution statements. Deterministic wording edits preserve source facts, and vague duties can retain their original wording with a separate question for the candidate. The recommendation filter combines overlapping contribution and implementation advice when both cite the same excerpt.
- Clearly labeled JD lists can be checked deterministically. Complex, unstructured requirements can be incomplete or ambiguous.
- Strict validation can reduce question counts. Critic fallback may return the original validated draft without applying any edits.
- Scanned resumes need a text-based PDF or DOCX. Contact redaction is pattern-based and can miss some formats.
- Pacing is process-local and cannot see quota usage elsewhere on the Groq account. Free-tier limits can increase waiting time or cause HTTP 429.
- Results reside in Streamlit session memory. This is a portfolio prototype for interview practice, with safeguards scoped to local use rather than production recruitment.

## Future improvements

Potential next steps include stronger semantic grounding and question deduplication, better extraction from complex JDs, and OCR for scans. A later version could add model answers, interactive mock interviews, voice practice, and persistent preparation history. Cloud deployment would also need distributed rate-limit management and a separate privacy and security review.

For repository metadata and the release checklist, see [GitHub publishing preparation](PUBLISHING.md).
