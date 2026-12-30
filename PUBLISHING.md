# GitHub release preparation

| Item | Recommendation |
|---|---|
| Repository | `InterviewAI` |
| Description | Resume evaluation and interview preparation with a six-agent LangGraph workflow, evidence-based skill comparison, and a Streamlit dashboard. |
| Topics | `ai-engineering`, `langgraph`, `groq`, `gpt-oss`, `fastapi`, `streamlit`, `python`, `pydantic`, `structured-output`, `interview-preparation` |
| Proposed commit message | `Add evidence-grounded resume evaluation and dashboard` |

## Local preflight

Review the feature on `feature/resume-evaluation`. Confirm that the repository-local commit email uses your GitHub private noreply address, `origin` points to the existing InterviewAI repository, and the pending files are limited to the reviewed feature, tests, documentation, and synthetic screenshots.

```powershell
git status --short --branch
git branch --show-current
git remote
git diff --check
git check-ignore .env .venv/ example.PDF example.DOCX
.\.venv\Scripts\python.exe -m pytest -q -o faulthandler_timeout=20
.\.venv\Scripts\python.exe -m pip check
```

Keep the recovered original history and any backup bundle in private local storage. Review the [final v2 live verification and remaining grounding limitation](docs/resume-evaluation.md#final-v2-live-verification) and the [synthetic screenshots](README.md#screenshots) before deciding whether to release.

## Publish after approval

1. Stage only the approved files. Review the staged diff and run `git diff --cached --check`, then commit with the message above after approval.
2. After approval to publish, push only the feature branch with `git push -u origin feature/resume-evaluation`.
3. Open a pull request from `feature/resume-evaluation` into `main`. Review the checks and merge only after approval. [GitHub pull request instructions](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request)

## Verify after merging

- Confirm that `main` is the default branch and its existing development history is visible. Verify that the README’s Mermaid diagrams and all screenshot links render.
- Confirm that `.env.example` is visible and that `.env`, virtual environments, private documents, temporary browser files, and backups are absent from the published tree.
- Run the offline suite and dependency check in a separate checkout of the merged branch.
