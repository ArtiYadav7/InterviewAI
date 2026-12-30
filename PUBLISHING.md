# GitHub publishing preparation

## Repository profile

| Item | Recommendation |
|---|---|
| Name | `InterviewAI` |
| Description | Resume-grounded interview preparation with a five-agent LangGraph workflow, evidence-based skill comparison, and a Streamlit dashboard. |
| Topics | `ai-engineering`, `langgraph`, `groq`, `gpt-oss`, `fastapi`, `streamlit`, `python`, `pydantic`, `structured-output`, `interview-preparation` |
| Proposed commit message | `Document InterviewAI architecture, setup, and release verification` |

Keep the Streamlit and FastAPI entry points at the repository root, tests under `tests/`, and synthetic images under `screenshots/phase4a/`. The [project structure](README.md#repository-structure) in the README maps the remaining modules.

## Local preflight

Run these checks from the project root after reviewing the documentation.

```shell
git status --short --branch
git branch --show-current
git remote
git config --local --get user.email
git diff --check
git check-ignore .env .venv/ example.PDF example.DOCX
```

Confirm that the branch is `main`, the configured commit email is your GitHub private noreply address, and only the intended documentation files are pending. There was **no configured remote** at preparation time. If `git remote` now lists one, confirm that it points to the intended repository before proceeding.

The recovery bundle belongs in private local storage outside the project. Keep it there and publish only the verified `main` branch.

## Publish after approval

1. Sign in to GitHub, create **InterviewAI**, and choose the intended visibility. Leave the repository empty by skipping GitHub’s README, `.gitignore`, and license initialization. License selection is a separate decision.
2. Copy the real HTTPS or SSH clone URL from the empty repository’s **Quick Setup** panel. Use a clone URL without an embedded token or password.
3. Stage and review the documentation, then make the documentation commit.

   ```shell
   git add -- README.md PUBLISHING.md
   git diff --cached --check
   git diff --cached --stat
   git commit -m "Document InterviewAI architecture, setup, and release verification"
   ```

4. If `origin` does not exist, connect it using the actual URL, inspect the remote, and push `main`.

   ```shell
   git remote add origin "<actual-github-repository-url>"
   git remote -v
   git push -u origin main
   ```

   If a remote already exists, use it only after confirming that it points to the intended empty GitHub repository.

5. Set the repository description and topics from the table above.

This follows GitHub’s [empty-repository import procedure](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Verify the published repository

- Run `git rev-parse main` and `git ls-remote --heads origin main`. Compare the commit IDs.
- Open the repository on GitHub and confirm that `main` is the default branch, the development history is present, and the README renders its Mermaid diagrams and screenshot links.
- Check that `.env.example` is visible and that `.env`, virtual environments, private resumes, and any backup bundle are absent.
- Clone the repository into a separate folder and follow the README’s setup commands. Run the offline test suite and `pip check` from that clone.
