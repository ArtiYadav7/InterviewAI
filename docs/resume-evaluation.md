# Resume evaluation rubric

The evaluator runs after interview question review on both analysis routes. It reuses the extracted, contact-redacted resume text and the validated candidate profile. It scores the presentation of the supplied document independently of the job description.

## Score calculation

Python awards the points below when the corresponding evidence is found. Each listed check is all-or-nothing except numerical achievements. A section score is the sum of its awarded points. The overall score is the sum of all six section scores, with a maximum of 100. The clarity review contributes zero points.

| Section | Maximum | Point awards |
|---|---:|---|
| ATS readability | 20 | 5 for at least two recognized headings with distinct content, 5 for a legible line without common extraction artifacts in the eligible text, 4 for a contact signal in the header or contact section, 3 for at least two populated recognized sections, and 3 for a concise skills inventory. |
| Technical skills presentation | 20 | 4 for named skills in a concise inventory or a demonstrated method, 4 for named skills under a Skills heading, and 12 for demonstrated methods using named skills across two distinct contribution tasks or within one contribution with specific scope or a result. |
| Work experience presentation | 20 | 5 for an activity, 8 for an action with a specific task or output, and 7 for such an action with a substantive method, purpose, audience, or measurable result. Stock phrases like “managed various tasks” do not count as specific tasks. |
| Project descriptions | 15 | 3 for a project entry or recognizable deliverable, 6 for a specific action describing one, and 6 for an implementation method with identifiable purpose, scope, or results. A tool name alone does not establish implementation detail. |
| Quantifiable achievements | 15 | 5 per distinct statement containing supported numerical scope or a result, capped at three. Patterns tie figures to actions such as processing records, training participants, reducing a measurable outcome, or saving money with context. Affected measures and counted units group repeated evidence. |
| Structure and completeness | 10 | 4 for at least three recognized sections with useful content, 3 for substantive education, training, certification, or summary content, and 3 for a specific contribution with supporting context. |

Internships, volunteering, coursework and projects can earn experience points under the same rules as paid work. Outputs such as a research report, fundraising campaign or workshop can earn project points wherever they appear in a recognized contribution. Named transferable skills can earn all skills points. A contribution can earn points in several sections because each section reflects a different aspect of its presentation.

Concise skill entries contain at most eight recognized terms per line, with at most sixteen distinct terms in the inventory. Dense inventories can still receive application credit when named skills appear in documented methods. Exact and number-edited repeated descriptions use their first occurrence as evidence. Dates, versions, incidental office phone numbers and bare percentages do not earn achievement credit. A phone or email signal in the correct section earns the intended ATS contact points.

| Overall score | Application interpretation |
|---:|---|
| 90–100 | Excellent presentation |
| 75–89 | Strong presentation |
| 60–74 | Good, with improvement opportunities |
| 40–59 | Needs improvement |
| 0–39 | Significant improvement needed |

The bands are defined for this rubric and carry no industry benchmarking or hiring interpretation.

## Calibration audit

Both columns use the same fictional resume text, empty profile fixture, and mocked clarity response. The earlier rubric awarded high scores to vague duties, counted an incidental number, and counted a repeated result after a small numerical edit. The revised checks withhold points when the cited evidence does not meet the criterion. An excellent fresher can still earn 100.

| Synthetic scenario | Phase 6A | Phase 6B |
|---|---:|---:|
| Very weak and incomplete | 8 | 5 |
| Average fresher | 54 | 39 |
| Strong fresher | 90 | 90 |
| Excellent fresher | 100 | 100 |
| Average experienced technical | 79 | 53 |
| Strong experienced technical | 95 | 95 |
| Non-technical professional | 95 | 95 |
| Career changer | 90 | 84 |
| Keyword stuffed | 51 | 25 |
| Vague responsibilities | 69 | 36 |
| Meaningful measurable achievements | 93 | 93 |
| Irrelevant numerical statements | 83 | 50 |
| Repeated achievements | 88 | 83 |

The separate Phase 6A student fixture moved from 100 to 94 because it documented outcomes and named tools without explaining project implementation.

## Evidence and output

Awarded checks contain short source excerpts or a redacted contact signal. Unmet checks record what was checked. The `missing_or_incomplete_sections` findings describe information the rubric could not detect and suggest how to improve the document if supporting details are available.

The optional model review classifies up to three existing excerpts as clear and up to three as worth clarifying. It receives at most twelve excerpts of 180 characters each, omits recognized personal and contact fields, and treats excerpt values as untrusted data. Python checks that every returned reference exists, appears at most once, and does not conflict with the other list.

Recommendations have a priority, section, related criterion, issue, specific action and evidence when available. Extraction and missing concrete contributions rank high, clarifying application or implementation ranks medium, and adding optional verified measures or checking contact detection ranks low. ATS findings are reported under `detected_issues`, with general guidance under `best_practices`.

Bullet feedback samples contribution statements. The evaluator excludes standalone project and role titles, headings, dates, contact lines, and isolated skill names from that sample. It still uses the original scoring evidence, including eligible structural signals. Bullet improvements use a small set of exact opening edits. For example, “I prepared weekly reports.” becomes “Prepared weekly reports.” A vague duty such as “Responsible for helping with general tasks” can retain its original wording with a separate clarification question. The validator rejects inserted claims, numbers and inline placeholders. The model supplies references only.

When missing contribution detail and missing project implementation cite the same excerpt, the evaluator keeps the high-priority recommendation and adds a specific implementation prompt to its action. Advice on separate evidence or separate concerns, such as skill application and verifiable outcomes, remains distinct.

A synthetic response excerpt shows the additive fields inside `resume_evaluation`.

```json
{
  "status": "completed",
  "overall_score": 93,
  "score_interpretation": "Excellent presentation",
  "recommendations": [
    {
      "title": "Fill out the relevant sections",
      "priority": "low",
      "section": "Structure",
      "criterion": "section_coverage",
      "evidence": [],
      "issue": "Fewer than three recognized sections contain useful information.",
      "action": "Give each relevant section distinct content, such as a contribution, skills inventory, or training detail."
    }
  ],
  "bullet_improvements": [
    {
      "original_excerpt": "Successfully reduced report refresh time by 20% using SQL indexes.",
      "issue": "Wordy opening or unclear activity.",
      "improved_wording": "Reduced report refresh time by 20% using SQL indexes.",
      "explanation": "Shortens the opening while preserving the original contribution and details.",
      "candidate_question": null
    }
  ]
}
```

The ATS estimate covers signals observable in extracted text. Visual layout, columns, fonts, OCR performance and vendor-specific parsing are outside its scope. Patterns can miss unfamiliar wording, domain-specific metrics and paraphrases. Two genuine achievements using the same outcome measure can be grouped conservatively. The rubric cannot establish job relevance for listed keywords or independently verify resume claims. The score measures resume presentation and is separate from job match, hiring probability, and any vendor's ATS score.

Evaluation uses the shared Groq configuration and token pacer. It adds at most one structured completion with an 800-token completion cap. A resume with no eligible activity excerpts takes the local scoring path with zero additional calls. Provider errors and invalid model references return an unavailable evaluation with a null score. The original profile, JD analysis and validated interview questions still return together.

## Live verification

These measurements and screenshots were collected before the Phase 6E semantic grounding patch. The final post-patch run appears separately below.

The three Phase 6D workflows used fictional DOCX resumes, the existing GPT-OSS 120B configuration, and a single paced backend process. Test C reused the exact document uploaded in Test A. All three returned HTTP 200 and completed resume evaluation.

| Result | A · Technical | B · Fresher | C · Technical + JD |
|---|---:|---:|---:|
| Overall resume quality | 100 | 35 | 100 |
| ATS readability / 20 | 20 | 16 | 20 |
| Technical skills / 20 | 20 | 8 | 20 |
| Work experience / 20 | 20 | 5 | 20 |
| Project descriptions / 15 | 15 | 3 | 15 |
| Quantifiable achievements / 15 | 15 | 0 | 15 |
| Structure and completeness / 10 | 10 | 3 | 10 |
| JD required-skill coverage | — | — | 50% |
| Validated questions | 13 | 12 | 20 |
| Critic status | Reviewed | Fallback | Fallback |
| Recommendations / bullet suggestions | 1 / 3 | 6 / 3 | 1 / 3 |

Tests A and C earned Excellent presentation and had identical section scores, score evidence, and ATS results. Test B earned Significant improvement needed. Its project received activity and deliverable credit. The missing points reflected limited contribution detail, skill application, and evidence of outcomes. The candidate’s lack of paid employment caused no automatic deduction.

Test C confirmed Python, FastAPI, and SQL. Docker, AWS, and PostgreSQL had insufficient evidence. Kubernetes was preferred and excluded from the denominator. The six JD-specific questions used hypothetical wording.

| Observed measurement | A | B | C |
|---|---:|---:|---:|
| Browser submit to rendered results | 6.597 s | 59.504 s | 80.286 s |
| Backend response | 6.332 s | 59.094 s | 79.462 s |
| Total provider HTTP time | 6.221 s | 6.089 s | 10.069 s |
| Application pacing wait | 0.000 s | 52.946 s | 69.290 s |
| Completion calls | 5 | 5 | 6 |
| Reported input / output / total tokens | 4,005 / 3,800 / 7,805 | 3,412 / 3,636 / 7,048 | 5,306 / 5,979 / 11,285 |
| Evaluator provider HTTP time | 0.726 s | 0.648 s | 0.889 s |
| Evaluator input / output / total tokens | 464 / 388 / 852 | 418 / 249 / 667 | 464 / 368 / 832 |

Groq reported **12,723 input tokens** and **13,415 output tokens** across 16 completions. Each evaluator completion stayed below the 800-token output cap. Browser times include Streamlit and network overhead. The earlier five-agent runs used different fixtures and separate backend processes, so their shorter JD wall time does not isolate the cost of evaluation. The direct evaluator HTTP times in this run ranged from 0.648 to 0.889 seconds.

### Manual findings

- Score totals and section limits passed schema validation, and all credited excerpts matched the fictional input. The measurable statements retained the original 800 records, 42 tickets, and 20% latency improvement. The weak resume gained no invented work experience or achievement in its evaluation.
- The fresher recommendation to show where Python or Excel was used was supported by the gap between the skill list and the project description. Recommendations to describe the contribution and explain implementation overlapped. The optional clarity review treated project titles as activity excerpts in these runs. “Contributed to preparing a dashboard for a class project” preserved the original scope. “Responsibility: helping with general tasks” preserved the source but read awkwardly. Clarification questions were kept separate from edited text.
- Structural question validation passed. Some fresher questions still assumed prior Python scripting, Python libraries used in projects, or collaboration with classmates. The technical JD case also assumed ticket prioritization and high-pressure work in some questions. The critic fallback retained those drafts. Phase 6E added a shared lexical check for recognized past-experience premises and limited clarity review to contribution excerpts. The check can filter valid paraphrases or miss unsupported premises written in unfamiliar forms.
- Desktop, mobile dark theme, tabs, evidence, and session clearing were checked in Chrome. The copy control, report download, and JD-change invalidation were also verified by replaying the exact saved Test A response locally after the live browser clipboard probe failed. The replay made zero provider calls.

## Final v2 live verification

One Chrome submission reused the exact Phase 6D Test B content in a fictional DOCX without a job description. It used the existing GPT-OSS 120B configuration, 8,000-token pacing, and 800-token evaluator completion cap. Every provider response was HTTP 200. The dashboard rendered all five tabs and downloaded the Markdown report from the session without another provider call.

| Measurement | Phase 6D Test B | Final v2 |
|---|---:|---:|
| HTTP status | 200 | 200 |
| Browser response | 59.504 s | 7.153 s |
| Backend response | 59.094 s | 6.972 s |
| Provider HTTP time | 6.089 s | 6.883 s |
| Application pacing wait | 52.946 s | 0.000 s |
| Completion calls | 5 | 5 |
| Reported input / output / total tokens | 3,412 / 3,636 / 7,048 | 3,417 / 3,537 / 6,954 |
| Evaluator HTTP time | 0.648 s | 1.113 s |
| Evaluator input / output / total tokens | 418 / 249 / 667 | 409 / 161 / 570 |
| Technical / behavioral / project questions | 6 / 2 / 4 | 5 / 2 / 3 |
| Recommendations / bullet suggestions | 6 / 3 | 5 / 2 |
| Critic status | Fallback | Reviewed |
| Evaluation status | Completed | Completed |

The final run started with fresh process-local pacing state. Phase 6D Test B followed Test A on the same backend. The difference in wall time primarily reflects wait conditions. Provider HTTP time was slightly longer in the final run.

The score and section values were identical to Phase 6D Test B: ATS readability 16/20, technical skills 8/20, work experience presentation 5/20, project descriptions 3/15, quantifiable achievements 0/15, and structure and completeness 3/10. The scores sum to 35/100, interpreted as Significant improvement needed. JD analysis was null and the questions had no JD-specific category.

Representative returned questions included “How would you implement error handling in a Python script that processes user input?” and “For the Campus Dashboard project, how would you handle missing or inconsistent data during the dashboard creation?” Python application and collaboration were absent as past claims. The pandas question was framed as general knowledge. Manual review still found one unsupported behavioral presupposition: “Can you describe a time when you had to quickly learn a new technology to complete a task?” The education reference did not establish such an incident. This phrasing passed the existing lexical check and the critic. A neutral scenario or an explicit invitation to share an example if one exists would avoid that assumption.

The high-priority recommendation combined contribution and implementation advice around the actual class-project excerpt. “Was involved in preparing a dashboard for a class project” became “Contributed to preparing a dashboard for a class project.” “Responsible for helping with general tasks” was retained with a separate clarification question. Both suggestions preserved the original facts. The standalone project title was excluded, and the output supplied no new skills, responsibilities, outcomes, or figures.
