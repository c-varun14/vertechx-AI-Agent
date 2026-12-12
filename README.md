# vertechx-AI-Agent: multi-agent resume screening

**Live demo:** https://apparently-responsibility-championship-suppose.trycloudflare.com

A team of AI agents screens 10–20 resumes against a job description. It extracts structured
information, matches skills to the requirements with evidence, ranks candidates and writes an
evaluation report for each one. When the requirements change, it reranks without re-reading
every resume. You can watch every step live: the plan, each agent's tool calls, the critic's verdict.

Works with **any OpenAI-compatible model**: Claude, Gemini, Grok, OpenAI, OpenRouter, Groq or a
local server. Pick the provider and paste a key in the UI's model settings.

## The agents

| Agent | Job | What the model does vs what code does |
|---|---|---|
| Orchestrator | Plans the run and chooses which agent (tool) to call next, stating why | Model plans and calls tools; at most 12 tool calls per run |
| JD Agent | Job description → must-haves, nice-to-haves, min years, education; applies requirement changes | Model reads; code normalises |
| Extraction Agent | One parallel job per resume → fixed schema (contacts, education, experience with dates, skills, certifications) | Model reads; **code** verifies email/phone appear in the text, computes years from dates (overlaps merged) and flags **missing fields** |
| Matching Agent | Requirement-by-requirement match, each with a **verbatim quote** from the resume | Model judges; **code** drops any quote that isn't really in the resume and adds alias hits (k8s → Kubernetes) |
| Ranking Agent | Orders candidates | **Code**: fixed weighted score (must-haves 60, nice-to-haves 15, relevant years 15, education 10; missing contact details are flagged, never penalised; irrelevant careers capped at 15). Model writes the one-line rationale |
| Report Agent | Evaluation report per candidate | **Code** fills the facts table (rank, score, evidence, missing info); model writes the narrative from that record only |
| Critic | Checks every report against the candidate's record | Flags unsupported claims; flagged reports are rewritten once and checked again |

Anything the judges can check objectively (missing fields, years, the score and the order) comes from
code, so it is reproducible and can't be hallucinated.

## Measured results

Scored with `eval/score.py` against hand-labelled ground truth, on a free-tier model
(Cerebras `qwen-3.8-27b`). `data/hidden/` was written by a separate agent playing the organiser,
without seeing this code. It includes negated skills, "familiar with" lists, keyword stuffing,
hidden prompt injection, outdated skills, overlapping jobs and international formats.

| Suite | Extraction | Must-have skills P / R | Missing-field flags P / R | Ranking (Kendall τ) | Top-5 | Model calls · time |
|---|---|---|---|---|---|---|
| `data/sample` (16, backend role) | 100% | 100 / 100 | 100 / 100 | 0.93 | 5/5 | 15–17 · ~30 s |
| `data/test2` (14, data engineer, PDF/DOCX) | 98.6% | 100 / 100 | 100 / 100 | 0.89 | 4/5 | 19 · ~35 s |
| `data/hidden` (18, SRE, adversarial) | 100% | 100 / 100 | 100 / 100 | 0.92 | 5/5 | 19 · ~45 s |
| `data/hidden` after "Go and Helm are now must-haves" (rerank) | (reused) | 100 / 100 | 100 / 100 | 0.88 | 4/5 | 19 · ~47 s |

Efficiency: several resumes share one model call (8 per batch), extraction and reports use low
reasoning effort, and a rerank reuses the cached extractions. A full screening went from about 59
model calls to about 17, so it fits free-tier keys limited to 5 requests per minute.

Safety: matching works on blinded text (names, contacts and links hidden). The resume is treated as
untrusted data, and a resume that tries to instruct the model gets a "prompt injection attempt" flag.
Negated or aspirational mentions ("no hands-on Kubernetes yet", "currently learning Go") never count
as matches.

## Run it

```bash
uv sync
cp .env.example .env   # set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (or set them in the UI)
uv run uvicorn app.main:app --port 8000
```
Open http://localhost:8000, click **Load sample set** (or upload PDF/DOCX/TXT/MD resumes and a JD),
then **Run**. To rerank, use the "Change requirements…" chip or type a change in plain words.

| Provider | Base URL |
|---|---|
| OpenAI | `https://api.openai.com/v1` |
| Anthropic Claude | `https://api.anthropic.com/v1/` |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| xAI Grok | `https://api.x.ai/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Groq | `https://api.groq.com/openai/v1` |

Robustness across providers: if a provider rejects an optional parameter (`response_format`,
`temperature`…), the call is retried without it. JSON is parsed from fenced or chatty replies, with one repair retry.
A required `why` argument on every tool makes each model state its reasoning. If a model can't do native tool calling,
the run switches to the fixed pipeline order and says so in the trace.

## API

- `POST /api/sample`, `POST /api/upload` → a session with the resumes loaded
- `POST /api/run {session_id, task, jd?, llm?}` → live event stream (plan, thought, tool_call, tool_result, subtask, jd, candidates, report, critique, final)
- `GET /api/export/{session_id}.json|.csv`: structured results for grading
- `GET /api/runs`, `GET /api/replay/{run_id}`: replay a recorded run
- `POST /api/test-model`, `GET /healthz`

## Sample data

`data/sample/` contains 16 resumes (strong, partial, missing information, irrelevant careers), the JD,
a changed JD and our hand-labelled ground truth. `eval/score.py` scores an export against it.
