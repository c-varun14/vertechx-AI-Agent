"""The orchestrator: plan → tool-calling loop over the specialist agents → critic → final answer.

Every step is pushed to the UI as an event through `emit`, so the judges watch the agents work.
"""

import json
import re
import time

from app import llm, tools

MAX_TOOL_CALLS = 12
MAX_TURNS = 16
MAX_REVISIONS = 6

PLANNER_PROMPT = """You are the Orchestrator of a resume-screening team. Plan how to complete the user's task.
Your team (tools): {tool_list}
Return JSON: {{"steps": [{{"id": 1, "title": str, "tool_hint": str}}]}} with 3-7 steps.
tool_hint is one tool name from the list, or "critic" for the final quality check of the reports.
Use what's already done (session state) instead of redoing it: when the user changes the
requirements, update them and re-match, re-rank and re-report; resumes don't need re-extracting."""

ORCHESTRATOR_PROMPT = """You are the Orchestrator of a resume-screening team of specialist agents, available as tools.
Complete the user's task by calling the tools, following the plan. Rules:
- Every tool has a "why" argument: one short sentence on why you're calling it now.
- Use candidate_ids ["all"] for batch work; never call a tool once per candidate.
- If a tool fails, read its message and fix the cause (e.g. run the missing earlier step), or explain.
- A full screening is: parse_job_description → extract_profiles → match_skills → rank_candidates → write_reports.
- For changed requirements: update_requirements → match_skills → rank_candidates → write_reports.
- Don't call get_candidate to spot-check your own results (the Critic reviews every report after you);
  use it only when the user asks about a specific candidate.
- When everything is done, reply WITHOUT tool calls with 2-3 sentences summarising the outcome
  (top candidates, notable gaps, missing information). Never invent numbers.

Plan:
{plan}

Session state:
{state}"""

CRITIC_PROMPT = """You are the Critic. Check each candidate evaluation report against that candidate's record.
A report is wrong if it states a skill, employer, number, degree or rank that the record doesn't support,
contradicts the recommendation, or ignores missing information / irrelevant experience listed in the record.
Return JSON: {"verdict": "pass"|"revise", "notes": str,
"revise": [{"candidate_id": str, "problem": str}]}
Only list real factual problems, not style. notes: one or two sentences on overall quality."""


def session_state(session: dict) -> str:
    requirements = session.get("requirements")
    return json.dumps({
        "resumes_loaded": len(session["resumes"]),
        "candidate_ids": list(session["resumes"]),
        "profiles_extracted": len(session["profiles"]),
        "current_requirements": requirements,
        "candidates_matched_against_current_requirements": len(session["matches"]),
        "ranked": len(session.get("rows") or []),
        "reports_written": len(session.get("reports") or {}),
    })


class Run:
    """State of one run: the plan's progress and the tool-call budget."""

    def __init__(self, session: dict, task: str, cfg: dict, emit):
        self.session, self.task, self.cfg, self.emit = session, task, cfg, emit
        self.ctx = {"session": session, "cfg": cfg, "emit": emit}
        self.steps: list[dict] = []
        self.step_status: dict = {}
        self.tool_calls = 0
        self.started = time.monotonic()
        self.usage = llm.start_usage()

    # ------------------------------------------------------------ plan

    async def make_plan(self) -> None:
        tool_list = "; ".join(f"{t['name']}: {t['description']}" for t in tools.TOOLS)
        user = f"Task: {self.task}\nSession state: {session_state(self.session)}"
        try:
            reply = await llm.chat_json(self.cfg, PLANNER_PROMPT.format(tool_list=tool_list), user, temperature=0.2)
            steps = [{"id": i, "title": str(s.get("title", "")), "tool_hint": str(s.get("tool_hint", ""))}
                     for i, s in enumerate(reply.get("steps") or [], start=1) if isinstance(s, dict)]
        except Exception as error:
            await self.emit({"type": "thought", "agent": "orchestrator", "text": f"Planner failed ({error}); using the standard plan."})
            steps = []
        if not steps:
            steps = default_plan(self.session, self.task)
        if not any(s["tool_hint"] == "critic" for s in steps):
            steps.append({"id": len(steps) + 1, "title": "Critic checks every report against the data", "tool_hint": "critic"})
        self.steps = steps
        await self.emit({"type": "plan", "steps": steps})

    async def start_step_for(self, hint: str):
        """Tick the plan: the first unfinished step whose tool_hint matches this tool."""
        for step in self.steps:
            if step["tool_hint"] == hint and self.step_status.get(step["id"]) is None:
                self.step_status[step["id"]] = "running"
                await self.emit({"type": "step_started", "step_id": step["id"]})
                return step["id"]
        return None

    async def finish_step(self, step_id, ok: bool):
        if step_id is not None:
            self.step_status[step_id] = "done" if ok else "failed"
            await self.emit({"type": "step_done", "step_id": step_id, "status": self.step_status[step_id]})

    # ------------------------------------------------------------ tools

    async def run_tool(self, name: str, args: dict, call_id: str, why: str = "") -> dict:
        self.tool_calls += 1
        if why:
            await self.emit({"type": "thought", "agent": "orchestrator", "text": why})
        step_id = await self.start_step_for(name)
        await self.emit({"type": "tool_call", "call_id": call_id, "tool": name, "args": args})
        started = time.monotonic()
        result = await tools.call(name, args, self.ctx)
        ms = int((time.monotonic() - started) * 1000)
        await self.emit({"type": "tool_result", "call_id": call_id, "tool": name, "ok": result["ok"],
                         "summary": result["summary"], "ms": ms})
        await self.finish_step(step_id, result["ok"])
        await self.emit_usage()
        return result

    async def emit_usage(self) -> None:
        await self.emit({"type": "usage", **self.usage, "seconds": round(time.monotonic() - self.started, 1)})

    # ------------------------------------------------------------ executor loop

    async def execute(self) -> str:
        """Native tool calling. Returns the orchestrator's closing summary ('' if it stopped early)."""
        plan_text = "\n".join(f"{s['id']}. {s['title']} [{s['tool_hint']}]" for s in self.steps)
        messages = [
            {"role": "system", "content": ORCHESTRATOR_PROMPT.format(plan=plan_text, state=session_state(self.session))},
            {"role": "user", "content": self.task},
        ]
        nudged = False
        for turn in range(MAX_TURNS):
            budget_left = self.tool_calls < MAX_TOOL_CALLS
            message = await llm.chat(self.cfg, messages, tools=tools_with_why() if budget_left else None)
            calls = message.tool_calls or []
            text = strip_think(message.content or "")
            if not calls:
                if self.tool_calls == 0 and not nudged:
                    # Some models describe the plan instead of acting: ask once, explicitly.
                    nudged = True
                    messages += [{"role": "assistant", "content": text or "(no reply)"},
                                 {"role": "user", "content": "Start now: call the first tool."}]
                    continue
                return text
            if text:
                await self.emit({"type": "thought", "agent": "orchestrator", "text": text[:400]})
            messages.append(assistant_message(message))
            for call in calls:
                args = parse_args(call.function.arguments)
                why = str(args.pop("why", "") or "")
                if self.tool_calls >= MAX_TOOL_CALLS:
                    result = {"ok": False, "summary": "Tool budget used up; summarise what you have."}
                else:
                    result = await self.run_tool(call.function.name, args, call.id or f"c{self.tool_calls}", why)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": tools.truncate(json.dumps(tool_message(result), default=str))})
        return ""

    # ------------------------------------------------------------ fixed-order fallback / safety net

    async def finish_pipeline(self, reason: str) -> None:
        """Run whatever stages are still missing, in the fixed order. Labelled in the UI as a fallback."""
        session = self.session
        pending = []
        is_change = bool(session.get("rows")) and re.search(r"\b(change|rerank|re-rank|now|drop|add|must)\b", self.task, re.I)
        if not session.get("requirements"):
            pending.append(("parse_job_description", {}))
        elif is_change and not self.tool_calls:
            pending.append(("update_requirements", {"change": self.task}))
        if len(session["profiles"]) < len(session["resumes"]):
            pending.append(("extract_profiles", {"candidate_ids": ["all"]}))
        if not session["matches"] or pending:
            pending.append(("match_skills", {"candidate_ids": ["all"]}))
        if not session.get("rows") or pending:
            pending.append(("rank_candidates", {}))
        missing_reports = [r["id"] for r in session.get("rows") or [] if r["id"] not in session.get("reports", {})]
        if pending or missing_reports:
            pending.append(("write_reports", {"candidate_ids": ["all"] if pending else missing_reports}))
        if not pending:
            return
        await self.emit({"type": "fallback", "message": reason})
        for index, (name, args) in enumerate(pending):
            result = await self.run_tool(name, args, f"fb{index}", f"Fixed pipeline: {name}.")
            if not result["ok"] and name in ("parse_job_description", "extract_profiles"):
                break

    # ------------------------------------------------------------ critic

    async def critique(self) -> None:
        step_id = await self.start_step_for("critic")
        reports = self.session.get("reports") or {}
        rows = {r["id"]: r for r in self.session.get("rows") or []}
        if not reports:
            await self.emit({"type": "critique", "verdict": "revise", "notes": "No reports were written."})
            await self.finish_step(step_id, False)
            return
        verdict = await self.review(list(reports))
        flagged = [item for item in verdict["revise"] if item["candidate_id"] in rows][:MAX_REVISIONS]
        shown = verdict["verdict"] if verdict["verdict"] == "skipped" or flagged else "pass"
        await self.emit({"type": "critique", "verdict": shown, "notes": verdict["notes"]})
        if flagged:
            for item in flagged:
                await self.emit({"type": "thought", "agent": "report",
                                 "text": f"Rewriting {rows[item['candidate_id']]['name']}'s report: {item['problem']}"})
                await tools.write_one_report(self.ctx, rows[item["candidate_id"]], item["problem"])
            second = await self.review([item["candidate_id"] for item in flagged])
            notes = f"Revised {len(flagged)} report(s). " + (second["notes"] or "")
            # A failed recheck stays "skipped" so the trace never claims a pass it didn't get.
            second_verdict = "skipped" if second["verdict"] == "skipped" else ("revise" if second["revise"] else "pass")
            await self.emit({"type": "critique", "verdict": second_verdict, "notes": notes})
        await self.finish_step(step_id, True)

    async def review(self, ids: list[str]) -> dict:
        rows = {r["id"]: r for r in self.session["rows"]}
        total = len(rows)
        cases = []
        for cid in ids:
            record = tools.report_record(rows[cid], self.session["profiles"][cid], total)
            narrative = self.session["reports"][cid].split("**Missing information:**")[-1]
            cases.append(f"### candidate_id: {cid}\nRECORD: {json.dumps(record, default=str)}\nREPORT:\n{narrative}")
        try:
            reply = await llm.chat_json(self.cfg, CRITIC_PROMPT, "\n\n".join(cases))
        except Exception as error:
            return {"verdict": "skipped", "notes": f"Critic unavailable ({llm.describe_error(error)[:120]}); report headers are still filled from data.", "revise": []}
        revise = [item for item in reply.get("revise") or []
                  if isinstance(item, dict) and item.get("candidate_id") in rows and item.get("problem")]
        return {"verdict": reply.get("verdict", "pass"), "notes": str(reply.get("notes", "")), "revise": revise}

    # ------------------------------------------------------------ final answer

    def final_answer(self, summary: str) -> str:
        session = self.session
        rows = session.get("rows") or []
        if not rows:
            return summary or "No ranking was produced."
        requirements = session["requirements"]
        lines = [f"## Ranking: {requirements['title']}",
                 f"Must-haves: {', '.join(requirements['must_have'])}", "",
                 "| # | Candidate | Score | Must-haves met | Missing info | Recommendation |",
                 "|---|---|---|---|---|---|"]
        for row in rows:
            moved = ""
            if row.get("prev_rank") and row["prev_rank"] != row["rank"]:
                moved = f" ({'▲' if row['prev_rank'] > row['rank'] else '▼'}{abs(row['prev_rank'] - row['rank'])})"
            must_total = len(row["must_have_matched"]) + len(row["must_have_missing"])
            lines.append(f"| {row['rank']}{moved} | {row['name']} | {row['score']} | {len(row['must_have_matched'])}/{must_total}"
                         f" | {', '.join(row['missing_fields']) or '-'} | {row['recommendation']} |")
        closing = summary or session.get("shortlist_summary") or ""
        if closing:
            lines += ["", closing]
        return "\n".join(lines)

    async def go(self) -> None:
        await self.make_plan()
        summary = ""
        try:
            summary = await self.execute()
        except Exception as error:
            detail = llm.describe_error(error)[:200]
            if getattr(error, "status_code", None) in (401, 402, 403, 404):
                # Bad key, no credit or unknown model: retrying in another order can't help.
                await self.emit({"type": "error", "message": f"Model account problem, check the key/model in settings: {detail}"})
                return
            await self.emit({"type": "thought", "agent": "orchestrator", "text": f"Orchestrator model call failed: {detail}"})
            await self.finish_pipeline("The orchestrator's tool-calling call failed, so the remaining stages run in fixed pipeline order.")
        else:
            await self.finish_pipeline("The orchestrator stopped before every stage was done; finishing the remaining stages in fixed order.")
        await self.critique()
        for step in self.steps:
            if self.step_status.get(step["id"]) is None:
                await self.emit({"type": "step_done", "step_id": step["id"], "status": "skipped"})
        await self.emit_usage()
        await self.emit({"type": "final", "answer_markdown": self.final_answer(summary)})


def default_plan(session: dict, task: str) -> list[dict]:
    if session.get("rows") and re.search(r"change|rerank|re-rank", task, re.I):
        names = ["update_requirements", "match_skills", "rank_candidates", "write_reports"]
    else:
        names = ["parse_job_description", "extract_profiles", "match_skills", "rank_candidates", "write_reports"]
    titles = {"parse_job_description": "Parse the job description", "update_requirements": "Apply the requirement change",
              "extract_profiles": "Extract structured profiles", "match_skills": "Match skills to requirements",
              "rank_candidates": "Rank candidates", "write_reports": "Write evaluation reports"}
    return [{"id": i, "title": titles[n], "tool_hint": n} for i, n in enumerate(names, start=1)]


def tools_with_why() -> list[dict]:
    """Add a required 'why' argument to every tool: every model then states its reason in a field,
    even models that never write text alongside tool calls."""
    specs = tools.openai_tools()
    for spec in specs:
        params = json.loads(json.dumps(spec["function"]["parameters"]))
        params.setdefault("properties", {})["why"] = {"type": "string", "description": "One short sentence: why this call, now."}
        params["required"] = ["why"] + [r for r in params.get("required", []) if r != "why"]
        spec["function"]["parameters"] = params
    return specs


def assistant_message(message) -> dict:
    """Send the assistant turn back exactly as received, extra fields included: Gemini 3 rejects
    the next turn unless its tool calls keep their `thought_signature`."""
    data = message.model_dump(exclude_none=True)
    data["role"] = "assistant"
    for call in data.get("tool_calls", []):
        call["function"]["arguments"] = call["function"].get("arguments") or "{}"
    return data


def parse_args(raw: str | None) -> dict:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def tool_message(result: dict) -> dict:
    """What the orchestrator sees: the summary plus compact data (full data stays in the session)."""
    return {"ok": result["ok"], "summary": result["summary"], "data": result.get("data")}


async def run_task(session: dict, task: str, cfg: dict, emit) -> None:
    await Run(session, task, cfg, emit).go()
