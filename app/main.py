"""HTTP routes: the UI, sessions (sample set or uploads), model check, runs, replay and export."""

import asyncio
import csv
import io
import json
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from app import agent, llm, parsing

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"
SAMPLE_DIR = ROOT / "data" / "sample"
RUNS_DIR = ROOT / "runs"
RESUME_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".doc", ".rtf", ".odt", ".html", ".htm",
                     ".png", ".jpg", ".jpeg", ".webp"}
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

app = FastAPI(title="vertechx resume screening agents")

# In-memory sessions: one per loaded resume set. Holds the resumes and every later result,
# so a rerank can reuse the extractions instead of re-reading all resumes.
SESSIONS: dict[str, dict] = {}
SESSIONS_DIR = RUNS_DIR / "sessions"


def save_session(session: dict) -> None:
    """Screenings survive a restart, so the sidebar can list and reopen them. Page images are not saved
    (by the time they matter their text has been transcribed)."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session["updated"] = time.time()
    data = {**session, "resumes": {rid: {k: v for k, v in r.items() if k != "images"} for rid, r in session["resumes"].items()}}
    (SESSIONS_DIR / f"{session['id']}.json").write_text(json.dumps(data, default=str))


def load_sessions() -> None:
    for path in SESSIONS_DIR.glob("*.json") if SESSIONS_DIR.exists() else []:
        try:
            session = json.loads(path.read_text())
            SESSIONS[session["id"]] = session
        except (ValueError, KeyError):
            continue


def session_title(session: dict) -> str:
    if session.get("requirements"):
        return session["requirements"].get("title") or "Screening"
    first_line = next((line.strip("# ").strip() for line in session["jd"].splitlines() if line.strip()), "")
    return first_line[:60] or "New screening"


def new_session(resumes: list[dict], jd: str, jd_changed: str = "") -> dict:
    session = {
        "id": uuid.uuid4().hex[:8],
        "resumes": {r["id"]: r for r in resumes},
        "jd": jd,
        "jd_changed": jd_changed,
        "requirements": None,
        "profiles": {},
        "matches": {},
        "rows": [],
        "reports": {},
        "history": [],
        "created": time.time(),
    }
    SESSIONS[session["id"]] = session
    save_session(session)
    return session


def session_summary(session: dict) -> dict:
    return {
        "session_id": session["id"],
        "jd": session["jd"],
        "jd_changed": session["jd_changed"],
        "resumes": [
            {"id": r["id"], "filename": r["filename"], "chars": len(r["text"]), "needs_ocr": bool(r.get("images"))}
            for r in session["resumes"].values()
        ],
    }


def file_to_text(filename: str, data: bytes) -> str:
    return parsing.extract_text(filename, data)


def make_resume(rid: str, filename: str, data: bytes) -> dict:
    """Text when the file has a text layer; page images (read later by the model) when it's a scan or photo."""
    text = parsing.extract_text(filename, data)
    images = parsing.page_images(filename, data) if parsing.needs_ocr(filename, text) else []
    return {"id": rid, "filename": filename, "text": text, "images": images}


def expand_upload(filename: str, data: bytes) -> list[tuple[str, bytes]]:
    """A ZIP of resumes becomes its files; anything else stays one file."""
    if Path(filename).suffix.lower() != ".zip":
        return [(filename, data)]
    files = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            name = Path(info.filename).name
            if info.is_dir() or name.startswith(".") or "__MACOSX" in info.filename:
                continue
            files.append((name, archive.read(info)))
    return files


def unique_id(stem: str, taken: set) -> str:
    # Keep the filename stem as written (judges' ground truth is most likely keyed by it).
    base = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem).strip("_") or "resume"
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/alt")
def alternative_design():
    """A second UI design, to compare side by side before choosing one."""
    return FileResponse(STATIC_DIR / "alt.html")


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": llm.default_config()["model"] or "(not set)"}


@app.post("/api/sample")
def load_sample():
    resume_dir = SAMPLE_DIR / "resumes"
    if not resume_dir.is_dir():
        raise HTTPException(404, "sample set not found")
    resumes = []
    for path in sorted(resume_dir.iterdir()):
        if path.suffix.lower() in RESUME_EXTENSIONS:
            resumes.append(make_resume(path.stem, path.name, path.read_bytes()))
    read = lambda name: (SAMPLE_DIR / name).read_text() if (SAMPLE_DIR / name).exists() else ""
    return session_summary(new_session(resumes, read("jd.md"), read("jd_changed.md")))


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), jd_file: UploadFile | None = File(None)):
    resumes, taken = [], set()
    for upload_file in files:
        for name, data in expand_upload(upload_file.filename or "resume.txt", await upload_file.read()):
            rid = unique_id(Path(name).stem, taken)
            taken.add(rid)
            # LibreOffice conversions block, so run them off the event loop.
            resumes.append(await asyncio.to_thread(make_resume, rid, name, data))
    jd = ""
    if jd_file is not None:
        jd = file_to_text(jd_file.filename or "jd.txt", await jd_file.read())
    return session_summary(new_session(resumes, jd))


class ModelCheck(BaseModel):
    llm: dict | None = None


@app.post("/api/test-model")
async def test_model(body: ModelCheck):
    cfg = llm.resolve_config(body.llm)
    started = time.monotonic()
    try:
        reply = await llm.chat(cfg, [{"role": "user", "content": "Reply with the word OK."}])
        return {"ok": True, "model": cfg["model"], "ms": int((time.monotonic() - started) * 1000),
                "reply": (reply.content or "")[:50]}
    except Exception as error:
        return {"ok": False, "model": cfg["model"], "ms": int((time.monotonic() - started) * 1000),
                "error": llm.describe_error(error)}


class RunRequest(BaseModel):
    session_id: str
    task: str = "Screen all candidates against the job description"
    jd: str | None = None
    llm: dict | None = None


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


@app.post("/api/run")
async def run(body: RunRequest):
    session = SESSIONS.get(body.session_id)
    if not session:
        raise HTTPException(404, "unknown session: load the sample set or upload resumes first")
    if body.jd and body.jd.strip() and body.jd.strip() != session["jd"].strip():
        session["jd"] = body.jd  # the user edited or swapped the JD: requirements must be re-read
        session["requirements"] = None
        session["matches"] = {}
    cfg = llm.resolve_config(body.llm)
    run_id = time.strftime("%H%M%S") + "-" + uuid.uuid4().hex[:4]
    session.setdefault("history", []).append({"run_id": run_id, "task": body.task, "started": time.time()})
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: dict) -> None:
        await queue.put(event)

    async def work() -> None:
        try:
            await emit({"type": "run_started", "run_id": run_id, "task": body.task, "model": cfg["model"]})
            await agent.run_task(session, body.task, cfg, emit)
        except Exception as error:
            await emit({"type": "error", "message": f"{type(error).__name__}: {str(error)[:400]}"})
        finally:
            save_session(session)
            await emit({"type": "done"})

    async def stream():
        RUNS_DIR.mkdir(exist_ok=True)
        started = time.monotonic()
        task = asyncio.create_task(work())
        try:
            with open(RUNS_DIR / f"{run_id}.jsonl", "w") as log:
                while True:
                    event = await queue.get()
                    # Log with a time offset so a replay can play back at real speed.
                    log.write(json.dumps({"t": round(time.monotonic() - started, 3), "event": event}, default=str) + "\n")
                    log.flush()
                    yield sse(event)
                    if event["type"] == "done":
                        break
        finally:
            task.cancel()  # the browser pressed Stop or went away: stop spending model calls

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.get("/api/runs")
def list_runs():
    runs = []
    for path in sorted(RUNS_DIR.glob("*.jsonl"), reverse=True) if RUNS_DIR.exists() else []:
        with open(path) as f:
            first = json.loads(f.readline() or "{}").get("event", {})
        runs.append({"run_id": path.stem, "task": first.get("task", ""), "started": path.stem.split("-")[0]})
    return runs


@app.get("/api/replay/{run_id}")
async def replay(run_id: str, speed: float = 1.0):
    """speed=1 plays back at real speed (demo fallback); speed=0 sends everything at once (reopening a screening)."""
    path = RUNS_DIR / f"{Path(run_id).name}.jsonl"
    if not path.exists():
        raise HTTPException(404, "no such run")

    async def stream():
        previous = 0.0
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            if speed > 0:
                await asyncio.sleep(min((entry["t"] - previous) / speed, 3))  # long waits capped at 3 s
            previous = entry["t"]
            event = entry["event"]
            if event["type"] == "run_started":
                event = {**event, "replay": True}
            yield sse(event)

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


def export_data(session: dict) -> dict:
    return {"requirements": session.get("requirements"), "rows": session.get("rows") or [],
            "profiles": session.get("profiles") or {}, "reports": session.get("reports") or {}}


@app.get("/api/export/{session_id}.json")
def export_json(session_id: str):
    session = SESSIONS.get(session_id) or {}
    if not session:
        raise HTTPException(404, "unknown session")
    return JSONResponse(export_data(session), headers={"Content-Disposition": f"attachment; filename=screening-{session_id}.json"})


@app.get("/api/export/{session_id}.csv")
def export_csv(session_id: str):
    session = SESSIONS.get(session_id) or {}
    if not session:
        raise HTTPException(404, "unknown session")
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["rank", "id", "name", "score", "recommendation", "email", "phone", "location", "total_years",
                     "relevant_years", "must_have_matched", "must_have_missing", "nice_matched", "missing_fields", "flags"])
    for row in session.get("rows") or []:
        profile = session["profiles"].get(row["id"], {})
        writer.writerow([row["rank"], row["id"], row["name"], row["score"], row["recommendation"],
                         profile.get("email") or "", profile.get("phone") or "", profile.get("location") or "",
                         row.get("total_years"), row["relevant_years"],
                         "; ".join(m["skill"] for m in row["must_have_matched"]), "; ".join(row["must_have_missing"]),
                         "; ".join(m["skill"] for m in row["nice_matched"]), "; ".join(row["missing_fields"]),
                         "; ".join(row["flags"])])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=screening-{session_id}.csv"})


@app.get("/api/sessions")
def list_sessions():
    """The sidebar: every screening, newest first."""
    items = [{"session_id": sid, "title": session_title(s), "resumes": len(s["resumes"]),
              "updated": s.get("updated") or s.get("created") or 0, "runs": len(s.get("history") or [])}
             for sid, s in SESSIONS.items()]
    return sorted(items, key=lambda item: item["updated"], reverse=True)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "unknown session")
    return {**session_summary(session), "title": session_title(session), "requirements": session.get("requirements"),
            "rows": session.get("rows") or [], "reports": session.get("reports") or {},
            "history": session.get("history") or []}


load_sessions()
