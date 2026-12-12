"""HTTP routes: the UI, sessions (sample set or uploads), model check, runs, replay and export."""

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import llm

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"
SAMPLE_DIR = ROOT / "data" / "sample"
RESUME_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

app = FastAPI(title="vertechx resume screening agents")

# In-memory sessions: one per loaded resume set. Holds the resumes and every later result,
# so a rerank can reuse the extractions instead of re-reading all resumes.
SESSIONS: dict[str, dict] = {}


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
    }
    SESSIONS[session["id"]] = session
    return session


def session_summary(session: dict) -> dict:
    return {
        "session_id": session["id"],
        "jd": session["jd"],
        "jd_changed": session["jd_changed"],
        "resumes": [
            {"id": r["id"], "filename": r["filename"], "chars": len(r["text"])}
            for r in session["resumes"].values()
        ],
    }


def file_to_text(filename: str, data: bytes) -> str:
    """Use the format-aware parser when it exists; plain text otherwise."""
    try:
        from app.parsing import extract_text
    except ImportError:
        return data.decode("utf-8", errors="replace")
    return extract_text(filename, data)


def unique_id(stem: str, taken: set) -> str:
    base = "".join(c if c.isalnum() else "_" for c in stem.lower()).strip("_") or "resume"
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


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
            resumes.append({"id": path.stem, "filename": path.name,
                            "text": file_to_text(path.name, path.read_bytes())})
    read = lambda name: (SAMPLE_DIR / name).read_text() if (SAMPLE_DIR / name).exists() else ""
    return session_summary(new_session(resumes, read("jd.md"), read("jd_changed.md")))


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), jd_file: UploadFile | None = File(None)):
    resumes, taken = [], set()
    for upload_file in files:
        data = await upload_file.read()
        name = upload_file.filename or "resume.txt"
        rid = unique_id(Path(name).stem, taken)
        taken.add(rid)
        resumes.append({"id": rid, "filename": name, "text": file_to_text(name, data)})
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
                "error": str(error)[:300]}
