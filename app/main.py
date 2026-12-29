"""PraxisNote API. Drafts never auto-save: approve, edit, or reject,
every human decision lands in the SQLite audit log."""
import json
import os
import sqlite3
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .data_gen import write_dataset
from .evaluate import run_eval
from .pipeline import PraxisPipeline

DB_PATH = os.environ.get("PRAXISNOTE_DB", "data/praxisnote.db")
app = FastAPI(title="PraxisNote", version="0.1.0")
pipeline = PraxisPipeline()

# Public demo guardrails: each draft can burn LLM quota, so cap per IP
# and per day. Generous enough for a recruiter clicking samples.
RATE_LIMIT_PER_HOUR = int(os.environ.get("PRAXISNOTE_RATE_PER_HOUR", "20"))
DAILY_DRAFT_CAP = int(os.environ.get("PRAXISNOTE_DAILY_CAP", "300"))
MAX_TRANSCRIPT_CHARS = 4000
_hits: dict[str, list[float]] = {}


def client_ip(request: Request) -> str:
    cf = request.headers.get("cf-connecting-ip")
    if cf:
        return cf
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request):
    ip = client_ip(request)
    now = time.time()
    hits = [t for t in _hits.get(ip, []) if now - t < 3600]
    if len(hits) >= RATE_LIMIT_PER_HOUR:
        raise HTTPException(
            429, f"rate limit: {RATE_LIMIT_PER_HOUR} drafts per hour per IP. "
                 "This is a public demo, please wait.")
    hits.append(now)
    _hits[ip] = hits
    conn = db()
    today = conn.execute(
        "SELECT COUNT(*) FROM drafts WHERE created_at > ?",
        (now - 86400,)).fetchone()[0]
    if today >= DAILY_DRAFT_CAP:
        raise HTTPException(
            429, "daily demo cap reached. The rule baseline still runs "
                 "in the repository, or try again tomorrow.")


def db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS drafts (
        id TEXT PRIMARY KEY, created_at REAL, transcript TEXT,
        result TEXT, status TEXT, final_fields TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT, draft_id TEXT, ts REAL,
        actor TEXT, action TEXT, detail TEXT)""")
    return conn


def audit(conn, draft_id, actor, action, detail=""):
    conn.execute("INSERT INTO audit (draft_id, ts, actor, action, detail)"
                 " VALUES (?, ?, ?, ?, ?)",
                 (draft_id, time.time(), actor, action, detail))


class DraftRequest(BaseModel):
    transcript: str
    actor: str = "doctor"


class DecisionRequest(BaseModel):
    actor: str = "doctor"
    fields: dict | None = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "praxisnote", "version": "0.1.0"}


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/api/samples")
def samples():
    cases = write_dataset()
    return [{"id": c["id"], "lang": c["lang"], "transcript": c["transcript"]}
            for c in cases[:8]]


@app.post("/api/drafts")
def create_draft(req: DraftRequest, request: Request):
    check_rate_limit(request)
    if len(req.transcript.strip()) < 20:
        raise HTTPException(422, "transcript too short")
    if len(req.transcript) > MAX_TRANSCRIPT_CHARS:
        raise HTTPException(422, f"transcript too long, max {MAX_TRANSCRIPT_CHARS} characters in the demo")
    result = pipeline.run(req.transcript)
    draft_id = uuid.uuid4().hex[:12]
    conn = db()
    conn.execute("INSERT INTO drafts VALUES (?, ?, ?, ?, ?, ?)",
                 (draft_id, time.time(), req.transcript, json.dumps(result),
                  "blocked" if result["blocked"] else "pending", None))
    audit(conn, draft_id, "system",
          "blocked_injection" if result["blocked"] else "draft_created",
          f"provider={result.get('provider')} latency_ms={result.get('latency_ms')}")
    conn.commit()
    return {"id": draft_id, **result}


def _decide(draft_id, req, action):
    conn = db()
    row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    if not row:
        raise HTTPException(404, "draft not found")
    if row["status"] != "pending":
        raise HTTPException(409, f"draft already {row['status']}")
    status = {"approve": "approved", "edit": "approved_edited",
              "reject": "rejected"}[action]
    conn.execute("UPDATE drafts SET status = ?, final_fields = ? WHERE id = ?",
                 (status, json.dumps(req.fields) if req.fields else None, draft_id))
    audit(conn, draft_id, req.actor, action,
          "fields edited by human" if action == "edit" else "")
    conn.commit()
    return {"id": draft_id, "status": status}


@app.post("/api/drafts/{draft_id}/approve")
def approve(draft_id: str, req: DecisionRequest):
    return _decide(draft_id, req, "approve")


@app.post("/api/drafts/{draft_id}/edit")
def edit(draft_id: str, req: DecisionRequest):
    if not req.fields:
        raise HTTPException(422, "edited fields required")
    return _decide(draft_id, req, "edit")


@app.post("/api/drafts/{draft_id}/reject")
def reject(draft_id: str, req: DecisionRequest):
    return _decide(draft_id, req, "reject")


@app.get("/api/audit")
def audit_log(limit: int = 50):
    conn = db()
    rows = conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?",
                        (limit,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/stats")
def stats():
    conn = db()
    counts = dict(conn.execute(
        "SELECT status, COUNT(*) FROM drafts GROUP BY status").fetchall())
    return {"drafts_by_status": counts,
            "audit_events": conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0]}


@app.post("/api/eval")
def evaluate(request: Request):
    check_rate_limit(request)
    return run_eval(pipeline)
