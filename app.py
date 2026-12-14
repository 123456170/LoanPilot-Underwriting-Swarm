"""
LoanPilot Underwriting Swarm — single-file Streamlit application.

A live, CPU-only, offline demo of an agentic AI underwriting desk for SME loans:
five specialist agents (Intake, Spreader, Risk Analyst, Policy Checker, Memo Writer)
plus Supervisor / Verifier / Archivist system lanes assemble a loan file, spread
financials, test policy rules with citations, debate a devil's-advocate challenge
log, and draft a credit memo where every claim is hyperlinked to a source line.
A human maker-checker gate makes the final decision; every consequential action
is written to a hash-chained SQLite audit ledger.

All data is synthetic (Faker + seeded distributions styled on German Credit /
Lending Club schemas). The PD model is a small gradient-boosted stump ensemble
trained at runtime on the seeded synthetic portfolio; metrics shown are computed
live, never hard-coded. No API keys, no network calls, no GPU required.

Run:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import sqlite3
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from faker import Faker
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# Constants & palette
# ----------------------------------------------------------------------------

APP_TITLE = "LoanPilot Underwriting Swarm"
DB_PATH = Path("loanpilot_state.db")
GENESIS = "GENESIS"

C = {
    "bg0": "#070D1A", "bg1": "#0B1526", "surface": "#101E33", "surface2": "#16263F",
    "line": "#22344F", "ink": "#E9EFFA", "muted": "#9FB0C8",
    "cyan": "#38BDF8", "blue": "#5B8CFF", "emerald": "#2FD48F", "amber": "#F5B84B",
    "red": "#F4635E", "violet": "#A78BFA", "gold": "#E4C576", "teal": "#2ED3C6",
    "paper": "#F7F1E3", "paperink": "#232A35",
}
CHART_COLORS = [C["cyan"], C["emerald"], C["amber"], C["red"], C["violet"], C["gold"], C["blue"], C["teal"]]

AGENTS = ["Intake", "Spreader", "Risk Analyst", "Policy Checker", "Memo Writer"]
SYS_AGENTS = ["Supervisor", "Verifier", "Archivist"]
AGENT_COLOR = {
    "Intake": C["blue"], "Spreader": C["teal"], "Risk Analyst": C["violet"],
    "Policy Checker": C["amber"], "Memo Writer": C["gold"],
    "Supervisor": C["cyan"], "Verifier": C["emerald"], "Archivist": C["muted"],
    "Challenger": C["red"], "System": C["muted"],
}

PERSONAS = {
    "Analyst": "Maya Chen",
    "Compliance Officer": "Daniel Okafor",
    "Auditor": "Priya Nair",
    "Administrator": "Sam Torres",
}
ROLE_PAGES = {
    "Analyst": ["Command Deck", "Underwriting Studio", "Work Queue", "Model Lab", "Audit Ledger"],
    "Compliance Officer": ["Command Deck", "Underwriting Studio", "Work Queue", "Model Lab", "Audit Ledger"],
    "Auditor": ["Command Deck", "Underwriting Studio", "Work Queue", "Model Lab", "Audit Ledger"],
    "Administrator": ["Command Deck", "Underwriting Studio", "Work Queue", "Model Lab", "Audit Ledger", "Control Room"],
}
DECIDE_ROLES = {"Compliance Officer", "Administrator"}
EDIT_ROLES = {"Analyst", "Administrator"}

STATUS_COLOR = {
    "NEW": C["cyan"], "RUNNING": C["blue"], "AWAITING_HUMAN": C["amber"],
    "APPROVED": C["emerald"], "APPROVED_CONDITIONS": C["teal"],
    "DECLINED": C["red"], "INFO_REQUESTED": C["violet"],
}
STATUS_LABEL = {
    "NEW": "New", "RUNNING": "Swarm running", "AWAITING_HUMAN": "Awaiting human gate",
    "APPROVED": "Approved", "APPROVED_CONDITIONS": "Approved · conditions",
    "DECLINED": "Declined", "INFO_REQUESTED": "Info requested",
}
REC_COLOR = {
    "APPROVE": C["emerald"], "APPROVE_WITH_CONDITIONS": C["teal"],
    "REQUEST_INFORMATION": C["violet"], "DECLINE": C["red"],
}
REC_LABEL = {
    "APPROVE": "Approve", "APPROVE_WITH_CONDITIONS": "Approve with conditions",
    "REQUEST_INFORMATION": "Request information", "DECLINE": "Decline",
}

SECTORS = ["Precision Manufacturing", "Wholesale Distribution", "Specialty Retail",
           "Business Services", "Food Processing", "Construction Trades",
           "Logistics", "Healthcare Clinics"]
SECTOR_RISK = {s: i for i, s in enumerate(SECTORS)}
REGIONS = ["Midwest", "Northeast", "South", "West"]
INELIGIBLE_SECTORS = {"Gambling", "Crypto Speculation", "Adult Entertainment"}

KIND_COLOR = {
    "PLAN": C["cyan"], "TOOL_CALL": C["blue"], "TOOL_RESULT": C["teal"],
    "MESSAGE": C["muted"], "CHALLENGE": C["red"], "RESPONSE": C["violet"],
    "VERDICT": C["amber"], "CHECK": C["emerald"], "WARN": C["amber"],
    "FALLBACK": C["red"], "GATE": C["gold"], "AUDIT": C["muted"],
    "STAGE": C["cyan"], "SENDBACK": C["red"], "RAG": C["gold"],
}

# Self-written credit policy (the "PDF" stand-in). Line numbers are citation targets.
POLICY_LINES = [
    ("§1.0", "Scope: unsecured and secured SME term loans $25k–$2.0M, 12–84 months."),
    ("§2.1", "Minimum Debt Service Coverage Ratio (DSCR) 1.25x. Below 1.00x: decline. 1.00–1.25x: refer with covenant."),
    ("§2.2", "Maximum Total Debt / EBITDA 4.0x. Above 6.0x: decline. 4.0–6.0x: refer."),
    ("§2.3", "Minimum current ratio 1.10x at most recent fiscal year end."),
    ("§3.1", "Top-customer revenue concentration must not exceed 30% without an executed multi-year contract."),
    ("§4.1", "Borrower must have at least 3 years of continuous trading history."),
    ("§4.2", "Principal owner consumer bureau score minimum 640."),
    ("§5.1", "Ineligible sectors: Gambling, Crypto Speculation, Adult Entertainment."),
    ("§6.1", "Secured loans: LTV against appraised collateral ≤ 85%. Unsecured exposure capped at $250,000."),
    ("§7.1", "Verified bank deposits must reconcile to stated revenue within 15%."),
    ("§8.1", "Required file: application, two fiscal years of income statements, balance sheet, bank statements, KYC/ownership."),
    ("§9.1", "All adverse or conditional decisions require a named human approver (maker-checker); the proposer may not approve."),
    ("§9.2", "Every memo assertion must cite a source document line; unsupported assertions must be labelled UNVERIFIED."),
]

REQUIRED_DOCS = ["D1", "D2", "D3", "D4", "D5", "D6"]
DOC_TITLES = {
    "D1": "Loan application summary", "D2": "Income statement · FY-1 (latest)",
    "D3": "Income statement · FY-2 (prior)", "D4": "Balance sheet · FY-1",
    "D5": "Bank statement summary (12 mo)", "D6": "KYC & ownership schedule",
    "D7": "Collateral appraisal schedule", "POL": "Credit policy (self-written, synthetic)",
}

# Modeled manual baseline (documented assumptions, not measured claims).
MANUAL_BASE_HOURS = 9.0
MANUAL_HOURS_PER_DOC = 0.7
MANUAL_HOURS_PER_FLAG = 2.5
MANUAL_ERROR_BASE = 0.06
HUMAN_REVIEW_MINUTES = 12.0

CSS = """
<style>
:root{
  --bg0:#070D1A; --bg1:#0B1526; --surface:#101E33; --surface2:#16263F;
  --line:#22344F; --ink:#E9EFFA; --muted:#9FB0C8;
  --cyan:#38BDF8; --blue:#5B8CFF; --emerald:#2FD48F; --amber:#F5B84B;
  --red:#F4635E; --violet:#A78BFA; --gold:#E4C576; --teal:#2ED3C6;
}
html,body,[data-testid="stAppViewContainer"]{color:var(--ink);}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1100px 520px at 8% -10%, rgba(56,189,248,.14), transparent 60%),
    radial-gradient(900px 480px at 96% 4%, rgba(167,139,250,.12), transparent 60%),
    radial-gradient(1000px 620px at 50% 110%, rgba(46,211,198,.10), transparent 60%),
    linear-gradient(160deg, var(--bg0), var(--bg1) 55%, #0A1424);
  background-attachment: fixed;
}
[data-testid="stAppViewContainer"]::before{
  content:""; position:fixed; inset:0; pointer-events:none; opacity:.05; z-index:0;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='140' height='140'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/></filter><rect width='140' height='140' filter='url(%23n)' opacity='0.55'/></svg>");
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0A1322,#0B1526 60%,#0C1830);
  border-right:1px solid var(--line);
}
[data-testid="stSidebar"] *{color:var(--ink);}
.block-container{padding-top:1.2rem; padding-bottom:3rem; max-width:1500px;}
h1,h2,h3{letter-spacing:.2px;}
.lp-brand{display:flex;align-items:center;gap:.6rem;padding:.35rem 0 .1rem;}
.lp-brand .mark{width:38px;height:38px;border-radius:10px;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,var(--blue),var(--teal)); box-shadow:0 0 22px rgba(56,189,248,.35);}
.lp-brand .t1{font-family:Georgia,'Times New Roman',serif;font-size:1.22rem;font-weight:700;color:var(--gold);}
.lp-brand .t2{font-size:.72rem;color:var(--muted);letter-spacing:.16em;text-transform:uppercase;}
.lp-rule{height:2px;margin:.4rem 0 .8rem;background:linear-gradient(90deg,var(--gold),var(--teal),transparent);border-radius:2px;}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.8rem;margin:.4rem 0 1rem;}
.kpi{background:linear-gradient(180deg,var(--surface),var(--surface2));border:1px solid var(--line);
  border-top:3px solid var(--acc,var(--cyan));border-radius:14px;padding:.8rem .95rem;
  box-shadow:0 8px 24px rgba(0,0,0,.35);animation:fadeUp .5s ease both;}
.kpi .k-label{font-size:.7rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);}
.kpi .k-value{font-family:Georgia,serif;font-size:1.7rem;font-weight:700;margin:.15rem 0 .05rem;color:var(--ink);}
.kpi .k-sub{font-size:.76rem;color:var(--muted);}
.chip{display:inline-block;padding:.14rem .55rem;border-radius:999px;font-size:.72rem;font-weight:700;
  letter-spacing:.04em;border:1px solid;line-height:1.25;white-space:nowrap;}
.lane-board{display:grid;grid-template-columns:repeat(auto-fit,minmax(128px,1fr));gap:.6rem;margin:.5rem 0 .8rem;}
.lane{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.55rem .65rem;position:relative;overflow:hidden;}
.lane .l-name{font-size:.74rem;font-weight:700;letter-spacing:.05em;}
.lane .l-state{font-size:.68rem;color:var(--muted);margin-top:.15rem;min-height:1.9em;}
.lane .l-bar{height:4px;border-radius:4px;background:#1A2A44;margin-top:.35rem;overflow:hidden;}
.lane .l-bar i{display:block;height:100%;border-radius:4px;background:var(--lc,var(--cyan));transition:width .5s ease;}
.lane.active{border-color:var(--lc);box-shadow:0 0 18px color-mix(in srgb,var(--lc) 35%, transparent);}
.lane.active::after{content:"";position:absolute;inset:0;background:linear-gradient(120deg,transparent 30%,color-mix(in srgb,var(--lc) 14%, transparent) 50%,transparent 70%);
  animation:sweep 1.6s linear infinite;}
.lane.done .l-name::after{content:" ✓";color:var(--emerald);}
.trace{font-family:Consolas,'Cascadia Mono',monospace;font-size:.78rem;}
.trace-row{display:flex;gap:.55rem;align-items:baseline;padding:.22rem .4rem;border-bottom:1px dashed #1B2B45;}
.trace-row:hover{background:rgba(56,189,248,.05);}
.trace-t{color:#6E82A3;min-width:52px;}
.trace-a{min-width:104px;font-weight:700;}
.badge-kind{font-size:.62rem;font-weight:800;letter-spacing:.06em;padding:.06rem .4rem;border-radius:5px;border:1px solid;min-width:78px;text-align:center;}
.paper{background:var(--paper,#F7F1E3);background:#F7F1E3;color:#232A35;border-radius:14px;padding:1.3rem 1.5rem;
  border:1px solid #D8CBA8;box-shadow:0 14px 40px rgba(0,0,0,.45), inset 0 0 60px rgba(190,160,90,.08);
  font-family:Georgia,'Times New Roman',serif;}
.paper h4{font-family:Georgia,serif;color:#1E2530;border-bottom:1px solid #D8CBA8;padding-bottom:.25rem;margin:.9rem 0 .5rem;font-size:1.02rem;}
.paper .p-head{display:flex;justify-content:space-between;align-items:baseline;border-bottom:3px double #B49B5E;padding-bottom:.5rem;}
.paper .p-title{font-size:1.35rem;font-weight:700;}
.paper .p-meta{font-size:.74rem;color:#6B6250;font-family:Consolas,monospace;}
.paper .claim{font-size:.92rem;line-height:1.55;margin:.3rem 0;}
.paper .unverified{color:#9C2B23;font-weight:700;}
.docview{font-family:Consolas,monospace;font-size:.8rem;background:#0D1930;border:1px solid var(--line);
  border-radius:12px;padding:.8rem 1rem;line-height:1.75;}
.docview mark{background:rgba(228,197,118,.28);color:var(--gold);border:1px solid rgba(228,197,118,.6);
  border-radius:4px;padding:0 .25rem;}
.docview .ln{color:#5F7396;display:inline-block;min-width:44px;}
.bubble{border-radius:12px;padding:.6rem .8rem;margin:.35rem 0;font-size:.86rem;line-height:1.5;border:1px solid;}
.bubble.analyst{background:rgba(91,140,255,.10);border-color:rgba(91,140,255,.45);}
.bubble.challenger{background:rgba(244,99,94,.09);border-color:rgba(244,99,94,.45);}
.bubble .who{font-size:.68rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;}
.gate-banner{border:1px solid var(--amber);background:linear-gradient(90deg,rgba(245,184,75,.14),rgba(245,184,75,.04));
  border-radius:12px;padding:.7rem 1rem;font-weight:700;color:var(--amber);animation:pulse 2s ease-in-out infinite;}
.footnote{color:var(--muted);font-size:.74rem;}
.stButton>button{border-radius:10px;border:1px solid var(--line);background:var(--surface2);color:var(--ink);
  font-weight:600;transition:all .15s ease;}
.stButton>button:hover{border-color:var(--cyan);color:var(--cyan);box-shadow:0 0 14px rgba(56,189,248,.25);transform:translateY(-1px);}
.stButton>button[kind="primary"], .stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,var(--blue),var(--teal));color:#06121F;border:none;font-weight:800;}
.stButton>button[kind="primary"]:hover, .stButton>button[data-testid="stBaseButton-primary"]:hover{
  color:#06121F;box-shadow:0 0 20px rgba(46,211,198,.45);}
.stDownloadButton>button{border-radius:10px;border:1px dashed var(--gold);background:transparent;color:var(--gold);font-weight:700;}
.stDownloadButton>button:hover{background:rgba(228,197,118,.1);color:var(--gold);}
[data-testid="stTabs"] button[role="tab"]{font-weight:700;letter-spacing:.03em;}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--gold);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:var(--gold);}
div[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.6rem .8rem;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;}
.stTextInput input,.stTextArea textarea,.stNumberInput input{background:#0D1930;color:var(--ink);border-color:var(--line);}
[data-baseweb="select"]>div{background:#0D1930;border-color:var(--line);}
.stRadio label, .stCheckbox label, .stToggle label{color:var(--ink);}
[data-testid="stSidebar"] .stRadio label{padding:.28rem .5rem;border-radius:8px;width:100%;}
[data-testid="stSidebar"] .stRadio label:hover{background:rgba(56,189,248,.08);}
hr{border-color:var(--line);}
*{scrollbar-width:thin;scrollbar-color:#2A4468 #0B1526;}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#0B1526;border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#2E5B8F,#1F8A80);border-radius:8px;border:2px solid #0B1526;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,var(--gold),var(--teal));}
button:focus-visible, a:focus-visible, input:focus-visible, [role="tab"]:focus-visible{
  outline:2px solid var(--gold);outline-offset:2px;}
@keyframes fadeUp{from{opacity:0;transform:translateY(8px);}to{opacity:1;transform:none;}}
@keyframes sweep{from{transform:translateX(-100%);}to{transform:translateX(100%);}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 rgba(245,184,75,0);}50%{box-shadow:0 0 22px rgba(245,184,75,.35);}}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important;}}
</style>
"""

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def money(v: float) -> str:
    return f"${v:,.0f}"


def jdump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def chip(text: str, color: str, filled: bool = False) -> str:
    if filled:
        return f"<span class='chip' style='background:{color};border-color:{color};color:#08131F'>{text}</span>"
    return f"<span class='chip' style='color:{color};border-color:{color};background:color-mix(in srgb,{color} 12%, transparent)'>{text}</span>"


def status_chip(status: str) -> str:
    return chip(STATUS_LABEL.get(status, status), STATUS_COLOR.get(status, C["muted"]))


def grade_of(p: float) -> str:
    for g, t in (("A", 0.02), ("B", 0.05), ("C", 0.10), ("D", 0.20)):
        if p < t:
            return g
    return "E"


def grade_color(g: str) -> str:
    return {"A": C["emerald"], "B": C["teal"], "C": C["amber"], "D": C["red"], "E": C["red"]}[g]


def kpi(label: str, value: str, sub: str, acc: str) -> str:
    return (f"<div class='kpi' style='--acc:{acc}'><div class='k-label'>{label}</div>"
            f"<div class='k-value'>{value}</div><div class='k-sub'>{sub}</div></div>")


def ref_doc(ref: str) -> str:
    return ref.split(":")[0]


def ref_line(ref: str) -> str:
    return ref.split(":")[1]


# ----------------------------------------------------------------------------
# SQLite persistence + hash-chained audit ledger
# ----------------------------------------------------------------------------

def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS cases(
            id TEXT PRIMARY KEY, company TEXT, sector TEXT, region TEXT,
            amount REAL, term INTEGER, purpose TEXT, years INTEGER, bureau INTEGER,
            created TEXT, status TEXT, requester TEXT, flags TEXT, docs TEXT,
            artifacts TEXT, summary TEXT, deleted INTEGER DEFAULT 0,
            queued INTEGER DEFAULT 0, featured INTEGER DEFAULT 0, stale INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS decisions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, decision TEXT,
            reason TEXT, conditions TEXT, decided_by TEXT, role TEXT, ai_rec TEXT,
            override INTEGER, ts TEXT, audit_hash TEXT,
            FOREIGN KEY(case_id) REFERENCES cases(id));
        CREATE TABLE IF NOT EXISTS audit(
            seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, case_id TEXT, actor TEXT,
            role TEXT, action TEXT, payload TEXT, prev_hash TEXT, hash TEXT);
        CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
        CREATE INDEX IF NOT EXISTS idx_audit_case ON audit(case_id);
        """)


def meta_get(k: str, default: Any = None) -> Any:
    with db() as conn:
        row = conn.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return json.loads(row["v"]) if row else default


def meta_set(k: str, v: Any) -> None:
    with db() as conn:
        conn.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                     (k, jdump(v)))


def audit_append(case_id: str, actor: str, role: str, action: str, payload: dict,
                 ts: str | None = None) -> str:
    ts = ts or now_iso()
    body = jdump(payload)
    with db() as conn:
        last = conn.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        prev = last["hash"] if last else GENESIS
        h = hashlib.sha256((prev + ts + actor + action + body).encode()).hexdigest()
        conn.execute("INSERT INTO audit(ts,case_id,actor,role,action,payload,prev_hash,hash) "
                     "VALUES(?,?,?,?,?,?,?,?)", (ts, case_id, actor, role, action, body, prev, h))
    return h


def audit_verify() -> tuple[bool, int | None, int]:
    prev = GENESIS
    with db() as conn:
        rows = conn.execute("SELECT * FROM audit ORDER BY seq ASC").fetchall()
    for r in rows:
        expect = hashlib.sha256((prev + r["ts"] + r["actor"] + r["action"] + r["payload"]).encode()).hexdigest()
        if r["prev_hash"] != prev or r["hash"] != expect:
            return False, int(r["seq"]), len(rows)
        prev = r["hash"]
    return True, None, len(rows)


def audit_tail(n: int = 12) -> list[sqlite3.Row]:
    with db() as conn:
        return conn.execute("SELECT * FROM audit ORDER BY seq DESC LIMIT ?", (n,)).fetchall()


def save_case(case: dict) -> None:
    with db() as conn:
        conn.execute("""INSERT INTO cases(id,company,sector,region,amount,term,purpose,years,bureau,
            created,status,requester,flags,docs,artifacts,summary,deleted,queued,featured,stale)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET company=excluded.company,sector=excluded.sector,
            region=excluded.region,amount=excluded.amount,term=excluded.term,purpose=excluded.purpose,
            years=excluded.years,bureau=excluded.bureau,status=excluded.status,requester=excluded.requester,
            flags=excluded.flags,docs=excluded.docs,artifacts=excluded.artifacts,summary=excluded.summary,
            deleted=excluded.deleted,queued=excluded.queued,featured=excluded.featured,stale=excluded.stale""",
            (case["id"], case["company"], case["sector"], case["region"], case["amount"], case["term"],
             case["purpose"], case["years"], case["bureau"], case["created"], case["status"],
             case["requester"], jdump(case["flags"]), jdump(case["docs"]),
             jdump(case.get("artifacts")) if case.get("artifacts") else None,
             jdump(case.get("summary")) if case.get("summary") else None,
             int(case.get("deleted", 0)), int(case.get("queued", 0)),
             int(case.get("featured", 0)), int(case.get("stale", 0))))


def load_cases(include_deleted: bool = False) -> list[dict]:
    with db() as conn:
        q = "SELECT * FROM cases" + ("" if include_deleted else " WHERE deleted=0") + " ORDER BY created DESC"
        rows = conn.execute(q).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["flags"] = json.loads(d["flags"])
        d["docs"] = json.loads(d["docs"])
        d["artifacts"] = json.loads(d["artifacts"]) if d["artifacts"] else None
        d["summary"] = json.loads(d["summary"]) if d["summary"] else None
        out.append(d)
    return out


def get_case(case_id: str) -> dict | None:
    for c in load_cases(include_deleted=True):
        if c["id"] == case_id:
            return c
    return None


def set_case_fields(case_id: str, **fields: Any) -> None:
    if not fields:
        return
    with db() as conn:
        for k, v in fields.items():
            if k in ("flags", "docs", "artifacts", "summary"):
                v = jdump(v) if v is not None else None
            conn.execute(f"UPDATE cases SET {k}=? WHERE id=?", (v, case_id))


def get_decision(case_id: str) -> dict | None:
    with db() as conn:
        r = conn.execute("SELECT * FROM decisions WHERE case_id=? ORDER BY id DESC LIMIT 1",
                         (case_id,)).fetchone()
    return dict(r) if r else None


def all_decisions() -> list[dict]:
    with db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM decisions ORDER BY id DESC").fetchall()]


# ----------------------------------------------------------------------------
# Synthetic world: cases, documents, PD training portfolio
# ----------------------------------------------------------------------------

def build_docs(rng: random.Random, fake: Faker, base: dict, flags: dict) -> dict:
    rev1 = base["revenue"]
    rev0 = round(rev1 / (1 + base["growth"]))
    cogs1, cogs0 = round(rev1 * base["cogs_pct"]), round(rev0 * base["cogs_pct"])
    opex1, opex0 = round(rev1 * base["opex_pct"]), round(rev0 * base["opex_pct"])
    ebitda1, ebitda0 = rev1 - cogs1 - opex1, rev0 - cogs0 - opex0
    interest = max(9000, round(base["ltd"] * 0.082))
    net1 = ebitda1 - interest - round(rev1 * 0.04)
    cash = round(rev1 * base["cash_pct"])
    ar = round(rev1 * 0.14)
    inv = round(rev1 * base["inv_pct"])
    ca = cash + ar + inv
    ta = ca + round(rev1 * 0.55)
    ap = round(rev1 * 0.09)
    cl = ap + round(base["ltd"] * 0.15) + round(rev1 * 0.03)
    equity = ta - cl - base["ltd"]
    deposits = round(rev1 * (0.78 if flags.get("conflict") else rng.uniform(0.96, 1.04)) / 12)
    docs: dict[str, list] = {
        "D1": [["Borrower", base["company"]], ["Sector", base["sector"]], ["Region", base["region"]],
               ["Requested amount", base["amount"]], ["Term (months)", base["term"]],
               ["Purpose", base["purpose"]], ["Years trading", base["years"]],
               ["Owner bureau score", base["bureau"]]],
        "D2": [["Fiscal year", "FY-1 (latest)"], ["Revenue", rev1], ["Cost of goods sold", cogs1],
               ["Operating expenses", opex1], ["EBITDA (derived)", ebitda1],
               ["Interest expense", interest], ["Net income (est.)", net1]],
        "D3": [["Fiscal year", "FY-2 (prior)"], ["Revenue", rev0], ["Cost of goods sold", cogs0],
               ["Operating expenses", opex0], ["EBITDA (derived)", ebitda0]],
        "D4": [["Cash & equivalents", cash], ["Accounts receivable", ar], ["Inventory", inv],
               ["Current assets", ca], ["Total assets", ta], ["Accounts payable", ap],
               ["Current liabilities", cl], ["Long-term debt", base["ltd"]],
               ["Owner equity", equity],
               ["Reconciliation A = L + E", "OK" if abs(ta - (cl + base["ltd"] + equity)) <= 1 else "MISMATCH"]],
        "D5": [["Avg monthly deposits", deposits], ["NSF events (12 mo)", base["nsf"]],
               ["Deposit trend", "stable" if base["growth"] >= 0 else "declining"]],
        "D6": [["Principal owner", fake.name()], ["Ownership %", 100],
               ["Personal guarantee", "Yes" if flags.get("guarantee") else "No"],
               ["Top customer revenue share", base["concentration"]],
               ["Multi-year contract with top customer", "Yes" if flags.get("contract") else "No"]],
        "D7": [["Appraised collateral value", base["collateral"]], ["Lien position", "First"],
               ["Collateral type", "Equipment & receivables"]],
    }
    if flags.get("conflict") and flags.get("conflict_note"):
        docs["D5"].append(["Reconciliation note", "Deposits exclude ~18% cash/check sales routed to a second account (schedule attached)."])
    for doc_id in flags.get("missing", []):
        docs.pop(doc_id, None)
    return docs


def gen_case(seed: int, idx: int, profile: str = "standard") -> dict:
    rng = random.Random(seed * 1000 + idx)
    fake = Faker("en_US")
    Faker.seed(seed * 1000 + idx)
    sector = rng.choice(SECTORS)
    region = rng.choice(REGIONS)
    revenue = rng.choice([1_400_000, 2_600_000, 4_200_000, 6_800_000, 9_500_000]) + rng.randint(-120_000, 120_000)
    base = {
        "company": fake.company().replace(",", ""),
        "sector": sector, "region": region,
        "amount": rng.choice([120_000, 250_000, 400_000, 650_000, 900_000]),
        "term": rng.choice([36, 48, 60, 72]),
        "purpose": rng.choice(["Working capital expansion", "Equipment purchase",
                               "Inventory build for new contract", "Facility refit", "Fleet expansion"]),
        "years": rng.randint(2, 18), "bureau": rng.randint(600, 790),
        "revenue": revenue, "growth": round(rng.uniform(-0.08, 0.22), 3),
        "cogs_pct": rng.uniform(0.52, 0.68), "opex_pct": rng.uniform(0.18, 0.27),
        "ltd": round(revenue * rng.uniform(0.10, 0.42)),
        "cash_pct": rng.uniform(0.05, 0.16), "inv_pct": rng.uniform(0.04, 0.16),
        "concentration": rng.randint(8, 42), "nsf": rng.choice([0, 0, 0, 1, 2, 4]),
        "collateral": 0,
    }
    flags: dict[str, Any] = {"missing": [], "conflict": False, "conflict_note": False,
                             "guarantee": rng.random() < 0.6, "contract": rng.random() < 0.35,
                             "outage": False}
    if profile == "hero":
        base.update(years=9, bureau=712, growth=0.09, concentration=34, nsf=0,
                    cogs_pct=0.58, opex_pct=0.24, cash_pct=0.13)
        base["ltd"] = round(base["revenue"] * 0.24)
        base["amount"] = 450_000
        flags.update(guarantee=True, contract=False)
    elif profile == "clean":
        base.update(years=max(5, base["years"]), bureau=max(680, base["bureau"]),
                    concentration=min(22, base["concentration"]), growth=max(0.04, base["growth"]),
                    cogs_pct=0.56, opex_pct=0.22, cash_pct=0.14, nsf=0)
        base["ltd"] = round(base["revenue"] * 0.16)
        base["amount"] = min(base["amount"], 350_000)
        flags.update(guarantee=True)
    elif profile == "missing":
        flags["missing"] = ["D5"]
    elif profile == "conflict":
        flags.update(conflict=True, conflict_note=True)
    elif profile == "distress":
        base.update(years=4, bureau=622, growth=-0.11, concentration=44, nsf=4,
                    cogs_pct=0.70, opex_pct=0.27)
        base["ltd"] = round(base["revenue"] * 0.62)
        base["amount"] = 800_000
        flags.update(guarantee=False, contract=False)
    elif profile == "ineligible":
        base["sector"] = "Crypto Speculation"
    base["collateral"] = round(base["amount"] * rng.uniform(0.9, 1.6))
    docs = build_docs(rng, fake, base, flags)
    created = (datetime.now(timezone.utc) - timedelta(days=rng.randint(1, 21),
               hours=rng.randint(0, 9))).isoformat(timespec="seconds")
    return {
        "id": f"LP-{seed % 100:02d}{idx:03d}", "company": base["company"], "sector": base["sector"],
        "region": base["region"], "amount": float(base["amount"]), "term": base["term"],
        "purpose": base["purpose"], "years": base["years"], "bureau": base["bureau"],
        "created": created, "status": "NEW", "requester": PERSONAS["Analyst"],
        "flags": flags, "docs": docs, "artifacts": None, "summary": None,
        "deleted": 0, "queued": 0, "featured": 0, "stale": 0,
    }


def dval(docs: dict, doc_id: str, label: str, default: Any = None) -> Any:
    for ln in docs.get(doc_id, []):
        if ln[0] == label:
            return ln[1]
    return default


def find_line(docs: dict, doc_id: str, label: str) -> str | None:
    for i, ln in enumerate(docs.get(doc_id, []), start=1):
        if ln[0] == label:
            return f"{doc_id}:L{i:02d}"
    return None


def gen_portfolio(seed: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dscr = np.clip(rng.normal(1.45, 0.45, n), 0.4, 3.5)
    lev = np.clip(rng.normal(3.2, 1.6, n), 0.2, 9.0)
    cur = np.clip(rng.normal(1.45, 0.5, n), 0.3, 3.5)
    growth = rng.normal(0.06, 0.14, n)
    years = np.clip(rng.gamma(3.0, 3.0, n), 1, 35)
    bureau = np.clip(rng.normal(690, 55, n), 540, 830)
    conc = np.clip(rng.beta(2, 5, n) * 60, 2, 60)
    nsf = rng.poisson(0.8, n)
    z = (-1.4 - 1.6 * (dscr - 1.25) + 0.55 * (lev - 3) - 0.7 * (cur - 1.2)
         - 2.2 * growth - 0.03 * (years - 8) - 0.012 * (bureau - 680)
         + 0.03 * (conc - 20) + 0.25 * nsf + rng.normal(0, 0.55, n))
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"dscr": dscr, "debt_ebitda": lev, "current_ratio": cur, "growth": growth,
                         "years": years, "bureau": bureau, "concentration": conc, "nsf": nsf,
                         "default": y,
                         "sector": rng.choice(SECTORS, n), "region": rng.choice(REGIONS, n)})


# ----------------------------------------------------------------------------
# PD model: gradient-boosted depth-2 stumps (pure numpy, CPU, deterministic)
# ----------------------------------------------------------------------------

FEATURES = ["dscr", "debt_ebitda", "current_ratio", "growth", "years", "bureau", "concentration", "nsf"]


def _fit_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray,
              thresholds: list, depth: int, lam: float, min_n: int,
              importance: dict) -> dict:
    G, H = float(g[idx].sum()), float(h[idx].sum())
    leaf = {"leaf": True, "w": -G / (H + lam)}
    if depth == 0 or len(idx) < 2 * min_n:
        return leaf
    best = None
    parent = G * G / (H + lam)
    for f, thrs in enumerate(thresholds):
        xf = X[idx, f]
        for t in thrs:
            m = xf <= t
            nl = int(m.sum())
            if nl < min_n or len(idx) - nl < min_n:
                continue
            gl, hl = float(g[idx][m].sum()), float(h[idx][m].sum())
            gr, hr = G - gl, H - hl
            gain = gl * gl / (hl + lam) + gr * gr / (hr + lam) - parent
            if best is None or gain > best["gain"]:
                best = {"f": f, "t": float(t), "gain": float(gain), "m": m}
    if best is None or best["gain"] <= 1e-7:
        return leaf
    importance[FEATURES[best["f"]]] = importance.get(FEATURES[best["f"]], 0.0) + best["gain"]
    return {"leaf": False, "f": best["f"], "t": best["t"],
            "l": _fit_tree(X, g, h, idx[best["m"]], thresholds, depth - 1, lam, min_n, importance),
            "r": _fit_tree(X, g, h, idx[~best["m"]], thresholds, depth - 1, lam, min_n, importance)}


def _tree_pred(node: dict, X: np.ndarray, out: np.ndarray, idx: np.ndarray) -> None:
    if node["leaf"]:
        out[idx] = node["w"]
        return
    m = X[idx, node["f"]] <= node["t"]
    _tree_pred(node["l"], X, out, idx[m])
    _tree_pred(node["r"], X, out, idx[~m])


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().values
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@st.cache_resource(show_spinner="Training gradient-boosted PD model on synthetic portfolio…")
def train_pd_model(seed: int, rounds: int, n: int) -> dict:
    t0 = time.perf_counter()
    df = gen_portfolio(seed, n)
    rng = np.random.default_rng(seed + 7)
    perm = rng.permutation(n)
    cut = int(n * 0.75)
    tr, te = perm[:cut], perm[cut:]
    X = df[FEATURES].values.astype(float)
    y = df["default"].values.astype(float)
    thresholds = [np.quantile(X[tr, f], np.linspace(0.1, 0.9, 8)).tolist() for f in range(len(FEATURES))]
    base = float(np.log(max(y[tr].mean(), 1e-6) / max(1 - y[tr].mean(), 1e-6)))
    F = np.full(n, base)
    trees, importance = [], {}
    lr, lam, min_n = 0.12, 1.0, 18
    sub_rng = random.Random(seed + 13)
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-F))
        g, h = p - y, np.maximum(p * (1 - p), 1e-6)
        idx = np.array(sorted(sub_rng.sample(list(tr), int(len(tr) * 0.85))))
        tree = _fit_tree(X, g, h, idx, thresholds, 2, lam, min_n, importance)
        upd = np.zeros(n)
        _tree_pred(tree, X, upd, np.arange(n))
        F += lr * upd
        trees.append(tree)
    scores = 1 / (1 + np.exp(-F))
    yte, ste = y[te].astype(int), scores[te]
    auc = auroc(yte, ste)
    boot = []
    brng = np.random.default_rng(seed + 29)
    for _ in range(160):
        bi = brng.integers(0, len(te), len(te))
        boot.append(auroc(yte[bi], ste[bi]))
    boot = [b for b in boot if not math.isnan(b)]
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    bins = np.linspace(0, 1, 11)
    rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (ste >= a) & (ste < b)
        if m.sum() >= 5:
            rel.append({"bin": float((a + b) / 2), "pred": float(ste[m].mean()),
                        "obs": float(yte[m].mean()), "n": int(m.sum())})
    ece = sum(abs(r["pred"] - r["obs"]) * r["n"] for r in rel) / max(len(te), 1)
    order = np.argsort(-ste)
    tpr, fpr = [0.0], [0.0]
    P, N = max(int(yte.sum()), 1), max(int(len(yte) - yte.sum()), 1)
    tp = fp = 0
    for i in order:
        tp += int(yte[i] == 1)
        fp += int(yte[i] == 0)
        tpr.append(tp / P)
        fpr.append(fp / N)
    slices = []
    for col in ("sector", "region"):
        for val in sorted(df[col].unique()):
            m = (df[col].values[te] == val)
            if m.sum() >= 20 and 0 < yte[m].sum() < m.sum():
                slices.append({"group": f"{col}:{val}", "n": int(m.sum()),
                               "auroc": auroc(yte[m], ste[m]),
                               "approval_rate": float((ste[m] < 0.10).mean())})
    imp_total = sum(importance.values()) or 1.0
    return {
        "trees": trees, "base": base, "lr": lr, "features": FEATURES,
        "version": f"gbm-stumps-r{rounds}-s{seed}", "train_seconds": time.perf_counter() - t0,
        "auroc": auc, "auroc_ci": ci, "brier": float(np.mean((ste - yte) ** 2)), "ece": float(ece),
        "reliability": rel, "roc": {"tpr": tpr, "fpr": fpr},
        "importance": {k: v / imp_total for k, v in importance.items()},
        "holdout_scores": ste.tolist(), "holdout_y": yte.tolist(),
        "slices": slices, "n_train": len(tr), "n_test": len(te), "seed": seed, "rounds": rounds,
    }


def model_predict(model: dict, feat: dict) -> float:
    x = np.array([[float(feat[f]) for f in model["features"]]])
    F = np.full(1, model["base"])
    for tree in model["trees"]:
        upd = np.zeros(1)
        _tree_pred(tree, x, upd, np.arange(1))
        F += model["lr"] * upd
    return float(1 / (1 + np.exp(-F[0])))


def scorecard_predict(feat: dict) -> float:
    """Deterministic fallback scorecard (documented weights) used when the model is 'offline'."""
    z = (-1.5 - 1.5 * (feat["dscr"] - 1.25) + 0.5 * (feat["debt_ebitda"] - 3)
         - 0.6 * (feat["current_ratio"] - 1.2) - 2.0 * feat["growth"]
         - 0.025 * (feat["years"] - 8) - 0.011 * (feat["bureau"] - 680)
         + 0.028 * (feat["concentration"] - 20) + 0.22 * feat["nsf"])
    return float(1 / (1 + np.exp(-z)))


# ----------------------------------------------------------------------------
# Pure underwriting pipeline (each stage is a pure function of the case snapshot)
# ----------------------------------------------------------------------------

def compute_intake(case: dict) -> dict:
    docs, flags = case["docs"], case["flags"]
    present = [d for d in REQUIRED_DOCS if d in docs]
    missing = [d for d in REQUIRED_DOCS if d not in docs]
    chases = []
    for d in missing:
        chases.append({
            "doc": d, "title": DOC_TITLES[d],
            "email": (f"Subject: Action needed — {DOC_TITLES[d]} for application {case['id']}\n\n"
                      f"Dear {dval(docs, 'D6', 'Principal owner', 'owner') if 'D6' in docs else 'applicant'},\n\n"
                      f"To continue underwriting {case['company']}'s request for {money(case['amount'])}, "
                      f"we still need your {DOC_TITLES[d].lower()}. Please upload it via the secure portal "
                      f"within 5 business days; your file is paused until it arrives.\n\n"
                      f"— LoanPilot Intake Desk (drafted by agent, human-sendable)"),
        })
    conf = 0.97 if not missing else 0.90
    return {"present": present, "missing": missing, "chases": chases, "confidence": conf,
            "checklist_ref": find_line({"POL": POLICY_LINES}, "POL", "§8.1") or "POL:L11"}


def compute_spread(case: dict) -> dict:
    docs = case["docs"]
    rev1 = dval(docs, "D2", "Revenue", 0)
    rev0 = dval(docs, "D3", "Revenue", 0)
    ebitda1 = dval(docs, "D2", "EBITDA (derived)", 0)
    interest = dval(docs, "D2", "Interest expense", 1)
    ltd = dval(docs, "D4", "Long-term debt", 0)
    ca = dval(docs, "D4", "Current assets", 0)
    cl = max(dval(docs, "D4", "Current liabilities", 1), 1)
    cash = dval(docs, "D4", "Cash & equivalents", 0)
    ar = dval(docs, "D4", "Accounts receivable", 0)
    debt_service = interest + 0.15 * ltd
    ratios = {
        "DSCR": round(ebitda1 / max(debt_service, 1), 2),
        "Debt / EBITDA": round(ltd / max(ebitda1, 1), 2),
        "Current ratio": round(ca / cl, 2),
        "Quick ratio": round((cash + ar) / cl, 2),
        "Revenue growth": round((rev1 / max(rev0, 1) - 1) * 100, 1),
        "Cash months": round(cash / max((dval(docs, "D2", "Operating expenses", 1)) / 12, 1), 1),
    }
    deposits = dval(docs, "D5", "Avg monthly deposits")
    dep_var = None
    if deposits is not None and rev1:
        dep_var = round((deposits * 12 / rev1 - 1) * 100, 1)
    return {
        "revenue_fy1": rev1, "revenue_fy2": rev0, "ebitda_fy1": ebitda1,
        "ebitda_fy2": dval(docs, "D3", "EBITDA (derived)", 0),
        "debt_service": round(debt_service), "ratios": ratios, "deposit_variance_pct": dep_var,
        "reconciliation": dval(docs, "D4", "Reconciliation A = L + E", "MISSING"),
        "refs": {k: find_line(docs, d, l) for k, d, l in [
            ("revenue", "D2", "Revenue"), ("ebitda", "D2", "EBITDA (derived)"),
            ("interest", "D2", "Interest expense"), ("ltd", "D4", "Long-term debt"),
            ("ca", "D4", "Current assets"), ("cl", "D4", "Current liabilities"),
            ("deposits", "D5", "Avg monthly deposits"), ("prior_revenue", "D3", "Revenue"),
            ("cash", "D4", "Cash & equivalents")]},
        "confidence": 0.95 if deposits is not None else 0.82,
    }


def rag_lookup(query: str, k: int = 2) -> list[dict]:
    """Lexical TF-IDF-style retrieval over the policy document (offline, deterministic)."""
    q = set(query.lower().replace("§", " ").split())
    scored = []
    for i, (sec, text) in enumerate(POLICY_LINES, start=1):
        tokens = set((sec + " " + text).lower().replace("§", " ").split())
        overlap = len(q & tokens)
        score = overlap / math.sqrt(max(len(tokens), 1))
        scored.append({"ref": f"POL:L{i:02d}", "section": sec, "score": round(score, 3), "text": text})
    scored.sort(key=lambda r: -r["score"])
    return scored[:k]


def compute_policy(case: dict, spread: dict, intake: dict) -> dict:
    docs, r = case["docs"], spread["ratios"]
    checks = []

    def add(rid: str, name: str, ok: str, detail: str, pol_ref: str, ev: list[str], hard: bool = False):
        checks.append({"id": rid, "rule": name, "result": ok, "detail": detail,
                       "policy_ref": pol_ref, "evidence": [e for e in ev if e], "hard": hard})

    d = r["DSCR"]
    add("P1", "DSCR ≥ 1.25x", "PASS" if d >= 1.25 else ("FAIL" if d < 1.0 else "REFER"),
        f"DSCR {d:.2f}x vs floor 1.25x", "POL:L02",
        [spread["refs"]["ebitda"], spread["refs"]["interest"], spread["refs"]["ltd"]], hard=d < 1.0)
    lev = r["Debt / EBITDA"]
    add("P2", "Debt/EBITDA ≤ 4.0x", "PASS" if lev <= 4.0 else ("FAIL" if lev > 6.0 else "REFER"),
        f"Leverage {lev:.2f}x vs cap 4.0x", "POL:L03",
        [spread["refs"]["ltd"], spread["refs"]["ebitda"]], hard=lev > 6.0)
    cur = r["Current ratio"]
    add("P3", "Current ratio ≥ 1.10x", "PASS" if cur >= 1.10 else "REFER",
        f"Current ratio {cur:.2f}x", "POL:L04", [spread["refs"]["ca"], spread["refs"]["cl"]])
    conc = dval(docs, "D6", "Top customer revenue share", 0)
    contract = dval(docs, "D6", "Multi-year contract with top customer", "No") == "Yes"
    add("P4", "Concentration ≤ 30%", "PASS" if conc <= 30 or contract else "REFER",
        f"Top customer {conc}% of revenue" + (" (multi-year contract on file)" if contract else ""),
        "POL:L05", [find_line(docs, "D6", "Top customer revenue share"),
                    find_line(docs, "D6", "Multi-year contract with top customer")])
    add("P5", "≥ 3 years trading", "PASS" if case["years"] >= 3 else "FAIL",
        f"{case['years']} years trading", "POL:L06", [find_line(docs, "D1", "Years trading")],
        hard=case["years"] < 3)
    add("P6", "Owner bureau ≥ 640", "PASS" if case["bureau"] >= 640 else "REFER",
        f"Bureau {case['bureau']}", "POL:L07", [find_line(docs, "D1", "Owner bureau score")])
    add("P7", "Eligible sector", "FAIL" if case["sector"] in INELIGIBLE_SECTORS else "PASS",
        f"Sector: {case['sector']}", "POL:L08", [find_line(docs, "D1", "Sector")],
        hard=case["sector"] in INELIGIBLE_SECTORS)
    collateral = dval(docs, "D7", "Appraised collateral value")
    if collateral:
        ltv = round(case["amount"] / max(collateral, 1) * 100, 1)
        add("P8", "Secured LTV ≤ 85%", "PASS" if ltv <= 85 else "REFER",
            f"LTV {ltv:.1f}% on {money(collateral)} appraisal", "POL:L09",
            [find_line(docs, "D7", "Appraised collateral value"), find_line(docs, "D1", "Requested amount")])
    else:
        add("P8", "Unsecured cap $250k", "PASS" if case["amount"] <= 250_000 else "REFER",
            f"Unsecured request {money(case['amount'])}", "POL:L09", [find_line(docs, "D1", "Requested amount")])
    if spread["deposit_variance_pct"] is None:
        add("P9", "Deposits reconcile ±15%", "REFER", "Bank statements missing — cannot verify",
            "POL:L10", [])
    else:
        v = spread["deposit_variance_pct"]
        note = find_line(docs, "D5", "Reconciliation note")
        ok = "PASS" if abs(v) <= 15 else ("REFER" if note else "FAIL")
        add("P9", "Deposits reconcile ±15%", ok,
            f"Deposit-implied revenue variance {v:+.1f}%" + (" (reconciliation note on file)" if note and abs(v) > 15 else ""),
            "POL:L10", [spread["refs"]["deposits"], spread["refs"]["revenue"], note])
    add("P10", "Required documents present", "PASS" if not intake["missing"] else "REFER",
        ("Complete file" if not intake["missing"]
         else "Missing: " + ", ".join(DOC_TITLES[d] for d in intake["missing"])),
        "POL:L11", [intake["checklist_ref"]])
    return {"checks": checks,
            "hard_fail": any(c["result"] == "FAIL" and c["hard"] for c in checks),
            "soft_flags": [c for c in checks if c["result"] in ("REFER", "FAIL") and not (c["result"] == "FAIL" and c["hard"])],
            "confidence": 0.96}


def case_features(case: dict, spread: dict) -> dict:
    docs = case["docs"]
    return {
        "dscr": spread["ratios"]["DSCR"], "debt_ebitda": spread["ratios"]["Debt / EBITDA"],
        "current_ratio": spread["ratios"]["Current ratio"],
        "growth": spread["ratios"]["Revenue growth"] / 100.0,
        "years": case["years"], "bureau": case["bureau"],
        "concentration": dval(docs, "D6", "Top customer revenue share", 20),
        "nsf": dval(docs, "D5", "NSF events (12 mo)", 1),
    }


def compute_risk(case: dict, spread: dict, model: dict, outage: bool) -> dict:
    feat = case_features(case, spread)
    if outage:
        p = scorecard_predict(feat)
        version, conf = "scorecard-v1 (fallback)", 0.74
        notes = ["Model unavailable — deterministic scorecard fallback engaged (documented weights)."]
    else:
        p = model_predict(model, feat)
        version, conf = model["version"], 0.88
        notes = [f"Gradient-boosted PD model trained on {model['n_train']} synthetic records; "
                 f"holdout AUROC {model['auroc']:.3f}."]
    sector_note = (f"{case['sector']} desk outlook: "
                   + ("elevated cyclicality — stress revenue −15% in downside."
                      if SECTOR_RISK.get(case["sector"], 3) in (5, 6)
                      else "stable demand profile in current cycle."))
    notes.append(sector_note)
    if spread["ratios"]["Revenue growth"] < 0:
        notes.append("Revenue contracted year-over-year — earnings trend is negative.")
    return {"pd": round(p, 4), "grade": grade_of(p), "version": version,
            "confidence": conf, "notes": notes, "features": feat, "outage": outage,
            "ref": spread["refs"]["ebitda"]}


def compute_debate(case: dict, spread: dict, risk: dict, policy: dict, intake: dict) -> dict:
    docs, r = case["docs"], spread["ratios"]
    pool = []
    conc = dval(docs, "D6", "Top customer revenue share", 0)
    contract = dval(docs, "D6", "Multi-year contract with top customer", "No") == "Yes"
    if conc > 30:
        pool.append((3, {
            "challenge": f"Customer concentration is {conc}% — above the 30% policy ceiling. Losing one buyer could erase debt service capacity.",
            "ch_ref": find_line(docs, "D6", "Top customer revenue share"),
            "response": ("An executed multi-year contract with the top customer is on file, which policy §3.1 accepts as a mitigant."
                         if contract else
                         f"No multi-year contract on file. Mitigant: cash reserves cover {r['Cash months']:.1f} months of opex, buying time to diversify — but the exposure stands."),
            "rp_refs": [find_line(docs, "D6", "Multi-year contract with top customer"), spread["refs"]["cash"]],
            "verdict": "MITIGATED" if contract else "SUSTAINED",
            "condition": None if contract else "Borrower to deliver a customer-diversification plan within 12 months; quarterly concentration reporting.",
        }))
    if r["DSCR"] < 1.40:
        pool.append((2, {
            "challenge": f"DSCR headroom is thin at {r['DSCR']:.2f}x. A 10% EBITDA slip pushes coverage toward the 1.25x floor.",
            "ch_ref": spread["refs"]["ebitda"],
            "response": (f"Personal guarantee is on file and cash covers {r['Cash months']:.1f} months of operating expenses; "
                         f"a quarterly DSCR ≥ 1.25x covenant would catch deterioration early."
                         if dval(docs, "D6", "Personal guarantee", "No") == "Yes" else
                         f"No personal guarantee on file and cash covers only {r['Cash months']:.1f} months. The thin headroom is unmitigated."),
            "rp_refs": [find_line(docs, "D6", "Personal guarantee"), spread["refs"]["cash"]],
            "verdict": "MITIGATED" if dval(docs, "D6", "Personal guarantee", "No") == "Yes" else "SUSTAINED",
            "condition": "Quarterly DSCR ≥ 1.25x covenant with 30-day cure period.",
        }))
    if intake["missing"]:
        pool.append((4, {
            "challenge": "The file is incomplete — " + ", ".join(DOC_TITLES[d] for d in intake["missing"]) +
                         " missing. We cannot verify deposits or liquidity without them.",
            "ch_ref": "POL:L11",
            "response": "Agreed. Intake has drafted chase requests; underwriting should pause at an information gate until the documents arrive.",
            "rp_refs": [], "verdict": "SUSTAINED",
            "condition": "Obtain missing documents before any approval.",
        }))
    if spread["deposit_variance_pct"] is not None and abs(spread["deposit_variance_pct"]) > 15:
        note = find_line(docs, "D5", "Reconciliation note")
        pool.append((4, {
            "challenge": f"Bank deposits imply revenue {spread['deposit_variance_pct']:+.1f}% versus the income statement — a material discrepancy that could indicate overstated sales.",
            "ch_ref": spread["refs"]["deposits"],
            "response": ("The bank summary carries a reconciliation note: ~18% of sales settle in cash/check to a second account. Variance is explained but requires the second-account schedule to close."
                         if note else "No reconciliation evidence on file. The discrepancy stands unresolved."),
            "rp_refs": [note], "verdict": "MITIGATED" if note else "SUSTAINED",
            "condition": "Obtain second-account statements and reconcile to the penny before funding.",
        }))
    if r["Revenue growth"] < 0:
        pool.append((2, {
            "challenge": f"Revenue fell {abs(r['Revenue growth']):.1f}% year-over-year. Growth-dependent repayment capacity is questionable.",
            "ch_ref": spread["refs"]["prior_revenue"],
            "response": f"Leverage at {r['Debt / EBITDA']:.2f}x still leaves capacity, but the trend argues for conditions rather than a clean approval.",
            "rp_refs": [spread["refs"]["ltd"]], "verdict": "SUSTAINED",
            "condition": "Monthly management accounts until two consecutive quarters of flat-or-growing revenue.",
        }))
    if not pool:
        pool.append((1, {
            "challenge": "Even a clean file can hide seasonality. Are deposits stable through the year?",
            "ch_ref": spread["refs"]["deposits"],
            "response": "Bank summary shows a stable deposit trend with " + str(dval(docs, "D5", "NSF events (12 mo)", 0)) + " NSF events; seasonality risk is low.",
            "rp_refs": [find_line(docs, "D5", "Deposit trend"), find_line(docs, "D5", "NSF events (12 mo)")],
            "verdict": "OVERRULED", "condition": None,
        }))
    pool.sort(key=lambda x: -x[0])
    rounds = []
    conf = risk["confidence"]
    for i, (_, item) in enumerate(pool[:3], start=1):
        v = item["verdict"]
        conf += {"SUSTAINED": -0.06, "MITIGATED": -0.015, "OVERRULED": 0.0}[v]
        rounds.append({"round": i, **item})
    return {"rounds": rounds, "start_conf": round(risk["confidence"], 3),
            "end_conf": round(max(0.35, min(0.97, conf)), 3),
            "sustained": sum(1 for x in rounds if x["verdict"] == "SUSTAINED")}


def compute_verifier(case: dict, art: dict) -> dict:
    spread, intake, policy = art["spread"], art["intake"], art["policy"]
    docs = case["docs"]
    checks = []
    ebitda_re = (dval(docs, "D2", "Revenue", 0) - dval(docs, "D2", "Cost of goods sold", 0)
                 - dval(docs, "D2", "Operating expenses", 0))
    checks.append({"name": "Independent EBITDA recomputation",
                   "ok": ebitda_re == spread["ebitda_fy1"],
                   "detail": f"Recomputed {money(ebitda_re)} vs spread {money(spread['ebitda_fy1'])}"})
    checks.append({"name": "Balance sheet reconciliation", "ok": spread["reconciliation"] == "OK",
                   "detail": f"A = L + E check: {spread['reconciliation']}"})
    seeded = len(intake["missing"]) + (1 if case["flags"].get("conflict") else 0) + (1 if art["risk"]["outage"] else 0)
    caught = len(intake["missing"])
    conflict_detected = spread["deposit_variance_pct"] is not None and abs(spread["deposit_variance_pct"]) > 15
    if case["flags"].get("conflict") and conflict_detected:
        caught += 1
    if art["risk"]["outage"]:
        caught += 1
    sendback = conflict_detected and not find_line(docs, "D5", "Reconciliation note")
    checks.append({"name": "Deposit vs revenue cross-check", "ok": not conflict_detected or bool(find_line(docs, "D5", "Reconciliation note")),
                   "detail": ("Variance within tolerance" if not conflict_detected else
                              f"Variance {spread['deposit_variance_pct']:+.1f}% flagged")})
    checks.append({"name": "Policy citations resolve", "ok": all(c["policy_ref"].startswith("POL:") for c in policy["checks"]),
                   "detail": f"{len(policy['checks'])} rules, each bound to a policy line"})
    return {"checks": checks, "seeded_errors": seeded, "caught": caught,
            "sendback": sendback, "confidence": 0.93}


def compute_memo(case: dict, art: dict, threshold: float) -> dict:
    spread, risk, policy, debate, intake = (art["spread"], art["risk"], art["policy"],
                                            art["debate"], art["intake"])
    r = spread["ratios"]
    docs = case["docs"]
    refs = spread["refs"]
    unresolved_conflict = art["verifier"]["sendback"]

    def claim(text: str, ev: list[str]) -> dict:
        return {"text": text, "refs": [e for e in ev if e], "unverified": not any(ev)}

    sections = [
        {"title": "1 · Request", "claims": [
            claim(f"{case['company']} ({case['sector']}, {case['region']}) requests {money(case['amount'])} "
                  f"over {case['term']} months for {case['purpose'].lower()}.",
                  [find_line(docs, "D1", "Requested amount"), find_line(docs, "D1", "Term (months)"),
                   find_line(docs, "D1", "Purpose")]),
            claim(f"The business reports {case['years']} years of continuous trading; principal owner bureau score {case['bureau']}.",
                  [find_line(docs, "D1", "Years trading"), find_line(docs, "D1", "Owner bureau score")]),
        ]},
        {"title": "2 · Financial analysis", "claims": [
            claim(f"Latest-year revenue of {money(spread['revenue_fy1'])} versus {money(spread['revenue_fy2'])} prior year "
                  f"({r['Revenue growth']:+.1f}%); EBITDA {money(spread['ebitda_fy1'])}.",
                  [refs["revenue"], refs["prior_revenue"], refs["ebitda"]]),
            claim(f"Debt service coverage is {r['DSCR']:.2f}x on annual service of {money(spread['debt_service'])}; "
                  f"leverage {r['Debt / EBITDA']:.2f}x EBITDA.",
                  [refs["ebitda"], refs["interest"], refs["ltd"]]),
            claim(f"Liquidity: current ratio {r['Current ratio']:.2f}x, quick ratio {r['Quick ratio']:.2f}x; "
                  f"cash covers {r['Cash months']:.1f} months of operating expenses.",
                  [refs["ca"], refs["cl"], refs["cash"]]),
        ]},
        {"title": "3 · Policy & compliance", "claims": []},
        {"title": "4 · Risk opinion & challenge log", "claims": [
            claim(f"Model {risk['version']} estimates 12-month probability of default at {risk['pd']*100:.2f}% "
                  f"(internal grade {risk['grade']}).", [risk["ref"]]),
        ]},
        {"title": "5 · Recommendation & conditions", "claims": []},
    ]
    for c in policy["checks"]:
        if c["result"] != "PASS":
            sections[2]["claims"].append(claim(
                f"{c['id']} {c['rule']}: {c['result']} — {c['detail']} (policy {c['policy_ref'].replace('POL:L', 'line ')}).",
                [c["policy_ref"]] + c["evidence"]))
    if not sections[2]["claims"]:
        sections[2]["claims"].append(claim("All ten policy rules pass without referral.", ["POL:L02", "POL:L11"]))
    if unresolved_conflict:
        sections[1]["claims"].append(claim(
            f"UNVERIFIED: bank deposits diverge {spread['deposit_variance_pct']:+.1f}% from stated revenue with no reconciliation on file; revenue assertion cannot be substantiated.",
            []))
    for rd in debate["rounds"]:
        tag = {"SUSTAINED": "sustained", "MITIGATED": "mitigated", "OVERRULED": "overruled"}[rd["verdict"]]
        sections[3]["claims"].append(claim(
            f"Challenge {rd['round']} ({tag}): {rd['challenge']} — Response: {rd['response']}",
            [rd["ch_ref"]] + rd["rp_refs"]))

    hard_fail = policy["hard_fail"]
    conditions = [rd["condition"] for rd in debate["rounds"] if rd["condition"]]
    if hard_fail:
        rec = "DECLINE"
    elif intake["missing"] or unresolved_conflict:
        rec = "REQUEST_INFORMATION"
    elif risk["pd"] > threshold or debate["sustained"] > 0 or policy["soft_flags"]:
        rec = "APPROVE_WITH_CONDITIONS"
    else:
        rec = "APPROVE"
    if rec == "APPROVE_WITH_CONDITIONS":
        if risk["pd"] > threshold:
            conditions.append(f"PD {risk['pd']*100:.2f}% exceeds desk threshold {threshold*100:.1f}% — senior credit officer countersign required.")
        if dval(docs, "D6", "Personal guarantee", "No") != "Yes":
            conditions.append("Obtain unlimited personal guarantee from the principal owner.")
    conditions = list(dict.fromkeys(conditions))
    conf = debate["end_conf"]
    if intake["missing"]:
        conf -= 0.08
    if unresolved_conflict:
        conf -= 0.10
    conf = round(max(0.35, min(0.97, conf)), 3)
    sections[4]["claims"].append(claim(
        f"Swarm recommendation: {REC_LABEL[rec]} at {conf*100:.0f}% aggregate confidence. "
        + ("Conditions: " + "; ".join(conditions) if conditions and rec == "APPROVE_WITH_CONDITIONS" else
           "No conditions proposed." if rec == "APPROVE" else
           "Human decision required before any customer communication."), ["POL:L12"]))
    all_claims = [c for s in sections for c in s["claims"]]
    unsupported = sum(1 for c in all_claims if c["unverified"])
    return {"sections": sections, "recommendation": rec, "conditions": conditions,
            "confidence": conf, "claims_total": len(all_claims), "unsupported": unsupported}


def run_pipeline(case: dict, model: dict, threshold: float) -> dict:
    """Synchronous full pipeline (used for seeding history and live finalize)."""
    art: dict[str, Any] = {}
    art["intake"] = compute_intake(case)
    art["spread"] = compute_spread(case)
    art["policy"] = compute_policy(case, art["spread"], art["intake"])
    art["risk"] = compute_risk(case, art["spread"], model, case["flags"].get("outage", False))
    art["debate"] = compute_debate(case, art["spread"], art["risk"], art["policy"], art["intake"])
    art["verifier"] = compute_verifier(case, art)
    art["memo"] = compute_memo(case, art, threshold)
    return art


def manual_baseline_hours(case: dict) -> float:
    nflags = len(case["flags"].get("missing", [])) + int(case["flags"].get("conflict", False))
    return round(MANUAL_BASE_HOURS + MANUAL_HOURS_PER_DOC * len(case["docs"])
                 + MANUAL_HOURS_PER_FLAG * nflags + (1.5 if case["amount"] > 500_000 else 0), 1)


# ----------------------------------------------------------------------------
# Live run engine (virtual clock, schedule, injections) — Streamlit-safe
# ----------------------------------------------------------------------------

def build_schedule(case: dict) -> list[dict]:
    ev: list[dict] = []

    def add(t: float, agent: str, kind: str, text: str, stage: str | None = None):
        ev.append({"t": round(t, 2), "agent": agent, "kind": kind, "text": text, "stage": stage})

    add(0.2, "Supervisor", "PLAN", f"Goal: underwrite {case['id']} · {case['company']} · {money(case['amount'])}. Budget: 60s virtual, 8 stages, escalate on contradiction.")
    add(1.0, "Supervisor", "MESSAGE", "Dispatching Intake → Spreader → Policy → Risk → Debate → Verifier → Memo. Human gate is mandatory.")
    add(2.0, "Intake", "TOOL_CALL", "list_documents(case) — enumerate uploaded file")
    add(3.2, "Intake", "TOOL_RESULT", "Document inventory returned; matching against policy §8.1 checklist")
    add(4.5, "Intake", "STAGE", "Checklist evaluated; chase drafts prepared for any gaps", stage="intake")
    add(6.0, "Intake", "MESSAGE", "Handoff to Spreader with document index")
    add(7.5, "Spreader", "TOOL_CALL", "extract_lines(D2, D3, D4) — pull income & balance lines")
    add(9.5, "Spreader", "TOOL_CALL", "compute_ratios() — DSCR, leverage, liquidity, growth")
    add(11.5, "Spreader", "TOOL_CALL", "reconcile_balance_sheet() — assets vs liabilities + equity")
    add(13.0, "Spreader", "STAGE", "Spread complete; ratio pack bound to source lines", stage="spread")
    add(14.5, "Policy Checker", "RAG", "retrieve_policy(top-k) — lexical retrieval over credit policy")
    add(16.5, "Policy Checker", "TOOL_CALL", "rule_engine.evaluate(10 rules) with citation binding")
    add(18.5, "Policy Checker", "STAGE", "All rules evaluated; each result cites a policy line", stage="policy")
    add(20.5, "Risk Analyst", "TOOL_CALL", "pd_model.score(features) — gradient-boosted ensemble")
    add(23.0, "Risk Analyst", "STAGE", "PD scored; sector outlook attached", stage="risk")
    add(25.0, "Challenger", "MESSAGE", "Devil's-advocate pass engaged: challenging the Analyst's position")
    add(26.5, "Challenger", "CHALLENGE", "Challenge 1 issued", stage="debate1")
    add(29.0, "Risk Analyst", "RESPONSE", "Analyst responds with evidence")
    add(30.5, "Verifier", "VERDICT", "Round 1 adjudicated")
    add(32.0, "Challenger", "CHALLENGE", "Challenge 2 issued", stage="debate2")
    add(34.5, "Risk Analyst", "RESPONSE", "Analyst responds with evidence")
    add(36.0, "Verifier", "VERDICT", "Round 2 adjudicated")
    add(37.5, "Challenger", "CHALLENGE", "Challenge 3 issued", stage="debate3")
    add(39.5, "Risk Analyst", "RESPONSE", "Analyst responds with evidence")
    add(41.0, "Verifier", "VERDICT", "Round 3 adjudicated; debate confidence locked", stage="debate")
    add(43.0, "Verifier", "TOOL_CALL", "independent_recheck() — recompute EBITDA, deposits, citations")
    add(45.5, "Verifier", "STAGE", "Verification pass complete", stage="verifier")
    add(48.0, "Memo Writer", "TOOL_CALL", "draft_claims() — every assertion bound to evidence spans")
    add(51.0, "Memo Writer", "STAGE", "Credit memo drafted with challenge/response log", stage="memo")
    add(53.0, "Archivist", "AUDIT", "Writing hash-chained audit records for all stages")
    add(55.0, "Supervisor", "GATE", "Run complete — routed to human approval inbox. AI proposes; humans decide.", stage="gate")
    return ev


def engine() -> dict:
    if "engine" not in st.session_state:
        st.session_state.engine = {"run": None, "next_auto_at": None}
    return st.session_state.engine


def engine_start(case_id: str, actor: str, role: str) -> None:
    case = get_case(case_id)
    if case is None:
        return
    eng = engine()
    if eng["run"] and not eng["run"]["done"]:
        engine_abort("superseded by new run")
    snapshot = json.loads(jdump(case))
    snapshot["flags"]["outage"] = bool(st.session_state.get("model_outage", False))
    eng["run"] = {
        "case_id": case_id, "case": snapshot, "schedule": build_schedule(snapshot),
        "idx": 0, "vt": 0.0, "last_wall": time.perf_counter(), "wall_start": time.perf_counter(),
        "trace": [], "artifacts": {}, "agent_state": {a: "idle" for a in AGENTS + SYS_AGENTS + ["Challenger"]},
        "agent_note": {a: "waiting" for a in AGENTS + SYS_AGENTS + ["Challenger"]},
        "done": False, "persisted": False, "aborted": False, "requester": actor,
        "debate_rounds": [], "speed_note": "",
    }
    eng["next_auto_at"] = None
    set_case_fields(case_id, status="RUNNING", requester=actor, stale=0)
    audit_append(case_id, actor, role, "run_started",
                 {"engine": "virtual-clock state machine", "budget_s": 60,
                  "model_outage": snapshot["flags"]["outage"], "seed": meta_get("seed", 42)})


def engine_abort(reason: str) -> None:
    eng = engine()
    run = eng["run"]
    if run and not run["done"]:
        run["aborted"] = True
        run["done"] = True
        set_case_fields(run["case_id"], status="NEW")
        audit_append(run["case_id"], run["requester"], "System", "run_aborted", {"reason": reason})
    eng["run"] = None


def _apply_event(run: dict, ev: dict) -> None:
    run["trace"].append(ev)
    agent = ev["agent"]
    if agent in run["agent_state"] and ev["kind"] not in ("VERDICT",):
        run["agent_state"][agent] = "active"
        run["agent_note"][agent] = ev["text"][:64]
    stage = ev.get("stage")
    if not stage:
        return
    case, art = run["case"], run["artifacts"]
    model = get_model()
    threshold = float(meta_get("pd_threshold", 0.10))
    if stage == "intake":
        art["intake"] = compute_intake(case)
        run["agent_state"]["Intake"] = "done"
        miss = art["intake"]["missing"]
        run["trace"].append({"t": ev["t"], "agent": "Intake", "kind": "WARN" if miss else "CHECK",
                             "text": ("Missing: " + ", ".join(DOC_TITLES[d] for d in miss) + " — chase drafts ready")
                             if miss else "Checklist complete — all required documents present"})
        for ch in art["intake"]["chases"]:
            run["trace"].append({"t": ev["t"], "agent": "Intake", "kind": "TOOL_CALL",
                                 "text": f"draft_chase_email({ch['doc']}) — {ch['title']}"})
    elif stage == "spread":
        art["spread"] = compute_spread(case)
        run["agent_state"]["Spreader"] = "done"
        r = art["spread"]["ratios"]
        run["trace"].append({"t": ev["t"], "agent": "Spreader", "kind": "TOOL_RESULT",
                             "text": f"DSCR {r['DSCR']:.2f}x · Lev {r['Debt / EBITDA']:.2f}x · Cur {r['Current ratio']:.2f}x · Growth {r['Revenue growth']:+.1f}%"})
    elif stage == "policy":
        art["policy"] = compute_policy(case, art["spread"], art["intake"])
        run["agent_state"]["Policy Checker"] = "done"
        for c in art["policy"]["checks"]:
            if c["result"] != "PASS":
                run["trace"].append({"t": ev["t"], "agent": "Policy Checker", "kind": "WARN",
                                     "text": f"{c['id']} {c['result']} — {c['detail']} [{c['policy_ref']}]"})
    elif stage == "risk":
        art["risk"] = compute_risk(case, art["spread"], model, case["flags"].get("outage", False))
        run["agent_state"]["Risk Analyst"] = "done"
        if art["risk"]["outage"]:
            run["trace"].append({"t": ev["t"], "agent": "Risk Analyst", "kind": "FALLBACK",
                                 "text": "pd_model unavailable → deterministic scorecard-v1 fallback; confidence penalised"})
        run["trace"].append({"t": ev["t"], "agent": "Risk Analyst", "kind": "TOOL_RESULT",
                             "text": f"PD {art['risk']['pd']*100:.2f}% · grade {art['risk']['grade']} · {art['risk']['version']}"})
    elif stage.startswith("debate"):
        if "debate_full" not in art:
            art["debate_full"] = compute_debate(case, art["spread"], art["risk"], art["policy"], art["intake"])
        n = int(stage[-1]) - 1
        rounds = art["debate_full"]["rounds"]
        if n < len(rounds):
            rd = rounds[n]
            run["debate_rounds"].append(rd)
            if ev["kind"] == "CHALLENGE":
                run["trace"][-1]["text"] = rd["challenge"]
            run["agent_state"]["Challenger"] = "active"
            run["agent_note"]["Challenger"] = f"Round {n+1}: {rd['verdict']}"
        if stage == "debate3":
            pass
    elif stage == "debate":
        art["debate"] = art.get("debate_full") or compute_debate(case, art["spread"], art["risk"], art["policy"], art["intake"])
        run["agent_state"]["Challenger"] = "done"
        run["trace"].append({"t": ev["t"], "agent": "Verifier", "kind": "CHECK",
                             "text": f"Debate closed: {art['debate']['sustained']} sustained · confidence {art['debate']['start_conf']:.2f} → {art['debate']['end_conf']:.2f}"})
    elif stage == "verifier":
        art["verifier"] = compute_verifier(case, art)
        run["agent_state"]["Verifier"] = "done"
        if art["verifier"]["sendback"]:
            run["trace"].append({"t": ev["t"], "agent": "Verifier", "kind": "SENDBACK",
                                 "text": "REJECTED spread: deposit variance unexplained — returned to Spreader; memo will label revenue UNVERIFIED"})
            run["trace"].append({"t": ev["t"] + 0.1, "agent": "Spreader", "kind": "RESPONSE",
                                 "text": "Acknowledged send-back; no reconciliation evidence exists — flag carried into memo"})
        for ck in art["verifier"]["checks"]:
            run["trace"].append({"t": ev["t"], "agent": "Verifier", "kind": "CHECK" if ck["ok"] else "WARN",
                                 "text": f"{ck['name']}: {'OK' if ck['ok'] else 'FLAG'} — {ck['detail']}"})
    elif stage == "memo":
        art["memo"] = compute_memo(case, art, threshold)
        run["agent_state"]["Memo Writer"] = "done"
        run["trace"].append({"t": ev["t"], "agent": "Memo Writer", "kind": "TOOL_RESULT",
                             "text": f"{art['memo']['claims_total']} claims · {art['memo']['unsupported']} unsupported · recommendation {REC_LABEL[art['memo']['recommendation']]}"})
    elif stage == "gate":
        engine_finalize(run)


def engine_finalize(run: dict) -> None:
    if run["persisted"]:
        return
    run["persisted"] = True
    case_id = run["case_id"]
    art = run["artifacts"]
    if "memo" not in art:
        art["memo"] = compute_memo(run["case"], art, float(meta_get("pd_threshold", 0.10)))
    wall = time.perf_counter() - run["wall_start"]
    tokens = len(jdump(art)) // 4
    summary = {
        "virtual_s": round(run["vt"], 1), "wall_s": round(wall, 1),
        "tokens_est": tokens, "manual_hours": manual_baseline_hours(run["case"]),
        "seeded_errors": art["verifier"]["seeded_errors"], "caught": art["verifier"]["caught"],
        "unsupported": art["memo"]["unsupported"], "claims": art["memo"]["claims_total"],
        "recommendation": art["memo"]["recommendation"], "confidence": art["memo"]["confidence"],
        "finished": now_iso(),
    }
    set_case_fields(case_id, status="AWAITING_HUMAN", artifacts=art, summary=summary)
    for stage in ("intake", "spread", "policy", "risk", "debate", "verifier", "memo"):
        audit_append(case_id, f"{stage} agent", "Agent", f"stage_{stage}",
                     {"artifact_sha256": hashlib.sha256(jdump(art[stage]).encode()).hexdigest(),
                      "confidence": art[stage].get("confidence", art[stage].get("end_conf"))})
    audit_append(case_id, "Supervisor", "Agent", "human_gate_opened",
                 {"recommendation": summary["recommendation"], "confidence": summary["confidence"],
                  "virtual_s": summary["virtual_s"], "tokens_est": tokens})
    run["done"] = True
    run["agent_state"]["Archivist"] = "done"
    run["agent_state"]["Supervisor"] = "done"
    run["agent_note"]["Archivist"] = "audit chain written"
    if st.session_state.get("autopilot", True):
        engine()["next_auto_at"] = time.perf_counter() + 2.5


def engine_advance() -> None:
    eng = engine()
    run = eng["run"]
    if run and not run["done"]:
        now = time.perf_counter()
        if not st.session_state.get("paused", False):
            run["vt"] += (now - run["last_wall"]) * float(st.session_state.get("speed", 3.0))
        run["last_wall"] = now
        while run["idx"] < len(run["schedule"]) and run["schedule"][run["idx"]]["t"] <= run["vt"]:
            ev = run["schedule"][run["idx"]]
            run["idx"] += 1
            try:
                _apply_event(run, ev)
            except Exception as exc:  # graceful: surface, don't crash the desk
                run["trace"].append({"t": run["vt"], "agent": "Supervisor", "kind": "WARN",
                                     "text": f"Stage error contained: {exc}. Escalating to human."})
                engine_finalize(run)
                break
    elif run and run["done"] and eng.get("next_auto_at") and st.session_state.get("autopilot", True):
        if time.perf_counter() >= eng["next_auto_at"]:
            eng["next_auto_at"] = None
            queued = [c for c in load_cases() if c["queued"] and c["status"] in ("NEW", "INFO_REQUESTED")]
            if queued:
                nxt = sorted(queued, key=lambda c: c["created"])[0]
                set_case_fields(nxt["id"], queued=0)
                engine_start(nxt["id"], PERSONAS["Analyst"], "Analyst")


def engine_inject(kind: str) -> None:
    eng = engine()
    run = eng["run"]
    if not run or run["done"]:
        return
    case, t = run["case"], run["vt"] + 0.4
    if kind == "doc_loss":
        if "D5" in case["docs"]:
            case["docs"].pop("D5")
            case["flags"]["missing"] = sorted(set(case["flags"].get("missing", []) + ["D5"]))
            run["trace"].append({"t": t, "agent": "Supervisor", "kind": "WARN",
                                 "text": "INJECTED: bank statement feed dropped mid-run — Intake re-checking"})
            run["artifacts"]["intake"] = compute_intake(case)
            run["artifacts"]["spread"] = compute_spread(case)
            run["trace"].append({"t": t + 0.2, "agent": "Intake", "kind": "TOOL_CALL",
                                 "text": "draft_chase_email(D5) — Bank statement summary re-requested"})
    elif kind == "conflict":
        case["flags"]["conflict"] = True
        case["flags"]["conflict_note"] = False
        rev = dval(case["docs"], "D2", "Revenue", 1_000_000)
        for ln in case["docs"].get("D5", []):
            if ln[0] == "Avg monthly deposits":
                ln[1] = round(rev * 0.78 / 12)
        run["artifacts"]["spread"] = compute_spread(case)
        run["trace"].append({"t": t, "agent": "Supervisor", "kind": "WARN",
                             "text": "INJECTED: conflicting bank feed — deposits now imply −22% revenue; Verifier will cross-check"})
    elif kind == "outage":
        case["flags"]["outage"] = True
        run["trace"].append({"t": t, "agent": "Supervisor", "kind": "FALLBACK",
                             "text": "INJECTED: model server offline — deterministic scorecard fallback armed"})
        if "risk" in run["artifacts"]:
            run["artifacts"]["risk"] = compute_risk(case, run["artifacts"]["spread"], get_model(), True)
            run["trace"].append({"t": t + 0.2, "agent": "Risk Analyst", "kind": "TOOL_RESULT",
                                 "text": f"Re-scored via scorecard-v1: PD {run['artifacts']['risk']['pd']*100:.2f}% (confidence penalised)"})
    audit_append(case["id"], PERSONAS[st.session_state.role], st.session_state.role,
                 "fault_injected", {"kind": kind, "virtual_t": round(t, 1)})


def current_artifacts(case: dict) -> dict | None:
    run = engine()["run"]
    if run and run["case_id"] == case["id"] and not run["aborted"]:
        return run["artifacts"]
    return case.get("artifacts")


def get_model() -> dict:
    return train_pd_model(int(meta_get("seed", 42)), int(meta_get("gbm_rounds", 90)),
                          int(meta_get("portfolio_n", 900)))


# ----------------------------------------------------------------------------
# Seeding the world
# ----------------------------------------------------------------------------

def seed_world(seed: int) -> str:
    profiles = ["clean", "clean", "clean", "standard", "standard", "missing",
                "conflict", "distress", "ineligible", "standard", "clean", "standard"]
    hero_id = ""
    for i, prof in enumerate(profiles):
        case = gen_case(seed, i, prof)
        if prof in ("clean", "standard", "distress", "ineligible", "conflict", "missing"):
            art = run_pipeline(case, get_model(), float(meta_get("pd_threshold", 0.10)))
            case["artifacts"] = art
            case["summary"] = {
                "virtual_s": 55.0, "wall_s": 55.0 / 3, "tokens_est": len(jdump(art)) // 4,
                "manual_hours": manual_baseline_hours(case),
                "seeded_errors": art["verifier"]["seeded_errors"], "caught": art["verifier"]["caught"],
                "unsupported": art["memo"]["unsupported"], "claims": art["memo"]["claims_total"],
                "recommendation": art["memo"]["recommendation"], "confidence": art["memo"]["confidence"],
                "finished": case["created"],
            }
            rec = art["memo"]["recommendation"]
            ts = case["created"]
            audit_append(case["id"], "Supervisor", "Agent", "run_started", {"seed": seed}, ts=ts)
            audit_append(case["id"], "Supervisor", "Agent", "human_gate_opened",
                         {"recommendation": rec, "confidence": art["memo"]["confidence"]}, ts=ts)
            if i < 3:
                decision = "APPROVED" if rec == "APPROVE" else "APPROVED_CONDITIONS"
                case["status"] = decision
                h = audit_append(case["id"], PERSONAS["Compliance Officer"], "Compliance Officer",
                                 "human_decision", {"decision": decision, "ai_rec": rec, "override": False,
                                                    "reason": "Seeded historical decision — committee minutes on file."}, ts=ts)
                with db() as conn:
                    conn.execute("INSERT INTO decisions(case_id,decision,reason,conditions,decided_by,role,ai_rec,override,ts,audit_hash) "
                                 "VALUES(?,?,?,?,?,?,?,?,?,?)",
                                 (case["id"], decision, "Seeded historical decision — committee minutes on file.",
                                  jdump(art["memo"]["conditions"]), PERSONAS["Compliance Officer"],
                                  "Compliance Officer", rec, 0, ts, h))
            elif i == 3:
                case["status"] = "DECLINED"
                h = audit_append(case["id"], PERSONAS["Compliance Officer"], "Compliance Officer",
                                 "human_decision", {"decision": "DECLINED", "ai_rec": rec, "override": rec != "DECLINE",
                                                    "reason": "Seeded: coverage and trend below appetite."}, ts=ts)
                with db() as conn:
                    conn.execute("INSERT INTO decisions(case_id,decision,reason,conditions,decided_by,role,ai_rec,override,ts,audit_hash) "
                                 "VALUES(?,?,?,?,?,?,?,?,?,?)",
                                 (case["id"], "DECLINED", "Seeded: coverage and trend below appetite.", "[]",
                                  PERSONAS["Compliance Officer"], "Compliance Officer", rec,
                                  int(rec != "DECLINE"), ts, h))
            elif prof == "missing":
                case["status"] = "INFO_REQUESTED"
                audit_append(case["id"], PERSONAS["Compliance Officer"], "Compliance Officer",
                             "human_decision", {"decision": "INFO_REQUESTED", "ai_rec": rec}, ts=ts)
                with db() as conn:
                    conn.execute("INSERT INTO decisions(case_id,decision,reason,conditions,decided_by,role,ai_rec,override,ts,audit_hash) "
                                 "VALUES(?,?,?,?,?,?,?,?,?,?)",
                                 (case["id"], "INFO_REQUESTED", "Awaiting bank statements before committee.", "[]",
                                  PERSONAS["Compliance Officer"], "Compliance Officer", rec, 0, ts, "seed"))
            else:
                case["status"] = "AWAITING_HUMAN"
        save_case(case)
    hero = gen_case(seed, 90, "hero")
    hero["featured"] = 1
    hero["created"] = now_iso()
    hero_id = hero["id"]
    save_case(hero)
    for j in (91, 92):
        q = gen_case(seed, j, "standard" if j == 91 else "conflict")
        q["queued"] = 1
        q["created"] = now_iso()
        save_case(q)
    meta_set("seeded", True)
    meta_set("seed", seed)
    audit_append("SYSTEM", "Archivist", "System", "world_seeded",
                 {"seed": seed, "cases": 15, "data": "synthetic (Faker + seeded distributions)"})
    return hero_id


# ----------------------------------------------------------------------------
# Decisions (maker-checker gate)
# ----------------------------------------------------------------------------

def can_decide(case: dict, persona: str, role: str) -> tuple[bool, str]:
    if role not in DECIDE_ROLES:
        return False, f"{role} cannot decide. Switch to Compliance Officer or Administrator."
    if persona == case["requester"]:
        return False, "Four-eyes rule: the proposer of this run cannot approve it. Switch persona."
    if case["status"] != "AWAITING_HUMAN":
        return False, "This case is not at the human gate."
    return True, ""


def decide(case: dict, decision: str, reason: str, conditions: list[str], persona: str, role: str) -> bool:
    ok, why = can_decide(case, persona, role)
    if not ok:
        st.error(why)
        audit_append(case["id"], persona, role, "decision_denied", {"attempt": decision, "reason": why})
        return False
    if len(reason.strip()) < 10:
        st.error("A decision rationale of at least 10 characters is required for the audit record.")
        return False
    art = current_artifacts(case) or {}
    ai_rec = art.get("memo", {}).get("recommendation", "UNKNOWN")
    override = decision != {"APPROVE": "APPROVE", "APPROVED": "APPROVE",
                            "APPROVED_CONDITIONS": "APPROVE_WITH_CONDITIONS",
                            "DECLINED": "DECLINE", "INFO_REQUESTED": "REQUEST_INFORMATION"}.get(decision, decision)
    h = audit_append(case["id"], persona, role, "human_decision",
                     {"decision": decision, "ai_rec": ai_rec, "override": bool(override),
                      "reason": reason, "conditions": conditions,
                      "four_eyes": {"proposer": case["requester"], "decider": persona}})
    with db() as conn:
        conn.execute("INSERT INTO decisions(case_id,decision,reason,conditions,decided_by,role,ai_rec,override,ts,audit_hash) "
                     "VALUES(?,?,?,?,?,?,?,?,?,?)",
                     (case["id"], decision, reason, jdump(conditions), persona, role, ai_rec,
                      int(override), now_iso(), h))
    set_case_fields(case["id"], status=decision, queued=0)
    return True


# ----------------------------------------------------------------------------
# UI components
# ----------------------------------------------------------------------------

def lane_board_html(run: dict | None) -> str:
    lanes = []
    order = AGENTS + ["Challenger", "Verifier", "Supervisor", "Archivist"]
    total = 55.0
    for a in order:
        color = AGENT_COLOR[a]
        state = run["agent_state"].get(a, "idle") if run else "idle"
        note = run["agent_note"].get(a, "waiting") if run else "waiting"
        pct = 100 if state == "done" else (55 if state == "active" else 6)
        cls = "lane " + ("active" if state == "active" else "done" if state == "done" else "")
        lanes.append(f"<div class='{cls}' style='--lc:{color}'>"
                     f"<div class='l-name' style='color:{color}'>{a}</div>"
                     f"<div class='l-state'>{note}</div>"
                     f"<div class='l-bar'><i style='width:{pct}%'></i></div></div>")
    return "<div class='lane-board'>" + "".join(lanes) + "</div>"


def trace_html(trace: list[dict], kinds: list[str] | None, limit: int = 220) -> str:
    rows = []
    for ev in trace[-limit:]:
        if kinds and ev["kind"] not in kinds:
            continue
        kc = KIND_COLOR.get(ev["kind"], C["muted"])
        ac = AGENT_COLOR.get(ev["agent"], C["muted"])
        mm, ss = divmod(int(ev["t"]), 60)
        rows.append(f"<div class='trace-row'><span class='trace-t'>{mm:02d}:{ss:02d}</span>"
                    f"<span class='badge-kind' style='color:{kc};border-color:{kc}'>{ev['kind']}</span>"
                    f"<span class='trace-a' style='color:{ac}'>{ev['agent']}</span>"
                    f"<span>{ev['text']}</span></div>")
    if not rows:
        rows.append("<div class='trace-row'><span class='trace-t'>--:--</span><span>Waiting for events…</span></div>")
    return "<div class='trace'>" + "".join(rows) + "</div>"


@st.dialog("Source evidence", width="large")
def evidence_dialog() -> None:
    ref = st.session_state.get("ev_ref", "")
    case = get_case(st.session_state.get("ev_case", ""))
    if not case or not ref:
        st.info("No evidence reference selected.")
        return
    doc_id, line = ref_doc(ref), ref_line(ref)
    lines = POLICY_LINES if doc_id == "POL" else case["docs"].get(doc_id, [])
    st.markdown(f"**{DOC_TITLES.get(doc_id, doc_id)}** · citing line `{line}`", unsafe_allow_html=True)
    st.markdown(doc_html(doc_id, lines, highlight=line), unsafe_allow_html=True)
    st.caption("Synthetic document generated for this demo. Citations resolve to exact line spans.")


def doc_html(doc_id: str, lines: list, highlight: str | None = None) -> str:
    out = []
    for i, ln in enumerate(lines, start=1):
        lid = f"L{i:02d}"
        label, value = ln[0], ln[1]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = f"{value:,.0f}" if abs(value) >= 1000 else str(value)
        row = f"<span class='ln'>{lid}</span> {label} — <b>{value}</b>"
        if highlight == lid:
            row = f"<mark>{row}</mark>"
        out.append(row)
    return f"<div class='docview'><div style='color:{C['gold']};margin-bottom:.3rem'>{DOC_TITLES.get(doc_id, doc_id)}</div>" + "<br>".join(out) + "</div>"


def open_evidence(case_id: str, ref: str) -> None:
    st.session_state.ev_ref = ref
    st.session_state.ev_case = case_id
    st.session_state.ev_open = True


def claim_rows(case_id: str, claims: list[dict], prefix: str) -> None:
    for i, cl in enumerate(claims):
        cols = st.columns([8] + [1.4] * max(len(cl["refs"]), 1))
        style = "claim unverified" if cl["unverified"] else "claim"
        cols[0].markdown(f"<div class='{style}'>{cl['text']}</div>", unsafe_allow_html=True)
        if cl["refs"]:
            for j, ref in enumerate(cl["refs"]):
                if cols[j + 1].button(ref.replace(":", "·"), key=f"{prefix}_{i}_{j}",
                                      help="Open the cited source line"):
                    open_evidence(case_id, ref)
                    st.rerun(scope="app")
        else:
            cols[1].markdown(chip("NO SOURCE", C["red"]), unsafe_allow_html=True)


def debate_html(rounds: list[dict]) -> str:
    out = []
    for rd in rounds:
        vc = {"SUSTAINED": C["red"], "MITIGATED": C["amber"], "OVERRULED": C["emerald"]}[rd["verdict"]]
        out.append(f"<div class='bubble challenger'><span class='who' style='color:{C['red']}'>Devil's Advocate · round {rd['round']}</span><br>{rd['challenge']}</div>")
        out.append(f"<div class='bubble analyst'><span class='who' style='color:{C['blue']}'>Risk Analyst · response</span><br>{rd['response']}</div>")
        out.append(f"<div style='margin:.2rem 0 .8rem'>{chip('Verifier: ' + rd['verdict'], vc, filled=True)}"
                   + (f"&nbsp;{chip('condition proposed', C['teal'])}" if rd["condition"] else "") + "</div>")
    return "".join(out) or "<div class='footnote'>Debate begins after the Risk stage.</div>"


def plot_layout(fig: go.Figure, height: int = 300, title: str = "") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=36 if title else 12, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["ink"], family="Segoe UI, sans-serif", size=12),
        title=dict(text=title, font=dict(size=14, color=C["gold"])),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#1B2B45", zerolinecolor="#1B2B45"),
        yaxis=dict(gridcolor="#1B2B45", zerolinecolor="#1B2B45"),
    )
    return fig


# ----------------------------------------------------------------------------
# Exports: memo HTML (real hyperlinks), replay HTML, demo GIF, evidence bundle
# ----------------------------------------------------------------------------

def memo_html_export(case: dict, art: dict, decision: dict | None) -> str:
    memo = art["memo"]
    claim_html, appendix, seen = [], [], set()
    for sec in memo["sections"]:
        claim_html.append(f"<h4>{sec['title']}</h4>")
        for cl in sec["claims"]:
            links = []
            for ref in cl["refs"]:
                anchor = ref.replace(":", "-")
                links.append(f"<a href='#ev-{anchor}'>[{ref.replace(':', '·')}]</a>")
                if ref not in seen:
                    seen.add(ref)
                    d = ref_doc(ref)
                    lines = POLICY_LINES if d == "POL" else case["docs"].get(d, [])
                    idx = int(ref_line(ref)[1:]) - 1
                    if 0 <= idx < len(lines):
                        appendix.append(f"<p id='ev-{anchor}'><b>{ref}</b> — {DOC_TITLES.get(d, d)}: "
                                        f"{lines[idx][0]} = <b>{lines[idx][1]}</b></p>")
            tag = " <span class='uv'>UNVERIFIED</span>" if cl["unverified"] else ""
            claim_html.append(f"<p class='cl'>{cl['text']}{tag} {' '.join(links)}</p>")
    dec_block = ""
    if decision:
        dec_block = (f"<div class='dec'><b>Human decision:</b> {decision['decision']} · "
                     f"{decision['decided_by']} ({decision['role']}) · {decision['ts']}<br>"
                     f"<b>Rationale:</b> {decision['reason']}<br>"
                     f"<b>Audit hash:</b> <code>{decision['audit_hash']}</code></div>")
    tpl = """<!doctype html><html><head><meta charset="utf-8"><title>__TITLE__</title><style>
body{background:#0B1526;font-family:Georgia,serif;margin:0;padding:2rem;}
.paper{max-width:860px;margin:auto;background:#F7F1E3;color:#232A35;padding:2.2rem 2.6rem;border-radius:10px;
border:1px solid #D8CBA8;box-shadow:0 20px 60px rgba(0,0,0,.5);}
h1{font-size:1.5rem;border-bottom:3px double #B49B5E;padding-bottom:.5rem;}
h4{border-bottom:1px solid #D8CBA8;padding-bottom:.2rem;margin-top:1.4rem;}
.cl{line-height:1.6;font-size:.95rem;} a{color:#1F5FA8;font-weight:bold;text-decoration:none;font-family:Consolas,monospace;font-size:.8rem;}
a:hover{text-decoration:underline;} .uv{color:#9C2B23;font-weight:bold;}
.meta{font-family:Consolas,monospace;font-size:.75rem;color:#6B6250;}
.rec{padding:.7rem 1rem;border-radius:8px;background:#EFE4C8;border:1px solid #B49B5E;font-weight:bold;}
.dec{margin-top:1.2rem;padding:.8rem 1rem;background:#E7F0E4;border:1px solid #7FA36F;border-radius:8px;font-size:.88rem;}
.app{font-size:.82rem;} .app p{margin:.3rem 0;} code{font-size:.7rem;word-break:break-all;}
</style></head><body><div class="paper">
<h1>Credit Memorandum — __COMPANY__</h1>
<p class="meta">__CASEID__ · __AMOUNT__ · __TERM__ months · generated __TS__ · SYNTHETIC DEMO — NOT A REAL CREDIT DECISION</p>
<div class="rec">Swarm recommendation: __REC__ · confidence __CONF__% · PD __PD__% (grade __GRADE__)</div>
__CLAIMS__
__DECISION__
<h4>Appendix · cited source lines</h4><div class="app">__APPENDIX__</div>
<p class="meta">Every assertion above links to its source line. Prepared by LoanPilot Underwriting Swarm; a qualified human credit officer decides.</p>
</div></body></html>"""
    return (tpl.replace("__TITLE__", f"Memo {case['id']}").replace("__COMPANY__", case["company"])
            .replace("__CASEID__", case["id"]).replace("__AMOUNT__", money(case["amount"]))
            .replace("__TERM__", str(case["term"])).replace("__TS__", now_iso())
            .replace("__REC__", REC_LABEL[memo["recommendation"]])
            .replace("__CONF__", f"{memo['confidence']*100:.0f}")
            .replace("__PD__", f"{art['risk']['pd']*100:.2f}").replace("__GRADE__", art["risk"]["grade"])
            .replace("__CLAIMS__", "".join(claim_html)).replace("__DECISION__", dec_block)
            .replace("__APPENDIX__", "".join(appendix)))


def replay_html_export(case: dict, trace: list[dict]) -> str:
    data = json.dumps({"case": case["company"], "id": case["id"],
                       "amount": money(case["amount"]), "events": trace,
                       "agents": AGENTS + ["Challenger", "Verifier", "Supervisor", "Archivist"],
                       "colors": AGENT_COLOR, "kindColors": KIND_COLOR})
    tpl = """<!doctype html><html><head><meta charset="utf-8"><title>LoanPilot live replay</title><style>
body{margin:0;background:linear-gradient(160deg,#070D1A,#0B1526 60%,#0A1424);color:#E9EFFA;
font-family:'Segoe UI',sans-serif;padding:1.4rem;}
h1{font-family:Georgia,serif;color:#E4C576;font-size:1.3rem;margin:.2rem 0;}
.meta{color:#9FB0C8;font-size:.8rem;margin-bottom:1rem;}
.lanes{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:.5rem;margin-bottom:1rem;}
.lane{background:#101E33;border:1px solid #22344F;border-radius:10px;padding:.5rem .6rem;font-size:.75rem;font-weight:700;}
.lane.done{border-color:#2FD48F;} .lane.active{box-shadow:0 0 16px rgba(56,189,248,.4);}
.bar{height:4px;background:#1A2A44;border-radius:4px;margin-top:.3rem;overflow:hidden;}
.bar i{display:block;height:100%;width:0;transition:width .3s;}
#trace{background:#0D1930;border:1px solid #22344F;border-radius:12px;height:420px;overflow-y:auto;
padding:.6rem;font-family:Consolas,monospace;font-size:.78rem;}
.row{display:flex;gap:.5rem;padding:.2rem .3rem;border-bottom:1px dashed #1B2B45;}
.t{color:#6E82A3;min-width:48px;} .k{font-weight:800;font-size:.62rem;border:1px solid;border-radius:5px;padding:0 .35rem;min-width:74px;text-align:center;}
.a{min-width:100px;font-weight:700;}
.ctrl{margin:.8rem 0;display:flex;gap:.6rem;align-items:center;}
button{background:#16263F;color:#E9EFFA;border:1px solid #22344F;border-radius:8px;padding:.4rem .9rem;font-weight:700;cursor:pointer;}
button:hover{border-color:#38BDF8;color:#38BDF8;}
#clock{font-family:Consolas,monospace;color:#E4C576;}
::-webkit-scrollbar{width:10px;} ::-webkit-scrollbar-track{background:#0B1526;}
::-webkit-scrollbar-thumb{background:linear-gradient(#2E5B8F,#1F8A80);border-radius:8px;}
</style></head><body>
<h1>LoanPilot Underwriting Swarm — live replay</h1>
<div class="meta">__CASE__ · __ID__ · __AMT__ · synthetic demo recording (self-contained, offline)</div>
<div class="lanes" id="lanes"></div>
<div class="ctrl"><button id="pp">Pause</button><button id="rs">Restart</button>
<label>Speed <input id="sp" type="range" min="1" max="10" value="4"></label><span id="clock">00:00</span></div>
<div id="trace"></div>
<script>
const D = __DATA__;
const lanesEl=document.getElementById('lanes'), traceEl=document.getElementById('trace');
const state={}; D.agents.forEach(a=>{state[a]='idle';
 const d=document.createElement('div');d.className='lane';d.id='lane-'+a.replace(/\\s/g,'');
 d.innerHTML=`<span style="color:${D.colors[a]}">${a}</span><div class="bar"><i style="background:${D.colors[a]}"></i></div>`;
 lanesEl.appendChild(d);});
let vt=0,idx=0,playing=true,last=performance.now();
function frame(now){const sp=+document.getElementById('sp').value;
 if(playing){vt+=(now-last)/1000*sp;} last=now;
 while(idx<D.events.length&&D.events[idx].t<=vt){const e=D.events[idx++];
  const r=document.createElement('div');r.className='row';
  const mm=String(Math.floor(e.t/60)).padStart(2,'0'),ss=String(Math.floor(e.t%60)).padStart(2,'0');
  const kc=D.kindColors[e.kind]||'#9FB0C8',ac=D.colors[e.agent]||'#9FB0C8';
  r.innerHTML=`<span class="t">${mm}:${ss}</span><span class="k" style="color:${kc};border-color:${kc}">${e.kind}</span><span class="a" style="color:${ac}">${e.agent}</span><span>${e.text}</span>`;
  traceEl.appendChild(r);traceEl.scrollTop=traceEl.scrollHeight;
  const lane=document.getElementById('lane-'+e.agent.replace(/\\s/g,''));
  if(lane){lane.classList.add('active');lane.querySelector('i').style.width='60%';
   setTimeout(()=>{lane.classList.remove('active');lane.classList.add('done');lane.querySelector('i').style.width='100%';},1400/sp*4);}
 }
 const mm=String(Math.floor(vt/60)).padStart(2,'0'),ss=String(Math.floor(vt%60)).padStart(2,'0');
 document.getElementById('clock').textContent=mm+':'+ss;
 requestAnimationFrame(frame);}
document.getElementById('pp').onclick=e=>{playing=!playing;e.target.textContent=playing?'Pause':'Play';};
document.getElementById('rs').onclick=()=>{vt=0;idx=0;traceEl.innerHTML='';
 document.querySelectorAll('.lane').forEach(l=>{l.className='lane';l.querySelector('i').style.width='0';});};
requestAnimationFrame(frame);
</script></body></html>"""
    return (tpl.replace("__CASE__", case["company"]).replace("__ID__", case["id"])
            .replace("__AMT__", money(case["amount"])).replace("__DATA__", data))


def _gif_font(size: int) -> Any:
    for name in ("consola.ttf", "arial.ttf", "DejaVuSansMono.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_demo_gif(case: dict, trace: list[dict]) -> bytes:
    W, H, FRAMES = 760, 420, 46
    f_big, f_mid, f_small = _gif_font(22), _gif_font(14), _gif_font(12)
    total_t = max((e["t"] for e in trace), default=55) + 1
    lanes = AGENTS + ["Challenger", "Verifier", "Archivist"]
    frames = []
    for fi in range(FRAMES):
        t = total_t * fi / (FRAMES - 1)
        img = Image.new("RGB", (W, H), (7, 13, 26))
        dr = ImageDraw.Draw(img)
        for y in range(H):
            k = y / H
            dr.line([(0, y), (W, y)], fill=(int(7 + 4 * k), int(13 + 8 * k), int(26 + 12 * k)))
        dr.rectangle([0, 0, W, 56], fill=(11, 21, 38))
        dr.text((18, 10), "LoanPilot Underwriting Swarm", font=f_big, fill=(228, 197, 118))
        dr.text((18, 36), f"{case['company']}  ·  {case['id']}  ·  {money(case['amount'])}  ·  LIVE REPLAY",
                font=f_small, fill=(159, 176, 200))
        mm, ss = divmod(int(t), 60)
        dr.text((W - 92, 14), f"{mm:02d}:{ss:02d}", font=f_big, fill=(56, 189, 248))
        lw = (W - 40) // len(lanes)
        active_agents = {e["agent"] for e in trace if 0 <= t - e["t"] < 4}
        done_agents = {e["agent"] for e in trace if e["t"] <= t - 4}
        for i, a in enumerate(lanes):
            x = 20 + i * lw
            col = tuple(int(AGENT_COLOR[a].lstrip("#")[j:j + 2], 16) for j in (0, 2, 4))
            border = col if a in active_agents else ((47, 212, 143) if a in done_agents else (34, 52, 79))
            dr.rounded_rectangle([x, 70, x + lw - 8, 128], radius=8, fill=(16, 30, 51), outline=border, width=2)
            dr.text((x + 8, 78), a[:13], font=f_small, fill=col)
            pct = 1.0 if a in done_agents else (0.55 if a in active_agents else 0.06)
            dr.rectangle([x + 8, 112, x + lw - 16, 116], fill=(26, 42, 68))
            dr.rectangle([x + 8, 112, x + 8 + int((lw - 24) * pct), 116], fill=col)
        recent = [e for e in trace if e["t"] <= t][-9:]
        y = 148
        for e in recent:
            kc = KIND_COLOR.get(e["kind"], "#9FB0C8")
            kcol = tuple(int(kc.lstrip("#")[j:j + 2], 16) for j in (0, 2, 4))
            ac = AGENT_COLOR.get(e["agent"], "#9FB0C8")
            acol = tuple(int(ac.lstrip("#")[j:j + 2], 16) for j in (0, 2, 4))
            em, es = divmod(int(e["t"]), 60)
            dr.text((20, y), f"{em:02d}:{es:02d}", font=f_small, fill=(110, 130, 163))
            dr.text((66, y), e["kind"][:10], font=f_small, fill=kcol)
            dr.text((160, y), e["agent"][:13], font=f_small, fill=acol)
            dr.text((286, y), e["text"][:62], font=f_small, fill=(233, 239, 250))
            y += 26
        dr.rectangle([20, H - 34, W - 20, H - 26], fill=(26, 42, 68))
        dr.rectangle([20, H - 34, 20 + int((W - 40) * t / total_t), H - 26], fill=(46, 211, 198))
        dr.text((20, H - 22), "SYNTHETIC DEMO · human approval gate is mandatory · audit hash-chained",
                font=f_small, fill=(159, 176, 200))
        frames.append(img)
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                   duration=150, loop=0, optimize=True)
    return buf.getvalue()


def bundle_zip() -> bytes:
    buf = io.BytesIO()
    cases = load_cases()
    ok, bad, n = audit_verify()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("cases.json", jdump([{k: c[k] for k in ("id", "company", "sector", "amount",
                   "status", "summary", "requester")} for c in cases]))
        with db() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM audit ORDER BY seq").fetchall()]
        z.writestr("audit_ledger.json", jdump(rows))
        z.writestr("audit_integrity.json", jdump({"verified": ok, "first_bad_seq": bad, "rows": n}))
        z.writestr("decisions.json", jdump(all_decisions()))
        model = get_model()
        z.writestr("model_card.json", jdump({
            "version": model["version"], "features": FEATURES, "auroc": model["auroc"],
            "auroc_ci95": model["auroc_ci"], "brier": model["brier"], "ece": model["ece"],
            "n_train": model["n_train"], "n_test": model["n_test"], "seed": model["seed"],
            "intended_use": "Demo PD ranking on synthetic SME data; not for real credit decisions.",
            "fallback": "deterministic scorecard-v1"}))
        for c in cases:
            if c.get("artifacts"):
                z.writestr(f"memos/{c['id']}.html", memo_html_export(c, c["artifacts"], get_decision(c["id"])))
        z.writestr("README.txt",
                   "LoanPilot Underwriting Swarm — evidence bundle\n"
                   "All data synthetic. Metrics computed at runtime; see model_card.json.\n"
                   "Audit ledger is hash-chained; audit_integrity.json records verification.\n")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Fragments (live regions)
# ----------------------------------------------------------------------------

@st.fragment(run_every=0.6)
def live_run_fragment() -> None:
    engine_advance()
    run = engine()["run"]
    if run is None:
        st.markdown(lane_board_html(None), unsafe_allow_html=True)
        st.info("No live run. Pick a case above and press **Run swarm**, or enable Autopilot with a queued case.")
        return
    head = st.columns([4, 2, 2])
    phase = "COMPLETE — at human gate" if run["done"] else ("PAUSED" if st.session_state.get("paused") else "RUNNING")
    head[0].markdown(f"**{run['case']['company']}** · virtual clock `{run['vt']:05.1f}s` · {phase}")
    head[1].markdown(chip(phase, C["amber"] if run["done"] else C["blue"]), unsafe_allow_html=True)
    prog = min(run["vt"] / 55.0, 1.0)
    head[2].progress(prog)
    st.markdown(lane_board_html(run), unsafe_allow_html=True)
    kinds = st.multiselect("Trace filter", list(KIND_COLOR.keys()),
                           default=st.session_state.get("trace_kinds", []),
                           key="trace_kinds_widget", label_visibility="collapsed",
                           placeholder="Filter trace by event type (all shown by default)")
    with st.container(height=320):
        st.markdown(trace_html(run["trace"], kinds or None), unsafe_allow_html=True)
    if run["done"] and not run["aborted"]:
        st.markdown("<div class='gate-banner'>⚖ Human approval gate open — the swarm proposes, a qualified human decides. See the Memo & Decision tab.</div>",
                    unsafe_allow_html=True)


@st.fragment(run_every=1.2)
def studio_artifacts_fragment(case_id: str) -> None:
    engine_advance()
    case = get_case(case_id)
    if case is None:
        st.warning("Case not found.")
        return
    art = current_artifacts(case) or {}
    tabs = st.tabs(["📊 Financial spread", "📜 Policy checks", "⚔ Challenge log", "📄 Memo & Decision", "🗂 Evidence vault"])
    with tabs[0]:
        if "spread" not in art:
            st.info("Spreader agent has not produced the ratio pack yet — watch the live trace above.")
        else:
            sp = art["spread"]
            m = st.columns(4)
            for col, (k, v, acc) in zip(m, [("DSCR", f"{sp['ratios']['DSCR']:.2f}x", C["teal"]),
                                            ("Debt / EBITDA", f"{sp['ratios']['Debt / EBITDA']:.2f}x", C["amber"]),
                                            ("Current ratio", f"{sp['ratios']['Current ratio']:.2f}x", C["blue"]),
                                            ("Revenue growth", f"{sp['ratios']['Revenue growth']:+.1f}%", C["emerald"])]):
                col.markdown(kpi(k, v, "bound to source lines", acc), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            fig = go.Figure()
            fig.add_bar(x=["FY-2", "FY-1"], y=[sp["revenue_fy2"], sp["revenue_fy1"]],
                        name="Revenue", marker_color=C["cyan"])
            fig.add_bar(x=["FY-2", "FY-1"], y=[sp["ebitda_fy2"], sp["ebitda_fy1"]],
                        name="EBITDA", marker_color=C["gold"])
            c1.plotly_chart(plot_layout(fig, 280, "Revenue & EBITDA"), use_container_width=True, key="fin_bars")
            names = ["DSCR", "Debt / EBITDA", "Current ratio"]
            floors = [1.25, 4.0, 1.10]
            vals = [sp["ratios"][n] for n in names]
            headroom = [min(v / f, 2) if n != "Debt / EBITDA" else min(f / max(v, 0.01), 2)
                        for n, v, f in zip(names, vals, floors)]
            rad = go.Figure(go.Scatterpolar(r=headroom + [headroom[0]], theta=names + [names[0]],
                            fill="toself", line_color=C["teal"], fillcolor="rgba(46,211,198,.18)",
                            name="headroom vs policy (1.0 = at floor/cap)"))
            rad.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                              radialaxis=dict(range=[0, 2], gridcolor="#1B2B45", color=C["muted"]),
                              angularaxis=dict(gridcolor="#1B2B45", color=C["ink"])))
            c2.plotly_chart(plot_layout(rad, 280, "Policy headroom radar"), use_container_width=True, key="fin_radar")
            st.caption(f"Balance reconciliation: **{sp['reconciliation']}** · deposit variance: "
                       + (f"**{sp['deposit_variance_pct']:+.1f}%**" if sp["deposit_variance_pct"] is not None else "**n/a — statements missing**"))
            refcols = st.columns(5)
            for j, (label, ref) in enumerate([(k, v) for k, v in sp["refs"].items() if v][:5]):
                if refcols[j].button(f"{label} {ref.replace(':', '·')}", key=f"spref_{case_id}_{j}"):
                    open_evidence(case_id, ref)
                    st.rerun(scope="app")
    with tabs[1]:
        if "policy" not in art:
            st.info("Policy Checker runs after the spread completes.")
        else:
            hdr = st.columns([1, 3.4, 1.4, 4, 1.6])
            for col, t in zip(hdr, ["Rule", "Requirement", "Result", "Finding", "Citation"]):
                col.markdown(f"**{t}**")
            for c in art["policy"]["checks"]:
                rc = {"PASS": C["emerald"], "REFER": C["amber"], "FAIL": C["red"]}[c["result"]]
                row = st.columns([1, 3.4, 1.4, 4, 1.6])
                row[0].markdown(f"`{c['id']}`")
                row[1].markdown(c["rule"])
                row[2].markdown(chip(c["result"], rc, filled=True), unsafe_allow_html=True)
                row[3].markdown(c["detail"])
                if row[4].button(c["policy_ref"].replace(":", "·"), key=f"pol_{case_id}_{c['id']}"):
                    open_evidence(case_id, c["policy_ref"])
                    st.rerun(scope="app")
    with tabs[2]:
        rounds = art.get("debate", {}).get("rounds") or (engine()["run"]["debate_rounds"]
                 if engine()["run"] and engine()["run"]["case_id"] == case_id else [])
        if rounds:
            d = art.get("debate")
            if d:
                st.markdown(f"Confidence trajectory: **{d['start_conf']:.2f} → {d['end_conf']:.2f}** · "
                            f"{d['sustained']} challenge(s) sustained", unsafe_allow_html=True)
            st.markdown(debate_html(rounds), unsafe_allow_html=True)
        else:
            st.info("The devil's-advocate debate begins after the Risk stage.")
    with tabs[3]:
        render_memo_and_gate(case, art)
    with tabs[4]:
        doc_ids = list(case["docs"].keys()) + ["POL"]
        pick = st.selectbox("Document", doc_ids,
                            format_func=lambda d: f"{d} — {DOC_TITLES.get(d, d)}", key=f"evdoc_{case_id}")
        lines = POLICY_LINES if pick == "POL" else case["docs"].get(pick, [])
        hl = ref_line(st.session_state.ev_ref) if st.session_state.get("ev_ref", "").startswith(pick + ":") else None
        st.markdown(doc_html(pick, lines, highlight=hl), unsafe_allow_html=True)
        if "intake" in art and art["intake"]["chases"]:
            st.markdown("#### ✉ Drafted chase requests (human-sendable)")
            for ch in art["intake"]["chases"]:
                with st.expander(f"Chase: {ch['title']}"):
                    st.code(ch["email"], language="text")


def render_memo_and_gate(case: dict, art: dict) -> None:
    if "memo" not in art:
        st.info("Memo Writer drafts after verification. Partial artifacts stream into the other tabs live.")
        return
    memo = art["memo"]
    rc = REC_COLOR[memo["recommendation"]]
    st.markdown(
        f"<div class='paper'><div class='p-head'><span class='p-title'>Credit Memorandum — {case['company']}</span>"
        f"<span class='p-meta'>{case['id']} · {money(case['amount'])} · {case['term']} mo</span></div>"
        f"<p style='margin:.6rem 0'>{chip(REC_LABEL[memo['recommendation']], rc, filled=True)}&nbsp;"
        f"{chip(f'confidence {memo['confidence']*100:.0f}%', C['blue'])}&nbsp;"
        f"{chip(f'PD {art['risk']['pd']*100:.2f}% · grade ' + art['risk']['grade'], grade_color(art['risk']['grade']))}&nbsp;"
        f"{chip(f'{memo[chr(99)+chr(108)+chr(97)+chr(105)+chr(109)+chr(115)+chr(95)+chr(116)+chr(111)+chr(116)+chr(97)+chr(108)]} claims · {memo['unsupported']} unsupported', C['emerald'] if memo['unsupported']==0 else C['red'])}</p></div>",
        unsafe_allow_html=True)
    for si, sec in enumerate(memo["sections"]):
        st.markdown(f"<div class='paper' style='margin-top:.5rem'><h4>{sec['title']}</h4></div>",
                    unsafe_allow_html=True)
        claim_rows(case["id"], sec["claims"], f"cl_{case['id']}_{si}")
    decision = get_decision(case["id"])
    st.markdown("---")
    if decision:
        dc = STATUS_COLOR.get(decision["decision"], C["muted"])
        st.markdown(f"<div class='paper'><h4>⚖ Human decision recorded</h4>"
                    f"<p>{chip(decision['decision'], dc, filled=True)} by <b>{decision['decided_by']}</b> "
                    f"({decision['role']}) · {decision['ts']} · "
                    f"{'OVERRIDE of AI recommendation' if decision['override'] else 'concurs with AI recommendation'}</p>"
                    f"<p><b>Rationale:</b> {decision['reason']}</p>"
                    f"<p class='p-meta'>audit hash: {decision['audit_hash']}</p></div>", unsafe_allow_html=True)
    elif case["status"] == "AWAITING_HUMAN":
        st.markdown("<div class='gate-banner'>⚖ HUMAN APPROVAL GATE — consequential decision. Maker-checker enforced; rationale is mandatory and audited.</div>",
                    unsafe_allow_html=True)
        persona, role = PERSONAS[st.session_state.role], st.session_state.role
        ok, why = can_decide(case, persona, role)
        if not ok:
            st.warning(why)
        conditions = st.multiselect("Attach conditions", memo["conditions"],
                                    default=memo["conditions"] if memo["recommendation"] == "APPROVE_WITH_CONDITIONS" else [],
                                    key=f"cond_{case['id']}")
        reason = st.text_area("Decision rationale (audited, min 10 chars)", key=f"reason_{case['id']}",
                              placeholder="e.g., Coverage adequate with covenant; concentration plan required within 12 months…")
        b = st.columns(4)
        if b[0].button("✅ Approve", type="primary", disabled=not ok, key=f"ap_{case['id']}"):
            if decide(case, "APPROVED", reason, conditions, persona, role):
                st.balloons()
                st.toast("Approved — decision & audit hash written.")
                st.rerun(scope="app")
        if b[1].button("🟢 Approve w/ conditions", disabled=not ok, key=f"apc_{case['id']}"):
            if decide(case, "APPROVED_CONDITIONS", reason, conditions or memo["conditions"], persona, role):
                st.toast("Approved with conditions — covenants attached.")
                st.rerun(scope="app")
        if b[2].button("⛔ Decline", disabled=not ok, key=f"dec_{case['id']}"):
            if decide(case, "DECLINED", reason, [], persona, role):
                st.toast("Declined — adverse decision recorded with human accountability.")
                st.rerun(scope="app")
        if b[3].button("✉ Request information", disabled=not ok, key=f"ri_{case['id']}"):
            if decide(case, "INFO_REQUESTED", reason, [], persona, role):
                st.toast("Information requested — chase drafts ready in Financial tab.")
                st.rerun(scope="app")
    if case.get("artifacts") or (engine()["run"] and engine()["run"]["case_id"] == case["id"] and engine()["run"]["done"]):
        full_art = art if "memo" in art else case["artifacts"]
        e1, e2 = st.columns(2)
        e1.download_button("⬇ Export memo (HTML, live citation links)",
                           memo_html_export(case, full_art, decision),
                           file_name=f"memo_{case['id']}.html", mime="text/html", key=f"mx_{case['id']}")
        dec_json = jdump({"case": case["id"], "decision": decision, "summary": case.get("summary"),
                          "recommendation": memo["recommendation"], "confidence": memo["confidence"]})
        e2.download_button("⬇ Decision record (JSON)", dec_json,
                           file_name=f"decision_{case['id']}.json", mime="application/json", key=f"dx_{case['id']}")


@st.fragment(run_every=1.5)
def sidebar_heartbeat() -> None:
    engine_advance()
    run = engine()["run"]
    if run and not run["done"]:
        st.markdown(chip(f"● LIVE {run['case_id']} · {run['vt']:.0f}s", C["blue"]), unsafe_allow_html=True)
    elif run and run["done"]:
        st.markdown(chip("⚖ gate open · " + run["case_id"], C["amber"]), unsafe_allow_html=True)
    else:
        st.markdown(chip("idle · queue ready", C["muted"]), unsafe_allow_html=True)
    st.caption(datetime.now().strftime("%a %d %b %Y · %H:%M:%S"))


@st.fragment(run_every=1.5)
def dashboard_live_fragment() -> None:
    engine_advance()
    run = engine()["run"]
    st.markdown(lane_board_html(run), unsafe_allow_html=True)
    rows = audit_tail(8)
    html = "".join(
        f"<div class='trace-row'><span class='trace-t'>{r['ts'][11:19]}</span>"
        f"<span class='trace-a' style='color:{C['cyan']}'>{r['case_id']}</span>"
        f"<span>{r['action']} · {r['actor']}</span></div>" for r in rows)
    st.markdown("<div class='trace'>" + html + "</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------

def page_dashboard() -> None:
    st.markdown("## Command Deck")
    cases = load_cases()
    decisions = all_decisions()
    model = get_model()
    ok, bad, n = audit_verify()
    awaiting = [c for c in cases if c["status"] == "AWAITING_HUMAN"]
    approved_amt = sum(c["amount"] for c in cases if c["status"] in ("APPROVED", "APPROVED_CONDITIONS"))
    done = [c for c in cases if c.get("summary")]
    avg_vt = np.mean([c["summary"]["virtual_s"] for c in done]) if done else 0
    avg_manual = np.mean([c["summary"]["manual_hours"] for c in done]) if done else 0
    claims = sum(c["summary"]["claims"] for c in done)
    unsup = sum(c["summary"]["unsupported"] for c in done)
    seeded = sum(c["summary"]["seeded_errors"] for c in done)
    caught = sum(c["summary"]["caught"] for c in done)
    overrides = sum(d["override"] for d in decisions)
    k = st.columns(6)
    cards = [
        ("Open file", str(len(cases)), f"{len(awaiting)} at human gate", C["cyan"]),
        ("Approved exposure", money(approved_amt), f"{len(decisions)} human decisions", C["emerald"]),
        ("Swarm cycle", f"{avg_vt:.0f}s", f"vs {avg_manual:.1f}h manual (modeled)", C["gold"]),
        ("PD model AUROC", f"{model['auroc']:.3f}", f"95% CI {model['auroc_ci'][0]:.3f}–{model['auroc_ci'][1]:.3f}", C["violet"]),
        ("Unsupported claims", f"{(unsup/max(claims,1))*100:.1f}%", f"{unsup}/{claims} · target <2%", C["teal"] if unsup/max(claims,1) < 0.02 else C["red"]),
        ("Audit chain", "VALID" if ok else "BROKEN", f"{n} records · override rate {(overrides/max(len(decisions),1))*100:.0f}%", C["emerald"] if ok else C["red"]),
    ]
    for col, (a, b, c_, d_) in zip(k, cards):
        col.markdown(kpi(a, b, c_, d_), unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("#### Live swarm activity")
        dashboard_live_fragment()
    with c2:
        st.markdown("#### Human approval inbox")
        if awaiting:
            for c in awaiting[:5]:
                row = st.columns([3, 1.4, 1.2])
                row[0].markdown(f"**{c['company']}**  \n{c['id']} · {money(c['amount'])}")
                row[1].markdown(status_chip(c["status"]), unsafe_allow_html=True)
                if row[2].button("Review →", key=f"dash_rev_{c['id']}"):
                    st.session_state.studio_case = c["id"]
                    st.session_state.nav = "Underwriting Studio"
                    st.rerun()
        else:
            st.success("Inbox clear — every consequential decision has a human owner.")
        st.markdown("#### Verifier effectiveness")
        st.markdown(kpi("Seeded errors caught", f"{caught}/{seeded}",
                        "constructed faults detected by independent re-check", C["emerald"]),
                    unsafe_allow_html=True)
    st.markdown("---")
    g1, g2, g3 = st.columns(3)
    status_counts = pd.Series([c["status"] for c in cases]).value_counts()
    donut = go.Figure(go.Pie(labels=[STATUS_LABEL.get(s, s) for s in status_counts.index],
                             values=status_counts.values, hole=0.62,
                             marker=dict(colors=[STATUS_COLOR.get(s, C["muted"]) for s in status_counts.index]),
                             textinfo="label+value", textfont_size=11))
    g1.plotly_chart(plot_layout(donut, 300, "Pipeline by status"), use_container_width=True, key="d_donut")
    hist = go.Figure()
    scores = np.array(model["holdout_scores"])
    ys = np.array(model["holdout_y"])
    hist.add_histogram(x=scores[ys == 0], name="Performing", marker_color=C["emerald"], opacity=0.75, nbinsx=24)
    hist.add_histogram(x=scores[ys == 1], name="Default", marker_color=C["red"], opacity=0.75, nbinsx=24)
    hist.update_layout(barmode="overlay")
    g2.plotly_chart(plot_layout(hist, 300, "Holdout PD distribution"), use_container_width=True, key="d_hist")
    sec = pd.DataFrame(cases).groupby("sector")["amount"].sum().sort_values()
    bars = go.Figure(go.Bar(x=sec.values, y=sec.index, orientation="h",
                            marker=dict(color=CHART_COLORS[:len(sec)]), text=[money(v) for v in sec.values],
                            textposition="outside"))
    g3.plotly_chart(plot_layout(bars, 300, "Requested exposure by sector"), use_container_width=True, key="d_sec")
    h1, h2 = st.columns(2)
    comp = go.Figure()
    comp.add_bar(x=["Manual (modeled)", "Swarm (measured virtual)"],
                 y=[avg_manual * 3600, avg_vt], marker_color=[C["red"], C["teal"]],
                 text=[f"{avg_manual:.1f} h", f"{avg_vt:.0f} s"], textposition="outside")
    comp.update_yaxes(type="log", title="seconds (log)")
    h1.plotly_chart(plot_layout(comp, 280, "Cycle time — honest comparison"), use_container_width=True, key="d_cycle")
    hours_saved = sum(c["summary"]["manual_hours"] - HUMAN_REVIEW_MINUTES / 60 for c in done
                      if c["status"] in ("APPROVED", "APPROVED_CONDITIONS", "DECLINED"))
    thr = pd.DataFrame([{"t": r["ts"][:13], "n": 1} for r in audit_tail(400)]).groupby("t").size()
    line = go.Figure(go.Scatter(x=thr.index, y=thr.values, mode="lines+markers",
                                line_color=C["cyan"], marker_color=C["gold"]))
    h2.plotly_chart(plot_layout(line, 280, "Audit events per hour (recent)"), use_container_width=True, key="d_thr")
    st.markdown(f"<div class='footnote'>Analyst hours saved on decided files: <b>{hours_saved:.1f} h</b> "
                f"(modeled manual baseline minus {HUMAN_REVIEW_MINUTES:.0f} min human review per file). "
                "All data synthetic; agent timings are measured virtual-clock time at the current simulation speed. "
                "Local inference: $0 API cost per task.</div>", unsafe_allow_html=True)


def page_studio() -> None:
    st.markdown("## Underwriting Studio")
    cases = load_cases()
    ids = [c["id"] for c in cases]
    default = st.session_state.get("studio_case", ids[0] if ids else "")
    if default not in ids and ids:
        default = ids[0]
    top = st.columns([3, 1.3, 1.3, 1.6])
    pick = top[0].selectbox("Case", ids, index=ids.index(default) if default in ids else 0,
                            format_func=lambda i: next(f"{c['id']} · {c['company']} · {STATUS_LABEL[c['status']]}"
                                                       for c in cases if c["id"] == i),
                            key="studio_pick")
    st.session_state.studio_case = pick
    case = get_case(pick)
    run = engine()["run"]
    running_this = run and run["case_id"] == pick and not run["done"]
    if top[1].button("▶ Run swarm", type="primary", disabled=running_this, key="studio_run"):
        engine_start(pick, PERSONAS[st.session_state.role], st.session_state.role)
        st.rerun(scope="app")
    if top[2].button("🎲 New synthetic app", key="studio_new"):
        seed = int(meta_get("seed", 42))
        idx = int(meta_get("gen_counter", 100)) + 1
        meta_set("gen_counter", idx)
        prof = random.Random(idx).choice(["standard", "clean", "missing", "conflict"])
        nc = gen_case(seed, idx, prof)
        nc["created"] = now_iso()
        save_case(nc)
        audit_append(nc["id"], PERSONAS[st.session_state.role], st.session_state.role,
                     "case_created", {"profile": prof, "amount": nc["amount"]})
        st.session_state.studio_case = nc["id"]
        engine_start(nc["id"], PERSONAS[st.session_state.role], st.session_state.role)
        st.toast(f"Created {nc['id']} — swarm launched.")
        st.rerun(scope="app")
    with top[3].popover("⬆ Upload application"):
        up = st.file_uploader("Application JSON", type=["json"], key="studio_upload")
        tpl = {"company": "Harbor & Pine Fabrication LLC", "sector": SECTORS[0], "region": "Midwest",
               "amount": 380000, "term": 60, "purpose": "Equipment purchase", "years": 7, "bureau": 705,
               "revenue": 4_100_000, "growth": 0.08}
        st.download_button("Template JSON", jdump(tpl), file_name="application_template.json",
                           mime="application/json", key="studio_tpl")
        if up is not None and st.button("Validate & run", key="studio_upgo"):
            try:
                payload = json.loads(up.read().decode())
                required = ["company", "sector", "amount", "term", "revenue"]
                missing_keys = [k for k in required if k not in payload]
                if missing_keys:
                    raise ValueError(f"Missing keys: {', '.join(missing_keys)}")
                seed = int(meta_get("seed", 42))
                idx = int(meta_get("gen_counter", 100)) + 1
                meta_set("gen_counter", idx)
                nc = gen_case(seed, idx, "standard")
                rng = random.Random(seed * 1000 + idx)
                base = {**{k: payload.get(k, nc[k]) for k in ("company", "sector", "region", "amount",
                        "term", "purpose", "years", "bureau")},
                        "revenue": payload["revenue"], "growth": payload.get("growth", 0.06),
                        "cogs_pct": 0.58, "opex_pct": 0.23, "ltd": round(payload["revenue"] * 0.22),
                        "cash_pct": 0.11, "inv_pct": 0.09, "concentration": payload.get("concentration", 22),
                        "nsf": payload.get("nsf", 0), "collateral": round(payload["amount"] * 1.25)}
                nc.update({k: base[k] for k in ("company", "sector", "region", "amount", "term",
                                               "purpose", "years", "bureau")})
                nc["docs"] = build_docs(rng, Faker("en_US"), base, nc["flags"])
                nc["created"] = now_iso()
                save_case(nc)
                audit_append(nc["id"], PERSONAS[st.session_state.role], st.session_state.role,
                             "case_uploaded", {"filename": up.name})
                st.session_state.studio_case = nc["id"]
                engine_start(nc["id"], PERSONAS[st.session_state.role], st.session_state.role)
                st.rerun(scope="app")
            except Exception as exc:
                st.error(f"Upload rejected: {exc}")
    if case is None:
        st.warning("No case selected.")
        return
    hdr = st.columns([3, 1.2, 1.2, 1.2, 1.4])
    hdr[0].markdown(f"### {case['company']}")
    hdr[0].caption(f"{case['id']} · {case['sector']} · {case['region']} · {case['purpose']} · proposer {case['requester']}")
    hdr[1].markdown(kpi("Request", money(case["amount"]), f"{case['term']} months", C["gold"]), unsafe_allow_html=True)
    art = current_artifacts(case) or {}
    if "risk" in art:
        hdr[2].markdown(kpi("PD", f"{art['risk']['pd']*100:.2f}%", f"grade {art['risk']['grade']}",
                            grade_color(art["risk"]["grade"])), unsafe_allow_html=True)
    else:
        hdr[2].markdown(kpi("PD", "—", "awaiting Risk stage", C["muted"]), unsafe_allow_html=True)
    hdr[3].markdown(kpi("Manual baseline", f"{manual_baseline_hours(case)} h", "modeled estimate", C["red"]),
                    unsafe_allow_html=True)
    hdr[4].markdown("<div style='padding-top:1.1rem'>" + status_chip(case["status"]) + "</div>",
                    unsafe_allow_html=True)
    if case.get("stale"):
        st.warning("Inputs were edited after the last run — re-run the swarm to refresh the memo.")
    if st.session_state.role in EDIT_ROLES and case["status"] not in ("RUNNING",):
        with st.expander("✎ Adjust request (audited edit)"):
            with st.form(f"edit_{case['id']}"):
                a = st.number_input("Amount ($)", 25000, 2000000, int(case["amount"]), step=5000)
                t = st.slider("Term (months)", 12, 84, int(case["term"]), step=6)
                p = st.text_input("Purpose", case["purpose"])
                if st.form_submit_button("Save edit"):
                    set_case_fields(case["id"], amount=float(a), term=t, purpose=p,
                                    stale=1 if case.get("artifacts") else 0)
                    audit_append(case["id"], PERSONAS[st.session_state.role], st.session_state.role,
                                 "case_edited", {"amount": a, "term": t, "purpose": p})
                    st.toast("Edit saved & audited.")
                    st.rerun(scope="app")
    if case["status"] == "INFO_REQUESTED" and st.session_state.role in EDIT_ROLES:
        if st.button("📥 Mark documents received & re-run", key=f"docs_back_{case['id']}"):
            flags = dict(case["flags"])
            restored = flags.get("missing", [])
            rng = random.Random(hash(case["id"]) % 10**6)
            base = {"company": case["company"], "sector": case["sector"], "region": case["region"],
                    "amount": case["amount"], "term": case["term"], "purpose": case["purpose"],
                    "years": case["years"], "bureau": case["bureau"],
                    "revenue": dval(case["docs"], "D2", "Revenue", 2_000_000), "growth": 0.05,
                    "cogs_pct": 0.58, "opex_pct": 0.23,
                    "ltd": dval(case["docs"], "D4", "Long-term debt", 400_000),
                    "cash_pct": 0.11, "inv_pct": 0.09,
                    "concentration": dval(case["docs"], "D6", "Top customer revenue share", 20),
                    "nsf": 0, "collateral": round(case["amount"] * 1.3)}
            flags["missing"] = []
            docs = build_docs(rng, Faker("en_US"), base, flags)
            set_case_fields(case["id"], flags=flags, docs=docs, status="NEW")
            audit_append(case["id"], PERSONAS[st.session_state.role], st.session_state.role,
                         "documents_received", {"restored": restored})
            engine_start(case["id"], PERSONAS[st.session_state.role], st.session_state.role)
            st.rerun(scope="app")
    st.markdown("---")
    live_run_fragment()
    st.markdown("---")
    studio_artifacts_fragment(case["id"])
    with st.expander("🎬 Demo kit — shareable replay & video"):
        run = engine()["run"]
        trace = (run["trace"] if run and run["case_id"] == case["id"]
                 else build_schedule(case))
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Self-contained live replay (HTML)",
                           replay_html_export(case, trace),
                           file_name=f"replay_{case['id']}.html", mime="text/html", key=f"rp_{case['id']}",
                           help="Opens anywhere, auto-plays the agent timeline with pause / speed / restart.")
        if d2.button("🎞 Render demo GIF", key=f"gif_{case['id']}"):
            with st.spinner("Rendering simulation frames…"):
                st.session_state[f"gifbytes_{case['id']}"] = render_demo_gif(case, trace)
        if st.session_state.get(f"gifbytes_{case['id']}"):
            d3.download_button("⬇ Download demo GIF", st.session_state[f"gifbytes_{case['id']}"],
                               file_name=f"demo_{case['id']}.gif", mime="image/gif", key=f"gifdl_{case['id']}")
        st.caption("The replay HTML auto-plays like a video (offline, no dependencies). The GIF is a shareable animated recording of this run's trace.")


def page_queue() -> None:
    st.markdown("## Work Queue")
    cases = load_cases()
    f = st.columns([2.4, 2.2, 1.8, 1.6])
    q = f[0].text_input("Search", key="q_search", placeholder="company, sector, id…")
    statuses = f[1].multiselect("Status", list(STATUS_LABEL.keys()),
                                format_func=lambda s: STATUS_LABEL[s], key="q_status")
    sectors = f[2].multiselect("Sector", SECTORS + sorted(INELIGIBLE_SECTORS), key="q_sector")
    sort = f[3].selectbox("Sort", ["Newest", "Amount ↓", "Amount ↑", "PD ↑", "Name"], key="q_sort")
    views = meta_get("saved_views", {})
    v = st.columns([2, 1, 1, 3])
    view_pick = v[0].selectbox("Saved view", ["(none)"] + list(views.keys()), key="q_view")
    if view_pick != "(none)" and v[1].button("Apply view", key="q_apply"):
        sv = views[view_pick]
        st.session_state.q_search = sv["q"]
        st.session_state.q_status = sv["statuses"]
        st.session_state.q_sector = sv["sectors"]
        st.session_state.q_sort = sv["sort"]
        st.rerun()
    view_name = v[2].text_input("View name", key="q_viewname", label_visibility="collapsed", placeholder="name this view")
    if v[3].button("💾 Save current view", key="q_saveview") and view_name.strip():
        views[view_name.strip()] = {"q": q, "statuses": statuses, "sectors": sectors, "sort": sort}
        meta_set("saved_views", views)
        st.toast(f"View '{view_name}' saved.")
        st.rerun()
    rows = []
    for c in cases:
        if q and q.lower() not in (c["company"] + c["sector"] + c["id"]).lower():
            continue
        if statuses and c["status"] not in statuses:
            continue
        if sectors and c["sector"] not in sectors:
            continue
        pd_val = c["artifacts"]["risk"]["pd"] if c.get("artifacts") else None
        rows.append({"id": c["id"], "Company": c["company"], "Sector": c["sector"],
                     "Amount": money(c["amount"]), "PD": pd_val,
                     "Grade": grade_of(pd_val) if pd_val is not None else "—",
                     "Status": STATUS_LABEL[c["status"]], "Queued": "▶" if c["queued"] else "",
                     "Created": c["created"][:10], "_amount": c["amount"], "_created": c["created"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        keyfn = {"Newest": ("_created", False), "Amount ↓": ("_amount", False),
                 "Amount ↑": ("_amount", True), "PD ↑": ("PD", True), "Name": ("Company", True)}[sort]
        df = df.sort_values(keyfn[0], ascending=keyfn[1], na_position="last")
    ids_order = df["id"].tolist() if not df.empty else []
    if df.empty:
        st.info("No cases match the current filters — clear a filter or create a new application in the Studio.")
        return
    event = st.dataframe(df.drop(columns=["id", "_amount", "_created"]),
                         use_container_width=True, hide_index=True,
                         on_select="rerun", selection_mode="multi-row", key="q_table",
                         column_config={"PD": st.column_config.NumberColumn(format="%.3f")})
    sel_idx = list(event.selection.rows) if event and hasattr(event, "selection") else []
    sel_ids = [ids_order[i] for i in sel_idx if i < len(ids_order)]
    b = st.columns([1.4, 1.6, 1.6, 1.6, 2.6])
    if b[0].button("📂 Open in Studio", disabled=len(sel_ids) != 1, key="q_open"):
        st.session_state.studio_case = sel_ids[0]
        st.session_state.nav = "Underwriting Studio"
        st.rerun()
    if b[1].button("▶ Queue for autopilot", disabled=not sel_ids, key="q_queue"):
        for cid in sel_ids:
            c = get_case(cid)
            if c["status"] in ("NEW", "INFO_REQUESTED"):
                set_case_fields(cid, queued=1)
                audit_append(cid, PERSONAS[st.session_state.role], st.session_state.role, "case_queued", {})
        st.toast(f"{len(sel_ids)} case(s) queued — autopilot picks them up after the current gate.")
        st.rerun()
    if b[2].button("🗑 Soft-delete", disabled=not sel_ids or st.session_state.role != "Administrator",
                   key="q_del", help="Administrator only; reversible via Undo"):
        for cid in sel_ids:
            if engine()["run"] and engine()["run"]["case_id"] == cid:
                engine_abort("case deleted")
            set_case_fields(cid, deleted=1)
            audit_append(cid, PERSONAS[st.session_state.role], st.session_state.role, "case_soft_deleted", {})
        st.session_state.undo_buffer = sel_ids
        st.toast(f"{len(sel_ids)} case(s) soft-deleted — Undo available in the sidebar.")
        st.rerun()
    if b[3].button("⬇ Export view (CSV)", key="q_csv"):
        st.download_button("Download CSV", df.drop(columns=["_amount", "_created"]).to_csv(index=False),
                           file_name="work_queue.csv", mime="text/csv", key="q_csvdl")
    b[4].caption(f"{len(df)} of {len(cases)} cases · selection: {len(sel_ids)}")
    if sel_ids:
        c = get_case(sel_ids[0])
        with st.expander(f"Quick preview — {c['company']}", expanded=len(sel_ids) == 1):
            p = st.columns(4)
            p[0].markdown(kpi("Request", money(c["amount"]), c["purpose"], C["gold"]), unsafe_allow_html=True)
            p[1].markdown(kpi("Years / Bureau", f"{c['years']}y · {c['bureau']}", "KYC summary", C["blue"]), unsafe_allow_html=True)
            p[2].markdown(kpi("Documents", str(len(c["docs"])), "missing: " + (", ".join(c["flags"].get("missing", [])) or "none"), C["teal"]), unsafe_allow_html=True)
            p[3].markdown("<div style='padding-top:1rem'>" + status_chip(c["status"]) + "</div>", unsafe_allow_html=True)


def page_model_lab() -> None:
    st.markdown("## Model Lab — PD engine & reliability")
    model = get_model()
    k = st.columns(5)
    for col, (a, b, c_, d_) in zip(k, [
        ("Holdout AUROC", f"{model['auroc']:.3f}", f"CI {model['auroc_ci'][0]:.3f}–{model['auroc_ci'][1]:.3f}", C["violet"]),
        ("Brier score", f"{model['brier']:.3f}", "lower is better", C["cyan"]),
        ("Calibration ECE", f"{model['ece']:.3f}", "reliability bins", C["teal"]),
        ("Train time", f"{model['train_seconds']:.2f}s", f"{model['n_train']} train / {model['n_test']} test", C["gold"]),
        ("Version", model["version"].split("-")[0], model["version"], C["blue"]),
    ]):
        col.markdown(kpi(a, b, c_, d_), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    roc = go.Figure()
    roc.add_scatter(x=model["roc"]["fpr"], y=model["roc"]["tpr"], mode="lines",
                    line_color=C["cyan"], name=f"GBM (AUROC {model['auroc']:.3f})")
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=C["muted"]), name="chance")
    roc.update_xaxes(title="False positive rate")
    roc.update_yaxes(title="True positive rate")
    c1.plotly_chart(plot_layout(roc, 320, "ROC — holdout"), use_container_width=True, key="m_roc")
    rel = model["reliability"]
    cal = go.Figure()
    cal.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=C["muted"]), name="perfect")
    cal.add_scatter(x=[r["pred"] for r in rel], y=[r["obs"] for r in rel], mode="lines+markers",
                    line_color=C["gold"], marker=dict(size=[max(6, r["n"] // 6) for r in rel], color=C["amber"]),
                    name="observed (size = n)")
    cal.update_xaxes(title="Predicted PD")
    cal.update_yaxes(title="Observed default rate")
    c2.plotly_chart(plot_layout(cal, 320, "Reliability diagram"), use_container_width=True, key="m_cal")
    c3, c4 = st.columns([2, 3])
    imp = model["importance"]
    ib = go.Figure(go.Bar(x=list(imp.values()), y=list(imp.keys()), orientation="h",
                          marker=dict(color=CHART_COLORS[:len(imp)])))
    c3.plotly_chart(plot_layout(ib, 320, "Split-gain importance"), use_container_width=True, key="m_imp")
    with c4:
        st.markdown("#### Fairness / slice audit (approval rate @ PD < 0.10)")
        sl = pd.DataFrame(model["slices"])
        if not sl.empty:
            base_rate = sl["approval_rate"].mean()
            sl["gap_pp"] = ((sl["approval_rate"] - base_rate) * 100).round(1)
            sl["flag"] = sl["gap_pp"].abs() > 5
            st.dataframe(sl.rename(columns={"auroc": "AUROC", "approval_rate": "Approval rate"})
                         .style.format({"AUROC": "{:.3f}", "Approval rate": "{:.2%}", "gap_pp": "{:+.1f}"}),
                         use_container_width=True, hide_index=True, height=260)
            flagged = sl[sl["flag"]]
            if flagged.empty:
                st.success("No slice deviates more than 5 percentage points from the portfolio mean.")
            else:
                st.warning(f"{len(flagged)} slice(s) exceed the 5pp gap threshold — review before any real-world use. "
                           "Synthetic data can encode generator bias; this check exists to surface it, not to bless it.")
    st.markdown("---")
    t1, t2, t3 = st.columns([2, 2, 3])
    thr = t1.slider("Desk PD threshold", 0.02, 0.30, float(meta_get("pd_threshold", 0.10)), 0.01,
                    key="m_thr", help="Above this PD, new runs recommend conditions + senior countersign.")
    if abs(thr - float(meta_get("pd_threshold", 0.10))) > 1e-9:
        meta_set("pd_threshold", thr)
        audit_append("SYSTEM", PERSONAS[st.session_state.role], st.session_state.role,
                     "threshold_changed", {"pd_threshold": thr})
    outage = t2.toggle("Simulate model outage (new runs use scorecard fallback)",
                       value=st.session_state.get("model_outage", False), key="m_outage")
    st.session_state.model_outage = outage
    if outage:
        t3.markdown(chip("FALLBACK ARMED — scorecard-v1", C["red"], filled=True), unsafe_allow_html=True)
    with st.expander("🔁 Retrain & model card"):
        r1, r2, r3 = st.columns(3)
        rounds = r1.slider("Boosting rounds", 40, 160, int(meta_get("gbm_rounds", 90)), 10, key="m_rounds")
        nport = r2.slider("Portfolio size", 400, 1600, int(meta_get("portfolio_n", 900)), 100, key="m_n")
        if r3.button("Retrain now", type="primary", key="m_retrain"):
            meta_set("gbm_rounds", rounds)
            meta_set("portfolio_n", nport)
            train_pd_model.clear()
            audit_append("SYSTEM", PERSONAS[st.session_state.role], st.session_state.role,
                         "model_retrained", {"rounds": rounds, "n": nport})
            st.rerun()
        st.markdown(f"""
**Model card (draft).** Intended use: demo PD ranking on *synthetic* SME records styled on German Credit /
Lending Club schemas. Out of scope: any real credit decision. Training data: seeded Faker-driven portfolio
(n={model['n_train']+model['n_test']}, seed {model['seed']}); group-free random holdout 25%. Algorithm:
gradient-boosted depth-2 regression stumps, Newton leaf weights, lr 0.12, L2 1.0, 85% row subsample — pure
NumPy, CPU-only, deterministic. Fallback: documented deterministic scorecard (`scorecard-v1`) when the model
is unavailable, with a confidence penalty. Limitations: synthetic label process, no macro variables,
calibration measured only on the generator's distribution; slice gaps must be reviewed before pilots.
Update policy: retrain only via this panel; every retrain is audited.
""")


def page_audit() -> None:
    st.markdown("## Audit Ledger — hash-chained, append-only")
    ok, bad, n = audit_verify()
    top = st.columns([2, 1.4, 1.4, 2])
    top[0].markdown(kpi("Chain status", "VALID ✓" if ok else f"BROKEN @ {bad}", f"{n} records",
                        C["emerald"] if ok else C["red"]), unsafe_allow_html=True)
    if top[1].button("🔐 Verify chain now", type="primary", key="a_verify"):
        ok2, bad2, n2 = audit_verify()
        audit_append("SYSTEM", PERSONAS[st.session_state.role], st.session_state.role,
                     "audit_verified", {"ok": ok2, "first_bad_seq": bad2, "rows": n2})
        if ok2:
            st.success(f"Chain verified: {n2} records, every hash links to its predecessor.")
        else:
            st.error(f"Tampering detected at record {bad2}.")
    if st.session_state.role == "Administrator":
        if top[2].button("🧪 Tamper drill", key="a_tamper", help="Modify one payload OUTSIDE the chain to prove detection"):
            with db() as conn:
                row = conn.execute("SELECT seq,payload FROM audit ORDER BY seq LIMIT 1 OFFSET 3").fetchone()
                if row:
                    meta_set("tamper_backup", {"seq": row["seq"], "payload": row["payload"]})
                    conn.execute("UPDATE audit SET payload=? WHERE seq=?",
                                 (row["payload"].replace("}", ", \"injected\": true}"), row["seq"]))
            st.toast("Drill: one historical payload altered. Verify the chain.")
            st.rerun()
        if meta_get("tamper_backup") and top[3].button("♻ Restore tampered row", key="a_restore"):
            b = meta_get("tamper_backup")
            with db() as conn:
                conn.execute("UPDATE audit SET payload=? WHERE seq=?", (b["payload"], b["seq"]))
            meta_set("tamper_backup", None)
            st.toast("Row restored — chain valid again.")
            st.rerun()
    f = st.columns([2, 2, 1.4])
    actions = f[0].multiselect("Action", sorted({r["action"] for r in audit_tail(1000)}), key="a_actions")
    case_q = f[1].text_input("Case filter", key="a_case", placeholder="LP-…")
    limit = f[2].slider("Rows", 20, 400, 80, 20, key="a_limit")
    with db() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM audit ORDER BY seq DESC LIMIT 800").fetchall()]
    df = pd.DataFrame(rows)
    if not df.empty:
        if actions:
            df = df[df["action"].isin(actions)]
        if case_q:
            df = df[df["case_id"].str.contains(case_q, case=False)]
        df = df.head(limit)
        st.dataframe(df[["seq", "ts", "case_id", "actor", "role", "action", "hash"]]
                     .rename(columns={"hash": "sha256 (chained)"}),
                     use_container_width=True, hide_index=True, height=380)
        e = st.columns(2)
        e[0].download_button("⬇ Ledger CSV", df.to_csv(index=False), file_name="audit_ledger.csv",
                             mime="text/csv", key="a_csv")
        e[1].download_button("⬇ Ledger JSON (full payloads)", jdump(df.to_dict("records")),
                             file_name="audit_ledger.json", mime="application/json", key="a_json")
    else:
        st.info("Ledger empty.")
    st.markdown("#### RBAC matrix (generated from the live policy)")
    matrix = []
    for role in PERSONAS:
        matrix.append({"Role": role, "Persona": PERSONAS[role], "Run swarm": "✓",
                       "Edit case": "✓" if role in EDIT_ROLES else "—",
                       "Approve / Decline": "✓ (not own run)" if role in DECIDE_ROLES else "—",
                       "Verify audit": "✓", "Tamper drill / settings": "✓" if role == "Administrator" else "—",
                       "Inject faults": "—" if role == "Auditor" else "✓"})
    st.dataframe(pd.DataFrame(matrix), use_container_width=True, hide_index=True)
    st.caption("Maker-checker: the persona who launches a run can never approve it — enforced in the decision "
               "function, not only in the UI. Every denial is itself audited.")


def page_control() -> None:
    st.markdown("## Control Room — configuration, data & exports")
    if st.session_state.role != "Administrator":
        st.error("Administrator only.")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Simulation & model settings")
        with st.form("settings_form"):
            seed = st.number_input("World seed", 1, 9999, int(meta_get("seed", 42)))
            speed = st.slider("Default speed (×)", 0.5, 8.0, float(st.session_state.get("speed", 3.0)), 0.5)
            auto = st.toggle("Autopilot default", value=bool(meta_get("autopilot_default", True)))
            retention = st.slider("Audit retention (days, export before purge)", 30, 730,
                                  int(meta_get("retention_days", 365)), 30)
            if st.form_submit_button("Save settings"):
                meta_set("seed", int(seed))
                meta_set("autopilot_default", auto)
                meta_set("retention_days", int(retention))
                st.session_state.speed = speed
                audit_append("SYSTEM", PERSONAS["Administrator"], "Administrator",
                             "settings_saved", {"seed": int(seed), "speed": speed,
                                                "autopilot": auto, "retention_days": int(retention)})
                st.toast("Settings saved & audited.")
        st.markdown("#### Danger zone")
        confirm = st.checkbox("I understand this wipes the local demo database", key="ctl_confirm")
        if st.button("🧨 Reset & reseed world", disabled=not confirm, key="ctl_reset"):
            engine_abort("world reset")
            try:
                DB_PATH.unlink(missing_ok=True)
                for suffix in ("-wal", "-shm"):
                    Path(str(DB_PATH) + suffix).unlink(missing_ok=True)
            except Exception as exc:
                st.error(f"Reset failed: {exc}")
                return
            train_pd_model.clear()
            init_db()
            hero = seed_world(int(seed))
            st.session_state.studio_case = hero
            engine_start(hero, PERSONAS["Analyst"], "Analyst")
            st.toast("World reseeded — featured case is running.")
            st.rerun()
    with c2:
        st.markdown("#### Data card & licences")
        st.markdown("""
- **SME case files** — synthetic, generated in-process with Faker (MIT licence) and seeded NumPy/random
  distributions styled on the *German Credit* (UCI, CC BY 4.0) and *Lending Club* public schemas.
  No real customer data ever touches this app.
- **Credit policy** — self-written for this demo (`POL`, 13 cited lines); not legal or credit advice.
- **PD model** — trained at runtime on the synthetic portfolio; deterministic given the seed.
- **Storage** — local SQLite (`loanpilot_state.db`), WAL mode, hash-chained append-only audit.
- **Privacy** — all names/figures are fabricated; logs contain no real PII; exports are labelled synthetic.
- **Cost** — $0: no API keys, no network calls, CPU-only.
""")
        st.markdown("#### Evidence bundle")
        if st.button("📦 Build evidence bundle", key="ctl_bundle"):
            with st.spinner("Collecting cases, ledger, memos, model card…"):
                st.session_state.bundle = bundle_zip()
        if st.session_state.get("bundle"):
            st.download_button("⬇ Download bundle (ZIP)", st.session_state.bundle,
                               file_name="loanpilot_evidence_bundle.zip", mime="application/zip",
                               key="ctl_bundledl")
        st.markdown("#### Runtime honesty note")
        st.caption("Metrics on every page are computed from the live database and the runtime-trained model. "
                   "Manual-baseline hours and reviewer minutes are documented modeling assumptions "
                   f"({MANUAL_BASE_HOURS}h base + {MANUAL_HOURS_PER_DOC}h/doc + {MANUAL_HOURS_PER_FLAG}h/flag; "
                   f"{HUMAN_REVIEW_MINUTES:.0f} min human review), not measured human trials. "
                   "Agent cycle times are measured virtual-clock seconds at the chosen simulation speed.")


# ----------------------------------------------------------------------------
# Sidebar & main
# ----------------------------------------------------------------------------

def sidebar() -> None:
    with st.sidebar:
        st.markdown(
            "<div class='lp-brand'><div class='mark'>"
            "<svg width='22' height='22' viewBox='0 0 24 24' fill='none'>"
            "<path d='M3 13l8-9 3 4 7-3-6 14-3-5-9-1z' fill='#06121F'/></svg></div>"
            "<div><div class='t1'>LoanPilot</div><div class='t2'>Underwriting Swarm</div></div></div>"
            "<div class='lp-rule'></div>", unsafe_allow_html=True)
        role = st.selectbox("Persona (demo RBAC)", list(PERSONAS.keys()),
                            index=list(PERSONAS.keys()).index(st.session_state.get("role", "Analyst")),
                            format_func=lambda r: f"{r} — {PERSONAS[r]}", key="role_pick")
        if role != st.session_state.get("role"):
            st.session_state.role = role
            audit_append("SYSTEM", PERSONAS[role], role, "persona_switched", {})
        pages = ROLE_PAGES[role]
        nav = st.radio("Navigation", pages, key="nav", label_visibility="collapsed")
        st.markdown("---")
        sidebar_heartbeat()
        st.markdown("##### Simulation controls")
        st.session_state.speed = st.slider("Speed (×)", 0.5, 8.0,
                                           float(st.session_state.get("speed", 3.0)), 0.5, key="sb_speed")
        c = st.columns(2)
        paused = st.session_state.get("paused", False)
        if c[0].button("⏸ Pause" if not paused else "▶ Resume", key="sb_pause"):
            st.session_state.paused = not paused
            st.rerun(scope="app")
        if c[1].button("⏭ Step", key="sb_step", help="Advance to the next trace event"):
            run = engine()["run"]
            if run and not run["done"] and run["idx"] < len(run["schedule"]):
                run["vt"] = run["schedule"][run["idx"]]["t"] + 0.01
                run["last_wall"] = time.perf_counter()
                engine_advance()
            st.rerun(scope="app")
        c2 = st.columns(2)
        if c2[0].button("↻ Restart run", key="sb_restart"):
            run = engine()["run"]
            cid = run["case_id"] if run else st.session_state.get("studio_case")
            if cid:
                engine_abort("manual restart")
                engine_start(cid, PERSONAS[st.session_state.role], st.session_state.role)
            st.rerun(scope="app")
        st.session_state.autopilot = c2[1].toggle("Autopilot", value=bool(st.session_state.get("autopilot", True)),
                                                  key="sb_auto", help="Auto-run queued cases; never auto-approves.")
        meta_set("autopilot_default", st.session_state.autopilot)
        st.markdown("##### Fault injection (live run)")
        inj_disabled = not (engine()["run"] and not engine()["run"]["done"]) or role == "Auditor"
        i = st.columns(3)
        if i[0].button("📄 Doc loss", disabled=inj_disabled, key="sb_doc"):
            engine_inject("doc_loss")
        if i[1].button("⚡ Conflict", disabled=inj_disabled, key="sb_conf"):
            engine_inject("conflict")
        if i[2].button("🔌 Outage", disabled=inj_disabled, key="sb_out"):
            engine_inject("outage")
        if st.session_state.get("undo_buffer"):
            st.markdown("---")
            if st.button(f"↩ Undo delete ({len(st.session_state.undo_buffer)} case(s))", key="sb_undo"):
                for cid in st.session_state.undo_buffer:
                    set_case_fields(cid, deleted=0)
                    audit_append(cid, PERSONAS[st.session_state.role], st.session_state.role,
                                 "case_restored", {})
                st.session_state.undo_buffer = []
                st.toast("Restored.")
                st.rerun(scope="app")
        st.markdown("---")
        ok, _, n = audit_verify()
        st.markdown(chip("audit ✓ " + str(n), C["emerald"] if ok else C["red"])
                    + "&nbsp;" + chip("SYNTHETIC DEMO", C["gold"]), unsafe_allow_html=True)
        st.caption("AI proposes · humans decide · everything audited. No API keys, CPU-only, offline.")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🏦", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_db()
    if "role" not in st.session_state:
        st.session_state.role = "Analyst"
    if "speed" not in st.session_state:
        st.session_state.speed = 3.0
    if "autopilot" not in st.session_state:
        st.session_state.autopilot = bool(meta_get("autopilot_default", True))
    if not meta_get("seeded", False):
        meta_set("pd_threshold", 0.10)
        meta_set("gbm_rounds", 90)
        meta_set("portfolio_n", 900)
        meta_set("gen_counter", 100)
        hero = seed_world(42)
        st.session_state.studio_case = hero
    get_model()
    if "booted" not in st.session_state:
        st.session_state.booted = True
        hero = next((c for c in load_cases() if c["featured"] and c["status"] in ("NEW", "RUNNING")), None)
        if hero:
            st.session_state.studio_case = hero["id"]
            engine_start(hero["id"], PERSONAS["Analyst"], "Analyst")
        st.session_state.nav = "Underwriting Studio"
    engine_advance()
    sidebar()
    nav = st.session_state.get("nav", "Command Deck")
    if nav == "Command Deck":
        page_dashboard()
    elif nav == "Underwriting Studio":
        page_studio()
    elif nav == "Work Queue":
        page_queue()
    elif nav == "Model Lab":
        page_model_lab()
    elif nav == "Audit Ledger":
        page_audit()
    elif nav == "Control Room":
        page_control()
    if st.session_state.get("ev_open"):
        st.session_state.ev_open = False
        evidence_dialog()
    st.markdown("<div class='footnote' style='margin-top:2rem'>LoanPilot Underwriting Swarm · fully synthetic "
                "demonstration · not a credit decision system of record · every consequential action passes a "
                "human maker-checker gate and a hash-chained audit ledger.</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()