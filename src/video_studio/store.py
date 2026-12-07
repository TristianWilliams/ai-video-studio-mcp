"""Persistent project memory in SQLite.

Everything the studio learns lives here: projects, shots and every take of every
shot, assembled versions, findings, corrections and their outcomes, costs, the
agents' debate log, project history and the global lessons table that records
which correction works for which kind of mistake.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import db_path, projects_dir, redact

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  idea TEXT NOT NULL,
  optimized_prompt TEXT,
  brief_json TEXT,
  style TEXT,
  aspect TEXT NOT NULL DEFAULT '16:9',
  target_seconds REAL NOT NULL DEFAULT 30,
  quality_target INTEGER NOT NULL DEFAULT 80,
  max_revisions INTEGER NOT NULL DEFAULT 3,
  budget_usd REAL NOT NULL DEFAULT 5,
  status TEXT NOT NULL DEFAULT 'new',
  characters_json TEXT NOT NULL DEFAULT '[]',
  post_json TEXT NOT NULL DEFAULT '{}',
  current_version INTEGER,
  best_version INTEGER,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS shots (
  project_id TEXT NOT NULL,
  shot_id TEXT NOT NULL,
  scene INTEGER NOT NULL,
  idx INTEGER NOT NULL,
  description TEXT NOT NULL,
  prompt TEXT NOT NULL,
  duration REAL NOT NULL,
  shot_size TEXT,
  camera TEXT,
  lighting TEXT,
  characters_json TEXT NOT NULL DEFAULT '[]',
  current_take INTEGER,
  regenerable INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (project_id, shot_id)
);
CREATE TABLE IF NOT EXISTS takes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL,
  shot_id TEXT NOT NULL,
  take INTEGER NOT NULL,
  path TEXT NOT NULL,
  source TEXT NOT NULL,
  derived_from INTEGER,
  operation TEXT,
  prompt TEXT,
  cost_usd REAL NOT NULL DEFAULT 0,
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
  project_id TEXT NOT NULL,
  number INTEGER NOT NULL,
  path TEXT NOT NULL,
  parent INTEGER,
  note TEXT,
  takes_json TEXT NOT NULL DEFAULT '{}',
  score REAL,
  subscores_json TEXT,
  report_json TEXT,
  created_at REAL NOT NULL,
  PRIMARY KEY (project_id, number)
);
CREATE TABLE IF NOT EXISTS findings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL,
  version INTEGER,
  agent TEXT NOT NULL,
  shot_id TEXT,
  t_start REAL,
  t_end REAL,
  category TEXT NOT NULL,
  severity TEXT NOT NULL,
  message TEXT NOT NULL,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL,
  version_from INTEGER,
  version_to INTEGER,
  category TEXT NOT NULL,
  action TEXT NOT NULL,
  shot_id TEXT,
  params_json TEXT NOT NULL DEFAULT '{}',
  reason TEXT,
  proposed_by TEXT,
  status TEXT NOT NULL DEFAULT 'proposed',
  outcome TEXT,
  score_before REAL,
  score_after REAL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS costs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT,
  service TEXT NOT NULL,
  operation TEXT NOT NULL,
  units REAL,
  unit TEXT,
  usd REAL NOT NULL,
  estimated INTEGER NOT NULL DEFAULT 1,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL,
  round INTEGER NOT NULL,
  from_agent TEXT NOT NULL,
  to_agent TEXT,
  kind TEXT NOT NULL,
  content_json TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS lessons (
  category TEXT NOT NULL,
  action TEXT NOT NULL,
  successes INTEGER NOT NULL DEFAULT 0,
  failures INTEGER NOT NULL DEFAULT 0,
  total_gain REAL NOT NULL DEFAULT 0,
  updated_at REAL NOT NULL,
  PRIMARY KEY (category, action)
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT,
  level TEXT NOT NULL,
  message TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_findings_proj ON findings(project_id, version);
CREATE INDEX IF NOT EXISTS ix_corr_proj ON corrections(project_id, status);
CREATE INDEX IF NOT EXISTS ix_takes_shot ON takes(project_id, shot_id);
"""

_JSON_COLS = {"brief_json", "characters_json", "post_json", "takes_json", "subscores_json",
              "report_json", "metrics_json", "params_json", "content_json", "meta_json"}


class NotFound(Exception):
    pass


def _row(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    out: dict[str, Any] = {}
    for k in row.keys():
        v = row[k]
        if k in _JSON_COLS:
            try:
                v = json.loads(v) if v else ({} if k != "characters_json" else [])
            except ValueError:
                v = {}
            k = k[:-5]
        out[k] = v
    return out


class Store:
    _lock = threading.RLock()

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else db_path()
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            try:
                yield c
                c.commit()
            finally:
                c.close()

    # ----- projects -----
    def create_project(self, *, title: str, idea: str, style: str | None, aspect: str,
                       target_seconds: float, quality_target: int, max_revisions: int,
                       budget_usd: float) -> dict:
        pid = time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6]
        now = time.time()
        with self.conn() as c:
            c.execute(
                "INSERT INTO projects (id,title,idea,style,aspect,target_seconds,quality_target,"
                "max_revisions,budget_usd,status,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (pid, title, idea, style, aspect, target_seconds, quality_target, max_revisions,
                 budget_usd, "new", now, now))
        for sub in ("takes", "versions", "originals", "reports", "work", "refs"):
            (self.project_dir(pid) / sub).mkdir(parents=True, exist_ok=True)
        self.event(pid, "info", f"Project created: {title}")
        return self.project(pid)

    def project_dir(self, pid: str) -> Path:
        return projects_dir() / pid

    def project(self, pid: str) -> dict:
        with self.conn() as c:
            r = _row(c.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone())
        if not r:
            raise NotFound(f"No project with id '{pid}'. Use create_project or project_memory to list projects.")
        return r

    def projects(self) -> list[dict]:
        with self.conn() as c:
            return [_row(r) for r in c.execute("SELECT * FROM projects ORDER BY created_at DESC")]

    def update_project(self, pid: str, **fields: Any) -> dict:
        if not fields:
            return self.project(pid)
        cols, vals = [], []
        for k, v in fields.items():
            if k in ("brief", "characters", "post"):
                k, v = k + "_json", json.dumps(v)
            cols.append(f"{k}=?")
            vals.append(v)
        cols.append("updated_at=?")
        vals.append(time.time())
        with self.conn() as c:
            c.execute(f"UPDATE projects SET {','.join(cols)} WHERE id=?", (*vals, pid))
        return self.project(pid)

    # ----- shots and takes -----
    def replace_shots(self, pid: str, shots: list[dict]) -> None:
        with self.conn() as c:
            # A shot keeps its clip only if it still describes the same thing; a re-planned shot needs a new one.
            old = {r["shot_id"]: (r["current_take"], r["description"]) for r in
                   c.execute("SELECT shot_id,current_take,description FROM shots WHERE project_id=?", (pid,))}
            c.execute("DELETE FROM shots WHERE project_id=?", (pid,))
            for s in shots:
                take, desc = old.get(s["shot_id"], (None, None))
                keep = take if desc == s.get("description", "") else None
                c.execute(
                    "INSERT INTO shots (project_id,shot_id,scene,idx,description,prompt,duration,shot_size,"
                    "camera,lighting,characters_json,current_take,regenerable) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (pid, s["shot_id"], s.get("scene", 1), s.get("idx", 0), s.get("description", ""),
                     s.get("prompt", ""), float(s.get("duration", 4)), s.get("shot_size"), s.get("camera"),
                     s.get("lighting"), json.dumps(s.get("characters", [])),
                     s.get("current_take", keep), int(s.get("regenerable", 1))))

    def shots(self, pid: str) -> list[dict]:
        with self.conn() as c:
            return [_row(r) for r in c.execute(
                "SELECT * FROM shots WHERE project_id=? ORDER BY scene, idx, shot_id", (pid,))]

    def shot(self, pid: str, shot_id: str) -> dict:
        with self.conn() as c:
            r = _row(c.execute("SELECT * FROM shots WHERE project_id=? AND shot_id=?", (pid, shot_id)).fetchone())
        if not r:
            raise NotFound(f"Project {pid} has no shot '{shot_id}'.")
        return r

    def update_shot(self, pid: str, shot_id: str, **fields: Any) -> None:
        cols, vals = [], []
        for k, v in fields.items():
            if k == "characters":
                k, v = "characters_json", json.dumps(v)
            cols.append(f"{k}=?")
            vals.append(v)
        with self.conn() as c:
            c.execute(f"UPDATE shots SET {','.join(cols)} WHERE project_id=? AND shot_id=?", (*vals, pid, shot_id))

    def add_take(self, pid: str, shot_id: str, *, path: str, source: str, prompt: str | None = None,
                 derived_from: int | None = None, operation: str | None = None, cost_usd: float = 0.0,
                 meta: dict | None = None, make_current: bool = True) -> dict:
        with self.conn() as c:
            n = c.execute("SELECT COALESCE(MAX(take),0)+1 FROM takes WHERE project_id=? AND shot_id=?",
                          (pid, shot_id)).fetchone()[0]
            c.execute(
                "INSERT INTO takes (project_id,shot_id,take,path,source,derived_from,operation,prompt,cost_usd,"
                "meta_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (pid, shot_id, n, path, source, derived_from, operation, prompt, cost_usd,
                 json.dumps(meta or {}), time.time()))
            if make_current:
                c.execute("UPDATE shots SET current_take=? WHERE project_id=? AND shot_id=?", (n, pid, shot_id))
        return self.take(pid, shot_id, n)

    def next_take_number(self, pid: str, shot_id: str) -> int:
        with self.conn() as c:
            return c.execute("SELECT COALESCE(MAX(take),0)+1 FROM takes WHERE project_id=? AND shot_id=?",
                             (pid, shot_id)).fetchone()[0]

    def take(self, pid: str, shot_id: str, take: int) -> dict:
        with self.conn() as c:
            r = _row(c.execute("SELECT * FROM takes WHERE project_id=? AND shot_id=? AND take=?",
                               (pid, shot_id, take)).fetchone())
        if not r:
            raise NotFound(f"Shot {shot_id} has no take {take}.")
        return r

    def takes(self, pid: str, shot_id: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM takes WHERE project_id=?", [pid]
        if shot_id:
            q += " AND shot_id=?"
            a.append(shot_id)
        with self.conn() as c:
            return [_row(r) for r in c.execute(q + " ORDER BY shot_id, take", a)]

    def current_take(self, pid: str, shot_id: str) -> dict | None:
        s = self.shot(pid, shot_id)
        return self.take(pid, shot_id, s["current_take"]) if s["current_take"] else None

    # ----- versions -----
    def add_version(self, pid: str, *, path: str, parent: int | None, note: str, takes: dict) -> dict:
        with self.conn() as c:
            n = c.execute("SELECT COALESCE(MAX(number),0)+1 FROM versions WHERE project_id=?", (pid,)).fetchone()[0]
            c.execute("INSERT INTO versions (project_id,number,path,parent,note,takes_json,created_at) "
                      "VALUES (?,?,?,?,?,?,?)", (pid, n, path, parent, note, json.dumps(takes), time.time()))
            c.execute("UPDATE projects SET current_version=?, updated_at=? WHERE id=?", (n, time.time(), pid))
        return self.version(pid, n)

    def next_version_number(self, pid: str) -> int:
        with self.conn() as c:
            return c.execute("SELECT COALESCE(MAX(number),0)+1 FROM versions WHERE project_id=?", (pid,)).fetchone()[0]

    def version(self, pid: str, number: int | None = None) -> dict:
        if number is None:
            number = self.project(pid)["current_version"]
            if not number:
                raise NotFound(f"Project {pid} has no assembled version yet. Run assemble_version first.")
        with self.conn() as c:
            r = _row(c.execute("SELECT * FROM versions WHERE project_id=? AND number=?", (pid, number)).fetchone())
        if not r:
            raise NotFound(f"Project {pid} has no version {number}.")
        return r

    def versions(self, pid: str) -> list[dict]:
        with self.conn() as c:
            return [_row(r) for r in c.execute("SELECT * FROM versions WHERE project_id=? ORDER BY number", (pid,))]

    def set_version_score(self, pid: str, number: int, score: float, subscores: dict, report: dict) -> None:
        with self.conn() as c:
            c.execute("UPDATE versions SET score=?, subscores_json=?, report_json=? WHERE project_id=? AND number=?",
                      (score, json.dumps(subscores), json.dumps(report), pid, number))

    # ----- findings -----
    def add_findings(self, pid: str, version: int | None, findings: list[dict]) -> None:
        now = time.time()
        with self.conn() as c:
            for f in findings:
                c.execute(
                    "INSERT INTO findings (project_id,version,agent,shot_id,t_start,t_end,category,severity,message,"
                    "metrics_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (pid, version, f["agent"], f.get("shot_id"), f.get("t_start"), f.get("t_end"), f["category"],
                     f["severity"], redact(f["message"]), json.dumps(f.get("metrics", {})), now))

    def findings(self, pid: str, version: int | None = None) -> list[dict]:
        q, a = "SELECT * FROM findings WHERE project_id=?", [pid]
        if version is not None:
            q += " AND version=?"
            a.append(version)
        with self.conn() as c:
            return [_row(r) for r in c.execute(q + " ORDER BY id", a)]

    def clear_findings(self, pid: str, version: int | None) -> None:
        with self.conn() as c:
            if version is None:
                c.execute("DELETE FROM findings WHERE project_id=? AND version IS NULL", (pid,))
            else:
                c.execute("DELETE FROM findings WHERE project_id=? AND version=?", (pid, version))

    # ----- corrections -----
    def add_correction(self, pid: str, version_from: int | None, rec: dict) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO corrections (project_id,version_from,category,action,shot_id,params_json,reason,"
                "proposed_by,status,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (pid, version_from, rec["category"], rec["action"], rec.get("shot_id"),
                 json.dumps(rec.get("params", {})), redact(rec.get("reason", "")), rec.get("proposed_by"),
                 rec.get("status", "proposed"), time.time()))
            return cur.lastrowid

    def corrections(self, pid: str, status: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM corrections WHERE project_id=?", [pid]
        if status:
            q += " AND status=?"
            a.append(status)
        with self.conn() as c:
            return [_row(r) for r in c.execute(q + " ORDER BY id", a)]

    def update_correction(self, cid: int, **fields: Any) -> None:
        cols = [f"{k}=?" for k in fields]
        with self.conn() as c:
            c.execute(f"UPDATE corrections SET {','.join(cols)} WHERE id=?", (*fields.values(), cid))

    # ----- costs and budget -----
    def add_cost(self, pid: str | None, service: str, operation: str, usd: float, *, units: float | None = None,
                 unit: str | None = None, estimated: bool = True) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO costs (project_id,service,operation,units,unit,usd,estimated,created_at) "
                      "VALUES (?,?,?,?,?,?,?,?)", (pid, service, operation, units, unit, usd, int(estimated), time.time()))

    def spent(self, pid: str) -> float:
        with self.conn() as c:
            return float(c.execute("SELECT COALESCE(SUM(usd),0) FROM costs WHERE project_id=?", (pid,)).fetchone()[0])

    def costs(self, pid: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM costs", []
        if pid:
            q += " WHERE project_id=?"
            a.append(pid)
        with self.conn() as c:
            return [_row(r) for r in c.execute(q + " ORDER BY id", a)]

    # ----- debate log -----
    def add_message(self, pid: str, rnd: int, from_agent: str, kind: str, content: dict,
                    to_agent: str | None = None) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO agent_messages (project_id,round,from_agent,to_agent,kind,content_json,created_at) "
                      "VALUES (?,?,?,?,?,?,?)", (pid, rnd, from_agent, to_agent, kind,
                                                 redact(json.dumps(content)), time.time()))

    def messages(self, pid: str, limit: int = 200) -> list[dict]:
        with self.conn() as c:
            rows = [_row(r) for r in c.execute(
                "SELECT * FROM agent_messages WHERE project_id=? ORDER BY id DESC LIMIT ?", (pid, limit))]
        return list(reversed(rows))

    def max_round(self, pid: str) -> int:
        with self.conn() as c:
            return int(c.execute("SELECT COALESCE(MAX(round),0) FROM agent_messages WHERE project_id=?",
                                 (pid,)).fetchone()[0])

    # ----- learning -----
    def record_lesson(self, category: str, action: str, success: bool, gain: float) -> None:
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO lessons (category,action,updated_at) VALUES (?,?,?)",
                      (category, action, time.time()))
            c.execute("UPDATE lessons SET successes=successes+?, failures=failures+?, total_gain=total_gain+?, "
                      "updated_at=? WHERE category=? AND action=?",
                      (int(success), int(not success), gain, time.time(), category, action))

    def lessons(self) -> list[dict]:
        with self.conn() as c:
            return [_row(r) for r in c.execute("SELECT * FROM lessons ORDER BY category, action")]

    def success_rate(self, category: str, action: str) -> tuple[float, int]:
        """Laplace-smoothed success rate and number of trials."""
        with self.conn() as c:
            r = c.execute("SELECT successes, failures FROM lessons WHERE category=? AND action=?",
                          (category, action)).fetchone()
        s, f = (r["successes"], r["failures"]) if r else (0, 0)
        return (s + 1) / (s + f + 2), s + f

    def recurring_mistakes(self, limit: int = 10) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT category, COUNT(*) AS times, COUNT(DISTINCT project_id) AS projects FROM findings "
                "WHERE severity IN ('medium','high','critical') GROUP BY category ORDER BY times DESC LIMIT ?",
                (limit,))]

    # ----- history -----
    def event(self, pid: str | None, level: str, message: str) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO events (project_id,level,message,created_at) VALUES (?,?,?,?)",
                      (pid, level, redact(message), time.time()))

    def events(self, pid: str, limit: int = 100) -> list[dict]:
        with self.conn() as c:
            rows = [dict(r) for r in c.execute(
                "SELECT * FROM events WHERE project_id=? ORDER BY id DESC LIMIT ?", (pid, limit))]
        return list(reversed(rows))
