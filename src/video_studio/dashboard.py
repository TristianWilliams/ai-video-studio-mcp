"""A simple production dashboard: one static HTML page built from project memory.

Open the file directly, or serve it on localhost so the video players work:
    python -m video_studio dashboard --serve
"""

from __future__ import annotations

import functools
import http.server
import re
import time
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .config import studio_home
from .store import Store

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#667085;--line:#e4e7ec;--accent:#3f5bd8;--ok:#1f8a4c;--warn:#b7791f;--bad:#c23a3a}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:20px 28px;border-bottom:1px solid var(--line);background:var(--card)}h1{margin:0;font-size:20px}
.sub{color:var(--muted)}main{padding:20px 28px;display:grid;gap:18px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-top:12px}.kpi{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 14px}
.kpi b{display:block;font-size:18px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.card h2{margin:0 0 4px;font-size:16px}.row{display:grid;grid-template-columns:minmax(260px,420px) 1fr;gap:18px}
@media(max-width:900px){.row{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}.badge{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}video{width:100%;border-radius:8px;background:#000}
.bar{height:8px;background:var(--line);border-radius:99px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent)}
details summary{cursor:pointer;color:var(--accent);margin-top:8px}.muted{color:var(--muted)}
"""

VERDICT = {"approved": "ok", "approved_with_warnings": "warn", "rejected": "bad"}


def _chart(versions: list[dict], target: float) -> str:
    pts = [(v["number"], v["score"]) for v in versions if v.get("score") is not None]
    if not pts:
        return '<p class="muted">No scores yet.</p>'
    W, H, pad = 360, 120, 26
    xs = [p[0] for p in pts]
    x0, x1 = min(xs), max(max(xs), min(xs) + 1)

    def X(n):
        return pad + (n - x0) / (x1 - x0) * (W - 2 * pad)

    def Y(s):
        return H - pad + 6 - s / 100 * (H - pad - 10)

    poly = " ".join(f"{X(n):.1f},{Y(s):.1f}" for n, s in pts)
    dots = "".join(f'<circle cx="{X(n):.1f}" cy="{Y(s):.1f}" r="3.5" fill="#3f5bd8"><title>v{n}: {s}</title></circle>'
                   f'<text x="{X(n):.1f}" y="{Y(s) - 8:.1f}" font-size="10" text-anchor="middle" fill="#1d2330">{s:.0f}</text>'
                   for n, s in pts)
    ticks = "".join(f'<text x="{X(n):.1f}" y="{H - 4}" font-size="10" text-anchor="middle" fill="#667085">v{n}</text>'
                    for n, _ in pts)
    # Put the target label on the side of the line away from the last score, so they never overlap.
    label_y = Y(target) + 12 if pts[-1][1] >= target else Y(target) - 4
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Quality score by version">'
            f'<line x1="{pad}" x2="{W - pad}" y1="{Y(target):.1f}" y2="{Y(target):.1f}" stroke="#b7791f" '
            f'stroke-dasharray="4 3"/><text x="{W - pad}" y="{label_y:.1f}" font-size="10" text-anchor="end" '
            f'fill="#b7791f">target {target:.0f}</text><polyline points="{poly}" fill="none" stroke="#3f5bd8" '
            f'stroke-width="2"/>{dots}{ticks}</svg>')


def _poster(video: str) -> Path | None:
    """A still preview next to the video (made once, never overwritten), shown before the video loads."""
    out = Path(video).with_name(Path(video).stem + "_poster.jpg")
    if not out.exists():
        try:
            from PIL import Image
            from .media import frame_at, probe
            Image.fromarray(frame_at(video, min(1.0, probe(video)["duration"] / 2), width=640)).save(out, quality=85)
        except Exception:  # a preview is optional
            return None
    return out


def _rel(path: str, home: Path) -> str:
    try:
        return Path(path).resolve().relative_to(home.resolve()).as_posix()
    except ValueError:
        return Path(path).as_uri()


def build_html(store: Store) -> str:
    home = studio_home()
    projects = store.projects()
    spent_all = sum(c["usd"] for c in store.costs())
    cards = []
    for p in projects:
        pid = p["id"]
        versions = store.versions(pid)
        best = next((v for v in versions if v["number"] == p.get("best_version")), versions[-1] if versions else None)
        findings = [f for f in store.findings(pid, best["number"])] if best else []
        open_f = [f for f in findings if f["severity"] != "low"]
        corr = [c for c in store.corrections(pid) if c["status"] != "superseded"][-14:]
        msgs = store.messages(pid, 14)
        spent = store.spent(pid)
        budget = p["budget_usd"] or 0
        pct = 0 if not budget else min(100, spent / budget * 100)
        cls = VERDICT.get(p["status"], "")
        poster = _poster(best["path"]) if best else None
        poster_attr = f' poster="{escape(_rel(str(poster), home))}"' if poster else ""
        video = (f'<video controls preload="{'none' if poster else 'metadata'}"{poster_attr} src="{escape(_rel(best["path"], home))}"></video>'
                 f'<div class="muted">Best: v{best["number"]} - {escape(best.get("note") or "")}</div>') if best else ""
        rows_f = "".join(f"<tr><td class='{ 'bad' if f['severity'] in ('high','critical') else 'warn'}'>{f['severity']}"
                         f"</td><td>{escape(f['agent'])}</td><td>{escape(f['shot_id'] or '-')}</td>"
                         f"<td>{escape(f['message'])}</td></tr>" for f in open_f[:12]) or \
            "<tr><td colspan=4 class='muted'>No open medium or worse issues (see the unverified notes in the report).</td></tr>"
        rows_c = "".join(f"<tr><td>{c['id']}</td><td>{escape(c['action'])}</td><td>{escape(c['shot_id'] or '-')}</td>"
                         f"<td>{escape(c['category'])}</td><td>{escape(c['status'])}</td>"
                         f"<td class='{ {'success': 'ok', 'failed': 'bad'}.get(c['outcome'] or '', '')}'>"
                         f"{escape(c['outcome'] or '-')}</td></tr>" for c in corr) or \
            "<tr><td colspan=6 class='muted'>No corrections yet.</td></tr>"
        rows_m = "".join(f"<tr><td>{m['round']}</td><td>{escape(m['from_agent'])}</td><td>{escape(m['kind'])}</td>"
                         f"<td>{escape(_short(m['content']))}</td></tr>" for m in msgs)
        cards.append(f"""
<section class="card"><h2>{escape(p['title'])} <span class="badge {cls}">{escape(p['status'])}</span></h2>
<div class="sub">{escape(pid)} - {escape(p['aspect'])} - target {p['target_seconds']:.0f}s - quality target {p['quality_target']}
 - max revisions {p['max_revisions']}</div>
<div class="row" style="margin-top:12px"><div>{video}
<p style="margin:10px 0 4px">Spend ${spent:.2f} of ${budget:.2f}</p><div class="bar"><i style="width:{pct:.0f}%"></i></div>
<p style="margin:12px 0 0">Score by version</p>{_chart(versions, p['quality_target'])}</div>
<div><h3 style="margin:0 0 6px;font-size:14px">Open issues in the best version</h3>
<table><tr><th>Severity</th><th>Agent</th><th>Shot</th><th>Issue</th></tr>{rows_f}</table>
<h3 style="margin:14px 0 6px;font-size:14px">Corrections</h3>
<table><tr><th>#</th><th>Action</th><th>Shot</th><th>Problem</th><th>Status</th><th>Outcome</th></tr>{rows_c}</table>
<details><summary>Agent debate (latest)</summary><table><tr><th>Round</th><th>Agent</th><th>Kind</th><th>Content</th></tr>
{rows_m}</table></details></div></div></section>""")
    lessons = "".join(f"<tr><td>{escape(r['category'])}</td><td>{escape(r['action'])}</td><td>{r['successes']}</td>"
                      f"<td>{r['failures']}</td><td>{(r['successes'] / max(1, r['successes'] + r['failures'])):.0%}</td></tr>"
                      for r in store.lessons()) or "<tr><td colspan=5 class='muted'>Nothing learned yet.</td></tr>"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Video Studio dashboard</title><style>{CSS}</style></head><body>
<header><h1>AI Video Studio</h1><div class="sub">Updated {time.strftime('%Y-%m-%d %H:%M')}</div>
<div class="kpis"><div class="kpi"><b>{len(projects)}</b>projects</div>
<div class="kpi"><b>{sum(len(store.versions(p['id'])) for p in projects)}</b>versions</div>
<div class="kpi"><b>${spent_all:.2f}</b>spent (incl. estimates)</div>
<div class="kpi"><b>{len(store.lessons())}</b>learned fix types</div></div></header>
<main>{''.join(cards) or '<section class="card">No projects yet. Use create_project or import_video.</section>'}
<section class="card"><h2>What the studio has learned</h2><p class="sub">Which correction fixed which mistake, across all projects.</p>
<table><tr><th>Mistake</th><th>Fix</th><th>Worked</th><th>Failed</th><th>Rate</th></tr>{lessons}</table></section>
</main></body></html>"""


def _short(content) -> str:
    s = str(content)
    return s if len(s) < 220 else s[:217] + "..."


def write_dashboard(store: Store | None = None) -> Path:
    store = store or Store()
    out = studio_home() / "dashboard.html"
    out.write_text(build_html(store))
    return out


def allowed_file(home: Path, url_path: str) -> Path | None:
    """The file a dashboard URL may serve, or None. Checked on the decoded, resolved path, so
    encoded tricks like %2f..%2f cannot reach the database, logs, settings or other folders."""
    path = unquote(urlsplit(url_path).path)
    if "\\" in path or "\x00" in path:
        return None
    home = home.resolve()
    target = (home / path.lstrip("/")).resolve()
    if not target.is_relative_to(home):
        return None
    parts = target.relative_to(home).parts
    if parts == ("dashboard.html",):
        return target
    if (len(parts) == 4 and parts[0] == "projects" and re.fullmatch(r"\d{8}-[0-9a-f]{6}", parts[1])
            and parts[2] in ("versions", "takes", "originals")
            and (parts[3].endswith(".mp4") or (parts[2] == "versions" and parts[3].endswith("_poster.jpg")))):
        return target
    return None


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serves only the dashboard page and the videos it plays: never the database, logs or settings."""

    def _ok(self) -> bool:
        if allowed_file(Path(self.directory), self.path) is None:
            self.send_error(404)
            return False
        return True

    def do_GET(self):  # noqa: N802 (http.server naming)
        if self._ok():
            super().do_GET()

    def do_HEAD(self):  # noqa: N802
        if self._ok():
            super().do_HEAD()

    def list_directory(self, path):
        self.send_error(404)
        return None


def serve(port: int = 8765) -> None:
    path = write_dashboard()
    handler = functools.partial(_Handler, directory=str(studio_home()))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Dashboard: http://127.0.0.1:{port}/{path.name}  (Ctrl+C to stop)")
        httpd.serve_forever()
