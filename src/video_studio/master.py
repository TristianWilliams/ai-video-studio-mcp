"""Master Agent: coordinates the ten agents through the production loop.

 1 receive the idea            7 detect mistakes
 2 improve the prompt          8 agents recommend corrections and challenge each other
 3 break into scenes/shots     9 regenerate or edit ONLY the problem shots / audio
 4 agents review the plan     10 re-inspect
 5 generate with a provider   11 repeat until the quality target, the revision limit or the budget
 6 inspect footage and audio  12 deliver the best version with a quality report

Originals, takes and versions are never overwritten; failed fixes are rolled back.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from .agents import ROSTER, Context, Finding, Objection, Recommendation
from .agents.base import SEVERITY_WEIGHT
from .agents.director import compose_prompt
from .agents.improvement import POST_LEVEL, SHOT_LEVEL
from .analysis import Analysis, ShotSpan
from .config import ASPECTS, LIMITS, redact
from .edits import SHOT_OPS, apply_post, concat, conform, shot_op
from .llm import LLM, get_llm
from .log import get_logger
from .media import MediaError, file_sha256, probe, run, scene_cuts
from .providers import ProviderError, ShotRequest, get_provider
from .providers.base import download
from .store import NotFound, Store

log = get_logger("master")
Progress = Callable[[str], None] | None

CHALLENGERS = ("editing", "visual_inspection", "cinematography", "character", "audio", "research")
AUDIO_FIXES = {"normalize_audio", "limit_audio", "declip_audio", "add_music_bed", "highpass_audio"}
AUDIO_CATEGORIES = {"loudness", "true_peak", "clipping", "silence", "audio_jump", "dc_offset", "no_audio", "av_length"}


def _short_title(idea: str, limit: int = 60) -> str:
    """The first sentence of the idea, cut at a word boundary if it is still too long."""
    first = re.split(r"(?<=[.!?])\s", idea.strip(), maxsplit=1)[0]
    if len(first) <= limit:
        return first.rstrip(".")
    return first[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "..."


class StudioError(Exception):
    """A problem the caller can fix (bad input, missing clip, limit reached)."""


class BudgetExceeded(StudioError):
    pass


class Studio:
    def __init__(self, store: Store | None = None, llm: LLM | None = None):
        self.store = store or Store()
        self.llm = llm or get_llm()
        self.agents = {name: cls() for name, cls in ROSTER.items()}
        self._locks: dict[str, threading.RLock] = {}
        self._ctx_cache: dict[tuple[str, int, bool], tuple[Context, dict]] = {}

    # ------------------------------------------------------------------ helpers
    def lock(self, pid: str) -> threading.RLock:
        return self._locks.setdefault(pid, threading.RLock())

    def _ctx(self, pid: str, version: int | None = None, provider: str | None = None) -> Context:
        p = self.store.project(pid)
        v = self.store.version(pid, version) if (version or p["current_version"]) else None
        an = Analysis(v["path"], self._spans(v)) if v else None
        return Context(store=self.store, project=p, shots=self.store.shots(pid), llm=self.llm, version=v,
                       analysis=an, provider=provider or (p.get("post") or {}).get("provider"))

    @staticmethod
    def _spans(v: dict) -> list[ShotSpan] | None:
        order = (v.get("takes") or {}).get("order") or []
        return [ShotSpan(o["shot_id"], o["start"], o["end"], o.get("take")) for o in order] or None

    def _say(self, pid: str, progress: Progress, msg: str) -> None:
        self.store.event(pid, "info", msg)
        log.info("[%s] %s", pid, msg)
        if progress:
            progress(msg)

    @staticmethod
    def _frame(p: dict) -> tuple[int, int]:
        """Output size: an imported video keeps its own resolution; new projects use the aspect preset."""
        frame = (p.get("post") or {}).get("frame")
        if frame and len(frame) == 2:
            return int(frame[0]) // 2 * 2, int(frame[1]) // 2 * 2
        return ASPECTS.get(p["aspect"], ASPECTS["16:9"])

    @staticmethod
    def _fresh(path: Path) -> Path:
        """A path that does not exist yet (adds -2, -3 ... if a stray file is in the way)."""
        k, out = 2, path
        while out.exists():
            out = path.with_name(f"{path.stem}-{k}{path.suffix}")
            k += 1
        return out

    @staticmethod
    def sha256(path: str | Path) -> str:
        return file_sha256(path)

    def _budget_check(self, pid: str, est: float) -> None:
        p = self.store.project(pid)
        spent = self.store.spent(pid)
        if spent + est > p["budget_usd"] + 1e-9:
            raise BudgetExceeded(f"Budget stop: this needs about ${est:.2f} but only ${p['budget_usd'] - spent:.2f} of "
                                 f"the ${p['budget_usd']:.2f} budget is left. Raise budget_usd to continue.")

    # ------------------------------------------------------------- 1. the idea
    def create_project(self, idea: str, title: str | None = None, style: str | None = None, aspect: str = "16:9",
                       target_seconds: float = 30, quality_target: int = 80, max_revisions: int = 3,
                       budget_usd: float = 5.0) -> dict:
        idea = (idea or "").strip()
        if len(idea) < 5:
            raise StudioError("Describe the video idea in at least a few words.")
        if aspect not in ASPECTS:
            raise StudioError(f"aspect must be one of {list(ASPECTS)}")
        target_seconds = float(max(3, min(LIMITS.max_video_seconds, target_seconds)))
        p = self.store.create_project(
            title=(title or _short_title(idea)).strip(), idea=idea[:4000], style=style, aspect=aspect,
            target_seconds=target_seconds, quality_target=int(max(1, min(100, quality_target))),
            max_revisions=int(max(0, min(LIMITS.max_revisions_cap, max_revisions))),
            budget_usd=float(max(0, min(LIMITS.max_budget_usd_cap, budget_usd))))
        return p

    # ------------------------------------------------------ 2. improve prompt
    def optimize_prompt(self, pid: str) -> dict:
        ctx = self._ctx(pid)
        rep = self.agents["director"].optimize(ctx)
        brief = rep.data["brief"]
        self.store.update_project(pid, brief=brief, optimized_prompt=brief["optimized_prompt"], status="briefed")
        self.store.add_message(pid, self.store.max_round(pid) + 1, "director", "brief", brief)
        return {"mode": rep.mode, "note": rep.summary, "brief": brief}

    # ---------------------------------------------------- 3. scenes and shots
    def plan_shots(self, pid: str) -> dict:
        p = self.store.project(pid)
        if not p.get("brief"):
            self.optimize_prompt(pid)
        ctx = self._ctx(pid)
        rep = self.agents["director"].plan(ctx)
        shots = rep.data["shots"][: LIMITS.max_shots]
        self.store.replace_shots(pid, shots)
        cam = self.agents["cinematography"].assign(self._ctx(pid))
        self._apply_patches(pid, cam.patches)
        self._compose_all(pid)
        self.store.update_project(pid, status="planned")
        return {"mode": rep.mode, "note": rep.summary, "shots": self.store.shots(pid)}

    def _apply_patches(self, pid: str, patches: list[dict]) -> int:
        n = 0
        allowed = {"duration", "shot_size", "camera", "lighting", "characters", "description"}
        for pt in patches:
            if pt["field"] in allowed:
                val = pt["value"]
                if pt["field"] == "duration":
                    val = float(max(1.0, min(LIMITS.max_shot_seconds, val)))
                self.store.update_shot(pid, pt["shot_id"], **{pt["field"]: val})
                n += 1
        return n

    def _compose_all(self, pid: str, extra: str = "") -> None:
        p = self.store.project(pid)
        for s in self.store.shots(pid):
            if s.get("regenerable"):
                prompt = compose_prompt(p, s)
                if extra:
                    prompt = prompt.rstrip(".") + ", " + extra + "."
                self.store.update_shot(pid, s["shot_id"], prompt=prompt)

    # ------------------------------------------------------ 4. plan review
    def review_plan(self, pid: str) -> dict:
        if not self.store.shots(pid):
            self.plan_shots(pid)
        rnd = self.store.max_round(pid) + 1
        reports, total_patches = [], 0
        extra = ""
        for name in ("director", "cinematography", "character", "editing", "research"):
            ctx = self._ctx(pid)
            rep = self.agents[name].review_plan(ctx)
            total_patches += self._apply_patches(pid, rep.patches)
            if name == "research" and rep.data.get("prompt_additions"):
                extra = ", ".join(rep.data["prompt_additions"])
            self.store.add_message(pid, rnd, name, "plan_review",
                                   {"summary": rep.summary, "findings": [f.to_dict() for f in rep.findings],
                                    "patches": rep.patches})
            self.store.add_findings(pid, None, [f.to_dict() for f in rep.findings])
            reports.append(rep.to_dict())
        self._compose_all(pid, extra)
        self.store.update_project(pid, status="plan_reviewed")
        return {"round": rnd, "patches_applied": total_patches, "reports": reports, "shots": self.store.shots(pid)}

    def set_character(self, pid: str, name: str, description: str, reference_image: str | None = None) -> dict:
        p = self.store.project(pid)
        name, description = name.strip(), description.strip()
        if not name or not description:
            raise StudioError("A character needs a name and a description.")
        ref = None
        if reference_image:
            src = Path(reference_image).expanduser()
            if not src.is_file():
                raise StudioError(f"Reference image not found: {src}")
            try:
                from PIL import Image
                with Image.open(src) as im:
                    im.verify()
                    fmt = (im.format or "png").lower()
            except Exception as e:
                raise StudioError(f"Reference is not a readable image: {redact(e)}") from e
            slug = re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_")[:40] or "character"
            refs = self.store.project_dir(pid) / "refs"
            ref = self._fresh(refs / f"{slug}.{'jpg' if fmt == 'jpeg' else fmt}")
            if ref.resolve().parent != refs.resolve():
                raise StudioError("Bad character name.")
            shutil.copy2(src, ref)
            ref = str(ref)
        chars = [c for c in p.get("characters") or [] if c["name"].lower() != name.lower()]
        chars.append({"name": name, "description": description, "reference_image": ref})
        self.store.update_project(pid, characters=chars)
        if self.store.shots(pid):
            self._compose_all(pid)
        return {"characters": chars}

    # ------------------------------------------------------------ 5. generate
    def shot_brief(self, pid: str, s: dict) -> dict:
        p = self.store.project(pid)
        w, h = self._frame(p)
        return {"shot_id": s["shot_id"], "prompt": s["prompt"], "negative_prompt": (p.get("brief") or {}).get(
            "negative_prompt", ""), "duration_seconds": s["duration"], "aspect": p["aspect"], "width": w, "height": h,
            "then": f"register_clip(project_id='{pid}', shot_id='{s['shot_id']}', source=<file path or https URL>)"}

    def generate_shots(self, pid: str, provider: str = "local", shot_ids: list[str] | None = None,
                       only_missing: bool = True, progress: Progress = None) -> dict:
        with self.lock(pid):
            if not self.store.shots(pid):
                self.review_plan(pid)
            shots = [s for s in self.store.shots(pid) if (not shot_ids or s["shot_id"] in shot_ids)
                     and (not only_missing or not s.get("current_take"))]
            if provider == "external":
                return {"provider": "external", "generated": [], "waiting_for_clips":
                        [self.shot_brief(pid, s) for s in shots]}
            prov = get_provider(provider)
            ok, why = prov.available()
            if not ok:
                raise StudioError(f"Provider '{provider}' is not ready: {why}")
            total = sum(prov.estimate_cost(s["duration"]) for s in shots)
            self._budget_check(pid, total)
            done, failed = [], []
            for s in shots:
                self._say(pid, progress, f"Generating {s['shot_id']} with {provider}")
                try:
                    done.append(self._generate_one(pid, s, provider))
                except BudgetExceeded as e:
                    failed.append({"shot_id": s["shot_id"], "error": redact(e)})
                    break
                except Exception as e:  # one bad shot or response must not lose the shots already paid for
                    failed.append({"shot_id": s["shot_id"], "error": redact(e)})
                    self.store.event(pid, "error", redact(f"{s['shot_id']}: {e}"))
            post = self.store.project(pid).get("post") or {}
            self.store.update_project(pid, post={**post, "provider": provider}, status="generated")
            return {"provider": provider, "generated": done, "failed": failed,
                    "spent_usd": round(self.store.spent(pid), 4)}

    def _generate_one(self, pid: str, s: dict, provider: str, prompt: str | None = None,
                      prompt_addition: str = "") -> dict:
        prov = get_provider(provider)
        ok, why = prov.available()
        if not ok:
            raise ProviderError(why)
        est = prov.estimate_cost(s["duration"])
        self._budget_check(pid, est)
        p = self.store.project(pid)
        w, h = self._frame(p)
        text = prompt or s.get("prompt") or compose_prompt(p, s)
        if prompt_addition and prompt_addition.lower() not in text.lower():
            text = text.rstrip(".") + ", " + prompt_addition + "."
        n = self.store.next_take_number(pid, s["shot_id"])
        out = self._fresh(self.store.project_dir(pid) / "takes" / f"{s['shot_id']}_t{n}.mp4")
        ref = next((c["reference_image"] for c in p.get("characters") or []
                    if c.get("reference_image") and c["name"] in (s.get("characters") or [])), None)
        req = ShotRequest(shot_id=s["shot_id"], prompt=text, duration=s["duration"], width=w, height=h,
                          aspect=p["aspect"], negative_prompt=(p.get("brief") or {}).get("negative_prompt", ""),
                          reference_image=ref, seed=int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 9973,
                          title=s.get("description", ""),
                          camera_note=", ".join(x for x in (s.get("shot_size"), s.get("camera")) if x))
        try:
            res = prov.generate(req, out)
        except ProviderError as e:
            if e.billed_usd:  # the job was accepted before it failed: count the likely charge
                self.store.add_cost(pid, prov.name, f"generate {s['shot_id']} (failed after the job started)",
                                    e.billed_usd, units=s["duration"], unit="s", estimated=True)
            raise
        if prov.paid or res.cost_usd:  # record before checking the file: a bad clip is still paid for
            self.store.add_cost(pid, prov.name, f"generate {s['shot_id']}", res.cost_usd, units=s["duration"],
                                unit="s", estimated=res.estimated_cost)
        probe(res.path)  # must be a real, decodable video
        take = self.store.add_take(pid, s["shot_id"], path=res.path, source=prov.name, prompt=text,
                                   cost_usd=res.cost_usd, meta=res.meta)
        if text != s.get("prompt"):
            self.store.update_shot(pid, s["shot_id"], prompt=text)
        return {"shot_id": s["shot_id"], "take": take["take"], "path": res.path, "cost_usd": res.cost_usd,
                "estimated_cost": res.estimated_cost}

    def register_clip(self, pid: str, shot_id: str, source: str) -> dict:
        with self.lock(pid):
            s = self.store.shot(pid, shot_id)
            n = self.store.next_take_number(pid, shot_id)
            out = self._fresh(self.store.project_dir(pid) / "takes" / f"{shot_id}_t{n}.mp4")
            if source.startswith(("http://", "https://")):
                download(source, out)
            else:
                src = Path(source).expanduser()
                if not src.is_file():
                    raise StudioError(f"Clip not found: {src}")
                shutil.copy2(src, out)  # the caller's file is never modified
            try:
                info = probe(out)
            except MediaError as e:
                out.unlink(missing_ok=True)
                raise StudioError(f"That file is not a usable video: {e}") from e
            take = self.store.add_take(pid, shot_id, path=str(out), source="external", prompt=s.get("prompt"),
                                       meta={"from": source if source.startswith("http") else Path(source).name})
            return {"shot_id": shot_id, "take": take["take"], "duration": info["duration"],
                    "resolution": f"{info['width']}x{info['height']}", "has_audio": info["has_audio"]}

    def import_video(self, source: str, title: str | None = None, quality_target: int = 80,
                     max_revisions: int = 3, budget_usd: float = 1.0) -> dict:
        """Bring in an existing video: the original is kept read-only; segments become editable shots."""
        tmp_dir = Path(self.store.project_dir("_incoming"))
        tmp_dir.mkdir(parents=True, exist_ok=True)
        if source.startswith(("http://", "https://")):
            src = download(source, tmp_dir / f"import_{int(time.time())}.mp4")
        else:
            src = Path(source).expanduser()
            if not src.is_file():
                raise StudioError(f"Video not found: {src}")
        info = probe(src)
        if info["duration"] > LIMITS.max_video_seconds:
            raise StudioError(f"Video is {info['duration']:.0f}s; the limit is {LIMITS.max_video_seconds:.0f}s.")
        ratio = info["width"] / max(1, info["height"])
        aspect = min(ASPECTS, key=lambda a: abs(ASPECTS[a][0] / ASPECTS[a][1] - ratio))
        p = self.create_project(f"Imported video: {title or src.name}", title=title or src.stem, aspect=aspect,
                                target_seconds=max(3, info["duration"]), quality_target=quality_target,
                                max_revisions=max_revisions, budget_usd=budget_usd)
        pid = p["id"]
        orig = self._fresh(self.store.project_dir(pid) / "originals" / src.name)
        shutil.copy2(src, orig)
        orig.chmod(0o444)
        orig_sha = self.sha256(orig)
        if src.parent == tmp_dir:
            src.unlink(missing_ok=True)
        cuts = [c for c in scene_cuts(orig) if 1.0 <= c <= info["duration"] - 1.0]
        bounds, last = [0.0], 0.0
        for c in cuts:
            if c - last >= 1.0:
                bounds.append(c)
                last = c
        bounds.append(info["duration"])
        shots, order = [], []
        for i in range(len(bounds) - 1):
            sid = f"s{i + 1:02d}"
            a, b = bounds[i], bounds[i + 1]
            shots.append({"shot_id": sid, "scene": 1, "idx": i, "description": f"Imported segment {a:.2f}-{b:.2f}s",
                          "prompt": "", "duration": round(b - a, 3), "regenerable": 0})
        self.store.replace_shots(pid, shots)
        for i, s in enumerate(shots):
            a, b = bounds[i], bounds[i + 1]
            out = self.store.project_dir(pid) / "takes" / f"{s['shot_id']}_t1.mp4"
            run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{a:.3f}", "-i", str(orig),
                 "-t", f"{b - a:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "192k", str(out)])
            self.store.add_take(pid, s["shot_id"], path=str(out), source="imported", meta={"from": [a, b]})
            order.append({"shot_id": s["shot_id"], "take": 1, "start": round(a, 3), "end": round(b, 3)})
        self.store.add_version(pid, path=str(orig), parent=None, note="Original import (untouched)",
                               takes={"order": order, "post": {}, "original": True, "sha256": orig_sha})
        self.store.update_project(pid, status="imported",
                                  post={"provider": None, "frame": [info["width"], info["height"]],
                                        "originals": {orig.name: orig_sha}})
        return {"project": self.store.project(pid), "shots": len(shots), "original": str(orig), "probe": info}

    # ------------------------------------------------------------ assembly
    def assemble(self, pid: str, note: str = "", parent: int | None = None, progress: Progress = None) -> dict:
        with self.lock(pid):
            p = self.store.project(pid)
            shots = self.store.shots(pid)
            if not shots:
                raise StudioError("No shots planned yet. Run plan_shots first.")
            missing = [s for s in shots if not s.get("current_take")]
            if missing:
                raise StudioError("These shots have no clip yet: " + ", ".join(s["shot_id"] for s in missing)
                                  + ". Generate them or register_clip.")
            w, h = self._frame(p)
            post = p.get("post") or {}
            n = self.store.next_version_number(pid)
            work = self.store.project_dir(pid) / "work"
            cache = work / "conformed"
            cache.mkdir(parents=True, exist_ok=True)
            clips, used = [], []
            for s in shots:
                t = self.store.take(pid, s["shot_id"], s["current_take"])
                c = cache / f"{s['shot_id']}_t{t['take']}_{w}x{h}.mp4"
                if not c.exists():
                    self._say(pid, progress, f"Conforming {s['shot_id']} take {t['take']}")
                    conform(Path(t["path"]), c, w, h)
                clips.append(c)
                used.append((s["shot_id"], t["take"]))
            joined = work / f"v{n}_joined_{int(time.time() * 1000)}.mp4"
            transition = post.get("transition", "cut")
            joined, spans = concat(clips, joined, transition=transition)
            out = self._fresh(self.store.project_dir(pid) / "versions" / f"v{n}.mp4")
            apply_post(joined, out, post, work)
            joined.unlink(missing_ok=True)
            order = [{"shot_id": sid, "take": tk, "start": a, "end": b} for (sid, tk), (a, b) in zip(used, spans)]
            v = self.store.add_version(pid, path=str(out), parent=parent or p.get("current_version"),
                                       note=note or "Assembled", takes={"order": order, "post": post,
                                                                        "transition": transition,
                                                                        "sha256": self.sha256(out)})
            self._say(pid, progress, f"Assembled version {v['number']}")
            return {"version": v["number"], "path": str(out), "duration": probe(out)["duration"], "order": order}

    # ---------------------------------------------------- 6-7. inspect + score
    def inspect(self, pid: str, version: int | None = None, semantic: bool = True, use_cache: bool = True) -> dict:
        p = self.store.project(pid)
        vnum = version or p.get("current_version")
        if not vnum:
            raise StudioError("Nothing to inspect yet: assemble a version first.")
        key = (pid, vnum, bool(semantic))
        if use_cache and key in self._ctx_cache:
            return self._ctx_cache[key][1]
        ctx = self._ctx(pid, vnum)
        reports = [self.agents["visual_inspection"].inspect(ctx, semantic=semantic)]
        for name in ("audio", "editing", "cinematography", "character"):
            reports.append(self.agents[name].inspect(ctx))
        findings: list[Finding] = [f for r in reports for f in r.findings]
        ctx.findings = findings
        qc = self.agents["quality_control"].score(ctx, findings)
        self.store.clear_findings(pid, vnum)
        self.store.add_findings(pid, vnum, [f.to_dict() for f in findings])
        summary = ctx.analysis.summary()
        report = {"version": vnum, "score": qc.score, "qc": qc.data, "analysis": summary,
                  "agents": [{"agent": r.agent, "mode": r.mode, "summary": r.summary, "score": r.score} for r in reports],
                  "semantic_checked": ctx.semantic_checked}
        # Best = highest score; on a tie, fewer/milder open issues; then the newer version.
        weight = sum(SEVERITY_WEIGHT.get(f.severity, 0) for f in findings)
        report["issue_weight"] = weight
        self.store.set_version_score(pid, vnum, qc.score, qc.data["subscores"], report)
        best = p.get("best_version")
        if best and best != vnum:
            bv = self.store.version(pid, best)
            key_best = (bv.get("score") or 0, -((bv.get("report") or {}).get("issue_weight", 1e9)), best)
        else:
            key_best = None
        if key_best is None or (qc.score, -weight, vnum) > key_best:
            self.store.update_project(pid, best_version=vnum)
        (self.store.project_dir(pid) / "reports" / f"v{vnum}_report.json").write_text(json.dumps(
            {**report, "findings": [f.to_dict() for f in findings]}, indent=2, default=str))
        result = {"version": vnum, "score": qc.score, "subscores": qc.data["subscores"],
                  "weakest_areas": qc.data["weakest_areas"], "unverified": qc.data["unverified"],
                  "caps": qc.data["caps"], "open_issues": qc.data["open_issues"],
                  "findings": [f.to_dict() for f in findings], "agents": report["agents"], "analysis": summary}
        self._ctx_cache[key] = (ctx, result)
        while len(self._ctx_cache) > 8:  # decoded frames are large: keep only recent inspections
            self._ctx_cache.pop(next(iter(self._ctx_cache)))
        return result

    # ------------------------------------------- 8. recommend + challenge
    def recommend(self, pid: str, provider: str | None = None, free_only: bool = False) -> dict:
        with self.lock(pid):
            p = self.store.project(pid)
            vnum = p.get("current_version")
            if not vnum:
                raise StudioError("Nothing to improve yet: assemble a version first.")
            self.inspect(pid, vnum)
            ctx = self._ctx_cache[(pid, vnum, True)][0]
            ctx.project = self.store.project(pid)
            ctx.shots = self.store.shots(pid)
            if provider:
                ctx.provider = provider
            rep = self.agents["improvement"].recommend(ctx, ctx.findings)
            rnd = self.store.max_round(pid) + 1
            self.store.add_message(pid, rnd, "improvement", "proposal",
                                   {"mode": rep.mode, "recommendations": [r.to_dict() for r in rep.recommendations],
                                    "skipped": rep.data.get("skipped", [])})
            failed = {(c["category"], c["shot_id"], c["action"]) for c in self.store.corrections(pid)
                      if c["outcome"] == "failed"}
            for old in self.store.corrections(pid, "approved"):
                self.store.update_correction(old["id"], status="superseded")
            approved, rejected, seen_shots = [], [], set()
            for rec in rep.recommendations:
                if free_only and rec.est_cost > 0:
                    continue
                final, why, budget_veto = self._debate(ctx, rnd, rec, failed)
                if final is not None and free_only and final.est_cost > 0:
                    final, why, budget_veto = None, "polish round allows free fixes only", False
                if final is None:
                    cid = self.store.add_correction(pid, vnum, {**rec.to_dict(), "status": "rejected",
                                                                "reason": f"{rec.reason} | rejected: {why}"})
                    rejected.append({"id": cid, **rec.to_dict(), "rejected_because": why, "over_budget": budget_veto})
                    continue
                if final.action in SHOT_LEVEL and final.shot_id in seen_shots:
                    continue
                if any(a["action"] == final.action and a["shot_id"] == final.shot_id for a in approved):
                    continue  # the same fix twice in one round (e.g. two findings led to it)
                if final.action in SHOT_LEVEL:
                    seen_shots.add(final.shot_id)
                cid = self.store.add_correction(pid, vnum, {**final.to_dict(), "status": "approved"})
                approved.append({"id": cid, **final.to_dict()})
            clipping = any(f.category == "clipping" and f.severity != "low" for f in ctx.findings)
            needs_declip = (clipping and not (ctx.project.get("post") or {}).get("declip")
                            and any(a["action"] == "normalize_audio" for a in approved)
                            and not any(a["action"] == "declip_audio" for a in approved))
            if needs_declip and any(k[2] == "declip_audio" for k in failed):
                # Declip already failed here, so audio's condition cannot be met: hold back the loudness fix
                # rather than make the clipped peaks louder or retry a fix that did not work.
                why = "declip_audio failed earlier; normalising clipped audio would make the distortion louder"
                for a in [a for a in approved if a["action"] == "normalize_audio"]:
                    approved.remove(a)
                    self.store.update_correction(a["id"], status="rejected",
                                                 reason=redact(f"{a['reason']} | rejected: {why}"))
                    rejected.append({**a, "status": "rejected", "rejected_because": why, "over_budget": False})
                self.store.add_message(pid, rnd, "master", "decision",
                                       {"held_back": "normalize_audio", "because": why})
            elif needs_declip:
                # Audio's condition for accepting the loudness fix: repair clipped peaks in the same round.
                dec = Recommendation("declip_audio", "clipping", "Required with normalize_audio: repair clipped "
                                     "peaks first so normalising does not make the distortion louder", "audio",
                                     severity="medium")
                cid = self.store.add_correction(pid, vnum, {**dec.to_dict(), "status": "approved"})
                approved.append({"id": cid, **dec.to_dict()})
                self.store.add_message(pid, rnd, "master", "decision",
                                       {"added": dec.to_dict(), "because": "audio's condition for normalising"})
            debate = [m for m in self.store.messages(pid) if m["round"] == rnd]
            return {"version": vnum, "round": rnd, "mode": rep.mode, "approved": approved, "rejected": rejected,
                    "skipped": rep.data.get("skipped", []),
                    "debate": [{"from": m["from_agent"], "kind": m["kind"], "content": m["content"]} for m in debate]}

    def _debate(self, ctx: Context, rnd: int, rec: Recommendation, failed: set) -> tuple[Recommendation | None, str, bool]:
        pid = ctx.project["id"]
        objections: list[Objection] = []
        for name in CHALLENGERS:
            if name == rec.proposed_by:
                continue
            o = self.agents[name].challenge(rec, ctx)
            if o:
                objections.append(o)
                self.store.add_message(pid, rnd, name, "challenge", {"target": rec.to_dict(), **o.to_dict()},
                                       to_agent=rec.proposed_by)
        budget = self._budget_objection(ctx, rec)
        if budget:
            objections.append(budget)
            self.store.add_message(pid, rnd, "master", "challenge", {"target": rec.to_dict(), **budget.to_dict()})
        if not objections:
            self.store.add_message(pid, rnd, "master", "decision", {"accepted": rec.to_dict()})
            return rec, "", False
        for o in objections:
            alt = o.alternative
            if alt is None:
                continue
            if (alt.category, alt.shot_id, alt.action) in failed:
                continue
            if alt.action == "regenerate_shot":
                shot = ctx.shot(alt.shot_id)
                if not shot or not shot.get("regenerable") or not ctx.provider:
                    continue
                if ctx.provider != "external":
                    alt.est_cost = get_provider(ctx.provider).estimate_cost(shot["duration"])
                alt.params.setdefault("provider", ctx.provider)
                if self._budget_objection(ctx, alt):
                    continue
            alt.priority = rec.priority
            self.store.add_message(pid, rnd, "master", "decision",
                                   {"replaced": rec.to_dict(), "with": alt.to_dict(), "because": o.reason, "by": o.by})
            return alt, "", False
        vetoes = [o for o in objections if o.veto]
        if vetoes:
            why = "; ".join(f"{o.by}: {o.reason}" for o in vetoes)
            self.store.add_message(pid, rnd, "master", "decision", {"rejected": rec.to_dict(), "because": why})
            return None, why, any(o.by == "master" for o in vetoes)
        self.store.add_message(pid, rnd, "master", "decision",
                               {"accepted_over_objection": rec.to_dict(),
                                "objections": [o.reason for o in objections]})
        return rec, "", False

    def _budget_objection(self, ctx: Context, rec: Recommendation) -> Objection | None:
        if rec.action == "regenerate_shot" and rec.est_cost > ctx.remaining_budget() + 1e-9:
            return Objection("master", f"Would cost about ${rec.est_cost:.2f}; only ${ctx.remaining_budget():.2f} "
                             "budget left.", veto=True)
        return None

    # ---------------------------------------------------- 9. apply fixes
    def apply(self, pid: str, correction_ids: list[int] | None = None, progress: Progress = None) -> dict:
        with self.lock(pid):
            p = self.store.project(pid)
            corrs = [c for c in self.store.corrections(pid, "approved")
                     if not correction_ids or c["id"] in correction_ids]
            if not corrs:
                return {"applied": [], "new_version": None, "message": "No approved corrections to apply."}
            post = dict(p.get("post") or {})
            v_from = p.get("current_version")
            old_post = p.get("post") or {}  # state before any fix runs, for the undo below
            old_takes = {s["shot_id"]: s["current_take"] for s in self.store.shots(pid)}
            applied, waiting, errors = [], [], []
            for c in corrs:
                try:
                    if c["action"] in SHOT_OPS:
                        cur = self.store.current_take(pid, c["shot_id"])
                        n = self.store.next_take_number(pid, c["shot_id"])
                        dst = self._fresh(self.store.project_dir(pid) / "takes" / f"{c['shot_id']}_t{n}.mp4")
                        self._say(pid, progress, f"{c['action']} on {c['shot_id']}")
                        shot_op(Path(cur["path"]), dst, c["action"], c["params"])
                        self.store.add_take(pid, c["shot_id"], path=str(dst), source="edit", derived_from=cur["take"],
                                            operation=c["action"], prompt=cur.get("prompt"), meta={"params": c["params"]})
                    elif c["action"] == "regenerate_shot":
                        prov = c["params"].get("provider") or post.get("provider")
                        shot = self.store.shot(pid, c["shot_id"])
                        if prov in (None, "external"):
                            b = self.shot_brief(pid, shot)
                            if c["params"].get("prompt_addition"):
                                b["prompt"] = b["prompt"].rstrip(".") + ", " + c["params"]["prompt_addition"] + "."
                            waiting.append(b)
                            self.store.update_correction(c["id"], status="waiting_for_clip")
                            continue
                        self._say(pid, progress, f"Regenerating {c['shot_id']} with {prov}")
                        self._generate_one(pid, shot, prov, prompt=c["params"].get("prompt"),
                                           prompt_addition=c["params"].get("prompt_addition", ""))
                    elif c["action"] in POST_LEVEL:
                        key = {"normalize_audio": ("normalize_lufs", c["params"].get("lufs", -14.0)),
                               "limit_audio": ("limiter", True), "declip_audio": ("declip", True),
                               "add_music_bed": ("music_bed_db", c["params"].get("db", -28)),
                               "crossfade_transitions": ("transition", "fade"), "highpass_audio": ("highpass", True),
                               "reassemble": (None, None)}[c["action"]]
                        if key[0]:
                            post[key[0]] = key[1]
                    else:
                        raise StudioError(f"Unknown action {c['action']}")
                    self.store.update_correction(c["id"], status="applied")
                    applied.append(c)
                except (MediaError, ProviderError, StudioError) as e:
                    self.store.update_correction(c["id"], status="failed_to_apply", outcome="error",
                                                 reason=f"{c['reason']} | error: {redact(e)}")
                    errors.append({"id": c["id"], "action": c["action"], "shot_id": c["shot_id"], "error": redact(e)})
            self.store.update_project(pid, post=post)
            new = None
            if applied:
                note = "Fixes: " + ", ".join(f"{c['action']}" + (f"({c['shot_id']})" if c["shot_id"] else "")
                                             for c in applied)
                try:
                    new = self.assemble(pid, note=note[:300], parent=v_from, progress=progress)["version"]
                except (MediaError, StudioError) as e:
                    # The fixes could not be put together: undo them so the project stays assemblable.
                    self.store.update_project(pid, post=old_post)
                    for sid, tk in old_takes.items():
                        self.store.update_shot(pid, sid, current_take=tk)
                    for c in applied:
                        self.store.update_correction(c["id"], status="failed_to_apply", outcome="error",
                                                     reason=f"{c['reason']} | assembly error: {redact(e)}")
                        errors.append({"id": c["id"], "action": c["action"], "shot_id": c["shot_id"],
                                       "error": redact(e)})
                    applied = []
                score_before = (self.store.version(pid, v_from) or {}).get("score") if v_from else None
                for c in applied:
                    self.store.update_correction(c["id"], version_to=new, score_before=score_before)
            return {"applied": [{"id": c["id"], "action": c["action"], "shot_id": c["shot_id"]} for c in applied],
                    "waiting_for_clips": waiting, "errors": errors, "new_version": new, "from_version": v_from}

    # -------------------------------------------- 10-11. evaluate + learn
    def evaluate(self, pid: str, v_from: int, v_to: int) -> dict:
        if self.store.version(pid, v_from).get("score") is None:
            self.inspect(pid, v_from)  # without a baseline every old problem would look new
        res = self.inspect(pid, v_to)
        before = self.store.version(pid, v_from).get("score") or 0
        after = res["score"]
        after_f = self.store.findings(pid, v_to)
        prev_order = {o["shot_id"]: o["take"] for o in (self.store.version(pid, v_from).get("takes") or {}).get("order", [])}
        prev_post = (self.store.version(pid, v_from).get("takes") or {}).get("post") or {}
        outcomes, rolled_back = [], []
        post = dict(self.store.project(pid).get("post") or {})
        # Problems that were not there before: a fix that causes one has failed, even if its own problem is gone.
        before_keys = {(f["category"], f["shot_id"]) for f in self.store.findings(pid, v_from) if f["severity"] != "low"}
        new_keys = {(f["category"], f["shot_id"]) for f in after_f if f["severity"] != "low"} - before_keys
        for c in self.store.corrections(pid, "applied"):
            if c["version_to"] != v_to:
                continue
            still = [f for f in after_f if f["category"] == c["category"] and
                     (c["shot_id"] is None or f["shot_id"] == c["shot_id"]) and f["severity"] != "low"]
            if c["shot_id"]:
                caused = sorted(k[0] for k in new_keys if k[1] == c["shot_id"])
            elif c["action"] in AUDIO_FIXES:
                caused = sorted(k[0] for k in new_keys if k[0] in AUDIO_CATEGORIES)
            else:
                caused = sorted(k[0] for k in new_keys)
            success = not still and not caused and after >= before - 0.5
            self.store.update_correction(c["id"], outcome="success" if success else "failed", score_after=after,
                                         status="evaluated",
                                         **({"reason": f"{c['reason']} | caused new problem: {', '.join(caused)}"}
                                            if caused else {}))
            self.store.record_lesson(c["category"], c["action"], success, after - before)
            outcomes.append({"id": c["id"], "action": c["action"], "shot_id": c["shot_id"], "category": c["category"],
                             "outcome": "success" if success else "failed"})
            if not success:
                if c["action"] in SHOT_LEVEL and c["shot_id"] in prev_order:
                    self.store.update_shot(pid, c["shot_id"], current_take=prev_order[c["shot_id"]])
                    rolled_back.append(c["shot_id"])
                elif c["action"] in SHOT_LEVEL:
                    self.store.event(pid, "warning", f"{c['shot_id']} had no take in v{v_from}; kept the new take")
                elif c["action"] in POST_LEVEL:
                    key = {"normalize_audio": "normalize_lufs", "limit_audio": "limiter", "declip_audio": "declip",
                           "add_music_bed": "music_bed_db", "crossfade_transitions": "transition",
                           "highpass_audio": "highpass"}.get(c["action"])
                    if key:
                        if key in prev_post:
                            post[key] = prev_post[key]
                        else:
                            post.pop(key, None)
                        rolled_back.append(c["action"])
        self.store.update_project(pid, post=post)
        current = None
        if rolled_back:
            # The database is rolled back; now make the working video match it, so the next round
            # does not inspect and build on a file that still contains the rejected fix.
            takes = {s["shot_id"]: s["current_take"] for s in self.store.shots(pid)}
            meta = ("provider", "frame", "originals")  # bookkeeping keys, not edits
            same_post = {k: v for k, v in post.items() if k not in meta} == \
                {k: v for k, v in prev_post.items() if k not in meta}
            if takes == prev_order and same_post:
                self.store.update_project(pid, current_version=v_from)  # every fix failed: back to v_from
                current = v_from
            else:
                try:
                    current = self.assemble(pid, note="Kept the fixes that worked; rolled back " +
                                            ", ".join(rolled_back), parent=v_to)["version"]
                except (MediaError, StudioError) as e:
                    # Could not build the mixed version: undo the whole round and go back to v_from.
                    for sid, tk in prev_order.items():
                        self.store.update_shot(pid, sid, current_take=tk)
                    self.store.update_project(pid, current_version=v_from,
                                              post={**prev_post, **{k: post[k] for k in meta if k in post}})
                    self.store.event(pid, "error", redact(f"re-assembly after rollback failed, round undone: {e}"))
                    current = v_from
        self.store.event(pid, "info", f"v{v_from} {before} -> v{v_to} {after}; {len(outcomes)} fixes evaluated, "
                         f"{len(rolled_back)} rolled back" + (f"; now working on v{current}" if current else ""))
        return {"from": v_from, "to": v_to, "score_before": before, "score_after": after,
                "delta": round(after - before, 1), "outcomes": outcomes, "rolled_back": rolled_back,
                "current_version": current or v_to}

    def compare_versions(self, pid: str, a: int, b: int) -> dict:
        va, vb = self.store.version(pid, a), self.store.version(pid, b)
        for v in (va, vb):
            if v.get("score") is None:
                self.inspect(pid, v["number"])
        va, vb = self.store.version(pid, a), self.store.version(pid, b)
        fa = {(f["category"], f["shot_id"]) for f in self.store.findings(pid, a) if f["severity"] != "low"}
        fb = {(f["category"], f["shot_id"]) for f in self.store.findings(pid, b) if f["severity"] != "low"}
        ta = {o["shot_id"]: o["take"] for o in (va.get("takes") or {}).get("order", [])}
        tb = {o["shot_id"]: o["take"] for o in (vb.get("takes") or {}).get("order", [])}
        sub_a, sub_b = va.get("subscores") or {}, vb.get("subscores") or {}
        return {
            "a": {"version": a, "score": va.get("score"), "note": va.get("note"), "path": va["path"]},
            "b": {"version": b, "score": vb.get("score"), "note": vb.get("note"), "path": vb["path"]},
            "score_delta": round((vb.get("score") or 0) - (va.get("score") or 0), 1),
            "subscore_delta": {k: round(sub_b.get(k, 0) - sub_a.get(k, 0), 1) for k in set(sub_a) | set(sub_b)},
            "fixed": [{"category": c, "shot_id": s} for c, s in sorted(fa - fb, key=str)],
            "new_problems": [{"category": c, "shot_id": s} for c, s in sorted(fb - fa, key=str)],
            "unchanged_problems": [{"category": c, "shot_id": s} for c, s in sorted(fa & fb, key=str)],
            "changed_shots": sorted(k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)),
            "better": (vb.get("score") or 0) > (va.get("score") or 0),
        }

    # --------------------------------------------------- 12. final approval
    def final_approval(self, pid: str, version: int | None = None) -> dict:
        p = self.store.project(pid)
        vnum = version or p.get("best_version") or p.get("current_version")
        if not vnum:
            raise StudioError("No version to approve yet.")
        ctx = self._ctx(pid, vnum)
        v = self.store.version(pid, vnum)
        rep = self.agents["final_approval"].review(ctx, self._spans(v))
        self.store.add_message(pid, self.store.max_round(pid) + 1, "final_approval", "verdict",
                               {"version": vnum, **rep.data, "score": rep.score})
        report_md = self.write_report(pid, vnum, rep.to_dict())
        return {"version": vnum, "path": v["path"], "score": rep.score, **rep.data, "report": str(report_md)}

    def write_report(self, pid: str, vnum: int, approval: dict) -> Path:
        p = self.store.project(pid)
        lines = [f"# Quality report: {p['title']}", "", f"- Project: `{pid}`", f"- Idea: {p['idea']}",
                 f"- Delivered version: v{vnum} (`{self.store.version(pid, vnum)['path']}`)",
                 f"- Verdict: **{approval['data'].get('verdict')}** at **{approval['score']}/100** "
                 f"(target {p['quality_target']})", ""]
        if p.get("optimized_prompt"):
            lines += ["## Optimized prompt", "", p["optimized_prompt"], ""]
        lines += ["## Sub-scores", "", "| Area | Score |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in (approval["data"].get("subscores") or {}).items()]
        for title, key in (("Why not approved", "reasons"), ("Warnings and unverified", "warnings")):
            if approval["data"].get(key):
                lines += ["", f"## {title}", ""] + [f"- {x}" for x in approval["data"][key]]
        lines += ["", "## Versions", "", "| Version | Score | Note |", "|---|---|---|"]
        lines += [f"| v{v['number']} | {v.get('score')} | {v.get('note') or ''} |" for v in self.store.versions(pid)]
        corr = [c for c in self.store.corrections(pid) if c["status"] not in ("superseded",)]
        if corr:
            lines += ["", "## Corrections", "", "| # | Action | Shot | Problem | Status | Outcome |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {c['id']} | {c['action']} | {c['shot_id'] or '-'} | {c['category']} | {c['status']} | "
                      f"{c['outcome'] or '-'} |" for c in corr]
        costs = self.store.costs(pid)
        lines += ["", "## Costs", "", f"Spent ${self.store.spent(pid):.4f} of ${p['budget_usd']:.2f}"
                  + (" (estimates marked in the database)" if any(c["estimated"] for c in costs) else "")]
        text = "\n".join(lines) + "\n"
        reports = self.store.project_dir(pid) / "reports"
        self._fresh(reports / f"final_report_v{vnum}.md").write_text(text)  # every approval kept
        out = reports / "final_report.md"  # always the latest
        out.write_text(text)
        return out

    # ------------------------------------------------- the full loop
    def run_production(self, pid: str, provider: str | None = None, quality_target: int | None = None,
                       max_revisions: int | None = None, budget_usd: float | None = None,
                       progress: Progress = None) -> dict:
        with self.lock(pid):
            p = self.store.project(pid)
            upd = {}
            if quality_target is not None:
                upd["quality_target"] = int(max(1, min(100, quality_target)))
            if max_revisions is not None:
                upd["max_revisions"] = int(max(0, min(LIMITS.max_revisions_cap, max_revisions)))
            if budget_usd is not None:
                upd["budget_usd"] = float(max(0, min(LIMITS.max_budget_usd_cap, budget_usd)))
            post = dict(p.get("post") or {})
            provider = provider or post.get("provider") or ("local" if p["status"] != "imported" else None)
            post["provider"] = provider
            upd["post"] = post
            p = self.store.update_project(pid, **upd)
            history: list[dict] = []
            if p["status"] != "imported":
                if not p.get("brief"):
                    self._say(pid, progress, "Director: improving the prompt")
                    self.optimize_prompt(pid)
                if not self.store.shots(pid):
                    self._say(pid, progress, "Director + Cinematography: planning shots")
                    self.plan_shots(pid)
                    self._say(pid, progress, "Agents reviewing the plan")
                    self.review_plan(pid)
                missing = [s for s in self.store.shots(pid) if not s.get("current_take")]
                if missing:
                    gen = self.generate_shots(pid, provider or "local", progress=progress)
                    if gen.get("waiting_for_clips"):
                        self.store.update_project(pid, status="waiting_for_clips")
                        return {"status": "waiting_for_clips", "waiting_for_clips": gen["waiting_for_clips"],
                                "next": "Make each clip with any tool, call register_clip for each, then run_production again."}
                    if gen["failed"]:
                        self.store.update_project(pid, status="generation_failed")
                        return {"status": "generation_failed", "failed": gen["failed"]}
            cur = self.store.project(pid).get("current_version")
            cur_takes = {s["shot_id"]: s["current_take"] for s in self.store.shots(pid)}
            if not cur or {o["shot_id"]: o["take"] for o in (self.store.version(pid, cur).get("takes") or {}).get(
                    "order", [])} != cur_takes:
                self.assemble(pid, note="First cut", progress=progress)
            p = self.store.project(pid)
            revisions, stop, polished = 0, None, False
            while True:
                vnum = self.store.project(pid)["current_version"]
                self._say(pid, progress, f"Inspecting v{vnum}")
                res = self.inspect(pid, vnum)
                high = res["open_issues"]["critical"] + res["open_issues"]["high"]
                history.append({"version": vnum, "score": res["score"], "open_issues": res["open_issues"]})
                reached = res["score"] >= p["quality_target"] and high == 0
                if reached and (res["open_issues"]["medium"] == 0 or polished):
                    stop = "quality_target_reached"
                    break
                if revisions >= p["max_revisions"]:
                    stop = "quality_target_reached" if reached else "revision_limit_reached"
                    break
                # Target reached but medium issues remain: one polish round with free fixes only.
                polished = polished or reached
                rec = self.recommend(pid, provider, free_only=reached)
                if not rec["approved"]:
                    over_budget = any(r.get("over_budget") for r in rec["rejected"])
                    stop = ("quality_target_reached" if reached else
                            "budget_exhausted" if over_budget else "no_further_fixes_available")
                    break
                self._say(pid, progress, f"Applying {len(rec['approved'])} fixes")
                ap = self.apply(pid, progress=progress)
                if ap["new_version"]:
                    revisions += 1
                    ev = self.evaluate(pid, ap["from_version"], ap["new_version"])
                    history[-1]["fixes"] = ev["outcomes"]
                if ap["waiting_for_clips"]:
                    self.store.update_project(pid, status="waiting_for_clips")
                    return {"status": "waiting_for_clips", "waiting_for_clips": ap["waiting_for_clips"],
                            "history": history,
                            "next": "Make each clip, call register_clip for each, then run_production again."}
                if not ap["new_version"]:
                    stop = "fixes_could_not_be_applied"
                    history[-1]["errors"] = ap["errors"]
                    break
            best = self.store.project(pid).get("best_version")
            final = self.final_approval(pid, best)
            self.store.update_project(pid, status=final["verdict"])
            self._say(pid, progress, f"Final: v{best} {final['verdict']} at {final['score']}/100 ({stop})")
            try:
                from .dashboard import write_dashboard
                write_dashboard(self.store)
            except Exception as e:  # the dashboard must never break a production run
                log.warning("dashboard update failed: %s", e)
            return {"status": final["verdict"], "stopped_because": stop, "revisions": revisions,
                    "delivered_version": best, "path": final["path"], "score": final["score"],
                    "quality_target": p["quality_target"], "history": history,
                    "reasons": final.get("reasons"), "warnings": final.get("warnings"),
                    "report": final["report"], "spent_usd": round(self.store.spent(pid), 4),
                    "budget_usd": p["budget_usd"]}

    # ------------------------------------------------------- memory
    def memory(self, pid: str | None = None) -> dict:
        if not pid:
            return {"projects": [{"id": p["id"], "title": p["title"], "status": p["status"],
                                  "best_version": p.get("best_version"), "created": p["created_at"]}
                                 for p in self.store.projects()],
                    "recurring_mistakes": self.store.recurring_mistakes(),
                    "lessons": self.store.lessons()}
        p = self.store.project(pid)
        return {"project": {k: p[k] for k in ("id", "title", "idea", "status", "aspect", "target_seconds",
                                              "quality_target", "max_revisions", "budget_usd", "current_version",
                                              "best_version")},
                "brief": p.get("brief"), "characters": p.get("characters"), "settings": p.get("post"),
                "shots": [{k: s[k] for k in ("shot_id", "description", "prompt", "duration", "shot_size", "camera",
                                             "current_take", "regenerable")} for s in self.store.shots(pid)],
                "takes": [{k: t[k] for k in ("shot_id", "take", "source", "operation", "derived_from", "cost_usd",
                                             "path")} for t in self.store.takes(pid)],
                "versions": [{k: v.get(k) for k in ("number", "score", "note", "path", "parent")}
                             for v in self.store.versions(pid)],
                "corrections": [{k: c[k] for k in ("id", "action", "shot_id", "category", "status", "outcome",
                                                   "score_before", "score_after", "proposed_by")}
                                for c in self.store.corrections(pid)],
                "recurring_mistakes": self.store.recurring_mistakes(),
                "history": self.store.events(pid, 60)}
