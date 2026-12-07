"""Final Approval: an independent last check that does not trust earlier reports.

It re-measures the video from scratch with a fresh Analysis and fresh agents,
re-scores it, checks the budget and that originals and history are intact, then
gives a verdict: approved, approved_with_warnings or rejected.
"""

from __future__ import annotations

from pathlib import Path

from ..analysis import Analysis
from ..media import file_sha256
from .audio import Audio
from .base import Agent, AgentReport, Context
from .character import Character
from .cinematography import Cinematography
from .editing import Editing
from .quality import QualityControl
from .visual import VisualInspection


class FinalApproval(Agent):
    name = "final_approval"
    role = "Independent final re-inspection and sign-off"

    def review(self, ctx: Context, spans) -> AgentReport:
        p, v = ctx.project, ctx.version
        reasons, warnings = [], []
        if not v or not Path(v["path"]).is_file():
            return AgentReport(self.name, "measured", "Rejected: the version file is missing.", score=0,
                               data={"verdict": "rejected", "reasons": ["version file missing"]})
        fresh = Context(store=ctx.store, project=p, shots=ctx.shots, llm=ctx.llm, version=v,
                        analysis=Analysis(v["path"], spans), provider=ctx.provider)
        findings = []
        for agent in (VisualInspection(), Audio(), Editing(), Cinematography(), Character()):
            findings += agent.inspect(fresh).findings
        fresh.findings = findings
        qc = QualityControl().score(fresh, findings)
        score = qc.score
        open_bad = [f for f in findings if f.severity in ("high", "critical")]
        if open_bad:
            reasons += [f"{f.severity}: {f.message}" for f in open_bad[:8]]
        if score < p["quality_target"]:
            reasons.append(f"Score {score} is below the target {p['quality_target']}.")
        spent = ctx.store.spent(p["id"])
        if spent > p["budget_usd"] + 1e-6:
            warnings.append(f"Spent ${spent:.2f}, over the ${p['budget_usd']:.2f} budget.")
        for f in findings:
            if f.severity == "medium":
                warnings.append(f"medium: {f.message}")
        warnings += qc.data["unverified"]
        # History check: every original and every version must still be there, byte for byte.
        odir = ctx.store.project_dir(p["id"]) / "originals"
        originals = {}
        for name, digest in ((p.get("post") or {}).get("originals") or {}).items():
            f = odir / name
            originals[name] = "unchanged" if f.is_file() and file_sha256(f) == digest else "CHANGED OR MISSING"
            if originals[name] != "unchanged":
                reasons.append(f"Original {name} was changed or removed.")
        missing_hist, changed_hist, unhashed = [], [], []
        for x in ctx.store.versions(p["id"]):
            digest = (x.get("takes") or {}).get("sha256")
            if not Path(x["path"]).is_file():
                missing_hist.append(x["number"])
            elif not digest:
                unhashed.append(x["number"])
            elif file_sha256(x["path"]) != digest:
                changed_hist.append(x["number"])
        if missing_hist:
            warnings.append(f"Version files missing from history: {missing_hist}")
        if unhashed:
            warnings.append(f"Versions made before fingerprinting, so not verifiable: {unhashed}")
        if changed_hist:
            warnings.append(f"Version files changed after they were made: {changed_hist}")
            if v["number"] in changed_hist:
                reasons.append(f"The delivered file v{v['number']} changed after it was inspected.")
        verdict = "rejected" if reasons else ("approved_with_warnings" if warnings else "approved")
        return AgentReport(self.name, "measured+llm" if fresh.semantic_checked else "measured",
                           f"{verdict.replace('_', ' ').capitalize()} at {score}/100.", score=score, findings=findings,
                           data={"verdict": verdict, "reasons": reasons, "warnings": warnings[:20],
                                 "subscores": qc.data["subscores"], "weakest_areas": qc.data["weakest_areas"],
                                 "spent_usd": round(spent, 4), "originals_preserved": originals,
                                 "history_intact": not (missing_hist or changed_hist),
                                 "semantic_checked": fresh.semantic_checked})
