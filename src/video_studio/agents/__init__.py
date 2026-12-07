"""The ten production agents. Each one is independent: it reads the shared
context, does its own job, reports findings and recommendations, and can object
to other agents' recommendations."""

from .approval import FinalApproval
from .audio import Audio
from .base import AgentReport, Context, Finding, Objection, Recommendation
from .character import Character
from .cinematography import Cinematography
from .director import Director
from .editing import Editing
from .improvement import Improvement
from .quality import QualityControl
from .research import Research
from .visual import VisualInspection

ROSTER = {
    "director": Director, "cinematography": Cinematography, "character": Character, "editing": Editing,
    "visual_inspection": VisualInspection, "audio": Audio, "quality_control": QualityControl,
    "improvement": Improvement, "research": Research, "final_approval": FinalApproval,
}

__all__ = ["ROSTER", "AgentReport", "Context", "Finding", "Objection", "Recommendation", "Director", "Cinematography",
           "Character", "Editing", "VisualInspection", "Audio", "QualityControl", "Improvement", "Research",
           "FinalApproval"]
