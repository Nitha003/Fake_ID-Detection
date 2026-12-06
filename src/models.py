"""Shared data models for ID card verification checks, templates, and results."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RegionBox:
    """Normalized rectangular region on a warped CR80 card (values in 0.0 - 1.0)."""

    x: float
    y: float
    w: float
    h: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Return clamped pixel coordinates (x1, y1, x2, y2)."""
        x1 = max(0, min(width - 1, int(round(self.x * width))))
        y1 = max(0, min(height - 1, int(round(self.y * height))))
        x2 = max(x1 + 1, min(width, int(round((self.x + self.w) * width))))
        y2 = max(y1 + 1, min(height, int(round((self.y + self.h) * height))))
        return x1, y1, x2, y2

    def to_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "w": round(self.w, 4), "h": round(self.h, 4)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegionBox":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            w=float(data["w"]),
            h=float(data["h"]),
        )


@dataclass
class CheckResult:
    """Outcome of an individual verification check."""

    name: str
    key: str
    score: float
    status: str  # "PASS", "WARN", "FAIL", "CANNOT VERIFY"
    reason: str
    hard_fail: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "key": self.key,
            "score": round(float(self.score), 1),
            "status": self.status,
            "reason": self.reason,
            "hard_fail": self.hard_fail,
            "details": self.details,
        }


@dataclass
class CardTemplate:
    """Template definition loaded from or saved to template.json."""

    institution_name: str
    id_regex: str
    aspect_ratio: float
    regions: dict[str, RegionBox]
    reference_image_path: str
    baseline_saturation: float = 55.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "institution_name": self.institution_name,
            "id_regex": self.id_regex,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "reference_image_path": self.reference_image_path,
            "baseline_saturation": round(self.baseline_saturation, 2),
            "regions": {k: v.to_dict() for k, v in self.regions.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CardTemplate":
        regions = {k: RegionBox.from_dict(v) for k, v in data["regions"].items()}
        return cls(
            institution_name=data.get("institution_name", "Metro Institute of Technology"),
            id_regex=data.get("id_regex", r"^[A-Z]{2,4}\d{6,8}$"),
            aspect_ratio=float(data.get("aspect_ratio", 1.5852)),
            reference_image_path=data.get("reference_image_path", "data/template_ref.png"),
            baseline_saturation=float(data.get("baseline_saturation", 55.0)),
            regions=regions,
        )
