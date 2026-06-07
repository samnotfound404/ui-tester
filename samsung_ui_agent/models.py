from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Any


_BOUNDS_RE = re.compile(r"\[(?P<left>-?\d+),(?P<top>-?\d+)\]\[(?P<right>-?\d+),(?P<bottom>-?\d+)\]")


@dataclass(frozen=True, slots=True)
class Bounds:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


EMPTY_BOUNDS = Bounds(0, 0, 0, 0)


def parse_bounds(value: str | None) -> Bounds:
    if not value:
        return EMPTY_BOUNDS
    match = _BOUNDS_RE.search(value)
    if not match:
        return EMPTY_BOUNDS
    return Bounds(
        int(match.group("left")),
        int(match.group("top")),
        int(match.group("right")),
        int(match.group("bottom")),
    )


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


@dataclass(frozen=True, slots=True)
class UIElement:
    index: int
    package: str
    class_name: str
    resource_id: str
    text: str
    content_desc: str
    bounds: Bounds
    clickable: bool = False
    long_clickable: bool = False
    checkable: bool = False
    checked: bool = False
    enabled: bool = True
    scrollable: bool = False
    focusable: bool = False
    visible_to_user: bool = True

    @property
    def label(self) -> str:
        return (self.text or self.content_desc or self.resource_id or self.class_name).strip()

    @property
    def element_id(self) -> str:
        raw = "|".join(
            [
                self.package,
                self.class_name,
                self.resource_id,
                self.content_desc,
                self.text,
                ",".join(str(v) for v in self.bounds.as_tuple()),
            ]
        )
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        hint = self.resource_id.rsplit("/", 1)[-1] or self.label[:24] or self.class_name.rsplit(".", 1)[-1]
        hint = re.sub(r"[^a-zA-Z0-9_.-]+", "_", hint).strip("_")[:32] or "element"
        return f"{hint}:{digest}"

    @property
    def is_interactive(self) -> bool:
        if not self.visible_to_user or self.bounds.area == 0:
            return False
        if self.clickable or self.long_clickable or self.checkable or self.scrollable or self.focusable:
            return True
        return any(
            token in self.class_name.lower()
            for token in ("button", "edittext", "checkbox", "switch", "radiobutton", "seekbar")
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bounds"] = asdict(self.bounds)
        data["element_id"] = self.element_id
        data["label"] = self.label
        return data
