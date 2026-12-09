"""Scene-mode abstraction for 3D reconstruction."""

from __future__ import annotations

from enum import Enum


class SceneMode(str, Enum):
    ROOM = "room"
    OBJECT = "object"
    OPEN_SCENE = "open_scene"


def normalize_scene_mode(value: object) -> SceneMode:
    if isinstance(value, SceneMode):
        return value
    text = str(value).strip().lower()
    for mode in SceneMode:
        if text == mode.value:
            return mode
    raise ValueError(f"Unknown scene_mode: {value!r}")
'

def fallback_mode(room_confidence: float, threshold: float = 0.5) -> SceneMode:
    """Return object mode when room layout confidence is below threshold."""
    if room_confidence < threshold:
        return SceneMode.OBJECT
    return SceneMode.ROOM
'
