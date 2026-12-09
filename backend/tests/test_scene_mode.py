import pytest

from app.vision.scene_mode import SceneMode, normalize_scene_mode


def test_normalize_scene_mode():
    assert normalize_scene_mode("room") == SceneMode.ROOM
    assert normalize_scene_mode("OBJECT") == SceneMode.OBJECT
    assert normalize_scene_mode(SceneMode.OPEN_SCENE) == SceneMode.OPEN_SCENE
    with pytest.raises(ValueError):
        normalize_scene_mode("nope")
