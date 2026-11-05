"""Small shape and format check for panorama projection."""

from PIL import Image

from app.vision.panorama_projection import project_equirectangular


def test_projection_returns_six_512_square_rgb_images() -> None:
    # A simple in-memory 2:1 panorama is sufficient to check output contracts.
    panorama = Image.new("RGB", (1024, 512), color=(80, 120, 160))

    views = project_equirectangular(panorama)

    assert list(views) == ["front", "right", "back", "left", "up", "down"]
    assert len(views) == 6
    assert all(image.size == (512, 512) for image in views.values())
    assert all(image.mode == "RGB" for image in views.values())
