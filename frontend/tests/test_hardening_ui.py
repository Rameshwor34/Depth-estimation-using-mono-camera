import io
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_bad_image_stops_before_backend():
    app = AppTest.from_file(APP, default_timeout=30).run()
    with patch("requests.post") as post:
        app.file_uploader[0].upload("broken.png", b"not an image", "image/png").run()
    assert not app.exception
    assert "Could not open this panorama" in app.error[0].value
    post.assert_not_called()


def test_oriented_preview_bad_payload_and_retry():
    image = Image.new("RGB", (8, 4))
    exif = image.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    image.save(buf, format="JPEG", exif=exif)
    response = Mock()
    response.json.return_value = []
    app = AppTest.from_file(APP, default_timeout=30).run()
    with patch("requests.post", return_value=response) as post:
        app.file_uploader[0].upload("oriented.jpg", buf.getvalue(), "image/jpeg").run()
        assert not app.exception
        assert app.session_state["original"].size == (4, 8)
        assert "JSON object" in app.error[0].value
        next(b for b in app.button if b.label == "Retry analysis").click().run()
        assert post.call_count == 2
        assert not app.exception