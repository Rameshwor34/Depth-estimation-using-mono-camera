import numpy as np
import pytest
import cv2
from PIL import Image
from app.vision.panorama_projection import _face_maps, get_face_basis, project_equirectangular


def test_standard_front_pixel_center_convention():
    x, y = _face_maps(16, 8, 1, 90.0, get_face_basis("front"))
    assert x[0, 0] == 7.5 and y[0, 0] == 3.5


def test_standard_poles_do_not_mix():
    rgb = np.zeros((8, 16, 3), np.uint8)
    rgb[0, :, 0] = 240
    rgb[-1, :, 2] = 240
    out = project_equirectangular(Image.fromarray(rgb), 1)
    assert out["up"].getpixel((0, 0)) == (240, 0, 0)
    assert out["down"].getpixel((0, 0)) == (0, 0, 240)
