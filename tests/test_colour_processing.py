"""Enhancement functions (gamma, white balance, PSNR).

The from-scratch vs OpenCV checks are in test_scratch_vs_opencv.py.
"""
import numpy as np
import pytest

import colour_processing as cp
from utils import make_test_image


@pytest.fixture(scope="module")
def img():
    return make_test_image()


def test_gamma_identity_and_direction(img):
    assert np.array_equal(cp.gamma_correction(img, 1.0), img)
    dark = cp.adjust_brightness(img, 0.4)
    assert cp.gamma_correction(dark, 2.0).mean() > dark.mean()  # gamma > 1 brightens
    assert cp.gamma_correction(dark, 0.5).mean() < dark.mean()


def test_gray_world_removes_colour_cast(img):
    cast = cp.add_colour_cast(img)
    balanced = cp.gray_world_white_balance(cast)
    spread = lambda im: np.ptp(im.reshape(-1, 3).mean(axis=0))  # noqa: E731
    assert spread(balanced) < spread(cast)


def test_psnr_identical_is_infinite_or_large(img):
    assert cp.psnr(img, img) > 90
