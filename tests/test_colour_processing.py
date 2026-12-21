"""From-scratch implementations must agree with OpenCV."""
import cv2
import numpy as np
import pytest

import colour_processing as cp
from utils import make_test_image


@pytest.fixture(scope="module")
def img():
    return make_test_image()


def test_gray_scratch_matches_opencv(img):
    diff = np.abs(cp.rgb_to_gray_scratch(img).astype(int) - cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(int))
    assert diff.max() <= 1


def test_hsv_scratch_matches_opencv(img):
    ours = cp.bgr_to_hsv_scratch(img).astype(int)
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    dh = np.abs(ours[..., 0] - ref[..., 0])
    dh = np.minimum(dh, 180 - dh)  # hue is circular
    assert dh.max() <= 1
    assert np.abs(ours[..., 1:] - ref[..., 1:]).max() <= 1


def test_histogram_equalization_scratch_matches_opencv(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    diff = np.abs(cp.histogram_equalization_scratch(gray).astype(int) - cv2.equalizeHist(gray).astype(int))
    assert diff.mean() < 1.0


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
