"""Tests for the CMT settings helpers."""

import numpy as np
import pytest

from auto_cmt.run_cmt import inversion_band
from auto_cmt.run_event import (
    CATALOGUE_DEPTH_MULTIPLIERS,
    LARGE_EVENT_BAND,
    LARGE_EVENT_MIN_MAG,
    _station_list,
    depth_multipliers,
)


def test_depth_multipliers_from_relocation():
    """The search is +/- max(2 x depth95, 10 km) around the relocated depth."""
    min_mult, max_mult = depth_multipliers(221.0, 221.0, 6.6)
    assert 221.0 * min_mult == pytest.approx(221.0 - 13.2)
    assert 221.0 * max_mult == pytest.approx(221.0 + 13.2)
    # Narrow interval uses the 10 km minimum half-width
    min_mult, max_mult = depth_multipliers(20.0, 20.0, 2.0)
    assert (20.0 * min_mult, 20.0 * max_mult) == pytest.approx((10.0, 30.0))


def test_depth_multipliers_shallow_and_catalogue():
    """Shallow events never search above the surface; no relocated depth keeps the catalogue search."""
    assert depth_multipliers(4.0, 4.0, 3.0)[0] == 0.0
    assert depth_multipliers(12.0, 12.0, None) == CATALOGUE_DEPTH_MULTIPLIERS


def test_inversion_band():
    """Bands chosen from the catalogue magnitude."""
    assert inversion_band(3.7, LARGE_EVENT_MIN_MAG, LARGE_EVENT_BAND) == (0.04, 0.08)
    assert inversion_band(5.0, LARGE_EVENT_MIN_MAG, LARGE_EVENT_BAND) == (0.02, 0.05)
    # Single-run default: large band from M4.5
    assert inversion_band(4.7) == (0.02, 0.06)


def test_station_list():
    """auto_prune comma lists become ; lists, empty for missing values."""
    assert _station_list("NZ.AAA.10, NZ.BBB.--") == "NZ.AAA.10;NZ.BBB.--"
    assert _station_list(np.nan) == ""
    assert _station_list(None) == ""
