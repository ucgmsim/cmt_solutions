"""Tests for the BayesISOLA 0.4 CMT settings helpers."""

import numpy as np
import pytest

from auto_cmt.run_v04 import (
    CATALOGUE_DEPTH_MULTIPLIERS,
    _station_list,
    depth_multipliers,
    inversion_band,
)


def test_depth_multipliers_from_relocation():
    """The search is +/- max(2 x depth95, 10 km) around the relocated depth."""
    min_mult, max_mult = depth_multipliers(221.0, 6.6)
    assert 221.0 * min_mult == pytest.approx(221.0 - 13.2)
    assert 221.0 * max_mult == pytest.approx(221.0 + 13.2)
    # Narrow interval uses the 10 km minimum half-width
    min_mult, max_mult = depth_multipliers(20.0, 2.0)
    assert (20.0 * min_mult, 20.0 * max_mult) == pytest.approx((10.0, 30.0))


def test_depth_multipliers_shallow_and_catalogue():
    """Shallow events never search above the surface; no relocated depth keeps the catalogue search."""
    assert depth_multipliers(4.0, 3.0)[0] == 0.0
    assert depth_multipliers(12.0, None) == CATALOGUE_DEPTH_MULTIPLIERS


def test_inversion_band():
    """Bands of the v0.4.0 notebook."""
    assert inversion_band(3.7) == (0.04, 0.08)
    assert inversion_band(5.0) == (0.02, 0.05)


def test_station_list():
    """auto_prune comma lists become ; lists, empty for missing values."""
    assert _station_list("NZ.AAA.10, NZ.BBB.--") == "NZ.AAA.10;NZ.BBB.--"
    assert _station_list(np.nan) == ""
    assert _station_list(None) == ""
