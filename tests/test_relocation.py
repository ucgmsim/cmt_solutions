"""Tests for using a NonLinLoc relocation as the CMT starting hypocentre."""

from pathlib import Path

import pandas as pd
import pytest

from auto_cmt.relocation import apply_relocation

CATALOGUE = pd.Series(
    {
        "evid": "2026p576643",
        "datetime": "2026-08-02T08:35:26.029786Z",
        "lat": -37.744686,
        "lon": 178.362503,
        "depth": 36.183475,
        "mag": 5.66,
    }
)

GOOD_RELOCATION = {
    "evid": "2026p576643",
    "datetime": "2026-08-02T08:35:26.512559Z",
    "lat": -37.725287,
    "lon": 178.394761,
    "depth": 47.7617,
    "mag": 5.66,
    "depth95_km": 4.447205,
    "h95_major_km": 7.102612,
    "n_stations": 15,
    "status": "located",
}


def write_relocation(tmp_path: Path, **changes) -> Path:
    path = tmp_path / "relocated_event.csv"
    pd.DataFrame([{**GOOD_RELOCATION, **changes}]).to_csv(path, index=False)
    return path


def test_good_relocation_used(tmp_path: Path):
    row, overrides, decision = apply_relocation(CATALOGUE, write_relocation(tmp_path))
    assert row["lat"] == pytest.approx(-37.725287)
    assert row["depth"] == pytest.approx(47.7617)
    assert row["datetime"] == GOOD_RELOCATION["datetime"]
    assert overrides == {}
    assert bool(decision["used_location"].iloc[0]) and bool(
        decision["used_depth"].iloc[0]
    )
    assert decision["depth95_km"].iloc[0] == pytest.approx(4.447205)
    # catalogue row itself is untouched
    assert CATALOGUE["depth"] == pytest.approx(36.183475)


def test_narrow_mode_sets_depth_multipliers(tmp_path: Path):
    _, overrides, _ = apply_relocation(CATALOGUE, write_relocation(tmp_path), "narrow")
    assert overrides["min_depth_multiplier"] == pytest.approx(1 - 4.447205 / 47.7617)
    assert overrides["max_depth_multiplier"] == pytest.approx(1 + 4.447205 / 47.7617)


def test_depth_pinned_at_surface_keeps_catalogue_depth(tmp_path: Path):
    # 2020p198433-like: epicentre used, depth at the search top with a wide interval
    path = write_relocation(tmp_path, depth=0.12, depth95_km=23.2, h95_major_km=54.7)
    row, overrides, decision = apply_relocation(CATALOGUE, path, "narrow")
    assert row["lat"] == pytest.approx(-37.725287)
    assert row["depth"] == pytest.approx(CATALOGUE["depth"])
    assert overrides == {}
    assert not bool(decision["used_depth"].iloc[0])


def test_poor_location_keeps_catalogue(tmp_path: Path):
    path = write_relocation(tmp_path, h95_major_km=80.0)
    row, _, decision = apply_relocation(CATALOGUE, path)
    assert row.equals(CATALOGUE)
    assert not bool(decision["used_location"].iloc[0])


def test_failed_or_missing_relocation_keeps_catalogue(tmp_path: Path):
    failed = write_relocation(tmp_path, status="failed")
    row, _, decision = apply_relocation(CATALOGUE, failed)
    assert row.equals(CATALOGUE)
    assert decision["reason"].iloc[0].startswith("relocation failed")
    row, _, decision = apply_relocation(CATALOGUE, tmp_path / "missing.csv")
    assert row.equals(CATALOGUE)


def test_wrong_event_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="does not match"):
        apply_relocation(CATALOGUE, write_relocation(tmp_path, evid="2020p198433"))


def test_bad_depth_mode_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="depth_mode"):
        apply_relocation(CATALOGUE, write_relocation(tmp_path), "deep")
