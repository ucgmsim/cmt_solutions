"""Tests for the CMT settings helpers."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import auto_cmt.run_event as run_event_module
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


def _fake_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prune_error: Exception | None = None,
) -> tuple[ModuleType, pd.Series, list[str]]:
    """Run run_event with fake BayesISOLA calls and record the order of steps."""
    calls = []
    baseline_dir = tmp_path / "baseline"
    results_dir = baseline_dir / "results"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"x": [0]}).to_csv(results_dir / "centroid_location.csv", index=False)
    pd.DataFrame({"x": [0]}).to_csv(results_dir / "solution_summary.csv", index=False)

    def timed_run(args: tuple, options: dict) -> dict:
        assert options["defer_plots"]
        calls.append("baseline")
        return {
            "inputs": SimpleNamespace(outdir=baseline_dir),
            "render_outputs": lambda: calls.append("render baseline"),
        }

    def prune(args: tuple, options: dict, vr_target: float) -> tuple:
        calls.append("prune")
        if prune_error:
            raise prune_error
        work = {
            "inputs": SimpleNamespace(outdir=baseline_dir / "candidate_C01"),
            "render_outputs": lambda: calls.append("render C01"),
        }
        decision = {
            "status": "pruning_complete",
            "selected_directory": ".",
            "selected_solution": "baseline",
            "outcome": "skip",
            "outcome_reason": "",
        }
        return decision, pd.DataFrame(), [({}, work)]

    monkeypatch.setattr(run_event_module, "timed_run_auto_cmt", timed_run)
    monkeypatch.setattr(run_event_module, "auto_prune", prune)
    monkeypatch.setattr(
        run_event_module,
        "write_cmt_solution_csv",
        lambda *a, **k: calls.append("write solution"),
    )
    monkeypatch.setattr(
        run_event_module,
        "build_selection_df",
        lambda *a, **k: pd.DataFrame({"run": ["baseline"]}),
    )
    event_row = pd.Series(
        {
            "evid": "ev",
            "datetime": "2026-01-01T00:00:00",
            "lon": 172.0,
            "lat": -43.0,
            "depth": 10.0,
            "mag": 4.0,
        }
    )
    return run_event_module, event_row, calls


def test_run_event_plots_after_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Figures are drawn last, baseline first, after the selected solution is written."""
    module, event_row, calls = _fake_event(monkeypatch, tmp_path)
    selection_df = module.run_event(event_row, tmp_path, velocity_model=None)
    assert calls == [
        "baseline",
        "prune",
        "write solution",
        "render baseline",
        "render C01",
    ]
    assert "plots_s" in selection_df


def test_run_event_plots_baseline_when_pruning_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed pruning step still leaves the baseline figures."""
    module, event_row, calls = _fake_event(
        monkeypatch, tmp_path, prune_error=ValueError("boom")
    )
    with pytest.raises(ValueError, match="boom"):
        module.run_event(event_row, tmp_path, velocity_model=None)
    assert calls == ["baseline", "prune", "render baseline"]
