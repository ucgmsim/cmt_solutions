"""
Run the BayesISOLA 0.4 CMT for one event: relocated start, collective jackknife baseline and automatic pruning.

Settings follow the v0.4.0 notebook (auto_relocation_cmt_v040.ipynb). The
baseline is one inversion with conventional and collective jackknife;
``auto_prune`` then tries at most two station-pruned trials and keeps the first
acceptable one. cmt_solution.csv is written for the baseline as soon as it
exists, then replaced by the selected solution.
"""

import time
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any

import matplotlib
import numpy as np
import pandas as pd
import typer
from BayesISOLA.cmt_prune import auto_prune
from BayesISOLA.workflows import run_auto_cmt
from obspy.clients.fdsn import Client as FDSNClient

from auto_cmt.relocation import RELOCATION_DECISION_FILENAME, apply_relocation
from auto_cmt.run_cmt import (
    CMT_SOLUTION_FILENAME,
    DEFAULT_NZ_3DVM_PATH,
    DEFAULT_THREADS,
    NRT_BASE_URL,
    build_nz_velocity_grid,
    load_event_row,
    write_cmt_solution_csv,
)
from auto_cmt.timing import TIMINGS_FILENAME, StageTimer
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)

BASELINE_DIRNAME = "baseline"
BASELINE_RUN = "baseline"
CMT_SELECTION_FILENAME = "cmt_selection.csv"
PRUNING_DECISION_FILENAME = "pruning_decision.csv"
GF_STORE_DIRNAME = "gf_store"

# Skip routine pruning above this fractional VR
VR_TARGET = 0.70
# Centroid depth search from the relocation: +/- max(2 x 95% depth interval, 10 km)
DEPTH95_FACTOR = 2.0
MIN_DEPTH_SEARCH_KM = 10.0
# Depth search around a catalogue depth (relocated depth not used)
CATALOGUE_DEPTH_MULTIPLIERS = (0.3, 3.0)
MIN_RETAINED_STATIONS = 4
MIN_VALID_LOO = 5

# Inversion band (Hz) from the catalogue magnitude, not the recovered Mw
SMALL_EVENT_BAND = (0.04, 0.08)
LARGE_EVENT_BAND = (0.02, 0.05)
LARGE_EVENT_MIN_MAG = 5.0

V04_CMT_SETTINGS = {
    "gf_source": "axitra",
    "gf_options": None,
    "source_time_function": "step",
    "waveform_source": "fdsn",
    "min_radius_km": 0,
    "max_radius_km": None,
    "radius_scale_factor": 1.8,
    "ground_level": True,
    "channels": ("HH?", "BH?", "LH?"),
    "channel_priority": ("HH", "BH", "LH"),
    "taup_model": "iasp91",
    "overwrite_waveforms": False,
    "max_download_attempts": 3,
    "download_retry_wait_s": 60.0,
    "download_workers": 8,
    "waveform_qc": {
        "enabled": True,
        "clipping": True,
        "ClipNet_threshold": 0.50,
        "ClipNet_extrapolation": False,
        "gaps": True,
        "flatline": True,
        "snr": False,
        "detect_mouse": True,
    },
    "channel_fallback": True,
    "azimuth_selection_after_qc": True,
    "location_unc_km": 6.0,
    "time_unc_s": 4.0,
    "min_depth_km": 3.0,
    "step_x_km": 1.0,
    "step_z_km": 1.0,
    "max_grid_points": 5000,
    "add_rupture_length": True,
    "rupture_velocity_m_s": 1000.0,
    "wavelengths": 5,
    "s_velocity": 3000.0,
    "adaptive_grid_search": {
        "adaptive_grid": True,
        "adaptive_refine_factor": 0,
        "adaptive_max_expansions": 3,
        "adaptive_max_total_reruns": 3,
        "adaptive_max_grid_points": 20000,
    },
    "azimuth_control": {
        "azimuth_selection": True,
        "azimuth_min_sectors": 2,
        "azimuth_max_stations_per_sector": 3,
        "minimum_stations": MIN_RETAINED_STATIONS,
    },
    "station_jackknife": {
        "jackknife_min_stations": MIN_RETAINED_STATIONS,
        "consensus_values": {
            "min_frac": 2 / 3,
            "max_kagan_deg": 20.0,
            "strong_disagreement_deg": 40.0,
            "min_valid_loo": MIN_VALID_LOO,
            "min_valid_frac": 2 / 3,
        },
        "reserve_station_gf": True,
    },
    "velocity_slowest_m_s": 1000.0,
    "noise_factor": 4.0,
    "edge_margin_s": 1.0,
    "invert_displacement": False,
    "use_precalculated_Green": "auto",
    "gf_bundle_depths": True,
    "gf_fmax_factor": None,
    "gf_xl_km": None,
    "covariance": "noise",
    "crosscovariance": True,
    "deviatoric": True,
    "detect_mouse": True,
    "mouse_s": 70.0,
    "uncertainty_scale": "residual",
    "uncertainty_scale_floor": 1.0,
    "uncertainty_random_state": 42,
    "save_posterior_cells": False,
}


def inversion_band(magnitude: float) -> tuple[float, float]:
    """
    Get the inversion band of the v0.4 settings for a catalogue magnitude

    Parameters
    ----------
    magnitude : float
        Catalogue magnitude of the event

    Returns
    -------
    band : tuple[float, float]
        (freqmin, freqmax) in Hz
    """
    return LARGE_EVENT_BAND if magnitude >= LARGE_EVENT_MIN_MAG else SMALL_EVENT_BAND


def depth_multipliers(depth_km: float, depth95_km: float | None) -> tuple[float, float]:
    """
    Get the centroid depth search multipliers around the starting depth

    Parameters
    ----------
    depth_km : float
        Starting (relocated or catalogue) depth in km
    depth95_km : float or None
        Relocated 95% depth half-width in km; None when the relocated depth
        is not used, which keeps the production 0.3-3 x depth search

    Returns
    -------
    min_depth_multiplier : float
        Shallowest search depth as a fraction of the starting depth
    max_depth_multiplier : float
        Deepest search depth as a multiple of the starting depth
    """
    if depth95_km is None:
        return CATALOGUE_DEPTH_MULTIPLIERS
    depth_search = max(DEPTH95_FACTOR * depth95_km, MIN_DEPTH_SEARCH_KM)
    cmt_depth = max(depth_km, V04_CMT_SETTINGS["min_depth_km"])
    return (
        max(0.0, 1.0 - depth_search / cmt_depth),
        max((depth_km + depth_search) / cmt_depth, 1.0 + 1.0 / cmt_depth),
    )


def write_solution_from_dir(
    run_dir: Path, event_row: pd.Series, output_dir: Path
) -> Path:
    """
    Write cmt_solution.csv from a finished run folder's results tables

    Parameters
    ----------
    run_dir : Path
        BayesISOLA run folder (baseline or a pruning trial)
    event_row : pd.Series
        Event row used for the run
    output_dir : Path
        Folder to write cmt_solution.csv into

    Returns
    -------
    cmt_solution_ffp : Path
        The written cmt_solution.csv
    """
    results = {
        "centroid": pd.read_csv(run_dir / "results" / "centroid_location.csv"),
        "summary": pd.read_csv(run_dir / "results" / "solution_summary.csv"),
    }
    return write_cmt_solution_csv({"results": results}, event_row, output_dir)


def _read_first_row(ffp: Path) -> dict[str, Any]:
    """
    Read the first row of a CSV as a dict, empty when missing

    Parameters
    ----------
    ffp : Path
        CSV file

    Returns
    -------
    row : dict
        First row, empty if the file is missing or empty
    """
    try:
        df = pd.read_csv(ffp)
    except (OSError, ValueError):
        return {}
    return df.iloc[0].to_dict() if len(df) else {}


def _station_list(stations: Any) -> str:
    """
    Convert an auto_prune comma separated station list to the ; separated form

    Parameters
    ----------
    stations : Any
        Comma separated station IDs, NaN or None

    Returns
    -------
    stations : str
        ; separated station IDs (as in the 3-run cmt_selection.csv)
    """
    if stations is None or pd.isna(stations):
        return ""
    return ";".join(s.strip() for s in str(stations).split(",") if s.strip())


def build_selection_df(
    output_dir: Path, decision: dict[str, Any], trials: pd.DataFrame
) -> pd.DataFrame:
    """
    Build cmt_selection.csv: one row for the baseline and each pruning trial

    Parameters
    ----------
    output_dir : Path
        Event CMT folder
    decision : dict
        auto_prune decision
    trials : pd.DataFrame
        auto_prune trial table

    Returns
    -------
    selection_df : pd.DataFrame
        run, folder, status, message, variance_reduction, Mw,
        centroid_depth_km, n_stations, dropped_stations, added_stations,
        selected and the pruning outcome
    """
    baseline_dir = output_dir / BASELINE_DIRNAME
    runs = [(BASELINE_RUN, ".", {})] + [
        (str(trial["trial_directory"]), str(trial["trial_directory"]), trial)
        for trial in trials.to_dict("records")
    ]
    rows = []
    for run_name, relative_dir, trial in runs:
        run_dir = baseline_dir / relative_dir
        summary = _read_first_row(run_dir / "results" / "solution_summary.csv")
        centroid = _read_first_row(run_dir / "results" / "centroid_location.csv")
        jackknife = _read_first_row(run_dir / "results" / "jackknife_summary.csv")
        status = "ok" if summary else "failed"
        rows.append(
            {
                "run": run_name,
                "folder": str(run_dir.resolve()),
                "status": status,
                "message": str(trial.get("status", "")) if trial else "",
                "variance_reduction": summary.get("variance_reduction", np.nan),
                "Mw": summary.get("Mw", np.nan),
                "centroid_depth_km": centroid.get("centroid_depth_km", np.nan),
                "n_stations": jackknife.get("n_active_stations", np.nan),
                "stability_status": jackknife.get("stability_status", ""),
                "dropped_stations": _station_list(trial.get("actual_removed")),
                "added_stations": _station_list(trial.get("actual_added")),
                "selected": relative_dir == decision["selected_directory"],
                "prune_outcome": decision.get("outcome", ""),
                "prune_reason": decision.get("outcome_reason", ""),
            }
        )
    return pd.DataFrame(rows)


def run_cmt_v04(
    event_row: pd.Series,
    output_dir: Path,
    velocity_model: Any,
    real_time: bool = False,
    threads: int = DEFAULT_THREADS,
    relocated_event_csv: Path | None = None,
    plot: bool = True,
    vr_target: float = VR_TARGET,
) -> pd.DataFrame:
    """
    Run the v0.4 baseline and automatic pruning for one event

    Parameters
    ----------
    event_row : pd.Series
        Catalogue event row from ``load_event_row``
    output_dir : Path
        Event CMT folder; the baseline goes to output_dir/baseline and the
        pruning trials to output_dir/baseline/candidate_*
    velocity_model : Any
        Velocity grid from ``build_nz_velocity_grid``
    real_time : bool, optional
        Query GeoNet's near-real-time FDSN service, by default False
    threads : int, optional
        Axitra/inversion processes, by default DEFAULT_THREADS
    relocated_event_csv : Path, optional
        relocated_event.csv from ``auto_cmt.relocate_event``; parts that pass
        the guards in ``auto_cmt.relocation`` replace the catalogue values,
        by default None (catalogue hypocentre)
    plot : bool, optional
        Write figures, the HTML page, report and posterior samples, by default True
    vr_target : float, optional
        Fractional VR above which pruning is skipped, by default VR_TARGET

    Returns
    -------
    selection_df : pd.DataFrame
        cmt_selection.csv table (baseline and trials, selected flag)
    """
    # BayesISOLA forks workers, interactive backends are not fork-safe
    matplotlib.use("Agg")
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = output_dir / BASELINE_DIRNAME

    # Relocated start: guards decide what is used, depth95 sets the depth search
    depth95_km = None
    if relocated_event_csv is not None:
        event_row, _, decision_df = apply_relocation(event_row, relocated_event_csv)
        decision_df.to_csv(output_dir / RELOCATION_DECISION_FILENAME, index=False)
        print(f"\nRelocation: {decision_df['reason'].iloc[0]}")
        if bool(decision_df["used_depth"].iloc[0]):
            depth95_km = float(pd.read_csv(relocated_event_csv)["depth95_km"].iloc[0])
    min_mult, max_mult = depth_multipliers(float(event_row["depth"]), depth95_km)
    freqmin, freqmax = inversion_band(float(event_row["mag"]))

    args = (
        str(event_row["evid"]),
        str(event_row["datetime"]),
        float(event_row["lon"]),
        float(event_row["lat"]),
        max(float(event_row["depth"]), V04_CMT_SETTINGS["min_depth_km"]),
        float(event_row["mag"]),
    )
    options = {
        **deepcopy(V04_CMT_SETTINGS),
        "client": FDSNClient(base_url=NRT_BASE_URL) if real_time else "GEONET",
        "output_dir": baseline_dir,
        "velocity_model": velocity_model,
        "gf_store_dir": output_dir / GF_STORE_DIRNAME,
        "min_depth_multiplier": min_mult,
        "max_depth_multiplier": max_mult,
        "freqmin": freqmin,
        "freqmax": freqmax,
        "threads": threads,
        "drop_stations": None,
        "n_uncertainty": 1000 if plot else None,
        "plot": plot,
        "plot_preset": "summary" if plot else "none",
        "show": False,
        "html_output": plot,
        "write_report": plot,
        "progress": False,
    }
    print(
        f"\nv0.4 CMT: depth {args[4]:.1f} km x[{min_mult:.2f}, {max_mult:.2f}], "
        f"band {freqmin}-{freqmax} Hz"
    )

    def publish_solution(run: dict) -> None:
        """Write the baseline cmt_solution.csv before figures and pruning."""
        write_cmt_solution_csv(run, event_row, output_dir)
        print(f"\nWrote baseline CMT solution to {output_dir / CMT_SOLUTION_FILENAME}")

    timer = StageTimer()
    start = time.perf_counter()
    try:
        with timer:
            run_auto_cmt(*args, solution_callback=publish_solution, **options)
    finally:
        (baseline_dir / "results").mkdir(parents=True, exist_ok=True)
        timer.to_dataframe().to_csv(
            baseline_dir / "results" / TIMINGS_FILENAME, index=False
        )
    baseline_s = time.perf_counter() - start

    # auto_prune needs the unchanged baseline options and its exported tables
    decision, trials, _ = auto_prune(args, options, vr_target=vr_target)
    prune_s = time.perf_counter() - start - baseline_s
    if decision["status"] != "pruning_complete":
        raise RuntimeError(f"Pruning did not complete: {decision}")
    pd.DataFrame([decision]).to_csv(output_dir / PRUNING_DECISION_FILENAME, index=False)

    selected_dir = baseline_dir / decision["selected_directory"]
    write_solution_from_dir(selected_dir, event_row, output_dir)
    selection_df = build_selection_df(output_dir, decision, trials)
    selection_df["baseline_s"] = round(baseline_s, 1)
    selection_df["prune_s"] = round(prune_s, 1)
    selection_df.to_csv(output_dir / CMT_SELECTION_FILENAME, index=False)
    print(
        f"\nSelected {decision['selected_directory']} ({decision['outcome']}: "
        f"{decision['outcome_reason']})\n{selection_df.to_string(index=False)}"
    )
    return selection_df


@cli.from_docstring(app)
def run_v04(
    event_id: Annotated[str, typer.Argument()],
    event_csv_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Argument(file_okay=False)],
    real_time: Annotated[bool, typer.Option(is_flag=True)] = False,
    nz_3dvm_path: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_NZ_3DVM_PATH,
    threads: Annotated[int, typer.Option()] = DEFAULT_THREADS,
    relocated_event_csv: Annotated[Path | None, typer.Option(dir_okay=False)] = None,
    plot: Annotated[bool, typer.Option()] = True,
    vr_target: Annotated[float, typer.Option()] = VR_TARGET,
) -> None:
    """
    Run the BayesISOLA 0.4 baseline and automatic pruning for one event.

    Parameters
    ----------
    event_id : str
        GeoNet event ID.
    event_csv_path : Path
        Event CSV with evid, datetime, lat, lon, depth, mag.
    output_dir : Path
        Event CMT folder.
    real_time : bool, optional
        Query GeoNet's near-real-time FDSN service.
    nz_3dvm_path : Path, optional
        3-D NZ velocity model CSV for the 1-D Axitra models.
    threads : int, optional
        Axitra/inversion processes.
    relocated_event_csv : Path, optional
        relocated_event.csv from auto_cmt.relocate_event.
    plot : bool, optional
        Write figures, HTML, report and posterior samples.
    vr_target : float, optional
        Fractional VR above which pruning is skipped.
    """
    run_cmt_v04(
        load_event_row(event_id, event_csv_path),
        output_dir,
        build_nz_velocity_grid(nz_3dvm_path),
        real_time,
        threads,
        relocated_event_csv,
        plot,
        vr_target,
    )


if __name__ == "__main__":
    app()
