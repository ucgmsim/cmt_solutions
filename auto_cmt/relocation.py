"""
Use a NonLinLoc relocation (relocated_event.csv) as the CMT starting hypocentre.

``auto_cmt.relocate_event`` writes one CSV row in the auto_cmt event format plus
quality columns. This module decides which parts of that row are trustworthy
enough to replace the catalogue values.
"""

from pathlib import Path
from typing import Any

import pandas as pd

RELOCATION_DECISION_FILENAME = "relocation_decision.csv"

# Guards (from the Phase 1b tests): fewer stations or a wider 95% horizontal
# ellipse than this keeps the catalogue epicentre
MIN_STATIONS = 4
MAX_H95_MAJOR_KM = 60.0
# The relocated depth is only used when its 95% interval is this narrow, it is
# at least MIN_DEPTH_KM and the interval does not reach above the surface
# (a depth pinned at the search top)
MAX_DEPTH95_KM = 10.0
MIN_DEPTH_KM = 3.0

DEPTH_MODES = ("centre", "narrow")


def _decision_row(
    event_row: pd.Series,
    final_row: pd.Series,
    used_location: bool,
    used_depth: bool,
    reason: str,
    depth_mode: str,
    depth95_km: float | None = None,
) -> pd.DataFrame:
    """
    Build the one-row record of what was taken from the relocation

    Parameters
    ----------
    event_row : pd.Series
        Catalogue event row
    final_row : pd.Series
        Event row passed to the CMT
    used_location : bool
        Relocated epicentre and origin time used
    used_depth : bool
        Relocated depth used
    reason : str
        Why parts were (not) used
    depth_mode : str
        Depth search mode
    depth95_km : float, optional
        Relocated 95% depth half-width when the relocated depth is used

    Returns
    -------
    decision_df : pd.DataFrame
        One-row decision table
    """
    return pd.DataFrame(
        [
            {
                "evid": str(event_row["evid"]),
                "used_location": used_location,
                "used_depth": used_depth,
                "depth_mode": depth_mode,
                "reason": reason,
                "catalogue_datetime": event_row["datetime"],
                "catalogue_lat": float(event_row["lat"]),
                "catalogue_lon": float(event_row["lon"]),
                "catalogue_depth": float(event_row["depth"]),
                "cmt_datetime": final_row["datetime"],
                "cmt_lat": float(final_row["lat"]),
                "cmt_lon": float(final_row["lon"]),
                "cmt_depth": float(final_row["depth"]),
                "depth95_km": depth95_km,
            }
        ]
    )


def apply_relocation(
    event_row: pd.Series,
    relocated_event_csv: Path,
    depth_mode: str = "centre",
) -> tuple[pd.Series, dict[str, Any], pd.DataFrame]:
    """
    Replace the catalogue hypocentre with the relocated one where it passes the guards

    Parameters
    ----------
    event_row : pd.Series
        Catalogue event row from ``load_event_row``
    relocated_event_csv : Path
        relocated_event.csv from the relocation step. A missing file or a row
        with ``status`` other than "located" keeps the catalogue hypocentre
    depth_mode : str, optional
        "centre" keeps the production depth multipliers around the relocated
        depth; "narrow" searches only the relocated 95% depth interval,
        by default "centre"

    Returns
    -------
    event_row : pd.Series
        Event row for the CMT (a copy; catalogue values where guards failed)
    overrides : dict
        run_auto_cmt keyword overrides (depth multipliers in "narrow" mode)
    decision_df : pd.DataFrame
        One-row record of what was used and why, with depth95_km set when
        the relocated depth is used
    """
    if depth_mode not in DEPTH_MODES:
        raise ValueError(f"depth_mode must be one of {DEPTH_MODES}, got {depth_mode!r}")
    final_row = event_row.copy()

    # A missing or failed relocation keeps the catalogue hypocentre
    reloc = None
    if not relocated_event_csv.is_file():
        reason = f"no relocation file ({relocated_event_csv})"
    else:
        reloc = pd.read_csv(relocated_event_csv, dtype={"evid": str}).iloc[0]
        if str(reloc["evid"]) != str(event_row["evid"]):
            raise ValueError(
                f"Relocation evid {reloc['evid']!r} does not match event {event_row['evid']!r}"
            )
        reason = f"relocation {reloc['status']}: {reloc.get('message', '')}"
    if reloc is None or reloc["status"] != "located":
        return (
            final_row,
            {},
            _decision_row(event_row, final_row, False, False, reason, depth_mode),
        )

    reasons = []
    used_location = (
        int(reloc["n_stations"]) >= MIN_STATIONS
        and float(reloc["h95_major_km"]) <= MAX_H95_MAJOR_KM
    )
    if used_location:
        final_row["lat"] = float(reloc["lat"])
        final_row["lon"] = float(reloc["lon"])
        final_row["datetime"] = str(reloc["datetime"])
        reasons.append("location used")
    else:
        reasons.append(
            f"location kept: {int(reloc['n_stations'])} stations, "
            f"h95 {float(reloc['h95_major_km']):.1f} km"
        )

    depth = float(reloc["depth"])
    depth95 = float(reloc["depth95_km"])
    used_depth = (
        used_location
        and depth95 <= MAX_DEPTH95_KM
        and depth >= MIN_DEPTH_KM
        and depth - depth95 > 0.0
    )
    overrides: dict[str, Any] = {}
    if used_depth:
        final_row["depth"] = depth
        reasons.append(f"depth used ({depth:.1f} +/- {depth95:.1f} km)")
        if depth_mode == "narrow":
            overrides["min_depth_multiplier"] = max(0.0, 1.0 - depth95 / depth)
            overrides["max_depth_multiplier"] = 1.0 + depth95 / depth
    else:
        reasons.append(f"depth kept: relocated {depth:.1f} +/- {depth95:.1f} km")

    decision_df = _decision_row(
        event_row,
        final_row,
        used_location,
        used_depth,
        "; ".join(reasons),
        depth_mode,
        depth95 if used_depth else None,
    )
    return final_row, overrides, decision_df
