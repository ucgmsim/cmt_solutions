"""
Relocate one event with NonLinLoc from NZGMDB's PhaseNet picks and write relocated_event.csv.

NZGMDB has already downloaded the waveforms and run PhaseNet, so this step
reuses its phase arrival table, StationXML and miniSEED folders. It runs no
second PhaseNet model and does not download data from FDSN, so it needs no
TensorFlow environment. Only the NonLinLoc binaries and the 3-D SFile are needed.
"""

import re
import traceback
from pathlib import Path
from typing import Annotated, Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from obspy import UTCDateTime, read, read_inventory
from obspy.geodetics import gps2dist_azimuth

from auto_cmt.nonlinloc import nonlinloc_relocation as nll
from auto_cmt.nonlinloc.auto_relocation import get_max_radius
from auto_cmt.run_cmt import load_event_row
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)

RELOCATED_EVENT_FILENAME = "relocated_event.csv"

# Hypocentre install (see /scratch/joel_tmp/reloc/SETUP_NOTES.md)
DEFAULT_SFILE = Path("/scratch/joel_tmp/reloc/vm/nz_gmdb_1km_300km_ep_q.sfile")
DEFAULT_NLL_BIN = Path("/scratch/joel_tmp/reloc/NonLinLoc/src/bin")
MODEL_CRS = "EPSG:2193"

# Settings of the v0.4.0 relocation notebook (auto_relocation_cmt_v040.ipynb)
# Acquisition: ground-level broadband stations, one record per station, within
# RADIUS_SCALE_FACTOR x get_max_radius(magnitude) of the epicentre
CHANNEL_PRIORITY = ("HH", "BH")
GROUND_LEVEL_TOLERANCE_M = 1e-6
RADIUS_SCALE_FACTOR = 1.8
# get_max_radius is tabulated for M3.5-8, magnitudes outside are clipped
RADIUS_MAGNITUDE_RANGE = (3.5, 8.0)
MIN_PICK_SCORE = {"P": 0.30, "S": 0.20}
SCREENING = {
    "taup_model": "iasp91",
    "max_residual_s": {"P": 5.0, "S": 8.0},
    "gate_action": "reject",
    "phase_sigma_s": {"P": 0.4, "S": 0.4},
}
LOCATION = {
    "method": "EDT_OT_WT",
    "min_picks": 5,
    "min_s_picks": 2,
    "min_stations": 4,
    "model_sigma_s": 0.25,
}
GRID_SPACING_KM = 1.0
GRID_PADDING_KM = 20.0
SEARCH_HALF_WIDTH_KM = 50.0
# Travel time grid bottom: the notebook's 250 km, deeper for deep slab events
# (the automatic depth search reaches 50 km below the catalogue depth). The
# relocation code clips it to the bottom of the SFile.
MIN_GRID_BOTTOM_KM = 250.0
GRID_BOTTOM_BELOW_EVENT_KM = 60.0

RECORD_ID_PATTERN = re.compile(
    r"^(?P<evid>[^_]+)_(?P<station>[^_]+)_(?P<prefix>[A-Z]{2})_(?P<location>[^_]*)$"
)


def event_dict(event_row: pd.Series) -> dict[str, Any]:
    """
    Convert an auto_cmt event row to the relocation code's event dictionary

    Parameters
    ----------
    event_row : pd.Series
        Event row with evid, datetime, lat, lon, depth, mag

    Returns
    -------
    event : dict
        Event dictionary for the NonLinLoc relocation functions
    """
    return {
        "event_id": str(event_row["evid"]),
        "origin_time": str(UTCDateTime(str(event_row["datetime"]))),
        "event_lat": float(event_row["lat"]),
        "event_lon": float(event_row["lon"]),
        "event_depth_km": float(event_row["depth"]),
        "magnitude": float(event_row["mag"]),
    }


def relocation_radius_km(magnitude: float) -> float:
    """
    Get the notebook's station radius for the relocation

    Parameters
    ----------
    magnitude : float
        Catalogue magnitude, clipped to RADIUS_MAGNITUDE_RANGE

    Returns
    -------
    float
        Largest epicentral distance (km) of a relocation station
    """
    return get_max_radius(
        float(np.clip(magnitude, *RADIUS_MAGNITUDE_RANGE)),
        scale_factor=RADIUS_SCALE_FACTOR,
    )


def find_stationxml(stationxml_dir: Path, station: str) -> Path:
    """
    Find the StationXML of a station, named NET.STA.xml (NZGMDB main) or STA.xml

    Parameters
    ----------
    stationxml_dir : Path
        NZGMDB stationxml folder
    station : str
        Station code

    Returns
    -------
    xml_ffp : Path
        StationXML file, STA.xml (may not exist) when no file is found
    """
    matches = sorted(stationxml_dir.glob(f"*.{station}.xml"))
    return matches[0] if matches else stationxml_dir / f"{station}.xml"


def _station_row(
    record: pd.Series, xml_ffp: Path, mseed_ffp: Path, event: dict[str, Any]
) -> dict[str, Any] | None:
    """
    Build the relocation station row of one NZGMDB record

    Parameters
    ----------
    record : pd.Series
        Phase arrival table row with the parsed record_id parts
    xml_ffp : Path
        StationXML of the station
    mseed_ffp : Path
        miniSEED of the record, for the record time window
    event : dict
        Event dictionary

    Returns
    -------
    row : dict or None
        Station row in the PhaseNetResult.stations layout, None when the
        StationXML has no matching channel
    """
    origin = UTCDateTime(event["origin_time"])
    inventory = read_inventory(str(xml_ffp)).select(
        station=record["station"],
        location=record["location"],
        channel=f"{record['prefix']}?",
        time=origin,
    )
    channels = [
        (network, channel)
        for network in inventory
        for station in network
        for channel in station
    ]
    if not channels:
        return None
    network, channel = channels[0]

    header = read(str(mseed_ffp), headonly=True)
    distance_m, azimuth, back_azimuth = gps2dist_azimuth(
        event["event_lat"], event["event_lon"], channel.latitude, channel.longitude
    )
    location = record["location"]
    return {
        "station_id": nll._identifier(
            f"{network.code}.{record['station']}.{location or '--'}"
        ),
        "network": network.code,
        "station": record["station"],
        "location": location,
        "location_label": location or "--",
        "channel_prefix": record["prefix"],
        "channel_priority_rank": CHANNEL_PRIORITY.index(record["prefix"]),
        "record_id": record["record_id"],
        "station_lat": float(channel.latitude),
        "station_lon": float(channel.longitude),
        "station_elevation_m": float(channel.elevation),
        "channel_depth_m": float(channel.depth),
        "distance_km": distance_m / 1000.0,
        "azimuth_deg": azimuth,
        "back_azimuth_deg": back_azimuth,
        "phase_start_utc": str(min(tr.stats.starttime for tr in header)),
        "phase_end_utc": str(max(tr.stats.endtime for tr in header)),
    }


def load_nzgmdb_picks(
    event: dict[str, Any],
    phase_table_ffp: Path,
    stationxml_dir: Path,
    mseed_dir: Path,
    min_pick_score: dict[str, float] = MIN_PICK_SCORE,
    max_radius_km: float | None = None,
) -> tuple[nll.PhaseNetResult, pd.DataFrame]:
    """
    Turn NZGMDB's PhaseNet phase arrival table into relocation picks

    Parameters
    ----------
    event : dict
        Event dictionary from ``event_dict``
    phase_table_ffp : Path
        NZGMDB phase_arrival_table.csv (one P and one S pick per record)
    stationxml_dir : Path
        NZGMDB stationxml folder (one NET.STA.xml or STA.xml per station)
    mseed_dir : Path
        NZGMDB mseed folder of the event (record_id.mseed)
    min_pick_score : dict, optional
        Lowest PhaseNet probability kept per phase, by default MIN_PICK_SCORE
    max_radius_km : float, optional
        Largest epicentral distance of a station, by default the notebook's
        magnitude based radius (``relocation_radius_km``)

    Returns
    -------
    phase_result : PhaseNetResult
        Picks and stations in the layout ``screen_picks`` expects
    skipped_df : pd.DataFrame
        Records not used and why
    """
    phase_df = pd.read_csv(phase_table_ffp)
    parts = phase_df["record_id"].str.extract(RECORD_ID_PATTERN)
    phase_df = pd.concat([phase_df, parts], axis=1)
    phase_df["location"] = phase_df["location"].fillna("")
    phase_df = phase_df[phase_df["evid"] == event["event_id"]]
    if max_radius_km is None:
        max_radius_km = relocation_radius_km(event["magnitude"])

    skipped = []
    rows = []
    for _, record in phase_df.iterrows():
        xml_ffp = find_stationxml(stationxml_dir, record["station"])
        mseed_ffp = mseed_dir / f"{record['record_id']}.mseed"
        if record["prefix"] not in CHANNEL_PRIORITY:
            reason = f"channel {record['prefix']} not used"
        elif not xml_ffp.is_file():
            reason = f"no StationXML {xml_ffp.name}"
        elif not mseed_ffp.is_file():
            reason = f"no miniSEED {mseed_ffp.name}"
        else:
            row = _station_row(record, xml_ffp, mseed_ffp, event)
            if row is None:
                reason = "channel missing from StationXML"
            elif row["channel_depth_m"] > GROUND_LEVEL_TOLERANCE_M:
                reason = f"sensor {row['channel_depth_m']:.0f} m below ground"
            elif row["distance_km"] > max_radius_km:
                reason = f"beyond {max_radius_km:.0f} km"
            else:
                rows.append(
                    {
                        **row,
                        "p_wave_datetime": record["p_wave_datetime"],
                        "p_wave_prob": record["p_wave_prob"],
                        "p_wave_ix": record["p_wave_ix"],
                        "s_wave_datetime": record["s_wave_datetime"],
                        "s_wave_prob": record["s_wave_prob"],
                        "s_wave_ix": record["s_wave_ix"],
                    }
                )
                continue
        skipped.append({"record_id": record["record_id"], "reason": reason})
    if not rows:
        raise ValueError(f"No usable NZGMDB records in {phase_table_ffp}")

    # Keep one record per station: best channel priority, then location code
    records_df = pd.DataFrame(rows).sort_values(
        ["network", "station", "channel_priority_rank", "location"]
    )
    duplicate = records_df.duplicated(["network", "station"])
    skipped += [
        {"record_id": record_id, "reason": "other record used for this station"}
        for record_id in records_df.loc[duplicate, "record_id"]
    ]
    records_df = records_df[~duplicate].reset_index(drop=True)

    origin = UTCDateTime(event["origin_time"])
    picks = []
    for record in records_df.itertuples():
        for phase, time, score, index in (
            ("P", record.p_wave_datetime, record.p_wave_prob, record.p_wave_ix),
            ("S", record.s_wave_datetime, record.s_wave_prob, record.s_wave_ix),
        ):
            if pd.isna(time) or pd.isna(score) or float(score) < min_pick_score[phase]:
                continue
            stamp = UTCDateTime(str(time))
            picks.append(
                {
                    "station_id": record.station_id,
                    "phase": phase,
                    "pick_time_utc": str(stamp),
                    "time_from_reference_s": stamp - origin,
                    "score": float(score),
                    "phase_index": int(index),
                }
            )
    picks_df = pd.DataFrame(picks, columns=nll._PICK_COLUMNS)
    stations_df = records_df.drop(
        columns=[col for col in records_df if col.startswith(("p_wave", "s_wave"))]
    )
    input_log = stations_df[["station_id", "record_id"]].assign(status="ready")
    phase_result = nll.PhaseNetResult(picks_df, stations_df, mseed_dir, input_log)
    return phase_result, pd.DataFrame(skipped, columns=["record_id", "reason"])


def located_row(event: dict[str, Any], result: nll.RelocationResult) -> dict[str, Any]:
    """
    Build the relocated_event.csv row of a successful relocation

    Parameters
    ----------
    event : dict
        Catalogue event dictionary
    result : RelocationResult
        NonLinLoc relocation result

    Returns
    -------
    row : dict
        evid, datetime, lat, lon, depth, mag plus relocation quality columns
    """
    source = result.fixed_source
    summary = result.summary
    uncertainty = result.uncertainty
    horizontal95 = uncertainty["horizontal_95"]
    return {
        "evid": event["event_id"],
        "status": "located",
        "message": "",
        "datetime": str(source["origin_time"]),
        "lat": float(source["latitude"]),
        "lon": float(source["longitude"]),
        "depth": float(source["depth_km"]),
        "mag": event["magnitude"],
        "catalogue_datetime": event["origin_time"],
        "catalogue_lat": event["event_lat"],
        "catalogue_lon": event["event_lon"],
        "catalogue_depth": event["event_depth_km"],
        "depth95_km": float(uncertainty["vertical_95"]["half_width_km"]),
        "depth_sigma_km": float(uncertainty["depth"]["sigma_km"]),
        "h95_major_km": float(horizontal95["semi_major_km"]),
        "h95_minor_km": float(horizontal95["semi_minor_km"]),
        "h95_azimuth_deg": float(horizontal95["azimuth_deg"]),
        "time_sigma_s": summary.get("origin_time_std_s", np.nan),
        "rms_s": float(summary["rms_residual_s"]),
        "n_stations": len(summary["used_stations"]),
        "n_arrivals": int(summary["used_arrivals"]),
        "azimuth_gap_deg": float(summary["azimuth_gap_deg"]),
        "search_boundary_warning": bool(summary.get("check_search_boundary", False)),
    }


def relocate_from_nzgmdb(
    event_row: pd.Series,
    phase_table_ffp: Path,
    stationxml_dir: Path,
    mseed_dir: Path,
    output_dir: Path,
    model_sfile: Path = DEFAULT_SFILE,
    nll_bin: Path = DEFAULT_NLL_BIN,
    cache_dir: Path | None = None,
    plot: bool = True,
) -> pd.DataFrame:
    """
    Relocate one event from NZGMDB picks and write relocated_event.csv

    A failed relocation is not raised: it writes a "failed" row with the
    catalogue hypocentre, so the CMT keeps the catalogue location.

    Parameters
    ----------
    event_row : pd.Series
        Catalogue event row with evid, datetime, lat, lon, depth, mag
    phase_table_ffp : Path
        NZGMDB phase_arrival_table.csv
    stationxml_dir : Path
        NZGMDB stationxml folder
    mseed_dir : Path
        NZGMDB mseed folder of the event
    output_dir : Path
        Relocation output folder
    model_sfile : Path, optional
        3-D velocity model SFile, by default DEFAULT_SFILE
    nll_bin : Path, optional
        Folder with the Grid2Time and NLLoc binaries, by default DEFAULT_NLL_BIN
    cache_dir : Path, optional
        Travel time grid cache, by default output_dir/grids
    plot : bool, optional
        Write the relocation and residual figures, by default True

    Returns
    -------
    relocated_df : pd.DataFrame
        One-row relocated_event.csv table
    """
    matplotlib.use("Agg")
    output_dir.mkdir(parents=True, exist_ok=True)
    event = event_dict(event_row)
    try:
        phase_result, skipped_df = load_nzgmdb_picks(
            event, phase_table_ffp, stationxml_dir, mseed_dir
        )
        skipped_df.to_csv(output_dir / "skipped_records.csv", index=False)
        phase_result.stations.to_csv(output_dir / "stations.csv", index=False)
        phase_result.picks.to_csv(
            output_dir / "pick_candidates_nzgmdb.csv", index=False
        )

        selection = nll.screen_picks(
            event, phase_result, output_dir=output_dir / "picks", **SCREENING
        )
        grid_bottom_km = max(
            MIN_GRID_BOTTOM_KM, event["event_depth_km"] + GRID_BOTTOM_BELOW_EVENT_KM
        )
        result, _ = nll.relocate(
            event,
            phase_result.stations,
            selection,
            model_sfile,
            output_dir,
            nll_bin=nll_bin,
            model_crs=MODEL_CRS,
            cache_dir=cache_dir or output_dir / "grids",
            run_label="network",
            grid_spacing_km=GRID_SPACING_KM,
            grid_padding_km=GRID_PADDING_KM,
            grid_bottom_km=grid_bottom_km,
            search_half_width_km=SEARCH_HALF_WIDTH_KM,
            options=nll.NonLinLocOptions(**LOCATION),
        )
        row = located_row(event, result)
        if plot:
            figure_dir = output_dir / "figures"
            for plot_func in (nll.plot_relocation, nll.plot_residuals):
                plt.close(plot_func(result, output_dir=figure_dir, formats=("png",)))
    except Exception as error:  # noqa: BLE001 - any failure keeps the catalogue
        traceback.print_exc()
        row = {
            "evid": event["event_id"],
            "status": "failed",
            "message": str(error).splitlines()[0][:300] if str(error) else repr(error),
            "datetime": event["origin_time"],
            "lat": event["event_lat"],
            "lon": event["event_lon"],
            "depth": event["event_depth_km"],
            "mag": event["magnitude"],
        }
    relocated_df = pd.DataFrame([row])
    relocated_df.to_csv(output_dir / RELOCATED_EVENT_FILENAME, index=False)
    print(f"\nRelocation {row['status']}: {relocated_df.iloc[0].to_dict()}")
    return relocated_df


@cli.from_docstring(app)
def relocate_event(
    event_id: Annotated[str, typer.Argument()],
    event_csv_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    phase_table_ffp: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    stationxml_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    mseed_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output_dir: Annotated[Path, typer.Argument(file_okay=False)],
    model_sfile: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_SFILE,
    nll_bin: Annotated[
        Path, typer.Option(exists=True, file_okay=False)
    ] = DEFAULT_NLL_BIN,
    cache_dir: Annotated[Path | None, typer.Option(file_okay=False)] = None,
    plot: Annotated[bool, typer.Option()] = True,
) -> None:
    """
    Relocate one event with NonLinLoc from NZGMDB's PhaseNet picks.

    Parameters
    ----------
    event_id : str
        GeoNet event ID.
    event_csv_path : Path
        Event CSV with evid, datetime, lat, lon, depth, mag.
    phase_table_ffp : Path
        NZGMDB phase_arrival_table.csv.
    stationxml_dir : Path
        NZGMDB stationxml folder.
    mseed_dir : Path
        NZGMDB mseed folder of the event.
    output_dir : Path
        Relocation output folder (relocated_event.csv is written here).
    model_sfile : Path, optional
        3-D velocity model SFile.
    nll_bin : Path, optional
        Folder with the Grid2Time and NLLoc binaries.
    cache_dir : Path, optional
        Travel time grid cache, by default output_dir/grids.
    plot : bool, optional
        Write the relocation and residual figures.
    """
    relocate_from_nzgmdb(
        load_event_row(event_id, event_csv_path),
        phase_table_ffp,
        stationxml_dir,
        mseed_dir,
        output_dir,
        model_sfile,
        nll_bin,
        cache_dir,
        plot,
    )


if __name__ == "__main__":
    app()
