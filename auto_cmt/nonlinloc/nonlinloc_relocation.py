"""PhaseNet + NonLinLoc 3D earthquake relocation from a native SW4 SFile.

High-level interface: ``auto_relocation.AutoRelocator`` or
``auto_relocation.auto_relocate``. The scientific functions here remain usable
individually in the sequence ``acquire_waveforms`` -> ``run_phasenet`` ->
``screen_picks`` -> ``relocate``. Each public function now documents inputs,
units, outputs and the distinction between TauP screening and SFile-derived
3D travel times. Use ``plot_picks``, ``plot_relocation_geographic``
(``plot_relocation`` is a compatible alias), ``plot_velocity_model``, and
``plot_residuals`` for diagnostics;
``load_relocation`` reopens a completed run.

Geography uses degrees, times are UTC, distances/depths are kilometres.
Native travel-time coordinates use rotated SW4 x/y and positive-down z (km).
The SFile's physical generation CRS must be specified separately.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from functools import lru_cache
import shutil
import time
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read, read_inventory
from obspy.geodetics import gps2dist_azimuth
from obspy.taup import TauPyModel
from scipy.interpolate import RegularGridInterpolator

from .sfile_reader import SFile
from .nonlinloc_vm import VelocityModel3D, load_velocity_model
from .auto_relocation import get_max_radius  # One local implementation, no MTtime dependency.


_PHASES = ("P", "S")
_PHASE_LISTS = {"P": ["P", "p", "Pn", "Pg"], "S": ["S", "s", "Sn", "Sg"]}
_ID_COLUMNS = ("event_id", "station_id", "network", "station", "location", "location_label",
               "channel_prefix", "phase", "pick_time_utc", "origin_time")
_COMPONENTS = ("ZNE", "Z12", "123")
_STATION_AXES = ["x_km", "y_km", "z_km"]
_PICK_COLUMNS = ["station_id", "phase", "pick_time_utc", "time_from_reference_s", "score", "phase_index"]


def _path(value):
    """Expand and resolve a file or directory path without reading its contents."""
    return Path(value).expanduser().resolve()


def _identifier(value, max_length=63):
    """Validate that an event/station identifier is safe for native filenames."""
    value = str(value)
    if len(value) > max_length or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid event or station identifier: {value!r}")
    return value


def _event(event: Mapping) -> dict:
    """Normalise required event fields, UTC time, coordinates and magnitude."""
    record = {key: event[key] for key in
              ("event_id", "origin_time", "event_lat", "event_lon", "event_depth_km")}
    record["event_id"] = _identifier(record["event_id"])
    record["origin_time"] = str(UTCDateTime(record["origin_time"]))
    for key in ("event_lat", "event_lon", "event_depth_km"):
        record[key] = float(record[key])
    if (not np.isfinite([record["event_lat"], record["event_lon"], record["event_depth_km"]]).all()
            or abs(record["event_lat"]) > 90 or abs(record["event_lon"]) > 180
            or record["event_depth_km"] < 0):
        raise ValueError("Use finite geographic coordinates and a nonnegative event_depth_km.")
    if event.get("magnitude") is not None:
        record["magnitude"] = float(event["magnitude"])
        if not np.isfinite(record["magnitude"]):
            raise ValueError("Use a finite magnitude or omit it.")
    return record


def _write_json(path, data):
    """Atomically write a JSON file in its destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            json.dump(data, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def _read_csv(path, *, keep_default_na=True):
    """Read a cached CSV without coercing event/station IDs to numbers."""
    return pd.read_csv(path, dtype={key: str for key in _ID_COLUMNS}, keep_default_na=keep_default_na,
                       float_precision="round_trip")


def _key(data):
    """Return a short deterministic SHA-256 key for JSON-compatible metadata."""
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def _file_id(path):
    """Fingerprint a file by absolute path, size and modification time."""
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def _open_velocity_model(source, crs="EPSG:2193"):
    """Context-manager adapter for native SFile paths or prepared CSV models."""
    if isinstance(source, VelocityModel3D):
        return nullcontext(source)
    return SFile(source, crs=crs)


def _velocity_model_identity(source):
    """Distinguish custom CSV configuration/content from native HDF5 metadata."""
    return ["tabular_3d", source.fingerprint] if isinstance(source, VelocityModel3D) else _file_id(_path(source))


def _by_phase(values, name, *, lower=0., upper=math.inf, inclusive=True):
    """Expand a scalar or P/S mapping into validated per-phase float values."""
    result = {p: float(values[p] if isinstance(values, Mapping) else values) for p in _PHASES}
    if not all(np.isfinite(v) and (v >= lower if inclusive else v > lower) and v <= upper
               for v in result.values()):
        raise ValueError(f"Invalid {name}: {result}")
    return result


def _travel_times(taup, event, lat, lon):
    """Return first 1D TauP P and S travel times for the reference event."""
    arrivals = taup.get_travel_times_geo(
        source_depth_in_km=event["event_depth_km"], source_latitude_in_deg=event["event_lat"],
        source_longitude_in_deg=event["event_lon"], receiver_latitude_in_deg=lat,
        receiver_longitude_in_deg=lon, phase_list=_PHASE_LISTS["P"] + _PHASE_LISTS["S"],
    )
    return {p: min((a.time for a in arrivals if a.name in _PHASE_LISTS[p]), default=np.nan)
            for p in _PHASES}


def _station_families(inventory, priority, ground_level, time):
    """Select available 3C channel families from FDSN StationXML.

    ``ground_level=True`` requires all three channel sensor depths to be
    approximately zero metres relative to station ground level (tolerance
    1e-6 m). Station elevation above sea level is not a ground-level test.
    Every returned row records its *actual* ``ground_level`` status, including
    when the filter is disabled. The channel family must also have consistent
    3C coordinates, depths, and sample rates, with active channel epochs.
    """
    stations = {}
    for net in inventory:
        for sta in net:
            groups = {}
            for ch in sta:
                prefix = ch.code[:2]
                if prefix in priority and ch.is_active(time=time):
                    groups.setdefault((ch.location_code or "", prefix), {})[ch.code[-1:]] = ch
            for (location, prefix), channels in groups.items():
                for scheme in _COMPONENTS:
                    if not set(scheme).issubset(channels):
                        continue
                    triplet = [channels[s] for s in scheme]
                    geometry = np.array([[ch.latitude, ch.longitude, ch.elevation, ch.depth,
                                          ch.sample_rate] for ch in triplet], dtype=float)
                    is_ground = bool(np.all(np.abs(geometry[:, 3]) <= 1e-6))
                    if (not np.isfinite(geometry).all()
                            or np.any(np.ptp(geometry, axis=0) > [1e-4, 1e-4, 1., 1e-6, 1e-8])
                            or geometry[0, 4] <= 0 or np.any(geometry[:, 3] < 0)
                            or (ground_level and not is_ground)):
                        continue
                    lat, lon, elev, depth, rate = geometry.mean(axis=0)
                    row = dict(
                        station_id=_identifier(f"{net.code}.{sta.code}.{location or '--'}"),
                        network=net.code, station=sta.code, location=location,
                        location_label=location or "--", channel_prefix=prefix, component_scheme=scheme,
                        selected_channels=",".join(ch.code for ch in triplet),
                        channels=",".join(sorted(ch.code for ch in triplet)),
                        channel_priority_rank=priority.index(prefix), sample_rate=rate,
                        station_lat=lat, station_lon=lon, station_elevation_m=elev, channel_depth_m=depth,
                        site_lat=float(sta.latitude), site_lon=float(sta.longitude),
                        site_elevation_m=float(sta.elevation), ground_level=is_ground,
                    )
                    rank = (priority.index(prefix), _COMPONENTS.index(scheme), -rate, location)
                    stations.setdefault((net.code, sta.code), []).append((rank, row))
                    break
    return (row for families in stations.values() for _, row in sorted(families, key=lambda item: item[0]))


def _triplet(stream, station):
    """Select the named 3C traces and reject gaps or missing components."""
    selected = stream.select(network=station["network"], station=station["station"],
                             location=station["location"])
    codes = set(station["selected_channels"].split(","))
    selected.traces = [tr for tr in selected if tr.stats.channel in codes]
    if any(gap[-1] > 0 for gap in selected.get_gaps()):
        raise ValueError("A selected waveform channel has a sample gap.")
    selected.merge(method=0)
    if (len(selected) != 3 or {tr.stats.channel for tr in selected} != codes
            or any(np.ma.is_masked(tr.data) for tr in selected)):
        raise ValueError("Need three continuous selected channels.")
    return selected


def _validate_waveforms(stream, inventory, row, start, end, time):
    """Check selected three-component waveform span and StationXML epochs."""
    stream = _triplet(stream, row)
    tolerance = max(tr.stats.delta for tr in stream) + 1e-6
    if max(tr.stats.starttime for tr in stream) > start + tolerance or min(
            tr.stats.endtime for tr in stream) < end - tolerance:
        raise ValueError("Waveforms do not cover the requested interval.")
    expected = [row[key] for key in ("station_lat", "station_lon", "station_elevation_m", "channel_depth_m")]
    for tr in stream:
        epoch = inventory.select(network=tr.stats.network, station=tr.stats.station,
                                 location=tr.stats.location, channel=tr.stats.channel, time=time)
        if not any((ch.start_date is None or ch.start_date <= start+tolerance)
                   and (ch.end_date is None or ch.end_date >= end-tolerance)
                   for net in epoch for sta in net for ch in sta):
            raise ValueError(f"StationXML epoch does not cover the request for {tr.id}.")
        try:
            inventory.get_response(tr.id, time)
            meta = inventory.get_channel_metadata(tr.id, time)
        except Exception as exc:
            # ObsPy Inventory raises a plain Exception for a missing epoch.
            raise ValueError(f"Missing StationXML response or channel epoch for {tr.id}.") from exc
        observed = [meta[key] for key in ("latitude", "longitude", "elevation", "local_depth")]
        if (not np.allclose(observed, expected, atol=[1e-4, 1e-4, 1., 1e-6], rtol=0)
                or not np.isfinite([meta["azimuth"], meta["dip"]]).all()):
            raise ValueError(f"StationXML geometry or orientation differs for {tr.id}.")
    return stream


def _normalise_origin_window(origin_window):
    """Validate an optional explicit origin-relative acquisition window.

    Returns None or a portable JSON-ready mapping of ``t_before_s`` and
    ``t_after_s``. No moment-tensor workflow is imported.
    """
    if origin_window is None:
        return None
    if not isinstance(origin_window, Mapping) or set(origin_window) != {"t_before_s", "t_after_s"}:
        raise ValueError("origin_window must supply exactly t_before_s and t_after_s in seconds.")
    window = {key: float(origin_window[key]) for key in ("t_before_s", "t_after_s")}
    if not np.isfinite(list(window.values())).all() or min(window.values()) < 0.:
        raise ValueError("origin_window times must be nonnegative finite seconds.")
    return window


def acquire_waveforms(
    event, output_dir, *, client="GEONET", min_radius_km=0., max_radius_km=None,
    before_p_s=30., after_s_s=300., after_p_s=None, taup_model="iasp91",
    channels=("HH?", "BH?", "HN?", "BN?"), channel_priority=("HH", "BH", "HN", "BN"),
    ground_level=True, download=True, overwrite=False, raw_dir=None,
    radius_scale_factor=1.66, origin_window=None, download_workers=1,
):
    """Archive FDSN three-component waveforms and StationXML for one event.
    
    Parameters
    ----------
    event : mapping
        Required ``event_id``, ``origin_time`` (UTC), ``event_lat``,
        ``event_lon``, and ``event_depth_km`` (positive down); optionally
        ``magnitude``. The reference hypocentre determines TauP request windows.
    output_dir : str or Path
        Destination for ``raw/waveforms``, ``raw/stationxml`` and ``metadata``.
    client : str, ObsPy FDSN Client, or sequence
        Named provider (default ``GEONET``) or ordered fallback providers.
    min_radius_km, max_radius_km : float or None
        Inclusive epicentral distances in km. When ``max_radius_km=None``
        (default), use ``get_max_radius(event['magnitude'], radius_scale_factor)``.
        An explicit numeric maximum overrides the magnitude rule.
    before_p_s, after_s_s : float
        Request window from ``first predicted P - before_p_s`` to ``first
        predicted S + after_s_s``. ``after_p_s`` instead anchors the end to P.
    channels, channel_priority
        Channel wildcards (e.g. HH?, BH?) and ranked two-character prefixes.
    ground_level : bool, default True
        Require all three selected sensors to have zero StationXML channel
        depth (within 1e-6 m). This excludes borehole/downhole sensors, not
        elevated ground stations. Returned station rows record their *actual*
        ground-level status, regardless of the filter setting.
    download : bool
        True discovers/updates and safely reuses complete archived records;
        False reopens a previously saved matching acquisition offline.
    overwrite, raw_dir, download_workers
        Re-download or share raw archives, and control parallel FDSN requests.
    radius_scale_factor : float, default 1.66
        Multiplier for the magnitude-dependent radius; only used when the
        maximum radius is None. The lookup is local to this package.
    origin_window : mapping or None
        Optional independent acquisition time extension with explicit
        ``{'t_before_s': seconds, 't_after_s': seconds}`` relative to origin.
        Does not import BayesISOLA; omit when standard P/S windows suffice.
    
    Returns
    -------
    stations : pandas.DataFrame
        One accepted three-component family per acquired station with exact
        ``station_id`` (network.station.location), geographic coordinates,
        distance/azimuth, predicted onsets, miniSEED and StationXML paths.
    download_log : pandas.DataFrame
        Details of accepted, reused, failed and excluded station families.
    
    Notes
    -----
    The archived data are checked for sample gaps, time span, valid three-
    component channel orientations and compatible metadata inside this function.
    A 1D TauP prediction is for acquisition and pick gating, *not* for the 3D
    NonLinLoc travel-time calculation."""
    from obspy.clients.fdsn import Client
    from obspy.clients.fdsn.header import FDSNException

    event = _event(event)
    origin = UTCDateTime(event["origin_time"])
    out = _path(output_dir)
    meta = out / "metadata"
    raw = _path(raw_dir) if raw_dir is not None else out/"raw"
    if download_workers < 1 or download_workers != int(download_workers):
        raise ValueError("Set download_workers to a positive integer.")
    window = _normalise_origin_window(origin_window)
    auto_radius = max_radius_km is None
    if auto_radius:
        if "magnitude" not in event:
            raise ValueError("Supply event magnitude when max_radius_km=None, or provide an explicit radius.")
        max_radius_km = get_max_radius(event["magnitude"], scale_factor=radius_scale_factor)
    priority = tuple(str(p).upper() for p in channel_priority)
    if not priority or len(set(priority)) != len(priority) or any(len(p) != 2 for p in priority):
        raise ValueError("channel_priority needs unique two-character prefixes.")
    patterns = (channels,) if isinstance(channels, str) else tuple(channels)
    tail = float(after_p_s if after_p_s is not None else after_s_s)
    if (not np.isfinite([min_radius_km, max_radius_km, before_p_s, tail]).all()
            or not 0 <= min_radius_km < max_radius_km or before_p_s < 0 or tail < 0):
        raise ValueError("Check the epicentral distance annulus and nonnegative window lengths.")
    providers = list(client) if isinstance(client, (list, tuple)) else [client]
    provider_names = [str(c) if isinstance(c, str) else str(getattr(c, "base_url", type(c).__name__))
                      for c in providers]
    settings = dict(event=event, clients=provider_names, min_radius_km=float(min_radius_km),
                    max_radius_km=float(max_radius_km), before_p_s=float(before_p_s),
                    end_phase="P" if after_p_s is not None else "S", post_arrival_s=tail,
                    taup_model=str(taup_model), channels=list(patterns), channel_priority=list(priority),
                    ground_level=bool(ground_level))
    if raw_dir is not None or window is not None:
        settings.update(raw_dir=str(raw), origin_window=window,
                        radius_scale_factor=float(radius_scale_factor))
    elif auto_radius:
        # Preserve the configuration policy in the archive identity.
        settings["radius_scale_factor"] = float(radius_scale_factor)
    request_file = meta / "acquisition.json"
    if not download:
        saved = json.loads(request_file.read_text()) if request_file.is_file() else None
        if saved is None or {k: v for k, v in saved.items() if k != "clients"} != {
                k: v for k, v in settings.items() if k != "clients"}:
            raise ValueError(f"Acquisition settings differ or are missing in {meta}. Set download=True.")
        stations = _read_csv(meta / "stations_downloaded.csv", keep_default_na=False)
        for row in stations.to_dict("records"):
            try:
                _validate_waveforms(read(row["waveform_path"]), read_inventory(row["stationxml_path"]),
                                    row, UTCDateTime(row["request_starttime"]),
                                    UTCDateTime(row["request_endtime"]), origin+row["p_arrival_s"])
            except (OSError, TypeError, ValueError, LookupError) as exc:
                raise ValueError(f"Invalid archived record for {row['station_id']}. Set download=True.") from exc
        return stations, _read_csv(meta / "download_log.csv")
    for folder in (raw/"waveforms", raw/"stationxml", meta):
        folder.mkdir(parents=True, exist_ok=True)
    taup = TauPyModel(model=str(taup_model))
    log, candidates = [], []
    # The padded spherical query is followed by an exact geodesic distance test.
    query_padding_km = max(2., 0.01 * max_radius_km)
    for provider, label in zip(providers, provider_names):
        try:
            service = Client(provider, timeout=45) if isinstance(provider, str) else provider
            inv = service.get_stations(
                latitude=event["event_lat"], longitude=event["event_lon"],
                minradius=max(0., min_radius_km-query_padding_km)/111.195,
                maxradius=min(180., (max_radius_km+query_padding_km)/111.195),
                starttime=origin, endtime=origin+1., channel=",".join(patterns), level="channel",
            )
        except (FDSNException, OSError) as exc:
            log.append(dict(fdsn_client=label, status="client_failed", reason=str(exc)))
            continue
        for row in _station_families(inv, priority, ground_level, origin):
            row.update(event, fdsn_client=label, min_radius_km=min_radius_km, max_radius_km=max_radius_km)
            distance, az, baz = gps2dist_azimuth(event["event_lat"], event["event_lon"],
                                                 row["station_lat"], row["station_lon"])
            distance /= 1000.
            row.update(distance_km=distance, azimuth_deg=az, back_azimuth_deg=baz,
                       r_epi=distance, r_azi=np.deg2rad(az))
            if not min_radius_km <= distance <= max_radius_km:
                log.append(dict(row, status="distance_excluded"))
                continue
            tt = _travel_times(taup, event, row["station_lat"], row["station_lon"])
            row.update(p_arrival_s=tt["P"], s_arrival_s=tt["S"])
            if not np.isfinite([tt["P"], tt[settings["end_phase"]]]).all():
                log.append(dict(row, status="arrival_missing"))
                continue
            candidates.append((service, row))

    if window is not None:
        _write_json(meta/"acquisition_window.json", window)

    groups = {}
    for service, row in candidates:
        groups.setdefault((row["network"], row["station"]), []).append((service, row))

    def acquire_one(families):
        records = []
        for service, row in families:
            sid = row["station_id"]
            response_time = origin+row["p_arrival_s"]
            start = response_time-before_p_s
            end = origin+row[f"{settings['end_phase'].lower()}_arrival_s"]+tail
            if window is not None:
                start = min(start, origin-window["t_before_s"])
                end = max(end, origin+window["t_after_s"])
            row.update(request_starttime=str(start), request_endtime=str(end))
            if end <= start:
                records.append(dict(row, status="empty_window"))
                continue
            stem = f"{sid}.{row['channel_prefix']}"
            with _grid_lock(raw/"locks"/stem):
                wave, xml, status = _waveform_paths(
                    raw, stem, row, start, end, response_time, overwrite, preserve=raw_dir is not None,
                )
                if status != "existing":
                    padding = 2./row["sample_rate"]
                    request = dict(network=row["network"], station=row["station"],
                                   location=row["location_label"], channel=row["selected_channels"],
                                   starttime=start-padding, endtime=end+padding)
                    try:
                        response = service.get_stations(**request, level="response")
                        stream = _validate_waveforms(service.get_waveforms(**request), response, row,
                                                     start, end, response_time)
                        with tempfile.TemporaryDirectory(dir=raw) as temp:
                            tmp_wave, tmp_xml = Path(temp)/wave.name, Path(temp)/xml.name
                            stream.write(str(tmp_wave), format="MSEED")
                            response.write(str(tmp_xml), format="STATIONXML")
                            tmp_xml.replace(xml)
                            tmp_wave.replace(wave)
                    except (FDSNException, OSError, TypeError, ValueError, LookupError) as exc:
                        records.append(dict(row, status="download_failed", reason=str(exc)))
                        continue
            row.update(waveform_path=str(wave), stationxml_path=str(xml), download_status=status)
            return row, [*records, dict(row, status=status)]
        return None, records

    with ThreadPoolExecutor(max_workers=int(download_workers)) as pool:
        outcomes = list(pool.map(acquire_one, groups.values()))
    accepted = [row for row, _ in outcomes if row is not None]
    log.extend(record for _, records in outcomes for record in records)
    download_log = pd.DataFrame(log)
    download_log.to_csv(meta/"download_log.csv", index=False)
    if not accepted:
        raise RuntimeError(f"No complete station records. See {meta/'download_log.csv'}.")
    stations = pd.DataFrame(accepted).sort_values(["distance_km", "station_id"], ignore_index=True)
    stations.to_csv(meta/"stations_downloaded.csv", index=False)
    pd.DataFrame([dict(event, **{k: v for k, v in settings.items() if k != "event"})]).to_csv(
        meta/"event.csv", index=False)
    _write_json(request_file, settings)
    return stations, download_log


def _waveform_paths(raw, stem, row, start, end, response_time, overwrite, *, preserve):
    """Locate valid cached miniSEED/StationXML files or choose new paths."""
    wave_dir, xml_dir = raw/"waveforms", raw/"stationxml"
    wave, xml = wave_dir/f"{stem}.mseed", xml_dir/f"{stem}.xml"
    if not overwrite:
        for candidate in [wave, *sorted(wave_dir.glob(f"{stem}.*.mseed"))]:
            response = xml_dir/f"{candidate.stem}.xml"
            if not candidate.is_file() or not response.is_file():
                continue
            try:
                _validate_waveforms(read(candidate), read_inventory(response), row, start, end, response_time)
                return candidate, response, "existing"
            except (OSError, TypeError, ValueError, LookupError):
                continue
    if preserve:
        window = _key([row["selected_channels"], str(start), str(end)])[:12]
        wave, xml = wave_dir/f"{stem}.{window}.mseed", xml_dir/f"{stem}.{window}.xml"
    status = ("overwritten" if overwrite else "refreshed") if wave.exists() or xml.exists() else "downloaded"
    return wave, xml, status


@dataclass
class PhaseNetResult:
    """Complete PhaseNet inference outputs.
    
    ``picks`` contains all candidate onset detections (UTC and scores),
    ``stations`` has aligned/usable waveform metadata, ``input_dir`` holds
    prepared 100 Hz three-component miniSEED and ``input_log`` documents
    preprocessing successes/failures. Passed directly to ``screen_picks``."""

    picks: pd.DataFrame
    stations: pd.DataFrame
    input_dir: Path
    input_log: pd.DataFrame


def _phase_input(row):
    """Rotate, align and resample one archived 3C record to 100 Hz."""
    start, end = UTCDateTime(row["request_starttime"]), UTCDateTime(row["request_endtime"])
    stream = _triplet(read(str(row["waveform_path"]), format="MSEED", starttime=start, endtime=end), row)
    inv = read_inventory(str(row["stationxml_path"]))
    try:
        orientations = [inv.get_orientation(tr.id, tr.stats.starttime) for tr in stream]
    except Exception as exc:
        raise ValueError("Missing orientation for a prepared waveform channel.") from exc
    expected = {"Z": (0., -90.), "N": (0., 0.), "E": (90., 0.)}
    aligned = (row["component_scheme"] == "ZNE" and all(
        abs(o["dip"]-expected[tr.stats.channel[-1]][1]) <= 0.1
        and (tr.stats.channel.endswith("Z") or
             abs((o["azimuth"]-expected[tr.stats.channel[-1]][0]+180.) % 360.-180.) <= 0.1)
        for tr, o in zip(stream, orientations)
    ))
    if not aligned:
        stream.rotate("->ZNE", inventory=inv, components=[row["component_scheme"]])
    st = Stream([stream.select(channel=f"{row['channel_prefix']}{c}")[0] for c in "ZNE"])
    first = max(start, *(tr.stats.starttime for tr in st))
    last = min(end, *(tr.stats.endtime for tr in st))
    npts = int(np.floor((last-first)*100.+1e-5))+1
    if npts < 3000:
        raise ValueError("Less than 30 s of common data for the PhaseNet checkpoint.")
    for tr in st:
        if tr.stats.sampling_rate > 100.:
            tr.filter("lowpass", freq=45., zerophase=True)
        if tr.stats.sampling_rate != 100. or abs(tr.stats.starttime-first) > 1e-6 or tr.stats.npts != npts:
            tr.interpolate(100., method="linear", starttime=first, npts=npts)
        tr.data = np.ascontiguousarray(tr.data, dtype=np.float32)
        if not np.isfinite(tr.data).all() or not np.ptp(tr.data):
            raise ValueError(f"Flat or nonfinite waveform on {tr.id}.")
    return st


def run_phasenet(
    event, stations, output_dir, *, phasenet_repo=None, checkpoint=None,
    include_station_ids=None, drop_stations=(), min_pick_score=0.30, overwrite=False,
) -> PhaseNetResult:
    """Prepare three-component inputs and run the installed PhaseNet checkpoint.
    
    Parameters
    ----------
    event : mapping
        Same event dictionary used for waveform acquisition.
    stations : pandas.DataFrame
        Table returned by ``acquire_waveforms``. The raw files are unchanged.
    output_dir : str or Path
        Base folder for a content-keyed ``phasenet/<hash>/`` cache.
    phasenet_repo, checkpoint : path or None
        Source checkout containing ``phasenet/predict.py`` and a compatible
        pretrained checkpoint with its ``checkpoint`` metadata file.
    include_station_ids, drop_stations : iterable or None
        Exact network.station.location IDs, e.g. ``NZ.ABC.10``. The wrapper
        resolves abbreviations in ``drop_stations`` before calling this function;
        standalone core calls should supply exact IDs.
    min_pick_score : float or mapping
        PhaseNet candidate detection threshold, scalar or per-phase ``P/S``.
    overwrite : bool
        Force checkpoint inference instead of loading a completed matching cache.
    
    Returns
    -------
    PhaseNetResult
        ``.picks``: *all* detected candidate phases with UTC picks and scores;
        ``.stations``: successfully prepared station rows; ``.input_dir``:
        aligned 100 Hz miniSEEDs; ``.input_log``: preparation status/reasons.
    
    Notes
    -----
    Runs ``predict.py`` as a subprocess using the *active Python interpreter*.
    The verified PhaseNet TensorFlow/Keras environment is a prerequisite. The
    source/checkpoint fingerprints, thresholds, input files and interpreter are
    part of the cache key. A candidate is not yet an accepted relocation pick."""
    event = _event(event)
    origin = UTCDateTime(event["origin_time"])
    thresholds = _by_phase(min_pick_score, "min_pick_score", upper=1.)
    repo = _path(phasenet_repo or Path.home()/"dev/PhaseNet-relocation")
    checkpoint = _path(checkpoint or repo/"model/190703-214543")
    predict = repo/"phasenet/predict.py"
    if not predict.is_file() or not (checkpoint/"checkpoint").is_file():
        raise FileNotFoundError(f"PhaseNet checkout or checkpoint missing in {repo} / {checkpoint}.")
    chosen = stations.set_index("station_id", drop=False, verify_integrity=True)
    if include_station_ids is not None:
        missing = set(include_station_ids) - set(chosen.index)
        if missing:
            print("Requested stations missing from the archive:", ", ".join(sorted(missing)))
        chosen = chosen.loc[chosen.index.isin(include_station_ids)]
    chosen = chosen.loc[~chosen.index.isin(drop_stations)].sort_index().copy()
    if chosen.empty:
        raise ValueError("The station selection is empty.")
    chosen["location"] = chosen["location"].fillna("")
    identity = dict(format_version=1, event=event, thresholds=thresholds,
                    interpreter=sys.executable, versions=_versions(),
                    script=[_file_id(p) for p in sorted((repo/"phasenet").glob("*.py"))],
                    checkpoint=[_file_id(p) for p in sorted(checkpoint.iterdir()) if p.is_file()],
                    records=[[_identifier(r.station_id), r.request_starttime, r.request_endtime,
                              r.selected_channels, r.component_scheme,
                              _file_id(_path(r.waveform_path)), _file_id(_path(r.stationxml_path))]
                             for r in chosen.itertuples()])
    work = _path(output_dir)/"phasenet"/_key(identity)
    inputs = work/"input"
    inputs.mkdir(parents=True, exist_ok=True)
    done, log_path = work/"complete.json", work/"predict.log"
    if done.is_file() and not overwrite:
        prep = _read_csv(work/"input_log.csv", keep_default_na=False)
        ready = prep.loc[prep.status.eq("ready")]
        if (work/"candidates.csv").is_file() and all((inputs/f"{sid}.mseed").is_file() for sid in ready.station_id):
            return PhaseNetResult(_read_csv(work/"candidates.csv"), _phase_stations(chosen, ready), inputs, prep)
    done.unlink(missing_ok=True)

    notes, starts, sizes = [], {}, {}
    for sid, row in chosen.iterrows():
        try:
            stream = _phase_input(row)
            stream.write(str(inputs/f"{sid}.mseed"), format="MSEED", encoding="FLOAT32")
            tr = stream[0]
            starts[sid], sizes[sid] = tr.stats.starttime, tr.stats.npts
            notes.append((sid, "ready", "", str(tr.stats.starttime), str(tr.stats.endtime), tr.stats.npts))
        except (OSError, TypeError, ValueError, IndexError, LookupError) as exc:
            notes.append((sid, "skipped", str(exc), "", "", 0))
    prep = pd.DataFrame(notes, columns=["station_id", "status", "reason", "phase_start_utc",
                                        "phase_end_utc", "npts_at_100hz"])
    prep.to_csv(work/"input_log.csv", index=False)
    if not starts:
        raise RuntimeError(f"No usable PhaseNet inputs. See {work/'input_log.csv'}.")
    data_list = work/"input.csv"
    pd.DataFrame({"fname": [f"{sid}.mseed" for sid in starts]}).to_csv(data_list, index=False)
    raw = work/"picks.csv"
    raw.unlink(missing_ok=True)
    cmd = [sys.executable, str(predict), "--model_dir", str(checkpoint), "--format", "mseed",
           "--data_dir", str(inputs), "--data_list", str(data_list), "--result_dir", str(work),
           "--result_fname", "picks", "--sampling_rate", "100", "--batch_size", "1",
           "--min_p_prob", str(thresholds["P"]), "--min_s_prob", str(thresholds["S"])]
    env = dict(os.environ, TF_USE_LEGACY_KERAS="1", CUDA_VISIBLE_DEVICES="-1",
               TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with log_path.open("w") as log:
        status = subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    if status.returncode or (not raw.is_file() and "Done with 0 P-picks and 0 S-picks" not in log_path.read_text()):
        raise RuntimeError(f"PhaseNet failed. See {log_path}\n" + _tail(log_path))
    rows = []
    if raw.is_file():
        for pick in pd.read_csv(raw).itertuples(index=False):
            sid = Path(pick.file_name).stem
            i = int(pick.phase_index)
            stamp = starts[sid]+i/100.
            if not 0 <= i < sizes[sid] or abs(stamp-UTCDateTime(pick.phase_time)) > 0.003:
                raise ValueError(f"PhaseNet timestamp/sample index mismatch for {sid}.")
            rows.append((sid, pick.phase_type, str(stamp), stamp-origin, float(pick.phase_score), i))
    picks = pd.DataFrame(rows, columns=_PICK_COLUMNS).sort_values(
        ["station_id", "time_from_reference_s"], ignore_index=True)
    picks.to_csv(work/"candidates.csv", index=False)
    _write_json(done, identity)
    return PhaseNetResult(picks, _phase_stations(chosen, prep.loc[prep.status.eq("ready")]), inputs, prep)


def _phase_stations(chosen, ready):
    """Join successfully prepared PhaseNet inputs to station metadata."""
    columns = ["station_id", "phase_start_utc", "phase_end_utc"]
    return chosen.reset_index(drop=True).merge(ready[columns], on="station_id", validate="one_to_one")


def _versions():
    """Record relevant installed package versions in the PhaseNet cache key."""
    versions = {}
    for package in ("numpy", "scipy", "obspy", "tensorflow", "tensorflow-cpu", "tf-keras"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def _tail(path):
    """Return the final log lines for a concise execution error message."""
    return "\n".join(path.read_text(errors="replace").splitlines()[-16:])


@dataclass
class PickSelection:
    """Screened picks ready for 3D relocation.
    
    ``candidates`` contains all candidates and gating flags, ``arrivals``
    contains at most one P/S per station with ``sigma_s`` (pick uncertainty),
    ``predictions`` contains 1D TauP reference predictions, and ``settings``
    records the screening configuration. Passed directly to ``relocate``."""

    candidates: pd.DataFrame
    arrivals: pd.DataFrame
    predictions: pd.DataFrame
    settings: dict


def screen_picks(
    event, phase_result: PhaseNetResult, *, output_dir=None, taup_model="iasp91",
    max_residual_s=5., gate_action="reject", downweight_max_s=10., downweight_factor=3.,
    phase_sigma_s=None, channel_sigma_multiplier=None, edits=None, pick_sigma_s=None,
) -> PickSelection:
    """Screen PhaseNet P/S candidates against first-arrival TauP predictions.
    
    Parameters
    ----------
    event : mapping
        Event reference origin, location and depth.
    phase_result : PhaseNetResult
        Output from ``run_phasenet``.
    output_dir : str or Path, optional
        Writes candidate, prediction and selected-arrival CSV tables here.
    taup_model : str
        ObsPy TauP 1D travel-time model for the *pick gate*, not the 3D solver.
    max_residual_s : float or {'P': float, 'S': float}
        Maximum absolute candidate-minus-predicted time (seconds).
    gate_action : {'reject', 'downweight'}
        Reject candidates outside the gate or allow lower-weight candidates up
        to ``downweight_max_s`` (with ``downweight_factor`` multiplier).
    phase_sigma_s : mapping or float
        Base one-sigma pick uncertainty (seconds); defaults P=0.4, S=0.8.
    channel_sigma_multiplier : mapping, optional
        Multipliers keyed by channel prefix for lower-quality components.
    edits : mapping, optional
        ``{('NZ.STA.10', 'P'): 'UTC timestamp', ('NZ.STA.10','S'): None}``;
        manual timestamps bypass the automatic TauP gate, None removes a pick.
    pick_sigma_s : mapping, optional
        Explicit per-station/phase one-sigma errors in seconds.
    
    Returns
    -------
    PickSelection
        ``.candidates`` includes screening and selected flags;
        ``.arrivals`` contains at most one accepted P and one S per station,
        with UTC pick times, phase and ``sigma_s`` for NonLinLoc;
        ``.predictions`` stores 1D predictions and ``.settings`` preserves gates.
    
    Notes
    -----
    Chooses the candidate nearest predicted arrival, with pick score breaking
    ties; selected S must follow P. A persistent path-dependent difference
    from TauP may be due to the velocity model, not a PhaseNet picking error."""
    event = _event(event)
    origin = UTCDateTime(event["origin_time"])
    if gate_action not in {"reject", "downweight"}:
        raise ValueError("gate_action must be 'reject' or 'downweight'.")
    gate = _by_phase(max_residual_s, "max_residual_s", inclusive=False)
    if gate_action == "downweight":
        outer = _by_phase(downweight_max_s, "downweight_max_s", inclusive=False)
        if any(outer[p] < gate[p] for p in _PHASES):
            raise ValueError("The downweighting limit must be at least the screening threshold.")
        if not np.isfinite(downweight_factor) or downweight_factor <= 1:
            raise ValueError("downweight_factor must exceed 1.")
    else:
        outer = gate
    base_sigma = _by_phase(phase_sigma_s if phase_sigma_s is not None else {"P": .4, "S": .8},
                           "phase_sigma_s", inclusive=False)
    channel_sigma = ({"HN": 1.5, "BN": 1.5} if channel_sigma_multiplier is None
                     else {str(k): float(v) for k, v in channel_sigma_multiplier.items()})
    if any(not np.isfinite(v) or v <= 0 for v in channel_sigma.values()):
        raise ValueError("Use positive finite channel sigma multipliers.")

    stations = phase_result.stations.set_index("station_id", verify_integrity=True)
    picks = phase_result.picks.copy()
    if not set(picks.station_id) <= set(stations.index) or not set(picks.phase) <= set(_PHASES):
        raise ValueError("Candidate station IDs and phases must match the prepared triplets.")
    picks["time_from_reference_s"] = [UTCDateTime(t)-origin for t in picks.pick_time_utc]
    taup = TauPyModel(model=str(taup_model))
    predictions = []
    for sid, station in stations.iterrows():
        times = _travel_times(taup, event, station.station_lat, station.station_lon)
        for phase, time in times.items():
            predictions.append(dict(station_id=sid, phase=phase, taup_tt_s=time,
                                    taup_time_utc=str(origin+time) if np.isfinite(time) else "",
                                    channel_prefix=station.channel_prefix))
    predictions = pd.DataFrame(predictions)
    candidates = picks.merge(predictions, on=["station_id", "phase"], validate="many_to_one")
    candidates["taup_residual_s"] = candidates.time_from_reference_s-candidates.taup_tt_s
    difference = candidates.taup_residual_s.abs()
    candidates["screening"] = np.select(
        [difference.isna(), difference.le(candidates.phase.map(gate)),
         difference.le(candidates.phase.map(outer))],
        ["no_prediction", "within_gate", "downweighted"], default="outside_gate")
    candidates["selected"] = False
    ranked = (candidates.loc[candidates.screening.isin(["within_gate", "downweighted"])]
              .assign(error=difference).sort_values(["error", "score", "time_from_reference_s"],
                                                    ascending=[True, False, True]))
    chosen = {}
    for sid, group in ranked.groupby("station_id", sort=False):
        p, s = group.loc[group.phase.eq("P")], group.loc[group.phase.eq("S")]
        if not p.empty:
            chosen[(sid, "P")] = p.index[0]
            s = s.loc[s.time_from_reference_s.gt(p.iloc[0].time_from_reference_s)]
        if not s.empty:
            chosen[(sid, "S")] = s.index[0]
    # Reject malformed notebook mappings explicitly (e.g. ``{...},`` creates
    # a one-element tuple, otherwise producing an opaque KeyError: 0).
    if edits is not None and not isinstance(edits, Mapping):
        raise TypeError("screening['edits'] must be a dictionary keyed by (station_id, 'P'/'S'). "
                        "Do not add a comma after the closing dictionary brace.")
    if pick_sigma_s is not None and not isinstance(pick_sigma_s, Mapping):
        raise TypeError("screening['pick_sigma_s'] must be a dictionary keyed by (station_id, 'P'/'S').")
    edits = edits or {}
    overrides = pick_sigma_s or {}
    for name, mapping in (("edits", edits), ("pick_sigma_s", overrides)):
        for key in mapping:
            if (not isinstance(key, tuple) or len(key) != 2
                    or not isinstance(key[0], str) or key[1] not in _PHASES):
                raise ValueError(f"{name} keys must be (exact_station_id, 'P'/'S') tuples: {key!r}")
    for key in edits:
        if key[0] not in stations.index:
            raise ValueError(f"Unknown station in edits: {key[0]!r}. "
                             "Use the exact NET.STA.LOC identifier from phase_result.stations.")
        chosen.pop(key, None)
    candidates.loc[list(chosen.values()), "selected"] = True
    arrivals = candidates.loc[candidates.selected].copy()
    arrivals["source"] = "PhaseNet"
    manual = []
    indexed = predictions.set_index(["station_id", "phase"])
    for (sid, phase), utc in edits.items():
        if utc is None:
            continue
        stamp = UTCDateTime(utc)
        start, end = (UTCDateTime(stations.at[sid, col]) for col in ("phase_start_utc", "phase_end_utc"))
        if not start <= stamp <= end:
            raise ValueError(f"Edited pick is outside the prepared record for {sid}.")
        pred = indexed.loc[(sid, phase)].to_dict()
        manual.append(dict(pred, station_id=sid, phase=phase, pick_time_utc=str(stamp), score=np.nan,
                           time_from_reference_s=stamp-origin, taup_residual_s=stamp-origin-pred["taup_tt_s"],
                           screening="manual", selected=True, source="manual"))
    if manual:
        arrivals = pd.concat([arrivals, pd.DataFrame(manual)], ignore_index=True)
    arrivals = arrivals.sort_values(["station_id", "phase"], ignore_index=True)
    known = set(zip(arrivals.station_id, arrivals.phase))
    if set(overrides) - known:
        raise ValueError(f"Timing-error override for unused picks: {sorted(set(overrides) - known)}. "
                         "Remove these pick_sigma_s entries, or select/edit the corresponding pick first.")
    for sid, group in arrivals.groupby("station_id"):
        if len(group) == 2 and group.time_from_reference_s.iloc[1] <= group.time_from_reference_s.iloc[0]:
            raise ValueError(f"The selected S must follow P for {sid}.")
    arrivals["sigma_s"] = [
        float(overrides.get((r.station_id, r.phase),
              base_sigma[r.phase]*channel_sigma.get(r.channel_prefix, 1.)*
              (downweight_factor if r.screening == "downweighted" else 1.)))
        for r in arrivals.itertuples()
    ]
    if not np.isfinite(arrivals.sigma_s).all() or (arrivals.sigma_s <= 0).any():
        raise ValueError("Use positive finite timing errors in seconds.")
    settings = dict(reference_origin_utc=str(origin), taup_model=str(taup_model),
                    max_residual_s=gate, gate_action=gate_action,
                    downweight_max_s=outer, downweight_factor=float(downweight_factor),
                    phase_sigma_s=base_sigma, channel_sigma_multiplier=channel_sigma)
    if output_dir is not None:
        out = _path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in (("pick_candidates", candidates), ("pick_predictions", predictions),
                            ("picks_selected", arrivals)):
            table.to_csv(out/f"{name}.csv", index=False)
        _write_json(out/"pick_screen.json", settings)
    return PickSelection(candidates, arrivals, predictions, settings)


@dataclass
class NonLinLocOptions:
    """User-configurable NonLinLoc location settings (all distances in km).
    
    ``method`` is the native LOCMETH likelihood name (e.g. ``GAU_ANALYTIC``
    or ``EDT_OT_WT``); ``search`` is OCT, GRID or MET. ``search_args`` follows
    the *native* LOCSEARCH order: 8 arguments for OCT, 1 for GRID, 9 for MET.
    Keep the default OCT settings unless tuning the native search explicitly.
    ``model_sigma_s`` is modelling uncertainty in seconds, and
    ``model_correlation_km`` its spatial correlation distance. ``min_picks``,
    ``min_s_picks`` and ``min_stations`` impose the workflow's acceptance gates.
    ``max_grid_memory_mib`` controls how many station fields NLLoc loads at once.
    ``random_seed`` and ``verbosity`` control native reproducibility and logs.
    ``mask_topography`` restricts solutions to below the stored SFile surface;
    ``extra_control`` appends **unmanaged** single-line native NLLoc statements.
    ``search_args=(10, 10, 8, 0.025, 60000, 5000, 0, 1)`` means native OCT
    initial x/y/z cell counts, minimum node size (km), node budget, scatter
    sample count and two native search flags; consult the corresponding
    NonLinLoc manual before changing the two flags. Octree refinement below
    travel-time grid spacing does not increase physical travel-time resolution.
    
    The dataclass can be constructed as ``NonLinLocOptions(method='EDT_OT_WT')``;
    validation occurs when passed to ``relocate``."""

    method: str = "GAU_ANALYTIC"
    search: str = "OCT"
    search_args: tuple = (10, 10, 8, 0.025, 60000, 5000, 0, 1)
    model_sigma_s: float = .25
    model_correlation_km: float = 0.
    min_picks: int = 6
    min_s_picks: int = 2
    min_stations: int = 4
    max_grid_memory_mib: float = 768.
    random_seed: int = 54321
    verbosity: int = 1
    mask_topography: bool = True
    extra_control: tuple[str, ...] = ()


def _grid_geometry(axes):
    """Counts, origin and spacing for a cubic NonLinLoc grid, in km."""
    if len(axes) != 3 or any(len(a) < 3 for a in axes):
        raise ValueError("NonLinLoc needs at least three nodes per axis.")
    step = float(axes[0][1]-axes[0][0])
    if step <= 0 or any(not np.allclose(np.diff(a), step) for a in axes):
        raise ValueError("NonLinLoc needs three regular axes with the same spacing.")
    counts = " ".join(str(len(a)) for a in axes)
    start = " ".join(f"{a[0]:.9f}" for a in axes)
    return f"{counts} {start}" + 3*f" {step:.9f}"


def _windows_host():
    """True for a Windows Python kernel; WSL Python itself is Linux."""
    return sys.platform == "win32"


@lru_cache(maxsize=1)
def _wsl_info():
    """Discover the default WSL distribution and Linux home, without shell startup files.

    Raises an actionable error if WSL is absent, stopped, or misconfigured.
    Both NonLinLoc and the cache use this *same* default distribution.
    """
    try:
        run = subprocess.run(
            ["wsl.exe", "-e", "/bin/sh", "-c", "printf '%s\\n' \"$WSL_DISTRO_NAME\" \"$HOME\""],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("WSL2 is required for native NonLinLoc on Windows. "
                           "Open WSL and verify that it starts before relocating.") from exc
    values = run.stdout.strip().splitlines()
    if run.returncode or len(values) != 2 or not values[0].strip() or not values[1].startswith("/"):
        raise RuntimeError(f"Cannot discover the default WSL distribution/home: {run.stderr.strip()}")
    return values[0].strip(), values[1].strip()


def _wsl_unc(linux_path):
    """Expose a Linux-native WSL path to Windows Python through the WSL share."""
    distro, _ = _wsl_info()
    value = str(linux_path)
    if not value.startswith("/"):
        raise ValueError(f"Expected absolute Linux path, got {value!r}.")
    return Path("\\\\wsl.localhost\\" + distro + "\\" + value.lstrip("/").replace("/", "\\"))


def _wsl_path(path):
    """Translate Windows drive/WSL UNC paths to paths in the default WSL distro."""
    path = str(path)
    m = re.match(r"^\\\\(?:wsl\.localhost|wsl\$)\\([^\\]+)\\(.*)$", path, re.I)
    if m:
        distro, _ = _wsl_info()
        if m.group(1).casefold() != distro.casefold():
            raise ValueError(f"The path {path!r} belongs to WSL {m.group(1)!r}, "
                             f"but the default distribution is {distro!r}.")
        return "/" + m.group(2).replace("\\", "/")
    run = subprocess.run(["wsl.exe", "-e", "wslpath", "-u", path],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode or not run.stdout.strip().startswith("/"):
        raise RuntimeError(f"Cannot convert {path!r} into a WSL path: {run.stderr.strip()}")
    return run.stdout.strip()


def _default_wsl_cache():
    """Persistent Linux-ext4 cache for large model and receiver-time grids."""
    _, home = _wsl_info()
    return _wsl_unc(home.rstrip("/") + "/auto_relocation_cache")


def _wsl_run(command, *, log=None):
    """Execute one shell command in the default WSL distribution with a clean PATH."""
    cmd = ["wsl.exe", "-e", "/bin/sh", "-c", command]
    if log is not None:
        with Path(log).open("w", encoding="utf-8") as stream:
            run = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
    else:
        run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return run


def _native_symlink(target, link):
    """Create a native Linux symlink for binaries running in WSL, even from Windows."""
    if _windows_host():
        command = f"ln -s {shlex.quote(_wsl_path(target))} {shlex.quote(_wsl_path(link))}"
        result = _wsl_run(command)
        if result.returncode:
            raise RuntimeError(f"Cannot create WSL symlink {link}: {result.stderr}")
    else:
        link.symlink_to(target, target_is_directory=True)


def _nll_bin(bin_dir):
    """Return a Python-visible executable folder; auto-discover WSL on Windows.

    On Windows, ``nll_bin=None`` looks for the installed binaries beneath the
    default WSL user's home directory, then in WSL PATH. An explicit Linux
    absolute path or a ``wsl.localhost`` UNC path is allowed.
    """
    if not _windows_host():
        directory = _path(bin_dir or Path.home()/"dev/NonLinLoc/src/bin")
        for binary in ("Grid2Time", "NLLoc"):
            if not os.access(directory/binary, os.X_OK):
                raise FileNotFoundError(f"Build NonLinLoc first. Executable missing: {directory/binary}")
        return directory
    if bin_dir is None:
        _, home = _wsl_info()
        search = (f'd={shlex.quote(home+"/dev/NonLinLoc/src/bin")}; '
                  'if [ -x "$d/Grid2Time" ] && [ -x "$d/NLLoc" ]; then printf "%s\\n" "$d"; '
                  'else a=$(command -v Grid2Time); b=$(command -v NLLoc); '
                  'if [ -n "$a" ] && [ -n "$b" ] && [ "${a%/*}" = "${b%/*}" ]; '
                  'then printf "%s\\n" "${a%/*}"; fi; fi')
        run = _wsl_run(search)
        if run.returncode or not run.stdout.strip():
            raise FileNotFoundError("Grid2Time and NLLoc not found in the default WSL distribution. "
                                    "Install into ~/dev/NonLinLoc/src/bin or add the binaries to WSL PATH.")
        directory = _wsl_unc(run.stdout.strip().splitlines()[-1])
    elif str(bin_dir).startswith("/"):
        directory = _wsl_unc(bin_dir)
    else:
        directory = _path(bin_dir)
    for binary in ("Grid2Time", "NLLoc"):
        if not (directory/binary).is_file():
            raise FileNotFoundError(f"WSL NonLinLoc executable missing: {directory/binary}")
    return directory


def _nll_command(binary, control, work):
    """Run a native NonLinLoc executable directly or through Windows-to-WSL."""
    log_path = work/f"{control}.log"
    if _windows_host():
        cmd = (f"cd {shlex.quote(_wsl_path(work))} && "
               f"exec {shlex.quote(_wsl_path(binary))} {shlex.quote(control)}")
        result = _wsl_run(cmd, log=log_path)
    else:
        with log_path.open("w") as log:
            result = subprocess.run([str(binary), control], cwd=work, stdout=log,
                                    stderr=subprocess.STDOUT)
    if result.returncode or re.search(r"^\s*ERROR\s*:", log_path.read_text(errors="replace"), re.M):
        raise RuntimeError(f"{binary.name} failed. See {log_path}\n{_tail(log_path)}")


@contextmanager
def _grid_lock(directory):
    """Serialize archive/cache writers from Windows or Linux processes.

    Linux uses ``flock`` in the cache. On Windows, a hashed lock is stored in
    the native Windows temp directory to avoid byte-range locking problems on
    WSL UNC shares. Cross-OS concurrent cache mutation is not supported.
    """
    if not _windows_host():
        import fcntl
        directory.mkdir(parents=True, exist_ok=True)
        with (directory/"cache.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        return

    import msvcrt
    folder = Path(tempfile.gettempdir())/"auto_relocation_locks"
    folder.mkdir(parents=True, exist_ok=True)
    name = sha256(str(directory).casefold().encode("utf-8")).hexdigest() + ".lock"
    with (folder/name).open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        deadline = time.monotonic()+1800.
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring relocation cache lock: {directory}") from exc
                time.sleep(.15)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _time_prefix(work, phase, station_id):
    """Return the canonical per-station P/S time-field output prefix."""
    return work/"time"/f"region.{phase}.{station_id}.time"


def _valid_time_field(prefix, axes, station):
    """Verify field buffer size, header geometry and station coordinates."""
    buf, hdr = (prefix.with_suffix(ext) for ext in (".time.buf", ".time.hdr"))
    if not buf.is_file() or not hdr.is_file() or buf.stat().st_size != 4*math.prod(map(len, axes)):
        return False
    try:
        lines = hdr.read_text().splitlines()
        fields, source = lines[0].split(), lines[1].split()
        return (fields[9:11] == ["TIME", "FLOAT"]
                and tuple(map(int, fields[:3])) == tuple(map(len, axes))
                and np.allclose(list(map(float, fields[3:9])),
                                [a[0] for a in axes]+[a[1]-a[0] for a in axes],
                                atol=2e-6, rtol=0)
                and source[0] == station.station_id
                and np.allclose(list(map(float, source[1:4])),
                                [station.x_km, station.y_km, station.z_km], atol=2e-6, rtol=0))
    except (IndexError, ValueError):
        return False


def _build_time_fields(work, axes, stations, binary):
    """Generate or verify receiver-specific 3D P/S Grid2Time fields.

    Existing time buffers are reused only when their headers, geometry and
    recorded station coordinates match. Missing fields are generated in a
    temporary working directory and committed after validation. On Windows,
    computation remains inside the native WSL cache.
    """
    (work/"time").mkdir(exist_ok=True)
    receivers = list(stations.itertuples(index=False))
    geometry_path = work/"receiver_keys.json"
    geometry = json.loads(geometry_path.read_text()) if geometry_path.is_file() else {}
    for phase in _PHASES:
        missing = [r for r in receivers
                   if geometry.get(f"{phase}/{r.station_id}") != [r.x_km, r.y_km, r.z_km]
                   or not _valid_time_field(_time_prefix(work, phase, r.station_id), axes, r)]
        if not missing:
            print(f"{phase} travel times | reused {len(receivers)} fields")
            continue
        # Write to a temporary job directory and commit verified station fields.
        with tempfile.TemporaryDirectory(prefix=f"grid_{phase}_", dir=work) as temp:
            job = Path(temp)
            (job/"time").mkdir()
            if _windows_host():
                # NonLinLoc accepts an absolute model-grid prefix. Avoid a
                # Linux symlink visible to Windows Python/tempfile cleanup.
                model_prefix = _wsl_path(work/"model"/"region")
            else:
                _native_symlink(work/"model", job/"model")
                model_prefix = "model/region"
            sources = "".join(f"GTSRCE {r.station_id} XYZ {r.x_km:.9f} {r.y_km:.9f} {r.z_km:.9f} 0.0\n"
                              for r in missing)
            control = f"grid_{phase}.in"
            config = (f"CONTROL 1 54321\nTRANS NONE\nGTFILES {model_prefix} time/region {phase} 0\n"
                      "GTMODE GRID3D ANGLES_NO\nGT_PLFD 1.0e-3 0\n"+sources)
            (work/control).write_text(config)
            (job/control).write_text(config)
            print(f"{phase} travel times | computing {len(missing)} of {len(receivers)} fields", flush=True)
            try:
                _nll_command(binary, control, job)
            finally:
                (job/f"{control}.log").replace(work/f"{control}.log")
            for r in missing:
                prefix = _time_prefix(job, phase, r.station_id)
                if not _valid_time_field(prefix, axes, r):
                    raise RuntimeError(f"Invalid {phase} field for {r.station_id}. See {work}/{control}.log")
                dst = _time_prefix(work, phase, r.station_id)
                # A header is the completion marker for its corresponding buffer.
                dst.with_suffix(".time.hdr").unlink(missing_ok=True)
                for suffix in (".time.buf", ".time.hdr"):
                    prefix.with_suffix(suffix).replace(dst.with_suffix(suffix))
                geometry[f"{phase}/{r.station_id}"] = [r.x_km, r.y_km, r.z_km]
            _write_json(geometry_path, geometry)


def _xy_points(x, y):
    """Return x/y grid nodes flattened in SW4 x-major order."""
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel()))


def _sample_slowness(model, axes_m, step_km, files):
    """Stream cropped SLOW_LEN buffers, preserving x/y/z native grid order.

    Tabular models interpolate only the requested 3D crop, reusing horizontal
    weights at all depth levels. SFiles retain their interface-aware HDF5 path.
    """
    if isinstance(model, VelocityModel3D):
        model.write_slowness(axes_m, step_km, files)
        return
    x, y, z = axes_m
    # Bilinear interpolation within each native block. Its k axis is fractional
    # depth between the local interfaces. Interpolate in physical depth after
    # finding those interfaces. Above terrain, extend the column's top material.
    def indices(points, grid_step, count):
        f = points / grid_step
        i = np.clip(np.floor(f).astype(int), 0, count-2)
        return i, np.clip(f-i, 0., 1.)

    for start in range(0, len(x), 6):
        xx = x[start:start+6]
        points = _xy_points(xx, y)
        shape = (len(xx), len(y), len(z))
        interfaces = [model._surface(i, points).reshape(shape[:2])
                      for i in range(len(model.grids)+1)]
        depth = np.maximum(z[None, None, :], interfaces[0][..., None])
        assigned = np.zeros(shape, dtype=bool)
        block = {field: np.empty(shape, dtype="<f4") for field in ("vp", "vs")}
        for g, top, bottom in zip(model.grids, interfaces[:-1], interfaces[1:]):
            mask = (~assigned & (depth >= top[..., None]-1e-7)
                    & (depth <= bottom[..., None]+1e-7))
            if not mask.any():
                continue
            fraction = np.clip((depth-top[..., None]) / (bottom-top)[..., None], 0., 1.)
            fk = fraction * (g.shape[2]-1)
            k = np.minimum(fk.astype(int), g.shape[2]-2)
            wk = fk-k
            i, wx = indices(xx, g.h_m, g.shape[0])
            j, wy = indices(y, g.h_m, g.shape[1])
            region = (slice(i[0], i[-1]+2), slice(j[0], j[-1]+2), slice(None))
            i, j = (i-i[0])[:, None], (j-j[0])[None, :]
            wx, wy = wx[:, None, None], wy[None, :, None]
            for field in block:
                raw = model.read(field, grid=g.index, selection=region)
                lower = (1.-wy)*raw[i, j] + wy*raw[i, j+1]
                upper = (1.-wy)*raw[i+1, j] + wy*raw[i+1, j+1]
                profile = (1.-wx)*lower + wx*upper
                v0 = np.take_along_axis(profile, k, axis=-1)
                v1 = np.take_along_axis(profile, k+1, axis=-1)
                block[field][mask] = ((1.-wk)*v0 + wk*v1)[mask]
            assigned |= mask
        if not assigned.all():
            raise ValueError("A grid node lies below the SFile material interfaces.")
        for field, velocity in block.items():
            if not np.isfinite(velocity).all() or np.any(velocity <= 0):
                raise ValueError(f"Nonfinite or nonpositive {field} in the SFile crop.")
            # SFile velocities are in m/s and the Grid2Time spacing is in km.
            np.asarray((1000. * step_km) / velocity, dtype="<f4").tofile(files[field])


@dataclass
class TravelTimeGrid:
    """Native SW4/NonLinLoc travel-time grid geometry and cache locations.
    
    ``axes`` and ``search_axes`` are rotated SW4 x/y/positive-down z in km.
    ``stations`` are valid receiver rows; ``geometry`` additionally includes
    stations outside model coverage. ``root`` contains cached binary slowness
    and station-specific P/S travel-time fields; ``plan`` documents the depth
    bounds and clipping. ``spacing_km`` is the regular grid interval."""

    root: Path
    model_sfile: Path | VelocityModel3D
    model_crs: str
    axes: tuple[np.ndarray, ...]
    search_axes: tuple[np.ndarray, ...]
    reference_xyz: np.ndarray
    stations: pd.DataFrame
    geometry: pd.DataFrame
    binary_dir: Path
    plan: dict | None = None

    @property
    def spacing_km(self):
        """Regular NonLinLoc 3D travel-time grid spacing, in kilometres."""
        return float(self.axes[0][1]-self.axes[0][0])


def _model_buffer(root, phase):
    """Return the cached phase-specific native SLOW_LEN buffer path."""
    return root/"model"/f"region.{phase}.mod.buf"


def _prepare_grid(event, stations, model_path, crs, root, binary_dir, *, spacing_km,
                  padding_km, bottom_km, half_width_km, depth_bounds, validate_stations=None):
    """Create/reuse cropped NonLinLoc slowness grids from SFile or CSV model.

    All ``*_km`` arguments are in kilometres. ``depth_bounds=None`` selects a
    reference-depth-centred vertical search window, clipped against the model
    bottom with a two-node margin. Coordinates are in the selected model's
    local metric frame. For a custom CSV model, stations default to z=0 km
    (or metadata elevation when explicitly requested) and interpolation is
    performed only inside the resulting cropped 3D grid. No entire-model
    fine-grid interpolation or SFile conversion is performed. For native SFile,
    the existing terrain-aware near-surface extension is retained.

    The native grid cache is content-keyed using the model file metadata,
    geometry and Grid2Time binary. Large 3D arrays are written in slabs rather
    than materialising the entire 3D SFile in memory.
    """
    h = float(spacing_km)
    if (not np.isfinite([h, padding_km, bottom_km, half_width_km]).all()
            or h <= 0 or padding_km < 2*h or bottom_km <= 0 or half_width_km < 2*h):
        raise ValueError("Check the travel-grid spacing, padding, bottom and search width.")
    automatic = depth_bounds is None
    centre = event["event_depth_km"]
    zlo, zhi = (max(0., centre-30.), centre+50.) if automatic else map(float, depth_bounds)
    if not np.isfinite([zlo, zhi]).all() or zhi <= zlo:
        raise ValueError("Set an ordered search_depth_km and a deeper grid_bottom_km.")

    with _open_velocity_model(model_path, crs) as model:
        custom = isinstance(model, VelocityModel3D)
        sx, sy = model.lonlat_to_grid(event["event_lon"], event["event_lat"])
        reference = np.array([sx/1000., sy/1000., event["event_depth_km"]])
        receivers = stations.copy()
        rx, ry = model.lonlat_to_grid(receivers.station_lon.to_numpy(), receivers.station_lat.to_numpy())
        receivers["x_km"], receivers["y_km"] = rx/1000., ry/1000.
        receivers["z_km"] = (model.receiver_z_km(receivers.station_elevation_m.to_numpy(float))
                             if custom else -receivers.station_elevation_m.astype(float)/1000.)
        receivers[_STATION_AXES] = receivers[_STATION_AXES].round(9)
        receivers["surface_z_km"] = model.surface_z(np.column_stack((rx, ry)))/1000.
        receivers["sensor_minus_surface_z_m"] = 1000.*(receivers.z_km-receivers.surface_z_km)
        limit = np.floor(np.asarray(model.extent_xy_m)/1000./h+1e-8).astype(int)
        xy = receivers[["x_km", "y_km"]].to_numpy()
        inside = np.isfinite(receivers[_STATION_AXES+["surface_z_km"]]).all(axis=1)
        inside &= np.all((xy >= 2*h) & (xy <= (limit-2)*h), axis=1)
        if custom:
            inside &= model.horizontal_contains(xy*1000.)
        receivers["grid_status"] = np.where(
            inside, "ready", "outside_model_or_two_node_margin" if custom
            else "outside_sfile_or_two_node_margin")
        ready = receivers.loc[inside].copy()
        if ready.empty:
            raise ValueError("No selected stations are inside the velocity model and travel-grid margin.")
        if validate_stations is not None:
            validate_stations(ready.station_id)
        for sid in ready.station_id:
            _identifier(sid)
        lo = np.floor((reference[:2]-half_width_km)/h).astype(int)
        hi = np.ceil((reference[:2]+half_width_km)/h).astype(int)

        width = hi - lo
        available_hi = limit - 2

        if np.any((reference[:2] < 2*h) | (reference[:2] > available_hi*h)):
            raise ValueError("Reference hypocentre is outside the supported velocity-model domain.")

        if np.any(width > available_hi - 2):
            raise ValueError("Requested NonLinLoc search window exceeds the velocity-model dimensions.")

        original_lo = lo.copy()
        lo = np.maximum(2, np.minimum(lo, available_hi - width))
        hi = lo + width

        if np.any(lo != original_lo):
            print(f"NonLinLoc search shifted within model: {lo*h} to {hi*h} km", flush=True)
        xy = ready[["x_km", "y_km"]].to_numpy()
        low = np.maximum(0, np.floor((np.minimum(xy.min(axis=0), lo*h)-padding_km)/h)).astype(int)
        high = np.minimum(limit, np.ceil((np.maximum(xy.max(axis=0), hi*h)+padding_km)/h)).astype(int)
        x, y = (np.arange(a, b+1)*h for a, b in zip(low, high))
        footprint = (1000*x[0], 1000*x[-1], 1000*y[0], 1000*y[-1])
        material_bottom = (model.depth_bounds_km[1] if custom else
                           model.interface_extrema(len(model.grids), footprint)[0]/1000.)
        bottom = math.floor(min(bottom_km, material_bottom)/h+1e-9)
        supported_bottom = (bottom-2)*h
        if automatic and zhi > supported_bottom:
            zhi = supported_bottom
            print(f"NonLinLoc automatic search limited to {zlo:g}–{zhi:g} km "
                  f"by travel-grid bottom {bottom*h:g} km.", flush=True)
        first, last = math.ceil(zlo/h-1e-9), math.floor(zhi/h+1e-9)
        if last-first < 2 or zhi > supported_bottom+1e-8:
            raise ValueError(f"NonLinLoc requested depth interval {zlo:g}–{zhi:g} km cannot fit three "
                             f"nodes at {h:g} km with the two-node bottom margin. "
                             f"Supported search depths extend to {supported_bottom:g} km "
                             f"(travel-grid bottom {bottom*h:g} km, model cap {material_bottom:.3f} km).")
        too_deep = ready.z_km+h >= bottom*h
        if too_deep.any():
            raise ValueError(f"NonLinLoc travel grid is too shallow for {', '.join(ready.loc[too_deep, 'station_id'])}.")
        surface = model.surface_z(_xy_points(x*1000., y*1000.)).reshape(len(x), len(y))/1000.
        top = min(math.floor(min(surface.min(), ready.z_km.min())/h)-1, first-2)
        if custom and top*h < model.depth_bounds_km[0]-1.e-8:
            raise ValueError(f"Travel-time top {top*h:g} km lies above custom model's "
                             f"highest source level {model.depth_bounds_km[0]:g} km. "
                             "Reduce upper padding or supply a higher model level.")
        axes = (x, y, np.arange(top, bottom+1)*h)
        search = (*tuple(np.arange(a, b+1)*h for a, b in zip(lo, hi)), np.arange(first, last+1)*h)
        geometry = _grid_geometry(axes)
        _grid_geometry(search)
        # Keep the native SFile's original cache identity *bitwise unchanged*.
        # This avoids silently regenerating expensive existing 500 m/1 km runs.
        if custom:
            plan = dict(grid_bottom_requested_km=float(bottom_km), grid_bottom_km=float(bottom*h),
                        model_bottom_km=float(material_bottom), automatic_depth_range=automatic,
                        search_depth_km=[float(search[2][0]), float(search[2][-1])],
                        model_type="tabular_3d", receiver_depth_mode=model.receiver_depth_mode)
            # The physical input is identified by content and interpolation
            # parameters, not by the temporary path used to persist DataFrames.
            model_info = model.info()
            model_info["source"] = "content-addressed"
            payload = dict(format_version=3, file=_velocity_model_identity(model_path),
                           model=model_info, grid=geometry,
                           grid2time_sha256=sha256((binary_dir/"Grid2Time").read_bytes()).hexdigest(),
                           above_surface="source-model depth levels only")
        else:
            plan = dict(grid_bottom_requested_km=float(bottom_km), grid_bottom_km=float(bottom*h),
                        sfile_bottom_km=float(material_bottom), automatic_depth_range=automatic,
                        search_depth_km=[float(search[2][0]), float(search[2][-1])])
            payload = dict(format_version=2, file=_file_id(model_path), model=model.info(), grid=geometry,
                           grid2time_sha256=sha256((binary_dir/"Grid2Time").read_bytes()).hexdigest(),
                           above_surface="extend the shallowest velocity in each column")
        work = root/"grids"/_key(payload)
        shape = tuple(map(len, axes))
        nbytes = 4*math.prod(shape)
        # Two phase-model buffers plus one P/S field per usable station.
        # This is a lower bound; Grid2Time also creates temporary outputs.
        estimate_gib = nbytes*(2 + 2*len(ready))/2**30
        print(f"Travel-grid footprint | {len(ready)} stations, {shape} nodes, "
              f"at least {estimate_gib:.1f} GiB of native grid files", flush=True)
        if estimate_gib > 50.:
            print("WARNING: Large NonLinLoc cache. Consider a smaller "
                  "acquisition max_radius_km or dropping distant stations.", flush=True)
        header = f"{geometry} SLOW_LEN FLOAT\nTRANSFORM  NONE\n"
        paths = {phase: _model_buffer(work, phase) for phase in _PHASES}
        with _grid_lock(work):
            (work/"model").mkdir(exist_ok=True)
            _write_json(work/"geometry.json", payload)
            valid = all(p.is_file() and p.stat().st_size == nbytes and p.with_suffix(".hdr").is_file()
                        and p.with_suffix(".hdr").read_text() == header for p in paths.values())
            if not valid:
                # Existing travel times refer to the prior material buffers.
                for hdr in (work/"time").glob("*.time.hdr"):
                    hdr.unlink()
                label = "custom velocity model" if custom else "SFile"
                print(f"Sampling {label} | cropped {shape} at {h:g} km", flush=True)
                with tempfile.TemporaryDirectory(dir=work) as temp:
                    staged = {p: Path(temp)/path.name for p, path in paths.items()}
                    with ExitStack() as stack:
                        files = {field: stack.enter_context(staged[p].open("wb"))
                                 for field, p in (("vp", "P"), ("vs", "S"))}
                        _sample_slowness(model, tuple(a*1000. for a in axes), h, files)
                    for phase, path in paths.items():
                        staged[phase].replace(path)
                        path.with_suffix(".hdr").write_text(header)
            if not (work/"surface.npy").is_file():
                temp = work/"surface.part.npy"
                np.save(temp, surface, allow_pickle=False)
                temp.replace(work/"surface.npy")

    return TravelTimeGrid(work, model_path, str(crs), axes, search, reference, ready, receivers, binary_dir, plan)


def _location_options(options):
    """Validate native LOCMETH/LOCSEARCH parameters and input safeguards."""
    options = options or NonLinLocOptions()
    if not re.fullmatch(r"[A-Z0-9_]+", options.method):
        raise ValueError("Use a native NonLinLoc method name such as GAU_ANALYTIC or EDT_OT_WT.")
    lengths = {"OCT": 8, "GRID": 1, "MET": 9}
    if options.search not in lengths or len(options.search_args) != lengths[options.search]:
        raise ValueError("Set native LOCSEARCH args for OCT (8), GRID (1), or MET (9).")
    if any(not np.isfinite(float(arg)) for arg in options.search_args):
        raise ValueError("LOCSEARCH arguments must be finite numbers.")
    if options.search == "OCT":
        counts = options.search_args[:3]
        if any(float(n) < 1 or float(n) != int(n) for n in counts):
            raise ValueError("OCT initial x/y/z cell counts must be positive integers.")
        if float(options.search_args[3]) <= 0:
            raise ValueError("OCT minimum node size must be positive (km).")
        if (float(options.search_args[4]) < int(np.prod(counts))
                or float(options.search_args[4]) != int(options.search_args[4])):
            raise ValueError("OCT max nodes must be an integer >= initial cell count product.")
    scatter_count = {"OCT": options.search_args[5] if options.search == "OCT" else 0,
                     "GRID": options.search_args[0] if options.search == "GRID" else 0,
                     "MET": 20}[options.search]
    if scatter_count < 20 or float(scatter_count) != int(scatter_count):
        raise ValueError("Request an integer >= 20 scatter samples for location uncertainty.")
    if (not np.isfinite([options.model_sigma_s, options.model_correlation_km,
                          options.max_grid_memory_mib]).all()
            or min(options.model_sigma_s, options.model_correlation_km) < 0
            or options.max_grid_memory_mib <= 0
            or options.min_picks < 4 or options.min_stations < 3 or options.min_s_picks < 0):
        raise ValueError("Check NonLinLoc model errors, memory and minimum arrival counts.")
    managed = {"CONTROL", "TRANS", "LOCFILES", "LOCHYPOUT", "LOCGRID", "LOCSEARCH",
               "LOCMETH", "LOCGAU", "LOCQUAL2ERR", "LOCPHASEID", "LOCTOPO_SURFACE"}
    for statement in options.extra_control:
        if not statement.strip() or len(statement.splitlines()) != 1 or statement.split()[0].upper() in managed:
            raise ValueError(f"Use one additional, unmanaged NonLinLoc statement per entry: {statement!r}")
    return options


def _write_topography(path, axes, surface):
    """Write the GMT binary double layout read by NonLinLoc's LOCTOPO_SURFACE."""
    x, y = axes[:2]
    elevation = -np.asarray(surface, dtype="<f8")
    header = (
        "topography: SW4 model surface\n"
        "command: from native SFile\n"
        "remark: Cartesian kilometres and positive-up elevation\n"
        "topo.bin Normal\n"
        "topo.bin format\n"
        f"topo.bin x_min: {x[0]:.9f} x_max: {x[-1]:.9f} x_inc: {x[1]-x[0]:.9f} name: km nx: {len(x)}\n"
        f"topo.bin y_min: {y[0]:.9f} y_max: {y[-1]:.9f} y_inc: {y[1]-y[0]:.9f} name: km ny: {len(y)}\n"
        f"topo.bin z_min: {elevation.min():.9f} z_max: {elevation.max():.9f} name: km\n"
        "topo.bin scale_factor: 1 add_offset: 0\n"
    )
    elevation.T[::-1].tofile(path)
    path.with_suffix(".bin.hdr").write_text(header)


def _run_location(work, event_id, field_root, axes, search_axes, arrivals, binary, options, surface=None):
    """Write NonLinLoc arrival/control files, execute NLLoc, and return .hyp.

    Input arrivals require exact station IDs, UTC pick times and sigma in
    seconds; 3D time-field coordinates are SW4 x/y and positive-down z in km.
    On Windows the native solver runs in WSL; the caller subsequently copies
    compact outputs into the Windows results directory. If requested,
    ``surface`` masks physically above-terrain hypocentres.
    """
    work.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run_", dir=work))
    if _windows_host():
        # Reference native WSL fields directly, without symlinks inside a
        # directory which Windows later walks and archives.
        field_prefix = _wsl_path(field_root/"time"/"region")
    else:
        _native_symlink(field_root/"time", run/"travel_times")
        field_prefix = "travel_times/region"
    lines = [f"PUBLIC_ID {event_id}\n"]
    for row in arrivals.itertuples(index=False):
        stamp = UTCDateTime(row.pick_time_utc)
        sec = stamp.second+stamp.microsecond/1e6
        lines.append(f"{row.station_id} ? ? ? {row.phase} ? {stamp.strftime('%Y%m%d %H%M')} "
                     f"{sec:.6f} GAU {row.sigma_s:.7g} -1 -1 -1 1.0\n")
    (run/"picks.obs").write_text("".join(lines)+"\n")
    field_bytes = 4*math.prod(map(len, axes))
    # Native LOCMETH maxNum3DGridMemory counts whole time fields, not MiB.
    # Zero is intentional when one field exceeds the memory budget: NLLoc
    # reads travel times on disk rather than loading any entire field. This
    # lowers RAM pressure but can make 500 m calculations I/O-intensive.
    max_fields = min(len(arrivals), int(options.max_grid_memory_mib*2**20/field_bytes))
    search_args = " ".join(map(str, options.search_args))
    lines = [
        f"CONTROL {options.verbosity} {options.random_seed}", "TRANS NONE",
        f"LOCFILES picks.obs NLLOC_OBS {field_prefix} solution 0",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2",
        f"LOCGRID {_grid_geometry(search_axes)} PROB_DENSITY SAVE",
        f"LOCSEARCH {options.search} {search_args}",
        f"LOCMETH {options.method} 9999.0 {options.min_picks} -1 {options.min_s_picks} -1 {max_fields} -1.0 1",
        f"LOCGAU {options.model_sigma_s:g} {options.model_correlation_km:g}",
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0", "LOCPHASEID P P", "LOCPHASEID S S",
    ]
    if options.mask_topography and surface is not None and search_axes[2][0] < float(np.max(surface)):
        _write_topography(run/"topo.bin", axes, surface)
        lines.append("LOCTOPO_SURFACE topo.bin 0")
    (run/"locate.in").write_text("\n".join(lines+list(options.extra_control))+"\n")
    _nll_command(binary, "locate.in", run)
    files = [p for p in sorted(run.glob("solution.*.grid0.loc.hyp")) if ".sum." not in p.name]
    if len(files) != 1:
        raise RuntimeError(f"Expected one event .hyp file. See {run/'locate.in.log'}.")
    return files[0]


def _read_location(hyp):
    """Parse a located NonLinLoc .hyp and matching .scat into diagnostics."""
    lines = hyp.read_text().splitlines()
    rows = {line.split()[0]: line.split()[1:] for line in lines if line.strip()}
    status = shlex.split(lines[0])[2]
    if status != "LOCATED":
        raise RuntimeError(f"NLLoc returned {status}. See {hyp}.")

    def values(section, keys):
        tokens = rows[section]
        return np.array([float(tokens[tokens.index(k)+1]) for k in keys])

    xyz = values("HYPOCENTER", ("x", "y", "z"))
    parts = rows["GEOGRAPHIC"]
    fitted_time = UTCDateTime(*map(int, parts[1:6]))+float(parts[6])
    mean = values("STATISTICS", ("ExpectX", "Y", "Z"))
    xx, xy, xz, yy, yz, zz = values("STATISTICS", ("CovXX", "XY", "XZ", "YY", "YZ", "ZZ"))
    cov = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if not np.isfinite(cov).all():
        raise ValueError(f"Invalid location covariance in {hyp}.")
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    if eigenvalues.min() < -max(1e-7, 1e-6*eigenvalues.max()):
        raise ValueError(f"Invalid location covariance in {hyp}.")
    cov = (eigenvectors*np.maximum(eigenvalues, 0.))@eigenvectors.T
    rms, nphases = values("QUALITY", ("RMS", "Nphs"))
    path = hyp.with_suffix(".scat")
    header = np.fromfile(path, dtype="<i4", count=1)
    scatter = np.fromfile(path, dtype="<f4", offset=16).reshape(-1, 4)
    if not len(header) or header[0] != len(scatter) or len(scatter) < 20 or not np.isfinite(scatter).all():
        raise ValueError(f"Invalid location probability samples in {path}.")
    first = next(i for i, line in enumerate(lines) if line.startswith("PHASE "))
    phase_rows = []
    for line in lines[first+1:lines.index("END_PHASE")]:
        if ">" in line:
            obs, fit = (part.split() for part in line.split(">", maxsplit=1))
            tt, residual, weight = map(float, fit[:3])
            phase_rows.append(dict(station_id=obs[0], phase=obs[4], fitted_tt_s=tt,
                                   residual_s=residual, nll_weight=weight,
                                   used=bool(np.isfinite(weight) and weight > 0)))
    signature = next(line[len("SIGNATURE"):].strip() for line in lines if line.startswith("SIGNATURE"))
    return dict(xyz=xyz, origin=fitted_time, mean=mean, covariance=cov, rms=rms, signature=signature,
                nphases=int(nphases), scatter=scatter, phases=pd.DataFrame(phase_rows))


@dataclass
class RelocationResult:
    """Saved hypocentre, uncertainty and phase residuals.
    
    ``summary`` mirrors ``location.json``, including fitted origin, coordinate
    covariance (SW4 km²), residual RMS, azimuth gap and boundary warning.
    ``arrivals`` includes native weights and residuals; ``stations`` records
    receiver geometry; ``scatter`` holds NonLinLoc location samples. The
    ``fixed_source`` returns the fitted hypocentre, ``event`` returns its
    event metadata for later moment-tensor inversion, and ``uncertainty``
    exposes geographic marginal 1-sigma errors and 68/95% horizontal ellipses.
    The native rotated model coordinates remain in ``summary`` for diagnostics."""

    output_dir: Path
    summary: dict
    arrivals: pd.DataFrame
    stations: pd.DataFrame
    scatter: pd.DataFrame

    @property
    def fixed_source(self) -> dict:
        """Latitude, longitude, positive-down depth in km and UTC origin."""
        return self.summary["hypocentre"].copy()

    @property
    def event(self) -> dict:
        """MTtime/BayesISOLA event metadata at the relocated hypocentre."""
        source = self.fixed_source
        return dict(self.summary["reference_event"], event_lat=source["latitude"],
                    event_lon=source["longitude"], event_depth_km=source["depth_km"],
                    origin_time=source["origin_time"])

    @property
    def jackknife(self):
        """Saved station jackknife, if available; baseline ``event`` is unchanged."""
        folder = self.output_dir.parents[1] / "jackknife"
        if (folder / "jackknife.json").exists():
            return load_jackknife(folder, baseline=self)
        return None

    @property
    def residual_diagnostics(self) -> pd.DataFrame:
        """Arrival residuals normalised by the nominal marginal timing error."""
        return standardised_residuals(self)

    @property
    def uncertainty(self) -> dict:
        """Human-readable NonLinLoc uncertainty without model-grid coordinates.

        Latitude/longitude/depth entries are *marginal one-standard-deviation*
        (1-sigma) approximations derived from NonLinLoc's location covariance.
        The kilometre values for latitude/longitude use WGS84 geodesic distances
        at the fitted hypocentre. ``horizontal_68`` and ``horizontal_95`` give
        the 2D Gaussian horizontal ellipse semi-axes and major-axis azimuth.
        ``vertical_95`` gives the marginal 95% depth half-width in kilometres;
        it is not the third axis of a joint 3D 95% confidence ellipsoid.
        These are conditional on the prescribed model, picks and error settings,
        and are not model-epistemic uncertainties.
        """
        return relocation_uncertainty(self)


def _reopen_grid(summary, stations):
    """Reconstruct a TravelTimeGrid from saved metadata and station rows."""
    bounds = summary["travel_time_axes"]
    axes = tuple(np.linspace(start, end, count) for start, end, count in bounds)
    spacing = axes[0][1]-axes[0][0]
    search = tuple(np.linspace(lo, hi, int(round((hi-lo)/spacing))+1)
                   for lo, hi in summary["search_bounds_sw4_km"].values())
    ready = stations.loc[stations.grid_status.eq("ready")]
    model_ref = (load_velocity_model(summary["velocity_model_spec"])
                 if summary.get("velocity_model_spec") else _path(summary["sfile"]))
    return TravelTimeGrid(_path(summary["travel_time_cache"]), model_ref,
                          summary["model_crs"], axes, search,
                          np.asarray(summary["reference_xyz_sw4_km"]), ready, stations,
                          _path(summary["nll_bin"]), summary.get("grid_plan"))


def load_relocation(output_dir) -> RelocationResult:
    """Reload a completed native relocation for plots or fixed-source CMT.
    
    Parameters
    ----------
    output_dir : path
        Either the native output containing ``location.json`` or the label
        directory containing ``latest.json`` (e.g. ``OUTPUT/network``).
    
    Returns
    -------
    RelocationResult
        Saved source, residual, receiver-geometry and posterior sample tables.
        ``plot_velocity_model`` can reopen the SFile grid using saved metadata."""
    out = _path(output_dir)
    if (out/"latest.json").is_file() and not (out/"location.json").is_file():
        out = _path(json.loads((out/"latest.json").read_text())["output_dir"])
    summary = json.loads((out/"location.json").read_text())
    return RelocationResult(out, summary, _read_csv(out/"arrival_residuals.csv"),
                            _read_csv(out/"receiver_geometry.csv", keep_default_na=False),
                            _read_csv(out/"location_scatter.csv"))


def _origin_samples(parsed, grid, used, origin, settings):
    """Conditional Gaussian origin moments, using the same fixed model covariance."""
    if settings.method != "GAU_ANALYTIC" or settings.extra_control:
        return None, None
    n = len(used)
    model_sigma = settings.model_sigma_s
    covariance = np.diag(used.sigma_s.to_numpy(float)**2)
    if settings.model_correlation_km > 0:
        sta = grid.stations.set_index("station_id").loc[used.station_id, _STATION_AXES].to_numpy(float)
        distance_sq = np.sum((sta[:, None, :]-sta[None, :, :])**2, axis=2)
        phase = used.phase.to_numpy()
        covariance += (model_sigma**2*np.exp(-0.5*distance_sq/settings.model_correlation_km**2)
                       * (phase[:, None] == phase[None, :]))
    else:
        covariance += model_sigma**2*np.eye(n)
    weights = np.linalg.solve(covariance, np.ones(n))
    norm = weights.sum()
    conditional_sigma = float(1./np.sqrt(norm))
    points = parsed["scatter"][:, :3]
    offsets = np.zeros(len(points))
    shape = tuple(map(len, grid.axes))
    for r, w in zip(used.itertuples(), weights/norm):
        path = _time_prefix(grid.root, r.phase, r.station_id).with_suffix(".time.buf")
        times = np.memmap(path, dtype="<f4", mode="r", shape=shape)
        tt = RegularGridInterpolator(grid.axes, times)(points)
        offsets += w*(UTCDateTime(r.pick_time_utc)-origin-tt)
    # The marginal variance is E[var(t | x)] + var(E[t | x]).
    std = float(np.hypot(conditional_sigma, np.std(offsets)))
    return offsets, std


def _geographic_errors(model, xyz, cov):
    """Propagate local SW4 covariance through the SFile map near the solution."""
    delta = np.eye(2)*10.  # central difference in metres
    plus = np.asarray(model.grid_to_lonlat(*(xyz[:2]*1000.+delta).T))
    minus = np.asarray(model.grid_to_lonlat(*(xyz[:2]*1000.-delta).T))
    dif = plus-minus
    dif[0] = (dif[0]+180.) % 360.-180.
    jac = dif/0.02   # degrees per km, row order lon/lat
    geographic = jac@cov[:2, :2]@jac.T
    return dict(longitude_deg=float(np.sqrt(max(0., geographic[0, 0]))),
                latitude_deg=float(np.sqrt(max(0., geographic[1, 1]))),
                depth_km=float(np.sqrt(max(0., cov[2, 2]))))


def _save_location(out, event, grid, picks, rejected, parsed, hyp, options, pick_settings):
    """Persist the fitted source, pick residuals, uncertainty and run summary."""
    residuals = picks.merge(parsed["phases"], on=["station_id", "phase"], how="left",
                            validate="one_to_one")
    residuals["used"] = residuals["used"].eq(True)
    residuals["use_status"] = np.where(residuals.used, "used", "not_used_by_nonlinloc")
    if not rejected.empty:
        residuals = pd.concat([residuals, rejected.assign(used=False, use_status="outside_travel_grid")],
                              ignore_index=True)
    used = residuals.loc[residuals.used].copy()
    used_ids = sorted(used.station_id.unique())
    matched = residuals["fitted_tt_s"].notna().sum()

    if (len(parsed["phases"]) != len(picks)
            or matched != len(picks)
            or len(used_ids) < options.min_stations):
        raise RuntimeError(
            f"NonLinLoc: Nphs={parsed['nphases']}, "
            f"parsed arrivals={len(parsed['phases'])}, "
            f"matched arrivals={matched}/{len(picks)}, "
            f"positive-weight arrivals={len(used)}, "
            f"used stations={len(used_ids)} "
            f"(minimum={options.min_stations}). See {hyp}."
        )

    xyz, mean, cov = (parsed[k] for k in ("xyz", "mean", "covariance"))
    samples = parsed["scatter"][:, :3].astype(float)
    with _open_velocity_model(grid.model_sfile, grid.model_crs) as model:
        lon, lat = map(float, model.grid_to_lonlat(*(xyz[:2]*1000.)))
        post_lon, post_lat = model.grid_to_lonlat(*(samples[:, :2]*1000.).T)
        geo_sigma = _geographic_errors(model, xyz, cov)
    sta = grid.stations.set_index("station_id").loc[used_ids]
    azimuth = np.sort([gps2dist_azimuth(lat, lon, r.station_lat, r.station_lon)[1]
                       for r in sta.itertuples()])
    gap = float(np.diff(np.r_[azimuth, azimuth[0]+360.]).max())
    horizontal_km = gps2dist_azimuth(event["event_lat"], event["event_lon"], lat, lon)[0]/1000.
    origin = UTCDateTime(event["origin_time"])
    source = dict(latitude=lat, longitude=lon, depth_km=float(xyz[2]), origin_time=str(parsed["origin"]))
    scatter = pd.DataFrame(dict(x_km=samples[:, 0], y_km=samples[:, 1], depth_km=samples[:, 2],
                                longitude=post_lon, latitude=post_lat))
    offsets, sigma_t = _origin_samples(parsed, grid, used, origin, options)
    if offsets is not None:
        scatter["conditional_origin_offset_s"] = offsets
    edges = [(float(a[0]), float(a[-1])) for a in grid.search_axes]
    h = grid.spacing_km
    near_faces = {f"{axis}_{end}": float(np.mean(abs(samples[:, i]-edge) <= h))
                  for i, axis in enumerate("xyz") for end, edge in zip(("min", "max"), edges[i])}
    boundary = (any(f > .05 for f in near_faces.values())
                or any(min(p-lo, hi-p) <= h for p, (lo, hi) in zip(xyz, edges)))
    summary = dict(
        format_version=1, event_id=event["event_id"], reference_event=event, hypocentre=source,
        reference_xyz_sw4_km=grid.reference_xyz.tolist(), hypocentre_xyz_sw4_km=xyz.tolist(),
        posterior_mean_sw4_km=mean.tolist(), covariance_sw4_km2=cov.tolist(),
        posterior_std_sw4_km=np.sqrt(np.maximum(np.diag(cov), 0.)).tolist(),
        approximate_geographic_std=geo_sigma, origin_time_std_s=sigma_t,
        depth_p16_p50_p84_km=np.quantile(samples[:, 2], [.16, .50, .84]).tolist(),
        origin_shift_s=float(parsed["origin"]-origin), horizontal_shift_km=horizontal_km,
        depth_shift_km=float(xyz[2]-event["event_depth_km"]), rms_residual_s=float(parsed["rms"]),
        azimuth_gap_deg=gap, used_stations=used_ids, used_arrivals=len(used),
        search_bounds_sw4_km=dict(zip("xyz", edges)), check_search_boundary=bool(boundary),
        scatter_fraction_within_one_grid_step_of_face=near_faces,
        nonlinloc_options=asdict(options), pick_screen=pick_settings,
        sfile=None if isinstance(grid.model_sfile, VelocityModel3D) else str(grid.model_sfile),
        velocity_model_spec=(grid.model_sfile.to_spec()
                             if isinstance(grid.model_sfile, VelocityModel3D) else None),
        velocity_model_identity=_velocity_model_identity(grid.model_sfile),
        coordinate_frame=("local projected metric" if isinstance(grid.model_sfile, VelocityModel3D)
                          else "SW4 rotated metric"),
        model_crs=grid.model_crs, travel_time_cache=str(grid.root),
        travel_time_axes=[[float(a[0]), float(a[-1]), len(a)] for a in grid.axes],
        nll_bin=str(grid.binary_dir), grid_plan=grid.plan,
        nonlinloc_hyp=str(hyp), nonlinloc_signature=parsed["signature"], versions=_versions(),
    )
    receivers = grid.geometry.copy()
    receivers["used_in_location"] = receivers.station_id.isin(used_ids)
    result = RelocationResult(out, summary, residuals, receivers, scatter)
    receivers.to_csv(out/"receiver_geometry.csv", index=False)
    residuals.to_csv(out/"arrival_residuals.csv", index=False)
    scatter.to_csv(out/"location_scatter.csv", index=False)
    pd.DataFrame([result.event]).to_csv(out/"event_relocated.csv", index=False)
    _write_json(out/"fixed_source.json", source)
    _write_json(out/"location.json", summary)
    return result


def relocate(
    event, stations, picks: PickSelection | pd.DataFrame, model_sfile, output_dir, *,
    nll_bin=None, model_crs="EPSG:2193", cache_dir=None, run_label="network",
    grid_spacing_km=1., grid_padding_km=20., grid_bottom_km=120.,
    search_half_width_km=35., search_depth_km=None, options: NonLinLocOptions | None=None, reuse=True,
) -> tuple[RelocationResult, TravelTimeGrid]:
    """Locate one event with native 3D SFile- or CSV-derived P/S travel times.
    
    Parameters
    ----------
    event : mapping
        Initial reference event (UTC origin and positive-down depth in km).
    stations : pandas.DataFrame
        Prepared station metadata from ``PhaseNetResult.stations``.
    picks : PickSelection or pandas.DataFrame
        Reviewed pick table; direct tables need ``station_id``, ``phase``,
        ``pick_time_utc``, ``sigma_s`` (seconds), at most one per phase/station.
    model_sfile : path or nonlinloc_vm.VelocityModel3D
        Native SW4 HDF5 SFile path or a prepared, unresampled custom model.
    output_dir : path
        Root containing ``grids/<hash>`` and ``<run_label>/native/run_*``.
    nll_bin : path or None
        Folder with executable ``Grid2Time`` and ``NLLoc`` programs.
    model_crs : str
        CRS used to *generate* the SFile (not stored in a generic SFile),
        e.g. ``EPSG:2193`` for the New Zealand model.
    cache_dir : path or None
        Optional separate travel-time grid cache root.
    run_label : str
        Label for independent native runs and ``latest.json``.
    grid_spacing_km, grid_padding_km, grid_bottom_km : float
        Travel-time sampling grid step, station/search-domain buffer and bottom.
    search_half_width_km : float
        Input-epicentre-centred lateral search extent in each SW4 axis.
    search_depth_km : (min,max) or None
        Absolute positive-down depth interval; None chooses an adaptive range.
    options : NonLinLocOptions or None
        Native location method, search, model/pick error, output and resource
        settings. ``NonLinLocOptions(method='EDT_OT_WT')`` is supported.
    reuse : bool
        Reuse a complete run if model/grid, arrivals and configuration match.
    
    Returns
    -------
    (result, grid) : (RelocationResult, TravelTimeGrid)
        ``result.fixed_source`` gives fitted latitude/longitude, depth (km) and
        UTC origin. ``result.event`` gives a complete event dict for MTtime and
        BayesISOLA. ``grid`` holds the cached travel-grid axes and receiver geometry.
    
    Notes
    -----
    Builds Grid2Time P and S station fields from model Vp/Vs and runs NLLoc;
    it does not substitute TauP travel times into the 3D location. The saved
    posterior uncertainty is conditional on the fixed model, picks and settings.
    The run warns when a location or scatter samples approach the search edge."""
    event = _event(event)
    opts = _location_options(options)
    root = _path(output_dir)
    label = _identifier(run_label)
    model = model_sfile if isinstance(model_sfile, VelocityModel3D) else _path(model_sfile)
    if isinstance(model, VelocityModel3D):
        model.persist(root/"velocity_models")  # DataFrame input remains reopenable.
        model_crs = model.model_crs.to_string()  # Actual projected working CRS.
    binary_dir = _nll_bin(nll_bin)
    if _windows_host():
        cache_root = _path(cache_dir) if cache_dir is not None else _default_wsl_cache()
        if not re.match(r"^\\\\(?:wsl\.localhost|wsl\$)\\", str(cache_root), re.I):
            raise ValueError("On Windows, cache_dir must be a WSL-native path, "
                             "for example \\wsl.localhost\\Ubuntu\\home\\user\\auto_relocation_cache. "
                             "Omit cache_dir for automatic selection.")
        print(f"Native WSL travel-time cache: {cache_root}")
    else:
        cache_root = _path(cache_dir or root)
    pick_settings = picks.settings if isinstance(picks, PickSelection) else None
    arrivals = (picks.arrivals if isinstance(picks, PickSelection) else picks).copy()
    required = {"station_id", "phase", "pick_time_utc", "sigma_s"}
    if not required <= set(arrivals):
        raise ValueError(f"Arrival table is missing columns: {required-set(arrivals)}")
    if arrivals.duplicated(["station_id", "phase"]).any() or not set(arrivals.phase) <= set(_PHASES):
        raise ValueError("Supply at most one P and one S pick per station.")
    arrivals["sigma_s"] = arrivals.sigma_s.astype(float)
    if not np.isfinite(arrivals.sigma_s).all() or (arrivals.sigma_s <= 0).any():
        raise ValueError("Supply a positive finite sigma for each arrival.")
    station_table = stations.set_index("station_id", drop=False, verify_integrity=True)
    missing = set(arrivals.station_id)-set(station_table.index)
    if missing:
        raise ValueError(f"Arrival station IDs are absent from the station table: {sorted(missing)}")

    def check_counts(table):
        if (len(table) < opts.min_picks or table.station_id.nunique() < opts.min_stations
                or table.phase.eq("S").sum() < opts.min_s_picks):
            raise ValueError(f"Too few eligible arrivals ({len(table)} picks, {table.station_id.nunique()} stations, "
                             f"{table.phase.eq('S').sum()} S). Review the pick screen and station coverage.")

    check_counts(arrivals)
    station_table = station_table.loc[sorted(arrivals.station_id.unique())].reset_index(drop=True)
    grid = _prepare_grid(event, station_table, model, model_crs, cache_root, binary_dir,
                         spacing_km=grid_spacing_km, padding_km=grid_padding_km, bottom_km=grid_bottom_km,
                         half_width_km=search_half_width_km, depth_bounds=search_depth_km,
                         validate_stations=lambda ids: check_counts(arrivals.loc[arrivals.station_id.isin(ids)]))
    outside = ~arrivals.station_id.isin(grid.stations.station_id)
    usable = arrivals.loc[~outside].sort_values(["station_id", "phase"])
    check_counts(usable)
    if outside.any():
        print("Outside travel grid:", ", ".join(sorted(arrivals.loc[outside, "station_id"].unique())))
    run_root = root/label
    latest = run_root/"latest.json"
    signature = _key(dict(event=event, grid=str(grid.root), model=_velocity_model_identity(model),
                          nlloc=sha256((binary_dir/"NLLoc").read_bytes()).hexdigest(),
                          search=_grid_geometry(grid.search_axes), grid_plan=grid.plan,
                          geometry=grid.geometry[["station_id", *_STATION_AXES]].to_json(orient="records"),
                          options=asdict(opts), pick_settings=pick_settings,
                          usable=usable.to_json(orient="records"),
                          outside=arrivals.loc[outside].to_json(orient="records")))
    with _grid_lock(run_root):
        if reuse and latest.is_file():
            try:
                previous = json.loads(latest.read_text())
                if previous.get("signature") == signature:
                    result = load_relocation(previous["output_dir"])
                    if (_path(result.summary["nonlinloc_hyp"]).is_file()
                            and (result.output_dir/"fixed_source.json").is_file()
                            and (result.output_dir/"event_relocated.csv").is_file()):
                        return result, grid
            except (OSError, KeyError, ValueError, TypeError):
                pass
        with _grid_lock(grid.root):
            _build_time_fields(grid.root, grid.axes, grid.stations, binary_dir/"Grid2Time")
            # On Windows, run NLLoc inside the Linux-ext4 cache, not through
            # /mnt/c or /mnt/d. Only compact native results go back to OUTPUT.
            native_root = (cache_root/"runs"/event["event_id"]/label
                           if _windows_host() else run_root/"native")
            hyp = _run_location(native_root, event["event_id"], grid.root, grid.axes, grid.search_axes,
                                usable, binary_dir/"NLLoc", opts, surface=np.load(grid.root/"surface.npy"))
            parsed = _read_location(hyp)
            if _windows_host():
                out = run_root/"native"/hyp.parent.name
                out.mkdir(parents=True, exist_ok=True)
                for source in (hyp, hyp.with_suffix(".scat"), hyp.parent/"locate.in",
                               hyp.parent/"locate.in.log"):
                    if source.is_file():
                        shutil.copy2(source, out/source.name)
                hyp = out/hyp.name
            result = _save_location(hyp.parent, event, grid, usable, arrivals.loc[outside], parsed, hyp,
                                    opts, pick_settings)
        _write_json(latest, {"output_dir": str(result.output_dir), "signature": signature})
    return result, grid


def test_nonlinloc(nll_bin=None):
    """Exercise both native binaries on an off-node homogeneous source."""
    binary = _nll_bin(nll_bin)
    axes = (np.arange(-16., 16.5, .5), np.arange(-16., 16.5, .5), np.arange(-1., 21., .5))
    search = (axes[0][4:-4], axes[1][4:-4], axes[2][3:-4])
    stations = pd.DataFrame([
        ("TST01", -11., 3., -.2), ("TST02", -6.5, 11.1, -.5), ("TST03", 4.1, 12.5, 0.),
        ("TST04", 12.3, 7., 0.), ("TST05", 9.1, -10.2, -.2), ("TST06", -6.8, -10.6, 0.),
    ], columns=["station_id", *_STATION_AXES])
    truth = np.array([1.35, -1.14, 7.63])
    origin = UTCDateTime("2020-01-01T00:00:54.328610Z")
    if _windows_host():
        temp_root = _default_wsl_cache()/"tests"
        temp_root.mkdir(parents=True, exist_ok=True)
    else:
        temp_root = None
    with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
        out = Path(tmp)
        (out/"model").mkdir()
        rows = []
        for phase, speed in (("P", 6.), ("S", 3.5)):
            path = _model_buffer(out, phase)
            path.with_suffix(".hdr").write_text(f"{_grid_geometry(axes)} SLOW_LEN FLOAT\nTRANSFORM  NONE\n")
            np.full(tuple(map(len, axes)), .5/speed, dtype="<f4").tofile(path)
            for r in stations.itertuples():
                time = np.linalg.norm(truth-[r.x_km, r.y_km, r.z_km])/speed
                rows.append((r.station_id, phase, str(origin+time), .15))
        arrivals = pd.DataFrame(rows, columns=["station_id", "phase", "pick_time_utc", "sigma_s"])
        _build_time_fields(out, axes, stations, binary/"Grid2Time")
        hyp = _run_location(out, "installation_test", out, axes, search, arrivals,
                            binary/"NLLoc", NonLinLocOptions(model_sigma_s=.025))
        result = _read_location(hyp)
    offset = float(np.linalg.norm(result["xyz"]-truth))
    time_error = abs(result["origin"]-origin)
    if (offset >= .15 or time_error >= .05 or result["nphases"] != len(arrivals)
            or np.linalg.eigvalsh(result["covariance"]).min() <= 0):
        raise RuntimeError(f"Installation test failed: {offset:.3f} km, {time_error:.4f} s.")
    return dict(location_error_km=offset, origin_error_s=time_error, probability_samples=len(result["scatter"]))


# Plotting uses the same station, model and covariance coordinates as the run.
_BLUE = "#236ba4"
_RED = "#b84630"
_GREEN = "#167d78"
_INK = "#263746"
_PHASE_COLOR = {"P": _BLUE, "S": _RED}
_FIGURE_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.edgecolor": "#7b8790",
    "axes.linewidth": .7, "text.color": _INK, "axes.labelcolor": _INK,
    "xtick.color": _INK, "ytick.color": _INK, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
}


def _save_figure(fig, folder, stem, formats):
    """Write a Matplotlib figure using the requested figure formats."""
    if folder is None:
        return
    folder = _path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(folder/f"{stem}.{ext}", dpi=240, bbox_inches="tight", pad_inches=.08)


def plot_picks(
    phase_result: PhaseNetResult, selection: PickSelection, *, output_dir=None, station_ids=None,
    stations_per_page=10, formats=("png", "pdf"),
):
    """Draw selected three-component records with TauP, candidates and picks.
    
    Shows vertical time markers for 1D TauP reference times, all PhaseNet
    candidates, accepted picks and downweighted candidates. Each component is
    scaled independently for legibility. By default each page shows ten
    stations in five rows and two columns (set ``stations_per_page=12`` for
    six rows). ``station_ids`` restricts visible panels. Returns a list of Matplotlib
    figures and saves files when ``output_dir`` is set. ``formats`` controls
    extensions, e.g. ``('png',)``. Raw waveform values are not changed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    stations = phase_result.stations.sort_values(["distance_km", "station_id"])
    if station_ids is not None:
        stations = stations.loc[stations.station_id.isin(station_ids)]
    if stations_per_page < 1:
        raise ValueError("stations_per_page must be positive.")
    figures = []
    for start in range(0, len(stations), stations_per_page):
        page = stations.iloc[start:start+stations_per_page]
        ncols = min(len(page), 2)
        nrows = math.ceil(len(page)/ncols)
        with plt.rc_context(_FIGURE_STYLE):
            fig, axs = plt.subplots(nrows, ncols, figsize=(5.15*ncols, 1.47*nrows+.55),
                                    squeeze=False, layout="constrained")
            for ax, row in zip(axs.flat, page.itertuples()):
                sid = row.station_id
                stream = read(str(phase_result.input_dir/f"{sid}.mseed"), format="MSEED")
                chosen = selection.arrivals.loc[selection.arrivals.station_id.eq(sid)]
                candidates = selection.candidates.loc[selection.candidates.station_id.eq(sid)]
                pred = selection.predictions.loc[selection.predictions.station_id.eq(sid)]
                with_times = pred.loc[np.isfinite(pred.taup_tt_s)]
                reference = UTCDateTime(selection.settings["reference_origin_utc"])
                times = [*with_times.taup_tt_s, *chosen.time_from_reference_s]
                first = min(times)-10. if times else min(tr.stats.starttime-reference for tr in stream)
                last = max(times)+14. if times else max(tr.stats.endtime-reference for tr in stream)
                for level, comp in zip((2, 1, 0), "ZNE"):
                    tr = stream.select(channel=f"*{comp}")[0]
                    time = tr.times()+(tr.stats.starttime-reference)
                    use = (time >= first) & (time <= last)
                    if use.any():
                        data = tr.data[use].astype(float)
                        data -= np.median(data)
                        norm = max(float(np.quantile(abs(data), .99)), 1e-15)
                        ax.plot(time[use], level+.42*np.clip(data/norm, -1., 1.), color=_INK,
                                lw=.55, rasterized=len(data) > 6000)
                for p in with_times.itertuples():
                    ax.axvline(p.taup_tt_s, ls=":", color=_PHASE_COLOR[p.phase], lw=1.05)
                for p in candidates.itertuples():
                    if first <= p.time_from_reference_s <= last and not p.selected:
                        ax.axvline(p.time_from_reference_s, color=_PHASE_COLOR[p.phase], lw=.65, alpha=.25)
                for p in chosen.itertuples():
                    ax.axvline(p.time_from_reference_s, color=_PHASE_COLOR[p.phase], lw=1.15,
                               ls="--" if p.screening == "downweighted" else "-")
                ax.set(xlim=(first, last), ylim=(-.48, 2.48), yticks=[0, 1, 2], yticklabels=["E", "N", "Z"])
                ax.set_title(f"{sid}  ·  {row.channel_prefix}  ·  {row.distance_km:.0f} km", loc="left")
                ax.tick_params(axis="both", length=2.5)
                ax.grid(axis="x", color="#e6ebef", linewidth=.55)
            for ax in list(axs.flat)[len(page):]:
                ax.remove()
            handles = [
                Line2D([], [], color=_BLUE, label="P"), Line2D([], [], color=_RED, label="S"),
                Line2D([], [], color=_INK, ls=":", label="TauP"),
                Line2D([], [], color=_INK, alpha=.25, label="Other candidate"),
                Line2D([], [], color=_INK, ls="--", label="Downweighted"),
            ]
            fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=8)
            fig.supxlabel("Time from input origin (s)")
            _save_figure(fig, output_dir, f"phase_picks_{len(figures)+1:02}", formats)
        figures.append(fig)
    return figures


def _ellipse(mean, cov, axes, level):
    """Return points on a two-dimensional Gaussian confidence ellipse."""
    from scipy.stats import chi2
    eig, vec = np.linalg.eigh(cov[np.ix_(axes, axes)])
    angle = np.linspace(0., 2.*np.pi, 241)
    circle = np.vstack((np.cos(angle), np.sin(angle)))
    radii = np.sqrt(np.maximum(eig, 0.)*chi2.ppf(level, 2))
    return np.asarray(mean)[list(axes)]+((vec*radii)@circle).T


def _location_points(result):
    """Extract reference, fitted, posterior mean and covariance SW4 arrays."""
    return (np.asarray(result.summary["reference_xyz_sw4_km"]),
            np.asarray(result.summary["hypocentre_xyz_sw4_km"]),
            np.asarray(result.summary["posterior_mean_sw4_km"]),
            np.asarray(result.summary["covariance_sw4_km2"]))


def _position_label(value, sigma, unit):
    # Keep up to two meaningful figures in the reported uncertainty.
    """Format a coordinate and its standard deviation at useful precision."""
    decimals = min(6, max(1, 1-int(math.floor(math.log10(sigma))))) if sigma > 0 else 3
    return f"{value:.{decimals}f} ± {sigma:.{decimals}f} {unit}"


def _geodetic_offsets_km(lon, lat, lon0, lat0, geod):
    """Convert geographic coordinates to WGS84 local east/north distances (km).

    The reference is ``(lon0, lat0)``. Using forward geodesic azimuth and
    distance avoids treating longitude degrees as kilometres near 45° south.
    """
    lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    azimuth, _, distance_m = geod.inv(np.full(lon.shape, lon0), np.full(lat.shape, lat0), lon, lat)
    angle = np.deg2rad(azimuth)
    return np.column_stack((np.ravel(distance_m*np.sin(angle))/1000.,
                            np.ravel(distance_m*np.cos(angle))/1000.))


def _local_location_statistics(result: RelocationResult) -> dict:
    """Represent saved native NonLinLoc locations in local east/north/depth km.

    The .scat file already has both original grid positions and geographic
    positions. A local linear map fitted to these paired samples transforms
    the *native NonLinLoc covariance* to east/north/depth without reopening the
    very large SFile or changing any relocation quantities. The approximation
    is appropriate for the small footprint of a typical relocation PDF.
    """
    from pyproj import Geod

    summary = result.summary
    ref_event = summary["reference_event"]
    source = result.fixed_source
    ref_lon, ref_lat = float(ref_event["event_lon"]), float(ref_event["event_lat"])
    lon, lat = result.scatter["longitude"].to_numpy(float), result.scatter["latitude"].to_numpy(float)
    if len(lon) < 3 or not np.isfinite(np.r_[lon, lat]).all():
        raise ValueError("Location scatter needs at least three finite geographic samples.")

    geod = Geod(ellps="WGS84")
    scatter_en = _geodetic_offsets_km(lon, lat, ref_lon, ref_lat, geod)
    fit_en = _geodetic_offsets_km(source["longitude"], source["latitude"], ref_lon, ref_lat, geod)[0]
    samples_native = result.scatter[["x_km", "y_km", "depth_km"]].to_numpy(float)
    ref_native, fit_native, mean_native, cov_native = _location_points(result)
    design = samples_native[:, :2] - samples_native[:, :2].mean(axis=0)
    response = scatter_en - scatter_en.mean(axis=0)
    if np.linalg.matrix_rank(design) < 2:
        raise ValueError("Location scatter has insufficient horizontal spread to transform covariance.")
    matrix = np.linalg.lstsq(design, response, rcond=None)[0].T
    jac = np.eye(3)
    jac[:2, :2] = matrix
    covariance = jac@cov_native@jac.T
    covariance = (covariance + covariance.T)/2.
    fit = np.array([*fit_en, float(source["depth_km"])])
    mean = fit + jac@(mean_native-fit_native)
    samples = np.column_stack((scatter_en, samples_native[:, 2]))
    ref = np.array([0., 0., float(ref_event["event_depth_km"])])
    return dict(fit=fit, mean=mean, reference=ref, samples=samples,
                covariance=covariance, geod=geod)


def relocation_uncertainty(result: RelocationResult) -> dict:
    """Summarise marginal 1-sigma errors and 68/95% location intervals.

    Returns
    -------
    dict
        ``latitude`` and ``longitude`` each contain ``sigma_deg`` and
        ``sigma_km``; ``depth`` has ``sigma_km``. These are 1D marginal
        standard deviations, *not* 68% horizontal ellipse semi-axes.
        ``horizontal_68`` and ``horizontal_95`` contain Gaussian 2D ellipse
        ``semi_major_km``, ``semi_minor_km`` and the axis ``azimuth_deg``
        clockwise from true north (ambiguous by 180 degrees). ``vertical_95``
        is the 95% marginal *depth* interval, with ``half_width_km`` and bounds
        ``lower_depth_km``/``upper_depth_km`` centred on the fitted depth.
        ``ellipsoid_95`` contains the *joint* 3D 95% Gaussian ellipsoid's
        three principal semi-axes and directions. ``sample_diagnostics``
        compares the NonLinLoc spatial PDF samples with the Gaussian fit.
        ``origin_time`` gives marginal timing uncertainty, if available.

    Notes
    -----
    The covariance is calculated by NonLinLoc from its location PDF and is
    conditional on the chosen travel-time model and error assumptions. The
    fitted hypocentre (maximum-PDF location) can differ from the PDF mean,
    about which the ellipses are centred. Strongly non-Gaussian or multimodal
    location PDFs require inspection of ``result.scatter`` rather than treating
    these Gaussian summaries as exact probability regions.
    """
    from scipy.stats import chi2

    loc = _local_location_statistics(result)
    source, summary = result.fixed_source, result.summary
    geod = loc["geod"]
    geo = summary["approximate_geographic_std"]
    lat, lon = float(source["latitude"]), float(source["longitude"])
    sigma_lat, sigma_lon = float(geo["latitude_deg"]), float(geo["longitude_deg"])
    lat_km = geod.inv(lon, lat, lon, lat + sigma_lat)[2]/1000.
    lon_km = geod.inv(lon, lat, lon + sigma_lon, lat)[2]/1000.
    eig, vec = np.linalg.eigh(loc["covariance"][:2, :2])
    order = np.argsort(eig)[::-1]
    eig, vec = np.maximum(eig[order], 0.), vec[:, order]
    # East/north coordinates: clockwise azimuth from geographic north.
    bearing = float(np.degrees(np.arctan2(vec[0, 0], vec[1, 0])) % 180.)

    def horizontal_region(level):
        radius = np.sqrt(eig*chi2.ppf(level, 2))
        return dict(semi_major_km=float(radius[0]), semi_minor_km=float(radius[1]),
                    azimuth_deg=bearing)

    # 95% marginal depth interval for a Gaussian location PDF, not a 3D
    # ellipsoid semi-axis (which would require a chi-square quantile with 3 dof).
    depth_sigma = float(geo["depth_km"])
    depth_half_width_95 = float(np.sqrt(chi2.ppf(.95, 1)) * depth_sigma)
    depth_fit = float(source["depth_km"])

    # Joint 3D Gaussian 95% region: three spatial degrees of freedom.
    eig3, vec3 = np.linalg.eigh(loc["covariance"])
    order3 = np.argsort(eig3)[::-1]
    eig3, vec3 = np.maximum(eig3[order3], 0.), vec3[:, order3]
    ellipsoid = dict(confidence=.95, coordinate_system="east_north_depth_km",
        principal_axes=[dict(
            semi_axis_km=float(np.sqrt(eig3[k]*chi2.ppf(.95, 3))),
            azimuth_deg=float(np.degrees(np.arctan2(vec3[0, k], vec3[1, k])) % 180.),
            plunge_deg=float(np.degrees(np.arctan2(abs(vec3[2, k]),
                                                 np.hypot(vec3[0, k], vec3[1, k])))),
            direction_end=vec3[:, k].tolist()) for k in range(3)])

    return dict(
        ellipsoid_95=ellipsoid,
        sample_diagnostics=sample_uncertainty_diagnostics(result, location=loc),
        latitude=dict(sigma_deg=sigma_lat, sigma_km=float(lat_km)),
        longitude=dict(sigma_deg=sigma_lon, sigma_km=float(lon_km)),
        depth=dict(sigma_km=depth_sigma),
        origin_time=dict(sigma_s=summary.get("origin_time_std_s")),
        horizontal_68=horizontal_region(.68), horizontal_95=horizontal_region(.95),
        vertical_95=dict(half_width_km=depth_half_width_95,
                         lower_depth_km=depth_fit-depth_half_width_95,
                         upper_depth_km=depth_fit+depth_half_width_95),
        search_boundary_warning=bool(summary["check_search_boundary"]),
    )


def plot_relocation_geographic(result: RelocationResult, *, output_dir=None,
                               formats=("png", "pdf")):
    """Plot relocated hypocentre and uncertainty in geographic east/north/depth.

    Panels show local east/north distances in kilometres from the *input*
    epicentre and absolute positive-down depth. The input and fitted locations
    are shown alongside samples from NonLinLoc's location probability density.
    The dashed 68% and solid 95% curves are 2D marginal Gaussian ellipses
    centred on the *PDF mean*, not the maximum-PDF fitted hypocentre.

    The header reports latitude, longitude, depth and full UTC origin datetime
    on one line, with marginal 1-sigma errors and approximate WGS84 kilometre
    equivalents. A second line reports the 95% horizontal-ellipse principal
    semi-axes and separate marginal 95% vertical depth half-width. These are
    not the three axes of one joint 3D 95% ellipsoid. Errors depend on the
    prescribed 3D velocity model and pick uncertainties. It does not show
    the simulation model's rotated x/y axes or identify their standard deviations
    as geographic uncertainties. Saves ``relocation_summary`` and returns fig.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    loc = _local_location_statistics(result)
    ref, xyz, mean, samples, cov = (loc[k] for k in
                                   ("reference", "fit", "mean", "samples", "covariance"))
    source, summary = result.fixed_source, result.summary
    unc = result.uncertainty
    lat = _position_label(source["latitude"], unc["latitude"]["sigma_deg"], "°")
    lon = _position_label(source["longitude"], unc["longitude"]["sigma_deg"], "°")
    depth = _position_label(source["depth_km"], unc["depth"]["sigma_km"], "km")
    fitted_time = UTCDateTime(source["origin_time"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    sigma_t = summary.get("origin_time_std_s")
    time = f"{fitted_time} UTC ± {sigma_t:.2f} s" if sigma_t is not None else f"{fitted_time} UTC"
    horiz95 = unc["horizontal_95"]
    vertical95 = unc["vertical_95"]

    with plt.rc_context(_FIGURE_STYLE):
        fig = plt.figure(figsize=(11.7, 6.4), layout="constrained")
        panels = fig.add_gridspec(2, 3, height_ratios=(.28, 1.))
        header = fig.add_subplot(panels[0, :])
        header.axis("off")
        header.text(.01, .99, f"{summary['event_id']}  |  NonLinLoc hypocentre", va="top",
                    fontsize=14, fontweight="bold", transform=header.transAxes)
        # Keep the full hypocentre and UTC origin on a single, readable row.
        for x, label in (
            (.01, f"Latitude  {lat} ({unc['latitude']['sigma_km']:.1f} km)"),
            (.275, f"Longitude  {lon} ({unc['longitude']['sigma_km']:.1f} km)"),
            (.55, f"Depth  {depth}"),
            (.73, f"Origin  {time}"),
        ):
            header.text(x, .78, label, va="top", fontsize=9,
                        transform=header.transAxes)
        used = result.arrivals.loc[result.arrivals["used"].eq(True)]
        counts = used["phase"].value_counts()
        n_p, n_s = int(counts.get("P", 0)), int(counts.get("S", 0))
        header.text(.01, .57,
                    f"{len(summary['used_stations'])} stations / {summary['used_arrivals']} arrivals"
                    f" ({n_p} P, {n_s} S)"
                    f"     RMS {summary['rms_residual_s']:.2f} s"
                    f"     Gap {summary['azimuth_gap_deg']:.0f}°",
                    va="top", fontsize=9, transform=header.transAxes)
        header.text(.01, .36,
                    f"95% horizontal ellipse (major × minor): "
                    f"{horiz95['semi_major_km']:.1f} × {horiz95['semi_minor_km']:.1f} km"
                    f"  (azimuth {horiz95['azimuth_deg']:.0f}°)"
                    f"     |     95% depth: ±{vertical95['half_width_km']:.1f} km",
                    va="top", fontsize=9, transform=header.transAxes)
        detail = ("Coordinate ± values: marginal 1σ; H ellipse: 2D 95%; depth: marginal 1D 95%; "
                  "not a joint 3D region; conditional on model and picks")
        if summary["check_search_boundary"]:
            detail += "  |  WARNING: location near search boundary"
        header.text(.01, .13, detail, va="top", fontsize=8, color="#546775",
                    transform=header.transAxes)

        labels = ("East of input (km)", "North of input (km)", "Depth (km, positive down)")
        for col, (pair, title) in enumerate(zip(((0, 1), (0, 2), (1, 2)),
                                                  ("Map view", "East–depth", "North–depth"))):
            ax = fig.add_subplot(panels[1, col])
            i, j = pair
            ax.scatter(samples[:, i], samples[:, j], s=3, alpha=.19, color=_BLUE,
                       linewidths=0, rasterized=True, zorder=2)
            for level, style in ((.68, "--"), (.95, "-")):
                ax.plot(*_ellipse(mean, cov, pair, level).T, style, color=_INK, lw=1.1, zorder=3)
            ax.scatter(xyz[i], xyz[j], marker="*", color=_RED, s=98, zorder=4)
            ax.scatter(ref[i], ref[j], marker="x", color="#5e6d78", s=35, zorder=4)
            ax.set(xlabel=labels[i], ylabel=labels[j], aspect="equal" if j != 2 else "auto")
            if col == 0:
                # Keep the equal-distance map square while aligning its top
                # with the two depth panels rather than centring it vertically.
                ax.set_anchor("N")
            if col == 2:
                ax.set_ylabel("")
            ax.set_title(title, loc="left")
            ax.grid(color="#e5eaed", lw=.65, zorder=0)
            if j == 2:
                ax.invert_yaxis()
        handles = [
            Line2D([], [], marker=".", color=_BLUE, ls="", label="Location samples"),
            Line2D([], [], color=_INK, ls="--", label="68% Gaussian ellipse"),
            Line2D([], [], color=_INK, label="95% Gaussian ellipse"),
            Line2D([], [], marker="*", color=_RED, ls="", label="Relocated"),
            Line2D([], [], marker="x", color="#5e6d78", ls="", label="Input"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=8)
        _save_figure(fig, output_dir or result.output_dir, "relocation_summary", formats)
    return fig


def plot_relocation(result: RelocationResult, *, output_dir=None, formats=("png", "pdf")):
    """Plot a relocation using the geographic figure, retaining the original API.

    The wrapper can continue calling ``plot_relocation(result)`` unchanged;
    use ``plot_relocation_geographic(result)`` for an explicit public entry point.
    """
    return plot_relocation_geographic(result, output_dir=output_dir, formats=formats)


def plot_velocity_model(
    result: RelocationResult, grid: TravelTimeGrid | None = None, *, phase="S", slice_depth_km=None,
    output_dir=None, formats=("png", "pdf"),
):
    """Plot model velocity slices (native SFile or interpolated CSV) and source.

    ``phase='P'`` displays Vp; ``phase='S'`` (default) displays Vs. The two
    horizontal panels show physical depths of 0 km and the fitted hypocentral
    depth, or ``slice_depth_km`` when specified. Native SFile slices use HDF5
    hyperslabs; tabular models interpolate just the plotted footprint. Neither
    uses the coarser NonLinLoc travel-time buffer.
    No velocity is fabricated above topography: such cells are grey/transparent.
    The 3D illustration decimates native horizontal nodes to at most 65 per
    direction to keep rendering practical, while both 2D panels remain native.
    Stations, 95% Gaussian ellipses and the north arrow are included. ``grid``
    defaults to reopening the saved travel-grid metadata. Returns a figure and
    writes selected formats (PNG by the wrapper default). Depths are absolute
    positive-down kilometres, not depths below local terrain. Native SW4
    displays use y horizontally and x vertically to preserve geographic
    handedness; tabular models use projected east/north.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable

    if phase not in _PHASES:
        raise ValueError("phase must be 'P' or 'S'.")
    grid = grid or _reopen_grid(result.summary, result.stations)
    from matplotlib.ticker import MaxNLocator

    ref, xyz, mean, cov = _location_points(result)
    xg, yg, zg = grid.axes
    h = grid.spacing_km
    depths = [0., float(xyz[2] if slice_depth_km is None else slice_depth_km)]
    if min(depths) < zg[0] or max(depths) > zg[-1]:
        raise ValueError("Requested display depths must fall within the travel-time grid.")

    # Plot native material values, not an interpolated image of the coarser
    # travel-time buffer. Its artificial above-surface extension is NOT shown.
    with _open_velocity_model(grid.model_sfile, grid.model_crs) as model:
        bounds = (xg[0]*1000., xg[-1]*1000., yg[0]*1000., yg[-1]*1000.)
        native = [model.horizontal_slice("vp" if phase == "P" else "vs",
                                         depth_m=depth*1000., bounds_xy_m=bounds)
                  for depth in depths]
        azimuth = np.deg2rad(float(model.true_azimuth(ref[0]*1000., ref[1]*1000.)))
    x, y = native[0]["x_m"]/1000., native[0]["y_m"]/1000.
    pixel = native[0]["spacing_m"]/1000.
    custom = isinstance(grid.model_sfile, VelocityModel3D)
    x_label, y_label = ("Projected east", "Projected north") if custom else ("SW4 x", "SW4 y")
    slices = [item["values"]/1000. for item in native]
    finite = np.concatenate([a[np.isfinite(a)] for a in slices])
    if finite.size == 0:
        raise ValueError("No physical SFile material is present at the requested display depths.")
    vmin, vmax = np.quantile(finite, [.02, .98])
    if vmax <= vmin:
        vmin, vmax = vmin-.1, vmax+.1
    norm = Normalize(vmin, vmax, clip=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#e8ebef")
    stations = result.stations.loc[result.stations.used_in_location.eq(True)]
    xs, ys = stations.x_km-ref[0], stations.y_km-ref[1]
    x, y = x-ref[0], y-ref[1]
    xyz, mean = xyz-np.r_[ref[:2], 0.], mean-np.r_[ref[:2], 0.]
    north_direction = np.array([np.cos(azimuth), -np.sin(azimuth)])
    if not custom:
        # Display SW4 y horizontally and x vertically, including all points
        # and covariance axes. Keep the native solver/grid unchanged.
        x, y = y, x
        xs, ys = ys, xs
        slices = [velocity.T for velocity in slices]
        x_label, y_label = y_label, x_label
        order = [1, 0, 2]
        xyz, mean = xyz[order], mean[order]
        cov = cov[np.ix_(order, order)]
        north_direction = north_direction[::-1]
    ellipse = _ellipse(mean, cov, (0, 1), .95)
    with plt.rc_context(_FIGURE_STYLE):
        fig = plt.figure(figsize=(11.1, 6.0), layout="constrained")
        layout = fig.add_gridspec(2, 2, width_ratios=(.88, 1.45))
        maps = [fig.add_subplot(layout[i, 0]) for i in (0, 1)]
        ax3 = fig.add_subplot(layout[:, 1], projection="3d", proj_type="ortho", computed_zorder=False)
        for ax, depth, velocity in zip(maps, depths, slices):
            ax.imshow(np.ma.masked_invalid(velocity.T), origin="lower",
                      extent=(x[0]-pixel/2., x[-1]+pixel/2.,
                              y[0]-pixel/2., y[-1]+pixel/2.),
                      interpolation="nearest", cmap=cmap, norm=norm, aspect="equal")
            ax.scatter(xs, ys, marker="^", color="white", edgecolors=_INK, linewidths=.65, s=22)
            ax.scatter(*xyz[:2], marker="*", color="#f1ad46", edgecolors=_INK, linewidths=.6, s=86)
            ax.set(aspect="equal", ylabel=f"{y_label} from input (km)",
                   xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
            ax.set_title("Sea level · 0 km" if depth == 0. else f"Depth · {depth:.1f} km", loc="left")
        # North expressed in the rotated SW4 axes; equal scales preserve the direction.
        length = .105*min(np.ptp(x), np.ptp(y))
        start = np.array([x[0]+.15*np.ptp(x), y[0]+.83*np.ptp(y)])
        end = start + length*north_direction
        maps[0].annotate("", xy=end, xytext=start,
                         arrowprops=dict(arrowstyle="-|>", lw=1.1, color="white", shrinkA=0, shrinkB=0))
        maps[0].text(*(end+.02*length), "N", color="white", va="bottom", ha="left", fontweight="bold")
        maps[0].tick_params(labelbottom=False)
        maps[1].set_xlabel(f"{x_label} from input (km)")

        i, j = (np.unique(np.linspace(0, len(axis)-1, min(len(axis), 65), dtype=int))
                for axis in (x, y))
        xx, yy = np.meshgrid(x[i], y[j], indexing="ij")
        for depth, velocity, alpha, order in zip(depths, slices, (.34, .73), (2, 1)):
            ax3.plot_surface(xx, yy, np.full_like(xx, depth), facecolors=cmap(norm(velocity[np.ix_(i, j)])),
                             alpha=alpha, linewidth=0, shade=False, antialiased=False,
                             rasterized=True, zorder=order)
        ax3.scatter(xs, ys, stations.z_km, marker="^", color="white", edgecolors=_INK, linewidths=.7,
                    s=29, depthshade=False, zorder=5)
        ax3.plot([xyz[0]]*2, [xyz[1]]*2, [0., xyz[2]], ls=":", color=_INK, lw=1, zorder=3)
        ax3.plot(ellipse[:, 0], ellipse[:, 1], np.full(len(ellipse), mean[2]), color=_INK, lw=1, zorder=4)
        ax3.scatter(*xyz, marker="*", color="#f1ad46", edgecolors=_INK, linewidths=.7, s=114,
                    depthshade=False, zorder=6)
        for pair in ((0, 2), (1, 2)):
            e = _ellipse(mean, cov, pair, .95)
            view = np.broadcast_to(mean, (len(e), 3)).copy()
            view[:, list(pair)] = e
            ax3.plot(*view.T, color=_INK, lw=.9, ls="--", zorder=4)
        ztop = min(float(stations.z_km.min()), 0., float(xyz[2]))-max(2., h)
        zbottom = max(max(depths), float(xyz[2])+2.5*math.sqrt(cov[2, 2]))+max(3., h)
        ax3.set(xlabel=f"{x_label} (km)", ylabel=f"{y_label} (km)",
                xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(zbottom, ztop))
        ax3.text2D(.92, .67, "Depth (km)", transform=ax3.transAxes,
                   rotation=90, ha="center", va="center", fontsize=8)
        ax3.zaxis.set_major_locator(MaxNLocator(5))
        ax3.set_box_aspect((np.ptp(x), np.ptp(y), zbottom-ztop), zoom=1.04)
        ax3.view_init(elev=26, azim=-58)
        ax3.tick_params(labelsize=8, pad=1)
        ax3.set_title("Orthographic view", loc="left")
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=maps, label=f"V{phase.lower()} (km/s)",
                     pad=.04, fraction=.05, extend="both")
        ax3.legend(handles=[
            Line2D([], [], marker="^", markerfacecolor="white", markeredgecolor=_INK, ls="", label="Used station"),
            Line2D([], [], marker="*", markerfacecolor="#f1ad46", markeredgecolor=_INK, ls="", label="Hypocentre"),
            Line2D([], [], color=_INK, lw=1., label="95% Gaussian ellipses"),
        ], loc="upper center", bbox_to_anchor=(.53, -.025), ncol=3, fontsize=7)
        source_label = "Interpolated CSV velocities" if custom else "Native SFile velocities"
        fig.suptitle(f"{result.summary['event_id']}  |  {source_label} "
                     f"(plot dx={pixel:g} km; travel grid={h:g} km)", fontweight="bold")
        _save_figure(fig, output_dir or result.output_dir, f"velocity_sections_{phase.lower()}", formats)
    return fig


def plot_residuals(result: RelocationResult, *, output_dir=None, formats=("png", "pdf")):
    """Draw used P/S observed-minus-predicted residuals in seconds.
    
    Shows each phase's NonLinLoc residual and its specified one-sigma timing
    uncertainty, ordered by epicentral distance if available. Only observations
    with positive native location weight are shown. Returns a Matplotlib figure
    and writes files with the selected extensions in ``formats``."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    used = result.arrivals.loc[result.arrivals.used].copy()
    order = result.stations.loc[result.stations.station_id.isin(used.station_id)]
    order = order.sort_values("distance_km") if "distance_km" in order else order.sort_values("station_id")
    positions = {sid: i for i, sid in enumerate(order.station_id)}
    with plt.rc_context(_FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(6.4, max(2.7, .23*len(positions)+1.25)), layout="constrained")
        ax.axvline(0., color="#596d7d", ls=":", lw=1.)
        for phase, shift in (("P", -.14), ("S", .14)):
            data = used.loc[used.phase.eq(phase)]
            if not data.empty:
                ax.errorbar(data.residual_s, data.station_id.map(positions)+shift, xerr=data.sigma_s, fmt="o",
                            ms=3.8, lw=.8, capsize=2., color=_PHASE_COLOR[phase], label=f"{phase} ± pick σ")
        ax.set(yticks=list(positions.values()), yticklabels=list(positions),
               xlabel="Observed minus predicted arrival (s)")
        ax.xaxis.set_major_locator(MaxNLocator(7))
        ax.grid(axis="x", color="#e5eaed", lw=.65)
        ax.invert_yaxis()
        ax.set_title(f"{result.summary['event_id']}  |  Arrival residuals", loc="left")
        ax.legend(loc="best")
        _save_figure(fig, output_dir or result.output_dir, "arrival_residuals", formats)
    return fig

# ---------- R1 diagnostics: posterior samples, standardised residuals ----------

def sample_uncertainty_diagnostics(result: RelocationResult, *, location=None) -> dict:
    """Compare sampled NonLinLoc spatial PDF with its Gaussian approximation.

    OCT/MET scatter points approximate posterior location sampling. Report
    empirical marginal central 95% intervals in local E/N/depth kilometres,
    skewness and sample occupancy of the *joint* Gaussian ellipsoids.
    These diagnostics are conditional on picks, velocity model and likelihood;
    they do not provide calibrated epistemic/model uncertainty.
    """
    from scipy.stats import chi2, skew
    loc = _local_location_statistics(result) if location is None else location
    pts, mean, cov = (np.asarray(loc[k], float) for k in ('samples','mean','covariance'))
    if pts.shape[1:] != (3,) or len(pts) < 20 or not np.isfinite(pts).all():
        raise ValueError('NonLinLoc requires at least 20 finite 3D PDF samples.')
    cov = (cov + cov.T)/2.
    eig, vectors = np.linalg.eigh(cov)
    if eig.min() > 0:
        d2 = np.sum(((pts - mean) @ vectors)**2 / eig, axis=1)
        coverage = {str(round(q*100)): float(np.mean(d2 <= chi2.ppf(q, 3))) for q in (.68, .95)}
    else:
        coverage = {'68': None, '95': None}
    stats = {}
    for j, axis in enumerate(('east','north','depth')):
        x = pts[:, j]
        q = np.quantile(x, (.025, .16, .5, .84, .975))
        stats[axis] = dict(q025_km=float(q[0]), q16_km=float(q[1]),
                           median_km=float(q[2]), q84_km=float(q[3]), q975_km=float(q[4]),
                           sample_std_km=float(np.std(x, ddof=1)),
                           gaussian_std_km=float(np.sqrt(max(0., cov[j,j]))),
                           skewness=float(skew(x, bias=False)) if np.std(x) > 0 else 0.)
    return dict(n_samples=len(pts), sample_mean_minus_pdf_mean_km=float(np.linalg.norm(pts.mean(0)-mean)),
                marginal=stats, gaussian_3d_occupancy=coverage,
                non_gaussian_flag=bool(coverage['95'] is None or abs(coverage['95']-.95) > .08
                                       or any(abs(v['skewness']) > .75 for v in stats.values())),
                note='Descriptive comparison of spatial samples with conditional Gaussian ellipsoids.')


def standardised_residuals(result: RelocationResult) -> pd.DataFrame:
    """Nominal per-pick residual / sqrt(pick variance + model variance).

    A marginal normalisation, NOT a whitened residual when model errors are
    correlated, and NOT the EDT_OT_WT objective function. Original arrivals
    and raw residuals remain unchanged. Unused arrivals have NaN scores.
    """
    frame = result.arrivals.copy()
    sigma = pd.to_numeric(frame.sigma_s, errors='coerce').to_numpy(float)
    raw = pd.to_numeric(frame.residual_s, errors='coerce').to_numpy(float)
    model_sigma = float(result.summary.get('nonlinloc_options', {}).get('model_sigma_s', 0.))
    denom = np.hypot(sigma, model_sigma)
    used = frame.used.eq(True).to_numpy() & np.isfinite(raw) & np.isfinite(denom) & (denom > 0)
    frame['nominal_sigma_s'] = denom
    frame['nominal_standardised_residual'] = np.where(used, raw / np.maximum(denom, 1e-15), np.nan)
    frame['outside_nominal_2sigma'] = used & (abs(frame['nominal_standardised_residual'].to_numpy(float)) > 2)
    return frame


def plot_sample_uncertainty(result: RelocationResult, *, output_dir=None, formats=('png',)):
    """Plot sampled east/north/depth marginals and the 3D Gaussian-CDF check."""
    import matplotlib.pyplot as plt
    from scipy.stats import chi2, norm
    loc = _local_location_statistics(result)
    pts, mean, cov = (np.asarray(loc[k],float) for k in ('samples','mean','covariance'))
    with plt.rc_context(_FIGURE_STYLE):
        fig, axs = plt.subplots(2, 2, figsize=(10.2,7.1), layout='constrained')
        for j, ax in enumerate(axs.flat[:3]):
            x = pts[:,j]
            ax.hist(x, bins='auto', density=True, color=_BLUE, alpha=.4, label='NonLinLoc samples')
            sig = float(np.sqrt(max(0., cov[j,j])))
            if sig > 0:
                xx = np.linspace(x.min(), x.max(), 200)
                ax.plot(xx, norm.pdf(xx, mean[j], sig), color=_RED, lw=1.4, label='Gaussian')
            for bound in np.quantile(x, (.025,.975)):
                ax.axvline(bound, color=_INK, lw=1., ls=':')
            ax.set(xlabel=f"{('East','North','Depth')[j]} (km)", ylabel='Density')
            ax.grid(alpha=.15)
        axs.flat[0].legend(fontsize=8)
        ax = axs.flat[3]
        eig, vec = np.linalg.eigh(cov)
        if eig.min() > 0:
            d2 = np.sort(np.sum(((pts-mean)@vec)**2/eig, axis=1))
            ax.step(d2, np.arange(1,len(d2)+1)/len(d2), where='post',
                    color=_BLUE, label='Empirical PDF')
            xx = np.linspace(0, max(1.,np.quantile(d2,.99)),200)
            ax.plot(xx, chi2.cdf(xx,3), color=_RED, label='Gaussian χ²(3)')
            ax.set_xlim(0,xx[-1]); ax.legend(fontsize=8)
        ax.set(xlabel='Squared Mahalanobis distance', ylabel='Cumulative fraction')
        ax.grid(alpha=.15)
        fig.suptitle(f"{result.summary['event_id']} | PDF sample diagnostics", weight='bold')
        _save_figure(fig, output_dir or result.output_dir, 'sample_uncertainty', formats)
    return fig


def plot_residual_diagnostics(result: RelocationResult, *, output_dir=None, formats=('png',)):
    """Plot nominal standardised P/S residuals versus distance and azimuth.

    Grey ±2 reference lines are visual guides, not calibrated thresholds for
    correlated model errors or EDT location methods.
    """
    import matplotlib.pyplot as plt
    data = standardised_residuals(result).loc[lambda x:x.used].copy()
    station = result.stations.set_index('station_id')
    data['distance_km'] = data.station_id.map(station.distance_km)
    hyp = result.fixed_source
    az = {sid:gps2dist_azimuth(hyp['latitude'], hyp['longitude'],r.station_lat,r.station_lon)[1]
          for sid,r in station.iterrows()}
    data['azimuth_deg'] = data.station_id.map(az)
    with plt.rc_context(_FIGURE_STYLE):
        fig, axs = plt.subplots(1,2,figsize=(10.3,3.5),layout='constrained')
        for ax,xkey,xlabel in zip(axs,('distance_km','azimuth_deg'),('Distance (km)','Azimuth (°)')):
            for phase in _PHASES:
                p = data.loc[data.phase.eq(phase)]
                ax.scatter(p[xkey],p.nominal_standardised_residual,
                           label=phase,color=_PHASE_COLOR[phase],alpha=.85,s=26)
            ax.axhline(0,color=_INK,lw=1)
            for limit in (-2.,2.):ax.axhline(limit,color='#8c9aa5',lw=.85,ls='--')
            ax.set(xlabel=xlabel,ylabel='Residual / nominal σ' if ax is axs[0] else '')
            ax.grid(alpha=.15)
        axs[0].legend()
        fig.suptitle(f"{result.summary['event_id']} | Nominal standardised residuals",weight='bold')
        _save_figure(fig,output_dir or result.output_dir,'residual_diagnostics',formats)
    return fig

# ---------- Leave-one-station-out sensitivity (no new Grid2Time fields) ----------

_JACKKNIFE_COLUMNS = (
    "drop_station", "status", "rms_s", "n_stations", "n_arrivals",
    "east_shift_km", "north_shift_km", "horizontal_shift_km",
    "depth_shift_km", "total_shift_km", "origin_shift_s",
    "output_dir", "signature", "message",
)

@dataclass
class JackknifeResult:
    """Saved leave-one-STATION-out relocations using the baseline 3D time grid.

    ``baseline`` is the original all-station result; ``cases`` contains one
    row per omitted station (successful or skipped/failed). ``best`` loads the
    successful case with the lowest *in-sample* RMS, and ``best_event`` gives
    its relocated source dictionary. Since each case fits different arrivals,
    the RMS ranking is a convenience, **not** a statistically comparable model
    score nor a reason to replace the baseline all-station location. Review
    large baseline-to-LOO shifts and station-specific residuals instead.
    """
    output_dir: Path
    baseline: RelocationResult
    cases: pd.DataFrame

    @property
    def best_row(self):
        """Minimum in-sample RMS successful case, or None if none succeeded."""
        good = self.cases.loc[self.cases.status.eq('ok') &
                              pd.to_numeric(self.cases.rms_s,errors='coerce').notna()]
        return None if good.empty else good.sort_values(['rms_s','drop_station']).iloc[0]

    @property
    def best(self):
        """Full RelocationResult for lowest-RMS leave-one-out case, or None."""
        row = self.best_row
        return None if row is None else load_relocation(row['output_dir'])

    @property
    def best_event(self):
        """Event metadata of minimum-RMS leave-one-out case, or None."""
        item = self.best
        return None if item is None else item.event


def load_jackknife(output_dir, *, baseline=None) -> JackknifeResult:
    """Reload a saved jackknife, including failures and its baseline solution.

    ``output_dir`` is ``OUTPUT/<run_label>/jackknife``. The all-station
    result remains independent from the optional minimum-RMS alternative.
    """
    out = _path(output_dir)
    info = json.loads((out/'jackknife.json').read_text())
    if baseline is None:
        baseline = load_relocation(info['baseline_output_dir'])
    if str(baseline.output_dir) != info['baseline_output_dir']:
        raise ValueError('Jackknife baseline differs from the supplied relocation.')
    # A partially written manifest can contain only failures. Keep a stable
    # column schema so result.best_row and notebook displays remain safe.
    frame = pd.DataFrame(info['cases']).reindex(columns=_JACKKNIFE_COLUMNS)
    return JackknifeResult(out, baseline, frame)


def jackknife_relocation(baseline: RelocationResult, grid: TravelTimeGrid, *,
                         stations=None, output_dir=None, reuse=True, on_error='continue') -> JackknifeResult:
    """Repeat NonLinLoc omitting all P/S picks of one station at a time.

    **No waveforms, PhaseNet or 3D slowness/travel-time grids are regenerated.**
    The baseline time fields, model, search bounds and location options are
    reused. Each case has a content-keyed manifest; successful cases can be
    resumed after interruption. Minimum-N-pick gates are enforced independently
    per case. Individual native location runs may still take substantial time.

    Parameters
    ----------
    baseline : RelocationResult
        Already-fitted all-station result, retained unmodified.
    grid : TravelTimeGrid
        In-memory grid returned by the *same* baseline ``relocate`` call.
    stations : iterable of exact station IDs, optional
        Subset of used stations to omit; None runs all available stations.
    output_dir : path or None
        Defaults to ``OUTPUT/<run_label>/jackknife`` next to ``latest.json``.
    reuse : bool
        Reuse completed matching cases after validating their manifest.
    on_error : {'continue', 'raise'}
        Keep a failed/skipped entry or stop on native failures.

    Returns
    -------
    JackknifeResult
        ``.cases`` includes station, residual RMS, omitted-station shifts,
        status and saved paths; ``.best`` and ``.best_event`` give the lowest
        in-sample RMS alternative, not a preferred unbiased estimate.
    """
    if on_error not in ('continue','raise'):
        raise ValueError("on_error must be 'continue' or 'raise'.")
    base = baseline.summary
    if str(grid.root) != str(base['travel_time_cache']):
        raise ValueError('Jackknife grid is not the baseline travel-time cache.')
    expected = base.get('velocity_model_identity')
    actual = _velocity_model_identity(grid.model_sfile)
    if expected is not None and actual != expected:
        raise ValueError('Jackknife velocity model differs from baseline.')
    if expected is None and str(grid.model_sfile) != str(base['sfile']):
        raise ValueError('Jackknife velocity model differs from baseline.')
    used = baseline.arrivals.loc[baseline.arrivals.used.eq(True)].copy()
    if used.empty:
        raise ValueError('Baseline location has no used P/S picks.')
    ids = sorted(used.station_id.unique())
    if stations is None:
        drops = ids
    else:
        drops = sorted(set([stations] if isinstance(stations,str) else stations))
        invalid = sorted(set(drops)-set(ids))
        if invalid:
            raise ValueError(f'Jackknife station(s) absent from used arrivals: {invalid}')
    if not drops:
        raise ValueError('Specify at least one station for the jackknife.')
    opts = _location_options(NonLinLocOptions(**base['nonlinloc_options']))
    out = _path(output_dir) if output_dir is not None else baseline.output_dir.parents[1]/'jackknife'
    out.mkdir(parents=True,exist_ok=True)
    original = _event(base['reference_event'])
    base_origin = UTCDateTime(baseline.fixed_source['origin_time'])
    base_loc = _local_location_statistics(baseline)['fit']
    surface_path = grid.root/'surface.npy'
    if not surface_path.is_file():
        raise FileNotFoundError(f'Missing cached travel-grid surface: {surface_path}')
    surface = np.load(surface_path)
    # Keep station_id as a column: _valid_time_field() checks the header's
    # receiver ID and coordinates via attributes of this Series.
    receiver = grid.stations.set_index('station_id', drop=False)
    if not set(ids) <= set(receiver.index):
        raise ValueError('Baseline used receivers differ from cached travel-grid stations.')

    def record(item, drop, signature):
        source = item.fixed_source
        enu = _local_location_statistics(item)['fit']
        delta = enu-base_loc
        return dict(drop_station=drop, status='ok', rms_s=float(item.summary['rms_residual_s']),
            n_stations=len(item.summary['used_stations']), n_arrivals=int(item.summary['used_arrivals']),
            east_shift_km=float(delta[0]), north_shift_km=float(delta[1]),
            horizontal_shift_km=float(np.hypot(*delta[:2])),
            depth_shift_km=float(delta[2]), total_shift_km=float(np.linalg.norm(delta)),
            origin_shift_s=float(UTCDateTime(source['origin_time'])-base_origin),
            output_dir=str(item.output_dir), signature=signature, message='')

    rows = []
    for index, drop in enumerate(drops, 1):
        case = out/_identifier(drop)
        case.mkdir(parents=True,exist_ok=True)
        # The baseline arrival table is the *output* of an earlier NLLoc run.
        # Remove its fitted phase fields before a leave-one-out location: the
        # new .hyp provides fresh fitted_tt_s/residual_s/nll_weight/used values.
        # Otherwise, _save_location() merges duplicate `used` columns as
        # used_x/used_y and raises KeyError('used') after a successful NLLoc run.
        baseline_fit_fields = ('fitted_tt_s', 'residual_s', 'nll_weight',
                               'used', 'use_status')
        remaining = (used.loc[used.station_id.ne(drop)]
                     .drop(columns=list(baseline_fit_fields), errors='ignore')
                     .sort_values(['station_id', 'phase']).copy())
        key = _key(dict(event=original, grid=str(grid.root), model=_velocity_model_identity(grid.model_sfile),
                        baseline_output=str(baseline.output_dir), search=base['search_bounds_sw4_km'],
                        opts=asdict(opts), remaining=remaining.to_json(orient='records'),
                        station=drop, binary=_file_id(grid.binary_dir/'NLLoc')))
        cached = case/'case.json'
        item = None
        if reuse and cached.is_file():
            try:
                saved = json.loads(cached.read_text())
                if saved.get('signature') == key:
                    item = load_relocation(saved['output_dir'])
                    if (not (item.output_dir/'fixed_source.json').is_file()
                            or not _path(item.summary['nonlinloc_hyp']).is_file()):
                        item = None
            except (OSError, ValueError, KeyError, TypeError):
                item = None
        if item is None:
            counts = (len(remaining), remaining.station_id.nunique(), int(remaining.phase.eq('S').sum()))
            if counts[0] < opts.min_picks or counts[1] < opts.min_stations or counts[2] < opts.min_s_picks:
                rows.append(dict(drop_station=drop,status='skipped',rms_s=None,
                                 message=f'Too few picks/stations/S: {counts}',signature=key))
                print(f'Jackknife {index}/{len(drops)} | {drop}: skipped (minimum pick gate)',flush=True)
                continue
            try:
                # Never request Grid2Time: require valid pre-existing time fields.
                for row in remaining[['station_id','phase']].drop_duplicates().itertuples(index=False):
                    if not _valid_time_field(_time_prefix(grid.root,row.phase,row.station_id),
                                             grid.axes,receiver.loc[row.station_id]):
                        raise FileNotFoundError(f'Missing or inconsistent cached 3D time field: {row.phase} {row.station_id}')
                work = (grid.root/'jackknife_runs'/base['event_id']/drop
                        if _windows_host() else case/'native')
                with _grid_lock(case):
                    hyp = _run_location(work, base['event_id'], grid.root,grid.axes,grid.search_axes,
                                        remaining,grid.binary_dir/'NLLoc',opts,surface=surface)
                    parsed = _read_location(hyp)
                    if _windows_host():
                        destination = case/'native'/hyp.parent.name
                        destination.mkdir(parents=True,exist_ok=True)
                        for original_file in (hyp,hyp.with_suffix('.scat'),hyp.parent/'locate.in',
                                              hyp.parent/'locate.in.log'):
                            if original_file.is_file():
                                shutil.copy2(original_file,destination/original_file.name)
                        hyp = destination/hyp.name
                    item = _save_location(hyp.parent,original,grid,remaining,
                                          pd.DataFrame(columns=remaining.columns),parsed,hyp,opts,
                                          baseline.summary.get('pick_screen'))
                    _write_json(cached,dict(signature=key,output_dir=str(item.output_dir)))
            except Exception as exc:
                rows.append(dict(drop_station=drop,status='failed',rms_s=None,
                                 message=f'{type(exc).__name__}: {exc}',signature=key))
                print(f'Jackknife {index}/{len(drops)} | {drop}: FAILED ({type(exc).__name__}): {exc}',flush=True)
                if on_error == 'raise':
                    _write_json(out/'jackknife.json',dict(baseline_output_dir=str(baseline.output_dir),cases=rows))
                    raise
                continue
        rows.append(record(item,drop,key))
        print(f'Jackknife {index}/{len(drops)} | drop {drop} | RMS {item.summary["rms_residual_s"]:.3f} s',flush=True)
        _write_json(out/'jackknife.json',dict(baseline_output_dir=str(baseline.output_dir),cases=rows))
    _write_json(out/'jackknife.json',dict(baseline_output_dir=str(baseline.output_dir),cases=rows))
    # Keep a stable output schema even when every case was skipped/failed.
    # This makes the diagnostic table usable rather than hiding root causes
    # behind a pandas KeyError for absent shift columns.
    frame = pd.DataFrame(rows).reindex(columns=_JACKKNIFE_COLUMNS)
    frame.to_csv(out/'jackknife_cases.csv',index=False)
    return JackknifeResult(out,baseline,frame)


def plot_jackknife(jackknife: JackknifeResult, *, output_dir=None, formats=('png',)):
    """Compare each leave-one-station-out solution with the fixed baseline.

    Top panels: 95% 2D Gaussian marginal ellipses and relocated hypocentres
    in geographic east/north/depth (grey = omitted-station locations,
    orange = minimum *in-sample RMS*, dark = all stations). Bottom panels:
    changes relative to the baseline in horizontal distance and depth.
    All 2D ellipses remain conditional covariance approximations, not joint
    3D credible regions. The minimum-RMS solution is diagnostic only.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    baseline = jackknife.baseline
    loc = _local_location_statistics(baseline)
    good = jackknife.cases.loc[jackknife.cases.status.eq('ok')].copy()
    if good.empty:
        raise ValueError('No successful jackknife locations to plot.')
    best_row = jackknife.best_row
    best_station = best_row.drop_station if best_row is not None else None
    locations = []
    for row in good.itertuples():
        item = load_relocation(row.output_dir)
        locations.append((row.drop_station,_local_location_statistics(item)))
    panels = ((0,1),(0,2),(1,2))
    labels = ('East of input (km)','North of input (km)','Depth (km, positive down)')
    with plt.rc_context(_FIGURE_STYLE):
        fig = plt.figure(figsize=(12.5,8.3),layout='constrained')
        gs = fig.add_gridspec(2,6,height_ratios=(1.25,.75))
        for col,pair in enumerate(panels):
            ax = fig.add_subplot(gs[0,2*col:2*col+2]); i,j=pair
            for station,d in locations:
                color = '#c08730' if station == best_station else '#a1adb6'
                ax.plot(*_ellipse(d['mean'],d['covariance'],pair,.95).T,
                        color=color,lw=1.05,alpha=.82 if station==best_station else .32)
                ax.scatter(d['fit'][i],d['fit'][j],marker='o',s=16,
                           color=color,alpha=.9 if station==best_station else .4,zorder=3)
            ax.plot(*_ellipse(loc['mean'],loc['covariance'],pair,.95).T,color=_INK,lw=1.7)
            ax.scatter(loc['fit'][i],loc['fit'][j],marker='*',color=_RED,s=115,zorder=5)
            ax.set(xlabel=labels[i],ylabel=labels[j],
                   title=('Map view','East–depth','North–depth')[col],
                   aspect='equal' if j==1 else 'auto')
            if j==2:ax.invert_yaxis()
            if col==2:ax.set_ylabel('')
            ax.grid(alpha=.18)
        good = good.sort_values('horizontal_shift_km',ascending=False)
        x=np.arange(len(good))
        colours=['#c08730' if sid==best_station else '#9eacb7' for sid in good.drop_station]
        for ax,field,title in ((fig.add_subplot(gs[1,:3]),'horizontal_shift_km',
                                'Horizontal shift from baseline (km)'),
                               (fig.add_subplot(gs[1,3:]),'depth_shift_km',
                                'Depth change from baseline (km)')):
            ax.bar(x,good[field].to_numpy(float),color=colours,width=.75)
            ax.axhline(0,color=_INK,lw=.9)
            ax.set(xticks=x,xticklabels=good.drop_station, ylabel=title)
            ax.tick_params(axis='x',labelrotation=65,labelsize=7)
            ax.grid(axis='y',alpha=.18)
        handles=[Line2D([],[],marker='*',color=_RED,ls='',label='All-station baseline'),
                 Line2D([],[],color=_INK,label='Baseline 95% marginal'),
                 Line2D([],[],color='#a1adb6',label='Station omitted (95%)'),
                 Line2D([],[],color='#c08730',label=f'Minimum RMS: drop {best_station}')]
        fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=8)
        fig.suptitle(f"{baseline.summary['event_id']} | Leave-one-station-out location sensitivity",
                     fontsize=13,fontweight='bold')
        _save_figure(fig,output_dir or jackknife.output_dir,'jackknife_summary',formats)
    return fig
