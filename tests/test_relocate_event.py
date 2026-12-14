"""Tests for building NonLinLoc relocation picks from NZGMDB's phase arrival table."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy import Trace, UTCDateTime
from obspy.core.inventory import Channel, Inventory, Network, Site, Station

from auto_cmt.relocate_event import (
    event_dict,
    find_stationxml,
    load_nzgmdb_picks,
    relocation_radius_km,
)

ORIGIN = UTCDateTime("2026-11-26T05:32:27.7Z")
EVENT_ROW = pd.Series(
    {
        "evid": "2026p889813",
        "datetime": str(ORIGIN),
        "lat": -39.0,
        "lon": 174.9,
        "depth": 230.0,
        "mag": 3.7,
    }
)


def write_station(
    xml_dir: Path, station: str, name: str, channels: list[tuple], depth: float = 0.0
):
    """Write a StationXML with (location, channel) pairs at one site."""
    inv_channels = [
        Channel(
            code=code,
            location_code=loc,
            latitude=-39.5,
            longitude=175.5,
            elevation=500.0,
            depth=depth,
            sample_rate=100.0,
            start_date=UTCDateTime(2020, 1, 1),
        )
        for loc, code in channels
    ]
    sta = Station(
        station, -39.5, 175.5, 500.0, channels=inv_channels, site=Site(name=station)
    )
    Inventory(networks=[Network("NZ", stations=[sta])], source="test").write(
        str(xml_dir / name), format="STATIONXML"
    )


def write_mseed(mseed_dir: Path, record_id: str):
    """Write a 60 s three component record."""
    station, prefix, loc = record_id.split("_")[1:]
    for comp in "ZNE":
        Trace(
            np.zeros(6000, dtype=np.float32),
            header={
                "network": "NZ",
                "station": station,
                "location": loc,
                "channel": f"{prefix}{comp}",
                "sampling_rate": 100.0,
                "starttime": ORIGIN,
            },
        ).write(str(mseed_dir / f"{record_id}_{comp}.tmp"), format="MSEED")
    traces = sorted(mseed_dir.glob(f"{record_id}_*.tmp"))
    (mseed_dir / f"{record_id}.mseed").write_bytes(
        b"".join(path.read_bytes() for path in traces)
    )
    for path in traces:
        path.unlink()


@pytest.fixture
def nzgmdb_event(tmp_path: Path):
    """NZGMDB style phase table, StationXML and miniSEED for three stations."""
    xml_dir = tmp_path / "stationxml"
    mseed_dir = tmp_path / "mseed"
    xml_dir.mkdir()
    mseed_dir.mkdir()
    # AAA has a strong motion and a broadband record, BBB uses the STA.xml naming
    write_station(xml_dir, "AAA", "NZ.AAA.xml", [("10", "HHZ"), ("20", "HNZ")])
    write_station(xml_dir, "BBB", "BBB.xml", [("10", "HHZ")])
    # CCC is a borehole sensor, not used for the relocation
    write_station(xml_dir, "CCC", "NZ.CCC.xml", [("10", "HHZ")], depth=50.0)
    rows = []
    for record_id, p_prob, s_prob in [
        ("2026p889813_AAA_HN_20", 0.9, 0.9),
        ("2026p889813_AAA_HH_10", 0.95, 0.1),
        ("2026p889813_BBB_HH_10", 0.8, 0.5),
        ("2026p889813_CCC_HH_10", 0.9, 0.9),
    ]:
        write_mseed(mseed_dir, record_id)
        rows.append(
            {
                "record_id": record_id,
                "p_wave_ix": 3000,
                "p_wave_datetime": str(ORIGIN + 30),
                "p_wave_prob": p_prob,
                "s_wave_ix": 5000,
                "s_wave_datetime": str(ORIGIN + 50),
                "s_wave_prob": s_prob,
            }
        )
    phase_ffp = tmp_path / "phase_arrival_table.csv"
    pd.DataFrame(rows).to_csv(phase_ffp, index=False)
    return phase_ffp, xml_dir, mseed_dir


def test_find_stationxml(nzgmdb_event: tuple):
    """NET.STA.xml (NZGMDB main) and STA.xml (older events) are both found."""
    _, xml_dir, _ = nzgmdb_event
    assert find_stationxml(xml_dir, "AAA").name == "NZ.AAA.xml"
    assert find_stationxml(xml_dir, "BBB").name == "BBB.xml"


def test_load_nzgmdb_picks(nzgmdb_event: tuple):
    """Ground-level broadband records only, and picks below the score cut dropped."""
    phase_ffp, xml_dir, mseed_dir = nzgmdb_event
    phase_result, skipped_df = load_nzgmdb_picks(
        event_dict(EVENT_ROW), phase_ffp, xml_dir, mseed_dir
    )

    stations = phase_result.stations.set_index("station_id")
    assert sorted(stations.index) == ["NZ.AAA.10", "NZ.BBB.10"]
    assert stations.loc["NZ.AAA.10", "channel_prefix"] == "HH"
    assert stations.loc["NZ.AAA.10", "station_elevation_m"] == 500.0
    assert dict(zip(skipped_df["record_id"], skipped_df["reason"])) == {
        "2026p889813_AAA_HN_20": "channel HN not used",
        "2026p889813_CCC_HH_10": "sensor 50 m below ground",
    }

    picks = phase_result.picks
    # AAA's S score (0.1) is below the 0.2 cut
    assert sorted(zip(picks.station_id, picks.phase)) == [
        ("NZ.AAA.10", "P"),
        ("NZ.BBB.10", "P"),
        ("NZ.BBB.10", "S"),
    ]
    assert picks["time_from_reference_s"].iloc[0] == pytest.approx(30.0)


def test_relocation_radius(nzgmdb_event: tuple):
    """The notebook's magnitude based radius, and stations beyond it are skipped."""
    assert relocation_radius_km(6.65) == pytest.approx(988, abs=1)
    assert relocation_radius_km(5.0) == pytest.approx(390, abs=1)
    # Below the tabulated range the M3.5 radius is used
    assert relocation_radius_km(2.8) == relocation_radius_km(3.5)

    phase_ffp, xml_dir, mseed_dir = nzgmdb_event
    with pytest.raises(ValueError, match="No usable NZGMDB records"):
        load_nzgmdb_picks(
            event_dict(EVENT_ROW), phase_ffp, xml_dir, mseed_dir, max_radius_km=10.0
        )


def test_unscored_pick_dropped(nzgmdb_event: tuple):
    """A pick with a time but no PhaseNet score is not used."""
    phase_ffp, xml_dir, mseed_dir = nzgmdb_event
    phase_df = pd.read_csv(phase_ffp)
    phase_df.loc[phase_df["record_id"] == "2026p889813_BBB_HH_10", "s_wave_prob"] = (
        np.nan
    )
    phase_df.to_csv(phase_ffp, index=False)

    phase_result, _ = load_nzgmdb_picks(
        event_dict(EVENT_ROW), phase_ffp, xml_dir, mseed_dir
    )
    picks = phase_result.picks
    assert ("NZ.BBB.10", "S") not in set(zip(picks.station_id, picks.phase))
