# Auto CMT — 1-D CMT Inversion Guide

`auto_cmt/` runs [BayesISOLA](https://pypi.org/project/BayesISOLA/)'s automated 1-D centroid moment tensor (CMT) inversion for a single GeoNet event. It covers two situations with the same script:

- **Any event already in GeoNet's archive** — the default mode. Waveforms and station metadata are fetched straight from GeoNet's standard `GEONET` FDSN client.
- **A just-happened ("real-time") event** — pass `--real-time`. GeoNet's standard client is not updated in near real time, so this mode queries GeoNet's near-real-time service (`service-nrt.geonet.org.nz`) first, falling back to the standard client per station, before running the inversion against the downloaded files.

## 1. Prerequisites

- Python 3.10+ and the packages in `requirements.txt`, including `BayesISOLA==0.4.0` and numpy < 2.5 (see [#29](https://github.com/ucgmsim/cmt_solutions/issues/29)).
- An event CSV with a single row for the event, using the same columns as GeoNet's `earthquake_source_table.csv` (`evid`, `datetime`, `lat`, `lon`, `depth`, `mag`, and optionally `mag_type`).
- A 3-D NZ velocity model CSV, used to build the station/path-specific 1-D Axitra models. `auto_cmt/nz3dvm_2p3.csv` is bundled with the repository and used by default — pass `--nz-3dvm-path` to use a different copy.

## 2. Run the inversion for one event

From the repository root:

```bash
python auto_cmt/run_cmt.py <event_id> <event_csv_path> <output_dir>
```

For example:

```bash
python auto_cmt/run_cmt.py 2026p576643 earthquake_source_table.csv ./2026p576643/cmt_1d
```

For a just-happened event that may not have reached GeoNet's standard archive yet, add `--real-time`:

```bash
python auto_cmt/run_cmt.py 2026p576643 earthquake_source_table.csv ./2026p576643/cmt_1d --real-time
```

To use a velocity model other than the bundled `nz3dvm_2p3.csv`, pass `--nz-3dvm-path`:

```bash
python auto_cmt/run_cmt.py 2026p576643 earthquake_source_table.csv ./2026p576643/cmt_1d --nz-3dvm-path other_model.csv
```

To apply azimuthal station thinning (min 3 occupied 45-degree sectors, max 2 stations per sector, min 5 stations), drop specific stations, or invert for a deviatoric moment tensor:

```bash
python auto_cmt/run_cmt.py 2026p576643 earthquake_source_table.csv ./2026p576643/cmt_1d --azimuth-control
python auto_cmt/run_cmt.py 2026p576643 earthquake_source_table.csv ./2026p576643/cmt_1d --drop-stations NZ.TON8.10 --drop-stations HIZ --deviatoric
```

Run `python auto_cmt/run_cmt.py --help` for the full list of options (thread count, station search radius, etc.).

### Inversion settings

| Setting | Value |
|---|---|
| Frequency band | 0.04–0.08 Hz below ML 4.5, 0.02–0.06 Hz otherwise |
| Location / time uncertainty | 3.0 km / 3.0 s |
| Horizontal grid step | 1 km for M ≤ 5.0, otherwise 2 km |
| Depth search | min 3 km, 0.3–3.0 × catalogue depth, 1 km step |
| Adaptive grid | expansion/recentering on, no refinement |
| Station jackknife | on, min 4 stations |
| Uncertainty samples | 1000 |
| Processes (`--threads`) | 16 |

## 2a. Use from Python

The same steps are importable, so a caller (e.g. NZGMDB) can run several inversions for one event without importing BayesISOLA itself, and build the velocity grid only once:

```python
from auto_cmt.run_cmt import build_nz_velocity_grid, load_event_row, run_cmt_inversion

event_row = load_event_row("2026p576643", Path("earthquake_source_table.csv"))
nz_grid = build_nz_velocity_grid()

run_cmt_inversion(event_row, Path("cmt_1d/all_stations"), nz_grid)
run_cmt_inversion(event_row, Path("cmt_1d/azimuth"), nz_grid, azimuth_control=True)
run_cmt_inversion(
    event_row, Path("cmt_1d/drop_dev"), nz_grid, drop_stations=["NZ.TON8.10"], deviatoric=True
)
```

Each call writes the full BayesISOLA output plus `cmt_solution.csv` into its output directory and returns the `run_auto_cmt` result dict (`run["results"]` holds the centroid, summary and station-fit tables).

### Outputs

`run_cmt.py` creates `<output_dir>` and writes:

- `raw/`, `metadata/` — downloaded miniSEED/StationXML and station metadata (only written in `--real-time` mode, or by BayesISOLA itself otherwise).
- `input/`, `results/`, `figures/` — BayesISOLA's inversion inputs, curated result tables, and diagnostic plots.
- `cmt_solution.csv` — a flat one-row summary matching the GeoNet regional CMT catalogue column layout (`PublicID`, `Date`, `Latitude`, `Longitude`, `strike1/dip1/rake1`, `strike2/dip2/rake2`, `ML`, `Mw`, `Mo`, `CD`).


## 2b. Production: relocated jackknife baseline and automatic pruning (`run_v04.py`)

The settings of the v0.4.0 notebook (`auto_relocation_cmt_v040.ipynb`) are in `auto_cmt/run_v04.py`. One baseline runs with conventional and collective jackknife and reserve-station GFs, then `BayesISOLA.cmt_prune.auto_prune` tries at most two station-pruned trials and keeps the first one that is accepted (pruning is skipped above VR 0.70).

```bash
# 1. Relocate from the NZGMDB picks of the event
E=/scratch/SeismicNow/data/live_data/2026p889813
python -m auto_cmt.relocate_event 2026p889813 $E/flatfiles/earthquake_source_table.csv \
    $E/flatfiles/phase_arrival_table.csv $E/stationxml $E/waveforms/2026/2026p889813/mseed ./relocation
# 2. BayesISOLA 0.4 baseline + pruning from the relocated start
python -m auto_cmt.run_v04 2026p889813 $E/flatfiles/earthquake_source_table.csv ./cmt_1d \
    --relocated-event-csv relocation/relocated_event.csv
```

The NZGMDB real-time pipeline runs both steps with `python -m nzgmdb.scripts.run_auto_cmt run-cmt-pipeline <evid> <event_dir>/cmt_1d`. It is the only CMT method; the earlier three-run pipeline (`run_event.py`: all_stations, azimuth, drop_outliers_dev) was removed.

| Setting | Value |
| --- | --- |
| Depth search | relocated depth ± max(2 × 95% depth interval, 10 km); 0.3–3 × catalogue depth if the relocated depth is not used |
| Band | 0.04–0.08 Hz below M5, 0.02–0.05 Hz from M5 (catalogue magnitude) |
| Location / time uncertainty | 6 km / 4 s |
| Inversion | deviatoric, noise covariance with cross-covariance, azimuth control (2 sectors, 3 stations per sector) |
| Pruning | VR target 0.70, at least 4 retained stations and 5 valid leave-one-out solutions |

Outputs in the event CMT folder:

- `baseline/`: the baseline run. Its pruning trials are in `baseline/candidate_<id>/`.
- `cmt_selection.csv`: one row for the baseline and one per trial, with `selected` marking the solution used.
- `cmt_solution.csv`: the selected solution. The baseline is written first, as soon as it exists.
- `pruning_decision.csv`, `relocation_decision.csv` and `relocation/relocated_event.csv`.

## 2b-i. The NonLinLoc relocation

GeoNet's automatic locations (LOCSAT, iasp91, often a fixed 12 km depth) can be tens of km off, especially offshore. A separate relocation step (PhaseNet picks + NonLinLoc with 3-D travel times from the NZCVM velocity model) writes `relocated_event.csv`, and both `run_v04.py` (above) and the single-run `run_cmt.py` can start from it:

```bash
python -m auto_cmt.run_cmt 2026p576643 earthquake_source_table.csv ./cmt_1d --relocated-event-csv relocated_event.csv
```

`auto_cmt/relocate_event.py` makes this CSV in the same environment as the CMT. It reads NZGMDB's own PhaseNet picks (`flatfiles/phase_arrival_table.csv`), StationXML and miniSEED, so PhaseNet is not run a second time and no TensorFlow is needed. Only the NonLinLoc binaries and the 3-D SFile are needed (see 2d). Like the notebook, it uses ground-level broadband stations only (HH/BH, sensor depth 0 m, one record per station) within 1.8 × `get_max_radius(magnitude)` of the epicentre (173 km at M ≤ 3.5, 390 km at M5, 988 km at M6.65); `skipped_records.csv` lists the records left out and why. `auto_cmt/relocation.py` decides what to use:

| Part | Used when | Otherwise |
| --- | --- | --- |
| Epicentre and origin time | status `located`, at least 4 stations, 95% horizontal ellipse ≤ 60 km | catalogue |
| Depth | epicentre used, 95% depth interval ≤ ±10 km, depth ≥ 3 km, interval does not reach above the surface | catalogue |

A missing file or a `failed` status (e.g. NLLoc rejected the solution) keeps the catalogue hypocentre. `--relocation-depth-mode centre` (default) keeps the production depth search (0.3–3 × depth) around the relocated depth; `narrow` searches only the relocated 95% depth interval. `run_v04.py` always uses the `centre` mode. Each run writes `relocation_decision.csv` with what was used and why.

## 2c. Timing and profiling

Every `run_cmt_inversion` call writes `results/timings.csv`, even if the inversion fails. It has one row per BayesISOLA stage, with `calls`, `inclusive_s`, `exclusive_s` (inclusive minus nested stages) and `percent` of the total. It also has an `other` row for untimed code and a `total` row.

The stages are timed by temporarily wrapping BayesISOLA functions (`auto_cmt/timing.py`, `BAYESISOLA_STAGES`), so BayesISOLA itself is not modified. The stages are download, station selection, waveform loading, mouse detection, station velocity models, data processing, filtering, Green's functions, time-shifted data, adaptive grid reruns, covariance, MT inversion, jackknife, results/uncertainty, writing tables, plots and the HTML report. If a BayesISOLA upgrade renames one of these functions, that stage is skipped with a warning and the run continues.

Pass `--profile` (or `profile=True`) to also write a cProfile dump to `results/profile.prof`, which you can view with `snakeviz results/profile.prof`.

## 2d. Environment on Hypocentre

One conda env, `seismicnow_reloc_cmt`, holds NZGMDB (main), cmt_solutions and BayesISOLA 0.4.0. NonLinLoc and the SFile are already on Hypocentre (`/scratch/joel_tmp/reloc/SETUP_NOTES.md`):

| Item | Path |
| --- | --- |
| NonLinLoc `Grid2Time`, `NLLoc` | `/scratch/joel_tmp/reloc/NonLinLoc/src/bin` (default `--nll-bin`) |
| SFile (NZCVM, EPSG:2193, 1 km, 300 km deep) | `/scratch/joel_tmp/reloc/vm/nz_gmdb_1km_300km_ep_q.sfile` (default `--model-sfile`) |

```bash
conda create -n seismicnow_reloc_cmt python=3.12 pip
conda activate seismicnow_reloc_cmt
grep -v "^cmt-solutions" nzgmdb/requirements.txt > reqs.txt && pip install -r reqs.txt
pip install -e ./cmt_solutions
pip install --no-deps -e ./nzgmdb
# BayesISOLA 0.4.0 needs numpy < 2.5: numpy 2.5 np.linalg.eig always returns complex
# values, which breaks BayesISOLA.MT_comps.decompose (arctan2 TypeError)
pip install "numpy<2.5"
```

## 3. Notes

- `run_auto_cmt` and `get_mseed_stationxml` are BayesISOLA functions; see the [BayesISOLA documentation](https://geo.mff.cuni.cz/~vackar/BayesISOLA/) for details on the inversion itself.
- The station search annulus, frequency band, and grid-search step size are tuned for New Zealand shallow-to-moderate crustal events. Pass `--min-radius-km`/`--max-radius-km` to override the default search radius if a run finds too few or too many stations.
