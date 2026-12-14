# Auto relocation — 3-D NonLinLoc relocation from PhaseNet picks

GeoNet's automatic locations (LOCSAT with the 1-D iasp91 model, often at a fixed 12 km depth) can be tens of km off, especially offshore and for deep events. `auto_cmt/relocate_event.py` relocates an event from PhaseNet P and S picks with [NonLinLoc](http://alomax.free.fr/nlloc/) in the 3-D New Zealand velocity model, and writes `relocated_event.csv`. The CMT ([Auto CMT](Auto%20CMT.md), `run_event.py`) then starts from the relocated hypocentre and searches depth around it.

## 1. Method

1. **Picks.** The relocation reads picks that PhaseNet has already made; it does not run PhaseNet itself. It uses ground-level broadband records only (HH, then BH, sensor depth 0 m, one record per station), and picks with a PhaseNet score of at least 0.30 (P) and 0.20 (S). `skipped_records.csv` lists every record left out and why.
2. **Screening.** Each pick is compared with an iasp91 (1-D, TauP) prediction from the catalogue hypocentre. Picks off by more than 5 s (P) or 8 s (S) are rejected. This is the only 1-D step.
3. **3-D travel times.** The velocity model is sampled from the NZCVM SFile on a 1 km grid around the event and stations (20 km padding, at least 250 km deep and 60 km below the event). NonLinLoc's `Grid2Time` computes a 3-D P and S travel-time grid for each station (`GTMODE GRID3D`). The grids are cached per event in `relocation/grids/`.
4. **Location.** `NLLoc` searches ±50 km around the catalogue epicentre with the EDT_OT_WT misfit (origin-time weighted equal differential time), so it is robust to outlier picks. It needs at least 5 picks, 2 of them S, from at least 4 stations. Pick uncertainty is 0.4 s, plus 0.25 s for the model.
5. **Guards.** `auto_cmt/relocation.py` decides what the CMT uses:

| Part | Used when | Otherwise |
| --- | --- | --- |
| Epicentre and origin time | status `located`, at least 4 stations, 95% horizontal ellipse ≤ 60 km | catalogue |
| Depth | epicentre used, 95% depth interval ≤ ±10 km, depth ≥ 3 km, interval does not reach above the surface | catalogue |

A failed relocation never stops the CMT: it writes a `failed` row and the catalogue hypocentre is kept. Each CMT run writes `relocation_decision.csv` with what was used and why.

## 2. Running it

```bash
python -m auto_cmt.relocate_event <evid> <event_csv> <phase_arrival_table.csv> <stationxml_dir> <mseed_dir> ./relocation \
    --model-sfile <nz_gmdb_1km_300km_ep_q.sfile> [--nll-bin <NonLinLoc bin folder>]
```

- `event_csv`: one row per event with `evid, datetime, lat, lon, depth, mag` (the NZGMDB `earthquake_source_table.csv` works).
- `phase_arrival_table.csv`: one row per record with `record_id` (`<evid>_<station>_<channel prefix>_<location>`, e.g. `2026p889813_NTVZ_HH_10`), `p_wave_datetime`, `p_wave_prob`, `p_wave_ix`, `s_wave_datetime`, `s_wave_prob`, `s_wave_ix`.
- `stationxml_dir`: one `NET.STA.xml` or `STA.xml` per station. `mseed_dir`: one `<record_id>.mseed` per record (used for the record time window).
- `--nll-bin` defaults to finding `Grid2Time` and `NLLoc` on `PATH`.

In NZGMDB the real-time CMT runs this for you (`run_auto_cmt run-cmt-pipeline`), reading the SFile and NonLinLoc paths from `nzgmdb/config/machine_config.yaml` (`relocation_sfile`, `nll_bin`).

Outputs in the output folder: `relocated_event.csv` (location, 95% ellipse and depth interval, RMS, azimuth gap, station and arrival counts), `stations.csv`, `pick_candidates_nzgmdb.csv`, `skipped_records.csv`, `picks/` (screened picks), `network/` (NonLinLoc run) and `figures/` (location and residual plots).

### Getting picks without the NZGMDB pipeline

The phase arrival table is what NZGMDB's phase arrival step writes. To pick a few events yourself, install NZGMDB and use its PhaseNet port, which runs in NumPy with the weights included in the package (no TensorFlow):

```bash
pip install git+https://github.com/ucgmsim/nzgmdb.git
python -m nzgmdb.scripts.run_nzgmdb estimate-p-wave <mseed files> --help
```

Its picks have the columns above. By default the P pick is the PhaseNet peak nearest the theoretical (iasp91) P time from the catalogue origin.

## 3. Environment

| Need | Notes |
| --- | --- |
| Python 3.12 env | `pip install -r requirements.txt` (cmt_solutions), with numpy < 2.5 for BayesISOLA ([#29](https://github.com/ucgmsim/cmt_solutions/issues/29)) |
| NonLinLoc | `Grid2Time` and `NLLoc` built from source (below) |
| NZCVM SFile | 3-D velocity model in EPSG:2193, 1 km spacing, 300 km deep (below) |
| Scratch space | Travel-time grids: about 3 GB for a typical event, up to tens of GB for large events with many stations. Deleted by the NZGMDB cleanup. |

### Build NonLinLoc

```bash
git clone https://github.com/alomax/NonLinLoc.git
cd NonLinLoc
# GCC 15 needs the gnu17 C standard
cmake -S src -B build -DCMAKE_C_FLAGS="-std=gnu17"
cmake --build build -j 8
# Grid2Time and NLLoc are written to src/bin; add that folder to PATH or pass --nll-bin
```

### Make the SFile

The SFile is generated once with the [NZCVM](https://github.com/ucgmsim/velocity_modelling) (`nzcvm` 2026.11.5, which needs `zfpy==1.0.1`; `1.0.1.post0` crashes numcodecs) covering New Zealand at 1 km spacing to 300 km depth in EPSG:2193, with Qp/Qs. It is about 20 GB and took 6 minutes on 32 threads with a 36.5 GB memory peak.

### On Hypocentre

The SFile and NonLinLoc are in `/scratch/SeismicNow/code/obs/reloc/`, and NZGMDB's `machine_config.yaml` points `hypocentre` at them. The real-time pipeline runs in the `nzgmdb_main` conda env.

## 4. Code

- `auto_cmt/relocate_event.py`: reads the picks, StationXML and miniSEED, runs the screening and NonLinLoc, writes `relocated_event.csv`.
- `auto_cmt/relocation.py`: the guards that decide which parts of the relocation the CMT uses.
- `auto_cmt/nonlinloc/`: the screening, travel-time grids, NLLoc run and plots (`nonlinloc_relocation.py`), and the SFile and velocity model readers (`sfile_reader.py`, `nonlinloc_vm.py`). Vendored from the nnl_reloc_auto_cmt workflow and trimmed to what the relocation uses.
