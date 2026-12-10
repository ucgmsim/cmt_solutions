"""A small, reusable front end for PhaseNet + NonLinLoc earthquake relocation.

The notebook needs one import. This module delegates scientific calculations to
``nonlinloc_relocation.py`` and ``sfile_reader.py`` in the same installation;
no MTtime, BayesISOLA, notebook-specific paths or hand-written control files are
required for the ordinary workflow.

Quick start
-----------
>>> from auto_relocation import auto_relocate
>>> # job = auto_relocate(event, model_sfile, output_dir, ...)
>>> # job.result.fixed_source     # lat, lon, depth, UTC origin

The *Python* interface is portable. NonLinLoc executables, a PhaseNet checkout
and its checkpoint, and their third-party dependencies still must be installed
on the machine. Windows Python runs PhaseNet natively and uses WSL2 for NonLinLoc; Linux
Python executes NonLinLoc directly. Large native grids are cached on WSL ext4.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

# Standalone magnitude-dependent acquisition radius (no MTtime import).
_MAGNITUDES = np.array([
    3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4,
    4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4,
    5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4,
    6.5, 6.6, 6.7, 6.8, 6.9, 7.0, 7.1, 7.2, 7.3, 7.4,
    7.5, 7.6, 7.7, 7.8, 7.9, 8.0,
], dtype=float)
_MAX_RADII = np.array([
    96.001584, 95.9631833664, 98.0, 102.0, 108.026902688,
    114.868566765, 123.445238634, 128.689599653, 134.586833832,
    145.681117253, 157.689926419, 170.688647664, 188.45405921,
    192.223140394, 203.988734372, 216.474476825, 233.196675756,
    248.661128941, 258.190038239, 268.728407146, 280.032818545,
    297.173067302, 315.362436406, 334.665140413, 361.817781899,
    384.425050255, 407.954938731, 439.468601405, 468.049881681,
    497.294793922, 517.385503596, 538.287877942, 560.03470821,
    589.576829967, 615.854723363, 643.04652117, 669.293317953,
    696.332767998, 724.464611825, 753.732982143, 793.492788462,
    845.098386021, 897.18404165, 949.816128972, 994.534662958,
    1055.40814061,
], dtype=float)


def get_max_radius(magnitude, scale_factor=1.66):
    """Estimate the outer epicentral station radius in kilometres.

    The unscaled radius is linearly interpolated against the tabulated
    magnitude-radius relation and multiplied by ``scale_factor``. The
    tabulation is an acquisition policy, not a physical scaling law.

    Parameters
    ----------
    magnitude : float or array-like
        Earthquake magnitude. Values must lie within 3.5 to 8.0.
    scale_factor : float, default 1.66
        Positive finite multiplier; ignored by acquisition when an explicit
        ``max_radius_km`` has been supplied.

    Returns
    -------
    float or numpy.ndarray
        Scaled radius in km, scalar for scalar magnitude, NumPy array otherwise.

    Raises
    ------
    ValueError
        For non-finite values, out-of-range magnitudes or an invalid scale.
    """
    magnitude = np.asarray(magnitude, dtype=float)
    scale_factor = float(scale_factor)
    if not np.all(np.isfinite(magnitude)):
        raise ValueError("magnitude must contain only finite values.")
    if not np.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError("scale_factor must be a positive finite value.")
    mag_min, mag_max = _MAGNITUDES[0], _MAGNITUDES[-1]
    if np.any((magnitude < mag_min) | (magnitude > mag_max)):
        raise ValueError(f"magnitude must lie within [{mag_min:.1f}, {mag_max:.1f}].")
    radius = np.interp(magnitude, _MAGNITUDES, _MAX_RADII)
    scaled_radius = radius * scale_factor
    return float(scaled_radius) if magnitude.ndim == 0 else scaled_radius


import inspect
import os
import shutil

__all__ = ["AutoRelocator", "auto_relocate", "plot_station_coverage", "get_max_radius"]


_DEFAULT_ACQUISITION = {
    "client": "GEONET",
    "min_radius_km": 0.,
    "max_radius_km": None,
    "radius_scale_factor": 1.66,
    "before_p_s": 30.,
    "after_s_s": 300.,
    "channels": ("HH?", "BH?"),
    "channel_priority": ("HH", "BH"),
    "ground_level": True,
    "download": True,
}
_DEFAULT_SCREEN = {"max_residual_s": 5., "gate_action": "reject"}
_DEFAULT_GRID = {
    "grid_spacing_km": 1.,
    "grid_padding_km": 20.,
    "grid_bottom_km": 120.,
    "search_half_width_km": 35.,
    "search_depth_km": None,
}


def _path(value: str | os.PathLike[str]) -> Path:
    """Resolve a user-supplied local file/directory path."""
    return Path(value).expanduser().resolve()


def _core():
    """Load the scientific engine only when a relocation stage is run."""
    from . import nonlinloc_relocation as nll
    return nll


def _merge(defaults: Mapping, overrides: Mapping | None, name: str) -> dict:
    """Merge named configuration overrides onto independent defaults."""
    if overrides is None:
        return dict(defaults)
    if not isinstance(overrides, Mapping):
        raise TypeError(f"{name} must be a dictionary or other mapping.")
    return dict(defaults, **overrides)


def _kwcheck(function, options: Mapping, *, reserved=()):
    """Catch typoed configuration keys before any network or native work."""
    parameters = inspect.signature(function).parameters
    unknown = set(options) - set(parameters)
    forbidden = set(options) & set(reserved)
    if unknown or forbidden:
        raise TypeError(f"Invalid {function.__name__} option(s): {sorted(unknown | forbidden)}")


def _first_existing(candidates: list[Path]) -> Path | None:
    """Return the first candidate that points to a regular file, or None."""
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _station_selectors(value, name):
    """Normalize a list of string station selectors or (NET, STA, LOC) tuples."""
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    try:
        items = tuple(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a station code or a sequence of station codes.") from exc
    selectors = []
    for entry in items:
        if isinstance(entry, (tuple, list)) and len(entry) == 3:
            entry = ".".join(str(x) for x in entry)
        if not isinstance(entry, str) or not entry.strip():
            raise TypeError(f"{name} entries must be station identifiers or (NET, STA, LOC) tuples.")
        selectors.append(entry.strip())
    return tuple(selectors)


def resolve_station_drops(station_ids, drop_stations=()):
    """Resolve manual drops against acquired station IDs (NET.STA.LOC).

    A selector can be ``STA``, ``NET.STA``, ``NET.STA.LOC`` or a 3-tuple.
    Abbreviations must resolve to exactly one acquired sensor; ambiguous ones
    raise ValueError. Unmatched selectors are harmless (e.g. for multi-event
    runs where a station is outside the search radius).

    Returns
    -------
    tuple[str, ...]
        Sorted exact station IDs to exclude from PhaseNet and NonLinLoc.
    """
    available = tuple(str(sid) for sid in station_ids)
    if len(available) != len(set(available)):
        raise ValueError("The acquired station table contains duplicate station IDs.")
    dropped = set()
    for spec in _station_selectors(drop_stations, "drop_stations"):
        parts = spec.split(".")
        if len(parts) == 3:
            matches = [sid for sid in available if sid == spec]
        elif len(parts) == 2:
            matches = [sid for sid in available if sid.split(".")[:2] == parts]
        elif len(parts) == 1:
            matches = [sid for sid in available if sid.split(".")[1:2] == parts]
        else:
            raise ValueError(f"Invalid station selector {spec!r}; use STA, NET.STA or NET.STA.LOC.")
        if len(matches) > 1:
            raise ValueError(f"drop_stations selector {spec!r} is ambiguous: {sorted(matches)}; use NET.STA.LOC.")
        dropped.update(matches)
    return tuple(sorted(dropped))


def _resolve_phasenet(repo, checkpoint) -> tuple[Path, Path]:
    """Find the PhaseNet checkout and checkpoint on Windows or Linux."""
    candidate = repo or os.environ.get("PHASENET_REPO")
    if candidate is None:
        candidates = [Path.home()/"dev/PhaseNet-relocation", Path.home()/"dev/PhaseNet"]
        candidate = next((p for p in candidates if (p/"phasenet/predict.py").is_file()), candidates[0])
    repo = _path(candidate)
    checkpoint = _path(checkpoint or os.environ.get("PHASENET_CHECKPOINT") or repo/"model/190703-214543")
    if not (repo/"phasenet/predict.py").is_file():
        raise FileNotFoundError(f"PhaseNet predict.py not found: {repo/'phasenet/predict.py'}. "
                                "Set phasenet_repo= or PHASENET_REPO.")
    if not (checkpoint/"checkpoint").is_file():
        raise FileNotFoundError(f"PhaseNet checkpoint metadata missing: {checkpoint/'checkpoint'}. "
                                "Set phasenet_checkpoint= or PHASENET_CHECKPOINT.")
    return repo, checkpoint


def _resolve_nll_bin(directory):
    """Use WSL discovery on Windows; preserve native Linux lookup elsewhere.

    On Windows, the scientific core resolves ``None`` to the actual NonLinLoc
    installation under the active WSL home. Do not look for Linux executables
    in the Windows ``PATH`` or guess a Windows user-home mirror.
    """
    import sys
    if sys.platform == "win32":
        return directory
    candidate = directory or os.environ.get("NONLINLOC_BIN") or os.environ.get("NLL_BIN")
    if candidate is not None:
        return _path(candidate)
    grid = shutil.which("Grid2Time")
    loc = shutil.which("NLLoc")
    if grid and loc and Path(grid).resolve().parent == Path(loc).resolve().parent:
        return Path(grid).resolve().parent
    candidates = [
        Path.home()/"dev/NonLinLoc/src/bin",
        Path.home()/"dev/NonLinLoc/build/bin",
        Path.home()/"dev/NonLinLoc/build",
    ]
    return next((p for p in candidates if (p/"Grid2Time").is_file() and (p/"NLLoc").is_file()), candidates[0])


def _publish(fig, *, show: bool):
    """Display from a notebook if requested, and always release pyplot state."""
    if show:
        try:
            from IPython.display import display
            display(fig)
        except ImportError:
            pass
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_station_coverage(
    event: Mapping, stations, model_sfile: str | os.PathLike,
    *, model_crs: str = "EPSG:2193", include_station_ids=None, drop_stations=(),
    depth_km: float = 0., field: str = "vs", spacing_km: float | None = None,
    output_dir=None, formats=("png",),
):
    """Plot acquired stations over a native SW4 physical-depth material slice.

    Parameters
    ----------
    event : mapping
        Event ``event_id``, ``event_lat`` and ``event_lon`` are used for this plot.
    stations : pandas.DataFrame
        Acquired sensor table with ``station_id``, ``station_lat``, ``station_lon``.
        All acquired receivers are displayed, including manually dropped ones.
    model_sfile : path
        Valid native HDF5 SW4 SFile, whose horizontal CRS is ``model_crs``.
    model_crs : str, default 'EPSG:2193'
        Projected CRS in metres used to construct the model.
    include_station_ids : iterable[str] or None
        Exact station IDs to include. None selects every acquired receiver.
    drop_stations : iterable[str]
        Station selectors (NET.STA.LOC, NET.STA or unambiguous STA) that
        remain visible but are distinguished as excluded from relocation.
    depth_km : float, default 0
        Constant absolute physical depth below the model datum, positive down,
        NOT depth below the local terrain surface. Above-ground pixels are NaN.
    field : {'vp', 'vs'}, default 'vs'
        Velocity component; displayed in km/s.
    spacing_km : float or None, default None
        None selects the finest native horizontal grid spacing in the SFile
        (500 m for the NZCVM model). A positive spacing must be an integer
        multiple of the finest spacing; e.g. 1.0 requests 1 km nodes.
        This is independent of ``grid['grid_spacing_km']`` for NonLinLoc.
    output_dir : path or None
        Directory for ``station_coverage_z<depth>_<field>`` files.
    formats : iterable[str], default ('png',)
        Figure formats. Does not generate PDFs unless explicitly requested.

    Returns
    -------
    matplotlib.figure.Figure
        Figure including event, selected and dropped stations. The caller
        controls display and pyplot cleanup.

    Notes
    -----
    The background comes from an HDF5 hyperslab-based *physical-z slice*;
    it is not a resampled 65-point approximation or a topsoil/surface map.
    Missing material above topography remains masked rather than extrapolated.
    Native SW4 slices are displayed with y horizontal and x vertical to
    preserve geographic handedness; CSV models use projected east/north.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .nonlinloc_relocation import _open_velocity_model
    from .nonlinloc_vm import VelocityModel3D

    if field not in {"vp", "vs"}:
        raise ValueError("field must be 'vp' or 'vs'.")
    required = {"station_id", "station_lat", "station_lon"}
    if not required <= set(stations):
        raise ValueError(f"Missing station columns: {sorted(required-set(stations))}.")
    if stations.empty:
        raise ValueError("No acquired stations to plot.")
    drops = resolve_station_drops(stations.station_id, drop_stations)
    chosen = set(stations.station_id) if include_station_ids is None else set(include_station_ids)
    chosen.difference_update(drops)
    chosen = stations.station_id.isin(chosen).to_numpy()

    with _open_velocity_model(model_sfile, crs=model_crs) as model:
        custom = isinstance(model, VelocityModel3D)
        ex, ey = model.lonlat_to_grid(float(event["event_lon"]), float(event["event_lat"]))
        sx, sy = model.lonlat_to_grid(stations.station_lon.to_numpy(dtype=float),
                                      stations.station_lat.to_numpy(dtype=float))
        xkm = np.r_[ex, sx]/1000.
        ykm = np.r_[ey, sy]/1000.
        if not np.isfinite(np.r_[xkm, ykm]).all():
            raise ValueError("Non-finite event or station coordinates.")
        padding = max(8., .085*max(np.ptp(xkm), np.ptp(ykm), 1.))
        edge = np.asarray(model.extent_xy_m, dtype=float)/1000.
        lo = np.maximum(0., [xkm.min()-padding, ykm.min()-padding])
        hi = np.minimum(edge, [xkm.max()+padding, ykm.max()+padding])
        if np.any(hi-lo < 1.):
            raise ValueError("Event/station footprint does not overlap the velocity model.")
        native = model.horizontal_slice(
            field, depth_m=float(depth_km)*1000.,
            bounds_xy_m=(lo[0]*1000., hi[0]*1000., lo[1]*1000., hi[1]*1000.),
            spacing_m=None if spacing_km is None else float(spacing_km)*1000.)
        x, y = native["x_m"]/1000., native["y_m"]/1000.
        speed = native["values"]/1000.
        pixel = native["spacing_m"]/1000.
        true_north = float(model.true_azimuth(float(ex), float(ey)))

    # SW4 x/y is north/east-like, unlike projected east/north. Swap both
    # display axes (and every associated coordinate), not the model itself.
    a = np.deg2rad(true_north)
    north_direction = np.array([np.cos(a), -np.sin(a)])
    if not custom:
        x, y = y, x
        speed = speed.T
        ex, ey = ey, ex
        sx, sy = sy, sx
        lo, hi = lo[::-1], hi[::-1]
        north_direction = north_direction[::-1]

    valid = np.isfinite(speed)
    with plt.rc_context({"font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold"}):
        fig, ax = plt.subplots(figsize=(8.9, 7.0), layout="constrained")
        if valid.any():
            vmin, vmax = np.quantile(speed[valid], [.03, .97])
            if vmax <= vmin:
                vmin, vmax = float(vmin)-.1, float(vmax)+.1
            palette = plt.get_cmap("viridis").copy()
            palette.set_bad(color="#e8ebef")
            mesh = ax.imshow(np.ma.masked_invalid(speed.T), origin="lower",
                             extent=(x[0]-pixel/2., x[-1]+pixel/2.,
                                     y[0]-pixel/2., y[-1]+pixel/2.),
                             interpolation="nearest", aspect="equal", cmap=palette,
                             vmin=vmin, vmax=vmax)
            fig.colorbar(mesh, ax=ax, label=f"V{field[1:]} at {depth_km:g} km (km/s)",
                         shrink=.84, pad=.015)
        else:
            ax.set_facecolor("#e8ebef")
        ax.scatter(sx[~chosen]/1000., sy[~chosen]/1000., s=26, marker="^",
                   facecolor="#b4b8bb", edgecolor="#464f59", lw=.45, zorder=3)
        ax.scatter(sx[chosen]/1000., sy[chosen]/1000., s=40, marker="^",
                   facecolor="white", edgecolor="#1f3541", lw=.8, zorder=4)
        ax.scatter(ex/1000., ey/1000., marker="*", s=165,
                   facecolor="#e38a22", edgecolor="black", lw=.65, zorder=5)
        if len(stations) <= 45:
            for row, xloc, yloc in zip(stations.itertuples(), sx/1000., sy/1000.):
                ax.annotate(row.station_id, (xloc, yloc), xytext=(4, 3),
                            textcoords="offset points", fontsize=6.8,
                            color="#16232b", zorder=6)
        vector = .085*min(hi-lo)*north_direction
        anchor = np.array([lo[0]+.13*(hi[0]-lo[0]), hi[1]-.15*(hi[1]-lo[1])])
        ax.annotate("", xy=anchor+vector, xytext=anchor,
                    arrowprops=dict(arrowstyle="-|>", color="#17232b", lw=1.8))
        ax.text(*(anchor+vector*1.2), "N", fontsize=9, fontweight="bold", ha="center")
        xy_labels = ("Projected east (km)", "Projected north (km)") if custom else ("SW4 y (km)", "SW4 x (km)")
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal",
               xlabel=xy_labels[0], ylabel=xy_labels[1])
        ax.grid(alpha=.20, lw=.55)
        detail = "interpolated CSV" if custom else "native SFile"
        ax.set_title(f"{event['event_id']} | station coverage | z = {depth_km:g} km"
                     f" | dx = {pixel:g} km ({detail})", loc="left")
        handles = [
            Line2D([], [], marker="*", ls="", markerfacecolor="#e38a22",
                   markeredgecolor="black", markersize=11, label="Input epicentre"),
            Line2D([], [], marker="^", ls="", markerfacecolor="white",
                   markeredgecolor="#1f3541", markersize=7,
                   label=f"Selected ({chosen.sum()})"),
            Line2D([], [], marker="^", ls="", markerfacecolor="#b4b8bb",
                   markeredgecolor="#464f59", markersize=7,
                   label=f"Excluded ({(~chosen).sum()})"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.09),
                  ncol=3, frameon=False)
        if not valid.any():
            ax.text(.02, .02, f"No material at physical z={depth_km:g} km in the footprint",
                    transform=ax.transAxes, fontsize=8, va="bottom")
        elif (~valid).any():
            ax.text(.02, .02, ("Grey cells: outside source model" if custom else
                                "Grey cells: above terrain or outside physical model"),
                    transform=ax.transAxes, fontsize=7.5, va="bottom",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
        if output_dir is not None:
            out = _path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            for suffix in formats:
                fig.savefig(out/f"station_coverage_z{depth_km:g}_{field}.{suffix}",
                            dpi=220, bbox_inches="tight", pad_inches=.12)
    return fig


class AutoRelocator:
    """Orchestrate acquisition, PhaseNet selection and NonLinLoc relocation.

    Only three inputs are required: an ``event`` dictionary, ``model_sfile``
    (native SFile path or ``VelocityModel3D`` object) and ``output_dir``. The event needs ``event_id``, ``origin_time`` (UTC),
    ``event_lat``, ``event_lon`` and ``event_depth_km``. Magnitude is required
    when the acquisition radius is inferred rather than set explicitly.

    The ordinary user-facing operations are:

    - ``acquire_waveforms()``: archive raw miniSEED / StationXML and plot
      acquired station coverage on the 0 km SFile slice;
    - ``run_phasenet()``: pick P/S, screen against TauP, plot waveforms/picks;
    - ``relocate()``: cache 3D travel-time grids, run NonLinLoc, plot the
      hypocentre, 0 km/source-depth velocity and phase residuals;
    - ``run()``: perform all three in sequence;
    - ``plot_diagnostics()``: PDF sample/standardised residual checks (no solver);
    - ``run_jackknife()``: optional leave-one-station-out sensitivity tests
      using the already cached station travel-time fields.

    ``drop_stations`` omits selected network.station.location IDs from
    PhaseNet, picked arrivals and 3D travel-time/NonLinLoc operations while
    keeping the acquired waveform archive intact. Accepts full station IDs
    or unambiguous STA/NET.STA abbreviations.

    ``acquisition['ground_level']=True`` (default) accepts only three-component
    channel families whose StationXML sensor depth is effectively zero. This
    is separate from a station's elevation above sea level.

    ``coverage_spacing_km=None`` uses the finest native SFile horizontal
    spacing or an economical model-derived display spacing for custom models. It does not affect NonLinLoc's
    independently configurable travel-time grid spacing.

    ``acquisition['max_radius_km']=None`` (default) computes the outer radius
    from event magnitude using the tabulated ``get_max_radius`` relation;
    ``radius_scale_factor`` defaults to 1.66. An explicit radius overrides it.

    Configuration group dictionaries pass keyword arguments to the existing
    engine functions. Unknown keys are rejected internally, not in notebooks.
    On Windows, the active Python interpreter runs PhaseNet
    natively. ``Grid2Time`` and ``NLLoc`` run via WSL2 automatically; the
    native WSL filesystem is used for large slowness/travel-time caches.
    Windows ``output_dir`` retains waveforms, picks, summary tables and PNGs.
    Leave ``nll_bin=None`` and ``cache_dir=None`` for automatic WSL discovery.

    ``location`` is a dictionary of ``NonLinLocOptions`` fields (e.g.
    ``dict(method='EDT_OT_WT', min_s_picks=2)``). Use ``screening['edits']``
    and ``screening['pick_sigma_s']`` for station-specific manual review.

    Repeated runs reuse existing complete data and matching travel grids, and
    create new location output when the screened picks or settings change.
    """

    def __init__(
        self, event: Mapping[str, Any], model_sfile: str | os.PathLike, output_dir: str | os.PathLike,
        *, model_crs="EPSG:2193", run_label="network", phasenet_repo=None,
        phasenet_checkpoint=None, nll_bin=None, cache_dir=None,
        include_station_ids=None, drop_stations=(),
        acquisition: Mapping | None=None, phasenet: Mapping | None=None,
        screening: Mapping | None=None, grid: Mapping | None=None,
        location: Mapping | None=None, reuse=True, figure_formats=("png",),
        show=True, coverage_field="vs", coverage_depth_km=0., coverage_spacing_km=None,
    ):
        """Configure a reusable event job; no downloads or native solver calls occur.

        Parameters
        ----------
        event : mapping
            ``event_id``, UTC ``origin_time``, ``event_lat``, ``event_lon``,
            positive-down ``event_depth_km``, and optionally ``magnitude``.
            Magnitude is required if the acquisition radius is automatic.
        model_sfile : path or nonlinloc_vm.VelocityModel3D
            Native HDF5 SW4/NZCVM material model or a prepared tabular model.
            The latter samples only the cropped NonLinLoc travel-time domain.
        output_dir : path
            Windows/Linux location for waveforms, picks and final results.
        model_crs : str, default 'EPSG:2193'
            Projected *model-generation* CRS, in metres. Check this for each
            model; its correctness is not determined from the event coordinates.
        run_label : str, default 'network'
            Name grouping the pick review and location results in output_dir.
        phasenet_repo, phasenet_checkpoint : path or None
            Paths to the AI4EPS checkout and trained checkpoint; None discovers
            the default ``~/dev/PhaseNet-relocation`` installation.
        nll_bin : path or None
            Directory containing Grid2Time and NLLoc; None auto-discovers native
            Linux binaries, including those installed within WSL on Windows.
        cache_dir : path or None
            Native Linux/WSL location for large 3D travel-time fields. On
            Windows an explicit path must refer to a WSL filesystem share.
        include_station_ids : iterable[str] or None
            Optional exact ``NET.STA.LOC`` whitelist from acquired stations.
        drop_stations : iterable[str] or str
            Stations omitted from PhaseNet and NonLinLoc but retained in the
            waveform archive. Supports exact IDs and unambiguous abbreviations.
        acquisition, phasenet, screening, grid, location : mapping or None
            Override groups forwarded to the documented core functions and
            ``NonLinLocOptions``. See README_nonlinloc_workflow.md for examples.
        reuse : bool, default True
            Reuse completed compatible location calculations and native fields.
        figure_formats : iterable[str], default ('png',)
            Saved figure formats. PhaseNet/core plotters accept explicit PNG.
        show : bool, default True
            Display Matplotlib figures when running in Jupyter.
        coverage_field : {'vs', 'vp'}, default 'vs'
            Velocity type for acquisition coverage, displayed in km/s.
        coverage_depth_km : float, default 0
            Constant positive-down depth from the SFile datum, not a
            terrain-following surface slice.
        coverage_spacing_km : float or None, default None
            Horizontal figure spacing; None uses native SFile spacing or a
            model-dependent display spacing for irregular CSV models. Does not
            alter the independent NonLinLoc computational grid.
        """
        self.event = dict(event)
        from .nonlinloc_vm import VelocityModel3D
        self.model_sfile = (model_sfile if isinstance(model_sfile, VelocityModel3D)
                            else _path(model_sfile))
        self.output_dir = _path(output_dir)
        self.model_crs = str(model_crs)
        self.run_label = str(run_label)
        self.phasenet_repo = phasenet_repo
        self.phasenet_checkpoint = phasenet_checkpoint
        self.nll_bin = nll_bin
        self.cache_dir = _path(cache_dir) if cache_dir is not None else None
        self.include_station_ids = include_station_ids
        self.drop_stations = _station_selectors(drop_stations, "drop_stations")
        self.acquisition = _merge(_DEFAULT_ACQUISITION, acquisition, "acquisition")
        self.phasenet_options = _merge({}, phasenet, "phasenet")
        self.screening = _merge(_DEFAULT_SCREEN, screening, "screening")
        self.grid_options = _merge(_DEFAULT_GRID, grid, "grid")
        self.location_options = _merge({}, location, "location")
        self.reuse = bool(reuse)
        self.figure_formats = tuple(figure_formats)
        self.show = bool(show)
        self.coverage_field = coverage_field
        self.coverage_depth_km = float(coverage_depth_km)
        self.coverage_spacing_km = (None if coverage_spacing_km is None
                                    else float(coverage_spacing_km))

        self.stations = None
        self.downloads = None
        self.phase = None
        self.selection = None
        self.result = None
        self.travel_grid = None
        self.jackknife = None  # optional station-jackknife diagnostics, not a replacement for baseline
        self._last_station_filters = None
        self.figures: dict[str, list[Path]] = {}

    @property
    def max_radius_km(self) -> float:
        """Effective acquisition radius in km (without querying a data provider)."""
        radius = self.acquisition.get("max_radius_km")
        if radius is None:
            if self.event.get("magnitude") is None:
                raise ValueError("Event magnitude is required when max_radius_km=None.")
            return get_max_radius(self.event["magnitude"], self.acquisition.get("radius_scale_factor", 1.66))
        return float(radius)

    @property
    def dropped_stations(self) -> tuple[str, ...]:
        """Resolved excluded station IDs in the acquired station table."""
        return self._resolved_drops() if self.stations is not None else ()

    def _resolved_drops(self):
        """Expand manual station selectors to exact IDs in the acquired table."""
        return resolve_station_drops(self.stations.station_id, self.drop_stations)

    def _station_filters(self):
        """Fingerprint the selection so excluded stations cannot reuse stale picks."""
        included = None if self.include_station_ids is None else tuple(sorted(_station_selectors(self.include_station_ids, "include_station_ids")))
        return (included, self._resolved_drops())

    def _record(self, name, fig, folder: Path, stems):
        """Store figure paths and display or close the current Matplotlib figure."""
        self.figures[name] = [folder/f"{stem}.{extension}"
                              for stem in stems for extension in self.figure_formats]
        _publish(fig, show=self.show)

    def _check_core_options(self):
        """Validate user dictionaries and event before executing a pipeline stage."""
        nll = _core()
        _kwcheck(nll.acquire_waveforms, self.acquisition, reserved={"event", "output_dir"})
        _kwcheck(nll.run_phasenet, self.phasenet_options,
                 reserved={"event", "stations", "output_dir", "phasenet_repo", "checkpoint",
                           "include_station_ids", "drop_stations"})
        _kwcheck(nll.screen_picks, self.screening,
                 reserved={"event", "phase_result", "output_dir"})
        _kwcheck(nll.relocate, self.grid_options,
                 reserved={"event", "stations", "picks", "model_sfile", "output_dir", "nll_bin",
                           "model_crs", "cache_dir", "run_label", "options", "reuse"})
        valid_location = set(nll.NonLinLocOptions.__dataclass_fields__)
        excess = set(self.location_options) - valid_location
        if excess:
            raise TypeError(f"Invalid NonLinLoc location option(s): {sorted(excess)}")
        # The existing core already validates the event and all scientific constraints.
        nll._event(self.event)
        nll._location_options(nll.NonLinLocOptions(**self.location_options))
        return nll

    def _validate_model(self):
        """Validate SFile metadata or a prepared custom model before I/O.

        Custom CSV models are constructed lazily from original nodes by
        ``build_velocity_model`` and do not require SFile conversion. Native
        SFile validation does not read its entire 3D material volume.
        """
        from .sfile_reader import SFile
        from .nonlinloc_vm import VelocityModel3D
        if isinstance(self.model_sfile, VelocityModel3D):
            if not {"vp", "vs"} <= set(self.model_sfile.values):
                raise ValueError("The custom velocity model requires both Vp and Vs.")
            if not np.isfinite(self.model_sfile.depth_bounds_km).all():
                raise ValueError("The custom velocity model has invalid depth bounds.")
            return
        if not self.model_sfile.is_file():
            raise FileNotFoundError(f"SW4 SFile missing: {self.model_sfile}.")
        with SFile(self.model_sfile, crs=self.model_crs) as model:
            if not {"vp", "vs"} <= set(model.grids[0].fields):
                raise ValueError("The SW4 SFile needs both Vp and Vs.")

    def _preflight(self):
        """Check prerequisites *before* a one-call run downloads waveforms."""
        nll = self._check_core_options()
        self._validate_model()
        _ = self.max_radius_km   # validate the magnitude-radius policy before network access
        repo, checkpoint = _resolve_phasenet(self.phasenet_repo, self.phasenet_checkpoint)
        nll._nll_bin(_resolve_nll_bin(self.nll_bin))
        return repo, checkpoint

    def acquire_waveforms(self, *, plot=True):
        """Step 2.1. Acquire/reuse miniSEED and metadata, then map receivers."""
        nll = self._check_core_options()
        self._validate_model()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Resolve the radius once in the wrapper, keeping MTtime out of this workflow.
        acquisition = dict(self.acquisition, max_radius_km=self.max_radius_km)
        self.stations, self.downloads = nll.acquire_waveforms(
            self.event, self.output_dir/"acquisition", **acquisition)
        self.phase = self.selection = self.result = self.travel_grid = self.jackknife = None
        self._last_station_filters = None
        print(f"2.1 | archived {len(self.stations)} stations | radius {self.max_radius_km:.1f} km | "
              f"{self.output_dir/'acquisition'}")
        if plot:
            self.plot_coverage()
        return self.stations

    def plot_coverage(self):
        """Replot selected/dropped stations without re-downloading waveforms."""
        if self.stations is None:
            raise RuntimeError("Run acquire_waveforms() before plotting coverage.")
        fig = plot_station_coverage(
            self.event, self.stations, self.model_sfile, model_crs=self.model_crs,
            include_station_ids=self.include_station_ids, drop_stations=self._resolved_drops(),
            field=self.coverage_field, depth_km=self.coverage_depth_km,
            spacing_km=self.coverage_spacing_km,
            output_dir=self.output_dir/self.run_label/"figures", formats=self.figure_formats)
        stem = f"station_coverage_z{self.coverage_depth_km:g}_{self.coverage_field}"
        self._record("coverage", fig, self.output_dir/self.run_label/"figures", [stem])
        return fig

    def run_phasenet(self, *, plot=True):
        """Step 2.2: Run/cache PhaseNet inference and screen reviewed P/S picks.

        Repeated calls can change ``self.screening['edits']`` or uncertainties
        without redownloading waveforms. Candidate PhaseNet predictions are
        content-keyed and reused when the inputs and checkpoint are unchanged.
        """
        nll = self._check_core_options()
        if self.stations is None:
            self.acquire_waveforms(plot=plot)
        repo, checkpoint = _resolve_phasenet(self.phasenet_repo, self.phasenet_checkpoint)
        self.phase = nll.run_phasenet(
            self.event, self.stations, self.output_dir, phasenet_repo=repo, checkpoint=checkpoint,
            include_station_ids=self.include_station_ids,
            drop_stations=self._resolved_drops(), **self.phasenet_options)
        folder = self.output_dir/self.run_label/"pick_review"
        screening = dict(self.screening)
        screening.setdefault("taup_model", self.acquisition.get("taup_model", "iasp91"))
        self.selection = nll.screen_picks(self.event, self.phase, output_dir=folder, **screening)
        self.result = self.travel_grid = self.jackknife = None
        self._last_station_filters = self._station_filters()
        candidates = len(self.phase.picks)
        accepted = len(self.selection.arrivals)
        count = self.selection.arrivals.station_id.nunique() if accepted else 0
        print(f"2.2 | {candidates} candidate picks | {accepted} screened P/S | {count} stations")
        if plot:
            figs = nll.plot_picks(self.phase, self.selection, output_dir=folder,
                                  formats=self.figure_formats)
            self.figures["picks"] = [folder/f"phase_picks_{i:02}.{ext}"
                                    for i in range(1, len(figs)+1) for ext in self.figure_formats]
            for fig in figs:
                _publish(fig, show=self.show)
        return self.selection

    def relocate(self, *, plot=True):
        """Step 2.3. Run/reuse native 3D relocation and show location diagnostics."""
        nll = self._check_core_options()
        if self.selection is None or self._last_station_filters != self._station_filters():
            # Station exclusions changed after pick review: never locate stale picks.
            self.run_phasenet(plot=plot)
        self._validate_model()
        opts = nll.NonLinLocOptions(**self.location_options)
        self.jackknife = None
        self.result, self.travel_grid = nll.relocate(
            self.event, self.phase.stations, self.selection, self.model_sfile, self.output_dir,
            nll_bin=_resolve_nll_bin(self.nll_bin), model_crs=self.model_crs,
            cache_dir=self.cache_dir, run_label=self.run_label,
            options=opts, reuse=self.reuse, **self.grid_options)
        s = self.result.summary
        print(f"2.3 | {s['used_arrivals']} used P/S from {len(s['used_stations'])} stations | "
              f"RMS={s['rms_residual_s']:.3f} s | gap={s['azimuth_gap_deg']:.1f}°")
        print(f"Hypocentre: {self.result.fixed_source}")
        if s["check_search_boundary"]:
            print("WARNING: Location PDF approaches a search boundary; inspect location.json and expand bounds.")
        print(f"Result: {self.result.output_dir}")
        if plot:
            figs = (
                ("location", nll.plot_relocation(self.result, formats=self.figure_formats),
                 ["relocation_summary"]),
                ("velocity", nll.plot_velocity_model(self.result, self.travel_grid, phase="S",
                                                      formats=self.figure_formats),
                 ["velocity_sections_s"]),
                ("residuals", nll.plot_residuals(self.result, formats=self.figure_formats),
                 ["arrival_residuals"]),
            )
            for label, fig, stems in figs:
                self._record(label, fig, self.result.output_dir, stems)
        return self.result

    def plot_diagnostics(self, *, plot=True):
        """Plot sample-based posterior and nominal standardised residual checks.

        Requires an existing relocation, but never reruns PhaseNet, Grid2Time
        or NonLinLoc. The full Gaussian 3D ellipsoid and sample diagnostics
        are available numerically through ``job.result.uncertainty``; raw
        nominal residual scores through ``job.result.residual_diagnostics``.
        """
        if self.result is None:
            raise RuntimeError("Run relocate() before plotting relocation diagnostics.")
        nll = _core()
        uncertainty = self.result.uncertainty
        nll._write_json(self.result.output_dir / "uncertainty_diagnostics.json", uncertainty)
        self.result.residual_diagnostics.to_csv(
            self.result.output_dir / "arrival_residual_diagnostics.csv", index=False)
        if not plot:
            return uncertainty
        figures = (
            ("sample_uncertainty", nll.plot_sample_uncertainty(
                self.result, formats=self.figure_formats)),
            ("residual_diagnostics", nll.plot_residual_diagnostics(
                self.result, formats=self.figure_formats)),
        )
        for name, fig in figures:
            self._record(name, fig, self.result.output_dir, [name])
        return uncertainty

    def run_jackknife(self, *, stations=None, plot=True, reuse=True, on_error="continue"):
        """Relocate leaving out each selected station's P and S picks.

        ``stations=None`` tests every station with used picks; an iterable of
        *exact* ``NET.STA.LOC`` identifiers tests a subset. The cached 3D
        station travel-time fields are reused; no waveform downloading,
        PhaseNet processing, or Grid2Time regeneration takes place.
        This still entails one native NLLoc solve per station. Results persist
        in ``OUTPUT/<run_label>/jackknife`` and can be resumed.

        ``job.result.event`` remains the all-station solution.
        ``job.jackknife.best.event`` accesses the minimum *in-sample* RMS
        leave-one-out alternative. RMSs fit different arrival sets, so that
        alternative is not a statistically preferred or independent estimate.
        """
        if self.result is None or self.travel_grid is None:
            raise RuntimeError("Run relocate() before the optional station jackknife.")
        nll = _core()
        self.jackknife = nll.jackknife_relocation(
            self.result, self.travel_grid, stations=stations, reuse=reuse,
            on_error=on_error)
        good = self.jackknife.cases.loc[self.jackknife.cases.status.eq("ok")]
        print(f"Jackknife: {len(good)} successful / {len(self.jackknife.cases)} cases. "
              f"All-station RMS: {self.result.summary['rms_residual_s']:.3f} s")
        if self.jackknife.best_row is not None:
            r = self.jackknife.best_row
            print(f"Minimum leave-one-out RMS: {r.rms_s:.3f} s (drop {r.drop_station}); "
                  "diagnostic only, since fitted picks differ.")
        if plot and not good.empty:
            fig = nll.plot_jackknife(self.jackknife, formats=self.figure_formats)
            self._record("jackknife", fig, self.jackknife.output_dir, ["jackknife_summary"])
        return self.jackknife

    def run(self, *, plot=True):
        """One-call 2.1 -> 2.2 -> 2.3 workflow, with prerequisite checks first."""
        self._preflight()
        self.acquire_waveforms(plot=plot)
        self.run_phasenet(plot=plot)
        return self.relocate(plot=plot)

    @property
    def fixed_source(self):
        """Relocated event metadata for the CMT workflow, or None before 2.3."""
        return None if self.result is None else self.result.event


def auto_relocate(event, model_sfile, output_dir, *, plot=True, **options) -> AutoRelocator:
    """Execute all stages and return the job with ``.result``, ``.selection`` etc.

    See :class:`AutoRelocator` for all options. Example::

        job = auto_relocate(EVENT, MODEL_SFILE, OUTPUT,
                            drop_stations=("NZ.MSZ.10",),
                            acquisition={"max_radius_km": None, "radius_scale_factor": 1.66},
                            screening={"max_residual_s": {"P": 8, "S": 12}},
                            location={"method": "EDT_OT_WT"},
                            plot=True)
        relocated_event = job.fixed_source
    """
    job = AutoRelocator(event, model_sfile, output_dir, **options)
    job.run(plot=plot)
    return job
