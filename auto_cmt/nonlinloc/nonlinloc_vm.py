"""Tabular 3-D velocity models for the PhaseNet/NonLinLoc relocation workflow.

A custom model is kept on its *original* depth and horizontal nodes. Its P/S
velocities are interpolated only when NonLinLoc requests a particular cropped
travel-time grid. No full-domain SFile conversion or full-volume resampling is
performed. Input depth is positive down from sea level; negative depth denotes
height above sea level. The default receivers are placed at z=0 km (sea level).

Three horizontal coordinate representations are supported:

* Projected regular x/y grids: horizontal bilinear + depth-linear interpolation.
* Longitude/latitude or curvilinear nodes: project once and triangulate once;
  barycentric horizontal + depth-linear interpolation.
* Local rotated regular x/y grids: use the SIMUL-style transform from gf_helpers
  (default rotation 140 deg, central meridian 173 deg for the supplied NZ3DVM).
  The origin can be supplied or robustly estimated from paired lon/lat nodes.

Velocities and density in the input CSV are km/s and g/cm3 respectively. The
public ``sample`` and ``horizontal_slice`` methods return velocities in m/s to
match ``sfile_reader.SFile``. Q values are dimensionless. Travel grids are
written as native NonLinLoc SLOW_LEN (grid step / velocity, in seconds).

Scientific limitations: linear interpolation does not recover unresolved
structure, and a finer travel-time grid does not refine the source model.
Outside the horizontal source domain or depth range, interpolation fails
rather than extrapolating. Model-space elevation is not a terrain surface.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
from pyproj import CRS, Geod, Transformer
from scipy.spatial import Delaunay, cKDTree

_FIELDS = ("vp", "vs", "rho", "qp", "qs")
_GEO = CRS.from_epsg(4326)


def _meter_crs(value, label):
    crs = CRS.from_user_input(value)
    if not crs.is_projected or any(not np.isclose(ax.unit_conversion_factor, 1.) for ax in crs.axis_info[:2]):
        raise ValueError(f"{label} must be a projected CRS with metre axes.")
    return crs


def _local_tm(central_meridian=173., scale_factor=.9996):
    """Construct the metric Transverse Mercator frame used by gf_helpers."""
    if not 0. < scale_factor <= 1.:
        raise ValueError("scale_factor must lie within (0, 1].")
    return CRS.from_proj4(
        f"+proj=tmerc +lat_0=0 +lon_0={float(central_meridian):g} "
        f"+k={float(scale_factor):g} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def _hash_table(table: pd.DataFrame) -> str:
    """Hash values, columns and row order for in-memory model provenance."""
    digest = hashlib.sha256()
    digest.update(json.dumps(list(table.columns)).encode())
    digest.update(pd.util.hash_pandas_object(table, index=True).values.tobytes())
    return digest.hexdigest()


def _numeric_table(table, required):
    missing = sorted(set(required) - set(table.columns))
    if missing:
        raise KeyError(f"Missing velocity model columns: {missing}.")
    result = table.loc[:, required].copy()
    for name in required:
        result[name] = pd.to_numeric(result[name], errors="raise")
    if not np.isfinite(result.to_numpy(float)).all():
        raise ValueError("Custom velocity model has missing or non-finite coordinate/material values.")
    return result


def _inferred_rotated_origin(table, x_col, y_col, x_scale, geo_cols, tm, rotation):
    """Infer a local-TM origin using paired geographic and local-grid nodes.

    Geographic coordinates in the supplied NZ3DVM have limited precision, so
    robust coordinate medians are used rather than any single node. Large
    (>= 1 km) residuals are rejected as inconsistent rotation metadata.
    """
    if not all(name in table for name in geo_cols):
        raise ValueError("Rotated coordinates require origin=(lon,lat) or paired Longitude/Latitude columns.")
    first = table.drop_duplicates([x_col, y_col])
    lon = first[geo_cols[0]].to_numpy(float)
    lat = first[geo_cols[1]].to_numpy(float)
    tx = Transformer.from_crs(_GEO, tm, always_xy=True, force_over=True)
    east, north = tx.transform(lon, lat)
    theta = math.radians(rotation)
    c, s = math.cos(theta), math.sin(theta)
    gx, gy = first[x_col].to_numpy(float)*x_scale, first[y_col].to_numpy(float)*x_scale
    e0, n0 = np.median(east+c*gx+s*gy), np.median(north+s*gx-c*gy)
    residual = np.hypot(east+c*gx+s*gy-e0, north+s*gx-c*gy-n0)
    # The model's rounded geographic coordinates have modest projection errors.
    if np.percentile(residual, 95.) > 1000.:  # one km, well below its coarse node spacing
        raise ValueError("Paired lon/lat and rotated x/y nodes disagree by >1 km at P95. "
                         "Specify the correct rotation/central_meridian or use geographic interpolation.")
    inverse = Transformer.from_crs(tm, _GEO, always_xy=True, force_over=True)
    origin = tuple(map(float, inverse.transform(e0, n0)))
    return origin, {"median_error_m": float(np.median(residual)),
                    "p95_error_m": float(np.percentile(residual, 95.))}


@dataclass
class VelocityModel3D:
    """An interpolatable CSV/DataFrame velocity model compatible with NonLinLoc.

    Construction is through :func:`build_velocity_model`. Public x/y coordinates
    are **local metric grid coordinates** in metres, not a claim that an input
    file contains SW4 coordinates. Input Vp/Vs are km/s; ``sample`` returns m/s.

    ``receiver_depth_mode='ground'`` uses z=0 km for all receivers, independent
    of StationXML elevation. Set ``'station_elevation'`` to use z=-elevation_km
    (negative above mean sea level). The default matches the simplified workflow
    requested for coarse NZ3DVM models. This assumption can affect travel times.
    """
    source: pd.DataFrame = field(repr=False)
    options: dict = field(repr=False)
    source_path: Path | None
    values: dict[str, np.ndarray] = field(repr=False)
    depth: np.ndarray = field(repr=False)
    interpolation_mode: str
    model_crs: CRS
    _anchor: np.ndarray = field(repr=False)
    _xy_source_nodes: np.ndarray = field(repr=False)
    _x_axis: np.ndarray | None = field(repr=False)
    _y_axis: np.ndarray | None = field(repr=False)
    _tri: Delaunay | None = field(repr=False)
    _rotation: float | None = None
    _rotation_origin: np.ndarray | None = field(default=None, repr=False)
    _rotation_tm: CRS | None = field(default=None, repr=False)
    _source_hash: str = ""
    _source_serialized: bool = False
    _node_spacing_m: float = 5000.
    receiver_depth_mode: str = "ground"

    @property
    def extent_xy_m(self):
        """Bounding metric rectangle (m) of the source horizontal footprint."""
        return tuple(np.max(self._xy_source_nodes, axis=0).astype(float))

    @property
    def depth_bounds_km(self):
        """Absolute model depths relative to sea level: (top, bottom), km."""
        return float(self.depth[0]), float(self.depth[-1])

    @property
    def fingerprint(self):
        """Content-derived source and interpolation identity for travel-grid caching."""
        return hashlib.sha256(json.dumps(dict(content=self._source_hash, options=self.options),
                                         sort_keys=True, default=str).encode()).hexdigest()

    def info(self):
        """Small JSON-compatible model description; never returns material volumes."""
        return dict(type="tabular_3d", source=str(self.source_path) if self.source_path else "dataframe",
                    fingerprint=self.fingerprint, interpolation_mode=self.interpolation_mode,
                    crs=self.model_crs.to_string(), depth_bounds_km=self.depth_bounds_km,
                    n_horizontal=int(len(self._xy_source_nodes)), n_levels=int(len(self.depth)),
                    receiver_depth_mode=self.receiver_depth_mode,
                    rotated_origin=self.options.get("origin"),
                    rotated_origin_fit=self.options.get("origin_fit"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def lonlat_to_grid(self, lon, lat):
        """Geographic WGS84 coordinates -> local projected x/y (metres)."""
        transformer = Transformer.from_crs(_GEO, self.model_crs, always_xy=True, force_over=True)
        xx, yy = transformer.transform(lon, lat)
        return np.asarray(xx)-self._anchor[0], np.asarray(yy)-self._anchor[1]

    def grid_to_lonlat(self, x_m, y_m):
        """Local projected x/y metres -> WGS84 longitude/latitude."""
        transformer = Transformer.from_crs(self.model_crs, _GEO, always_xy=True, force_over=True)
        return transformer.transform(np.asarray(x_m)+self._anchor[0], np.asarray(y_m)+self._anchor[1])

    def true_azimuth(self, x_m, y_m):
        """Angle of true north in the local grid, using SFile arrow convention."""
        lon, lat = self.grid_to_lonlat(x_m, y_m)
        lon2, lat2, _ = Geod(ellps="WGS84").fwd(float(lon), float(lat), 0., 100.)
        nx, ny = self.lonlat_to_grid(lon2, lat2)
        return float(np.degrees(np.arctan2(-float(ny)-(-float(y_m)), float(nx)-float(x_m))))

    def surface_z(self, xy_m):
        """Sea-level datum, z=0 m; no topographic surface is encoded in a CSV."""
        pts = np.atleast_2d(xy_m)
        return np.zeros(len(pts))

    def receiver_z_km(self, elevation_m):
        """Receiver depth from the explicit model-level station convention."""
        elev = np.asarray(elevation_m, dtype=float)
        return np.zeros_like(elev) if self.receiver_depth_mode == "ground" else -elev/1000.

    def _native_horizontal(self, xy_m):
        """Transform metric xy to original model axes for rectilinear interpolation."""
        pts = np.atleast_2d(np.asarray(xy_m, dtype=float))
        metric = pts + self._anchor
        if self.interpolation_mode != "rotated":
            return metric[:, 0], metric[:, 1]
        theta = math.radians(self._rotation)
        c, s = math.cos(theta), math.sin(theta)
        de, dn = (metric-self._rotation_origin).T
        return -c*de-s*dn, -s*de+c*dn

    def _inside(self, xy_m):
        pts = np.atleast_2d(np.asarray(xy_m, float))
        if self._tri is not None:
            return self._tri.find_simplex(pts+self._anchor, tol=1e-8) >= 0
        xx, yy = self._native_horizontal(pts)
        tol = 1e-6
        return ((xx >= self._x_axis[0]-tol)&(xx <= self._x_axis[-1]+tol)&
                (yy >= self._y_axis[0]-tol)&(yy <= self._y_axis[-1]+tol))

    def horizontal_contains(self, xy_m):
        """Whether projected xy points lie within valid horizontal interpolation."""
        return self._inside(xy_m)

    def _profiles(self, xy_m, *, fields=("vp", "vs"), outside="raise"):
        """Sample source-level profiles at horizontal points only.

        Each model node is used at its original depth. Reusing the horizontal
        interpolation weights across depth is substantially cheaper than
        triangulating every cell of a fine 3D travel-time grid.
        """
        pts = np.atleast_2d(np.asarray(xy_m, float))
        if pts.shape[1] != 2 or not np.isfinite(pts).all():
            raise ValueError("horizontal xy_m must be a finite (n,2) array.")
        fields = tuple(fields)
        if any(f not in self.values for f in fields):
            raise KeyError(f"Fields must be among {list(self.values)}.")
        inside = self._inside(pts)
        if not inside.all() and outside == "raise":
            bad = pts[np.flatnonzero(~inside)[0]]
            raise ValueError(f"Velocity model has no horizontal coverage at local xy {bad.tolist()} m. "
                             "Reduce grid padding/receiver radius or use a model with wider coverage.")
        result = {f: np.full((len(pts), len(self.depth)), np.nan) for f in fields}
        good = np.flatnonzero(inside)
        if not len(good):
            return result
        if self._tri is not None:
            metric = pts[good]+self._anchor
            simplex = self._tri.find_simplex(metric, tol=1e-8)
            trans = self._tri.transform[simplex]
            bary = np.einsum('nij,nj->ni', trans[:, :2, :], metric-trans[:, 2, :])
            weights = np.column_stack((bary, 1.-bary.sum(axis=1)))
            nodes = self._tri.simplices[simplex]
            for key in fields:
                original = self.values[key]   # (n_depth, n_horizontal_nodes)
                source_values = original[:, nodes].transpose(1, 0, 2)
                result[key][good] = np.einsum('ij,ikj->ik', weights, source_values)
        else:
            x, y = self._native_horizontal(pts[good])
            ix = np.clip(np.searchsorted(self._x_axis, x, side="right")-1, 0, len(self._x_axis)-2)
            iy = np.clip(np.searchsorted(self._y_axis, y, side="right")-1, 0, len(self._y_axis)-2)
            wx = np.clip((x-self._x_axis[ix])/(self._x_axis[ix+1]-self._x_axis[ix]), 0., 1.)
            wy = np.clip((y-self._y_axis[iy])/(self._y_axis[iy+1]-self._y_axis[iy]), 0., 1.)
            for key in fields:
                v = self.values[key]  # (z, y, x)
                interp = ((1-wx)*(1-wy)*v[:, iy, ix]+wx*(1-wy)*v[:, iy, ix+1]
                          +(1-wx)*wy*v[:, iy+1, ix]+wx*wy*v[:, iy+1, ix+1])
                result[key][good] = interp.T
        return result

    def _vertical(self, profiles, z_m, *, outside="raise"):
        """Depth-linear interpolation of profiles on the original depth levels."""
        depths = np.asarray(z_m, float).reshape(-1)/1000.
        if len(depths) != len(profiles):
            raise ValueError("One absolute z coordinate is required per horizontal profile.")
        z0, z1 = self.depth[0], self.depth[-1]
        valid = np.isfinite(depths)&(depths >= z0-1e-7)&(depths <= z1+1e-7)
        if not valid.all() and outside == "raise":
            raise ValueError(f"Requested depth lies outside source model [{z0:g}, {z1:g}] km BSL.")
        ix = np.clip(np.searchsorted(self.depth, np.clip(depths, z0, z1), side="right")-1,
                     0, len(self.depth)-2)
        frac = np.clip((depths-self.depth[ix])/(self.depth[ix+1]-self.depth[ix]), 0., 1.)
        out = profiles[np.arange(len(ix)), ix]*(1-frac)+profiles[np.arange(len(ix)), ix+1]*frac
        out[~valid] = np.nan
        return out

    def sample(self, xyz_m, fields=("vp", "vs"), *, bounds_error=True):
        """Interpolate velocities (m/s) at arbitrary projected x/y/z metres."""
        points = np.atleast_2d(np.asarray(xyz_m, float))
        if points.shape[1] != 3:
            raise ValueError("xyz_m must have shape (n,3).")
        values = self._profiles(points[:, :2], fields=fields,
                                outside="raise" if bounds_error else "nan")
        return {f: self._vertical(a, points[:, 2], outside="raise" if bounds_error else "nan")*
                (1000. if f in ("vp", "vs") else 1000. if f == "rho" else 1.)
                for f, a in values.items()}

    def horizontal_slice(self, field="vs", *, depth_m=0., bounds_xy_m=None,
                         spacing_m=None, row_chunk=24):
        """Interpolate a display-only slice inside a requested rectangle.

        The default is a conservative model-dependent display spacing; unlike
        SFile there is no single native grid spacing for triangulated models.
        No full-domain interpolation or travel-time arrays are generated.
        """
        if field not in self.values:
            raise KeyError(f"Unknown custom-model field {field!r}.")
        h = self._node_spacing_m if spacing_m is None else float(spacing_m)
        if h <= 0 or not np.isfinite(h):
            raise ValueError("Display spacing must be a positive finite number of metres.")
        extent = np.asarray(self.extent_xy_m)
        bounds = (0., extent[0], 0., extent[1]) if bounds_xy_m is None else bounds_xy_m
        xmin, xmax, ymin, ymax = map(float, bounds)
        low = np.maximum([xmin, ymin], 0.)
        high = np.minimum([xmax, ymax], extent)
        if np.any(high < low):
            raise ValueError("Requested slice lies outside model extent.")
        # Output sampling is local to the requested footprint, not the whole NZ region.
        x = np.linspace(low[0], high[0], max(2, math.ceil((high[0]-low[0])/h)+1))
        y = np.linspace(low[1], high[1], max(2, math.ceil((high[1]-low[1])/h)+1))
        dx = float(x[1]-x[0])
        dy = float(y[1]-y[0])
        if not np.isclose(dx, dy, rtol=.1):
            # Uniformly square pixels are desirable for native plotting.
            h = min(dx, dy)
            x = np.arange(low[0], high[0]+h*.1, h)
            y = np.arange(low[1], high[1]+h*.1, h)
        values = np.empty((len(x), len(y)), dtype=np.float32)
        for start in range(0, len(x), row_chunk):
            xx, yy = np.meshgrid(x[start:start+row_chunk], y, indexing="ij")
            points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, float(depth_m))))
            values[start:start+len(xx)] = self.sample(points, (field,), bounds_error=False)[field].reshape(xx.shape)
        return {"x_m": x, "y_m": y, "values": values, "spacing_m": float(x[1]-x[0]),
                "field": field, "depth_m": float(depth_m)}

    def write_slowness(self, axes_m, step_km, files, *, rows_per_batch=4):
        """Stream a *cropped* uniform NonLinLoc SLOW_LEN volume directly to disk.

        The only depth levels evaluated are those in ``axes_m[2]``. The source
        remains at its original, possibly irregular depth levels. Horizontal
        weights are evaluated once per x/y node and reused over all depths.
        Temporary arrays are bounded by ``rows_per_batch * n_y * n_depth``.
        """
        x, y, z = [np.asarray(a, float) for a in axes_m]
        depths_km = z/1000.
        if (depths_km.min() < self.depth[0]-1e-8 or
                depths_km.max() > self.depth[-1]+1e-8):
            raise ValueError(f"NonLinLoc travel grid z=[{depths_km.min():g}, {depths_km.max():g}] km "
                             f"exceeds custom model [{self.depth[0]:g}, {self.depth[-1]:g}] km.")
        idx = np.clip(np.searchsorted(self.depth, depths_km, side="right")-1,
                      0, len(self.depth)-2)
        w = np.clip((depths_km-self.depth[idx])/(self.depth[idx+1]-self.depth[idx]), 0., 1.)
        for start in range(0, len(x), rows_per_batch):
            xx = x[start:start+rows_per_batch]
            gx, gy = np.meshgrid(xx, y, indexing="ij")
            profiles = self._profiles(np.column_stack((gx.ravel(), gy.ravel())),
                                      fields=("vp", "vs"))
            for field in ("vp", "vs"):
                v = profiles[field][:, idx]*(1.-w)+profiles[field][:, idx+1]*w
                if not np.isfinite(v).all() or (v <= 0).any():
                    raise ValueError(f"Nonfinite/nonpositive interpolated {field} within travel-time crop.")
                # Source velocity km/s; uniform grid step km -> SLOW_LEN in seconds.
                files[field].write(np.asarray(step_km/v, dtype="<f4").tobytes(order="C"))

    def persist(self, folder):
        """Make an in-memory DataFrame model reproducible across kernel restarts."""
        if self.source_path is not None:
            return self
        folder = Path(folder).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f"custom_model_{self.fingerprint[:16]}.csv"
        if not path.is_file():
            self.source.to_csv(path, index=False, float_format="%.17g")
        self.source_path = path
        self._source_serialized = True
        return self

    def to_spec(self):
        """JSON-ready descriptor for reopening saved relocations and figures."""
        if self.source_path is None:
            raise ValueError("Call persist(output_dir) for a DataFrame-backed model first.")
        return dict(type="tabular_3d", path=str(self.source_path), options=self.options,
                    fingerprint=self.fingerprint, serialized=self._source_serialized,
                    source_dtypes={name: str(dtype) for name, dtype in self.source.dtypes.items()})


def load_velocity_model(spec):
    """Reopen the exact CSV model specification stored in a relocation summary."""
    opts = dict(spec["options"])
    if "origin_fit" in opts:
        # Derived origin must be re-inferred to reproduce the same provenance.
        opts.pop("origin_fit")
        opts["origin"] = None
    if spec.get("serialized"):
        # Preserve the original DataFrame's floating-point values and dtypes.
        table = pd.read_csv(spec["path"], dtype=spec["source_dtypes"],
                            float_precision="round_trip")
        model = build_velocity_model(table, **opts)
        model.source_path = Path(spec["path"]).expanduser().resolve()
        model._source_serialized = True
    else:
        model = build_velocity_model(spec["path"], **opts)
    if model.fingerprint != spec["fingerprint"]:
        raise ValueError("Saved custom model changed since relocation; cannot safely reopen.")
    return model


def build_velocity_model(
    source: str | Path | pd.DataFrame, *, x_col: str, y_col: str, depth_col: str,
    vp_col: str, vs_col: str, density_col: str | None = None,
    qs_col: str | None = None, qp_col: str | None = None,
    coordinate_crs: str | None = "EPSG:4326", interpolation_crs: str = "EPSG:2193",
    horizontal_units: str | None = None, depth_units: str = "km", velocity_units: str = "km/s",
    density_units: str = "g/cm3", rotated: bool = False,
    origin: tuple[float, float] | None = None, origin_crs: str = "EPSG:4326",
    rotation_deg: float = 140., central_meridian: float = 173., scale_factor: float = .9996,
    lon_col: str = "Longitude", lat_col: str = "Latitude",
    receiver_depth_mode: str = "ground",
) -> VelocityModel3D:
    """Load and validate a coarse CSV/DataFrame 3D model without resampling.

    Parameters
    ----------
    source : path or pandas.DataFrame
        One row per horizontal node and depth; depth sets must share nodes.
    x_col, y_col : str
        Geographic longitude/latitude, projected metre coordinates, or local
        rotated grid coordinates when ``rotated=True``.
    depth_col : str
        Depth positive down from sea level; negative depths are above sea level.
    vp_col, vs_col : str
        Velocities in ``velocity_units`` (default km/s). Both must be positive.
    density_col, qs_col, qp_col : str, optional
        Preserved for material diagnostics; only Vp/Vs enter travel-time grids.
    coordinate_crs, interpolation_crs : str
        Source horizontal CRS and projected working CRS. Ordinary projected
        regular grids retain bilinear interpolation in their original axes.
    horizontal_units : {'m', 'km'} or None
        None infers metres for projected coordinates and kilometres for local
        ``rotated=True`` coordinates. Geographic units remain degrees.
    depth_units, velocity_units, density_units : str
        Supported: km/m, km/s/m/s, and g/cm3/kg/m3, respectively.
    rotated : bool
        Enable the GF-helper SIMUL transform for regular local x/y nodes.
        Defaults for the supplied NZ3DVM: rotation 140°, central meridian 173°.
    origin : (lon,lat) or (x,y), optional
        Reference for rotated grid in ``origin_crs``. When absent, inferred from
        paired lon/lat columns using a robust geodetic origin fit.
    receiver_depth_mode : {'ground','station_elevation'}
        Default treats every station as z=0 km. The second uses StationXML
        elevation with z negative above sea level; no terrain is inferred.

    Notes
    -----
    Only source-level arrays and horizontal search structures are built here.
    Expensive interpolation is **restricted to the eventual NonLinLoc 3D crop**
    and bounded by the requested grid_bottom_km and search geometry.
    """
    if receiver_depth_mode not in ("ground", "station_elevation"):
        raise ValueError("receiver_depth_mode must be 'ground' or 'station_elevation'.")
    if depth_units not in ("km", "m") or velocity_units not in ("km/s", "m/s") or density_units not in ("g/cm3", "kg/m3"):
        raise ValueError("Supported units: depth km/m, velocity km/s/m/s, density g/cm3/kg/m3.")
    source_path = None if isinstance(source, pd.DataFrame) else Path(source).expanduser().resolve()
    if source_path is not None and not source_path.is_file():
        raise FileNotFoundError(f"Custom velocity CSV not found: {source_path}.")
    raw = (source.reset_index(drop=True).copy(deep=False)
           if isinstance(source, pd.DataFrame) else pd.read_csv(source_path))
    names = dict(vp=vp_col, vs=vs_col, rho=density_col, qs=qs_col, qp=qp_col)
    cols = [x_col, y_col, depth_col] + [c for c in names.values() if c]
    if len(cols) != len(set(cols)):
        raise ValueError("Distinct coordinate and material columns are required.")
    data = _numeric_table(raw, cols)
    if data.duplicated([depth_col, x_col, y_col]).any():
        raise ValueError("Duplicate (horizontal coordinate, depth) model nodes.")
    depth = np.sort(data[depth_col].unique().astype(float))*(.001 if depth_units == "m" else 1.)
    if len(depth) < 2 or np.any(np.diff(depth) <= 0):
        raise ValueError("At least two distinct increasing depth levels are required.")
    vscale = .001 if velocity_units == "m/s" else 1.
    dscale = .001 if density_units == "kg/m3" else 1.
    for key in ("vp", "vs"):
        if (data[names[key]] <= 0.).any():
            raise ValueError(f"{key} must be positive across the source model.")
    for key in ("rho", "qp", "qs"):
        if names[key] is not None and (data[names[key]] <= 0.).any():
            raise ValueError(f"{key} must be positive across the source model.")
    opts = dict(x_col=x_col, y_col=y_col, depth_col=depth_col,
                vp_col=vp_col, vs_col=vs_col, density_col=density_col, qs_col=qs_col, qp_col=qp_col,
                coordinate_crs=coordinate_crs, interpolation_crs=interpolation_crs,
                horizontal_units=horizontal_units, depth_units=depth_units,
                velocity_units=velocity_units, density_units=density_units, rotated=bool(rotated),
                origin=origin, origin_crs=origin_crs, rotation_deg=rotation_deg,
                central_meridian=central_meridian, scale_factor=scale_factor,
                lon_col=lon_col, lat_col=lat_col, receiver_depth_mode=receiver_depth_mode)
    mode = "triangulated"
    tri = None
    x_axis = y_axis = None
    theta = rotation_origin = rotation_tm = None
    if rotated:
        if coordinate_crs is not None and coordinate_crs not in ("EPSG:4326",):
            raise ValueError("With rotated=True, x/y are native grid coordinates, not geographic/projected columns. "
                             "Set coordinate_crs=None or use the standard default.")
        horizontal_units = horizontal_units or "km"
        if horizontal_units not in ("km", "m"):
            raise ValueError("Rotated horizontal_units must be 'km' or 'm'.")
        multiplier = 1000. if horizontal_units == "km" else 1.
        rotation_tm = _local_tm(central_meridian, scale_factor)
        theta = float(rotation_deg)
        if origin is None:
            if not {lon_col, lat_col} <= set(raw):
                raise ValueError("Cannot infer rotated origin: paired Longitude/Latitude are absent.")
            origin, fit = _inferred_rotated_origin(raw, x_col, y_col, multiplier,
                                                   (lon_col, lat_col), rotation_tm, theta)
            opts["origin_fit"] = fit
        if len(origin) != 2:
            raise ValueError("origin must contain exactly two coordinates.")
        origin_source = CRS.from_user_input(origin_crs)
        origin_tx = Transformer.from_crs(origin_source, rotation_tm, always_xy=True, force_over=True)
        rotation_origin = np.asarray(origin_tx.transform(*map(float, origin)), float)
        mode = "rotated"
        model_crs = rotation_tm
        opts["origin"] = tuple(map(float, origin))
        opts["coordinate_crs"] = None
        hx, hy = data[x_col].to_numpy(float)*multiplier, data[y_col].to_numpy(float)*multiplier
        a = math.radians(theta)
        east = rotation_origin[0]-math.cos(a)*hx-math.sin(a)*hy
        north = rotation_origin[1]-math.sin(a)*hx+math.cos(a)*hy
        xy = np.column_stack((east, north))
    else:
        if coordinate_crs is None:
            raise ValueError("A non-rotated CSV model requires coordinate_crs.")
        source_crs = CRS.from_user_input(coordinate_crs)
        model_crs = _meter_crs(interpolation_crs or coordinate_crs, "interpolation_crs")
        if source_crs.is_geographic:
            if horizontal_units not in (None, "deg"):
                raise ValueError("Geographic longitude/latitude requires degree coordinates.")
            hx, hy = data[x_col].to_numpy(float), data[y_col].to_numpy(float)
            hx = float(central_meridian)+((hx-float(central_meridian)+180.)%360.-180.)
        else:
            if horizontal_units not in (None, "m", "km"):
                raise ValueError("Projected coordinates must be metres or kilometres.")
            scale = 1000. if horizontal_units == "km" else 1.
            hx, hy = data[x_col].to_numpy(float)*scale, data[y_col].to_numpy(float)*scale
        tx = Transformer.from_crs(source_crs, model_crs, always_xy=True, force_over=True)
        east, north = tx.transform(hx, hy)
        xy = np.column_stack((east, north))
        if source_crs.is_projected and source_crs == model_crs:
            mode = "rectilinear"
    horizontal_src = data.loc[:, [x_col, y_col]].drop_duplicates().sort_values([y_col, x_col])
    horizontal_idx = pd.MultiIndex.from_frame(horizontal_src)
    levels = np.sort(data[depth_col].unique())
    if len(data) != len(levels)*len(horizontal_src):
        raise ValueError("Every depth level must contain the same horizontal node set (no missing cells).")
    ordered = []
    for z in levels:
        sub = data.loc[data[depth_col] == z].set_index([x_col, y_col])
        if len(sub) != len(horizontal_idx) or not sub.index.isin(horizontal_idx).all():
            raise ValueError(f"Horizontal nodes differ at depth {z:g}.")
        ordered.append(sub.reindex(horizontal_idx))
    xy_src = pd.MultiIndex.from_frame(data.loc[:, [x_col,y_col]])
    # Map native horizontal nodes to metric x/y by source-row index. Both remain unique.
    unique_input_pairs = pd.MultiIndex.from_frame(data[[x_col, y_col]])
    first_idx = data.loc[~unique_input_pairs.duplicated()].set_index([x_col,y_col])
    pos = first_idx.index.get_indexer(horizontal_idx)
    metric_nodes = xy[np.flatnonzero(~unique_input_pairs.duplicated())][pos]
    anchor = np.floor(metric_nodes.min(axis=0)/1000.)*1000.
    nodes_local = metric_nodes-anchor
    if mode in ("rectilinear", "rotated"):
        # The rotated axes can be nonuniform and are stored in metres here.
        if mode == "rotated":
            scale = 1000. if horizontal_units == "km" else 1.
        else:
            scale = 1000. if horizontal_units == "km" else 1.
        x_axis = np.sort(data[x_col].unique().astype(float))*scale
        y_axis = np.sort(data[y_col].unique().astype(float))*scale
        if len(horizontal_src) != len(x_axis)*len(y_axis):
            if mode == "rotated":
                raise ValueError("Rotated local x/y coordinates must form a complete rectilinear grid.")
            mode = "triangulated"
    if mode == "triangulated":
        tri = Delaunay(metric_nodes)
        arr_shape = (len(levels), len(horizontal_src))
    else:
        arr_shape = (len(levels), len(y_axis), len(x_axis))
    values = {}
    for key, column in names.items():
        if column is None:
            continue
        arr = np.stack([frame[column].to_numpy(float) for frame in ordered], axis=0)
        if mode != "triangulated":
            # Nodes are sorted by y then x, so reshaping preserves source values.
            arr = arr.reshape(arr_shape)
        values[key] = arr * (vscale if key in ("vp", "vs") else dscale if key == "rho" else 1.)
    if mode == "triangulated":
        dists = cKDTree(metric_nodes).query(metric_nodes, k=2)[0][:, 1]
        display_spacing = float(np.clip(np.median(dists)/2., 1500., 10000.))
    else:
        display_spacing = float(np.clip(min(np.median(np.diff(x_axis)), np.median(np.diff(y_axis)))/2.,
                                        1500., 10000.))
    model = VelocityModel3D(source=raw.copy(), options=opts, source_path=source_path,
                            values=values, depth=depth, interpolation_mode=mode, model_crs=model_crs,
                            _anchor=anchor, _xy_source_nodes=nodes_local, _x_axis=x_axis,
                            _y_axis=y_axis, _tri=tri, _rotation=theta,
                            _rotation_origin=rotation_origin, _rotation_tm=rotation_tm,
                            _source_hash=_hash_table(raw), _node_spacing_m=display_spacing,
                            receiver_depth_mode=receiver_depth_mode)
    return model


__all__ = ["VelocityModel3D", "build_velocity_model", "load_velocity_model"]
