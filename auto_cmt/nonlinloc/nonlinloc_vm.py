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
from scipy.spatial import Delaunay

_GEO = CRS.from_epsg(4326)


@dataclass
class VelocityModel3D:
    """An interpolatable CSV/DataFrame velocity model compatible with NonLinLoc.

    Public x/y coordinates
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


