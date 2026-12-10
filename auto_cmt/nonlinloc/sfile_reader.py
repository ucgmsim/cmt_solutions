"""Small, lazy reader for native SW4/NZCVM HDF5 sfiles (Python >= 3.10).

Material arrays are (x_grid, y_grid, k): x_grid points along the declared
azimuth, y_grid points 90 degrees clockwise from it, and z is positive down.
The attached NZCVM writer transposes its original (east, north, k) arrays
before writing; do NOT transpose them again here. Within each material block
k is uniformly spaced between its two stored, potentially curved interfaces.

All distances are metres, velocities m/s, density kg/m^3, and Q dimensionless.
An sfile does not contain a CRS. Supply the generation CRS explicitly when
using geographic coordinates or rebasing a crop (EPSG:2193 for this project).
No dependency on the NZCVM generator, xarray, dask, or ttcrpy is required.
If the generator used terrain flattening, the stored z is nominal solver z;
the sfile alone cannot reconstruct physical coordinates that were omitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import json
import hashlib
import math
import os
import shutil
import uuid

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

FIELDS = {"vp": "Cp", "vs": "Cs", "rho": "Rho", "qp": "Qp", "qs": "Qs"}
ORIGIN = "Origin longitude, latitude, azimuth"
DEPTH = "Min, max depth"
SPACING = "Finest horizontal grid spacing"


def _key(name: str) -> str:
    """Normalise a short or native SFile material-field name."""
    for short, native in FIELDS.items():
        if name.lower() in (short, native.lower()):
            return short
    raise KeyError(f"Unknown field {name!r}; choose {tuple(FIELDS)}")


def _plain(value):
    """Convert a NumPy scalar/array or bytes into a JSON-friendly Python value."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode()
    return value


@dataclass(frozen=True)
class GridInfo:
    """Native material-block metadata (node counts and horizontal spacing)."""
    index: int
    name: str
    shape: tuple[int, int, int]
    h_m: float
    fields: tuple[str, ...]

    @property
    def extent_xy_m(self) -> tuple[float, float]:
        """Block width in SW4 x/y metres, measured between extreme nodes."""
        return ((self.shape[0] - 1) * self.h_m,
                (self.shape[1] - 1) * self.h_m)


class SFile:
    """Read an sfile through a context manager; material volumes stay on disk."""

    def __init__(self, path: str | Path, *, crs=None):
        """Open a native SW4 HDF5 SFile without reading the material volumes.

        Parameters
        ----------
        path : str or pathlib.Path
            Existing SFile on a local or mounted filesystem. The reader never
            modifies the source model.
        crs : str or pyproj-compatible CRS, optional
            Projected generation CRS with metre units, such as ``EPSG:2193``
            for this NZCVM. Required for geographic coordinate transforms
            when the model lacks CRS metadata; a wrong CRS misplaces stations.

        Notes
        -----
        Use ``with SFile(path, crs=...) as model`` to close the HDF5 handle.
        Geometry/schema validation reads interface metadata, not the complete
        3D Vp/Vs arrays. ``validate(scan=True)`` optionally scans all materials.
        """
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"SW4 SFile does not exist: {self.path}")
        if not h5py.is_hdf5(self.path):
            raise ValueError(f"Not a native HDF5 SFile: {self.path}")
        self._file = h5py.File(self.path, "r")
        self._surface_cache = {}
        try:
            for name in ("Material_model", "Z_interfaces"):
                if name not in self._file:
                    raise ValueError(f"Missing native SW4 group {name!r}")
            for name in (ORIGIN, DEPTH, "Attenuation", "ngrids"):
                if name not in self._file.attrs:
                    raise ValueError(f"Missing native SW4 attribute {name!r}")
            self.origin_lon, self.origin_lat, self.azimuth_deg = map(
                float, self._file.attrs[ORIGIN])
            self.crs = crs if crs is not None else self._file.attrs.get("crs")
            names = sorted(self._file["Material_model"],
                           key=lambda s: int(s.rsplit("_", 1)[1]))
            self.grids = []
            for i, name in enumerate(names):
                group = self._file[f"Material_model/{name}"]
                self.grids.append(GridInfo(
                    i, name, tuple(group["Cp"].shape),
                    float(group.attrs["Horizontal grid size"]),
                    tuple(k for k, native in FIELDS.items() if native in group)))
            self.validate(scan=False)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        """Return the reader for ``with``-managed HDF5 access."""
        return self

    def __exit__(self, *_):
        """Close the HDF5 file when leaving the context manager."""
        self.close()

    def close(self):
        """Release the HDF5 handle and cached interpolated interfaces."""
        self._surface_cache.clear()
        self._file.close()

    @property
    def extent_xy_m(self):
        """Full horizontal SW4 domain extent (x, y), in metres."""
        return self.grids[0].extent_xy_m

    @property
    def attrs(self):
        """File-level HDF5 attributes converted to plain Python types."""
        return {k: _plain(v) for k, v in self._file.attrs.items()}

    def info(self) -> dict:
        """Summarise model geometry, CRS and material-block metadata."""
        return {
            "path": str(self.path), "crs": str(self.crs),
            "origin_lon_lat_azimuth": [self.origin_lon, self.origin_lat,
                                       self.azimuth_deg],
            "extent_xy_m": list(self.extent_xy_m),
            "depth_bounds_m": _plain(self._file.attrs[DEPTH]),
            "attenuation": int(self._file.attrs["Attenuation"]),
            "grids": [{"name": g.name, "shape": list(g.shape), "h_m": g.h_m,
                       "fields": list(g.fields)} for g in self.grids],
        }

    def read(self, field: str, *, grid: int = 0, selection=None) -> np.ndarray:
        """Read only a selected material hyperslab, in stored x/y/k order."""
        g = self.grids[grid]
        dataset = self._file[f"Material_model/{g.name}/{FIELDS[_key(field)]}"]
        return dataset[...] if selection is None else dataset[selection]

    def axes(self, grid: int = 0):
        """Return native x/y node axes in metres for material block ``grid``."""
        g = self.grids[grid]
        return (np.arange(g.shape[0]) * g.h_m,
                np.arange(g.shape[1]) * g.h_m)

    def interface(self, index: int, *, bounds_xy_m=None) -> np.ndarray:
        """Read an interface, optionally limited to the enclosing native x/y nodes."""
        data = self._file[f"Z_interfaces/z_values_{index}"]
        if bounds_xy_m is None:
            return data[...]
        xmin, xmax, ymin, ymax = map(float, bounds_xy_m)
        h = self.grids[max(0, index-1)].h_m
        lo, hi = np.array([xmin, ymin])/h, np.array([xmax, ymax])/h
        end = np.asarray(data.shape)-1
        if (not np.isfinite([lo, hi]).all() or np.any(lo > hi)
                or np.any(lo < -1e-8) or np.any(hi > end+1e-8)):
            raise ValueError(f"Interface {index} bounds must lie inside the SFile.")
        start = np.maximum(0, np.floor(lo+1e-8).astype(int))
        stop = np.minimum(end, np.ceil(hi-1e-8).astype(int))
        return data[start[0]:stop[0]+1, start[1]:stop[1]+1]

    def interface_extrema(self, index, bounds_xy_m):
        """Return minimum and maximum bilinear depth over a rectangle."""
        xmin, xmax, ymin, ymax = map(float, bounds_xy_m)
        values = self.interface(index, bounds_xy_m=bounds_xy_m)
        h = self.grids[max(0, index-1)].h_m
        x0, y0 = np.floor(np.array([xmin, ymin])/h+1e-8)*h
        x = x0+h*np.arange(values.shape[0])
        y = y0+h*np.arange(values.shape[1])
        # Bilinear extrema occur at the corners of each intersected cell.
        xx, yy = np.meshgrid(np.unique(x.clip(xmin, xmax)), np.unique(y.clip(ymin, ymax)),
                             indexing="ij")
        evaluate = RegularGridInterpolator((x, y), values, bounds_error=False, fill_value=None)
        depth = evaluate((xx, yy))
        return float(depth.min()), float(depth.max())

    def _surface(self, index: int, xy: np.ndarray) -> np.ndarray:
        """Bilinearly interpolate one stored material-interface depth (metres).

        Input ``xy`` is an ``(n, 2)`` array in native SW4 model metres.
        Interpolators are cached, but no 3D material volume is loaded.
        """
        if index not in self._surface_cache:
            array = self.interface(index)
            h = self.grids[max(0, index - 1)].h_m
            self._surface_cache[index] = RegularGridInterpolator(
                (np.arange(array.shape[0]) * h, np.arange(array.shape[1]) * h),
                array, bounds_error=False, fill_value=np.nan)
        return self._surface_cache[index](np.asarray(xy, dtype=float))

    def surface_z(self, xy) -> np.ndarray:
        """Interpolate terrain-interface z (metres, positive down) at SW4 x/y."""
        return self._surface(0, np.atleast_2d(xy))

    def _column_values(self, field: str, grid: int, x: float, y: float):
        """Return the native vertical nodes of a bilinearly interpolated column.

        Parameters are an SFile field name, material-block index and native
        SW4 x/y in metres. Values retain the material field's stored units.
        """
        g = self.grids[grid]
        if not (0 <= x <= g.extent_xy_m[0] and 0 <= y <= g.extent_xy_m[1]):
            raise ValueError("Profile location is outside the model")
        i = min(int(x // g.h_m), g.shape[0] - 2)
        j = min(int(y // g.h_m), g.shape[1] - 2)
        a, b = x / g.h_m - i, y / g.h_m - j
        v = self.read(field, grid=grid,
                      selection=(slice(i, i + 2), slice(j, j + 2), slice(None)))
        return ((1-a)*(1-b)*v[0, 0] + a*(1-b)*v[1, 0]
                + (1-a)*b*v[0, 1] + a*b*v[1, 1])

    def profile(self, x_m: float, y_m: float,
                fields: Iterable[str] | None = None) -> dict:
        """Return the nodal vertical profile, retaining both sides of interfaces.

        Repeated z at a material discontinuity is intentional. Geometry is
        interpolated bilinearly and material values are sampled at native k.
        """
        fields = self.grids[0].fields if fields is None else tuple(_key(k) for k in fields)
        result = {k: [] for k in ("z_m", "depth_below_surface_m", "grid", *fields)}
        xy = np.array([[x_m, y_m]])
        surface = float(self._surface(0, xy)[0])
        for g in self.grids:
            top = float(self._surface(g.index, xy)[0])
            bottom = float(self._surface(g.index + 1, xy)[0])
            z = np.linspace(top, bottom, g.shape[2])
            result["z_m"].append(z)
            result["depth_below_surface_m"].append(z - surface)
            result["grid"].append(np.full(z.size, g.index, dtype=int))
            for key in fields:
                result[key].append(self._column_values(key, g.index, x_m, y_m))
        return {k: np.concatenate(v) for k, v in result.items()}

    def sample(self, xyz_m, fields=("vp", "vs"), *, bounds_error=True) -> dict:
        """Trilinear sampling in x/y/normalized-k coordinates.

        Physical z is mapped using bilinearly interpolated interfaces. This
        describes the file geometry; it is not a promise of bitwise agreement
        with SW4 versions that choose their vertical stencil at a cell corner.
        No extrapolation above terrain or beyond the file is performed.
        """
        xyz = np.atleast_2d(np.asarray(xyz_m, dtype=float))
        if xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("xyz_m must be a finite (n,3) array")
        fields = tuple(_key(k) for k in fields)
        out = {key: np.full(len(xyz), np.nan) for key in fields}
        assigned = np.zeros(len(xyz), dtype=bool)
        xy, z = xyz[:, :2], xyz[:, 2]
        # At an exact material interface choose the upper block, like SW4.
        for g in self.grids:
            top = self._surface(g.index, xy)
            bottom = self._surface(g.index + 1, xy)
            use = (~assigned & np.isfinite(top) & np.isfinite(bottom)
                   & (z >= top - 1e-8) & (z <= bottom + 1e-8))
            ids = np.flatnonzero(use)
            if not len(ids):
                continue
            eta = np.clip((z[ids] - top[ids]) / (bottom[ids] - top[ids]), 0, 1)
            index = np.floor(xy[ids] / g.h_m).astype(int)
            index = np.minimum(index, np.array(g.shape[:2]) - 2)
            cells, groups = np.unique(index, axis=0, return_inverse=True)
            for cell_number, (i, j) in enumerate(cells):
                local = np.flatnonzero(groups == cell_number)
                target = ids[local]
                a, b = (xy[target] / g.h_m - (i, j)).T
                fk = eta[local] * (g.shape[2] - 1)
                k = np.minimum(np.floor(fk).astype(int), g.shape[2] - 2)
                c = fk - k
                for key in fields:
                    v = self.read(key, grid=g.index, selection=(
                        slice(i, i + 2), slice(j, j + 2), slice(None)))
                    lower = ((1-a)*(1-b)*v[0, 0, k] + a*(1-b)*v[1, 0, k]
                             + (1-a)*b*v[0, 1, k] + a*b*v[1, 1, k])
                    upper = ((1-a)*(1-b)*v[0, 0, k+1] + a*(1-b)*v[1, 0, k+1]
                             + (1-a)*b*v[0, 1, k+1] + a*b*v[1, 1, k+1])
                    out[key][target] = (1-c)*lower + c*upper
            assigned[ids] = True
        if bounds_error and not assigned.all():
            raise ValueError(f"{np.count_nonzero(~assigned)} points outside model/terrain")
        return out

    def horizontal_slice(self, field="vs", *, depth_m=0., bounds_xy_m=None,
                         spacing_m=None, row_chunk=24) -> dict:
        """Extract a physical-depth velocity/material slice using bounded HDF5 reads.

        The default ``spacing_m=None`` uses the SFile's finest native horizontal
        node spacing. ``spacing_m`` may instead be an integer multiple of that
        spacing (e.g. 1000 m for a 500 m model). Samples remain aligned to
        native nodes. The model is *not* read into memory as a 3D volume.

        Parameters
        ----------
        field : {'vp', 'vs', 'rho', 'qp', 'qs'}
            Material component to extract; units follow the original SFile.
        depth_m : float, default 0
            Constant physical z in metres, positive down from the model datum.
            This is *not* a terrain-following surface slice. Points above the
            stored surface, below the model, or outside material blocks are NaN.
        bounds_xy_m : (xmin, xmax, ymin, ymax) or None
            Requested rectangular footprint in SW4 x/y metres. Clipped to the
            model extent; returned nodes lie inside this footprint.
        spacing_m : float or None
            Horizontal sample spacing in metres; None uses the finest native
            spacing. Must be an integer multiple of that native spacing.
        row_chunk : int, default 24
            Number of output x-rows processed per hyperslab. Reduce this if
            large deep material blocks require too much temporary memory.

        Returns
        -------
        dict
            ``x_m`` and ``y_m``: aligned 1D axes in metres; ``values``:
            2D array ``(len(x_m), len(y_m))`` with original SFile units;
            ``field``, ``depth_m`` and ``spacing_m`` describe the slice.

        Notes
        -----
        Material interfaces vary with x/y and can have different horizontal
        spacings. Their depths are bilinearly interpolated before the appropriate
        material block and vertical interval are selected. The upper block wins
        at an exact interface, matching :meth:`sample`. Hyperslabs are read
        only for the necessary horizontal footprint and vertical intervals.
        """
        key = _key(field)
        depth = float(depth_m)
        if not np.isfinite(depth):
            raise ValueError("depth_m must be finite (positive down, metres).")
        h_native = min(g.h_m for g in self.grids)
        h = h_native if spacing_m is None else float(spacing_m)
        if (not np.isfinite(h) or h < h_native-1e-6 or
                not np.isclose(h / h_native, round(h / h_native), atol=1e-8, rtol=0.)):
            raise ValueError("spacing_m must be an integer multiple of the finest native SFile spacing.")
        row_chunk = int(row_chunk)
        if row_chunk < 1:
            raise ValueError("row_chunk must be a positive integer.")
        extent = np.asarray(self.extent_xy_m, dtype=float)
        bounds = (0., extent[0], 0., extent[1]) if bounds_xy_m is None else tuple(map(float, bounds_xy_m))
        if (len(bounds) != 4 or not np.isfinite(bounds).all() or
                bounds[0] >= bounds[1] or bounds[2] >= bounds[3]):
            raise ValueError("bounds_xy_m must be finite (xmin, xmax, ymin, ymax) with positive widths.")
        low = np.maximum(0., np.array([bounds[0], bounds[2]]))
        high = np.minimum(extent, [bounds[1], bounds[3]])
        if np.any(high < low):
            raise ValueError("bounds_xy_m is outside the model horizontal extent.")
        first = np.ceil(low/h-1e-9).astype(int)
        last = np.floor(high/h+1e-9).astype(int)
        if np.any(last < first):
            raise ValueError("No model-aligned nodes fall within bounds_xy_m.")
        x = h*np.arange(first[0], last[0]+1, dtype=float)
        y = h*np.arange(first[1], last[1]+1, dtype=float)
        values = np.full((len(x), len(y)), np.nan, dtype=np.float32)

        # Access interface hyperslabs through the public SFile.interface method.
        # Each interface has its own horizontal spacing (may differ from the
        # adjacent material block). Only the two-node bilinear stencil is read.
        def surface_at(index, xx, yy):
            gi = self.grids[max(0, index-1)]
            hs = gi.h_m
            # Clamp cells at the right/bottom model edge, as SFile.sample does.
            i = np.minimum(np.floor(xx/hs).astype(int), gi.shape[0]-2)
            j = np.minimum(np.floor(yy/hs).astype(int), gi.shape[1]-2)
            i = np.maximum(i, 0)
            j = np.maximum(j, 0)
            i0, i1 = int(i.min()), int(i.max())+1
            j0, j1 = int(j.min()), int(j.max())+1
            tile = self.interface(index, bounds_xy_m=(i0*hs, i1*hs, j0*hs, j1*hs))
            a = xx/hs-i
            b = yy/hs-j
            ii, jj = i-i0, j-j0
            return ((1.-a)*(1.-b)*tile[ii, jj] + a*(1.-b)*tile[ii+1, jj]
                    + (1.-a)*b*tile[ii, jj+1] + a*b*tile[ii+1, jj+1])

        for start in range(0, len(x), row_chunk):
            stop = min(start+row_chunk, len(x))
            xx, yy = np.meshgrid(x[start:stop], y, indexing="ij")
            assigned = np.zeros(xx.shape, dtype=bool)
            block = values[start:stop]
            for g in self.grids:
                top = surface_at(g.index, xx, yy)
                bottom = surface_at(g.index+1, xx, yy)
                use = (~assigned & np.isfinite(top) & np.isfinite(bottom)
                       & (bottom > top) & (depth >= top-1e-8)
                       & (depth <= bottom+1e-8))
                if not use.any():
                    continue
                # At a refinement boundary the first (shallower) block wins.
                eta = np.clip((depth-top[use])/(bottom[use]-top[use]), 0., 1.)
                k_float = eta*(g.shape[2]-1)
                k = np.minimum(np.floor(k_float).astype(int), g.shape[2]-2)
                c = k_float-k

                ii_full = np.minimum(np.floor(xx/g.h_m).astype(int), g.shape[0]-2)
                jj_full = np.minimum(np.floor(yy/g.h_m).astype(int), g.shape[1]-2)
                i = ii_full[use]
                j = jj_full[use]
                a = xx[use]/g.h_m-i
                b = yy[use]/g.h_m-j
                i0, i1 = int(i.min()), int(i.max())+1
                j0, j1 = int(j.min()), int(j.max())+1
                k0, k1 = int(k.min()), int(k.max())+1
                tile = self.read(key, grid=g.index, selection=(
                    slice(i0, i1+1), slice(j0, j1+1), slice(k0, k1+1)))
                i, j, k = i-i0, j-j0, k-k0
                lower = ((1.-a)*(1.-b)*tile[i, j, k]
                         + a*(1.-b)*tile[i+1, j, k]
                         + (1.-a)*b*tile[i, j+1, k]
                         + a*b*tile[i+1, j+1, k])
                upper = ((1.-a)*(1.-b)*tile[i, j, k+1]
                         + a*(1.-b)*tile[i+1, j, k+1]
                         + (1.-a)*b*tile[i, j+1, k+1]
                         + a*b*tile[i+1, j+1, k+1])
                block[use] = (1.-c)*lower+c*upper
                assigned[use] = True

        return {"x_m": x, "y_m": y, "values": values,
                "field": key, "depth_m": depth, "spacing_m": h}

    def cross_section(self, start_xy, end_xy, z_m, *, n_horizontal=121,
                      fields=("vs",)) -> dict:
        """Sample a vertical physical-z section along a straight SW4 x/y line.

        All input coordinates are metres. ``values[field]`` is organised as
        ``(n_z, n_horizontal)``. Samples above the surface remain NaN.
        """
        xy = np.linspace(start_xy, end_xy, int(n_horizontal))
        z = np.asarray(z_m, dtype=float)
        points = np.column_stack((np.repeat(xy, len(z), axis=0),
                                  np.tile(z, len(xy))))
        data = self.sample(points, fields=fields, bounds_error=False)
        return {"distance_m": np.linspace(0, np.linalg.norm(xy[-1]-xy[0]), len(xy)),
                "z_m": z, "xy_m": xy,
                "values": {k: v.reshape(len(xy), len(z)).T for k, v in data.items()}}

    def rectilinear(self, x_m, y_m, z_m, *, fields=("vp", "vs"), batch_size=20000):
        """Sample a regular physical-z grid, useful for a later ttcrpy adapter.

        Values outside solid model coverage are NaN; do not replace these by
        zero slowness. No ray tracer is imported or run by this method.
        """
        axes = tuple(np.asarray(a, dtype=float) for a in (x_m, y_m, z_m))
        if any(a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0) for a in axes):
            raise ValueError("Axes must be strictly increasing 1-D arrays")
        shape = tuple(len(a) for a in axes)
        size = math.prod(shape)
        fields = tuple(_key(k) for k in fields)
        values = {k: np.empty(size) for k in fields}
        for start in range(0, size, batch_size):
            stop = min(start + batch_size, size)
            inds = np.unravel_index(np.arange(start, stop), shape)
            points = np.column_stack([a[ind] for a, ind in zip(axes, inds)])
            sampled = self.sample(points, fields, bounds_error=False)
            for k in fields:
                values[k][start:stop] = sampled[k]
        return {"x_m": axes[0], "y_m": axes[1], "z_m": axes[2],
                "values": {k: v.reshape(shape) for k, v in values.items()}}

    def _projection(self):
        """Build WGS84/projected transforms using the declared model CRS.

        SW4 x/y is a rotation of the model's projected east/north axes; this
        helper does not infer a CRS from earthquake or station coordinates.
        """
        if self.crs is None:
            raise ValueError("Supply the generation CRS, e.g. crs='EPSG:2193'")
        from pyproj import CRS, Transformer
        crs = CRS.from_user_input(self.crs)
        if not crs.is_projected or any(a.unit_name != "metre" for a in crs.axis_info):
            raise ValueError("The model CRS must be projected in metres")
        forward = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        inverse = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        return crs, forward, inverse

    def grid_to_lonlat(self, x_m, y_m):
        """Convert SW4 horizontal x/y metres to WGS84 longitude/latitude."""
        _, forward, inverse = self._projection()
        e0, n0 = forward.transform(self.origin_lon, self.origin_lat)
        a = np.deg2rad(self.azimuth_deg)
        x, y = np.broadcast_arrays(np.asarray(x_m), np.asarray(y_m))
        return inverse.transform(e0 + x*np.sin(a) + y*np.cos(a),
                                 n0 + x*np.cos(a) - y*np.sin(a))

    def lonlat_to_grid(self, lon, lat):
        """Convert WGS84 longitude/latitude to SW4 horizontal x/y metres."""
        _, forward, _ = self._projection()
        e0, n0 = forward.transform(self.origin_lon, self.origin_lat)
        e, n = forward.transform(lon, lat)
        e, n = np.asarray(e)-e0, np.asarray(n)-n0
        a = np.deg2rad(self.azimuth_deg)
        return e*np.sin(a) + n*np.cos(a), e*np.cos(a) - n*np.sin(a)

    def true_azimuth(self, x_m, y_m):
        """True-north bearing of grid x at each requested location."""
        from pyproj import Proj
        crs, _, _ = self._projection()
        lon, lat = self.grid_to_lonlat(x_m, y_m)
        convergence = Proj(crs).get_factors(lon, lat).meridian_convergence
        return (self.azimuth_deg + np.asarray(convergence)) % 360

    def crop(self, output: str | Path, bounds_xy_m, *, padding_m=0,
             overwrite=False, reuse_existing=False, slab_target_mb=16) -> dict:
        """Crop horizontally, retaining vertical nodes and all refinements.

        bounds=(xmin,xmax,ymin,ymax), in this file's grid coordinates. Expand
        to the coarsest common node spacing so every material grid/interface
        has the SAME new origin. Rebase its geographic origin using the CRS.
        No silent clipping, resampling, vertical truncation, or field editing.
        """
        output = Path(output).expanduser().resolve()
        if output == self.path:
            raise ValueError("Crop must be written to a new file")
        if output.exists() and not overwrite and not reuse_existing:
            raise FileExistsError(output)
        xmin, xmax, ymin, ymax = map(float, bounds_xy_m)
        if padding_m < 0 or xmin >= xmax or ymin >= ymax:
            raise ValueError("Require ordered bounds and nonnegative padding")
        h = max(g.h_m for g in self.grids)
        if any(not np.isclose(h/g.h_m, round(h/g.h_m)) for g in self.grids):
            raise ValueError("Crop requires integer nested horizontal spacings")
        lower = np.floor((np.array([xmin, ymin])-padding_m)/h)*h
        upper = np.ceil((np.array([xmax, ymax])+padding_m)/h)*h
        if np.any(lower < 0) or np.any(upper > np.array(self.extent_xy_m)+1e-6):
            raise ValueError("Requested crop/padding extends beyond the source file")
        lon, lat = self.grid_to_lonlat(*lower)
        offset = tuple(float(v) for v in lower)
        source_stat = self.path.stat()
        identity = {"path": str(self.path), "size": source_stat.st_size,
                    "mtime_ns": source_stat.st_mtime_ns, "crs": str(self.crs),
                    "lower": lower.tolist(), "upper": upper.tolist()}
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        report = {"path": str(output), "parent_offset_xy_m": list(offset),
                  "bounds_parent_xy_m": [lower[0], upper[0], lower[1], upper[1]],
                  "extent_xy_m": (upper-lower).tolist()}
        if output.exists() and reuse_existing:
            with SFile(output, crs=self.crs) as previous:
                if previous.attrs.get("crop_signature") == signature:
                    return {**report, "reused": True}
        if output.exists() and not overwrite:
            raise FileExistsError("Existing crop does not match source/bounds; use a new path")
        temp = output.with_name(output.name + f".{uuid.uuid4().hex[:8]}.partial")
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with h5py.File(temp, "w") as out:
                out.attrs.update(self._file.attrs)
                out.attrs[ORIGIN] = np.array([lon, lat, self.azimuth_deg], dtype="f8")
                out.attrs["crs"] = str(self.crs)
                out.attrs["parent_offset_xy_m"] = lower
                out.attrs["parent_file"] = str(self.path)
                out.attrs["crop_signature"] = signature
                for root_name in self._file:
                    if root_name not in ("Material_model", "Z_interfaces"):
                        self._file.copy(root_name, out)
                materials = out.create_group("Material_model")
                materials.attrs.update(self._file["Material_model"].attrs)
                for g in self.grids:
                    src_group = self._file[f"Material_model/{g.name}"]
                    dst_group = materials.create_group(g.name)
                    dst_group.attrs.update(src_group.attrs)
                    i0, j0 = np.rint(lower/g.h_m).astype(int)
                    i1, j1 = np.rint(upper/g.h_m).astype(int) + 1
                    for name, src in src_group.items():
                        if not isinstance(src, h5py.Dataset) or src.shape != g.shape:
                            src_group.copy(name, dst_group)
                            continue
                        shape = (int(i1-i0), int(j1-j0), g.shape[2])
                        chunks = tuple(min(n, c) for n, c in zip(shape, src.chunks or (32,32,32)))
                        dst = dst_group.create_dataset(name, shape=shape, dtype=src.dtype,
                                                       chunks=chunks)
                        dst.attrs.update(src.attrs)
                        rows = max(1, int(slab_target_mb*2**20 /
                                          (shape[1]*shape[2]*src.dtype.itemsize)))
                        for start in range(0, shape[0], rows):
                            stop = min(start+rows, shape[0])
                            dst[start:stop] = src[i0+start:i0+stop, j0:j1, :]
                surfaces = out.create_group("Z_interfaces")
                surfaces.attrs.update(self._file["Z_interfaces"].attrs)
                extrema = []
                for k in range(len(self.grids)+1):
                    gi = self.grids[max(0, k-1)]
                    i0, j0 = np.rint(lower/gi.h_m).astype(int)
                    i1, j1 = np.rint(upper/gi.h_m).astype(int)+1
                    src = self._file[f"Z_interfaces/z_values_{k}"]
                    values = src[i0:i1, j0:j1]
                    dst = surfaces.create_dataset(f"z_values_{k}", data=values)
                    dst.attrs.update(src.attrs)
                    extrema.append((float(np.nanmin(values)), float(np.nanmax(values))))
                out.attrs[DEPTH] = [extrema[0][0], extrema[-1][1]]
            with SFile(temp, crs=self.crs) as check:
                check.validate(scan=False)
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
        return {**report, "reused": False}

    def edit_copy(self, output, transforms: dict[str, Callable], *, overwrite=False):
        """Copy then transform selected material fields in bounded memory.

        Example: transforms={'vs': lambda values: np.maximum(values, 500)}.
        The source stays read-only. Values must retain shape, remain finite,
        and remain positive. Physical consistency between fields is the
        caller's responsibility and is checked before committing the copy.
        """
        output = Path(output).expanduser().resolve()
        if output == self.path:
            raise ValueError("Use a new output path")
        if output.exists() and not overwrite:
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name(output.name+f".{uuid.uuid4().hex[:8]}.partial")
        try:
            shutil.copyfile(self.path, temp)
            with h5py.File(temp, "r+") as out:
                for g in self.grids:
                    for field, transform in transforms.items():
                        ds = out[f"Material_model/{g.name}/{FIELDS[_key(field)]}"]
                        for selection in _slabs(ds.shape, ds.dtype.itemsize):
                            before = ds[selection]
                            after = np.asarray(transform(before.copy()), dtype=ds.dtype)
                            if after.shape != before.shape or not np.isfinite(after).all() or np.any(after <= 0):
                                raise ValueError(f"Invalid transformed {field} values")
                            ds[selection] = after
                out.attrs["edited_from"] = str(self.path)
                out.attrs["edited_fields"] = json.dumps(list(transforms))
            with SFile(temp, crs=self.crs) as check:
                check.validate(scan=True)
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
        return output

    def validate(self, *, scan=False) -> dict:
        """Check schema/geometry, optionally scan material values in slabs."""
        if not self.grids or len(self.grids) != int(self._file.attrs["ngrids"]):
            raise ValueError("ngrids does not match material blocks")
        expected = self.extent_xy_m
        stats = {}
        attenuation = int(self._file.attrs["Attenuation"])
        for g in self.grids:
            if len(g.shape) != 3 or min(g.shape) < 2 or g.h_m <= 0:
                raise ValueError(f"Invalid grid {g.name}")
            if not np.allclose(g.extent_xy_m, expected, atol=1e-4, rtol=1e-8):
                raise ValueError("Material grids must share a horizontal footprint")
            group = self._file[f"Material_model/{g.name}"]
            required = ("vp", "vs", "rho", "qp", "qs") if attenuation else ("vp", "vs", "rho")
            if any(k not in g.fields for k in required):
                raise ValueError(f"Missing components in {g.name}")
            if int(group.attrs["Number of components"]) != len(g.fields):
                raise ValueError(f"Incorrect component count in {g.name}")
            for key in g.fields:
                if group[FIELDS[key]].shape != g.shape:
                    raise ValueError(f"Component shapes differ in {g.name}")
            for interface_index in (g.index, g.index+1):
                owner = self.grids[max(0, interface_index-1)]
                ds = self._file[f"Z_interfaces/z_values_{interface_index}"]
                if ds.shape != owner.shape[:2]:
                    raise ValueError(f"Wrong dimensions for interface {interface_index}")
            # Surface arrays are small relative to 3-D material volumes.
            x, y = self.axes(g.index)
            for i in range(0, len(x), 128):
                xx, yy = np.meshgrid(x[i:i+128], y, indexing="ij")
                xy = np.column_stack((xx.ravel(), yy.ravel()))
                top = self._surface(g.index, xy)
                bottom = self._surface(g.index+1, xy)
                if not (np.isfinite(top).all() and np.isfinite(bottom).all()
                        and np.all(bottom > top)):
                    raise ValueError(f"Crossed/invalid interfaces in {g.name}")
            if scan:
                stats[g.name] = {}
                for key in g.fields:
                    ds = group[FIELDS[key]]
                    lo, hi = math.inf, -math.inf
                    for selection in _slabs(ds.shape, ds.dtype.itemsize):
                        values = ds[selection]
                        if not np.isfinite(values).all() or np.any(values <= 0):
                            raise ValueError(f"Nonpositive/nonfinite {g.name}/{key}")
                        lo, hi = min(lo, float(values.min())), max(hi, float(values.max()))
                    stats[g.name][key] = {"min": lo, "max": hi}
                for selection in _slabs(g.shape, 4):
                    vp = group["Cp"][selection]
                    vs = group["Cs"][selection]
                    if np.any(vp <= np.sqrt(4/3)*vs):
                        raise ValueError(f"Nonpositive bulk modulus in {g.name}")
        return {"valid": True, "scanned_materials": bool(scan), "statistics": stats}


def _slabs(shape, itemsize, target_mb=16):
    """Yield consecutive x-slices that bound temporary 3D array memory."""
    rows = max(1, int(target_mb*2**20 / (shape[1]*shape[2]*itemsize)))
    for i in range(0, shape[0], rows):
        yield (slice(i, min(i+rows, shape[0])), slice(None), slice(None))


def bounds_around_points(xy_m, *, padding_m=0):
    """Return padded (xmin, xmax, ymin, ymax) for finite SW4 x/y points in metres."""
    xy = np.atleast_2d(np.asarray(xy_m, dtype=float))
    if xy.shape[1] != 2 or not np.isfinite(xy).all() or padding_m < 0:
        raise ValueError("Need finite (n,2) coordinates and nonnegative padding")
    lo, hi = xy.min(axis=0)-padding_m, xy.max(axis=0)+padding_m
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]))


def write_layered_sfile(path, layers, *, extent_xy_m=(80000., 80000.), h_m=1000.,
                        origin_lon_lat=(173., -43.), azimuth_deg=0.,
                        crs="EPSG:2193", overwrite=False):
    """Create a compact native sfile for a known horizontally layered model.

    Each layer is a dict with bottom_m, vp, vs, rho and optional qp/qs. Layers
    have nested h,2h,4h,... grids and exact flat material interfaces. Constant
    HDF5 fill values keep this synthetic fixture compact on disk.
    """
    path = Path(path).expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    layers = list(layers)
    if not layers:
        raise ValueError("Provide at least one layer")
    previous = 0.
    coarse = h_m*2**(len(layers)-1)
    extent = np.asarray(extent_xy_m, dtype=float)
    if h_m <= 0 or np.any(extent <= 0) or not np.allclose(extent/coarse, np.rint(extent/coarse)):
        raise ValueError("Extent must be a positive multiple of coarsest spacing")
    for layer in layers:
        if layer["bottom_m"] <= previous:
            raise ValueError("Layer bottoms must be increasing and positive")
        if any(layer[k] <= 0 for k in ("vp", "vs", "rho")):
            raise ValueError("Layer properties must be positive")
        previous = layer["bottom_m"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs[ORIGIN] = np.array([*origin_lon_lat, azimuth_deg], dtype="f8")
        f.attrs[DEPTH] = np.array([0., layers[-1]["bottom_m"]], dtype="f8")
        f.attrs["Attenuation"] = np.int32(1)
        f.attrs["ngrids"] = np.int32(len(layers))
        f.attrs[SPACING] = np.float64(h_m)
        f.attrs["crs"] = str(crs)
        materials, surfaces = f.create_group("Material_model"), f.create_group("Z_interfaces")
        top = 0.
        for i, layer in enumerate(layers):
            h = h_m*2**i
            shape = (*tuple(np.rint(extent/h).astype(int)+1),
                     max(2, int(round((layer["bottom_m"]-top)/h))+1))
            group = materials.create_group(f"grid_{i}")
            group.attrs["Horizontal grid size"] = np.float64(h)
            group.attrs["Number of components"] = np.int32(5)
            for key, native in FIELDS.items():
                value = layer.get(key, 300. if key == "qp" else 150.)
                group.create_dataset(native, shape=shape, dtype="f4", fillvalue=float(value),
                                     chunks=tuple(min(n, 32) for n in shape))
            if i == 0:
                surfaces.create_dataset("z_values_0", shape=shape[:2], dtype="f4", fillvalue=0.)
            surfaces.create_dataset(f"z_values_{i+1}", shape=shape[:2], dtype="f4",
                                    fillvalue=float(layer["bottom_m"]))
            top = layer["bottom_m"]
    return path


def integrate_ray_path(model: SFile, xyz_m, *, phase="S", max_step_m=None) -> dict:
    """Integrate t and t* along a supplied path; this does not find the ray.

    t*=integral ds/(v Q), Q_effective=t/t*. Q is evaluated as stored: the
    NZCVM sfile writer does not export alpha/frequency-dependent Q metadata.
    """
    xyz = np.asarray(xyz_m, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.isfinite(xyz).all():
        raise ValueError("Supply at least two finite path vertices")
    if phase.upper() not in ("P", "S"):
        raise ValueError("phase must be P or S")
    step = min(g.h_m for g in model.grids)/2 if max_step_m is None else float(max_step_m)
    if step <= 0:
        raise ValueError("max_step_m must be positive")
    mids, lengths = [], []
    for a, b in zip(xyz[:-1], xyz[1:]):
        length = float(np.linalg.norm(b-a))
        if length == 0:
            continue
        count = max(1, int(math.ceil(length/step)))
        mids.append(a + ((np.arange(count)+0.5)/count)[:, None]*(b-a))
        lengths.append(np.full(count, length/count))
    if not mids:
        raise ValueError("Path length must be positive")
    vkey, qkey = ("vp", "qp") if phase.upper() == "P" else ("vs", "qs")
    values = model.sample(np.concatenate(mids), (vkey, qkey))
    ds = np.concatenate(lengths)
    if np.any(values[vkey] <= 0) or np.any(values[qkey] <= 0):
        raise ValueError("Velocity and Q must be positive along the path")
    dt = ds/values[vkey]
    t, tstar = float(dt.sum()), float((dt/values[qkey]).sum())
    return {"length_m": float(ds.sum()), "time_s": t, "tstar_s": tstar,
            "q_effective": t/tstar, "phase": phase.upper()}
