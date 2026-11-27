"""NASA PACE OCI Level-2 ocean-colour context layer.

OCI L2 files are NetCDF-4 with groups:
    geophysical_data/  chlor_a, Rrs_*, ... (BGC product) or
                       prococcus_moana, syncoccus_moana, picoeuk_moana (MOANA product)
    navigation_data/   latitude, longitude
L2 products are on the swath grid (number_of_lines x pixels_per_line), not a
regular lat/lon grid, so we subset by masking with the navigation arrays.

Granules can be searched and downloaded with `earthaccess` (needs a free NASA
Earthdata login), short names e.g. PACE_OCI_L2_BGC and PACE_OCI_L2_MOANA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def search_and_download(bbox, start: str, end: str, out_dir: str, short_name="PACE_OCI_L2_BGC",
                        max_granules: int = 5):
    import earthaccess

    earthaccess.login(strategy="interactive", persist=True)
    results = earthaccess.search_data(short_name=short_name, bounding_box=tuple(
        (bbox[0], bbox[2], bbox[1], bbox[3])), temporal=(start, end), count=max_granules)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return earthaccess.download(results, out_dir)


def read_l2(path: str | Path, product: str = "chlor_a"):
    """Return (lat, lon, values) arrays with fill values and flagged pixels set to NaN."""
    import xarray as xr

    geo = xr.open_dataset(path, group="geophysical_data")
    nav = xr.open_dataset(path, group="navigation_data")
    vals = geo[product].values.astype("float64")
    lat = nav["latitude"].values
    lon = nav["longitude"].values
    vals[~np.isfinite(vals)] = np.nan
    return lat, lon, vals


def subset_stats(lat, lon, vals, bbox) -> dict:
    lon_min, lon_max, lat_min, lat_max = bbox
    m = (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max) & np.isfinite(vals)
    v = vals[m]
    if v.size == 0:
        return {"n_pixels": 0}
    return {"n_pixels": int(v.size), "mean": float(np.mean(v)), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "log10_mean": float(np.mean(np.log10(np.clip(v, 1e-3, None))))}


def plot_map(lat, lon, vals, bbox, title, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    lon_min, lon_max, lat_min, lat_max = bbox
    m = (lon >= lon_min - 1) & (lon <= lon_max + 1) & (lat >= lat_min - 1) & (lat <= lat_max + 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(lon[m], lat[m], c=vals[m], s=1, cmap="viridis",
                    norm=LogNorm(vmin=0.05, vmax=20), rasterized=True)
    ax.add_patch(plt.Rectangle((lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                               fill=False, ec="red", lw=1.5))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, label="chlor_a (mg m$^{-3}$)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
