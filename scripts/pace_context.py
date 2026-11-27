"""Satellite context: chlorophyll-a from NASA PACE OCI Level-2 for the study region.

1) Download (needs a free NASA Earthdata account):
     python scripts/pace_context.py download --start 2025-06-01 --end 2025-06-30
2) Summarise every granule in data/pace/ and draw a map of the clearest one:
     python scripts/pace_context.py summarise
Writes results/pace_chl_summary.csv and results/figures/pace_chl_map.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from plankton import pace  # noqa: E402
from plankton.utils import ROOT, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["download", "summarise"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--dir", default=str(ROOT / "data/pace"))
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    bbox = cfg["pace"]["bbox"]

    if args.action == "download":
        files = pace.search_and_download(bbox, args.start, args.end, args.dir, max_granules=args.max)
        print(f"Downloaded {len(files)} granules to {args.dir}")
        return

    rows, best = [], None
    for f in sorted(Path(args.dir).glob("*.nc")):
        lat, lon, chl = pace.read_l2(f, "chlor_a")
        st = pace.subset_stats(lat, lon, chl, bbox)
        rows.append({"granule": f.name, **st})
        print(rows[-1])
        if st.get("n_pixels", 0) and (best is None or st["n_pixels"] > best[0]):
            best = (st["n_pixels"], f, lat, lon, chl)
    res = Path(cfg["results_dir"])
    (res / "figures").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(res / "pace_chl_summary.csv", index=False)
    if best:
        pace.plot_map(best[2], best[3], best[4], bbox, f"PACE OCI L2 chlor_a\n{best[1].name}",
                      res / "figures" / "pace_chl_map.png")
        print("Map saved to results/figures/pace_chl_map.png")
    else:
        print("No clear-sky pixels in the region for these granules - try another date range.")


if __name__ == "__main__":
    main()
