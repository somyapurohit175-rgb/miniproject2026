"""Rebuild data/processed/spatial_hotspots.json from the saved 64x64 patches.

Faithful, notebook-free port of the hotspot step in ml/03b_anomaly_hotspots.ipynb
(Somya's code; /ml is not modified). Causal robust Z on NDCI/NDTI over trailing
water pixels -> connected clusters (>=3 px) -> severity + WGS84 centroid inside the
lake polygon. Run from repo root:  python scripts/build_hotspots.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
LAKES = ["bellandur", "hussain_sagar", "yamuna_okhla", "sukhna"]
TRAILING_WINDOW, MIN_HISTORY, ANOMALY_THRESHOLD, TRAIN_REF_DATES = 5, 3, 2.0, 24


def load_polys(p: Path):
    out = []
    for f in json.loads(p.read_text(encoding="utf-8"))["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            out.append((MplPath(poly[0]), [MplPath(h) for h in poly[1:]]))
    return out


def inside(lon, lat, polys):
    return any(e.contains_point((lon, lat)) and not any(h.contains_point((lon, lat)) for h in hs) for e, hs in polys)


def px2geo(r, c, b, h=64, w=64):
    x0, y0, x1, y1 = b
    return x0 + (c + .5) * (x1 - x0) / w, y1 - (r + .5) * (y1 - y0) / h


def build() -> dict:
    result = {}
    for lake in LAKES:
        z = np.load(DATA / "sentinel_patches" / f"{lake}.npz", allow_pickle=False)
        P, ch, bounds, dates = z["patches"], [str(c) for c in z["channel_names"]], [float(x) for x in z["bounds"]], [str(d) for d in z["dates"]]
        polys = load_polys(DATA / "lake_boundaries" / f"{lake}.geojson")
        ic, it, im = ch.index("NDCI"), ch.index("NDTI"), ch.index("water_mask")
        result[lake] = {}
        for t, d in enumerate(dates):
            if t < MIN_HISTORY:
                result[lake][d] = []
                continue
            def pool(ix, rng):
                v = np.concatenate([P[k, ix][P[k, im] > .5] for k in rng])
                return v[np.isfinite(v)]
            win = range(max(0, t - TRAILING_WINDOW), t)
            ref = range(0, min(t, TRAIN_REF_DATES))
            stats = {}
            for name, ix in (("c", ic), ("t", it)):
                w, r = pool(ix, win), pool(ix, ref)
                med = float(np.median(w))
                stats[name] = (med, float(np.median(np.abs(w - med))), max(0.02, .25 * float(np.median(np.abs(r - np.median(r))))))
            wm = (P[t, im] > .5) & np.isfinite(P[t, ic]) & np.isfinite(P[t, it])
            zc = np.where(wm, np.maximum(0, .6745 * (P[t, ic] - stats["c"][0]) / max(stats["c"][1], stats["c"][2])), 0)
            zt = np.where(wm, np.maximum(0, .6745 * (P[t, it] - stats["t"][0]) / max(stats["t"][1], stats["t"][2])), 0)
            sev = np.maximum(np.clip(zc / 6, 0, 1), np.clip(zt / 6, 0, 1))
            flagged = wm & ((zc > ANOMALY_THRESHOLD) | (zt > ANOMALY_THRESHOLD))
            lab, n = ndimage.label(flagged, structure=np.ones((3, 3), int))
            cl = []
            for cid in range(1, n + 1):
                m = lab == cid
                npx = int(m.sum())
                if npx < 3:
                    continue
                rows, cols = np.where(m)
                w_ = np.maximum(sev[m], 1e-6)
                cr, cc = float(np.average(rows, weights=w_)), float(np.average(cols, weights=w_))
                lon, lat = px2geo(cr, cc, bounds)
                if not inside(lon, lat, polys):
                    lon2, lat2 = px2geo(rows.mean(), cols.mean(), bounds)
                    if inside(lon2, lat2, polys):
                        lon, lat = lon2, lat2
                    else:
                        cand = [(r, c, px2geo(r, c, bounds)) for r, c in zip(rows, cols)]
                        cand = [x for x in cand if inside(*x[2], polys)]
                        if cand:
                            lon, lat = min(cand, key=lambda x: (x[0] - cr) ** 2 + (x[1] - cc) ** 2)[2]
                zcm, ztm, zcx, ztx = zc[m].mean(), zt[m].mean(), zc[m].max(), zt[m].max()
                if zcx > ANOMALY_THRESHOLD and ztx > ANOMALY_THRESHOLD and min(zcm, ztm) >= .5 * max(zcm, ztm):
                    sig = "combined"
                elif zcm >= ztm:
                    sig = "algal_bloom_proxy"
                else:
                    sig = "turbidity_sediment_proxy"
                cl.append({"lat": round(lat, 6), "lon": round(lon, 6), "pixel_count": npx,
                           "peak_ndci": round(float(P[t, ic][m].max()), 5), "peak_ndti": round(float(P[t, it][m].max()), 5),
                           "dominant_signal": sig, "severity_score": round(float(.5 * sev[m].mean() + .5 * sev[m].max()), 4)})
            cl.sort(key=lambda c: (-c["severity_score"], -c["pixel_count"]))
            result[lake][d] = [{"hotspot_id": f"{lake}_{d}_h{i:02d}", **c} for i, c in enumerate(cl, 1)]
    return result


if __name__ == "__main__":
    out = build()
    (DATA / "spatial_hotspots.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for lk, by in out.items():
        last = sorted(by)[-1]
        print(f"{lk}: dates={len(by)} with_hotspots={sum(bool(v) for v in by.values())} latest={last} n={len(by[last])}")
