"""Failure study on DEV: error buckets, points each could win, and contact sheets of the worst photos."""
from __future__ import annotations
import sys
import numpy as np
import reverse_geocoder as rg
import loop_score as S

name = sys.argv[1] if len(sys.argv) > 1 else "baseline"
z = np.load(S.ROOT / "data/loop/base_dev.npz"); t = z["truth"]
p = np.load(S.PREDS / f"{name}.npz")["dev0"]
d, pts = S.km(p, t), S.points(S.km(p, t))
cc = np.array([h["cc"] for h in rg.search([tuple(map(float, x)) for x in p], mode=1, verbose=False)])
same = cc == z["country"]
def reach(ll, r):  # nearest of a candidate list
    from geolocate.same_place import cross_km
    return np.array([cross_km(t[i:i+1], ll[i]).min() for i in range(len(t))])
top_geo = z["gallery"][z["top_idx"]]
R = {"MP16 top 10": reach(z["mp_ll"][:, :10], 25), "MP16 top 50": reach(z["mp_ll"][:, :50], 25), "MP16 top 200": reach(z["mp_ll"][:, :200], 25),
     "MP16 top 1000": reach(z["mp_ll"], 25), "GeoCLIP top 10": reach(top_geo[:, :10], 25), "GeoCLIP top 100": reach(top_geo[:, :100], 25),
     "GeoCLIP top 1000": reach(top_geo, 25), "street top 64": reach(z["nn_latlon"], 25)}
for k, v in R.items(): print(f"{k:18} truth within 25 km {(v<=25).mean():.1%}  200 km {(v<=200).mean():.1%}  best-case points {S.points(v).mean():.0f}")
allm = np.minimum.reduce(list(R.values())); print(f"any: {(allm<=25).mean():.1%}")
B = {"wrong country": ~same & (d > 25), "right country, >200 km": same & (d > 200), "25-200 km": same & (d > 25) & (d <= 200), "<=25 km": d <= 25}
top10 = np.minimum(R["MP16 top 10"], R["GeoCLIP top 10"]); r1000 = np.minimum(R["MP16 top 1000"], R["GeoCLIP top 1000"])
for k, m in B.items():
    print(f"{k:24} {m.sum():5} {m.mean():.1%} lost points/photo overall {(5000-pts)[m].sum()/len(pts):.0f} | truth<=25 km in a top 10: {(top10[m]<=25).mean():.0%}, in a top 1000: {(r1000[m]<=25).mean():.0%} | median error {np.median(d[m]):.0f}")
for k, m in {"truth in top 10, not first": (d > 25) & (top10 <= 25), "only in top 1000": (d > 25) & (top10 > 25) & (r1000 <= 25), "no candidate near": (d > 25) & (r1000 > 25)}.items():
    print(f"{k:28} {m.sum():5} lost/photo {(5000-pts)[m].sum()/len(pts):.0f}")
if len(sys.argv) > 2:
    from PIL import Image, ImageDraw
    w = np.random.default_rng(0).permutation(np.argsort(pts)[:300])[:40] if sys.argv[2] == "sample" else np.argsort(pts)[:40]
    for s in range(2):
        sh = Image.new("RGB", (5*300, 4*330), "white"); dr = ImageDraw.Draw(sh)
        for j, i in enumerate(w[s*20:s*20+20]):
            im = Image.open(S.ROOT / f"data/im2gps3k/images/{z['ids'][i]}.jpg").convert("RGB"); im.thumbnail((290, 290))
            x, y = j % 5 * 300, j // 5 * 330; sh.paste(im, (x+5, y+5)); dr.text((x+5, y+300), f"true {z['country'][i]} guess {cc[i]} {d[i]:.0f}km cand {r1000[i]:.0f}km", fill="black")
        sh.save(f"{sys.argv[3]}/worst{s}.jpg", quality=85)
