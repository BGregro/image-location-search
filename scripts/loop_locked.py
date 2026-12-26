"""LOCKED photos: scored exactly once, at the end of the improvement loop.

    python scripts/loop_locked.py check      # the saved models must reproduce the Im2GPS guard picks (no LOCKED data)
    python scripts/loop_locked.py inputs     # LOCKED inputs, same code as DEV; prints no result; then the image features:
    python scripts/loop_locked.py run loop_feats.py --sets locked --models streetclip gopt meta giant --threads 8
    PYTHONPATH=C:/Users/bodag/.cache/loop_pkgs python scripts/loop_locked.py run loop_oc.py images peg locked
    python scripts/loop_locked.py score      # once: writes data/loop/locked.npz and results/loop/LOCKED.md, refuses to run again
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I
import loop_nll as N
D = S.ROOT / "data/loop"; S.SETS["locked"] = "im2gps3k"
F = lambda *ms: ["cell_50", "cell_200", "cell_700", "cell_cc"] + [x for m in ms for x in (f"zp_{m}_50", f"zp_{m}_200", f"zp_{m}_700", f"zpcc_{m}", f"zc_{m}")]
Z = lambda *ms: (["cell"] + [f"zp_{m}" for m in ms], F(*ms))
STEPS = {"idea5": Z("streetclip"), "idea6": Z("streetclip", "gopt"), "idea7": Z("streetclip", "gopt", "meta"), "idea10": Z("streetclip", "gopt", "meta", "giant"),
         "idea12": Z("streetclip", "gopt", "meta", "giant", "peg")}
SG = [f"zp_{m}_{h}" if h else f"zpcc_{m}" for m in ("giantsight", "pegsight") for h in (10, 50, 200, 700, 0)] + ["zp_giant_10", "zp_peg_10"]
STEPS["idea13"] = (STEPS["idea12"][0] + ["zp_giantsight", "zp_pegsight"], STEPS["idea12"][1] + SG)

def picks(run, name):
    """Guesses of a saved run (or idea 1, whose fit is repeated: same seed, same numbers) before the street rule."""
    if run == "idea1":
        d = I.load("dev"); m = I.fit(d, I.utility(d["v"], d["v"]), np.flatnonzero(~d["street"])); e = I.load(name); n = np.arange(len(e["ids"]))
        return e, e["ll"][n, I.pick(m, e, I.utility(e["v"], e["v"]), n)]
    e = N.load(name, *STEPS[run]); n = np.arange(len(e["ids"])); ms = []
    for s in torch.load(D / "runs" / run / "model.pt", weights_only=True):
        m = N.Net(e["photo"].shape[1], e["fields"].shape[-1], e["nx"]); m.load_state_dict(s); ms.append(m.eval())
    return e, e["ll"][n, N.pick(ms, e, n)]

def check():
    for run in ["idea1", *STEPS]:
        e, p = picks(run, "im2gps"); a = np.load(S.PREDS / f"{run}.npz")["im2gps"]; d = S.km(I.with_auto_streets("im2gps", e, p), a)
        print(f"{run}: {(d < 0.1).mean():.1%} of the Im2GPS picks reproduced, largest shift {d.max():.1f} km", flush=True)

def inputs():
    import loop_cache, loop_cells, loop_map
    f = D / "base_locked.npz"
    if not f.exists(): np.savez(D / "base_locked.tmp.npz", **loop_cache.build("locked", json.loads(S.SPLIT.read_text())["locked"], S.ROOT / "data/im2gps3k")); (D / "base_locked.tmp.npz").replace(f)
    if not (D / "pts_locked.npz").exists(): loop_map.build_points("locked")
    loop_cells.predict(sets=("locked",)); print("inputs ready")

def baseline():
    import eval_mp16_rerank as R, loop_baseline as B
    R.NEIGHBOURS = "mp16_neighbours_compact512.jsonl"; ds = R.prepare(Path("data/im2gps3k")); at = {str(i): n for n, i in enumerate(ds["labels"].id)}; j = json.loads(S.SPLIT.read_text())
    return B.fit_predict([ds["photos"][at[i]] for i in j["dev"]], [ds["photos"][at[i]] for i in j["locked"]])

def score():
    if (D / "locked.npz").exists(): sys.exit("LOCKED was scored already; it is scored once")
    out = {"BASELINE": baseline()}
    for run in ["idea1", *STEPS]: e, p = picks(run, "locked"); out[run] = np.where(e["street"][:, None], out["BASELINE"], p)
    z = np.load(D / "base_locked.npz"); np.savez(D / "locked.npz", **out)
    cl = [S.author(i) for i in z["ids"]]; s = {k: S.points(S.km(p, z["truth"])) for k, p in out.items()}; d = {k: S.km(p, z["truth"]) for k, p in out.items()}
    L = [f"LOCKED: {len(cl)} photos, {len(set(cl))} photographers, scored once.", "", "| step | GeoGuessr | <=25 km | <=200 km | median km | gain vs BASELINE (95%) | by photographer | gain vs previous step (95%) |", "|---|---|---|---|---|---|---|---|"]; last = None
    g = lambda x, c=None: "{:+.0f} to {:+.0f}".format(*S.boot(x, c))
    for k in out:
        a = s[k] - s["BASELINE"]; b = s[k] - s[last] if last else a
        L.append(f"| {k} | {s[k].mean():,.1f} | {(d[k]<=25).mean():.1%} | {(d[k]<=200).mean():.1%} | {np.median(d[k]):.0f} | " + ("- | - | - |" if not last else f"{a.mean():+.1f} ({g(a)}) | {g(a, cl)} | {b.mean():+.1f} ({g(b)}) |")); last = k
    L.append(""); w = {k: (d[k] <= 25).astype(float) for k in ("BASELINE", last)}; q = 100 * (w[last] - w["BASELINE"]); L.append(f"Within 25 km, best vs BASELINE: {q.mean():+.1f} points of percentage ({'{:+.1f} to {:+.1f}'.format(*S.boot(q))}; by photographer {'{:+.1f} to {:+.1f}'.format(*S.boot(q, cl))}).")
    (S.ROOT / "results/loop/LOCKED.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))

def run():
    """Another loop script with "locked" known as a photo set (loop_score.py stays untouched)."""
    import runpy; sys.argv = sys.argv[2:]; runpy.run_path(str(Path(__file__).with_name(sys.argv[0])), run_name="__main__")

if __name__ == "__main__": {"check": check, "inputs": inputs, "run": run, "score": score}[sys.argv[1]]()
