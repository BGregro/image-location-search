"""Named sights (Wikidata, CC0) as a name list for MetaCLIP 2: mountains, parks, churches, monuments, bridges ...

    python scripts/loop_sights.py places          # data/loop/sights.npz from wikidata_sights.csv (the query is in NOTES.md)
    python scripts/loop_sights.py embed giant     # data/loop/text3_giant/, resumable; with "towns" the smaller towns and regions of loop_places2.py (text2_<m>/)
"""
import re, sys, time
import numpy as np
import loop_score as S
D = S.ROOT / "data/loop"
YES = ("mountain|volcano|massif|hill|summit|island|islet|atoll|archipelago|lake|lagoon|fjord|reservoir|dam|waterfall|glacier|canyon|gorge|valley|desert|beach|bay|cape|cliff|cave|rock|park|protected area|reserve|"
       "forest|garden|zoo|church|cathedral|basilica|chapel|abbey|monastery|mosque|temple|shrine|synagogue|pagoda|stupa|castle|ch.teau|palace|fort|citadel|city gate|city wall|tower|skyscraper|bridge|aqueduct|monument|"
       "memorial|statue|sculpture|fountain|mausoleum|pyramid|tomb|cemetery|archaeolog|ancient|ruin|megalith|historic|heritage|landmark|architectural|square|street|road|quarter|market|museum|theatre|opera house|"
       "library|town hall|parliament|lighthouse|harbor|port|pier|canal|railway station|stadium|amusement|tourist|hot spring|geyser|peninsula|observatory|villa|mansion|building|canyon|coast")
NO = "battle|siege|event|edition|season|crater|ship|boat|destroyer|cruiser|accident|language|disaster|earthquake|attack|massacre|organi[sz]ation|club|business|company|war|treaty|metro|underground|airport|aerodrome|university|operation|meridian|incident|tournament|competition|publisher|line$"

def places(cap=20000):
    import pandas as pd
    d = pd.read_csv(D / "wikidata_sights.csv"); d = d[d.types.notna() & d.country.notna() & d.coord.str.startswith("POINT")]
    d = d[d.types.str.contains(YES, case=False) & ~d.types.str.contains(NO, case=False)]
    d = d[~d.types.str.contains("railway station|stadium", case=False) | (d.links >= 25)]
    d = d.sort_values(["links", "i"], ascending=[False, True]).head(cap); xy = d.coord.str.extract(r"POINT\(([-\d.]+) ([-\d.]+)\)").astype(float).to_numpy()
    names = [", ".join(dict.fromkeys(str(p) for p in (r.name_, r.area, r.country) if isinstance(p, str))) for r in d.rename(columns={"name": "name_"}).itertuples()]
    np.savez(D / "sights.npz", names=np.array(names), ll=xy[:, ::-1], n=d.links.to_numpy()); print(len(d), "links from", d.links.min()); print("\n".join(names[::len(d) // 25]))

def embed(m, towns=False, bs=32, threads=8):
    import torch, torch.nn.functional as F
    if m in ("pel", "peg"):  # needs PYTHONPATH, see loop_oc.py
        import loop_oc; net, _, tok = loop_oc.model(m); enc = lambda b: net.encode_text(tok(b))
    else: enc = None
    from transformers import AutoTokenizer, MetaClip2TextModelWithProjection
    from loop_feats import META
    torch.set_num_threads(threads)
    if enc is None:
        net = MetaClip2TextModelWithProjection.from_pretrained(META[m], dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(META[m])
        enc = lambda b: net(input_ids=tok(b, return_tensors="pt", padding=True, truncation=True, max_length=77)["input_ids"]).text_embeds
    T = [f"a photo taken in {x}." for x in np.load(D / "places2.npz")["names"]] if towns else [f"a photo of {x}." for x in np.load(D / "sights.npz")["names"]]
    out = D / f"text{2 if towns else 3}_{m}"; out.mkdir(exist_ok=True); t0 = time.time()
    for lo in range(0, len(T), 1024):
        p = out / f"{lo:06d}.npy"
        if p.exists(): continue
        with torch.inference_mode(): o = [F.normalize(enc(T[b:min(b+bs, lo+1024)]), dim=-1).numpy() for b in range(lo, min(lo + 1024, len(T)), bs)]
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(o)); p.with_suffix(".tmp.npy").replace(p); print(m, lo, len(T), round(time.time() - t0), flush=True)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); places() if sys.argv[1] == "places" else embed(sys.argv[2], "towns" in sys.argv)
