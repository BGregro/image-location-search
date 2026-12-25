"""City and country names in the local language for the multilingual MetaCLIP 2 (round 17).

    python scripts/loop_native.py fetch          # Wikidata labels, one small query per language (resumable) -> data/loop/native/<lang>.csv
    python scripts/loop_native.py places         # data/loop/native.npz: names matched to places.npz (same English name within 60 km)
    python scripts/loop_native.py embed giant    # data/loop/text5_giant/, resumable
"""
import re, sys, time, unicodedata, urllib.parse, urllib.request
import numpy as np
import loop_score as S
D = S.ROOT / "data/loop"
# language -> countries where it is the main one, and "a photo taken in {}" in that language
L = {"ja": ("JP", "{}で撮影した写真"), "zh": ("CN TW HK MO SG", "在{}拍摄的照片"), "ko": ("KR KP", "{}에서 찍은 사진"), "ru": ("RU BY KZ KG", "фотография, сделанная в: {}"), "uk": ("UA", "фото, зроблене в: {}"),
     "ar": ("EG MA DZ TN LY SD SA AE OM YE QA BH KW IQ SY JO LB PS", "صورة التقطت في {}"), "fa": ("IR AF", "عکس گرفته شده در {}"), "he": ("IL", "תמונה שצולמה ב{}"), "th": ("TH", "ภาพถ่ายที่{}"), "el": ("GR CY", "φωτογραφία από: {}"),
     "tr": ("TR", "{} şehrinde çekilmiş bir fotoğraf"), "vi": ("VN", "ảnh chụp tại {}"), "hi": ("IN NP", "{} में ली गई तस्वीर"), "bn": ("BD", "{} এ তোলা ছবি"), "bg": ("BG", "снимка от {}"), "sr": ("RS ME", "фотографија из: {}"),
     "de": ("DE AT CH LI", "ein Foto aus {}"), "fr": ("FR BE LU MC SN CI ML BF CM CD MG RE GP MQ PF NC HT", "une photo prise à {}"), "es": ("ES MX AR CL PE CO EC BO VE UY PY CU DO GT HN NI SV CR PA PR", "una foto tomada en {}"),
     "pt": ("PT BR AO MZ CV", "uma foto tirada em {}"), "it": ("IT SM VA", "una foto scattata a {}"), "pl": ("PL", "zdjęcie zrobione w: {}"), "cs": ("CZ", "fotografie z: {}"), "sk": ("SK", "fotografia z: {}"), "hu": ("HU", "fénykép innen: {}"),
     "ro": ("RO MD", "o fotografie făcută în {}"), "nl": ("NL", "een foto genomen in {}"), "sv": ("SE", "ett foto taget i {}"), "da": ("DK FO GL", "et foto taget i {}"), "nb": ("NO", "et bilde tatt i {}"), "fi": ("FI", "valokuva paikasta {}"),
     "is": ("IS", "ljósmynd frá {}"), "id": ("ID", "foto yang diambil di {}"), "ms": ("MY BN", "gambar yang diambil di {}"), "hr": ("HR BA", "fotografija iz: {}"), "sl": ("SI", "fotografija iz: {}"), "et": ("EE", "foto kohast {}"),
     "lv": ("LV", "fotogrāfija no: {}"), "lt": ("LT", "nuotrauka iš: {}"), "sq": ("AL XK", "një foto nga {}"), "ka": ("GE", "ფოტო: {}"), "hy": ("AM", "լուսանկար՝ {}"), "mn": ("MN", "{} хотод авсан зураг"), "km": ("KH", "រូបថតនៅ {}"),
     "lo": ("LA", "ຮູບຖ່າຍທີ່ {}"), "my": ("MM", "{} တွင်ရိုက်ထားသောဓာတ်ပုံ"), "si": ("LK", "{} හි ගත් ඡායාරූපයක්"), "ur": ("PK", "{} میں لی گئی تصویر"), "am": ("ET", "በ{} የተነሳ ፎቶ")}
Q = """PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wikibase: <http://wikiba.se/ontology#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?i ?iso ?c ?s ?n ?l ?kl WHERE {{ VALUES ?iso {{ {iso} }} ?k wdt:P297 ?iso . ?i wdt:P17 ?k . ?i wdt:P625 ?c . ?i wikibase:sitelinks ?s . FILTER(?s >= 6)
 ?i rdfs:label ?n . FILTER(LANG(?n) = "en") ?i rdfs:label ?l . FILTER(LANG(?l) = "{lang}") ?k rdfs:label ?kl . FILTER(LANG(?kl) = "{lang}") }}"""
norm = lambda s: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower())

def fetch():
    (D / "native").mkdir(exist_ok=True)
    for g, (cc, _) in L.items():
        p = D / "native" / f"{g}.csv"
        if p.exists(): continue
        q = Q.format(iso=" ".join(f'"{c}"' for c in cc.split()), lang=g); r = urllib.request.Request("https://qlever.dev/api/wikidata?" + urllib.parse.urlencode({"query": q}), headers={"Accept": "text/csv", "User-Agent": "python-urllib"})
        try: b = urllib.request.urlopen(r, timeout=120).read(); p.write_bytes(b); print(g, len(b) // 1000, "kB", flush=True)
        except Exception as e: print(g, "failed", type(e).__name__, str(e)[:80], flush=True)
        time.sleep(2)

def places():
    import pandas as pd
    P = np.load(D / "places.npz"); at = {}
    for i, (n, cc) in enumerate(zip(P["names"], P["cc"])): at.setdefault((cc, norm(n.split(", ")[0])), []).append(i)
    best = {}
    for g, (_, t) in L.items():
        p = D / "native" / f"{g}.csv"
        if not p.exists(): continue
        d = pd.read_csv(p); d = d[d.c.astype(str).str.startswith("POINT")]; xy = d.c.str.extract(r"POINT\(([-\d.]+) ([-\d.]+)\)").astype(float).to_numpy()
        for r, (x, y) in zip(d.itertuples(), xy):
            for i in at.get((r.iso, norm(r.n)), []):
                if S.km([[y, x]], [P["ll"][i]])[0] < 60 and r.s > best.get(i, (0,))[0]: best[i] = (r.s, t.format(f"{r.l}, {r.kl}"), g)
    K = sorted(best); np.savez(D / "native.npz", idx=np.array(K), text=np.array([best[k][1] for k in K])); import collections
    print(len(K), "of", len(P["n"]), "places;", collections.Counter(best[k][2] for k in K).most_common(12)); print([best[k][1] for k in K[::len(K) // 15]])

def embed(m, bs=32):
    import torch, torch.nn.functional as F
    from transformers import AutoTokenizer, MetaClip2TextModelWithProjection
    from loop_feats import META
    torch.set_num_threads(8); net = MetaClip2TextModelWithProjection.from_pretrained(META[m], dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(META[m]); T = list(np.load(D / "native.npz")["text"]); out = D / f"text5_{m}"; out.mkdir(exist_ok=True); t0 = time.time()
    for lo in range(0, len(T), 1024):
        p = out / f"{lo:06d}.npy"
        if p.exists(): continue
        with torch.inference_mode(): o = [F.normalize(net(input_ids=tok(T[b:min(b+bs, lo+1024)], return_tensors="pt", padding=True, truncation=True, max_length=77)["input_ids"]).text_embeds, dim=-1).numpy() for b in range(lo, min(lo + 1024, len(T)), bs)]
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(o)); p.with_suffix(".tmp.npy").replace(p); print(m, lo, len(T), round(time.time() - t0), flush=True)

if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); {"fetch": fetch, "places": places, "embed": lambda: embed(sys.argv[2])}[sys.argv[1]]()
