# Experiment: Chipoint v2 street-view retrieval

**Status:** now built into the tool as `--method retrieval` (`src/geolocate/retrieval.py`), and used by the default `--method auto` for street-level photos. This folder keeps the original experiment.

[Chipoint v2](https://huggingface.co/chiikabu-labs/chipoint-2) (MIT) publishes a "gallery": 4,894,684 OSV-5M
*training* photos, each stored as a 512-number vector, plus its GPS position. To guess where a new photo was taken,
we turn it into the same kind of vector and look up the most similar gallery photos. Their positions are the guess.

Chipoint does **not** publish code for its full pipeline (its 23-feature reranker needs features it never defines),
so this tests only the retrieval step, which its README reports as GeoScore 3742 on the full OSV-5M test set.

## Results (same 500 OSV-5M test photos as main, seed 0)

| Version | Median error | Avg GeoGuessr score | Correct country | Within 25 km | Within 2500 km |
|---|---|---|---|---|---|
| main: GeoCLIP + StreetCLIP rerank | 714 km | 2,688 | 53.4% | 1.8% | 79.0% |
| Retrieval, SigLIP2 so400m only | 133 km | 3,726 | 75.2% | 27.0% | 87.4% |
| Retrieval, SigLIP2 giant only | 91 km | 3,861 | 78.4% | 28.8% | 89.4% |
| **Retrieval, both models (vote)** | **85 km** | **3,974** | **80.4%** | **30.2%** | **91.8%** |

GeoGuessr score gain over main: +1,286 (95% bootstrap CI +1,118 to +1,452). It beats main on 78% of photos.
Confidence now tracks accuracy: the more confident half has a median error of 29 km, the less confident half 294 km.
No photo landed within 1 km, which suggests the test photos don't have near-duplicates in the training gallery.

## How the image models were identified

The projection heads take 1152- and 1536-number inputs, which match Google's SigLIP2 so400m and giant-opt
(both Apache-2.0, `patch16-256`). `check_tower.py` embeds OSV-5M training photos, finds their own gallery rows by
GPS position (`match.py`) and checks the similarity: 0.91 using the normalized pooled output, then
Linear → GELU → Linear. A perfect match would be 1.0, so preprocessing differs slightly.

## Run

```bash
# download galleries (~10 GB) + coordinates from huggingface.co/chiikabu-labs/chipoint-2/street_gallery
python embed.py so400m256 google/siglip2-so400m-patch16-256
python embed.py gopt google/siglip2-giant-opt-patch16-256
python search.py so400m256,gopt
```

Paths inside the scripts are hard-coded to the cloud sandbox and need tidying before reuse.

## Caveats

- The gallery is street-level photos only. For ordinary holiday or indoor photos, expect much worse results
  (Chipoint's own street arm scores GeoScore ~2018 on im2gps3k).
- Disk ~10 GB for the galleries plus ~6 GB of models. A naive full scan takes several seconds per photo on CPU;
  an index (e.g. FAISS) would make it fast.
- The weights files are `.pt` (pickle). The projection heads were checked to contain only tensors and loaded with
  `weights_only=True`. No Chipoint code was run.
