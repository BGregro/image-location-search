# Fast MP16 lookup, and MP16 in geolocate-place

## 1. Compact index (PCA-512, float16) + exact rescoring

`scripts/build_mp16_compact.py` fits a PCA on ~200k rows of `g3.index` and stores every row as 512 float16 coordinates. The result, `g3_compact512.npy`, is 4.2 GB; the build took about 3 minutes. A search takes the top 1,000 rows from the compact index, which is held in RAM and scanned with torch, then rescores those rows exactly with the original 2304-d vectors read from the memory map. All photos of one call share a single pass.

**Check against the full scan** (`scripts/check_mp16_compact.py`, details in `check_compact512.json`):

| | top-5 overlap | top-50 overlap | same top-1 |
|---|---|---|---|
| im2gps3k (2,997) | 100% | 100% | 100% |
| Im2GPS (237) | 100% | 100% | 100% |
| OSV-5M sample (500) | 100% | 100% | 100% |

- Not one of the 186,700 top-50 neighbours was missed. A few lists differ only in the order of rows whose similarities tie to 0.00001.
- `eval_mp16_rerank.py` on the compact neighbours (`rerank_compact512/`): the learned reranker scores 3,709 on outdoor im2gps3k (full scan 3,708), 3,552 on all photos (3,551) and 4,068 on Im2GPS (4,068). That is well within the 5-point bar.

**Speed and memory** (CPU laptop, 31.5 GB RAM):

| | full scan (before) | compact + rescore |
|---|---|---|
| index search, 1 photo | ~1.5 min | 2.1 s (incl. warm-up) |
| index search, 14 photos | ~1.5 min | 0.9 s |
| index search, 3,734 photos | ~12 min | 4.7 min (0.08 s per photo) |
| `geolocate-place --method mp16`, 14 house photos, end to end | ~75 min (RAM full) | 79 s (5.7 s per photo, mostly auto's own models) |
| peak RAM, search of 1 or 14 photos | most of the RAM (memory-mapped pages) | 5.4 GB |

The 3,734-photo batch reached 22 GB of working set, because rescoring touches up to 3.7M rows of the memory map; the system can reclaim those pages. `--method mp16` now uses the compact search by default. `MP16Settings(exact=True)` brings back the full scan, and it is also used automatically when no compact index has been built.

## 2. geolocate-place with mp16

`geolocate-place --method mp16`: everyday photos take their candidates from the MP16 reranker; street photos keep auto. With the default share of 0.5, half of each everyday photo's weight stays on its plain auto cloud. `auto` stays the default.

**Test groups from im2gps3k** (`scripts/eval_place_mp16.py`, `place_groups.md`):
- **Groups:** same photographer, true locations within 1 km of each other, 2–5 photos. That gives **626 groups** from 135 photographers, 1,824 photos (322 of 2, 142 of 3, 56 of 4, 106 of 5).
- **No leakage:** the reranker is out of fold, with 5 folds split by photographer.
- **Error:** distance to the first photo's true location.
- **Ranges:** the 95% ranges resample photographers, since one photographer's groups aren't independent.

| GeoGuessr avg (median km) | all 626 groups | 407 groups of outdoor photos |
|---|---|---|
| place, auto (default) | 4,106 (21.6) | 4,141 (23.3) |
| place, mp16, share 1.0 | 4,134 (15.5) | 4,151 (18.5) |
| **place, mp16, share 0.5** | **4,192 (18.7)** | **4,179 (20.0)** |
| single photo, auto | 3,529 (183) | 3,642 (137) |
| single photo, mp16 | 3,603 (115) | 3,724 (101) |

| gain per group | all groups | outdoor groups |
|---|---|---|
| place mp16 (0.5) vs place auto | **+86.1 (+32.3 to +139.3)** | +38.5 (−22.0 to +93.2) |
| place mp16 (1.0) vs place auto | +28.8 (−44.9 to +94.9) | +9.7 (−61.4 to +72.5) |
| place mp16 (0.5) vs single photo mp16 | +589 (+459 to +746) | +455 (+320 to +610) |

**What this tells us:**
- Combining photos is worth far more than MP16: +577 points for auto groups over a single photo.
- MP16 adds a further +86 over all groups. On outdoor-only groups the gain (+39) could still be zero.
- Using *only* MP16's 10 candidates (share 1.0) throws away auto's broad cloud, which the fusion needs, and gains little. Mixing half and half works better.
- Share 0.5 was the better of the two settings tried (0.5 and 1.0), so the +86 is slightly optimistic.

**The house photos** (`data/pdf_house`, 14 photos; coordinates kept out of the repository):
- With mp16, the combined guess is **the same point as the earlier `auto` place guess** (0.0 km apart), so it is still ~3.3 km from the true house.
- Confidence: 58.7% for all 14 photos and 65.1% for the 7 outdoor ones (auto: 59.3% / 65.7%).
- Per photo, the mp16 evidence pulls the two facade photos (page45, page46) towards Rio de Janeiro. The other photos keep the guess in São Paulo.
- Run time: 79 s for the 14 photos, against ~75 min before.
