# Filling in the grey person masks before locating: does it help?

Question: `geolocate-collection` masks every person with solid grey before a photo is saved, embedded or shown. In the test collection, a São Paulo garden with large grey silhouettes was placed in Nairobi. Does feeding the models something other than the grey shapes help in general?

Safety rules held throughout:
- Masking is unchanged.
- Every fill works **from the masked copy only**, with the grey area found as the exact fill colour. It cannot bring back what a person looked like.
- Filled images exist only in memory, for embedding. They are never saved, put on a contact sheet or shown.
- The unmasked `original` row is an upper bound for scoring only. It is never an option in the tool.

## Test set

- **Source:** im2gps3k (2,997 photos).
- **Masking:** the existing `PersonMasker` (Mask2Former, COCO) was run on every photo with `scripts/prepare_people_set.py`.
  - **1,271** photos (42%) had at least one person.
  - **791** had at least 3% of the image masked.
  - **600** of those were picked at random (seed 0).
- **Masked fraction of the 791:**

  | 10th pct | 25th | median | 75th | 90th |
  |---|---|---|---|---|
  | 4.5% | 7.8% | 19.9% | 42.2% | 60.7% |

  In the 600: 190 photos are 3–10% masked, 157 are 10–25%, and 253 are over 25%.
- **Fill detection:** the grey area is found from the masked JPEG alone (`mask_fill.grey_mask`).
  - Against the saved masks: IoU min 0.90, median 0.98.
  - No false masks on 126 photos without people.

## Variants (`src/geolocate/mask_fill.py`)

| variant | what the models see |
|---|---|
| original | the unmasked photo (upper bound only) |
| grey | the masked copy as it is (current behaviour) |
| mean | the grey area filled with the mean colour of the rest of the photo |
| telea / ns | OpenCV inpainting (Telea / Navier-Stokes) of the grey area |
| lama | LaMa inpainting: big-lama, Apache-2.0, through the ONNX export Carve/LaMa-ONNX (208 MB, run with onnxruntime). Optional extra step, time-boxed to 1 h. |
| crop | the largest person-free rectangle (≥ 10% of the photo, ≥ 15% of each side) |
| crops | the 2–3 largest non-overlapping person-free rectangles, located separately, then combined by area weight |

All variants share the same candidates code path. Numbers come from `scripts/eval_mask_fill.py` (`predict`, then `report`). The 95% ranges are paired bootstraps of the difference against grey. "Gap recovered" is (variant − grey) / (original − grey).

## Results: `auto` (the default method), 600 photos

| variant | GeoGuessr (Δ vs grey, 95% range) | median km | ≤1 km | ≤25 km | ≤200 km | ≤750 km | country | East Africa | Nairobi ±200 km | gap recovered |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 3,321 (+412, +285 to +548) | 351 | 14.5% | 31.3% | 44.0% | 62.0% | 68.7% | 0.7% | 0.0% | – |
| **grey** | **2,909** | 590 | 13.5% | 28.7% | 38.3% | 55.7% | 60.2% | 0.5% | 0.2% | – |
| mean | 2,929 (+20, −48 to +85) | 574 | 13.0% | 28.8% | 39.7% | 56.2% | 60.2% | 0.7% | 0.3% | 5% |
| telea | 2,900 (−9, −105 to +84) | 579 | 13.3% | 27.2% | 39.0% | 54.8% | 56.8% | 0.3% | 0.0% | −2% |
| ns | 2,899 (−10, −111 to +92) | 628 | 12.5% | 27.2% | 37.7% | 54.7% | 58.2% | 0.3% | 0.0% | −2% |
| lama | 2,898 (−11, −108 to +93) | 582 | 13.7% | 28.3% | 38.7% | 55.0% | 59.5% | 0.3% | 0.0% | −3% |
| crop | 2,511 (−397, −531 to −259) | 894 | 10.8% | 22.7% | 31.3% | 47.5% | 49.2% | 0.7% | 0.2% | −96% |
| crops | 2,493 (−415, −551 to −278) | 957 | 10.3% | 21.8% | 30.7% | 46.2% | 47.8% | 0.7% | 0.2% | −101% |

GeoGuessr Δ vs grey by masked fraction (`auto`):

| variant | 3–10% (190) | 10–25% (157) | >25% (253) |
|---|---|---|---|
| original | +31 (−120 to +192) | +282 (+38 to +515) | **+779 (+545 to +1,024)** |
| mean | −16 (−84 to +47) | +46 (−58 to +153) | +31 (−95 to +166) |
| telea | −89 (−202 to +21) | **+185 (+32 to +343)** | −68 (−266 to +118) |
| ns | −108 (−223 to −0) | +206 (−7 to +412) | −70 (−271 to +130) |
| lama | −141 (−279 to −18) | +138 (−65 to +361) | −6 (−184 to +168) |
| crop | −362 (−576 to −145) | −250 (−504 to +2) | −515 (−752 to −272) |
| crops | −391 (−618 to −173) | −324 (−595 to −71) | −491 (−717 to −247) |

## Results: `mp16`, 600 photos

Caveat: the mp16 reranker was trained on im2gps3k, so these absolute numbers are in-sample. The comparison between variants is still fair, because every variant uses the same reranker.

| variant | GeoGuessr (Δ vs grey, 95% range) | median km | ≤25 km | ≤750 km | country | gap recovered |
|---|---|---|---|---|---|---|
| original | 3,423 (+464, +341 to +598) | 262 | 38.3% | 64.8% | 69.8% | – |
| **grey** | **2,959** | 519 | 33.8% | 56.3% | 59.8% | – |
| mean | 2,999 (+40, −29 to +108) | 423 | 34.3% | 57.5% | 60.5% | 9% |
| telea | 2,932 (−26, −128 to +72) | 569 | 31.3% | 54.7% | 56.7% | −6% |
| ns | 2,917 (−42, −150 to +66) | 620 | 30.7% | 54.7% | 58.0% | −9% |
| lama | 2,959 (+0, −98 to +95) | 495 | 33.0% | 55.7% | 60.3% | 0% |
| crop | 2,549 (−410, −540 to −269) | 907 | 26.3% | 47.7% | 48.8% | −88% |
| crops | 2,608 (−351, −484 to −213) | 853 | 27.7% | 48.8% | 50.2% | −76% |

## What this tells us

- **The masks cost a lot, but only when they're big.** Grey loses 412 GeoGuessr points to the unmasked photo overall. Almost all of the loss is in photos more than 25% masked (+779 there), and little or nothing at 3–10% (+31, −120 to +192).
- **No fill wins.** The win rule was: 95% range above 0 for `auto`, and a good part of the gap recovered.
  - `mean` comes closest (+20, range −48 to +85, 5% of the gap recovered).
  - Inpainting (Telea, NS, LaMa) helps only in the 10–25% band. It costs points at 3–10%, where there is little to gain, and does nothing at >25%, where the gap is.
  - Crops are clearly worse. Throwing away most of the scene costs more than the grey shapes do.
- **The lost information is the scene behind the people.** No fill can bring that back, and making the hole look natural doesn't help the models either. What remains in the photo locates about equally well whatever is drawn in the hole.
- **The Nairobi pull is not general.** Only 0.2% of grey guesses (1 photo) land within 200 km of Nairobi, and 0.5% in East Africa. No variant changes that meaningfully. The São Paulo garden going to Nairobi looks like a property of those particular photos, not a bias that grey masks create in general.
- **Decision:** `grey` stays the default (`DEFAULT_FILL = "grey"`). The other fills stay available as `--fill` on `geolocate-collection` and `geolocate-place`, for experiments.

## Reproduce

```
python scripts/prepare_people_set.py                 # ~2 h CPU, resumable; data/im2gps3k_people/
python scripts/eval_mask_fill.py predict             # ~1-3 h per variant on CPU, resumable
python scripts/eval_mask_fill.py report --out results/mask_fill
```

`tables.md`, `summary.json` and `per_photo.csv` are written next to this file but not committed. `lama` needs `pip install onnxruntime` and downloads the ONNX model (208 MB) on first use.
