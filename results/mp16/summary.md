# MP16 lookup with G3's index: status

**Not evaluated yet: the coordinates of the indexed photos are missing.** Everything up to the coordinates is done and checked.

## What was done

- **Index:** `g3.index` from [Jia-py/G3-checkpoint](https://huggingface.co/Jia-py/G3-checkpoint) (38 GB, FAISS `IndexFlatIP`, d = 2304, 4,122,119 vectors). The header was checked (45 bytes, then the float32 block, which matches the file size exactly). The float block is memory-mapped and searched in 32,768-row chunks, all queries in one pass, with resumable state (`src/geolocate/mp16.py`). No faiss.
- **Query encoder:** rebuilt from G3's code (`IndexSearch.py`, commit b4e3acf). It is CLIP ViT-L/14 → `visual_projection` → concat(norm(e), norm(MLP₁(e)), norm(MLP₂(e))), with all weights from `g3.pth`, loaded with `weights_only=True`.
- **Search:** top-50 neighbours for im2gps3k (2,997), Im2GPS (237) and the OSV-5M sample (500), in `<data>/mp16_neighbours.jsonl` (rows and similarities).

## Check: do our vectors find G3's neighbours?

Compared against G3's own `I_g3_im2gps3k.npy` (2,997 photos):

| | |
|---|---|
| mean top-5 overlap | **98.3%** |
| all 5 identical | 91.7% |
| same top-1 neighbour | 98.0% |

This passes the ≥80% bar, so the encoder and the search reproduce G3's retrieval.

## What is blocked

Row *i* → coordinates comes from `metadata/MP16_Pro_filtered.csv` in the gated dataset [Jia-py/MP16-Pro](https://huggingface.co/datasets/Jia-py/MP16-Pro). This machine has no Hugging Face login, so it could not be downloaded, and G3-checkpoint itself has no coordinates. Without them, the "neighbours near the truth more than chance" check and the evaluation (`scripts/eval_mp16.py`: mp16 vote alone, auto + mp16 with 2-fold CV weights per photo kind, 95% bootstrap ranges) could not run. `eval_mp16.py` was tested on synthetic neighbours: with weight 0 it reproduces auto exactly.

## Cost

- Full search for all 3,734 photos at once: about 12 minutes (≈ 0.19 s per photo), while sharing the CPU with another job.
- One photo on its own: a full pass over the 38 GB index from disk, measured at about 1.4 minutes (~440 MB/s, disk-bound). The index is larger than this machine's RAM (31.5 GB), so it can't stay in memory.

## To finish

1. Accept the terms at https://huggingface.co/datasets/Jia-py/MP16-Pro and run `hf auth login`.
2. `python scripts/download_mp16.py` (fetches only the metadata; the other files are already there).
3. `python scripts/cache_mp16.py search`. The finished search state is saved, so this only adds coordinates to the jsonl files.
4. `python scripts/eval_mp16.py`, which writes `results/mp16/summary.{md,json}` and replaces this file.
