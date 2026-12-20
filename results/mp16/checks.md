# MP16 lookup: checks and cost

## Do our query vectors find G3's neighbours?

Compared with G3's own `I_g3_im2gps3k.npy` (2,997 im2gps3k photos): mean top-5 overlap **98.3%**, all 5 identical for 91.7%, same top-1 for 98.0%. The ≥80% bar passes, so the rebuilt encoder and the memory-mapped search reproduce G3's retrieval.

## Do the neighbours sit near the truth more than chance?

"Random" is the share of 200 random MP16 photos within the same distance of each test photo.

| | top-1 neighbour ≤25 km | random ≤25 km | top-1 ≤200 km | random ≤200 km | any of top 50 ≤25 km | median top-1 |
|---|---|---|---|---|---|---|
| im2gps3k | 33.8% | 0.4% | 45.4% | 1.3% | 67.7% | 308 km |
| Im2GPS | 46.0% | 0.3% | 56.5% | 1.1% | 76.8% | 63 km |
| OSV-5M sample | 1.0% | 0.0% | 8.4% | 0.2% | 12.2% | 1,188 km |

The Flickr gallery is good at everyday photos and nearly useless for street-level photos, as expected.

**Leakage:** none of the 2,997 im2gps3k or 237 Im2GPS photo ids (Flickr ids) appear in MP16-Pro.

## Cost (CPU, this laptop)

- G3 query encoding: ~1.5 s per photo.
- Index search: one pass over the 38 GB index, ~12 min for 3,734 photos at once (≈0.19 s per photo), or ~1.4 min for a single photo (disk-bound, ~440 MB/s; the index doesn't fit in 31.5 GB of RAM).
- End to end (`scripts/evaluate.py --method mp16`, 237 Im2GPS photos in one batch): **6.5 s per photo**, against 3–4 s for auto. A single photo through `geolocate --method mp16` takes about 1.5 minutes plus model loading.
- The end-to-end run reproduces the cached evaluation exactly (4,012, 76.9 km median, 77.2% correct country): `results/mp16/end_to_end/`.

```bash
python scripts/cache_mp16.py check   # both checks above
```
