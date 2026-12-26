# image-location-search

Guess where a photo was taken, as accurately as possible. Inspired by GeoGuessr.

It started as a simple baseline (GeoCLIP) and is improved step by step, each change measured on the same test photos.

Two test sets: **500 street-level photos** (OSV-5M) and **237 everyday photos** (Im2GPS: landmarks, cities, nature, people). Average GeoGuessr score (max 5000) and median error:

| Version | Street photos | Everyday photos | Speed (CPU) |
|---|---|---|---|
| Baseline: GeoCLIP | 2,579 · 748 km | 3,831 · 89 km | 0.4 s/img |
| + StreetCLIP country reranking | 2,688 · 714 km | 3,991 · 86 km | 1.4 s/img |
| Street-photo lookup (Chipoint v2 gallery) | 3,964 · 87 km | 3,392 · 217 km | 3 s/img |
| **Auto: picks one of the two above per photo (default)** | **3,952 · 86 km** | **4,005 · 86 km** | 3-4 s/img |
| Auto + clue reading (opt-in, `--method clues`) | +51 points on 184 of the photos* | same as auto | ~35 s/img |
| Auto + zoom in (opt-in, `--method zoom`) | no gain: -59 points on 200 of the photos† | no gain: +1 point on 200 of the photos† | ~70-95 s/img the first time (network) |
| Auto + MP16 Flickr lookup (opt-in, `--method mp16`) | unchanged (street photos keep auto) | +64 on Im2GPS; **+75 on 2,467 outdoor im2gps3k photos**‡ | 6-10 s/img (auto's models plus ~2 s for the lookup) |

\* Measured on a 184-photo subset, see [Clue reading](#clue-reading-geoguessr-style-clues-with-a-local-ai).

† Measured on 200 photos per set; neither change is outside chance, see [Zoom in](#zoom-in-compare-with-nearby-mapillary-photos).

‡ With the learned reranker; 95% range +46 to +103 on im2gps3k outdoor (cross-validated by photographer) and +4 to +126 on Im2GPS. See [Flickr lookup](#flickr-lookup-with-g3s-mp16-index-opt-in---method-mp16) and [learned reranker](#smarter-combination-a-learned-reranker-shipped-in---method-mp16).

On a bigger everyday set, im2gps3k (2,997 photos), auto scores 3,482 (3,632 on its 2,467 outdoor photos), see [im2gps3k](#a-bigger-everyday-test-im2gps3k-2997-photos).

## How it works

1. **Photo GPS (EXIF).** Phones and cameras often save the exact GPS position inside the photo file. If it's there, we use it directly. It's exact, but most photos shared online have it removed.
2. **Street photo or everyday photo?** A tiny classifier looks at the photo (99% right on photos it never saw, see `src/geolocate/router.py`) and picks one of two methods:
3. **Street-level photos: look up similar photos.** [Chipoint v2](https://huggingface.co/chiikabu-labs/chipoint-2) publishes 4.9 million street photos with known GPS, each stored as a 512-number "fingerprint". We fingerprint the new photo with two Google SigLIP2 image models, find the most similar gallery photos, and let them vote: a tight cluster of matches beats one lucky match (`src/geolocate/retrieval.py`).
4. **Everyday photos: GeoCLIP + StreetCLIP.** [GeoCLIP](https://github.com/VicenteVivan/geo-clip) (NeurIPS 2023) compares the photo with 100,000 places on Earth. [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) gives a second opinion on the country, and we re-rank GeoCLIP's top 1,000 guesses with it (`src/geolocate/rerank.py`).
5. **Optional: read clues like a GeoGuessr player** (`--method clues`). A small vision-language AI running on your computer ([Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), Apache-2.0) lists what it sees: text and language, sign shapes, road lines, driving side, poles, plates, plants, buildings. It then scores every country, and that gently reorders the street-photo matches (`src/geolocate/clues.py`). The clue list is printed, so you can check its reasoning yourself.
6. **Optional: zoom in** (`--method zoom`). For each of the top 5 guesses, fetch openly licensed [Mapillary](https://www.mapillary.com) street photos spread over ~11 km around it, embed them with the same SigLIP2 model, and rerank the guesses by how much their surroundings look like the photo. A very close match can also move a guess onto that photo's spot (`src/geolocate/zoom.py`). Measured, it does not improve on `auto` ([details](#zoom-in-compare-with-nearby-mapillary-photos)).
7. **Readable output.** The coordinates are turned into the nearest town, region and country (offline lookup, so photos never leave your machine), plus a Google Maps link.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,dev]"
```

On a CPU-only machine you can save ~5 GB by installing CPU PyTorch first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
The first run downloads about **25 GB** from Hugging Face: the street-photo gallery (~10 GB), two SigLIP2 models (~11 GB), and GeoCLIP's CLIP backbone and StreetCLIP (~1.7 GB each). After that everything runs offline. `--method streetclip` needs only the last ~4 GB.

**Licence note:** StreetCLIP is CC BY-NC 4.0 (non-commercial use only). Chipoint v2 is MIT, SigLIP2 is Apache-2.0, and the gallery comes from OSV-5M (CC BY-SA). For commercial use, run with `--method retrieval` or `--method geoclip`.

## Use

```bash
geolocate photo.jpg
geolocate photo.jpg --top-k 5 --json
geolocate photo.jpg --ignore-exif   # force the AI guess even if GPS is present
geolocate photo.jpg --method clues      # auto + AI clue reading (~35 s/photo on CPU, +4.5 GB download)
geolocate photo.jpg --method zoom       # auto + nearby Mapillary photos (needs MAPILLARY_TOKEN, see below)
geolocate photo.jpg --method retrieval  # street-photo lookup only
geolocate photo.jpg --method streetclip # GeoCLIP + StreetCLIP only (~4 GB download)
geolocate photo.jpg --method geoclip    # baseline only (fastest)
```

Example (an OSV-5M street photo with no GPS data):

```
  -24.63453, 31.54175  (model guess, confidence 2.4%)
  Near: Thulamahashi, Limpopo, South Africa
  Map:  https://www.google.com/maps?q=-24.634535,31.541748
  Other guesses:
    2. 6.5227, 81.6806  2.4%  Wattegama, Uva, Sri Lanka
    3. -19.1140, -55.4974  1.6%  Rio Verde de Mato Grosso, Mato Grosso do Sul, Brazil
```

From Python:

```python
from geolocate import locate
loc = locate("photo.jpg")
print(loc.lat, loc.lon, loc.place, loc.map_url)
```

**Zoom in needs a Mapillary token and sends coordinates out.** Create a free access token at https://www.mapillary.com/dashboard/developers and set it as the `MAPILLARY_TOKEN` environment variable (in PowerShell: `[Environment]::SetEnvironmentVariable('MAPILLARY_TOKEN', '<token>', 'User')`, then open a new terminal). The zoom step sends the *guessed coordinates* to Mapillary, never the photo; every other method stays fully offline. Fetched thumbnails and their embeddings are cached in `~/.cache/geolocate/mapillary/`. Mapillary imagery is CC BY-SA 4.0.

## Several photos of the same place

If you have several photos you know were taken at the same place, give them all at once. Each photo's possible locations are combined, so places that fit **all** photos win over places that only fit one:

```bash
geolocate-place photo1.jpg photo2.jpg photo3.jpg
geolocate-place folder_of_photos/
geolocate-place folder_of_photos/ --json
```

It prints one combined guess, then how well each photo fits it. A photo that points somewhere else entirely (wrong place, or a close-up the model can't read) is marked "doesn't fit" and has little say, so one odd photo doesn't drag the guess away. If any photo has GPS metadata, that position is used and the other photos are checked against it. From Python: `from geolocate.same_place import locate_same_place`.

`geolocate-place --method mp16` uses the Flickr lookup with its learned reranker for photos the router calls everyday photos; street photos keep auto. It needs the MP16 files (see [Flickr lookup](#flickr-lookup-with-g3s-mp16-index-opt-in---method-mp16)). On 626 groups of 2–5 im2gps3k photos by one photographer within 1 km, it scores **4,192 against 4,106** for plain `geolocate-place`. That's +86, with a 95% range of +32 to +139 when resampling photographers. On groups of outdoor photos only, the gain is +39 (−22 to +93), so it stays opt-in. Details: [`results/mp16_fast/summary.md`](results/mp16_fast/summary.md).

On 200 test places with 5 photos each (OSV-5M, see [results/same_place/](results/same_place/README.md)):

| Photos per place | Avg GeoGuessr score | Median error | Correct country |
|---|---|---|---|
| 1 (normal `geolocate`) | 3,574 | 173 km | 74.0% |
| 3, combined | 3,738 | 134 km | 77.0% |
| 5, combined | **3,832** | **126 km** | **79.0%** |
| 5, one of them from a different place | 3,831 | 125 km | 79.5% |

**The confidence is calibrated.** `geolocate-place` and `geolocate-collection` print the estimated chance that the guess is within 25 km. It comes from how much of the evidence lies there and how much of the photos is masked. On 600 im2gps3k photos the old number said 55% where 33% (masked) and 37% (unmasked) were right; it now says 33% and 38%. Street photos are still somewhat overconfident (42% said, 31% right). The guesses themselves don't change. The plain `geolocate` command still prints its uncalibrated number. Details: [results/clue_rerank/summary.md](results/clue_rerank/summary.md).

## A collection of documents (PDFs)

Point it at a folder of PDFs (or images). It pulls out every photo, groups photos of the same place across documents, reads the text around them for place names, and guesses a city for each group:

```bash
pip install -e ".[collection]"          # PyMuPDF, SciPy, pytesseract
geolocate-collection docs/ -o out/                       # method auto
geolocate-collection docs/ -o out/ --method mp16         # + MP16 Flickr lookup, as geolocate-place --method mp16
geolocate-collection docs/ -o out/ --photo-text vlm      # also read labels and signs inside photos (slow)
```

Output in `out/`: `report.md` (one row per group: where in the documents, city guess, confidence, text clues, neighbouring groups), `groups.json`, a contact sheet per group in `contact_sheets/`, and the masked photos in `photos/`. Every step is cached in `out/`, so a re-run with another `--group-threshold` takes about a minute.

**People are always masked.** Before any photo is saved, embedded or shown, every person is found with an instance-segmentation model (Mask2Former, COCO) and filled with solid grey (not blur). The tool only locates places: it never looks at faces or tries to identify anyone. Output is city level on purpose: coordinates are rounded to 0.1 degree and street addresses found in the text are counted, never written out.

How it works ([collection.py](src/geolocate/collection.py)):

1. **Extract** embedded photos (PyMuPDF). The same photo in two documents is kept once, with both sources, which links the documents.
2. **Mask** every person ([masking.py](src/geolocate/masking.py)).
3. **Read text** ([doc_clues.py](src/geolocate/doc_clues.py)): the PDF text layer, OCR for scanned text pages, and optionally text inside photos ([photo_text.py](src/geolocate/photo_text.py)). Place names are matched against the offline GeoNames table; a name like "Paris" keeps all its candidates, and the photos decide.
4. **Group into views**: MegaLoc place-recognition similarity, average-linkage clustering. This joins photos of the same view.
5. **Join views into places**: two views on neighbouring pages are joined when their location evidence is compatible (a garden and a facade of one house). Floors and close-ups with no signal stay apart and are listed as "next to" their neighbours.
6. **Locate each place**: near-identical photos of one view are averaged (counted once, so a burst of 30 photos can't fake certainty), then views and text clues are fused as in `geolocate-place`. "High" confidence needs two different views, or a view and the text, to agree; one photo alone is always "low".

First test (3 PDFs, 107 photos, method `auto`, cloud CPU, ~20 min the first time, then ~1 min): 46 views, 27 places. The facade photos of a house known to be in São Paulo were placed in São Paulo; its garden photos were grouped together but placed in Nairobi by `auto`, and the indoor floor photos had no usable signal. Shelf labels in two other PDFs were too small for Tesseract, Florence-2 or Qwen3.5 to read reliably (3–4 px letters in one, 8–10 px in the other).

Second test, same PDFs on a laptop CPU, `auto` vs `mp16` and group thresholds 0.4/0.5/0.6: see [results/collection/README.md](results/collection/README.md). `mp16` did not move the garden out of Nairobi and placed the facade in Rio de Janeiro instead of São Paulo, so `auto` and threshold 0.5 stay the defaults. The garden photos' large grey person masks turned out to be what pulled them to Nairobi.

Third test, mask fill: do the grey masks mislead the models in general? On 600 im2gps3k photos with at least 3% masked, filling the grey area before embedding did not beat plain grey. The fills tried were mean colour, OpenCV or LaMa inpainting, and person-free crops. `mean` came closest (+20 GeoGuessr points, 95% range −48 to +85), while crops lost about 400. So `grey` stays the default, and `--fill` (on `geolocate-collection` and `geolocate-place`) is there for experiments. Fills work from the masked copy only and are never saved or shown. Details: [results/mask_fill/summary.md](results/mask_fill/summary.md).

### Known trips and places (opt-in)

Some collections come with public records of where the photos could have been taken, such as flight logs. `--trips` uses them to choose between the places a photo already suggests:

```bash
pip install -e ".[collection,trips]"
geolocate-trips flights.csv -o visits.csv                      # date + airports -> places and dates
geolocate-collection docs/ -o out/ --trips visits.csv          # several files are fine, also in geolocate-bulk
```

- **Places and dates only.** `geolocate-trips` reads the date, airports and aircraft. Passenger columns are never read or stored, so it doesn't build anyone's travel history. Airport codes are looked up offline. You can also write `visits.csv` by hand (`place,lat,lon,start,end,source`; no dates = a known place).
- **A nudge.** A place in the records gets 2-3x the odds, or up to 8x when the photo's date falls in a stay there. Dates come from the photo's metadata, text inside the photo, its page (half weight) and nearby pages (quarter weight). A place that isn't in the records loses nothing, and a place the photo doesn't suggest is never proposed.
- **Season check for photos without a date.** The tool reads the season in the outdoor photos (how warm it looks, snow or not) and compares it with *all* documented stays at each candidate place, on average. Stays that fit raise the place's bonus, stays that don't shrink it. A place visited all year round gets nothing extra, because some stay would always fit. Turn it off with `--no-season`. See [season.py](src/geolocate/season.py).
- **Honest confidence.** The confidence counts the photos and text only. The report names the supporting record and says when it changed the guess ("Was ...").

Test: real Im2GPS photos (237, GeoCLIP only) with *simulated* lists of 100 visited places. This checks the mechanism, not the accuracy on a real collection. Details: [results/trips/README.md](results/trips/README.md).

| Records | Median km | Within 25 km |
|---|---|---|
| none (photos only) | 47 | 46.8% |
| true place listed, no date | 21 | 52.7% |
| true place listed, right date | 17 | 63.6% |
| true place listed, wrong date | 22 | 52.7% |
| true place missing from the list | 78 | 45.6% |

The season check, on 585 dated street photos (dates hidden, simulated lists): the real date beats a random date at the same place 62% of the time, and 73% where seasons are strong (50% = guessing). With trips it adds +54 GeoGuessr points when the true place has a single stay, and nothing measurable when it has three or more. It costs nothing measurable when the list is wrong. Details: [results/season/README.md](results/season/README.md).

## Huge document releases: bulk mode (no originals kept)

For releases too big to keep (thousands of PDFs or multi-GB ZIP archives), `geolocate-bulk` downloads them a batch at a time and keeps **only** masked photos, embeddings and guesses. No original file and no unmasked image stays on the disk.

```bash
pip install -e ".[collection]"
geolocate-bulk urls.txt -o out/                               # urls.txt: one PDF / image / ZIP URL per line
geolocate-bulk urls.txt -o out/ --batch-size 10 --method mp16
geolocate-bulk urls.txt -o out/ --work-dir C:\geolocate-tmp    # pick the temp folder yourself
geolocate-bulk urls.txt -o out/ --header "Cookie: name=value" # if a download site needs a cookie (e.g. a consent step)
```

What happens to every download ([bulk.py](src/geolocate/bulk.py)):

1. **The temp folder is outside OneDrive.** It defaults to the system temp folder (`%TEMP%\geolocate-bulk` on Windows). The tool refuses a temp folder inside OneDrive, Dropbox, Google Drive, iCloud or other synced folders, because they upload new files within seconds and keep deleted files in an online recycle bin. The output folder (masked photos only) may be anywhere, including OneDrive.
2. **Originals stay in memory where possible.** A PDF or image up to 512 MB goes straight into memory and never touches the disk. Bigger files and ZIP archives are streamed to the temp folder; a single file is read into memory and deleted before its photos are looked at, and a ZIP is read one document at a time and deleted when done.
3. **People are masked before anything is written** (as in `geolocate-collection`).
4. **Deleted directly, not to the Recycle Bin.**
5. **Cleaned up on every exit path:** after each batch, after an error, after Ctrl+C or closing the window. If the process is killed hard (power cut, Task Manager), the next start deletes the leftovers first. Libraries that make temp files of their own (Tesseract) are pointed at the same folder while it runs.
6. **Checked:** after every batch the temp folder is verified empty, and at the end it is removed and verified gone. The result is printed and saved in `out/bulk_state.json` (`"temp_folder_removed": true`). If something can't be deleted, the run stops and names the file.

A URL that fails (network error, broken file) is recorded and retried on the next run; re-running the same command resumes where it stopped. Photos from different batches are still grouped together at the end: grouping works from the stored masked photos and their cached MegaLoc embeddings, so a place that shows up in batch 1 and batch 40 ends up in one group.

**What plain deletion can't do.** On an SSD a deleted file's data isn't overwritten straight away, and forensic tools can sometimes recover it until the drive reuses that space. No program can reliably "shred" single files on an SSD. The real protection is **full-disk encryption**: turn on BitLocker (Windows Pro) or Device Encryption (Windows Home: Settings > Privacy & security > Device encryption), so nothing on the disk is readable without your sign-in. Windows' page file can also hold pieces of memory; with BitLocker on it is encrypted too. Never download originals by hand into OneDrive or Downloads: give the URLs to `geolocate-bulk` instead.

### Neighbourhood level (opt-in)

The default stays at city level (0.1 degree, about 10 km). With `--detail neighbourhood` (or `geolocate-area out/` on an existing collection output), a group also gets an **area** about 2 km across, but only when the evidence supports it: the city guess is "high", at least two *different* views each point on their own to the same spot within about 2 km, and that spot holds at least 30% of the evidence. The area's centre is rounded to 0.01 degree (about 1 km) and it is shown as an area, never as a point or an address ([neighbourhood.py](src/geolocate/neighbourhood.py)). Treat it as a lead to check: on the benchmarks the models are within 1 km for only 0-16% of photos, and views of the same place share the same model's mistakes. Exact-property or address pinpointing is deliberately not part of the tool.

## Known places: recognise rooms and views from reference photos

Guessing works from outdoor clues, so it is weak indoors. But a room that also appears in a published photo can be recognised. `geolocate-known` compares the photos of a finished collection with a library of public reference photos:

```bash
geolocate-known build -o known-library/           # once; resumes if interrupted
geolocate-known match out/ --library known-library/   # out/ = a geolocate-collection or geolocate-bulk output
```

It adds a "Known places" section to `out/report.md` and a `known_place` field to `groups.json`. The usual city guesses don't change.

- **Two checks.** MegaLoc similarity picks the 10 most similar references. Then small details (SIFT keypoints) must line up as if one camera had moved. Only photos that pass the second check are **recognised**. Passing only the first is **looks alike**: compare those by eye.
- **What's in it.** [known_places.json](src/geolocate/known_places.json) lists Jeffrey Epstein's own publicly documented properties and where public photos of them are, almost all from Wikimedia Commons (FBI, Palm Beach police and US Virgin Islands government photos). Only add publicly documented properties, not homes of other private people. For another project, pass your own file with `--sources`.
- **No reference photo is kept.** Each one is downloaded into memory, people are masked, and only vectors, keypoint descriptors, the source link, author and licence are saved. Papers, framed photos and personal items are left out by title.
- **Limits.** No match doesn't mean the photo is from somewhere else: most rooms have no reference photo. Furniture and art can move between houses, so a match on one object is weaker than a match on the room.

**Measured** ([details](results/known_places/summary.md)): 100 photos against a sample of 433 references, with no photo in both sets. 23 were recognised and 9 more only looked alike. None was matched to a wrong place, and none of 107 photos from other documents was matched. It works for the townhouse (20 of 40) and Palm Beach (11 of 20), but hardly for the island (1 of 40), where the test photos came from another photographer and the sample covered about a sixth of the references. The full library (about 3,000 photos) hasn't been tested yet.

## Phone demo

A web page where you upload a photo and see the guesses on a map. See [demo/README.md](demo/README.md) to run it on your computer and open it from your phone.

## Measure accuracy

We test on [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m), 5 million street-level photos with known GPS from Mapillary. Its test set is 210K images; we take a fixed random sample of 500 (seed 0).

```bash
python scripts/prepare_osv5m.py -n 500        # ~1 min, pulls only the sampled photos
python scripts/evaluate.py --method geoclip --out results/baseline
python scripts/evaluate.py --method streetclip --out results/country_rerank/streetclip
python scripts/evaluate.py --method retrieval --out results/retrieval
python scripts/evaluate.py --method auto --out results/auto
```

Everyday photos: [Im2GPS](http://graphics.cs.cmu.edu/projects/im2gps/) (Hays & Efros, CVPR 2008), 237 Flickr photos, a standard benchmark in geolocation papers:

```bash
python scripts/prepare_im2gps.py              # ~40 MB
python scripts/evaluate.py --data data/im2gps --name "Im2GPS (237 everyday photos)" --method auto --out results/im2gps/auto
```

The reranking weights were chosen on a **separate** sample of 500 OSV-5M test photos (seed 1, no overlap with the 500 we report on), so the test photos never influenced any setting:

```bash
python scripts/prepare_osv5m.py -n 500 --seed 1 --out data/osv5m_tune --exclude data/osv5m_sample/labels.csv
python scripts/tune_rerank.py --data data/osv5m_tune   # ~12 min of model runs, then a grid search in seconds
```

Scoring follows the geolocation research standard: distance between the guess and the truth, and the share of guesses within 1 / 25 / 200 / 750 / 2500 km (street / city / region / country / continent). We also report the average GeoGuessr score (5000 × e^(−km/1492.7), max 5000).

### Baseline results (500 OSV-5M test photos, CPU)

| Metric | Value |
|---|---|
| Median error | 748 km |
| Avg GeoGuessr score (max 5000) | 2,579 |
| Correct country | 49.2% |
| Within 1 km (street) | 0.0% |
| Within 25 km (city) | 1.2% |
| Within 200 km (region) | 14.6% |
| Within 750 km (country) | 50.0% |
| Within 2500 km (continent) | 75.0% |
| Best of top-5 guesses, median error | 393 km |
| Speed | 0.43 s/image on 4 CPU cores |

Full output: [`results/baseline/`](results/baseline/) (per-image predictions in `predictions.csv`).

**What this tells us**
- It usually gets the continent and about half the time the country, but almost never the city. OSV-5M is hard: many photos are rural roads with few clues.
- The right answer is often among the top 5 guesses (393 km vs 748 km median), so a smarter way of choosing between guesses could help a lot.
- Confidence is meaningful: the more confident half has about half the median error of the less confident half.

### Country reranking results (same 500 photos)

| Metric | Baseline | + StreetCLIP reranking |
|---|---|---|
| Median error | 748 km | 714 km |
| Avg GeoGuessr score | 2,579 | 2,688 (+109) |
| Correct country | 49.2% | 53.4% |
| Within 25 km (city) | 1.2% | 1.8% |
| Within 200 km (region) | 14.6% | 16.0% |
| Within 750 km (country) | 50.0% | 51.6% |
| Within 2500 km (continent) | 75.0% | 79.0% |
| Speed | 0.43 s/image | 1.39 s/image |

Full output: [`results/country_rerank/`](results/country_rerank/) (tuning grid in `tuning.json`).

**What this tells us**
- A real but modest gain: +109 GeoGuessr points per photo (95% bootstrap interval +13 to +209). The top guess changed on 176 of 500 photos: 98 got closer, 78 got further.
- Most of the gain is in getting the country and continent right, which is what the classifier is good at.
- StreetCLIP alone picks the right country 44% of the time, GeoCLIP alone 45% (tuning set); combined, 53-54%. They make different mistakes, which is why combining helps.
- Plain CLIP as the country classifier looked slightly better on the tuning set but was worse on the test set, so it is not used. Lesson: a small gain on 500 photos can be noise.
- The reported "confidence" after reranking does not yet track accuracy (the more confident half is worse). Something to fix before showing confidence in a demo.

### Street-photo lookup and auto (both test sets)

Full output: [`results/retrieval/`](results/retrieval/), [`results/auto/`](results/auto/), [`results/im2gps/`](results/im2gps/). How the lookup was found and checked: [`experiments/chipoint_retrieval/`](experiments/chipoint_retrieval/README.md).

| Metric | Street: StreetCLIP rerank | Street: lookup | Street: **auto** | Everyday: StreetCLIP rerank | Everyday: lookup | Everyday: **auto** |
|---|---|---|---|---|---|---|
| Avg GeoGuessr score | 2,688 | 3,964 | 3,952 | 3,991 | 3,392 | 4,005 |
| Median error | 714 km | 87 km | 86 km | 86 km | 217 km | 86 km |
| Correct country | 53.4% | 80.2% | 79.8% | 76.4% | 62.9% | 76.8% |
| Within street (1 km) | 0.0% | 0.0% | 0.0% | 17.3% | 9.3% | 17.3% |
| Within city (25 km) | 1.8% | 30.0% | 30.2% | 41.8% | 34.6% | 42.2% |
| Within region (200 km) | 16.0% | 62.2% | 62.2% | 60.3% | 49.4% | 61.2% |
| Within country (750 km) | 51.6% | 80.4% | 79.8% | 81.0% | 65.0% | 81.4% |
| Within continent (2500 km) | 79.0% | 91.6% | 91.2% | 93.2% | 82.3% | 93.2% |
| Speed (CPU) | 1.39 s/img | 2.93 s/img | 3.17 s/img | 1.33 s/img | 3.53 s/img | 3.2 s/img |

**What this tells us**
- On street photos the lookup is a huge jump: the right country 80% of the time instead of 53%, and 30% within 25 km instead of 2%.
- On everyday photos it is worse than the old method, because its gallery holds only street photos. A holiday snap of a cathedral has no close match there.
- So `auto` asks a small classifier which kind of photo it is. It was trained on 2,500 photos from neither test set and is right 99% of the time, so `auto` gets the best of both.
- The lookup's confidence is meaningful (more confident half: 29 km median error, less confident half: 304 km). StreetCLIP's is not yet, so on everyday photos the confidence shown is still unreliable.
- Small print: Im2GPS has only 237 photos, so its numbers move by about ±100 GeoGuessr points by chance.

### Clue reading (GeoGuessr-style clues with a local AI)

Can a vision-language model that reads clues (text, signs, road lines, poles, plants) beat or help the current `auto` method? We ran Qwen3.5-2B on every photo, turned its answer into a probability for each country, and used that to reorder `auto`'s candidates. The clue weight was picked with 2-fold cross-validation, so no reported photo influenced its own setting. Full output: [`results/clues/`](results/clues/).

| | Street photos (184 of the 500)* | Everyday photos (237) |
|---|---|---|
| auto, GeoGuessr avg | 4,090 | 4,005 |
| auto + clues, GeoGuessr avg | **4,141** (+51, 95% CI +2 to +123) | 3,971 (-34, 95% CI -89 to -2) |
| auto, correct country | 82.6% | 76.8% |
| auto + clues, correct country | 83.7% | 75.9% |
| Clue reader alone, correct country | 36% | 60% |
| Clue reader speed | ~34 s/photo | ~31 s/photo |

\* The clue reader takes ~30 s per photo on 4 CPU cores, so we stopped the street run at 184 photos (all photos in the sample are random, so this is a fair subset). `auto` scores 4,090 on this subset vs 3,952 on all 500.

**What this tells us**
- The 2B model alone is far weaker than the photo lookup (36% vs 83% correct country on street photos). Most OSV-5M photos are rural roads with no readable text, where it mostly guesses.
- Used as a light second opinion (weight 0.25) it still helps street photos a little: +51 points, and the gain is just above chance level.
- On everyday photos it hurts slightly, so `--method clues` leaves everyday photos unchanged and only shows the clues.
- Listing clues first barely beats asking for the country directly (36% vs 38% street, 60% vs 58% everyday): a model this small doesn't reason much from its own clues.
- The bigger Qwen3.5-4B was no better on a 60-photo check (42% vs 43% correct country alone) and needs about twice the compute ([`results/clues/model_size_check.md`](results/clues/model_size_check.md)).
- Because it is 10x slower for a small gain, `auto` stays the default. `--method clues` is useful when you want to see *why* (the printed clues) or to squeeze out a little more on street photos.

Reproduce (needs the data from the commands above):

```bash
python scripts/cache_candidates.py --data data/osv5m_sample   # auto's raw candidates, ~1 h
python scripts/cache_candidates.py --data data/im2gps
python scripts/cache_clues.py --data data/osv5m_sample          # clue reader, ~30 s/photo, resumable
python scripts/cache_clues.py --data data/im2gps
python scripts/eval_clues.py --data data/osv5m_sample data/im2gps --out results/clues
```

### Zoom in: compare with nearby Mapillary photos

`auto`'s best of its top 5 guesses is often much closer than its first guess. The zoom step looks at real street photos around each of those 5 guesses (16 per guess, at most 2 from one capture drive, spread over ~11 km) and reorders the guesses by how well the best 3 match the photo. Optionally it snaps a guess onto a very close match. Street and everyday photos get separate settings. To keep it affordable on CPU it embeds the Mapillary photos with only the smaller SigLIP2 tower (so400m).

**Leakage guard:** OSV-5M photos *are* Mapillary photos. Without care the zoom step would find the test photo itself, so in evaluation every OSV-5M photo excludes its own image and its whole capture sequence.

Measured on 200 OSV-5M street photos and 200 Im2GPS photos, with settings picked by 2-fold cross-validation so no photo helps choose its own settings ([`results/zoom/summary_zoom.md`](results/zoom/summary_zoom.md)):

| | Street photos (200 of the 500) | Everyday photos (200 of the 237) |
|---|---|---|
| auto, GeoGuessr avg | 4,185 | 3,952 |
| auto + zoom, GeoGuessr avg | 4,127 (-59, 95% CI -144 to +6) | 3,954 (+1, 95% CI -42 to +43) |
| auto, median km | 69 | 94 |
| auto + zoom, median km | 70 | 85 |
| within 1 km, auto → auto + zoom | 0.0% → 0.0% | 16.5% → 16.5% |
| within 25 km, auto → auto + zoom | 32.0% → 32.0% | 42.5% → 43.5% |
| Mapillary photos found per guess | ~13.9 | ~13.7 |
| Extra time, first run | ~94 s/photo | ~69 s/photo |

**What this tells us**
- Zoom in does not help. On street photos it is slightly worse (the gain's 95% CI is -144 to +6); on everyday photos it changes nothing beyond chance.
- It never brings a guess within 1 km that `auto` missed, which was the point of looking closer.
- The two cross-validation halves picked very different settings (street weight 20 vs 0, everyday weight 50 vs 2), another sign there is no real effect to tune.
- A likely reason: 256 px street thumbnails within ~5 km of a guess look much alike from one town to the next, so how well they match says less about the right town than `auto`'s own confidence already does.
- It costs over a minute per photo the first time a place is looked up. `auto` stays the default and `--method zoom` is kept only as an experiment.

Reproduce (needs `MAPILLARY_TOKEN`, resumable, a few hours per set on CPU):

```bash
python scripts/prepare_osv5m.py -n 500
python scripts/cache_candidates.py --data data/osv5m_sample
python scripts/cache_candidates.py --data data/im2gps
python scripts/cache_zoom.py --data data/osv5m_sample --limit 200   # fetch + embed neighbourhoods
python scripts/cache_zoom.py --data data/im2gps --limit 200
python scripts/eval_zoom.py --data data/osv5m_sample data/im2gps --out results/zoom
```

`eval_zoom.py` picks the zoom weight and snap threshold with 2-fold cross-validation (as for clue reading), compares with `auto` on exactly the same photos, and prints settings to copy into `ZoomSettings`. `python scripts/evaluate.py --method zoom --limit 200` runs the whole pipeline end to end with the shipped settings. Note that the shipped `ZoomSettings` (street weight 10, everyday weight 0, no snapping) were set before this measurement; tuned on all 400 photos, the script picks street weight 1 and everyday weight 50, which is no better within chance.

#### Exact-place matching with MegaLoc: stopped at the ceiling check

A second idea: the zoom step above compares photos with the same SigLIP2 embedding the street lookup already uses, which tells regions apart rather than exact spots. [MegaLoc](https://huggingface.co/gberton/MegaLoc), a visual place recognition model, is trained to recognise the *same place*, and with 1024 px Mapillary photos it could snap a guess onto the exact street. That only works if, among the Mapillary photos fetched around a guess, one was taken close to where the test photo was. `scripts/zoom_ceiling.py` checks this from photo positions alone, before any model is run (200 OSV-5M photos, each photo's own image and capture sequence excluded, boxes ~11 km across, 150 photos compared per guess):

| Share of test photos with a Mapillary photo ... | top 2 guesses, ≤100 m | top 2, ≤500 m | top 5 guesses, ≤100 m | top 5, ≤500 m |
|---|---|---|---|---|
| among all photos fetched around the guesses | 4.0% | 5.0% | 5.5% | 7.0% |
| among the 150 compared per guess | 3.0% | 4.5% | 4.0% | 6.5% |
| anywhere near the truth (ignoring the guesses) | 64.0% | 71.0% | 64.0% | 71.0% |
| true position inside a guess's box | 9.5% | | 11.5% | |

**What this tells us**
- The limit is `auto`'s guesses, not Mapillary's coverage: 64% of test locations have another Mapillary photo within 100 m, but the truth lies inside a guess's ~11 km box for only 10-12% of photos (auto's median error is ~70 km).
- Even a perfect exact-place matcher could bring at most ~4-5.5% of street photos within 100 m, so we did not go on to download and run MegaLoc. Guesses 3-5 add little (19 → 23 photos with the truth in a box) while nearly tripling the photos to fetch.
- Exact-place matching becomes worth trying once the guesses are already within a few km, for example after a stronger region step.

Details: [`results/zoom_megaloc/`](results/zoom_megaloc/). The Mapillary client already supports 1024 px thumbnails and dense tiles (`MapillaryClient(thumb_size=1024, per_tile=2000)`), and `src/geolocate/megaloc.py` holds a loader for MegaLoc, which is not yet wired into the zoom step or run.

```bash
python scripts/zoom_ceiling.py --data data/osv5m_sample --limit 200 --guesses 2   # needs zoom_candidates.jsonl and MAPILLARY_TOKEN
python scripts/zoom_ceiling.py --data data/osv5m_sample --limit 200 --guesses 5
```

### A bigger everyday test: im2gps3k (2,997 photos)

With 237 Im2GPS photos, auto's average has a 95% range of about ±179 points, too wide to see small changes. [im2gps3k](https://github.com/Applied-Machine-Learning-Lab/G3) has 2,997 Flickr photos. Its labels (from [G3-checkpoint](https://huggingface.co/Jia-py/G3-checkpoint)) include a Places365 indoor probability, so there is also an **outdoor subset** (`Prob_indoor` < 0.5, 2,467 photos).

| im2gps3k | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| **auto, all 2,997** | **3,482** (±64) | 214 | 67.7% | 13.3% | 32.8% | 49.2% | 68.0% | 84.0% |
| GeoCLIP + StreetCLIP, all | 3,483 | 208 | 67.7% | 13.3% | 32.8% | 49.2% | 68.1% | 84.0% |
| GeoCLIP, all | 3,406 | 241 | 65.3% | 13.1% | 32.2% | 48.1% | 66.6% | 82.3% |
| street-photo lookup, all | 2,776 | 634 | 49.7% | 5.8% | 26.4% | 36.7% | 52.2% | 70.2% |
| **auto, outdoor 2,467** | **3,632** (±65) | 151 | 69.7% | 14.4% | 35.4% | 53.3% | 71.9% | 85.9% |
| GeoCLIP + StreetCLIP, outdoor | 3,634 | 151 | 69.7% | 14.4% | 35.4% | 53.3% | 72.0% | 85.9% |
| GeoCLIP, outdoor | 3,568 | 165 | 67.3% | 14.2% | 35.1% | 52.3% | 70.7% | 84.6% |
| street-photo lookup, outdoor | 3,008 | 428 | 54.3% | 6.5% | 29.4% | 41.5% | 58.0% | 73.9% |

**What this tells us:**
- im2gps3k is harder than Im2GPS: auto scores 3,482 here against 4,005 on the 237 photos.
- The router sends 99% of these photos to GeoCLIP + StreetCLIP, so auto and that method are the same within a few points. The street-photo lookup is ~700 points worse on these photos, so routing them away from it is right.
- The 95% range is now ±64 points, small enough to measure an improvement of ~100 points on everyday photos.
- Cost: about 5 s per photo to cache auto's candidates on this CPU (2,997 photos in 5 hours, partly sharing the CPU with other jobs).

```bash
python scripts/prepare_im2gps3k.py                     # labels + 477 MB of images (resumable)
python scripts/cache_candidates.py --data data/im2gps3k  # ~4-5 h on CPU, resumable per batch
python scripts/eval_everyday.py --data data/im2gps3k data/im2gps --out results/im2gps3k
```

#### Flickr lookup with G3's MP16 index (opt-in, `--method mp16`)

The street-photo lookup searches Mapillary street photos. For everyday photos, a gallery of *Flickr* photos should fit better. [G3](https://github.com/Applied-Machine-Learning-Lab/G3) publishes such an index: `g3.index` holds 4.1M MP16-Pro photo vectors (38 GB) and comes with its query encoder `g3.pth`. The photos' coordinates are in the gated [MP16-Pro dataset](https://huggingface.co/datasets/Jia-py/MP16-Pro). `src/geolocate/mp16.py` rebuilds G3's query vector (CLIP ViT-L/14 plus two learned projections, 2304-d). It memory-maps the index and searches it in one chunked pass for all photos, with no faiss.

**Checks** ([`results/mp16/checks.md`](results/mp16/checks.md)):
- Our vectors find G3's own neighbours: on im2gps3k the top-5 overlap with G3's published neighbour ids is 98.3%.
- The top neighbour is within 25 km of the truth for 33.8% of im2gps3k photos, against 0.4% for a random MP16 photo. On street photos it's 1.0%.
- No test photo is in the gallery.

**Combining it with auto:** auto's top 5 and the lookup's top 5 vote clusters become candidates. Each candidate is scored as score = auto's probability nearby + w × the lookup's vote share within 25 km, where w is set separately for street and everyday photos. With w = 0 this is exactly auto. The table shows 2-fold cross-validation, so no photo helps choose its own weight. The fixed setting is everyday weight 0.2, tuned on im2gps3k, and street weight 0, tuned on OSV-5M; both folds on im2gps3k picked 0.2. `--method mp16` now uses the learned reranker below for everyday photos instead.

| GeoGuessr avg (median km) | im2gps3k outdoor (2,467) | im2gps3k all (2,997) | Im2GPS (237) | OSV-5M street (500) |
|---|---|---|---|---|
| auto | 3,632 (151) | 3,482 (214) | 4,005 (86) | 3,953 (86) |
| MP16 lookup alone | 3,423 (188) | 3,242 (278) | 3,681 (47) | 2,179 (1,188) |
| **auto + MP16** | **3,647 (138)** | **3,495 (202)** | **4,012 (77)** | 3,953 (86)* |
| gain, 95% range | **+15.0 (+7.9 to +22.6)** | +13.3 (+7.2 to +20.3) | +6.9 (−5.8 to +20.5) | 0* |

\* With the shipped setting (street weight 0) street photos are unchanged. Tuned by 2-fold CV inside the OSV-5M sample alone, one fold picked everyday weight 1.5 for its 6 everyday-routed photos, which cost −3.8 points (−9.4 to 0.0).

**What this tells us:**
- The lookup alone is worse on average, but it's the best method at city level: 37.9% of outdoor im2gps3k photos within 25 km, against 35.4% for auto. On Im2GPS its median error is 47 km, against auto's 86 km.
- Combined, it lifts auto by +15 points on outdoor everyday photos, and the 95% range is above 0. It is a real but small gain, mostly from moving guesses that were already in the right region onto the right city (within 25 km: 35.4% → 37.2%; median 151 → 138 km).
- It costs ~40 GB of downloads and a Hugging Face login with the MP16-Pro terms accepted. The search itself used to read the whole 38 GB index per call (~1.5 min, and it crowded out RAM). It now uses a compact copy, see [Fast MP16 lookup](#fast-mp16-lookup-compact-index): about 2 s for one photo, 5.4 GB of RAM. It stays opt-in, and `auto` stays the default.

```bash
hf auth login                           # after accepting the terms at huggingface.co/datasets/Jia-py/MP16-Pro
python scripts/download_mp16.py         # g3.pth, g3.index (38 GB) and the MP16-Pro metadata, resumable
python scripts/build_mp16_compact.py    # compact copy for fast searches (~3 min, 4.2 GB)
python scripts/cache_mp16.py encode     # G3 query vectors for im2gps3k, im2gps, osv5m_sample
python scripts/cache_mp16.py search     # one pass over the index, top-50 -> <data>/mp16_neighbours.jsonl (~12 min)
python scripts/cache_mp16.py check      # overlap with G3's neighbours, near-truth vs chance
python scripts/eval_mp16.py             # results/mp16/summary.md
geolocate photo.jpg --method mp16       # use it
```

##### Smarter combination: a learned reranker (shipped in `--method mp16`)

A single fixed weight undersells the lookup. On its own it is *better* close up (≤25 km: 37.9% vs auto's 35.4%) but *worse* at country level (64% vs 70%), so it should win only on photos where its neighbours clearly agree on one place. `src/geolocate/mp16_rerank.py` scores each candidate of an everyday photo (auto's top 5 and the lookup's top 5 vote clusters) with a logistic regression. The model predicts "within 25 km of the truth" from 15 cheap features and picks the highest score:
- auto's probability and rank;
- the lookup's vote share and rank;
- how many of the top-10 and top-50 neighbours fall within 25 km of the candidate;
- the distance to auto's top guess;
- StreetCLIP's probability for the candidate's country;
- interactions with the top-1 similarity and with auto/lookup agreement.

The model is 15 coefficients in `src/geolocate/mp16_rerank.npz`, scored with numpy. Street photos still keep auto's guesses.

Evaluation (`scripts/eval_mp16_rerank.py`, only cached candidates):
- **im2gps3k:** 5-fold cross-validation split by photographer (198 Flickr owners), so nobody's photos are in both training and test.
- **Im2GPS and OSV-5M:** trained on all of im2gps3k, then tested there.
- **No leakage:** none of the top-10 neighbours of any im2gps3k photo was taken by the same photographer.

| GeoGuessr avg (median km) | im2gps3k outdoor (2,467) | im2gps3k all (2,997) | Im2GPS (237) | OSV-5M (500) |
|---|---|---|---|---|
| auto | 3,632 (151) | 3,482 (214) | 4,005 (86) | 3,953 (86) |
| auto + mp16, fixed weight 0.2 | 3,647 (138) | 3,495 (202) | 4,012 (77) | 3,953 (86) |
| rule: lookup's top cluster if ≥3 of its top-10 neighbours agree | 3,685 (114) | 3,530 (175) | 4,040 (27) | 3,953 (86) |
| **learned reranker (logistic regression)** | **3,708 (102)** | **3,551 (152)** | **4,068 (20)** | 3,951 (87) |
| learned reranker (gradient boosting) | 3,715 (95) | 3,544 (143) | 3,996 (26) | 3,952 (86) |
| logistic regression vs fixed, 95% range | **+60.0 (+31.0 to +86.3)** | +56.0 (+32.1 to +80.8) | +56.6 (−1.3 to +119.6) | −1.2 (−3.6 to 0.0) |
| logistic regression vs auto, 95% range | +75.1 (+46.1 to +102.7) | +69.3 (+45.1 to +95.1) | +63.5 (+4.3 to +126.4) | −1.2 (−3.6 to 0.0) |

**What this tells us:**
- Knowing *when* to trust the lookup is worth five times the fixed weight: +75 points over auto on outdoor everyday photos instead of +15.
- The guesses within 25 km rise from 35.4% to 42.1%, and the median error falls from 151 km to 102 km.
- The model mostly learns one thing: trust a place where many of the top-10 neighbours agree. Even the one-line rule gets most of the gain (+53 over auto).
- Gradient boosting is no better on im2gps3k and worse on Im2GPS (it overfits), so the logistic regression is shipped.
- Dropping the country feature costs ~17 points.
- On OSV-5M, only the 6 photos the router calls everyday photos can change; they lose 1.2 points per photo on average over the 500.
- The end-to-end run of `--method mp16` on Im2GPS reproduces the cached result (4,068, 19.7 km median, 51.9% within 25 km; one photo crosses the 1 km line from coordinate rounding), at 9.7 s per photo in one batch: [`results/mp16_rerank/end_to_end/`](results/mp16_rerank/end_to_end/).

```bash
pip install scikit-learn                          # evaluation only; the shipped model needs numpy alone
python scripts/eval_mp16_rerank.py --save-model   # results/mp16_rerank/summary.md, src/geolocate/mp16_rerank.npz
```

##### Clues and place names in the reranker: tried, not shipped

The local clue reader (Qwen3.5-2B) read 1,000 outdoor im2gps3k photos, and its country answer and the place names it found became extra features and candidates. That gained +16 GeoGuessr points (95% range −7 to +40, so possibly chance), and on Im2GPS it lost 43 (−102 to −5). Only 86 photos gave a place name, and only 17 of those had one near the true place. So `--method mp16` is unchanged. Details: [`results/clue_rerank/summary.md`](results/clue_rerank/summary.md).

##### Improvement loop: +576 on held-out photos, research scripts only

An 18-round loop combined the existing sources with five image-text models that match a photo to city names, plus 20,000 Wikidata sights, in one probability map per photo. On 735 held-out outdoor im2gps3k photos, scored once at the end, it reaches **4,309 GeoGuessr points against 3,733** for the retrained reranker: +576, 95% range +471 to +682. Guesses within 25 km go from 40.5% to 50.2%.

It is not in `--method mp16`. The three strongest models need about 33 seconds per photo on a laptop CPU and about 32 GB of downloads, and two of them are licensed for non-commercial use only. Step-by-step numbers and limits: [`results/loop/summary.md`](results/loop/summary.md).

##### Fast MP16 lookup (compact index)

A full scan of the 38 GB index took ~1.5 minutes per call, and on a 14-photo test it filled the RAM (75 minutes in all). `scripts/build_mp16_compact.py` builds, once and in ~3 minutes, a compact copy: PCA to 512 dimensions, float16, 4.2 GB, kept in RAM. A search takes the top 1,000 rows from it in one pass for all photos, then rescores those rows exactly with the original vectors.

The check against the full scan passes:
- **Neighbours:** top-50 neighbours identical for 100% of photos on all three test sets.
- **Scores:** reranker scores within 1 point.
- **Speed:** index search ~2 s for one photo, 0.9 s for 14 photos.
- **Memory:** peak RAM 5.4 GB.
- **End to end:** `geolocate-place --method mp16` on 14 photos took 79 s instead of ~75 min.

`--method mp16` uses the compact copy when it exists; `MP16Settings(exact=True)` keeps the full scan. Details: [`results/mp16_fast/summary.md`](results/mp16_fast/summary.md).

```bash
python scripts/build_mp16_compact.py              # once, ~3 min, 4.2 GB in ~/.cache/geolocate/g3
python scripts/check_mp16_compact.py              # compare with the full scan, time it
```

## Ideas for next steps

- Use Chipoint's photo gallery (14.5M Flickr photos) for everyday photos too, if its image model can be identified (likely DINOv3, which needs accepting Meta's licence).
- Clue reading with a bigger vision-language model on a GPU (Qwen3.5-9B or larger), and reading street names or shop names to search maps for the exact street.
- Calibrate the confidence of the plain `geolocate` command as well (`geolocate-place` and `geolocate-collection` are done).
- A fast search index (e.g. FAISS) to cut the lookup from seconds to milliseconds.
- Document collections: exact-property matching (satellite or aerial tiles of the guessed city, matched against roof and garden shapes), and learning the view-joining threshold from labelled collections. A higher-resolution label pass is not worth it: photos are already read at their native embedded size.

## Project layout

```
src/geolocate/
  exif.py      read GPS from photo metadata
  model.py     GeoCLIP wrapper (batched, CPU or GPU)
  country.py   zero-shot country classifier (StreetCLIP or CLIP)
  rerank.py    combine GeoCLIP guesses with the country classifier
  retrieval.py street-photo lookup in the Chipoint v2 gallery
  router.py    street photo or everyday photo? picks the method (router.npz = weights)
  clues.py     GeoGuessr-style clue reading with a local vision-language model (Qwen3.5)
  zoom.py      zoom in: rerank the top guesses with nearby Mapillary street photos
  mapillary.py Mapillary API client with an on-disk cache
  megaloc.py   loader for the MegaLoc place recognition model (groups photos of the same place)
  collection.py the `geolocate-collection` command: PDFs -> masked photos -> groups -> city guesses
  bulk.py      the `geolocate-bulk` command: download in batches, keep only masked photos, delete originals
  neighbourhood.py opt-in ~1 km areas where several views agree (`--detail neighbourhood`, `geolocate-area`)
  masking.py   masks every person with solid grey before a photo is saved or shown
  mask_fill.py what the models see for a masked photo (--fill; default grey, see results/mask_fill)
  doc_clues.py place names, countries, dates (and an address count) from document text
  trips.py     known trips and places as a gentle nudge (`--trips`, `geolocate-trips`)
  known_places.py recognise places from public reference photos (`geolocate-known`; places in known_places.json)
  season.py    season in a photo vs the dates of the known stays (season.npz, climate.npz)
  photo_text.py read text inside photos: Tesseract OCR or the local Qwen3.5 VLM
  mp16.py      Flickr lookup with G3's MP16 index: memory-mapped search, G3 query encoder, MP16Locator
  mp16_rerank.py learned reranker for auto + MP16 (mp16_rerank.npz = weights)
  calibration.py evidence share + masked fraction -> chance of being within 25 km
  clue_rerank.py clue and place-name features for the reranker (evaluation only, did not win)
  geo.py       distances, GeoGuessr score, reverse geocoding, map links
  cli.py       the `geolocate` command
scripts/
  prepare_osv5m.py   download the street-photo evaluation sample
  prepare_im2gps.py  download the everyday-photo test set
  prepare_im2gps3k.py download im2gps3k (2,997 everyday photos, with an outdoor subset)
  evaluate.py        score a method (--method auto | mp16 | retrieval | streetclip | geoclip | clip)
  train_router.py    train the street/everyday classifier
  tune_rerank.py     choose reranking weights on a separate tuning sample
  cache_candidates.py / cache_clues.py / eval_clues.py   measure clue reading
  cache_zoom.py / eval_zoom.py                            measure zoom in
  zoom_ceiling.py                                         can exact-place matching help? (Mapillary photos near the truth)
  eval_everyday.py                                        score auto and its parts on everyday photos (all / outdoor)
  download_mp16.py / cache_mp16.py / eval_mp16.py         Flickr lookup with G3's MP16 index
  eval_mp16_rerank.py                                     learned reranker for auto + MP16 (trains mp16_rerank.npz)
  build_mp16_compact.py / check_mp16_compact.py           compact MP16 index (PCA-512 float16) and its check
  eval_place_mp16.py                                      geolocate-place with mp16 on photographer groups
  prepare_people_set.py / eval_mask_fill.py              mask im2gps3k photos with people; compare mask fills
  cache_clue_text.py / eval_clue_rerank.py               read clues and text with the VLM; test them in the reranker
  cache_masked_evidence.py / eval_confidence.py          how honest is the confidence on masked photos? fit the calibration
  prepare_season_set.py / train_season.py / eval_season.py  the season check: data, training, test
  eval_trips.py                                          known trips: help and harm, with simulated records
  loop_*.py                                              the improvement loop (research; see results/loop/NOTES.md)
tests/               unit tests (run with `pytest`)
```

## Credits

- GeoCLIP: Vivanco Cepeda, Nayak, Shah. *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization*, NeurIPS 2023 (MIT license).
- StreetCLIP: Haas, Alberti, Skreta. *Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization*, 2023 (CC BY-NC 4.0).
- OSV-5M: Astruc et al., CVPR 2024 (images CC-BY-SA, from Mapillary).
- Chipoint v2: Chiikabu Labs, street-photo gallery and projection heads (MIT).
- SigLIP2: Tschannen et al., 2025 (Apache-2.0).
- Mask2Former: Cheng et al., CVPR 2022 (MIT), COCO instance weights via Hugging Face.
- MegaLoc: Berton & Masone, CVPR 2025 Workshops (MIT).
- Qwen3.5: Qwen team, Alibaba, 2026 (Apache-2.0).
- Im2GPS: Hays & Efros, CVPR 2008; ground truth via GeoEstimation (Müller-Budack et al., ECCV 2018).
- Reverse geocoding: GeoNames via `reverse_geocoder`.
- Mapillary: street-level imagery, CC BY-SA 4.0.
- MegaLoc: Berton & Masone, *MegaLoc: One Retrieval to Place Them All*, CVPR 2025 Workshops (MIT license).
- G3: Jia et al., *G3: An Effective and Adaptive Framework for Worldwide Geolocalization Using Large Multi-Modality Models*, NeurIPS 2024 (index and encoder from Jia-py/G3-checkpoint; MP16-Pro metadata from the gated Jia-py/MP16-Pro dataset, under its own terms).
- im2gps3k: Vo, Jacobs, Hays, ICCV 2017; labels with Places365 scene probabilities via GeoEstimation and G3.
