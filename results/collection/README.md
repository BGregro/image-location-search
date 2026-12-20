# geolocate-collection: auto vs. mp16 on the three-PDF test collection

Input: three PDFs. Two single-photo PDFs show binder shelves. The third is a 106-page document whose pages 32–46 show one house in São Paulo. Altogether 107 photos (one blank photo skipped). The house's location was used **only to score** the output; it was never given to the tool. This README records numbers only: the masked photos, contact sheets and reports stay on the local machine.

Machine: Windows 11 laptop, CPU only, 31.5 GB RAM. Every run uses the same masked photos and MegaLoc embeddings. The cloud report from the first `auto` test (`tests/collection/report.md`) was not available here, so `auto` was re-run on this machine as the baseline.

## Runs

| run | views → places | time | peak RAM |
|---|---|---|---|
| `--method mp16` (first run: extract, mask, embed, locate) | 46 → 27 | 1,125 s | 19.9 GB |
| `--method auto` (photos and MegaLoc cached, auto evidence computed) | 46 → 27 | 585 s | 12.3 GB |
| `--method mp16 --group-threshold 0.4` (cached) | 39 → 25 | 13 s | 0.4 GB |
| `--method mp16 --group-threshold 0.6` (cached) | 56 → 27 | 24 s | 0.5 GB |

`mp16` evidence now comes from `SamePlaceLocator(method="mp16").evidence(...)`, the same evidence `geolocate-place --method mp16` uses. Its cache is `evidence_mp16v2.npz`, so an old v1 cache is never reused.

## The house (pages 32–46)

Distance is from the guessed city to the house.

| run | facade (p45–46) | garden + pool (p39–42) | joined? | indoor (p32–38) | p43 |
|---|---|---|---|---|---|
| auto, 0.5 | São Paulo, **11 km**, medium | Nairobi, 9,289 km, medium | no | 7 separate places, all wrong (1,678–18,375 km), low | Buenos Aires, 1,672 km, low |
| mp16, 0.5 | Rio de Janeiro, 360 km, medium | Nairobi, 9,289 km, medium | no | p32–34, 36, 38 joined: Guatemala City, 6,380 km, low; p35, p37 apart, also wrong | Buenos Aires, 1,672 km, low |
| mp16, 0.4 | Rio de Janeiro, 360 km, medium | Nairobi, 9,289 km, medium | no | p32–36, 38 joined: Guatemala City, 6,380 km, low; p37 apart | Buenos Aires, 1,672 km, low |
| mp16, 0.6 | Rio de Janeiro, 360 km, medium | Nairobi, 9,289 km, **high** (split into two views that "agree") | no | as at 0.5 | Buenos Aires, 1,672 km, low |

**Does mp16 move the garden from Nairobi to São Paulo? No.** Both methods put 91–100% of each garden photo's evidence in Kenya. mp16 also moves the facade from São Paulo (11 km) to Rio de Janeiro (360 km). At 0.6 the garden splits into two views of the same scene, and those two views then "agree", which raises a wrong answer to **high** confidence.

### Why the garden goes to Nairobi (diagnostic, not a tool change)

The garden photos have several people in them, and the grey silhouettes cover 10–11% of each photo. As a test, each garden photo was cropped to its largest strip with no masked pixels (the side of the photo away from the people). That crop was embedded instead, with all other photos unchanged:

| evidence for the garden | auto | mp16 |
|---|---|---|
| whole masked photo | Kenya 98–100% | Kenya 91–97% |
| largest unmasked strip | **Brazil 97–100%** | Brazil 82–97% |
| resulting place for p39–42 | Taboão da Serra (São Paulo metro), 13 km, medium | Campo Mourão, 558 km, low |

So the large grey shapes, not the garden itself, are what pull the guess to Nairobi. Masking is unchanged and must stay so: the crop uses only pixels of the already masked photo, with fewer pixels than before. A "person-free crop" evidence step is a possible general fix (see below). It is not in this PR.

### What blocks the join even when the garden is right

Even with the cropped evidence, the garden (p39–42) and the facade (p45–46) stay apart. The joining rule only looks at pages within 2 of each other, and here the gap is 3 pages (42 → 45). Page 44's photo was skipped as blank, and page 43 holds an unrelated-looking photo.

Tested: counting the gap in pages that hold a kept photo (with a raw cap of 4 pages). Results:
- **Real runs:** no change. auto 27 → 27 places, mp16 at 0.4/0.5/0.6: 25 → 25, 27 → 27, 27 → 27. No new merge anywhere.
- **What-if runs with the cropped garden:** the garden and facade join (27 → 26, the only change), in both auto and mp16.

The task allowed a rule change only if the garden lands near São Paulo in a real run. It doesn't, so **the joining rule is unchanged** in this PR.

## Labels on the binder shelves (two single-photo PDFs)

- **Resolution:** both PDFs embed a 1152 × 769 PNG, shown smaller on the page. `geolocate-collection` already saves photos at the native embedded size (1152 × 769), so no resolution is lost before text reading.
- **Letter height at native resolution:**
  - EFTA00000333 (closet shelf): the spine and box labels are **about 3–4 px** tall. That is below the ~10 px limit. The pixels don't hold the letters, so no model can read them.
  - EFTA00000525 (binder row): the label lines are **8–10 px** tall. That's borderline; large printed capitals are readable.
- **Tiled reading:** 3 × 3 overlapping tiles at native size, each upscaled 3× (Lanczos), transcribed by local Qwen3.5, then the GeoNames place filter.
  - 2B, both photos, 18 tiles, 39–114 s per tile:
    - EFTA00000333: no place names; a few box-label fragments.
    - EFTA00000525: most large binder titles are read correctly, including one country name (Brazil) and a resort name (St Barts, not in the gazetteer under that spelling). There are also clear inventions: a counted "BOOK 1 … BOOK 17" list and made-up titles. The place filter kept Brazil (correct text) and two false places from invented or ordinary words.
  - 4B (EFTA00000525 only, the 3 middle-row tiles that hold the labels, 109–143 s per tile; EFTA00000333 was not re-run because its pixels hold no letters): more large titles read correctly than 2B, but still some invented or misread lines. The place filter kept Brazil (twice) and Spain from real text, plus **8 false places** made from surnames and ordinary words (for example "sunset", "orange", "terrace").
- **Use as a location clue:** weak even when read correctly. Binder titles name what is *inside* the binders (trips, properties), not where the shelf is, so "Brazil" on a binder says nothing about the room. With 2–8 false places per photo from the gazetteer filter, the VLM label reading stays opt-in (`--photo-text vlm`) and should not feed the location by default. Part 3 stopped here, inside its one-hour limit.

## Recommendation

- **Keep `--group-threshold 0.5` and the current joining rule as defaults.** 0.4 merges more indoor pages into one confidently wrong place. 0.6 splits one scene into near-duplicate views whose agreement inflates confidence (Nairobi became "high").
- **Keep `auto` as the default method for collections.** On this house, `mp16` is worse on the facade (360 km vs 11 km), no better on the garden, and slower (1,125 s and 19.9 GB vs 585 s and 12.3 GB for the evidence step).
- **Next general fix worth testing:** person-free crops for photos with large masked areas, together with counting page gaps in photo-bearing pages. Together they joined the house correctly in the what-if run without changing any other place. Both need a labelled multi-collection test before becoming defaults.
