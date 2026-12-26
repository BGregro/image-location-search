# Improvement loop on everyday outdoor photos

**On held-out photos the best version scores 4,309 GeoGuessr points against 3,733 for the baseline: +576, 95% range +471 to +682** (+431 to +729 when resampling photographers). Guesses within 25 km go from 40.5% to 50.2%, and the median error from 118 km to 25 km.

It is a research result in `scripts/loop_*.py`. The package and `--method mp16` are unchanged.

- **Finish rule:** (a), five ideas dropped in a row (rounds 14 to 18), after 18 rounds and 44.9 hours of computer-on time.
- **Ideas tried:** 18 rounds with about 35 logged variants; 7 kept, 11 dropped. More tries mean more chance wins on DEV, which is why LOCKED exists.
- **Photos:** im2gps3k outdoor, split by photographer: DEV 1,732 photos (142 photographers), LOCKED 735 photos (49 photographers). LOCKED was scored once, after the loop ended.

## LOCKED, step by step

Each row adds one kept idea to the row above.

| step | GeoGuessr | <=25 km | <=200 km | median km | gain vs BASELINE (95%) | by photographer | gain vs previous step (95%) |
|---|---|---|---|---|---|---|---|
| BASELINE | 3,732.9 | 40.5% | 54.4% | 118 | - | - | - |
| 1: one pooled probability map, best expected score | 3,802.6 | 38.4% | 54.4% | 114 | +69.7 (+6 to +133) | +4 to +165 | +69.7 (+6 to +133) |
| 5: likelihood training, region classifier, StreetCLIP names | 3,892.5 | 39.0% | 57.8% | 104 | +159.6 (+85 to +237) | +66 to +318 | +89.9 (+34 to +147) |
| 6: SigLIP2-giant names | 3,906.3 | 39.6% | 57.0% | 99 | +173.4 (+96 to +252) | +102 to +301 | +13.8 (-43 to +70) |
| 7: MetaCLIP 2 huge names | 4,105.5 | 43.9% | 62.3% | 62 | +372.6 (+280 to +464) | +276 to +515 | +199.1 (+130 to +270) |
| 10: MetaCLIP 2 giant names | 4,199.4 | 46.4% | 65.4% | 48 | +466.5 (+370 to +564) | +318 to +605 | +93.9 (+38 to +153) |
| 12: Perception Encoder G names | 4,294.4 | 46.7% | 68.6% | 38 | +561.5 (+460 to +664) | +420 to +718 | +95.1 (+38 to +155) |
| 13: 20,000 sights (final best) | 4,309.2 | 50.2% | 69.7% | 25 | +576.3 (+471 to +682) | +431 to +729 | +14.8 (-21 to +51) |

## Does the gain hold?

Yes. The gain is +576 on LOCKED and was +696 on DEV, so about 83% of it carries over. Some shrinkage is expected, because ideas were picked by their DEV score.

- **Clear steps:** 1, 5, 7, 10 and 12 are each beyond chance on LOCKED. The three strongest image models (7, 10, 12) bring +388 of the +576.
- **Unclear steps:** SigLIP2-giant (6, +14) and the sights (13, +15) are within chance on LOCKED. They may add little or nothing.
- **Close guesses came late:** steps 1, 5 and 6 raise the average score but have fewer guesses within 25 km than the baseline. Only step 7 passes it.

On the guard sets, the final version scores 4,534 on Im2GPS (237 photos; baseline 4,045) and 3,965 on 500 OSV-5M street photos (baseline 3,951). Every kept idea was checked against these sets, so they are not untouched data.

## How it works

One probability map per photo, built from GeoCLIP, MP16 Flickr neighbours, Mapillary street neighbours, a region classifier trained on MP16 vectors, city and country names matched by five image-text models, and 20,000 Wikidata sights matched by two of them. The pooling weights are trained so that the true place gets a high probability. The guess is the point with the highest expected GeoGuessr score. Photos the router calls street photos keep the baseline guess.

## Limits

- **LOCKED is not fully fresh.** The older features, mp16 weights and default settings were developed on all of im2gps3k, LOCKED included. It is fresh only for what this loop added.
- **The image models may have seen some test photos.** They were trained on large web collections and im2gps3k comes from Flickr. This was not checked.
- **Slow and large.** The three strongest models take about 5, 11 and 17 seconds per photo on this laptop CPU, plus about 32 GB of downloads.
- **Licence.** Both MetaCLIP 2 models are CC-BY-NC-4.0 (non-commercial). Perception Encoder is Apache 2.0, and Wikidata is CC0.
- **Long rounds.** Rounds 10 (7.4 h) and 12 (12 h) went over the 4-hour limit, because of the image features.
- **The 48-hour mark** passed while the LOCKED features were being computed, after rule (a) had already ended the search.

## Not scored as rounds

Image crops, Apple DFN5B, Perception Encoder L and a second centre-square view were checked on part of the data and stopped, because none helped. These count as extra tries. The router probability was not tried: only 15 DEV photos go to the street method, so a change could not show. Int8 versions of the models were looked at only to save time and are not used.

Every round is in [LOG.md](LOG.md); caches and how to rerun are in [NOTES.md](NOTES.md).
