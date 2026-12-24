# Known places: does it recognise the right property?

`geolocate-known`, 2026-12-24, cloud CPU. No photos are stored here, only counts.

## Test

- **References (433):** an even sample of the Wikimedia Commons photos: 180 of the Manhattan townhouse (files below EFTA00000838), 220 of Little Saint James (FBI search photos), 33 of Palm Beach (every second photo).
- **Test photos (100), none of them a reference:** 40 of the townhouse (files from EFTA00000838 on), 40 of Little Saint James taken for the US Virgin Islands government, and 20 of the remaining Palm Beach photos.
- **Other photos (107):** the project's own three test PDFs, which should mostly match nothing. One of them (EFTA00000333, a closet shelf) belongs to the townhouse set; it was left out of the references and not matched.
- All photos had people masked. The right answer is the property named by Commons.

## Result

| Test photos | Recognised | Only looks alike | Wrong place |
|---|---|---|---|
| Manhattan townhouse (40) | 12 | 8 | 0 |
| Palm Beach (20) | 11 | 0 | 0 |
| Little Saint James (40) | 0 | 1 | 0 |
| Other documents (107) | 0 | 0 | 0 |

- **Without the similarity floor there was 1 wrong match in 100.** A Palm Beach hallway matched an island living room on 43 details at similarity 0.12. That fits one artwork seen in both, though it wasn't checked by eye. So a match now also needs overall similarity of at least 0.2, which cost 1 correct match.
- **The island is weak.** The references were a sixth of what Commons has, and the photos come from a different photographer. More references may help; that is not measured.
- **Palm Beach is the easiest case:** references and test photos come from the same police visit.

## Read this with care

- The two similarity thresholds (0.2 and 0.3) were picked on these same photos, so 0 wrong is somewhat optimistic. The highest similarity to a wrong place was 0.16.
- A library seven times bigger has more chances for a wrong match. Check recognised groups by eye.
- Separately, the detail check was run on 691 pairs of photos within the project's PDFs. Of 363 pairs that the collection tool keeps in different groups, 3 passed. All 3 were looked at and show the same place (a shelf, a floor, a gate), so the check can also find links that grouping misses.
