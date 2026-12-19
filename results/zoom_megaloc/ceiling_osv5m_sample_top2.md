# Ceiling check for exact-place zoom: osv5m_sample

200 photos, auto's top 2 guesses, boxes of ±0.05° (~11 km across), up to 2000 photos per tile, 150 sampled per guess (≤3 per sequence). Each photo's own image and capture sequence excluded.

| Share of test photos with a Mapillary photo ... | ≤100 m | ≤500 m |
|---|---|---|
| among all photos fetched around the top guesses | 4.0% | 5.0% |
| among the 150 sampled per guess | 3.0% | 4.5% |
| anywhere near the truth (coverage, ignoring guesses) | 64.0% | 71.0% |

- True position inside a guess's box: 9.5%
- Photos fetched per test photo (all guesses): median 7184
- Tiles that hit the 2000-photo limit (so the fetch is incomplete there): 512 of 1596
