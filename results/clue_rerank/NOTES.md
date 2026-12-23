# Notes and deviations

- **No population or feature type.** The offline GeoNames table that `doc_clues.py` uses (from `reverse_geocoder`)
  has only coordinates, name, region and country. Getting population means downloading another GeoNames file, which
  I did not do without asking. Stand-in: the number of MP16 photos within 25 km of the place. Feature type is always
  "P" (populated place).
- **Masked evidence was recomputed.** Part 3 was meant to use existing caches only, but the mask-fill run saved just
  the top 5 guesses per photo, and the confidence needs the whole candidate cloud. `scripts/cache_masked_evidence.py`
  recomputed it for the 600 masked photos (about an hour, masked copies only, no downloads).
- **Two passes per photo instead of one.** On 30 photos the one-pass prompt did not hurt the country answer (63% vs
  60% right), but much of its text was invented (scene descriptions, one word repeated dozens of times): text "read"
  in 19 of 30 photos against 9. The place names depend on that text, so the slower second pass was used.
- **Speed.** At 2 processes x 2 threads, 147 s per photo per process (median): about 20.5 hours for 1,000 photos, not
  "a few hours". The Im2GPS text pass was interrupted once (the PC was shut down) and resumed.
