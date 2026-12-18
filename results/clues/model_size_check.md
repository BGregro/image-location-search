# Does a bigger clue reader help? Qwen3.5-2B vs Qwen3.5-4B

Same 60 OSV-5M street photos (the first 60 of the 500-photo sample), same 2-fold cross-validation (scripts/eval_clues.py with --only-ids-from).

| | Qwen3.5-2B | Qwen3.5-4B |
|---|---|---|
| Clue reader alone, correct country (after listing clues) | 43.3% | 41.7% |
| Clue reader alone, correct country (answering directly) | 40.0% | 43.3% |
| auto, GeoGuessr avg | 4,044 | 4,044 |
| auto + clues (2-fold CV) | 4,059 (+15) | 4,057 (+13) |
| Speed | ~33 s/photo on 2 threads (sharing the CPU with a second run) | ~40 s/photo on all 4 threads: about 2x the compute |

On this small sample the 4B model is no better and twice as slow, so the 2B model stays the default.
