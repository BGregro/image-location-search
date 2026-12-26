# The season check: can the season in a photo pick the right visit?

Photos: OSV-5M test photos with capture dates, spread evenly over the months, at most 3 per photographer. 1,815 for training, 585 from other photographers for testing. Weather and climate: ERA5. Made with `prepare_season_set.py`, `train_season.py` and `eval_season.py`.

## Reading the season

- Temperature is off by 3.8 C on average (correlation 0.83 with the day's real temperature).
- Snow: found in 14 of 25 photos taken on snowy days, and wrongly reported in 0.7% of the others.

How often the real date fits better than a random date at the same place (50% = guessing):

| Places | Photos | Usual climate of the month | Measured weather of the day |
|---|---|---|---|
| all places | 585 | 62% | 62% |
| strong seasons (>15 C swing) | 242 | 73% | 69% |
| weak seasons (<=8 C swing) | 194 | 51% | 56% |

**The weather of the actual day did not help** (62% with either, and worse where seasons are strong), so the tool uses the usual climate, which needs no download.

## With trip lists

Simulated lists of 100 visited places, the photo's date hidden (2 random lists per photo, GeoCLIP only):

| Trip list | Median km | <=25 km | <=200 km | GeoGuessr avg | season's gain (95% range) |
|---|---|---|---|---|---|
| photos only | 960 | 2.7% | 16.9% | 2,426 |  |
| no trip list, photo date known, no season | 960 | 2.7% | 16.9% | 2,426 |  |
| no trip list, photo date known, with season | 981 | 2.9% | 17.3% | 2,427 | +1 (-54 to +58) |
| true place listed, only the real stay, no season | 874 | 5.1% | 22.0% | 2,531 |  |
| true place listed, only the real stay, with season | 845 | 6.4% | 24.0% | 2,585 | +54 (+27 to +84) |
| true place listed, real stay + 2 others, no season | 852 | 5.6% | 23.3% | 2,566 |  |
| true place listed, real stay + 2 others, with season | 852 | 5.8% | 23.2% | 2,574 | +8 (-12 to +27) |
| true place listed, real stay + 11 others, no season | 824 | 6.3% | 24.6% | 2,603 |  |
| true place listed, real stay + 11 others, with season | 827 | 6.3% | 24.9% | 2,609 | +6 (-9 to +23) |
| true place listed, real stay missing (3 others), no season | 852 | 5.6% | 23.3% | 2,566 |  |
| true place listed, real stay missing (3 others), with season | 861 | 5.7% | 22.6% | 2,561 | -5 (-24 to +16) |
| true place not listed, no season | 971 | 2.5% | 16.6% | 2,425 |  |
| true place not listed, with season | 987 | 2.6% | 16.5% | 2,421 | -4 (-12 to +5) |

- It helps when the true place has one documented stay. With several stays the average is close to "any time of year", and the gain is within noise.
- Wrong or incomplete lists: no measurable harm.
- **Tried and left out:** using a known photo date plus the season to judge every place on Earth, without a trip list (+1, range -54 to +58).

These are street photos, which GeoCLIP places poorly (median 960 km), and the lists are simulated. The gain on real document photos is not measured.
