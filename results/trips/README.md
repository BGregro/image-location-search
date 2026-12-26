# Known trips: does the nudge help, and what do wrong records cost?

Real photos, **simulated records**: 237 Im2GPS photos with GeoCLIP's top 1000 points, and for each photo a made-up list of 100 visited places (true spots of other test photos, moved 0-40 km as an airport would be). Averages over 3 random lists per photo. Made with `scripts/eval_trips.py`.

What it shows:
- With the default strength, a list holding the true place lifts "within 25 km" from 46.8% to 52.7% without a date, and to 63.6% with the right date.
- A list that misses the true place costs 1.2 points within 25 km, and the median error rises from 47 to 78 km.
- Stronger settings gain more when the list is right and lose more when it isn't (43.7%). The default was set before this test and kept as a middle way, not tuned on it.

What it doesn't show: how often a real photo's place is in the real records, or how often a usable date is found. "True place listed" is assumed here, not measured. The auto and mp16 methods were not run.

| Records | GeoGuessr avg | Median km | <=25 km | <=200 km |
|---|---|---|---|---|
| photos only | 3,896 | 47 | 46.8% | 61.6% |
| default (x2-3, dated x8): true place listed, no date | 3,958 | 21 | 52.7% | 64.8% |
| default (x2-3, dated x8): true place listed, right date | 4,268 | 17 | 63.6% | 78.2% |
| default (x2-3, dated x8): true place listed, wrong date | 3,960 | 22 | 52.7% | 64.4% |
| default (x2-3, dated x8): true place missing, no date | 3,863 | 78 | 45.6% | 59.9% |
| default (x2-3, dated x8): true place missing, wrong date | 3,861 | 76 | 45.6% | 60.1% |
| weaker (x1.5-2, dated x4): true place listed, no date | 3,914 | 26 | 49.9% | 62.9% |
| weaker (x1.5-2, dated x4): true place listed, right date | 4,078 | 20 | 57.4% | 70.2% |
| weaker (x1.5-2, dated x4): true place listed, wrong date | 3,936 | 26 | 49.8% | 63.9% |
| weaker (x1.5-2, dated x4): true place missing, no date | 3,890 | 73 | 46.0% | 60.8% |
| weaker (x1.5-2, dated x4): true place missing, wrong date | 3,870 | 75 | 45.7% | 60.5% |
| stronger (x4-8, dated x30): true place listed, no date | 4,081 | 20 | 56.7% | 69.6% |
| stronger (x4-8, dated x30): true place listed, right date | 4,501 | 15 | 70.0% | 85.9% |
| stronger (x4-8, dated x30): true place listed, wrong date | 4,016 | 20 | 56.3% | 68.1% |
| stronger (x4-8, dated x30): true place missing, no date | 3,792 | 103 | 43.7% | 57.4% |
| stronger (x4-8, dated x30): true place missing, wrong date | 3,796 | 106 | 43.7% | 57.1% |

## A first real flight list

A public index of flights 1991-2019 (dates, airports, aircraft; no passenger data in the file) gave 2,425 private-aircraft legs, which became 2,748 stays at 223 places. Commercial bookings were left out: they belong to individual travellers, not to an aircraft. The list itself is not in this repository because its source states no licence.

Effect on the 27 place groups of the first collection test, estimated from each group's stored top 3 guesses (not a full re-run): the records would change three or four guesses, all with under 20% confidence. There is no known answer for those groups, so this says nothing yet about accuracy. The garden group near the Sao Paulo house stays in Kenya, because Brazil is not among its top 3 guesses.
