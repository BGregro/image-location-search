"""Append a round to results/loop/LOG.md: python scripts/loop_round.py ROUND "idea" NEW BEST MINUTES"""
import sys
import loop_score as S
r, idea, new, best, mins = sys.argv[1:6]
c = S.compare(new, best, verbose=False); d = c["dev0"]
f = lambda k: f"{c[k]['gain']:+.1f} ({c[k]['ci'][0]:+.0f} to {c[k]['ci'][1]:+.0f})"
row = f"| {r} | {idea} | {d['score']:,.1f} | {d['w25']:.1%} | {f('dev0')} | {c['dev1']['gain']:+.1f} | {f('osv')} | {f('im2gps')} | {'KEPT' if c['keep'] else 'dropped'} | {mins} |"
p = S.ROOT / "results/loop/LOG.md"; t = p.read_text(encoding="utf-8").rstrip("\n") + "\n" + row + "\n"; p.write_text(t, encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print(row); v = [x for x in t.splitlines() if x.startswith("| ") and x.split("|")[1].strip().isdigit() and x.split("|")[1].strip() != "0"]
k = [("KEPT" in x) for x in v]; run = next((i for i, x in enumerate(reversed(k)) if x), len(k))
b = S.compare(new if c["keep"] else best, "baseline", verbose=False)["dev0"]
hours = len((S.ROOT / "logs/loop/minutes").read_text().split()) / 60
print(f"rounds {len(v)}, kept {sum(k)}, dropped in a row {run}, best {b['score']:.1f} vs BASELINE {b['best']:.1f} ({b['gain']:+.1f}), hours {hours:.1f}")
