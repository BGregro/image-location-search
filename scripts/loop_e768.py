"""CLIP image vectors (first 768 of 2304 numbers) of all MP16 photos, float16, to data/loop/e768.npy (6.3 GB, resumable)."""
import numpy as np, time
import loop_score as S
from geolocate.mp16 import g3_dir, open_index
x = open_index(g3_dir() / "g3.index"); f = S.ROOT / "data/loop/e768.npy"; pos = f.with_suffix(".pos")
start = int(pos.read_text()) if pos.exists() else 0
if not f.exists(): np.lib.format.open_memmap(f, "w+", np.float16, (len(x), 768)).flush()
m = np.lib.format.open_memmap(f, "r+"); t = time.time()
for lo in range(start, len(x), 65536):
    m[lo:lo+65536] = np.asarray(x[lo:lo+65536])[:, :768]
    if lo // 65536 % 8 == 7: m.flush(); pos.write_text(str(lo + 65536))
m.flush(); pos.write_text(str(len(x))); print("done", time.time() - t)
