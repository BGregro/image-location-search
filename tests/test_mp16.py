import struct

import numpy as np
import pytest

from geolocate.mp16 import open_index, read_header, search


def write_flat_ip(path, x: np.ndarray, metric: int = 0):
    """A file laid out like faiss.write_index(IndexFlatIP)."""
    n, d = x.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<4siqqq?iq", b"IxFI", d, n, 1 << 20, 1 << 20, True, metric, n * d))
        f.write(x.astype(np.float32).tobytes())


def test_header_and_memmap_read_the_vectors(tmp_path):
    x = np.random.default_rng(0).normal(size=(37, 6)).astype(np.float32)
    write_flat_ip(tmp_path / "i.index", x)
    assert read_header(tmp_path / "i.index") == (6, 37, 45)
    assert np.array_equal(open_index(tmp_path / "i.index"), x)
    assert open_index(tmp_path / "i.index", rows=10).shape == (10, 6)


def test_partial_file_maps_only_complete_rows(tmp_path):
    x = np.ones((20, 4), np.float32)
    write_flat_ip(tmp_path / "i.index", x)
    data = (tmp_path / "i.index").read_bytes()
    (tmp_path / "i.index").write_bytes(data[: 45 + 4 * 4 * 7 + 5])  # 7 rows and a bit
    assert len(open_index(tmp_path / "i.index")) == 7


def test_wrong_metric_is_refused(tmp_path):
    write_flat_ip(tmp_path / "i.index", np.ones((2, 3)), metric=1)
    with pytest.raises(ValueError):
        read_header(tmp_path / "i.index")


def test_chunked_search_equals_brute_force_and_resumes(tmp_path):
    rng = np.random.default_rng(1)
    index, q = rng.normal(size=(1000, 8)).astype(np.float32), rng.normal(size=(5, 8)).astype(np.float32)
    want = np.argsort(-(q @ index.T), axis=1)[:, :7]
    ids, sims = search(index, q, k=7, chunk=64)
    assert np.array_equal(ids, want)
    assert np.allclose(sims, np.take_along_axis(q @ index.T, want, axis=1))

    state = tmp_path / "state.npz"
    search(index[:300], q, k=7, chunk=64, state=state, save_every=1)  # a different index size: not reused
    ids2, _ = search(index, q, k=7, chunk=64, state=state, save_every=1)
    assert np.array_equal(ids2, want)
