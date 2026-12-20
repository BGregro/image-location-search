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


def test_combine_ranked_weight_zero_keeps_auto_order():
    from geolocate.mp16 import combine_ranked

    auto_ll = [[48.85, 2.35], [51.5, -0.12], [40.7, -74.0]]
    auto_p = [0.5, 0.3, 0.2]
    mp_ll, mp_p = [[51.5, -0.12], [35.7, 139.7]], [0.9, 0.1]
    cands, scores, order = combine_ranked(auto_ll, auto_p, mp_ll, mp_p, 0.0)
    assert list(order) == [0, 1, 3, 2, 4]  # auto's own guesses keep their order; ties keep auto's first


def test_combine_ranked_mp16_votes_can_overtake():
    from geolocate.mp16 import combine_ranked

    auto_ll = [[48.85, 2.35], [51.5, -0.12]]
    auto_p = [0.5, 0.4]
    mp_ll, mp_p = [[51.51, -0.1], [35.7, 139.7]], [0.9, 0.1]  # London again, ~2 km away
    cands, scores, order = combine_ranked(auto_ll, auto_p, mp_ll, mp_p, 0.2)
    assert np.allclose(cands[order[0]], [51.5, -0.12])  # auto's own London guess comes first on the tie
    assert np.isclose(scores[order[0]], 0.4 + 0.2 * 0.9)
    _, _, order = combine_ranked(auto_ll, auto_p, mp_ll, mp_p, 0.05)
    assert order[0] == 0  # a small weight isn't enough


def test_latlon_table_caches_npy(tmp_path, monkeypatch):
    from geolocate import mp16

    monkeypatch.setenv("GEOLOCATE_CACHE", str(tmp_path))
    assert mp16.latlon_table() is None
    csv = mp16.g3_dir() / mp16.METADATA
    csv.parent.mkdir(parents=True)
    csv.write_text("IMG_ID,AUTHOR,LAT,LON\na.jpg,x,1.5,2.5\nb.jpg,y,-3.0,170.25\n")
    ll = mp16.latlon_table()
    assert ll.shape == (2, 2) and np.allclose(ll, [[1.5, 2.5], [-3.0, 170.25]])
    assert csv.with_name("latlon.npy").exists()
    assert np.allclose(mp16.latlon_table(), ll)


def _toy_photo():
    auto_ll = [[48.85, 2.35], [51.5, -0.12], [40.7, -74.0], [41.9, 12.5], [52.5, 13.4]]
    auto_p = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    nb_ll = np.array([[51.51, -0.1]] * 6 + [[35.7, 139.7]] * 44)
    nb_s = np.linspace(2.8, 2.0, 50)
    mp_ll, mp_p = [[51.51, -0.1], [35.7, 139.7]], np.array([0.6, 0.4])
    return auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_s


def test_candidate_features_shape_and_values():
    from geolocate.mp16_rerank import FEATURES, candidate_features

    auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_s = _toy_photo()
    cands, f = candidate_features(auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_s, np.zeros(7))
    assert cands.shape == (7, 2) and f.shape == (7, len(FEATURES))
    col = {k: i for i, k in enumerate(FEATURES)}
    assert np.isclose(f[1, col["near10"]], 0.6)       # auto's London guess: 6 of the top 10 neighbours nearby
    assert np.isclose(f[5, col["near10"]], 0.6) and f[5, col["is_mp16"]] == 1
    assert f[0, col["near10"]] == 0 and f[0, col["auto_rank"]] == 1 and f[0, col["mp16_rank"]] == 6
    assert np.isclose(f[5, col["auto_logp"]], np.log(0.3 + 1e-6))  # nearest auto guess within 25 km
    assert f[0, col["log_dist_auto_top"]] == 0


def test_linear_scorer_roundtrip_and_feature_check(tmp_path):
    from geolocate.mp16_rerank import FEATURES, LinearScorer

    k = len(FEATURES)
    s = LinearScorer(np.zeros(k), np.ones(k), np.arange(k, dtype=float), 0.5)
    s.save(tmp_path / "m.npz")
    s2 = LinearScorer.load(tmp_path / "m.npz")
    x = np.random.default_rng(0).normal(size=(3, k))
    assert np.allclose(s.score(x), s2.score(x))
    np.savez(tmp_path / "bad.npz", mean=np.zeros(2), scale=np.ones(2), coef=np.ones(2), intercept=0.0, features=np.array(["a", "b"]))
    with pytest.raises(ValueError):
        LinearScorer.load(tmp_path / "bad.npz")


def test_shipped_reranker_loads_and_prefers_agreeing_neighbours():
    from geolocate.mp16_rerank import MODEL_FILE, LinearScorer, candidate_features

    scorer = LinearScorer.load(MODEL_FILE)
    auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_s = _toy_photo()
    cands, f = candidate_features(auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_s, np.full(7, np.log(0.2)))
    assert np.allclose(cands[int(np.argmax(scorer.score(f)))], [51.5, -0.12], atol=0.05)  # London, where the neighbours agree


def test_compact_search_matches_exact_when_shortlist_covers(tmp_path, monkeypatch):
    from geolocate import mp16

    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 16)).astype(np.float32)
    write_flat_ip(tmp_path / "g3.index", x)
    index = open_index(tmp_path / "g3.index")
    monkeypatch.setenv("GEOLOCATE_CACHE", str(tmp_path / "cache"))
    mean, comps = mp16.fit_pca(index, dim=8, sample_rows=500, blocks=5)
    assert comps.shape == (16, 8) and np.allclose(comps.T @ comps, np.eye(8), atol=1e-4)
    pca_file, vec_file = mp16.compact_paths(8)
    pca_file.parent.mkdir(parents=True)
    np.savez(pca_file, mean=mean, comps=comps)
    np.save(vec_file, mp16.project(index, mean, comps))
    ci = mp16.CompactIndex(8)
    q = rng.normal(size=(3, 16)).astype(np.float32)
    exact_i, exact_s = search(index, q, k=10)
    # a shortlist of every row makes the rescored result exact
    i, s = ci.search(index, q, k=10, shortlist=500, chunk=128)
    assert np.array_equal(i, exact_i) and np.allclose(s, exact_s, atol=1e-5)
    # a short shortlist still finds most of the true top 10
    i, _ = ci.search(index, q, k=10, shortlist=100, chunk=128)
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(i, exact_i)]) >= 0.6


def test_mp16_evidence_mixes_with_auto_cloud():
    from geolocate.same_place import Evidence, mp16_evidence

    auto = Evidence(np.array([[0.0, 0.0], [10.0, 10.0]]), np.array([0.75, 0.25]), "streetclip")
    ev = mp16_evidence(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0.6, 0.2]), auto, share=0.5)
    assert ev.method == "mp16" and len(ev.latlon) == 4
    assert np.allclose(ev.weight, [0.375, 0.125, 0.375, 0.125]) and np.isclose(ev.weight.sum(), 1)
    pure = mp16_evidence(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0.6, 0.2]), auto, share=1.0)
    assert len(pure.latlon) == 2 and np.allclose(pure.weight, [0.75, 0.25])
