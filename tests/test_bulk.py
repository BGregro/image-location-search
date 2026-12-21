"""geolocate-bulk: no original may stay on disk, whatever happens.

Downloads are simulated with file:// URLs (urllib copies them like an HTTP
download), people masking with a fake masker that greys the whole photo."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import geolocate.bulk as bulk
from geolocate.bulk import (
    MARKER,
    BulkSettings,
    UnsafeWorkDir,
    WorkDir,
    run_bulk,
    synced_reason,
)
from geolocate.masking import GREY, MaskResult
from geolocate.neighbourhood import neighbourhood
from geolocate.same_place import Evidence

QUIET = lambda *a, **k: None


class FakeMasker:
    """Greys the whole photo. Records what the temp folder held while it ran."""

    def __init__(self, work: Path, fail_on: int | None = None, error=RuntimeError):
        self.work, self.fail_on, self.error, self.calls, self.seen = work, fail_on, error, 0, []

    def mask(self, image):
        self.calls += 1
        self.seen.append(sorted(f.name for f in self.work.rglob("*") if f.is_file() and f.name != MARKER))
        self.tempdir = tempfile.gettempdir()
        if self.fail_on == self.calls:
            raise self.error("boom")
        return MaskResult(Image.new("RGB", image.size, GREY), people=1, masked_fraction=1.0)


def make_photo(path: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (300, 300, 3), np.uint8)).save(path)
    return path


@pytest.fixture
def src(tmp_path):
    """A folder of 'remote' originals; returns (dir, [file:// urls], {sha1 of each original})."""
    d = tmp_path / "remote"
    d.mkdir()
    files = [make_photo(d / f"photo{i}.png", i) for i in range(3)]
    return d, [f.as_uri() for f in files], {hashlib.sha1(f.read_bytes()).hexdigest() for f in files}


def no_original_in(folder: Path, hashes) -> bool:
    return all(hashlib.sha1(f.read_bytes()).hexdigest() not in hashes for f in folder.rglob("*") if f.is_file())


@pytest.fixture(autouse=True)
def no_models(monkeypatch):
    """Embeddings/evidence are model calls; the cleanup tests don't need them."""
    monkeypatch.setattr(bulk, "embed_photos", lambda m, out: None)


def go(urls, tmp_path, masker, **kw):
    kw.setdefault("method", "none")
    kw.setdefault("group_at_end", False)
    return run_bulk(urls, tmp_path / "out", tmp_path / "work", masker=masker, ocr="off", log=QUIET, **kw)


# --- synced folders ------------------------------------------------------------------


def test_synced_reason_spots_onedrive_and_other_sync_folders(tmp_path, monkeypatch):
    od = tmp_path / "Users" / "x" / "OneDrive"
    monkeypatch.setenv("OneDrive", str(od))
    assert "OneDrive" in synced_reason(od / "PROJECTS" / "tmp")
    monkeypatch.delenv("OneDrive")
    assert synced_reason(tmp_path / "OneDrive - Company" / "a")
    assert synced_reason(tmp_path / "Dropbox" / "a")
    assert synced_reason(tmp_path / "Google Drive" / "a")
    assert synced_reason(tmp_path / "geolocate-tmp") is None


def test_work_dir_inside_onedrive_is_refused(tmp_path, monkeypatch, src):
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    with pytest.raises(UnsafeWorkDir):
        run_bulk(src[1], tmp_path / "out", tmp_path / "OneDrive" / "tmp", masker=FakeMasker(tmp_path), log=QUIET)
    assert not (tmp_path / "OneDrive").exists()  # nothing was downloaded there


def test_folder_with_someone_elses_files_is_never_emptied(tmp_path):
    d = tmp_path / "mine"
    d.mkdir()
    (d / "important.txt").write_text("keep me")
    with pytest.raises(UnsafeWorkDir):
        WorkDir(d, QUIET).open()
    assert (d / "important.txt").exists()


def test_default_work_dir_is_the_system_temp_folder():
    assert bulk.default_work_dir().parent == Path(tempfile.gettempdir())


# --- success -------------------------------------------------------------------------


@pytest.mark.parametrize("memory_mb", [512, 0], ids=["in-memory", "via-temp-file"])
def test_success_keeps_only_masked_photos_and_removes_temp(tmp_path, src, memory_mb):
    _, urls, hashes = src
    masker = FakeMasker(tmp_path / "work")
    state = go(urls, tmp_path, masker, settings=BulkSettings(batch_size=2, memory_mb=memory_mb))
    # the downloaded original was gone (or never on disk) before its photo was looked at
    assert masker.seen == [[], [], []]
    assert not (tmp_path / "work").exists() and state["temp_folder_removed"]
    assert all(r["status"] == "ok" for r in state["urls"].values())
    out = tmp_path / "out"
    photos = sorted((out / "photos").glob("*.jpg"))
    assert len(photos) == 3
    for p in photos:
        assert np.abs(np.asarray(Image.open(p)).astype(int) - GREY).max() <= 3  # masked copies only
    assert no_original_in(out, hashes)
    assert len(state["batches"]) == 2


def test_temp_files_of_libraries_go_to_the_work_folder(tmp_path, src):
    before = tempfile.gettempdir()
    masker = FakeMasker(tmp_path / "work")
    go(src[1][:1], tmp_path, masker)
    assert Path(masker.tempdir) == tmp_path / "work" / "tmp"  # e.g. pytesseract's temp images
    assert tempfile.gettempdir() == before  # and back afterwards


def test_zip_is_read_member_by_member_and_deleted(tmp_path, src):
    d, _, hashes = src
    z = d / "release.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in sorted(d.glob("*.png")):
            f.write(p, f"DataSet 1/{p.name}")
        f.writestr("notes.txt", "not a document")
    masker = FakeMasker(tmp_path / "work")
    state = go([z.as_uri()], tmp_path, masker)
    assert masker.calls == 3
    assert all(len(s) == 1 and s[0].endswith(".zip") for s in masker.seen)  # only the archive, in temp
    assert not (tmp_path / "work").exists()
    assert state["urls"][z.as_uri()]["docs"][0] == "release.zip!DataSet 1!photo0.png"
    assert no_original_in(tmp_path / "out", hashes)


# --- errors and interruptions ----------------------------------------------------------


def test_a_broken_document_is_recorded_cleaned_up_and_retried(tmp_path, src):
    _, urls, hashes = src
    state = go(urls, tmp_path, FakeMasker(tmp_path / "work", fail_on=2), settings=BulkSettings(memory_mb=0))
    status = [state["urls"][u]["status"] for u in urls]
    assert status == ["ok", "failed", "ok"]
    assert not (tmp_path / "work").exists()
    assert no_original_in(tmp_path / "out", hashes)
    masker = FakeMasker(tmp_path / "work")
    state = go(urls, tmp_path, masker)  # the next run retries only the failed one
    assert masker.calls == 1 and all(r["status"] == "ok" for r in state["urls"].values())


def test_ctrl_c_in_the_middle_of_an_archive_cleans_up(tmp_path, src):
    d, _, hashes = src
    z = d / "release.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in sorted(d.glob("*.png")):
            f.write(p, p.name)
    before = tempfile.gettempdir()
    with pytest.raises(KeyboardInterrupt):
        go([z.as_uri()], tmp_path, FakeMasker(tmp_path / "work", fail_on=2, error=KeyboardInterrupt))
    assert not (tmp_path / "work").exists()
    assert tempfile.gettempdir() == before
    assert no_original_in(tmp_path / "out", hashes)
    state = json.loads((tmp_path / "out" / "bulk_state.json").read_text())
    assert state["temp_folder_removed"] is True


def test_crash_between_batches_still_cleans_up(tmp_path, src, monkeypatch):
    def crash(m, out):
        raise MemoryError("out of RAM while embedding")

    monkeypatch.setattr(bulk, "embed_photos", crash)
    with pytest.raises(MemoryError):
        go(src[1], tmp_path, FakeMasker(tmp_path / "work"), settings=BulkSettings(memory_mb=0))
    assert not (tmp_path / "work").exists()


def test_leftovers_from_a_hard_kill_are_deleted_on_the_next_start(tmp_path, src):
    work = tmp_path / "work"
    (work / "tmp").mkdir(parents=True)
    (work / MARKER).write_text("")
    (work / "abc.pdf").write_bytes(b"original from a killed run")
    (work / "tmp" / "tess_123.png").write_bytes(b"x")
    state = go(src[1][:1], tmp_path, FakeMasker(work))
    assert state["leftovers_removed"] == [2]
    assert not work.exists()


def test_same_file_name_from_two_urls_is_kept_apart(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    urls = [make_photo(a / "scan.png", 1).as_uri(), make_photo(b / "scan.png", 2).as_uri()]
    state = go(urls, tmp_path, FakeMasker(tmp_path / "work"))
    names = [state["urls"][u]["docs"][0] for u in urls]
    assert names[0] == "scan.png" and names[1] != "scan.png"


def test_url_list_file(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text("# release\nhttps://x/a.pdf\n\nhttps://x/b.zip\nhttps://x/a.pdf\n")
    assert bulk.read_urls([str(f), "https://x/c.pdf"]) == ["https://x/a.pdf", "https://x/b.zip", "https://x/c.pdf"]


# --- grouping across batches -----------------------------------------------------------


def test_photos_from_different_batches_are_grouped_from_stored_embeddings(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import geolocate.collection as col

    d = tmp_path / "remote"
    d.mkdir()
    urls = [make_photo(d / f"p{i}.png", i).as_uri() for i in range(4)]
    # photos 0 and 3 (batches 1 and 2) show the same place
    vec = {"p0.png": [1, 0, 0], "p1.png": [0, 1, 0], "p2.png": [0, 0, 1], "p3.png": [1, 0.05, 0]}

    def fake_embed(m, out, embedder=None, fill="grey"):
        v = np.array([vec[p["sources"][0]["doc"]] for p in m["photos"]], float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    monkeypatch.setattr(col, "embed_photos", fake_embed)
    go(urls, tmp_path, FakeMasker(tmp_path / "work"), settings=BulkSettings(batch_size=2), group_at_end=True)
    groups = json.loads((tmp_path / "out" / "groups.json").read_text())
    assert sorted(len(g["photos"]) for g in groups) == [1, 1, 2]
    joint = next(g for g in groups if len(g["photos"]) == 2)
    assert "p0.png" in joint["where"] and "p3.png" in joint["where"]


# --- neighbourhood areas ---------------------------------------------------------------


def around(lat, lon, n=20, km=0.3, seed=0):
    rng = np.random.default_rng(seed)
    ll = np.array([lat, lon]) + rng.normal(0, km / 111, (n, 2))
    return Evidence(ll, np.full(n, 1 / n), "retrieval")


def test_area_when_two_views_agree_within_a_km():
    a = neighbourhood([around(-23.567, -46.673, seed=1), around(-23.569, -46.671, seed=2)], (-23.6, -46.7))
    assert a is not None and a["views_agreeing"] == 2
    assert abs(a["lat"] + 23.57) <= 0.01 and abs(a["lon"] + 46.67) <= 0.01
    assert a["lat"] == round(a["lat"], 2) and a["across_km"] >= 2  # an area, not a point


def test_no_area_when_views_disagree_or_only_one_view():
    sp, other = around(-23.567, -46.673, seed=1), around(-23.65, -46.55, seed=2)  # ~15 km apart
    assert neighbourhood([sp, other]) is None
    assert neighbourhood([sp]) is None


def test_no_area_far_from_the_city_guess():
    views = [around(-22.9, -43.2, seed=1), around(-22.9, -43.2, seed=2)]  # Rio
    assert neighbourhood(views, city=(-23.55, -46.63)) is None  # city guess Sao Paulo
