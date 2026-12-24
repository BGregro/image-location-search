"""Process huge document releases batch by batch, without keeping any originals.

`geolocate-bulk urls.txt -o out/` downloads the documents (PDFs, images or ZIP
archives) a batch at a time and runs them through geolocate-collection's
steps. The rule it is built around: **no original file and no unmasked image
stays on the disk**. Only masked photos, embeddings (MegaLoc vectors and
candidate points) and the guesses are kept.

How it keeps that promise:

1. **A temp folder outside any synced folder.** OneDrive, Dropbox, Google
   Drive, iCloud and the like upload new files within seconds and keep deleted
   ones in their own online recycle bin, so a temp file there would leave the
   computer. The work folder defaults to the system temp folder
   (`%TEMP%\\geolocate-bulk` on Windows), and the tool refuses a work folder
   inside a synced folder.
2. **Originals live in memory where possible.** A PDF or image of known size
   is downloaded straight into memory and never touches the disk. Big
   downloads and ZIP archives are streamed to the temp folder, read into
   memory one document at a time, and the temp file is deleted before the
   photos are even looked at.
3. **People are masked before anything is written** (collection.extract):
   only the masked copy is saved.
4. **Direct deletion, not the Recycle Bin.** Python's os.remove deletes the
   file; nothing goes to the Recycle Bin.
5. **Cleanup on every exit path.** Each batch runs in try/finally, so the
   temp folder is emptied after success, after an error and after Ctrl+C (or
   closing the window). If the process is killed hard (power cut, Task
   Manager), the next start empties the folder before doing anything else.
   Libraries that write temp files of their own (Tesseract OCR does) are
   pointed at the same folder while the tool runs.
6. **Verification.** After every batch the temp folder is checked to be empty,
   and at the end it is removed and checked to be gone. The result is printed
   and written to out/bulk_state.json. If a file can't be deleted (another
   program holds it), the run stops with an error that names the file.

What plain deletion can't do: on an SSD, a deleted file's blocks are not
overwritten at once and can in theory be recovered with forensic tools until
the drive reuses them. Full-disk encryption (BitLocker on Windows) is the real
protection; see the README.

Photos from different batches are grouped together at the end: grouping and
geolocation work from the stored masked photos and their cached embeddings, so
a place that appears in batch 1 and batch 40 still ends up in one group.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import signal
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from .collection import CollectionSettings, embed_photos, extract, photo_evidence, run
from .same_place import IMAGE_SUFFIXES

DOC_SUFFIXES = IMAGE_SUFFIXES | {".pdf"}
MARKER = ".geolocate-bulk-workdir"  # only folders holding this file are ever emptied by the tool

# Folder names used by sync clients. A work folder below any of them is refused.
SYNC_NAMES = ("onedrive", "dropbox", "google drive", "googledrive", "my drive", "icloud drive", "iclouddrive",
              "mobile documents", "cloudstorage", "box", "box sync", "pcloud", "mega", "nextcloud", "owncloud",
              "sync", "syncthing", "creative cloud files", "yandex.disk", "tresorit")
SYNC_ENV = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")


class UnsafeWorkDir(Exception):
    """The temp folder would be synced, or the tool doesn't own it."""


class CleanupFailed(Exception):
    """Something could not be deleted. The run stops so it is noticed."""


@dataclass(frozen=True)
class BulkSettings:
    batch_size: int = 20  # documents (URLs) per batch; the temp folder is verified empty after each
    max_doc_mb: int = 2048  # bigger single documents are skipped (they would have to be held in memory)
    memory_mb: int = 512  # downloads of known size up to this go straight to memory, never to disk
    timeout_s: int = 120


# --- Synced folders --------------------------------------------------------------------


def synced_reason(path) -> str | None:
    """Why `path` looks like it is inside a cloud-synced folder, or None."""
    p = Path(os.path.abspath(path))
    low = [part.lower() for part in p.parts]
    for env in SYNC_ENV:
        root = os.environ.get(env)
        if root:
            r = [part.lower() for part in Path(os.path.abspath(root)).parts]
            if low[: len(r)] == r:
                return f"it is inside your {env} folder ({root})"
    for part in low:
        if part in SYNC_NAMES or part.startswith(("onedrive", "dropbox", "google drive")):
            return f"the folder name {part!r} looks like a cloud-synced folder"
    return None


def default_work_dir() -> Path:
    return Path(tempfile.gettempdir()) / "geolocate-bulk"


# --- The temp folder -------------------------------------------------------------------


def delete_file(path: Path, tries: int = 20) -> None:
    """Delete directly (no Recycle Bin), retrying while another program (antivirus,
    indexer) briefly holds the file, as happens on Windows."""
    for k in range(tries):
        try:
            os.chmod(path, 0o600)
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if k == tries - 1:
                raise CleanupFailed(f"could not delete {path}: another program is holding it")
            time.sleep(0.25)


class WorkDir:
    """A temp folder the tool owns: refuses synced places, empties itself on every exit,
    and proves it is empty."""

    def __init__(self, path=None, log=print):
        self.path = Path(path) if path else default_work_dir()
        self.log = log
        self.leftovers_removed = 0
        self.verified_gone = False

    # -- lifecycle --
    def open(self) -> "WorkDir":
        if why := synced_reason(self.path):
            raise UnsafeWorkDir(f"Refusing temp folder {self.path}: {why}. Synced folders upload new files and keep "
                                "deleted ones online. Pick a folder outside them with --work-dir (e.g. C:\\geolocate-tmp).")
        if self.path.exists():
            if not (self.path / MARKER).exists() and any(self.path.iterdir()):
                raise UnsafeWorkDir(f"{self.path} already holds files that this tool didn't create. "
                                    "Use an empty or new folder for --work-dir.")
            self.leftovers_removed = len(self.files())
            if self.leftovers_removed:
                self.log(f"Found {self.leftovers_removed} leftover file(s) from an interrupted run in {self.path}; deleting them.")
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / MARKER).write_text("Temp folder of geolocate-bulk. Emptied and removed automatically.\n")
        self.empty()
        (self.path / "tmp").mkdir(exist_ok=True)
        return self

    def close(self) -> None:
        """Delete everything, remove the folder, and check it is gone."""
        if not self.path.exists():
            self.verified_gone = True
            return
        self.empty()
        delete_file(self.path / MARKER)
        shutil.rmtree(self.path, ignore_errors=True)
        self.verified_gone = not self.path.exists()
        if not self.verified_gone:
            raise CleanupFailed(f"temp folder {self.path} could not be removed: {self.files()}")

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
        return False

    # -- files --
    def new_file(self, suffix: str = "") -> Path:
        """A fresh path in the folder. The original name is not used (it may not be a safe path)."""
        return self.path / f"{uuid.uuid4().hex}{suffix}"

    def files(self) -> list[Path]:
        """Every file in the folder except the marker (and the empty tmp/ folder)."""
        if not self.path.exists():
            return []
        return [f for f in self.path.rglob("*") if not f.is_dir() and f.name != MARKER]

    def empty(self) -> None:
        for f in self.files():
            delete_file(f)
        for d in sorted((d for d in self.path.rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
            if d.name != "tmp" or d.parent != self.path:
                d.rmdir()

    def verify_empty(self) -> None:
        left = self.files()
        if left:
            raise CleanupFailed(f"temp folder not empty after cleanup: {[str(f) for f in left]}")


@contextmanager
def temp_redirect(work: WorkDir):
    """Point Python's and child processes' (tesseract's) temp files at the work folder."""
    tmp = str(work.path / "tmp")
    old_env = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
    old_tempdir = tempfile.tempdir
    os.environ.update({k: tmp for k in old_env})
    tempfile.tempdir = tmp
    try:
        yield
    finally:
        tempfile.tempdir = old_tempdir
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def interrupts_as_keyboard():
    """Closing the console window (Windows) or `kill` (SIGTERM) raise KeyboardInterrupt
    too, so the cleanup in `finally` runs for them as for Ctrl+C."""
    def handler(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    old = {}
    for name in ("SIGTERM", "SIGBREAK", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            old[sig] = signal.signal(sig, handler)
        except (ValueError, OSError):  # not in the main thread
            pass
    try:
        yield
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


# --- Downloading -----------------------------------------------------------------------


class InMemoryDoc(io.BytesIO):
    """A downloaded document held in memory, with the name and suffix extract() expects."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name
        self.suffix = Path(name).suffix.lower()


def url_name(url: str) -> str:
    path = urllib.parse.urlparse(url).path
    return urllib.parse.unquote(Path(path).name) or "download"


def read_urls(items) -> list[str]:
    """URLs given directly, or text files with one URL per line (# comments allowed)."""
    urls = []
    for it in items:
        if "://" in it:
            urls.append(it)
            continue
        for line in Path(it).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return list(dict.fromkeys(urls))  # keep order, drop repeats


def open_url(url: str, headers: dict, timeout: int):
    req = urllib.request.Request(url, headers={"User-Agent": "geolocate-bulk", **headers})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch(url: str, work: WorkDir, s: BulkSettings, headers: dict | None = None, log=print, name: str | None = None):
    """Yield the documents behind one URL as InMemoryDoc objects.

    A PDF or image of known, modest size never touches the disk. Anything else is
    streamed into the work folder; a single document is read back into memory and
    its file deleted at once; a ZIP is read one member at a time and deleted when
    done (also if the caller stops early or an error happens: close the generator,
    e.g. with contextlib.closing, so that happens at once)."""
    name = name or url_name(url)
    limit = s.max_doc_mb * 2**20
    with open_url(url, headers or {}, s.timeout_s) as resp:
        size = resp.headers.get("Content-Length")
        size = int(size) if size and size.isdigit() else None
        is_zip = name.lower().endswith(".zip") or "zip" in (resp.headers.get("Content-Type") or "")
        if not is_zip and size is not None and size <= s.memory_mb * 2**20:
            data = resp.read()
            yield InMemoryDoc(data, name)
            return
        path = work.new_file(".zip" if is_zip else Path(name).suffix)
        try:
            with open(path, "wb") as f:
                shutil.copyfileobj(resp, f, 2**20)
            resp.close()
            if is_zip:
                with zipfile.ZipFile(path) as z:
                    for info in z.infolist():
                        member = Path(info.filename)
                        if info.is_dir() or member.suffix.lower() not in DOC_SUFFIXES:
                            if member.suffix.lower() == ".zip":
                                log(f"    skipping nested archive {info.filename}")
                            continue
                        if info.file_size > limit:
                            log(f"    skipping {info.filename}: larger than {s.max_doc_mb} MB")
                            continue
                        yield InMemoryDoc(z.read(info), f"{name}!{info.filename.replace('/', '!')}")
            else:
                if path.stat().st_size > limit:
                    log(f"    skipping {name}: larger than {s.max_doc_mb} MB")
                    return
                data = path.read_bytes()
                delete_file(path)  # the original is gone before its photos are looked at
                yield InMemoryDoc(data, name)
        finally:
            delete_file(path)


# --- The run ---------------------------------------------------------------------------


def load_state(out: Path) -> dict:
    p = out / "bulk_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"urls": {}, "batches": []}


def save_state(out: Path, state: dict) -> None:
    (out / "bulk_state.json").write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")


def run_bulk(urls, out, work_dir=None, method: str = "auto", settings: BulkSettings = BulkSettings(),
             collection: CollectionSettings = CollectionSettings(), headers: dict | None = None,
             ocr: str = "auto", photo_text: str = "none", detail: str = "city", masker=None,
             group_at_end: bool = True, log=print, trips=None) -> dict:
    """Download, mask and embed batch by batch, then group everything. Returns the state dict.

    A URL that fails (network, broken file) is recorded and retried on the next run;
    its originals are deleted all the same. Ctrl+C stops the run after cleanup."""
    if trips:
        from .trips import load_visits

        load_visits(trips)  # a bad file should fail now, not after the downloads
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = load_state(out)
    todo = [u for u in urls if state["urls"].get(u, {}).get("status") != "ok"]
    log(f"{len(urls)} URLs, {len(urls) - len(todo)} already done, {len(todo)} to process "
        f"in batches of {settings.batch_size}.")
    work = WorkDir(work_dir, log)
    reader = ocr_reader = None
    try:
        with interrupts_as_keyboard():
            work.open()
            state["work_dir"] = str(work.path)
            if work.leftovers_removed:
                state.setdefault("leftovers_removed", []).append(work.leftovers_removed)
            log(f"Temp folder: {work.path} (emptied after every batch, removed at the end)")
            with temp_redirect(work):
                if todo:
                    if masker is None:
                        from .masking import PersonMasker

                        masker = PersonMasker()
                    ocr_reader = _ocr(ocr, log)
                    if photo_text != "none":
                        from .photo_text import make_reader

                        reader = make_reader(photo_text)
                for b in range(0, len(todo), settings.batch_size):
                    batch = todo[b : b + settings.batch_size]
                    log(f"Batch {b // settings.batch_size + 1} ({len(batch)} URLs)")
                    try:
                        for url in batch:
                            state["urls"][url] = _process_url(url, state, work, out, masker, collection, settings,
                                                              headers, ocr_reader, reader, log)
                    finally:
                        work.empty()
                        work.verify_empty()
                        save_state(out, state)
                    m = json.loads((out / "manifest.json").read_text(encoding="utf-8")) \
                        if (out / "manifest.json").exists() else None
                    if m and m["photos"]:
                        embed_photos(m, out)  # embeddings are what later batches are grouped with
                        if method != "none":
                            photo_evidence(m, out, method, log)
                    state["batches"].append({"urls": len(batch), "temp_files_left": 0})
                    save_state(out, state)
                    log("   temp folder checked: empty")
    finally:
        work.close()
        state["temp_folder_removed"] = work.verified_gone
        save_state(out, state)
        log(f"Temp folder {work.path} removed: {'yes, verified' if work.verified_gone else 'NO, check it by hand'}")

    names = _done_docs(out)
    if group_at_end and names:
        run([Path(n) for n in names], out, method, collection, ocr="off", photo_text="none", log=log, trips=trips)
        if detail == "neighbourhood" and method != "none":
            from .neighbourhood import add_areas

            add_areas(out, method, log=log)
    return state


def _ocr(mode: str, log):
    if mode == "off":
        return None
    try:
        from .photo_text import TesseractReader

        return TesseractReader()
    except Exception as e:
        if mode == "on":
            raise
        log(f"   (no OCR for scanned pages: {e})")
        return None


def _process_url(url, state, work, out, masker, collection, settings, headers, ocr_reader, reader, log) -> dict:
    log(f"  {url}")
    docs = []
    try:
        name = unique_name(url, out, state)
        # closing(): if anything fails mid-archive, the ZIP is closed and deleted right away
        with closing(fetch(url, work, settings, headers, log, name)) as found:
            for doc in found:
                extract([doc], out, masker, collection, ocr_reader, reader, log=lambda *_: None)
                docs.append(doc.name)
                doc.close()  # drop the bytes from memory
        return {"status": "ok", "docs": docs}
    except (KeyboardInterrupt, CleanupFailed):
        raise
    except Exception as e:  # network error, broken file: note it, retry next time
        log(f"    failed: {type(e).__name__}: {e}")
        return {"status": "failed", "error": f"{type(e).__name__}: {e}"[:300], "docs": docs}


def unique_name(url: str, out: Path, state: dict) -> str:
    """The document's name in the manifest; made unique when another URL has the same file name."""
    import hashlib

    name = url_name(url)
    taken = {d.split("!")[0] for d in _done_docs(out)}
    owners = {n for u, r in state["urls"].items() if u != url for n in r.get("docs", [])}
    if name in taken and any(o.split("!")[0] == name for o in owners):
        p = Path(name)
        name = f"{p.stem}-{hashlib.sha1(url.encode()).hexdigest()[:8]}{p.suffix}"
    return name


def _done_docs(out: Path) -> list[str]:
    p = out / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))["docs"] if p.exists() else []


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Download document releases batch by batch, keep only masked photos, embeddings and guesses, "
        "and group the photos by place. Originals are deleted right after processing and the temp folder is "
        "verified empty.")
    ap.add_argument("urls", nargs="+", help="URLs (PDF, image or ZIP) or text files with one URL per line")
    ap.add_argument("-o", "--out", required=True, help="output folder (masked photos, embeddings, report; re-runs resume)")
    ap.add_argument("--work-dir", help=f"temp folder for downloads (default {default_work_dir()}); "
                    "must not be inside OneDrive or another synced folder")
    ap.add_argument("--batch-size", type=int, default=BulkSettings.batch_size)
    ap.add_argument("--method", default="auto", choices=["auto", "mp16", "none"])
    ap.add_argument("--detail", default="city", choices=["city", "neighbourhood"],
                    help="neighbourhood: also give a ~1 km area where several views agree (opt-in, see README)")
    ap.add_argument("--header", action="append", default=[], metavar="'Name: value'",
                    help="extra HTTP header, e.g. a cookie a download site needs (repeatable)")
    ap.add_argument("--ocr", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--photo-text", default="none", choices=["none", "tesseract", "vlm"])
    ap.add_argument("--max-doc-mb", type=int, default=BulkSettings.max_doc_mb)
    ap.add_argument("--trips", nargs="+", metavar="CSV", help="known trips and places, as in geolocate-collection")
    args = ap.parse_args(argv)
    headers = dict(h.split(":", 1) for h in args.header)
    headers = {k.strip(): v.strip() for k, v in headers.items()}
    s = BulkSettings(batch_size=args.batch_size, max_doc_mb=args.max_doc_mb)
    try:
        run_bulk(read_urls(args.urls), args.out, args.work_dir, args.method, s, headers=headers,
                 ocr=args.ocr, photo_text=args.photo_text, detail=args.detail, trips=args.trips)
    except (UnsafeWorkDir, CleanupFailed) as e:
        raise SystemExit(f"Stopped: {e}")
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Temp folder was cleaned up; run the same command again to resume.")


if __name__ == "__main__":
    main()
