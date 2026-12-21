"""Which of your generated pictures used which LoRA.

Forge writes the generation settings into each PNG, LoRA names included
(``<lora:name:0.8>`` in the prompt and a ``Lora hashes`` field). This module
keeps a small table of picture -> LoRA names so a gallery card can say "12 of
your pictures use this" and the detail panel can show them.

It is meant to stay cheap:

* Only Forge's ``txt2img-images`` and ``img2img-images`` folders are read.
* A picture is read once. After that a refresh is one ``scandir`` per day
  folder; only new or changed files are opened again.
* Only the PNG header is read, never the image data: text chunks come before
  the first ``IDAT``, so reading stops there.

Names are matched to a LoRA by its file name (``stem``), case-insensitively,
the same way Forge resolves ``<lora:name>``.
"""
from __future__ import annotations

import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

from . import config, db, forge

_lock = threading.Lock()
_last_refresh = 0.0

# The tables themselves (gen_image, gen_image_lora) live in db.SCHEMA.


def read_png_text_file(path: Path) -> dict[str, str]:
    """Text chunks of a PNG on disk, reading only up to the image data."""
    out: dict[str, str] = {}
    try:
        with open(path, "rb") as fh:
            if fh.read(8) != forge.PNG_SIG:
                return out
            while True:
                head = fh.read(8)
                if len(head) < 8:
                    break
                length, kind = struct.unpack(">I4s", head)
                if kind in (b"IDAT", b"IEND"):
                    break
                if kind in (b"tEXt", b"zTXt", b"iTXt") and length < 4_000_000:
                    body = fh.read(length)
                    fh.seek(4, os.SEEK_CUR)             # CRC
                    chunk = struct.pack(">I", length) + kind + body + b"\0\0\0\0"
                    out.update(forge.read_png_text(forge.PNG_SIG + chunk))
                else:
                    fh.seek(length + 4, os.SEEK_CUR)
    except (OSError, struct.error):
        pass
    return out


def lora_names(infotext: str) -> set[str]:
    """LoRA names a picture's settings mention: prompt tags and ``Lora hashes``."""
    if not infotext:
        return set()
    parsed = forge.parse_infotext(infotext)
    names = {lora["name"] for lora in parsed["loras"]}
    hashes = parsed["params"].get("Lora hashes") or ""
    for part in str(hashes).split(","):
        name, sep, _ = part.rpartition(":")
        if sep and name.strip():
            names.add(name.strip())
    return {n for n in names if 0 < len(n) <= 200}


def _scan(root: Path) -> dict[str, tuple[float, int]]:
    found: dict[str, tuple[float, int]] = {}
    # Not extras: an upscaled copy is the same picture, not another use of a LoRA.
    for base in forge.picture_dirs(("txt2img", "img2img")):
        for entry in forge.iter_pictures(base):
            if entry.name.lower().endswith(".png"):
                st = entry.stat()
                found[Path(entry.path).relative_to(root).as_posix()] = (st.st_mtime, st.st_size)
    return found


def refresh(conn=None) -> dict[str, int]:
    """Bring the table in line with the outputs folder. Safe to call often."""
    global _last_refresh
    conn = conn or db.connect()
    with _lock:
        try:
            root = forge.output_dir()
        except (forge.ForgeError, config.ConfigError, OSError):
            return {"added": 0, "removed": 0}
        # A different outputs folder (another Forge) makes every stored path
        # meaningless, so start over rather than mixing two folders.
        key = str(root.resolve())
        row = conn.execute("SELECT value FROM meta WHERE key='gen_index_root'").fetchone()
        with db.transaction(conn):
            if row is None or row["value"] != key:
                conn.execute("DELETE FROM gen_image")
                conn.execute("INSERT INTO meta(key, value) VALUES('gen_index_root', ?) "
                             "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key,))
        on_disk = _scan(root)
        known = {r["path"]: (r["mtime"], r["size"])
                 for r in conn.execute("SELECT path, mtime, size FROM gen_image")}
        gone = [p for p in known if p not in on_disk]
        todo = [p for p, stamp in on_disk.items() if known.get(p) != stamp]
        # Read the files before taking the write lock, so the database is
        # never held while the disk is busy.
        read = {p: lora_names(read_png_text_file(root / p).get("parameters", "")) for p in todo}
        with db.transaction(conn):
            for path in gone:
                conn.execute("DELETE FROM gen_image WHERE path=?", (path,))
            for path, names in read.items():
                mtime, size = on_disk[path]
                conn.execute("DELETE FROM gen_image WHERE path=?", (path,))
                conn.execute("INSERT INTO gen_image(path, mtime, size) VALUES (?,?,?)",
                             (path, mtime, size))
                conn.executemany("INSERT OR IGNORE INTO gen_image_lora(path, name) VALUES (?,?)",
                                 [(path, n) for n in names])
        _last_refresh = time.time()
        return {"added": len(todo), "removed": len(gone)}


def refresh_if_stale(max_age: float = 30.0) -> None:
    if time.time() - _last_refresh >= max_age:
        refresh()


def warm_thumbnails(stop: threading.Event, pause: float = 0.03) -> int:
    """Make any missing thumbnails, newest first, gently.

    A grid of pictures otherwise asks for them all at once as you scroll, and
    each first request has to decode a full PNG. Cached thumbnails are kept, so
    after the first run this only touches new pictures.
    """
    from . import thumbnails
    if not thumbnails.available():
        return 0
    try:
        root = forge.output_dir()
    except (forge.ForgeError, config.ConfigError, OSError):
        return 0
    made = 0
    rows = db.connect().execute("SELECT path FROM gen_image ORDER BY mtime DESC").fetchall()
    size = int(config.get("thumbnail_size") or 320)
    for row in rows:
        if stop.is_set():
            break
        source = root / row["path"]
        if thumbnails.thumb_path(source, size).exists():
            continue
        thumbnails.get_or_create(source)
        made += 1
        stop.wait(pause)                     # leave the CPU to Forge and the page
    return made


def watch(stop: threading.Event, every: float = 90.0) -> None:
    """Background refresh, so pictures made in Forge's own page show up too."""
    while not stop.is_set():
        try:
            changed = refresh()
            if changed["added"] or changed["removed"]:
                from . import events
                events.publish("generated-index", changed)
            warm_thumbnails(stop)
        except Exception:                                   # noqa: BLE001
            pass
        stop.wait(every)


def images_for(conn, stem: str, limit: int = 12,
               offset: int = 0) -> tuple[int, list[dict[str, Any]]]:
    """How many pictures used the LoRA with this file name, and the newest few."""
    total = conn.execute("SELECT COUNT(*) FROM gen_image_lora WHERE name=?",
                         (stem,)).fetchone()[0]
    rows = conn.execute(
        "SELECT g.path, g.mtime FROM gen_image g JOIN gen_image_lora l ON l.path=g.path "
        "WHERE l.name=? ORDER BY g.mtime DESC, g.path LIMIT ? OFFSET ?",
        (stem, limit, offset)).fetchall()
    return int(total), [{"path": r["path"], "mtime": r["mtime"]} for r in rows]


def renamed(conn, old_stem: str, new_stem: str) -> None:
    """Keep a renamed LoRA's pictures: the files still name the old stem."""
    if old_stem and new_stem and old_stem != new_stem:
        conn.execute("UPDATE OR IGNORE gen_image_lora SET name=? WHERE name=?",
                     (new_stem, old_stem))
