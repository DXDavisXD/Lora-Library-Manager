"""Image generation through a local Forge (or A1111) backend.

Atlas does not run a model itself. Forge already does the hard part — loading
SDXL into limited VRAM, samplers, LoRA patching, hires fix — and exposes it
over ``/sdapi/v1``. This module is the thin client for that API plus the two
things Forge's own UI never knew about: which LoRAs in *your library* a picture
used, and where its settings came from.

Everything is standard library. Forge can run with ``--api --nowebui``, in
which case its Gradio page is never built and this is the only UI.

Security notes:

* ``forge_url`` must be a loopback address. Atlas makes these requests from the
  server, so an arbitrary URL here would let anyone who can edit settings point
  it at other machines on the network.
* Launching runs ``launch.py`` with Forge's own venv Python from ``forge_dir``,
  a folder the user chose, with fixed arguments. No shell is involved.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import config, db, events

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_URL = "http://127.0.0.1:7860"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class ForgeError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------

def base_url() -> str:
    raw = str(config.get("forge_url") or DEFAULT_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in LOOPBACK_HOSTS:
        raise ForgeError("The Forge address must be on this computer "
                         "(http://127.0.0.1:<port>).", 400)
    return raw


def forge_dir() -> Path | None:
    """Forge's install folder: the setting, or found above the library.

    A LoRA library usually *is* ``<forge>/models/Lora``, so walking up a few
    levels from it finds Forge without the user having to say where it is.
    """
    configured = str(config.get("forge_dir") or "").strip().strip('"')
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    else:
        try:
            root = config.library_root()
            candidates.extend([root, *list(root.parents)[:3]])
        except config.ConfigError:
            pass
    for path in candidates:
        if (path / "launch.py").is_file() and (path / "modules").is_dir():
            return path
    return None


def _venv_python(folder: Path) -> Path | None:
    for rel in (("venv", "Scripts", "python.exe"), ("venv", "bin", "python")):
        candidate = folder.joinpath(*rel)
        if candidate.is_file():
            return candidate
    return None


# Forge's own sub-folders of outputs/, one per kind of generation.
KIND_FOLDERS = {"txt2img": "txt2img-images", "img2img": "img2img-images",
                "extras": "extras-images"}


def kind_dirs() -> dict[str, Path]:
    """Where txt2img and img2img pictures go: the WebUI's own output folders.

    Read from the WebUI's settings (``config.json``), so a changed output
    folder in Forge is followed. ``generation_folder`` overrides it; with no
    WebUI the library's ``.atlas`` folder is used.
    """
    configured = str(config.get("generation_folder") or "").strip().strip('"')
    found = None if configured else forge_dir()
    if found:
        outputs = webui_layout(found)["outputs"]
        return {k: Path(outputs.get(k) or found / "outputs" / sub) for k, sub in KIND_FOLDERS.items()}
    base = Path(configured).expanduser() if configured else config.state_dir() / "generations"
    return {kind: base / sub for kind, sub in KIND_FOLDERS.items()}


def output_dir() -> Path:
    """The folder holding both kinds of pictures (Forge's ``outputs``).

    Picture paths Atlas hands out are relative to it, e.g.
    ``txt2img-images/2026-11-28/00012-123.png``.
    """
    dirs = list(dict.fromkeys(kind_dirs().values()))
    try:
        root = Path(os.path.commonpath([str(d) for d in dirs])) if len(dirs) > 1 else dirs[0]
    except ValueError:                        # on different drives: keep txt2img's
        root = dirs[0]
    root.mkdir(parents=True, exist_ok=True)
    return root


def picture_dirs(kinds: tuple[str, ...] | None = None) -> list[Path]:
    """Each distinct output folder that exists (txt2img and img2img may share one)."""
    root = output_dir()
    dirs = [d for k, d in kind_dirs().items() if kinds is None or k in kinds]
    return [d for d in dict.fromkeys(dirs) if d.is_dir() and (d == root or root in d.parents)]


def iter_pictures(folder: Path):
    """Pictures in an output folder: in its date folders, or directly in it."""
    try:
        entries = sorted(os.scandir(folder), key=lambda e: e.name, reverse=True)
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_dir():
                for inner in os.scandir(entry.path):
                    if inner.is_file() and Path(inner.name).suffix.lower() in IMAGE_SUFFIXES:
                        yield inner
            elif entry.is_file() and Path(entry.name).suffix.lower() in IMAGE_SUFFIXES:
                yield entry
        except OSError:
            continue


def _next_number(folder: Path) -> int:
    """Forge's numbering: one past the highest leading number in the folder."""
    highest = -1
    try:
        for entry in os.scandir(folder):
            digits = re.match(r"(\d+)", entry.name)
            if digits:
                highest = max(highest, int(digits.group(1)))
    except OSError:
        pass
    return highest + 1


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def _call(method: str, path: str, body: dict | None = None, timeout: float = 10.0) -> Any:
    url = base_url() + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            payload = json.loads(exc.read().decode("utf-8", "replace"))
            detail = payload.get("detail") or payload.get("error") or payload.get("errors") or ""
        except Exception:                                  # noqa: BLE001
            pass
        raise ForgeError(f"Forge answered {exc.code}{': ' + str(detail) if detail else ''}",
                         exc.code) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise ForgeError(f"Forge is not reachable at {base_url()} ({_reason(exc)})", 503) from None
    if not raw:
        return None
    return json.loads(raw.decode("utf-8"))


def _reason(exc: Exception) -> str:
    reason = getattr(exc, "reason", None) or exc
    return str(reason).strip() or type(exc).__name__


# ---------------------------------------------------------------------------
# Status, catalogue, launching
# ---------------------------------------------------------------------------

_proc: subprocess.Popen | None = None
_proc_lock = threading.Lock()
_catalog: dict[str, Any] = {}
_catalog_at = 0.0


_launch_info: dict[str, Any] = {}


def _launched_alive() -> bool:
    return _proc is not None and _proc.poll() is None


# What Forge is doing while it starts, read from its log. Checked newest first;
# the first pattern found in the most recent lines wins.
_STAGES = (
    ("Uvicorn running", "Almost ready"),
    ("Startup time", "Almost ready"),
    ("Model selected", "Finding the checkpoint"),
    ("initialized", "Loading extensions"),
    ("ControlNet", "Loading extensions"),
    ("Device: cuda", "Loading extensions"),
    ("pytorch version", "Loading PyTorch"),
    ("Launching", "Loading PyTorch"),
    ("Installing", "Installing packages"),
    ("Collecting", "Installing packages"),
    ("Downloading", "Installing packages"),
    ("Python 3", "Checking the environment"),
)


def _stage() -> str:
    """The latest recognisable startup stage in this launch's part of forge.log."""
    path = _launch_info.get("log")
    if not path:
        return "Starting"
    try:
        with open(path, "rb") as handle:
            size = handle.seek(0, 2)
            start = max(int(_launch_info.get("log_start", 0)), size - 16384)
            handle.seek(start)
            tail = handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return "Starting"
    for line in reversed(tail[-60:]):
        for needle, label in _STAGES:
            if needle in line:
                return label
    return "Starting"


def watch_status() -> dict[str, Any]:
    """status() plus what the indicator needs while Forge is starting."""
    info = status()
    if info.get("launching"):
        info["stage"] = _stage()
        info["started_at"] = _launch_info.get("started_at")
    elif _proc is not None and not info["online"] and _proc.poll() is not None:
        info["reason"] = "exited"
        info["error"] = f"Forge stopped on its own. See {_launch_info.get('log', 'forge.log')}"
    return info


def monitor(stop: threading.Event) -> None:
    """Publish Forge's status to every open page whenever it changes.

    Polls quickly while Forge is starting, slowly once it is up. Pages never
    poll: the indicator in the status bar and the Generate page both follow
    these 'forge' events.
    """
    global LAST_STATUS
    previous = None
    while not stop.is_set():
        try:
            info = watch_status()
        except Exception as exc:                          # noqa: BLE001 - keep watching
            info = {"online": False, "reason": "error", "error": str(exc)}
        key = (info.get("online"), info.get("launching"), info.get("reason"),
               info.get("stage"), info.get("model"))
        LAST_STATUS = info
        if key != previous:
            events.publish("forge", info)
            previous = key
        stop.wait(1.5 if info.get("launching") else (10.0 if info.get("online") else 4.0))


LAST_STATUS: dict[str, Any] = {}


def status() -> dict[str, Any]:
    found = forge_dir()
    info: dict[str, Any] = {
        "url": "", "online": False, "reason": "offline",
        # "pending": Atlas is about to start it (autostart is deciding), so a
        # page that opens first sees "starting", not a flash of "off".
        "launching": _launched_alive() or bool(_launch_info.get("pending")),
        "launched_here": _proc is not None,
        "forge_dir": str(found) if found else "",
        "can_launch": bool(found and _venv_python(found)),
        "output_dir": "",
    }
    try:
        info["url"] = base_url()
        info["output_dir"] = str(output_dir())
    except (ForgeError, config.ConfigError, OSError) as exc:
        info["reason"] = "bad-url"
        info["error"] = str(exc)
        return info
    try:
        options = _call("GET", "/sdapi/v1/options", timeout=2.5) or {}
    except ForgeError as exc:
        if exc.status == 404:
            info["reason"] = "no-api"
            info["error"] = "Forge is running without its API. Start it with --api."
        return info
    info.update(online=True, reason="", launching=False,
                model=options.get("sd_model_checkpoint", ""),
                clip_skip=options.get("CLIP_stop_at_last_layers", 1))
    return info


def catalog(refresh: bool = False) -> dict[str, Any]:
    """Checkpoints, samplers, schedulers and upscalers, cached for a minute."""
    global _catalog, _catalog_at
    if _catalog and not refresh and time.time() - _catalog_at < 60:
        return _catalog
    models = _call("GET", "/sdapi/v1/sd-models") or []
    samplers = _call("GET", "/sdapi/v1/samplers") or []
    try:
        schedulers = _call("GET", "/sdapi/v1/schedulers") or []
    except ForgeError:
        schedulers = []                                     # older builds have none
    upscalers = _call("GET", "/sdapi/v1/upscalers") or []
    try:
        # Text encoders and VAEs that can be paired with a checkpoint. Anima
        # needs both; SDXL has its own built in.
        modules = [m.get("model_name", "") for m in (_call("GET", "/sdapi/v1/sd-modules") or [])]
    except ForgeError:
        modules = []
    try:
        # Present only when the ADetailer extension is installed in Forge.
        detailers = (_call("GET", "/adetailer/v1/ad_model") or {}).get("ad_model") or []
    except ForgeError:
        detailers = []
    _catalog = {
        "models": [{"title": m.get("title", ""), "name": m.get("model_name", "")} for m in models],
        "samplers": [s.get("name", "") for s in samplers if s.get("name")],
        "schedulers": [{"name": s.get("name", ""), "label": s.get("label") or s.get("name", "")}
                       for s in schedulers if s.get("name")],
        "upscalers": [u.get("name", "") for u in upscalers
                      if u.get("name") and u.get("name") != "None"],
        "detailers": [d for d in detailers if d and d != "None"],
        "modules": [m for m in modules if m],
    }
    _catalog_at = time.time()
    return _catalog


_ARG_TOKEN = re.compile(r'"[^"]*"|\S+')

# Options Atlas sets itself, or that would expose the API or open a browser.
# The value after the ones marked True is dropped with them.
_OWNED_ARGS = {
    "--listen": False, "--share": False, "--autolaunch": False, "--server-name": True,
    "--port": True, "--api": False, "--nowebui": False, "--api-server-stop": False,
    "--api-auth": True, "--cors-allow-origins": True, "--cors-allow-origins-regex": True,
    # uv is only for installing packages and must be on PATH; launching does not need it.
    "--uv": False, "--uv-symlink": False, "--uv-local-cache": False,
}


def split_args(text: str) -> list[str]:
    """Split a Windows command line, keeping "quoted paths" together."""
    return [t[1:-1] if len(t) >= 2 and t[0] == t[-1] == '"' else t
            for t in _ARG_TOKEN.findall(text or "")]


def _safe_args(tokens: list[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
            continue
        name = token.split("=", 1)[0]
        if name in _OWNED_ARGS:
            skip = _OWNED_ARGS[name] and "=" not in token
            continue
        out.append(token)
    return out


def bat_args(folder: Path) -> list[str]:
    """COMMANDLINE_ARGS from a Forge folder's webui-user.bat (with ^ continuations)."""
    try:
        text = (folder / "webui-user.bat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return _sh_args(folder)
    text = re.sub(r"\^\s*\r?\n", " ", text)
    value = ""
    for line in text.splitlines():
        match = re.match(r"\s*set\s+COMMANDLINE_ARGS=(.*)$", line, re.I)
        if match:
            value = match.group(1).replace("%COMMANDLINE_ARGS%", value)
    return split_args(value)


def _sh_args(folder: Path) -> list[str]:
    """COMMANDLINE_ARGS from webui-user.sh (Linux and macOS installs)."""
    try:
        text = (folder / "webui-user.sh").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    value = ""
    for line in text.replace("\\\n", " ").splitlines():
        match = re.match(r"\s*(?:export\s+)?COMMANDLINE_ARGS=(.*)$", line)
        if match:
            raw = match.group(1).strip()
            if len(raw) > 1 and raw[0] == raw[-1] and raw[0] in "\"'":
                raw = raw[1:-1]
            value = raw.replace("$COMMANDLINE_ARGS", value).replace("${COMMANDLINE_ARGS}", value)
    return split_args(value)


def _bat_port(folder: Path) -> int:
    tokens = bat_args(folder)
    for i, token in enumerate(tokens):
        if token == "--port" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            return int(tokens[i + 1])
        if token.startswith("--port=") and token[7:].isdigit():
            return int(token[7:])
    return 7860


def _is_forge(path: Path) -> bool:
    """A Stable Diffusion WebUI folder: Forge, Forge Neo, reForge or A1111."""
    try:
        return (path / "launch.py").is_file() and (path / "modules").is_dir()
    except OSError:
        return False


def _arg_values(tokens: list[str], *names: str) -> list[str]:
    """Values of command-line options, including multi-value ones (--ckpt-dirs a b)."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        key, eq, value = tokens[i].partition("=")
        if key in names:
            if eq:
                out.append(value)
            else:
                j = i + 1
                while j < len(tokens) and not tokens[j].startswith("--"):
                    out.append(tokens[j])
                    j += 1
                i = j
                continue
        i += 1
    return [v.strip('"') for v in out if v.strip('"')]


_layout_cache: dict[str, tuple[tuple, dict]] = {}


def webui_layout(folder: Path) -> dict[str, Any]:
    """What a WebUI folder uses: its LoRA, checkpoint and output folders.

    Read from its launch options (webui-user.bat / .sh: --lora-dir,
    --ckpt-dir) and its saved settings (config.json: the output folders),
    falling back to the WebUI defaults. Cached until either file changes, as
    every picture request asks where the outputs are.
    """
    folder = Path(folder)
    stamp = []
    for name in ("webui-user.bat", "webui-user.sh", "config.json"):
        try:
            stamp.append((folder / name).stat().st_mtime)
        except OSError:
            stamp.append(None)
    key = str(folder).lower()
    cached = _layout_cache.get(key)
    if cached and cached[0] == tuple(stamp):
        return cached[1]

    tokens = bat_args(folder)

    def at(value: str | Path) -> Path:
        path = Path(str(value).strip('"')).expanduser()
        return path if path.is_absolute() else folder / path

    try:
        settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            settings = {}
    except (OSError, ValueError):
        settings = {}
    shared = str(settings.get("outdir_samples") or "").strip()
    t2i = shared or str(settings.get("outdir_txt2img_samples") or "outputs/txt2img-images")
    i2i = shared or str(settings.get("outdir_img2img_samples") or "outputs/img2img-images")
    ext = shared or str(settings.get("outdir_extras_samples") or "outputs/extras-images")

    loras = _arg_values(tokens, "--lora-dir", "--lora-dirs")
    ckpts = [at(c) for c in _arg_values(tokens, "--ckpt-dir", "--ckpt-dirs")]
    ckpts.append(folder / "models" / "Stable-diffusion")
    if (folder / "backend" / "nn" / "anima.py").is_file():
        kind = "Forge Neo"
    elif (folder / "modules_forge").is_dir():
        kind = "Forge"
    else:
        kind = "Stable Diffusion WebUI"
    layout = {
        "dir": str(folder), "name": folder.name, "kind": kind,
        "lora_dir": str(at(loras[0]) if loras else folder / "models" / "Lora"),
        "checkpoint_dirs": list(dict.fromkeys(str(c) for c in ckpts)),
        "outputs": {"txt2img": str(at(t2i)), "img2img": str(at(i2i)), "extras": str(at(ext))},
        "port": _bat_port(folder),
        "ready": _venv_python(folder) is not None,
    }
    _layout_cache[key] = (tuple(stamp), layout)
    return layout


def app_mode() -> str:
    """'webui' (gallery + generation) or 'gallery' (a LoRA folder only).

    Chosen at first run. Set-ups from before the choice existed count as
    'webui' when a WebUI can be found, which is how they were already used.
    """
    mode = str(config.get("mode") or "").strip().lower()
    if mode in ("gallery", "webui"):
        return mode
    return "webui" if forge_dir() else "gallery"


def use_webui(folder: str | Path) -> dict[str, Any]:
    """Make Atlas use this WebUI: its LoRA folder is the library, its port and
    outputs are used for generating. Returns the layout and whether the
    library moved (the page then has to reload)."""
    path = Path(str(folder).strip().strip('"')).expanduser()
    if not _is_forge(path):
        raise ForgeError(f"{path} is not a WebUI folder (it has no launch.py and modules "
                         "folder). Pick the folder Forge or A1111 is installed in.", 400)
    layout = webui_layout(path)
    lora = Path(layout["lora_dir"])
    try:
        lora.mkdir(parents=True, exist_ok=True)       # a fresh install may not have it yet
    except OSError as exc:
        raise ForgeError(f"Cannot use the LoRA folder {lora}: {exc}", 400) from None
    try:
        previous = str(config.library_root())
    except config.ConfigError:
        previous = ""
    config.set_many({
        "mode": "webui", "forge_dir": str(path), "library_root": str(lora),
        "forge_url": f"http://127.0.0.1:{layout['port']}",
    })
    moved = os.path.normcase(os.path.abspath(previous)) != os.path.normcase(str(lora))
    return {**layout, "library_changed": bool(previous) and moved}


def engines() -> list[dict[str, Any]]:
    """Forge installs found next to the current one: what the Engine picker offers."""
    current = forge_dir()
    roots = []
    if current:
        roots.append(current.parent)
    found: dict[str, Path] = {}
    for root in roots:
        try:
            for entry in sorted(root.iterdir()):
                if entry.is_dir() and _is_forge(entry):
                    found[str(entry).lower()] = entry
        except OSError:
            continue
    if current:
        found.setdefault(str(current).lower(), current)
    out = []
    for path in found.values():
        port = _bat_port(path)
        out.append({
            "dir": str(path), "name": path.name, "port": port,
            "url": f"http://127.0.0.1:{port}",
            "anima": (path / "backend" / "nn" / "anima.py").is_file(),
            "ready": _venv_python(path) is not None,
            "current": bool(current and path == current),
        })
    return out


def select_engine(folder: str) -> dict[str, Any]:
    """Switch Atlas to another Forge install found by :func:`engines`."""
    global _catalog, _catalog_at
    wanted = next((e for e in engines() if e["dir"].lower() == str(folder).lower()), None)
    if wanted is None:
        raise ForgeError("That folder is not one of the Forge installs Atlas found.", 400)
    if not wanted["current"]:
        if _launched_alive():
            stop()                       # free the GPU before the other engine starts
        layout = use_webui(wanted["dir"])        # its LoRAs, port and outputs
        _catalog, _catalog_at = {}, 0.0
        return {**wanted, "library_changed": layout["library_changed"]}
    return wanted


def launch() -> dict[str, Any]:
    """Start Forge in API-only mode. Returns at once; poll :func:`status`."""
    global _proc
    with _proc_lock:
        if _launched_alive():
            return {"started": False, "message": "Forge is already starting."}
        if status()["online"]:
            return {"started": False, "message": "Forge is already running."}
        found = forge_dir()
        if not found:
            raise ForgeError("Forge's folder is not known. Set it in Generate → Connection.", 400)
        python = _venv_python(found)
        if not python:
            raise ForgeError(f"No venv found in {found}. Start Forge once the usual way "
                             "so it can install itself.", 400)
        port = urlparse(base_url()).port or 7860
        # --server-name matters: in --nowebui mode Forge otherwise binds
        # 0.0.0.0, putting an unauthenticated API on the whole network.
        # --api-server-stop adds /sdapi/v1/server-kill, so a Forge started
        # here can be stopped later even by an Atlas that has since restarted.
        args = [str(python), "launch.py", "--api", "--nowebui", "--api-server-stop",
                "--server-name", "127.0.0.1", "--port", str(port)]
        # The folder's own webui-user.bat options come along (model folders,
        # --cuda-malloc and so on), then Atlas's extra options.
        args += _safe_args(bat_args(found)) + _safe_args(split_args(str(config.get("forge_args") or "")))
        log_path = config.state_dir() / "forge.log"
        log = open(log_path, "ab")                          # noqa: SIM115 - owned by the child
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        # Forge's output goes to a file, and Python writes files in the ANSI
        # code page unless told otherwise. A print of a LoRA name that code
        # page cannot hold then raises inside Forge's LoRA loader, which
        # silently drops the LoRA from the picture. UTF-8 output avoids it.
        # Unbuffered, too: output to a file is otherwise written in large
        # blocks, and the loading indicator reads its stage from this log.
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        _proc = subprocess.Popen(args, cwd=found, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=flags, env=env)
        _launch_info.update(started_at=time.time(), log=str(log_path),
                            log_start=log_path.stat().st_size)
        log.close()
        _tie_to_atlas(_proc)
    events.log(f"Starting Forge from {found} (API only, port {port}). Log: {log_path}")
    return {"started": True, "message": "Forge is starting. The first load takes a minute or two."}


_job = None          # Windows job object that owns a Forge we started


def _tie_to_atlas(proc: subprocess.Popen) -> None:
    """Make Windows end Forge whenever Atlas ends, however it ends.

    Ctrl+C runs :func:`shutdown`, but closing the console window or a crash
    does not, and a windowless Forge left behind would hold the GPU with
    nothing on screen to close. A job object with KILL_ON_JOB_CLOSE is closed
    by the OS when this process exits, taking Forge (and anything it spawned)
    with it. Elsewhere this is a no-op; shutdown() still covers a normal exit.
    """
    global _job
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BasicLimits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits),
                        ("IoInfo", IoCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        if _job is None:
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = ExtendedLimits()
            info.BasicLimitInformation.LimitFlags = 0x2000      # KILL_ON_JOB_CLOSE
            if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                kernel32.CloseHandle(job)
                return
            _job = job
        handle = kernel32.OpenProcess(0x0100 | 0x0001, False, proc.pid)   # SET_QUOTA | TERMINATE
        if handle:
            kernel32.AssignProcessToJobObject(_job, handle)
            kernel32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError):
        pass                                  # best effort; shutdown() still runs on Ctrl+C


def autostart() -> str:
    """Start Forge alongside Atlas if the setting asks for it. Returns what happened."""
    if not config.get("forge_autostart") or app_mode() != "webui":
        return "off"
    try:
        if status()["online"]:
            return "already running"
        if not forge_dir():
            return "folder unknown"
        result = launch()
    except (ForgeError, config.ConfigError, OSError) as exc:
        return f"failed: {exc}"
    finally:
        _launch_info.pop("pending", None)
    return "starting" if result.get("started") else "already running"


def mark_autostart_pending() -> None:
    """Called by the server just before autostart runs (see status())."""
    if config.get("forge_autostart") and app_mode() == "webui":
        _launch_info["pending"] = True


def stop() -> dict[str, Any]:
    """Stop Forge, freeing its VRAM.

    A Forge this Atlas launched is terminated directly. Otherwise Forge's own
    ``server-kill`` endpoint is used, which exists only when Forge was started
    with ``--api-server-stop`` — as Atlas always starts it. A Forge started by
    hand without that flag is left alone, and the message says how to close it.
    """
    global _proc
    with _proc_lock:
        if _launched_alive():
            _proc.terminate()
            try:
                _proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _proc.kill()
            _proc = None
            return {"stopped": True, "message": "Forge stopped."}
    try:
        _call("POST", "/sdapi/v1/server-kill", {}, timeout=5)
    except ForgeError as exc:
        if exc.status == 404:
            return {"stopped": False, "message": "This Forge was not started from Atlas. "
                                                 "Close its own window to stop it."}
        if exc.status != 503:          # the connection dropping is the kill working
            raise
    return {"stopped": True, "message": "Forge stopped."}


def shutdown() -> None:
    """Called when Atlas exits: don't leave a hidden Forge holding the GPU."""
    global _proc
    with _proc_lock:
        if _launched_alive():
            _proc.terminate()
            try:
                _proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _proc.kill()
        _proc = None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

_LORA_NAME = re.compile(r"^[^<>:\n]{1,200}$")
_DETAILER_NAME = re.compile(r"^[\w.\- ]{1,120}$")
_MODULE_NAME = re.compile(r"^[^\\/:*?\"<>|\n]{1,200}$")

_state: dict[str, Any] = {"running": False}
_state_lock = threading.Lock()


def _num(params: dict, key: str, default, lo, hi, cast=float):
    value = params.get(key, default)
    try:
        value = cast(value)
    except (TypeError, ValueError):
        raise ForgeError(f"{key} must be a number", 400) from None
    if not lo <= value <= hi:
        raise ForgeError(f"{key} must be between {lo} and {hi}", 400)
    return value


def build_payload(params: dict[str, Any]) -> dict[str, Any]:
    """Validate the form and turn it into a ``/sdapi/v1/txt2img`` body.

    Only known fields pass through, so the browser cannot reach Forge options
    (save paths, scripts) that the Generate page does not offer.
    """
    prompt = str(params.get("prompt") or "").strip()
    loras = params.get("loras") or []
    if not isinstance(loras, list):
        raise ForgeError("loras must be a list", 400)
    tags = []
    for item in loras:
        name = str((item or {}).get("name") or "").strip()
        if not _LORA_NAME.match(name):
            raise ForgeError(f"Bad LoRA name: {name!r}", 400)
        weight = _num(item, "weight", 1.0, -5, 5)
        tags.append(f"<lora:{name}:{weight:g}>")
    if tags:
        prompt = ", ".join(p for p in (prompt, " ".join(tags)) if p)
    if not prompt:
        raise ForgeError("Write a prompt first.", 400)

    # Up to 4096: img2img (extend, inpaint) works at the picture's own size.
    width = _num(params, "width", 832, 64, 4096, int)
    height = _num(params, "height", 1216, 64, 4096, int)
    payload: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": str(params.get("negative_prompt") or ""),
        "seed": _num(params, "seed", -1, -1, 2**32 - 1, int),
        "steps": _num(params, "steps", 28, 1, 150, int),
        "cfg_scale": _num(params, "cfg_scale", 5.5, 1, 30),
        "width": width - width % 8,
        "height": height - height % 8,
        "batch_size": _num(params, "batch_size", 1, 1, 8, int),
        "n_iter": _num(params, "n_iter", 1, 1, 16, int),
        "sampler_name": str(params.get("sampler_name") or "Euler a"),
        "scheduler": str(params.get("scheduler") or "Automatic"),
        "save_images": False,             # Atlas saves them, with their settings embedded
        "send_images": True,
        "override_settings": {},
        "override_settings_restore_afterwards": False,   # don't reload the old model after
    }
    modules = params.get("modules")
    if modules is not None:
        if not isinstance(modules, list) or not all(
                isinstance(m, str) and _MODULE_NAME.match(m) for m in modules):
            raise ForgeError("modules must be a list of file names", 400)
        # Always sent, even empty: Forge keeps the last choice otherwise, and an
        # Anima text encoder left set would break the next SDXL picture.
        payload["override_settings"]["forge_additional_modules"] = modules
    checkpoint = str(params.get("checkpoint") or "").strip()
    if checkpoint:
        payload["override_settings"]["sd_model_checkpoint"] = checkpoint
    if params.get("clip_skip") not in (None, ""):
        payload["override_settings"]["CLIP_stop_at_last_layers"] = _num(params, "clip_skip", 2, 1, 12, int)

    face = params.get("adetailer")
    if face:
        payload["alwayson_scripts"] = {"ADetailer": {"args": [True, False, _detailer_args(face)]}}

    if params.get("init_image"):
        # img2img: the picture (and mask) are attached later by start(), which
        # can read the generation folder. Hires fix is a txt2img feature.
        payload["denoising_strength"] = _num(params, "denoising_strength", 0.55, 0, 1)
        payload["resize_mode"] = _num(params, "resize_mode", 0, 0, 3, int)
        if params.get("mask"):
            # Inpaint, inpaint sketch and extend: only the white part is redrawn.
            payload.update({
                "mask_blur": _num(params, "mask_blur", 4, 0, 64, int),
                # 0 fill, 1 original, 2 latent noise, 3 latent nothing
                "inpainting_fill": _num(params, "inpainting_fill", 1, 0, 3, int),
                "inpaint_full_res": bool(params.get("inpaint_full_res", False)),
                "inpaint_full_res_padding": _num(params, "inpaint_full_res_padding", 32, 0, 256, int),
                "inpainting_mask_invert": 1 if params.get("inpainting_mask_invert") else 0,
            })
        return payload

    if params.get("enable_hr"):
        payload.update({
            "enable_hr": True,
            "hr_scale": _num(params, "hr_scale", 1.5, 1, 4),
            "hr_upscaler": str(params.get("hr_upscaler") or "Latent"),
            "denoising_strength": _num(params, "denoising_strength", 0.35, 0, 1),
            "hr_second_pass_steps": _num(params, "hr_second_pass_steps", 15, 0, 150, int),
            # Forge's API crashes on hires fix without this field (it tests
            # membership on None). The UI always sends it; the API does not.
            "hr_additional_modules": ["Use same choices"],
        })
    return payload


def _detailer_args(face: Any) -> dict[str, Any]:
    """One ADetailer pass: find faces, then redraw each at a higher resolution."""
    if not isinstance(face, dict):
        raise ForgeError("adetailer must be an object", 400)
    model = str(face.get("model") or "face_yolov8n.pt").strip()
    if not _DETAILER_NAME.match(model):
        raise ForgeError(f"Bad ADetailer model: {model!r}", 400)
    return {
        "ad_model": model,
        "ad_prompt": str(face.get("prompt") or ""),
        "ad_negative_prompt": str(face.get("negative_prompt") or ""),
        "ad_confidence": _num(face, "confidence", 0.3, 0, 1),
        "ad_denoising_strength": _num(face, "denoising_strength", 0.4, 0, 1),
    }


def state() -> dict[str, Any]:
    with _state_lock:
        return {k: v for k, v in _state.items() if k != "preview"} | {"has_preview": bool(_state.get("preview"))}


def _init_image(source: Any, name: str = "init_image") -> str:
    """The img2img input as base64: a picture in the generation folder, or data."""
    return base64.b64encode(_image_bytes(source, name)).decode("ascii")


def _image_bytes(source: Any, name: str = "init_image") -> bytes:
    if not isinstance(source, dict):
        raise ForgeError(f"{name} must be an object", 400)
    if source.get("path"):
        base = output_dir().resolve()
        target = (base / str(source["path"])).resolve()
        if base not in target.parents or not target.is_file():
            raise ForgeError("That picture is not in the generation folder.", 404)
        return target.read_bytes()
    data = str(source.get("data") or "").split(",", 1)[-1]
    if not data:
        raise ForgeError(f"{name} needs a path or data", 400)
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:
        raise ForgeError(f"{name} data is not valid base64", 400) from None


def build_extras(params: dict[str, Any]) -> dict[str, Any]:
    """An Extras run: upscale and/or restore faces. No prompt, no sampling."""
    to_size = str(params.get("resize") or "by") == "to"
    upscaler = str(params.get("upscaler") or "None").strip() or "None"
    payload: dict[str, Any] = {
        "resize_mode": 1 if to_size else 0,
        "upscaling_resize": _num(params, "upscale_by", 2, 1, 8),
        "upscaling_resize_w": _num(params, "upscale_w", 2048, 64, 8192, int),
        "upscaling_resize_h": _num(params, "upscale_h", 2048, 64, 8192, int),
        "upscaling_crop": bool(params.get("upscale_crop", True)),
        "upscaler_1": upscaler,
        "upscaler_2": "None",
        "extras_upscaler_2_visibility": 0,
        "gfpgan_visibility": _num(params, "gfpgan_visibility", 0, 0, 1),
        "codeformer_visibility": _num(params, "codeformer_visibility", 0, 0, 1),
        "codeformer_weight": _num(params, "codeformer_weight", 0, 0, 1),
        "upscale_first": bool(params.get("upscale_first")),
        "show_extras_results": True,
    }
    second = str(params.get("upscaler_2") or "").strip()
    if second and second.lower() != "none":
        payload["upscaler_2"] = second
        payload["extras_upscaler_2_visibility"] = _num(params, "upscaler_2_visibility", 0.5, 0, 1)
    faces = payload["gfpgan_visibility"] or payload["codeformer_visibility"]
    if upscaler.lower() == "none" and not faces:
        raise ForgeError("Pick an upscaler, or turn on GFPGAN or CodeFormer.", 400)
    return payload


def _extras_infotext(p: dict[str, Any]) -> str:
    """What Forge itself adds to a picture's info after Extras."""
    parts = []
    if p["upscaler_1"].lower() != "none":
        parts.append(f"Postprocess upscale to: {p['upscaling_resize_w']}x{p['upscaling_resize_h']}"
                     if p["resize_mode"] == 1 else f"Postprocess upscale by: {p['upscaling_resize']:g}")
        parts.append(f"Postprocess upscaler: {p['upscaler_1']}")
        if p["upscaler_2"] != "None":
            parts.append(f"Postprocess upscaler 2: {p['upscaler_2']}")
    if p["gfpgan_visibility"]:
        parts.append(f"GFPGAN visibility: {p['gfpgan_visibility']:g}")
    if p["codeformer_visibility"]:
        parts.append(f"CodeFormer visibility: {p['codeformer_visibility']:g}, "
                     f"CodeFormer weight: {p['codeformer_weight']:g}")
    return ", ".join(parts)


def start(params: dict[str, Any]) -> dict[str, Any]:
    if params.get("tool") in ("extras", "upscale"):
        if not params.get("init_image"):
            raise ForgeError("Choose a picture first.", 400)
        payload = build_extras(params)
        source = _image_bytes(params["init_image"])
        payload["image"] = base64.b64encode(source).decode("ascii")
        # The new copy keeps the original's settings, so "Reuse settings"
        # still works on it.
        text = read_png_text(source).get("parameters", "") if source.startswith(PNG_SIG) else ""
        # A picture that went through Extras before: replace, don't repeat.
        text = re.sub(r",\s*(?:Postprocess [^:,]+|GFPGAN visibility|CodeFormer (?:visibility|weight)):[^,\n]*",
                      "", text)
        payload["_infotext"] = ", ".join(t for t in (text, _extras_infotext(payload)) if t)
        return _begin(payload, [], "/sdapi/v1/extra-single-image", steps=1)

    payload = build_payload(params)
    endpoint = "/sdapi/v1/txt2img"
    if params.get("init_image"):
        payload["init_images"] = [_init_image(params["init_image"])]
        if params.get("mask"):
            payload["mask"] = _init_image(params["mask"], "mask")
        endpoint = "/sdapi/v1/img2img"
    lora_ids = [int(i["id"]) for i in params.get("loras") or [] if str(i.get("id", "")).isdigit()]
    return _begin(payload, lora_ids, endpoint, payload["steps"])


def _begin(payload: dict[str, Any], lora_ids: list[int], endpoint: str, steps: int) -> dict[str, Any]:
    with _state_lock:
        if _state.get("running"):
            raise ForgeError("A generation is already running.", 409)
        _state.clear()
        _state.update(running=True, started=time.time(), progress=0.0, eta=None,
                      step=0, steps=steps, images=[], error="")
    threading.Thread(target=_run, args=(payload, lora_ids, endpoint), daemon=True,
                     name="atlas-generate").start()
    events.publish("generate", state())
    return state()


def interrupt() -> dict[str, Any]:
    _call("POST", "/sdapi/v1/interrupt", {})
    return {"ok": True}


def _poll_progress(done: threading.Event) -> None:
    last_preview = None
    while not done.wait(0.6):
        try:
            data = _call("GET", "/sdapi/v1/progress?skip_current_image=false", timeout=3) or {}
        except ForgeError:
            continue
        job = data.get("state") or {}
        update = {
            "progress": round(float(data.get("progress") or 0), 4),
            "eta": data.get("eta_relative"),
            "step": job.get("sampling_step", 0),
            "steps": job.get("sampling_steps", 0),
            "job_no": job.get("job_no", 0), "job_count": job.get("job_count", 0),
        }
        preview = data.get("current_image")
        with _state_lock:
            if not _state.get("running"):
                return
            _state.update(update)
        message = dict(update, running=True)
        if preview and preview != last_preview:
            last_preview = preview
            message["preview"] = "data:image/png;base64," + preview
        events.publish("generate", message)


def _run(payload: dict[str, Any], lora_ids: list[int], endpoint: str = "/sdapi/v1/txt2img") -> None:
    done = threading.Event()
    threading.Thread(target=_poll_progress, args=(done,), daemon=True).start()
    result: dict[str, Any] = {}
    try:
        if endpoint.endswith("extra-single-image"):
            infotext = payload.pop("_infotext", "")
            response = _call("POST", endpoint, payload, timeout=3600) or {}
            if not response.get("image"):
                raise ForgeError("Forge returned no picture.", 502)
            saved = [_save_image(response["image"], infotext, None, "extras")]
            _refresh_index()
            result = {"images": saved, "seed": None, "error": ""}
            return
        response = _call("POST", endpoint, payload, timeout=3600) or {}
        info = json.loads(response.get("info") or "{}")
        infotexts = info.get("infotexts") or []
        seeds = info.get("all_seeds") or [info.get("seed")]
        images = response.get("images") or []
        # With a batch, Forge may put a grid first. Infotexts are per image.
        if infotexts and len(images) == len(infotexts) + 1:
            images = images[1:]
        kind = "img2img" if endpoint.endswith("img2img") else "txt2img"
        saved = [
            _save_image(b64, infotexts[i] if i < len(infotexts) else "",
                        seeds[i] if i < len(seeds) else info.get("seed"), kind)
            for i, b64 in enumerate(images)
        ]
        if lora_ids:
            _mark_used(lora_ids)
        _refresh_index()
        result = {"images": saved, "seed": info.get("seed"), "error": ""}
    except ForgeError as exc:
        result = {"images": [], "error": str(exc)}
    except Exception as exc:                               # noqa: BLE001
        result = {"images": [], "error": f"{type(exc).__name__}: {exc}"}
    finally:
        done.set()
        with _state_lock:
            _state.update(running=False, finished=time.time(), progress=1.0, **result)
        events.publish("generate", state())
        db.close_thread_connections()        # this thread ends here; free its handle


def _refresh_index() -> None:
    try:
        from . import genindex
        genindex.refresh()
    except Exception:                                      # noqa: BLE001
        pass                                                # the picture is saved regardless


def _mark_used(ids: list[int]) -> None:
    conn = db.connect()
    with db.transaction(conn):
        for fid in ids:
            conn.execute(
                "INSERT INTO user_data(file_id, use_count, last_used, updated_at) "
                "SELECT ?,1,?,? WHERE EXISTS (SELECT 1 FROM model_file WHERE id=?) "
                "ON CONFLICT(file_id) DO UPDATE SET use_count=user_data.use_count+1, "
                "last_used=excluded.last_used, updated_at=excluded.updated_at",
                (fid, db.now(), db.now(), fid),
            )


def _save_image(b64: str, infotext: str, seed, kind: str = "txt2img") -> str:
    """Save like Forge: ``outputs/<kind>-images/<date>/<00012>-<seed>.png``."""
    data = base64.b64decode(b64.split(",", 1)[-1])
    if data.startswith(PNG_SIG) and infotext and "parameters" not in read_png_text(data):
        data = add_png_text(data, "parameters", infotext)
    root = output_dir()
    folder = kind_dirs()[kind]
    if kind != "extras":                  # Forge keeps extras in one folder
        folder = folder / datetime.now().strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    number = _next_number(folder)
    suffix = ".png" if data.startswith(PNG_SIG) else ".jpg"
    tail = "" if seed is None else f"-{seed}"
    target = folder / f"{number:05d}{tail}{suffix}"
    while target.exists():
        number += 1
        target = folder / f"{number:05d}{tail}{suffix}"
    target.write_bytes(data)
    return target.relative_to(root).as_posix()


def set_cover(conn, file_id: int, path: str) -> str:
    """Copy a generated picture next to a LoRA and make it the card's cover.

    Nothing is overwritten: the copy is ``<stem>.atlas-<time>.png``, which the
    scanner already treats as one of that model's previews, and it is marked
    primary. Older previews stay and remain in the detail view's strip.
    """
    from . import scanner                                  # avoid an import cycle

    row = conn.execute("SELECT path, stem FROM model_file WHERE id=? AND present=1",
                       (file_id,)).fetchone()
    if row is None:
        raise ForgeError(f"No model with id {file_id}", 404)
    base = output_dir().resolve()
    source = (base / path).resolve()
    if base not in source.parents or not source.is_file():
        raise ForgeError("That picture is not in the generation folder.", 404)

    root = config.library_root()
    model = root / row["path"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = model.with_name(f"{row['stem']}.atlas-{stamp}{source.suffix.lower()}")
    target.write_bytes(source.read_bytes())

    scanner.sync(conn, root)
    rel = target.relative_to(root).as_posix()
    with db.transaction(conn):
        conn.execute("UPDATE preview SET is_primary = (path = ?) WHERE file_id = ?", (rel, file_id))
    events.publish("model", {"id": file_id})
    return rel


def history(limit: int = 60) -> list[dict[str, Any]]:
    """Newest pictures first, from Forge's txt2img and img2img folders.

    That includes pictures made in Forge's own page. Day folders are read
    newest first and reading stops once each kind has enough.
    """
    root = output_dir()
    found: list[tuple[float, str]] = []
    for base in picture_dirs():
        for taken, entry in enumerate(iter_pictures(base), start=1):
            found.append((entry.stat().st_mtime, Path(entry.path).relative_to(root).as_posix()))
            if taken >= limit * 2:           # date folders come newest first
                break
    found.sort(reverse=True)
    return [{"path": path, "mtime": mtime} for mtime, path in found[:limit]]


# ---------------------------------------------------------------------------
# PNG info
# ---------------------------------------------------------------------------

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def read_png_text(data: bytes) -> dict[str, str]:
    """Text chunks (tEXt, zTXt, iTXt) of a PNG, without Pillow."""
    out: dict[str, str] = {}
    if not data.startswith(PNG_SIG):
        return out
    pos = len(PNG_SIG)
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        try:
            if kind == b"tEXt":
                key, _, text = chunk.partition(b"\0")
                out[key.decode("latin-1")] = text.decode("latin-1")
            elif kind == b"zTXt":
                key, _, rest = chunk.partition(b"\0")
                out[key.decode("latin-1")] = zlib.decompress(rest[1:]).decode("latin-1")
            elif kind == b"iTXt":
                key, _, rest = chunk.partition(b"\0")
                compressed, rest = rest[0], rest[2:]
                _lang, _, rest = rest.partition(b"\0")
                _translated, _, text = rest.partition(b"\0")
                if compressed:
                    text = zlib.decompress(text)
                out[key.decode("latin-1")] = text.decode("utf-8", "replace")
            elif kind == b"IEND":
                break
        except (zlib.error, IndexError, UnicodeDecodeError):
            continue
    return out


def add_png_text(data: bytes, key: str, text: str) -> bytes:
    """Insert an iTXt chunk (UTF-8, so prompts with any script survive) after IHDR."""
    body = key.encode("latin-1") + b"\0\0\0\0\0" + text.encode("utf-8")
    chunk = struct.pack(">I", len(body)) + b"iTXt" + body
    chunk += struct.pack(">I", zlib.crc32(b"iTXt" + body) & 0xFFFFFFFF)
    ihdr_end = len(PNG_SIG) + 8 + struct.unpack(">I", data[8:12])[0] + 4
    return data[:ihdr_end] + chunk + data[ihdr_end:]


def image_text(data: bytes) -> dict[str, str]:
    """Embedded text of PNG (stdlib), or JPEG/WebP (needs Pillow)."""
    if data.startswith(PNG_SIG):
        return read_png_text(data)
    try:
        from PIL import Image
    except ImportError:
        return {}
    out: dict[str, str] = {}
    try:
        with Image.open(io.BytesIO(data)) as img:
            out.update({k: v for k, v in img.info.items() if isinstance(v, str)})
            comment = img.getexif().get_ifd(0x8769).get(0x9286)
            if isinstance(comment, bytes):
                if comment.startswith(b"UNICODE\0"):
                    raw = comment[8:]
                    enc = "utf-16-le" if raw[:1] != b"\0" else "utf-16-be"
                    out["parameters"] = raw.decode(enc, "replace").rstrip("\0")
                else:
                    out["parameters"] = comment.split(b"\0", 1)[-1].decode("utf-8", "replace")
            elif isinstance(comment, str):
                out["parameters"] = comment
    except Exception:                                      # noqa: BLE001
        pass
    return out


_KV = re.compile(r'\s*([\w][\w \-/]*?):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)')
_LORA_TAG = re.compile(r"<lora:([^:>]+)(?::([-\d.]+))?[^>]*>", re.I)
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍﻿"), None)


def parse_infotext(text: str) -> dict[str, Any]:
    """Split A1111/Forge ``parameters`` into prompt, negative and settings."""
    text = (text or "").translate(_INVISIBLE).strip()
    lines = text.split("\n")
    params: dict[str, str] = {}
    if lines and len(_KV.findall(lines[-1])) >= 3:
        for key, value in _KV.findall(lines.pop()):
            value = value.strip()
            if value.startswith('"') and value.endswith('"') and len(value) > 1:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    value = value[1:-1]
            params[key.strip()] = value
    prompt_lines, negative_lines, into = [], [], None
    for line in lines:
        if line.startswith("Negative prompt:"):
            into = negative_lines
            line = line[len("Negative prompt:"):].strip()
        (into if into is not None else prompt_lines).append(line)
    prompt = "\n".join(prompt_lines).strip()
    loras = [{"name": m.group(1).strip(), "weight": float(m.group(2)) if m.group(2) else 1.0}
             for m in _LORA_TAG.finditer(prompt)]
    return {
        "prompt": prompt,
        "negative_prompt": "\n".join(negative_lines).strip(),
        "params": params,
        "loras": loras,
    }
