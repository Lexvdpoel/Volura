"""The AI model as an optional download: what to fetch, where it lives, how it runs.

No Qt: the Preferences page calls these functions from a background thread (like the
updater), and the Windows installer reads the very same ``volura/ai_models.json`` through
the include file that ``packaging/build.py`` generates from it (``build/ai_files.iss``),
so the installer and Volura never disagree about what is published.

Both models run with llama.cpp's ``llama-server`` (build b12858) and think along in the
speaker dialog; Volura works exactly as before without them. The files come from the
release ``ai-1`` on GitHub - not the latest release, so the updater ignores it. A GitHub
release file holds at most 2 GB, so a model is split with llama-gguf-split into shards
``<name>-00001-of-0000N.gguf``; ``llama-server`` loads the first shard and finds the rest.

An entry with ``"size": 0`` or an empty ``sha256`` in the manifest is **not published
yet**: such an option is shown as unavailable and never downloaded. ``choice.json`` is
written last, so a broken or cancelled download never looks installed. The folder lies in
the user's own data (never in the program folder, so an update never removes it).

``choice.json`` also keeps the sha256 of every file it was installed from. A new version of
Volura can ship a manifest with another model or another llama.cpp build: then the install
no longer matches (`installed` says None), `pending_update` names what to fetch again, and
`download` brings it up to date and `prune` clears the files the new manifest no longer uses.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
import tarfile
import zipfile
from pathlib import Path

from .i18n import tr

MANIFEST = Path(__file__).resolve().parent / "ai_models.json"
CHOICE_FILE = "choice.json"
#: a GPU needs at least this much video memory for the GPU model, RAM for the CPU model
GPU_MIN_VRAM_MB = 6 * 1024
CPU_MIN_RAM_MB = 8 * 1024
#: which runtime kinds each system has, in the order they are preferred
RUNTIME_KINDS = {"win": ("cuda", "vulkan", "cpu"), "linux": ("vulkan", "cpu")}

_detect_cache: dict = {}
_detect_lock = threading.Lock()


# ----------------------------------------------------------------------- manifest

def load_manifest(path=None) -> dict:
    """The manifest of models and runtimes; raises when the file is broken."""
    with open(path or MANIFEST, "rb") as fh:
        return json.loads(fh.read().decode("utf-8-sig"))


def files_of(data: dict, kind: str, name: str) -> list:
    """The [{name, size, sha256}, ...] of an option or a runtime; [] when it is no name."""
    entry = (data.get(kind) or {}).get(name) or {}
    return [f for f in (entry.get("files") or []) if isinstance(f, dict) and f.get("name")]


def published(data: dict, option=None, runtime=None) -> bool:
    """Whether every file is published: a size above 0 and a sha256 (the placeholder
    entries of the manifest mean "the maintainer has not uploaded this yet")."""
    entries = []
    if option is not None:
        entries += files_of(data, "options", option)
    if runtime is not None:
        entries += files_of(data, "runtimes", runtime)
    return bool(entries) and all(int(f.get("size") or 0) > 0 and str(f.get("sha256") or "")
                                 for f in entries)


def total_size(data: dict, option: str, runtime: str) -> int:
    """The bytes to download for option + runtime; 0 when it is not published."""
    if not published(data, option=option, runtime=runtime):
        return 0
    return sum(int(f["size"]) for f in files_of(data, "options", option)
               + files_of(data, "runtimes", runtime))


def size_text(nbytes) -> str:
    """Bytes as short human text: 5.1 GB, 2.8 GB, 850 MB, 12 KB."""
    n = max(0, int(nbytes or 0))
    for unit, div in (("TB", 1000 ** 4), ("GB", 1000 ** 3), ("MB", 1000 ** 2)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{max(1, round(n / 1000)) if n else 0} KB"


def system_key(system=None) -> str:
    """"win" / "linux" / the platform itself (a platform without runtimes has none)."""
    system = system or sys.platform
    return {"win32": "win"}.get(system, "linux" if system.startswith("linux") else system)


# ------------------------------------------------------------------------- folder

def ai_dir() -> Path:
    """The folder of the models: outside the program folder, so an update keeps them."""
    override = os.environ.get("VOLURA_AI_DIR", "").strip()
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / "Volura" / "ai"
    data = os.environ.get("XDG_DATA_HOME", "").strip()
    root = Path(data) if data else Path.home() / ".local" / "share"
    return root / "volura" / "ai"


def models_dir(root=None) -> Path:
    return Path(root or ai_dir()) / "models"


def runtimes_dir(root=None) -> Path:
    return Path(root or ai_dir()) / "runtimes"


def choice_path(root=None) -> Path:
    return Path(root or ai_dir()) / CHOICE_FILE


def read_choice(path) -> dict | None:
    """The {"option", "runtime"} of choice.json; None when missing or broken. Tolerant
    of the byte orders the installer may have written it with."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if isinstance(data, dict) and data.get("option") and data.get("runtime"):
        out = {"option": str(data["option"]), "runtime": str(data["runtime"])}
        if isinstance(data.get("files"), dict):
            out["files"] = {str(k): str(v) for k, v in data["files"].items()}
        return out
    return None


def expected_files(data: dict, option: str, runtime: str) -> dict:
    """{file name: sha256} of everything an install of option + runtime is made from."""
    return {f["name"]: str(f.get("sha256") or "")
            for f in files_of(data, "options", option) + files_of(data, "runtimes", runtime)}


def write_choice(root, option: str, runtime: str, files=None) -> None:
    """choice.json, written last of everything so a half download never looks installed;
    `files` is the {name: sha256} it was installed from (`expected_files`)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data = {"option": option, "runtime": runtime}
    if files is not None:
        data["files"] = dict(files)
    choice_path(root).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- hardware check

def _open(request, timeout):
    """urlopen for a prepared request, with the first certificate check that works
    (the same fallback road as updater._open, but a request may carry its own headers).
    urllib and the updater come in here, so starting Volura stays light."""
    import urllib.error
    import urllib.request

    from .updater import ssl_contexts
    error = None
    for context in ssl_contexts():
        try:
            return urllib.request.urlopen(request, timeout=timeout, context=context)
        except urllib.error.URLError as e:
            if not isinstance(getattr(e, "reason", None), ssl.SSLError):
                raise
            error = e
    raise error


def _run(cmd, timeout=10.0) -> str:
    """The standard output of a helper command; "" when it is missing or says nothing."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False,
                             stdin=subprocess.DEVNULL,
                             creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return ""
    if out.returncode != 0:
        return ""
    try:
        return out.stdout.decode("utf-8", errors="replace")
    except Exception:
        return ""


def vendor_of(name) -> str | None:
    """"nvidia" / "amd" / "intel" / "other" from a graphics card's name; None for empty."""
    low = str(name or "").lower()
    if not low.strip():
        return None
    for vendor in ("nvidia", "amd", "intel"):
        if vendor in low:
            return vendor
    if any(word in low for word in ("geforce", "quadro", "rtx", "gtx", "tesla")):
        return "nvidia"
    if any(word in low for word in ("radeon", "ati ", "ryzen")):
        return "amd"
    if any(word in low for word in ("iris", "arc", "uhd")):
        return "intel"
    return "other"


def parse_nvidia_smi(text) -> list:
    """nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits -> GPUs."""
    gpus = []
    for line in str(text or "").splitlines():
        name, sep, memory = line.partition(",")
        name, memory = name.strip(), memory.strip()
        if not sep or not name:
            continue
        try:
            vram = int(float(memory))
        except ValueError:
            vram = None
        gpus.append({"name": name, "vendor": "nvidia", "vram": vram})
    return gpus


def parse_wmi(text) -> list:
    """Lines of "Name<TAB>AdapterRAM in bytes" from Win32_VideoController -> GPUs."""
    gpus = []
    for line in str(text or "").splitlines():
        name, sep, memory = line.partition("\t")
        name = name.strip().strip('"')
        if not name or not sep:
            continue
        try:
            vram = int(float(memory.strip())) // 1048576      # bytes -> MB
        except ValueError:
            vram = None
        gpus.append({"name": name, "vendor": vendor_of(name), "vram": vram})
    return gpus


def parse_vulkaninfo(text) -> list:
    """vulkaninfo --summary: device names with their local memory when the summary has
    it. The line format differs between SDK versions, so both spellings are accepted."""
    gpus = []
    for line in str(text or "").splitlines():
        found = re.search(r"device\s*name(.*)$", line, re.IGNORECASE)
        if found:
            name = found.group(1).strip().lstrip(":= ").strip('"').strip()
            if name:
                gpus.append({"name": name, "vendor": vendor_of(name), "vram": None})
            continue
        found = re.search(r"(?:local|deviceLocal)\s*memory\D*([\d.]+)\s*(GB|GiB|MB|MiB)",
                          line, re.IGNORECASE)
        if found and gpus and gpus[-1]["vram"] is None:
            value = float(found.group(1))
            gpus[-1]["vram"] = round(value * (1024 if found.group(2).upper().startswith("G")
                                              else 1))
    return gpus


def parse_lspci(text) -> list:
    """lspci: the names of the VGA/display controllers, without memory information."""
    gpus = []
    for line in str(text or "").splitlines():
        if "VGA compatible controller" not in line and "Display controller" not in line:
            continue
        _, _, name = line.partition(": ")
        if ": " in name:                                # remove the kernel driver suffix
            name = name.split(": ")[0]
        if name.strip():
            gpus.append({"name": name.strip(), "vendor": vendor_of(name), "vram": None})
    return gpus


def total_ram_mb() -> int | None:
    """Total memory in MB; None when it cannot be found."""
    if sys.platform == "win32":
        try:
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                            ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                            ("ullTotalPageFile", ctypes.c_uint64),
                            ("ullAvailPageFile", ctypes.c_uint64),
                            ("ullTotalVirtual", ctypes.c_uint64),
                            ("ullAvailVirtual", ctypes.c_uint64),
                            ("ullAvailExtendedVirtual", ctypes.c_uint64)]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.CDLL("kernel32", use_last_error=True)
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys // 1048576
        except Exception:
            return None
        return None
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
        found = re.search(r"MemTotal:\s+(\d+)\s*kB", text)
        if found:
            return int(found.group(1)) // 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1048576
    except (ValueError, OSError):
        return None


def detect(system=None, refresh=False) -> dict:
    """The hardware of this PC: {"gpus": [{"name", "vendor", "vram MB"}], "ram MB"}.
    Never fails: what cannot be found is None, and an empty answer stays empty."""
    system = system or sys.platform
    with _detect_lock:
        if not refresh and system in _detect_cache:
            return _detect_cache[system]
    gpus = []
    if system == "win32":
        nvidia = parse_nvidia_smi(_run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]))
        gpus += nvidia
        script = ('Get-CimInstance Win32_VideoController | ForEach-Object '
                  '{ "$($_.Name)`t$($_.AdapterRAM)" }')
        for gpu in parse_wmi(_run(["powershell", "-NoProfile", "-NonInteractive",
                                   "-Command", script], timeout=15.0)):
            if nvidia and gpu["vendor"] == "nvidia":
                continue                      # nvidia-smi already knows that card better
            gpus.append(gpu)
    else:
        gpus = parse_vulkaninfo(_run(["vulkaninfo", "--summary"]))
        if not gpus:
            gpus = parse_lspci(_run(["lspci"]))
    hw = {"gpus": gpus, "ram": total_ram_mb()}
    with _detect_lock:
        _detect_cache[system] = hw
    return hw


def default_runtime(option: str, system=None, hw=None) -> str | None:
    """The runtime key this system would use for the option; None when it has none."""
    key = system_key(system)
    kinds = RUNTIME_KINDS.get(key)
    if not kinds:
        return None
    if option == "cpu":
        return f"{key}-cpu"
    if option != "gpu":
        return None
    if key == "win" and any(g.get("vendor") == "nvidia"
                            for g in (hw or detect(system))["gpus"]):
        return "win-cuda"
    return f"{key}-vulkan"


def recommend(hw: dict | None, system=None) -> dict | None:
    """What to advise for this hardware: {"option", "runtime", "reason"} or None when
    the PC cannot run a model. The reason is one line, in English, translatable."""
    hw = hw or {}
    gpus = [g for g in (hw.get("gpus") or []) if isinstance(g, dict)]
    ram = hw.get("ram")
    best = None
    for gpu in gpus:
        vram = gpu.get("vram")
        if vram is not None and int(vram) >= GPU_MIN_VRAM_MB:
            if best is None or int(vram) > int(best.get("vram")):
                best = gpu
    if best is not None:
        runtime = default_runtime("gpu", system, hw)
        if runtime:
            name = best.get("name") or tr("the graphics card")
            vram = round(int(best["vram"]) / 1024, 1)
            reason = tr("{name} with {vram} GB of video memory").format(name=name,
                                                                        vram=vram)
            return {"option": "gpu", "runtime": runtime, "reason": reason}
    if ram is not None and int(ram) >= CPU_MIN_RAM_MB:
        runtime = default_runtime("cpu", system, hw)
        if runtime:
            reason = tr("no graphics card with 6 GB of video memory; the CPU model fits "
                        "in {ram} GB of memory").format(ram=round(int(ram) / 1024, 1))
            return {"option": "cpu", "runtime": runtime, "reason": reason}
    return None


# ---------------------------------------------------------------------- install

def installed(root=None, data=None) -> dict | None:
    """The {"option", "runtime"} that is present and complete here; None when nothing is.
    Complete means: published in the manifest, every file there with the right size, and
    a llama-server binary in the runtime folder."""
    choice = read_choice(choice_path(root))
    if choice is None:
        return None
    data = data or load_manifest()
    option, runtime = choice["option"], choice["runtime"]
    if not published(data, option=option, runtime=runtime):
        return None
    if "files" in choice and choice["files"] != expected_files(data, option, runtime):
        return None                     # installed from another manifest: an older model
    for entry in files_of(data, "options", option):
        path = models_dir(root) / entry["name"]
        try:
            if path.stat().st_size != int(entry["size"]):
                return None
        except OSError:
            return None
    if server_binary(root, runtime) is None:
        return None
    return {"option": option, "runtime": runtime}


def pending_update(root=None, data=None) -> dict | None:
    """The {"option", "runtime"} to download again so that the AI that was installed here
    matches this version's manifest; None when nothing was installed, when it is up to date,
    or when the manifest does not publish that option (yet).

    An install without the record of its files (made by an older Volura or by the
    installer) that is complete under this manifest is taken as it is, and gets that
    record now, so that the next manifest with another file is noticed."""
    root = Path(root or ai_dir())
    choice = read_choice(choice_path(root))
    if choice is None:
        return None
    data = data or load_manifest()
    option, runtime = choice["option"], choice["runtime"]
    if option not in (data.get("options") or {}):
        return None
    if runtime not in (data.get("runtimes") or {}):
        runtime = default_runtime(option)
    if runtime is None or not published(data, option=option, runtime=runtime):
        return None
    now = installed(root, data)
    if now is not None and now["runtime"] == runtime:
        if "files" not in choice:
            write_choice(root, option, runtime, expected_files(data, option, runtime))
        return None
    return {"option": option, "runtime": runtime}


def prune(root=None, data=None) -> list:
    """Remove what the installed choice no longer uses: model files of an earlier model and
    the folders of other runtimes. Returns the names that went; nothing goes when nothing
    is installed."""
    root = Path(root or ai_dir())
    data = data or load_manifest()
    choice = installed(root, data)
    if choice is None:
        return []
    gone = []
    keep = {f["name"] for f in files_of(data, "options", choice["option"])}
    folder = models_dir(root)
    for path in (sorted(folder.iterdir()) if folder.is_dir() else []):
        if path.is_file() and path.name not in keep:
            path.unlink(missing_ok=True)
            gone.append(path.name)
    folder = runtimes_dir(root)
    for path in (sorted(folder.iterdir()) if folder.is_dir() else []):
        if path.name == choice["runtime"]:
            continue
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
        gone.append(path.name)
    return gone


def server_binary(root=None, runtime=None):
    """The llama-server binary of a runtime folder; None when it is not there."""
    folder = runtimes_dir(root) / str(runtime or "")
    if not runtime or not folder.is_dir():
        return None
    # the runtime says which system it is built for (the tests unpack a Linux one on Windows)
    name = "llama-server.exe" if str(runtime).startswith("win") else "llama-server"
    direct = folder / name
    if direct.is_file():
        return direct
    found = sorted(folder.rglob(name))
    return found[0] if found else None


def _sha256(path) -> str:
    from .updater import CHUNK
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, path: Path, size: int, sha: str, progress=None, cancelled=None,
           done=0, total=0):
    """One file with resume: a partial file is continued when the server allows it,
    the whole file is checked by size and sha256 afterwards. A file that does not match
    is removed, so the next attempt starts clean; a cancel leaves it for the resume."""
    import urllib.request

    from .updater import CHUNK, TIMEOUT
    path.parent.mkdir(parents=True, exist_ok=True)
    have = path.stat().st_size if path.exists() else 0
    if have >= size:
        if sha and _sha256(path) != sha:
            path.unlink(missing_ok=True)
            have = 0
        elif not sha:
            return done
        else:
            return size
    request = urllib.request.Request(url, headers={"User-Agent": "Volura"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with _open(request, TIMEOUT) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status != 206 and have:             # no resume here: start the file over
            have = 0
        out = open(path, "ab" if have else "wb")
        with out, resp:
            while True:
                if cancelled is not None and cancelled():
                    raise InterruptedError(tr("Download cancelled"))
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if progress is not None:
                    progress(done, total)
    if size and path.stat().st_size != size:
        raise ValueError(tr("The download is incomplete; please try again later."))
    if sha and _sha256(path) != sha:
        path.unlink(missing_ok=True)
        raise ValueError(tr("The download is not correct (checksum differs); please "
                            "try again."))
    return done


def _unzip(zip_path: Path, dest: Path) -> None:
    """Unpack a runtime zip into dest; members may not climb out of dest."""
    base = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if target != base and base not in target.parents:
                raise ValueError(tr("The runtime archive contains a file that does not "
                                    "belong in the Volura AI folder."))
        archive.extractall(dest)
        for member in archive.infolist():
            if member.external_attr >> 16 & 0o111:            # keep unix permissions
                target = dest / member.filename
                if target.is_file():
                    target.chmod(target.stat().st_mode | 0o755)


def _untar(tar_path: Path, dest: Path) -> None:
    """Unpack a runtime .tar.gz (the Linux builds of llama.cpp) into dest. The "data"
    filter refuses members that climb out of dest, absolute links and device files; the
    relative symlinks the archive holds between its libraries are kept, and so are the
    execute bits."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as archive:
        try:
            archive.extractall(dest, filter="data")
        except tarfile.FilterError as exc:
            raise ValueError(tr("The runtime archive contains a file that does not "
                                "belong in the Volura AI folder.")) from exc


def download(option: str, progress=None, cancelled=None, runtime=None, root=None,
             data=None, base_url=None) -> Path:
    """Download one option with its runtime: resume partial files, check the sha256 of
    every file, unpack the runtime and write choice.json last. `progress(done, total)`
    counts bytes; `cancelled()` may return True to stop (InterruptedError follows)."""
    data = data or load_manifest()
    if option not in (data.get("options") or {}):
        raise ValueError(tr("Unknown AI option: {option}").format(option=option))
    runtime = runtime or default_runtime(option)
    if runtime is None or runtime not in (data.get("runtimes") or {}):
        raise ValueError(tr("The AI runtime for this system is not published yet."))
    if not published(data, option=option, runtime=runtime):
        raise ValueError(tr("This model is not published yet."))
    base = (base_url or data.get("base_url") or "").rstrip("/") + "/"
    root = Path(root or ai_dir())
    root.mkdir(parents=True, exist_ok=True)
    model_files = [(base + f["name"], models_dir(root) / f["name"], int(f["size"]),
                    str(f["sha256"]))
                   for f in files_of(data, "options", option)]
    runtime_files = [(base + f["name"], runtimes_dir(root) / f["name"], int(f["size"]),
                      str(f["sha256"]))
                     for f in files_of(data, "runtimes", runtime)]
    total = sum(item[2] for item in model_files + runtime_files)
    done = 0
    for url, path, size, sha in model_files + runtime_files:
        done = _fetch(url, path, size, sha, progress, cancelled, done, total)
    old = read_choice(choice_path(root))
    if old is not None and old.get("files") != expected_files(data, option, runtime):
        # another llama.cpp build: unpack it into an empty folder, not over the old one
        shutil.rmtree(runtimes_dir(root) / runtime, ignore_errors=True)
    for entry, path in zip(files_of(data, "runtimes", runtime),
                           [item[1] for item in runtime_files]):
        name = entry["name"].lower()
        target = runtimes_dir(root) / runtime
        if name.endswith(".zip"):
            _unzip(path, target)
        elif name.endswith((".tar.gz", ".tgz", ".tar.xz")):
            _untar(path, target)
        else:
            continue
        path.unlink(missing_ok=True)
    if any(e["name"].lower().endswith((".zip", ".tar.gz", ".tgz", ".tar.xz"))
           for e in files_of(data, "runtimes", runtime)):
        # after every archive: the CUDA build comes as two zips, the server and its cudart
        binary = server_binary(root, runtime)
        if binary is None:
            raise ValueError(tr("The runtime archive holds no llama-server."))
        if sys.platform != "win32":
            binary.chmod(binary.stat().st_mode | 0o755)
    write_choice(root, option, runtime, expected_files(data, option, runtime))
    prune(root, data)
    return root


def remove(root=None) -> bool:
    """Take the models, the runtimes and the choice out again; True when there was a folder."""
    root = Path(root or ai_dir())
    existed = root.is_dir()
    shutil.rmtree(root, ignore_errors=True)
    return existed


def free_port() -> int:
    """A port on 127.0.0.1 that was free at this moment."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_command(option=None, root=None, data=None, port=None, runtime=None) -> list:
    """The llama-server command line for an installed option: the model is the first
    shard, --jinja and -c come from the manifest, -ngl 99 only for the GPU model, and
    the server listens on 127.0.0.1 with a free port."""
    data = data or load_manifest()
    choice = installed(root, data)
    if option is None:
        if choice is None:
            raise ValueError(tr("The AI assistant is not installed."))
        option = choice["option"]
    elif choice is not None and option != choice["option"]:
        choice = None                        # another option is installed than is asked
    runtime = runtime or (choice or {}).get("runtime") or default_runtime(option)
    entry = (data.get("options") or {}).get(option)
    if not entry:
        raise ValueError(tr("Unknown AI option: {option}").format(option=option))
    binary = server_binary(root, runtime)
    if binary is None:
        raise ValueError(tr("The AI assistant is not installed."))
    files = files_of(data, "options", option)
    if not files:
        raise ValueError(tr("Unknown AI option: {option}").format(option=option))
    model = models_dir(root) / files[0]["name"]        # the first shard holds the header
    command = [str(binary), "-m", str(model), "--jinja", "-c", str(int(entry.get("ctx") or
                                                                       8192))]
    if option == "gpu":
        command += ["-ngl", "99"]
    command += ["--host", "127.0.0.1", "--port", str(int(port or free_port()))]
    return command
