"""Builds a standalone version of Volura with PyInstaller.

    python packaging/build.py

    Windows -> dist/Volura/Volura.exe  + dist/Volura-windows-x86_64.zip
               + dist/Volura-windows-setup.exe (when Inno Setup 6 is present)
    Linux   -> dist/Volura/Volura      + dist/Volura-linux-x86_64.tar.gz
    macOS   -> dist/Volura/Volura.app  + dist/Volura-macos-<arch>.zip

PyInstaller cannot cross-compile: build on the platform you are building for.
The workflow in .github/workflows/build.yml does that for Windows and Linux.
The licenses (LICENSE.txt and THIRD_PARTY_LICENSES.txt, see licenses.py) are always
included. When ./curaengine is there (tools/fetch_curaengine.py) it goes next to the program,
so File > Slice works; without it Volura says the slicer is not part of that copy. The Linux build also includes `volura.desktop` and `install.sh`; that script
puts Volura in ~/.local/opt/volura and the menu entry in ~/.local/share/applications.
Before the installer runs, build.py writes the includes it reads (build/ai_files.iss from
volura/ai_models.json, build/profiles.iss) and the profiles.stamp next to the program.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
ASSETS = ROOT / "assets"
LINUX_DIR = ROOT / "packaging" / "linux"
LINUX_EXTRA = ("volura.desktop", "install.sh")
INSTALLER = ROOT / "packaging" / "windows" / "volura.iss"
AI_MANIFEST = ROOT / "volura" / "ai_models.json"
#: the folders whose contents are the printer profiles; install.sh and the installer
#: bring them in again only when that list changes (see profiles_stamp)
PROFILE_DIRS = ("curaengine/resources", "uvtools/profiles")
#: the copyright of Volura.exe and of the installer, as shown under Properties > Details;
#: packaging/windows/volura.iss repeats it, tests/test_packaging_version.py checks they agree
LEGAL_COPYRIGHT = "(c) 2026 L. van der Poel, MIT License"

SYSTEMS = {"win32": "windows", "linux": "linux", "darwin": "macos"}
ARCHES = {"amd64": "x86_64", "x64": "x86_64", "x86_64": "x86_64", "i386": "x86",
          "i686": "x86", "aarch64": "aarch64", "arm64": "aarch64"}


def target():
    """('windows', 'x86_64') / ('linux', 'x86_64') / ..."""
    system = SYSTEMS.get(sys.platform)
    if system is None:
        raise SystemExit(f"Volura does not build on {sys.platform}; build on Windows, Linux or macOS.")
    machine = (platform.machine() or "unknown").lower()
    return system, ARCHES.get(machine, machine)


def icon(system):
    """The icon PyInstaller can use; on Linux the desktop file sets the icon."""
    name = {"windows": "volura.ico", "macos": "volura.icns"}.get(system)
    path = ASSETS / name if name else None
    return path if path is not None and path.is_file() else None


def version_numbers(text):
    """(0, 2, 79, 0) from "0.2.79"; the leading numbers of "0.2.80.dev1" or "1.0rc1", padded with 0."""
    numbers = []
    for part in text.split("."):
        digits = re.match(r"\d+", part)
        if digits is None:
            break
        numbers.append(int(digits.group()))
    return tuple((numbers + [0, 0, 0, 0])[:4])


def version_info_text(version):
    """The version information of Volura.exe: the product name, version and publisher that
    Properties > Details shows and that antivirus and code-signing services look at.

    The text format of PyInstaller's --version-file; only Windows has such a resource in its
    executables, so the Linux and macOS builds do not use this.
    """
    vers = version_numbers(version)
    fields = [("CompanyName", "Volura"),
              ("FileDescription", "Volura"),
              ("FileVersion", version),
              ("InternalName", "Volura"),
              ("LegalCopyright", LEGAL_COPYRIGHT),
              ("OriginalFilename", "Volura.exe"),
              ("ProductName", "Volura"),
              ("ProductVersion", version)]
    structs = ",\n        ".join(f"StringStruct({key!r}, {value!r})" for key, value in fields)
    return f"""# UTF-8
#
# The version information of Volura.exe, written by packaging/build.py from the version in
# volura/__init__.py for PyInstaller's --version-file.
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={vers!r},
    prodvers={vers!r},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [
        {structs}
        ]
      )
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""


def win32_version_file(system):
    """build/volura_version_info.txt for PyInstaller's --version-file; the other systems give
    None, since only a Windows executable carries version information."""
    if system != "windows":
        return None
    path = ROOT / "build" / "volura_version_info.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(version_info_text(version()), encoding="utf-8")
    return path


def pyinstaller(system):
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed"]
    ic = icon(system)
    if ic is not None:
        cmd += ["--icon", str(ic)]
    vf = win32_version_file(system)
    if vf is not None:
        cmd += ["--version-file", str(vf)]
    cmd += [
        "--name", "Volura",
        "--add-data", f"{ASSETS / 'volura.png'}{os.pathsep}assets",
        "--add-data", f"{AI_MANIFEST}{os.pathsep}volura",      # what the AI download offers
        "--collect-submodules", "OpenGL.platform",
        "--collect-submodules", "OpenGL.arrays",
        "--collect-submodules", "volura.locale",      # loaded by name (i18n.table)
        "--collect-binaries", "manifold3d",
        "--collect-all", "cascadio",                  # OpenCASCADE: reading STEP files
        "main.py",
    ]
    print(" ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def executable(system):
    """What PyInstaller produces as the program; on macOS that is an .app bundle."""
    if system == "windows":
        return DIST / "Volura" / "Volura.exe"
    if system == "macos":
        return DIST / "Volura" / "Volura.app"
    return DIST / "Volura" / "Volura"


def add_linux_files():
    """The build script itself is platform independent; only Linux gets a menu entry and icon."""
    app = DIST / "Volura"
    for name in LINUX_EXTRA:
        src = LINUX_DIR / name
        if src.is_file():
            shutil.copy2(src, app / name)
    png = ASSETS / "volura.png"
    if png.is_file():
        shutil.copy2(png, app / "volura.png")
    for f in (app / "install.sh", app / "volura.desktop"):
        if f.is_file():
            f.chmod(f.stat().st_mode | 0o755)


def add_slicer():
    """CuraEngine and the Cura printer profiles next to the program, for File > Slice, and
    UVtools' command line with the resin printer profiles, for File > Slice for Resin."""
    engine = ROOT / "curaengine"
    if engine.is_dir():
        shutil.copytree(engine, DIST / "Volura" / "curaengine", dirs_exist_ok=True)
    else:
        print("No ./curaengine: this build cannot slice (tools/fetch_curaengine.py).")
    uvtools = ROOT / "uvtools"
    if uvtools.is_dir():
        shutil.copytree(uvtools, DIST / "Volura" / "uvtools", dirs_exist_ok=True)
    else:
        print("No ./uvtools: this build cannot slice for resin (tools/fetch_uvtools.py).")


def profiles_stamp(app):
    """The fingerprint of the bundled printer profiles: the two version numbers and a
    hash of the file list. install.sh and the Windows installer keep a profiles.stamp
    next to the program and bring in profiles again only when this text changed, so
    your own edits to a profile survive an update. "" when this build ships none."""
    versions = []
    for folder in ("curaengine", "uvtools"):
        path = app / folder / "VERSION"
        versions.append(path.read_text(encoding="utf-8").strip() if path.is_file() else "")
    names = sorted(str(p.relative_to(app).as_posix()).lower()
                   for rel in PROFILE_DIRS
                   for p in (app / Path(*rel.split("/"))).rglob("*") if p.is_file())
    if not names:
        return ""
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()[:16]
    return "|".join(versions + [digest])


def write_profiles_stamp(app):
    """profiles.stamp in dist\\Volura; the installer and install.sh compare it with the
    stamp of the installed copy."""
    stamp = profiles_stamp(app)
    (app / "profiles.stamp").write_bytes((stamp + "\n").encode("utf-8"))
    return stamp


def iss_quote(value):
    """Text as the Inno Setup preprocessor wants it: between quotes, with doubled \"s."""
    return '"' + str(value).replace('"', '""') + '"'


def ai_files_iss(manifest=None):
    """The text of build/ai_files.iss: this manifest as Inno Setup defines, so the
    installer offers exactly the same models as the AI assistant page of Volura and
    checks its downloads with the same SHA-256 sums (packaging/windows/volura.iss)."""
    data = manifest
    if data is None:
        data = json.loads(AI_MANIFEST.read_text(encoding="utf-8"))

    def block(prefix, files):
        total = sum(int(f.get("size") or 0) for f in files)
        ready = bool(files) and all(int(f.get("size") or 0) > 0 and str(f.get("sha256") or "")
                                    for f in files)
        names = ";".join(f"{f['name']}|{str(f.get('sha256') or '')}" for f in files)
        return [f"#define {prefix}Bytes {total}",
                f"#define {prefix}Published {iss_quote('yes' if ready else 'no')}",
                f"#define {prefix}Files {iss_quote(names)}"]

    options = data.get("options") or {}
    runtimes = data.get("runtimes") or {}
    lines = ["; Generated by packaging/build.py from volura/ai_models.json; do not edit.",
             f"#define AiBase {iss_quote(data.get('base_url') or '')}"]
    for key, prefix in (("gpu", "AiGpu"), ("cpu", "AiCpu")):
        option = options.get(key) or {}
        lines += [f"#define {prefix}Label {iss_quote(option.get('label') or key)}",
                  f"#define {prefix}Licence {iss_quote(option.get('licence') or '')}"]
        lines += block(prefix + "Model", option.get("files") or [])
    for key, prefix in (("win-cuda", "AiRtWinCuda"), ("win-vulkan", "AiRtWinVulkan"),
                        ("win-cpu", "AiRtWinCpu")):
        lines += block(prefix, (runtimes.get(key) or {}).get("files") or [])
    return "\n".join(lines) + "\n"


def inno_includes():
    """The two include files that volura.iss reads from build/; the .iss has fallbacks,
    so a manual ISCC run without building works too."""
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    (build / "ai_files.iss").write_text(ai_files_iss(), encoding="utf-8")
    stamp = profiles_stamp(DIST / "Volura")
    (build / "profiles.iss").write_text(
        "; Generated by packaging/build.py; do not edit.\n"
        f"#define ProfilesStamp {iss_quote(stamp)}\n", encoding="utf-8")


def archive(system, arch):
    name = f"Volura-{system}-{arch}"
    app = DIST / "Volura"
    binary = executable(system)
    if not binary.exists():
        raise SystemExit(f"PyInstaller did not create {binary}; see the message above.")
    binary.chmod(binary.stat().st_mode | 0o755)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import licenses
    licenses.write(app)            # LICENSE.txt and THIRD_PARTY_LICENSES.txt next to the program
    write_profiles_stamp(app)      # install.sh and the installer keep profiles on its word
    if system == "linux":
        add_linux_files()
        fmt = "gztar"
    else:
        fmt = "zip"
    made = Path(shutil.make_archive(str(DIST / name), fmt, str(DIST), "Volura"))
    print(f"Done: {made}  ({round(made.stat().st_size / 1e6, 1)} MB)")
    return made


def find_iscc():
    """The Inno Setup compiler: on the PATH or in one of the usual places."""
    found = shutil.which("iscc") or shutil.which("ISCC")
    if found:
        return Path(found)
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        if base:
            path = Path(base) / "Inno Setup 6" / "ISCC.exe"
            if path.is_file():
                return path
    return None


def version():
    text = (ROOT / "volura" / "__init__.py").read_text(encoding="utf-8")
    return text.split("__version__ = ", 1)[1].split()[0].strip("\"'")


def installer():
    """dist/Volura-windows-setup.exe: the installer, also used by the automatic update."""
    iscc = find_iscc()
    if iscc is None:
        print("Inno Setup 6 not found: no installer made (only the zip).")
        return None
    # VersionInfoVersion only accepts numbers, so a dev version goes in as its four numbers
    numbers = ".".join(str(n) for n in version_numbers(version()))
    subprocess.run([str(iscc), "/Q", f"/DAppVersion={numbers}", str(INSTALLER)], check=True)
    made = DIST / "Volura-windows-setup.exe"
    print(f"Done: {made}  ({round(made.stat().st_size / 1e6, 1)} MB)")
    return made


def main():
    system, arch = target()
    print(f"Building Volura for {system}-{arch} (Python {platform.python_version()})")
    pyinstaller(system)
    add_slicer()
    archive(system, arch)
    if system == "windows":
        inno_includes()
        installer()
    print("Now unpack and start it"
          + (", then run ./install.sh for the menu entry" if system == "linux" else "."))


if __name__ == "__main__":
    main()
