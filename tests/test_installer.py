"""The Windows installer and the Linux install script.

Two things happen on top of "copy the program": the AI models are an optional download
that has to agree with volura/ai_models.json to the byte, and the printer profiles come
in only on a clean install or when the build ships new files, never over a file that is
already there. packaging/build.py writes build/ai_files.iss (from the manifest) and
build/profiles.iss before ISCC runs, and the profiles.stamp next to the program is what
the installer and install.sh compare. volura.iss has fallbacks for every generated
define, so a manual ISCC run without building works too.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from volura import ai_models

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "packaging" / "linux" / "install.sh"
BASH = shutil.which("bash")


def load():
    spec = importlib.util.spec_from_file_location("packaging_build", ROOT / "packaging" / "build.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def defines(text):
    """{'AiBase': 'https://...', 'AiGpuModelBytes': '0', ...} of the #define lines;
    quoted values come back without the quotes, doubled ""s back as one ".\""""
    found = {}
    for name, value in re.findall(r"(?m)^#define (\w+) (.+?)\s*$", text):
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1].replace('""', '"')
        found[name] = value
    return found


def iss_section(text, name):
    """The lines of one [Section] of the .iss."""
    lines, active = [], False
    for line in text.splitlines():
        if line.startswith("["):
            active = line.strip() == f"[{name}]"
        elif active:
            lines.append(line)
    return lines


PUBLISHED = {                                # a manifest with everything uploaded
    "base_url": "https://files.example/ai/",
    "options": {
        "gpu": {"label": 'Big "GPU" model', "licence": "OpenMDW-1.1", "files": [
            {"name": "big-00001-of-00002.gguf", "size": 5_000_000_000, "sha256": "aa"},
            {"name": "big-00002-of-00002.gguf", "size": 123, "sha256": "bb"}]},
        "cpu": {"label": "Small CPU model", "licence": "Apache-2.0", "files": [
            {"name": "small.gguf", "size": 2_800_000_000, "sha256": "cc"}]},
    },
    "runtimes": {
        "win-cuda": {"files": [{"name": "cuda.zip", "size": 100, "sha256": "dd"}]},
        "win-vulkan": {"files": [{"name": "vulkan.zip", "size": 90, "sha256": "ee"}]},
        "win-cpu": {"files": [{"name": "cpu.zip", "size": 80, "sha256": "ff"}]},
    },
}


# ------------------------------------------------------------- build/ai_files.iss

def test_the_generated_include_follows_the_manifest():
    build = load()
    data = ai_models.load_manifest()
    found = defines(build.ai_files_iss())
    assert found["AiBase"] == data["base_url"]
    for key, prefix in (("gpu", "AiGpu"), ("cpu", "AiCpu")):
        option = data["options"][key]
        assert found[prefix + "Label"] == option["label"]
        assert found[prefix + "Licence"] == option["licence"]
        assert found[prefix + "ModelBytes"] == str(sum(f["size"] for f in option["files"]))
        # the same published rule as volura/ai_models.py: the installer never disagrees
        published = ai_models.published(data, option=key)
        assert found[prefix + "ModelPublished"] == ("yes" if published else "no")
        assert found[prefix + "ModelFiles"] == ";".join(
            f"{f['name']}|{f['sha256']}" for f in option["files"])
    for key, prefix in (("win-cuda", "AiRtWinCuda"), ("win-vulkan", "AiRtWinVulkan"),
                        ("win-cpu", "AiRtWinCpu")):
        published = ai_models.published(data, runtime=key)
        assert found[prefix + "Published"] == ("yes" if published else "no")
        assert found[prefix + "Bytes"] == str(sum(f["size"] for f in
                                                  ai_models.files_of(data, "runtimes", key)))


def test_a_published_manifest_comes_out_as_downloadable():
    build = load()
    found = defines(build.ai_files_iss(PUBLISHED))
    assert found["AiGpuModelPublished"] == "yes"
    assert found["AiGpuModelBytes"] == "5000000123"
    assert found["AiGpuModelFiles"] == ("big-00001-of-00002.gguf|aa;"
                                        "big-00002-of-00002.gguf|bb")
    assert found["AiGpuLabel"] == 'Big "GPU" model'      # the doubled quotes survive
    assert found["AiRtWinCudaPublished"] == "yes"
    assert found["AiBase"] == "https://files.example/ai/"


def test_an_unpublished_option_is_offered_as_such_and_never_downloaded():
    build = load()
    manifest = json.loads(json.dumps(PUBLISHED))           # a copy to break up
    manifest["options"]["cpu"]["files"][0]["sha256"] = ""  # not uploaded yet
    found = defines(build.ai_files_iss(manifest))
    assert found["AiCpuModelPublished"] == "no"
    # the size is still shown (the maintainer knows it), but the empty sha256 stays out
    assert "small.gguf|" in found["AiCpuModelFiles"]


def test_an_empty_manifest_still_makes_a_complete_include():
    build = load()
    found = defines(build.ai_files_iss({}))                # a manifest with nothing in it
    expected = {"AiBase"}
    for prefix in ("AiGpu", "AiCpu"):
        expected |= {prefix + s for s in
                     ("Label", "Licence", "ModelBytes", "ModelPublished", "ModelFiles")}
    for prefix in ("AiRtWinCuda", "AiRtWinVulkan", "AiRtWinCpu"):
        expected |= {prefix + s for s in ("Bytes", "Published", "Files")}
    assert set(found) == expected
    assert found["AiBase"] == ""
    assert found["AiGpuModelPublished"] == "no"
    assert found["AiGpuModelBytes"] == "0"
    assert found["AiRtWinCpuFiles"] == ""


# ------------------------------------------------------------------- volura.iss

def test_every_generated_define_has_a_fallback_in_the_installer():
    build = load()
    iss = (ROOT / "packaging" / "windows" / "volura.iss").read_text(encoding="utf-8")
    generated = set(defines(build.ai_files_iss())) | {"ProfilesStamp"}
    fallbacks = set(re.findall(r"(?m)^#ifndef (\w+)", iss))
    assert generated <= fallbacks                          # a run without build\ works
    defined = generated | set(re.findall(r"(?m)^\s*#define (\w+)", iss))
    used = set(re.findall(r"\{#(\w+)\}", iss))
    assert used <= defined                                 # no define used that is not there


def test_the_program_copy_never_touches_the_profiles():
    iss = (ROOT / "packaging" / "windows" / "volura.iss").read_text(encoding="utf-8")
    files = iss_section(iss, "Files")
    main = [line for line in files if re.search(r"Source: .*\\Volura\\\*", line)]
    assert len(main) == 1
    excludes = main[0].split("Excludes:")[1].split(";")[0]
    for part in ("curaengine\\resources\\*", "uvtools\\profiles\\*", "profiles.stamp"):
        assert part in excludes                            # the copy leaves the profiles out


def test_the_profiles_come_in_only_where_nothing_is_in_the_way():
    iss = (ROOT / "packaging" / "windows" / "volura.iss").read_text(encoding="utf-8")
    guarded = [line for line in iss_section(iss, "Files") if "Check: ProfilesChanged" in line]
    assert len(guarded) == 3                               # resources, profiles, stamp
    for line in guarded:
        assert "skipifsourcedoesntexist" in line           # a build without the slicer
    for line in guarded[:2]:                               # never over an existing file
        assert "onlyifdoesntexist" in line
    delete = [line for line in iss_section(iss, "InstallDelete")
              if line.strip() and not line.startswith(";")]
    assert len(delete) == 1 and "_internal" in delete[0]   # the sweep leaves the profiles


# ----------------------------------------------------------------- profiles.stamp

def make_app(tmp_path, cura="5.14.0", uvtools="7.1.2"):
    """A dist\\Volura with the minimum of profiles for the stamp."""
    app = tmp_path / "Volura"
    for rel in ("curaengine/VERSION", "curaengine/resources/definitions/fpd.def",
                "uvtools/VERSION", "uvtools/profiles/printer/soda.ini"):
        path = app / Path(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text({"curaengine/VERSION": cura, "uvtools/VERSION": uvtools}.get(rel, "x"),
                        encoding="utf-8")
    return app


def touch(app, rel):
    path = app / Path(*rel.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def test_the_stamp_follows_the_versions_and_the_file_list(tmp_path):
    build = load()
    a, b = make_app(tmp_path / "a"), make_app(tmp_path / "b")
    stamp = build.profiles_stamp(a)
    assert stamp == build.profiles_stamp(b)                # same build, same stamp
    assert stamp.startswith("5.14.0|7.1.2|") and len(stamp.split("|")[2]) == 16
    (a / "curaengine" / "VERSION").write_text("5.15.0\n", encoding="utf-8")
    assert build.profiles_stamp(a) != stamp                # a new CuraEngine version
    touch(b, "curaengine/resources/definitions/new.def")
    assert build.profiles_stamp(b) != stamp                # a new printer definition
    (b / "curaengine/resources/definitions/new.def").unlink()
    (b / "curaengine/resources/definitions/fpd.def").write_text("edited\n", encoding="utf-8")
    assert build.profiles_stamp(b) == stamp                # edited contents change nothing


def test_files_outside_the_profile_folders_do_not_change_the_stamp(tmp_path):
    build = load()
    a, b = make_app(tmp_path / "a"), make_app(tmp_path / "b")
    touch(b, "curaengine/CuraEngine.exe")
    touch(b, "Volura.exe")
    assert build.profiles_stamp(a) == build.profiles_stamp(b)


def test_an_app_without_profiles_has_no_stamp(tmp_path):
    build = load()
    touch(tmp_path / "Volura", "Volura.exe")               # a build without curaengine/uvtools
    assert build.profiles_stamp(tmp_path / "Volura") == ""   # the installer then leaves all alone


def test_write_profiles_stamp_lands_next_to_the_program(tmp_path):
    build = load()
    app = make_app(tmp_path)
    stamp = build.write_profiles_stamp(app)
    assert (app / "profiles.stamp").read_text(encoding="utf-8") == stamp + "\n"


# --------------------------------------------------------------------- build.py

def captured_runs(tmp_path, monkeypatch, build):
    """build.py working in tmp_path with the subprocess calls captured (nothing runs)."""
    commands = []
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build.subprocess, "run",
                        lambda cmd, **kwargs: commands.append([str(c) for c in cmd]))
    return commands


def test_the_manifest_goes_into_the_program(tmp_path, monkeypatch):
    build = load()
    (tmp_path / "volura").mkdir()
    (tmp_path / "volura" / "__init__.py").write_text('__version__ = "0.0.1"\n', encoding="utf-8")
    commands = captured_runs(tmp_path, monkeypatch, build)
    build.pyinstaller("windows")
    add_data = [commands[0][i + 1] for i, part in enumerate(commands[0]) if part == "--add-data"]
    assert any(Path(part.split(os.pathsep)[0]).name == "ai_models.json" for part in add_data)


def test_the_includes_are_written_before_the_installer_runs(tmp_path, monkeypatch):
    build = load()
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "DIST", tmp_path / "dist")
    manifest = tmp_path / "ai_models.json"
    manifest.write_text(json.dumps(PUBLISHED), encoding="utf-8")
    monkeypatch.setattr(build, "AI_MANIFEST", manifest)
    make_app(tmp_path / "dist" / "Volura")
    build.inno_includes()
    ai = defines((tmp_path / "build" / "ai_files.iss").read_text(encoding="utf-8"))
    assert ai["AiBase"] == "https://files.example/ai/"
    assert ai["AiGpuModelPublished"] == "yes"
    profiles = defines((tmp_path / "build" / "profiles.iss").read_text(encoding="utf-8"))
    assert profiles["ProfilesStamp"] == build.profiles_stamp(tmp_path / "dist" / "Volura")


# ---------------------------------------------------------------------- install.sh

def sh_path(path):
    """A path as bash wants it: forward slashes, C:/tmp/x as /c/tmp/x (Git Bash)."""
    s = str(path).replace("\\", "/")
    if re.match(r"^[A-Za-z]:", s):
        s = "/" + s[0].lower() + s[2:]
    return s


def make_release(tmp_path):
    """An unpacked build next to install.sh, as the tar.gz delivers it."""
    here = tmp_path / "Volura"
    touch(here, "Volura")
    (here / "Volura").write_text("#!/bin/sh\n", encoding="utf-8")
    touch(here, "volura.desktop")
    (here / "volura.desktop").write_text("[Desktop Entry]\nExec=/opt/Volura %f\n", encoding="utf-8")
    touch(here, "curaengine/resources/definitions/fpd.def")
    touch(here, "uvtools/profiles/printer/soda.ini")
    touch(here, "profiles.stamp")
    (here / "profiles.stamp").write_text("5.14.0|7.1.2|aaa\n", encoding="utf-8")
    script = here / "install.sh"                           # install.sh lies in the build itself
    script.write_text(SCRIPT.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8")
    return here, script


def run_install(script, home, dest, *args):
    env = dict(os.environ, HOME=sh_path(home), VOLURA_PREFIX=sh_path(dest))
    return subprocess.run([BASH, sh_path(script), *args], env=env,
                          capture_output=True, text=True, timeout=180)


@pytest.mark.skipif(BASH is None, reason="no bash on this machine")
def test_the_linux_install_keeps_your_profile_edits(tmp_path):
    here, script = make_release(tmp_path)
    home, dest = tmp_path / "home", tmp_path / "opt" / "volura"
    run = run_install(script, home, dest)
    assert run.returncode == 0, run.stderr
    fpd = dest / "curaengine/resources/definitions/fpd.def"
    assert fpd.is_file()                                   # clean install: the profiles are in
    # the user edits a definition, adds one, and installs a new version the next week
    fpd.write_text("my own speeds\n", encoding="utf-8")
    touch(dest, "curaengine/resources/definitions/homebrew.def")
    touch(here, "curaengine/resources/definitions/new.def")
    run = run_install(script, home, dest)
    assert run.returncode == 0, run.stderr
    assert fpd.read_text(encoding="utf-8") == "my own speeds\n"
    assert (dest / "curaengine/resources/definitions/homebrew.def").is_file()
    assert (dest / "curaengine/resources/definitions/new.def").is_file()   # new files still arrive
    assert (dest / "uvtools/profiles/printer/soda.ini").is_file()
    assert f"Exec={sh_path(dest)}/Volura" in \
        (home / ".local/share/applications/volura.desktop").read_text(encoding="utf-8")
    run = run_install(script, home, dest, "--remove")
    assert run.returncode == 0, run.stderr
    assert not dest.exists()
    assert not (home / ".local/share/applications/volura.desktop").exists()


@pytest.mark.skipif(BASH is None, reason="no bash on this machine")
def test_the_linux_install_still_refuses_dangerous_prefixes(tmp_path):
    here, script = make_release(tmp_path)
    env = dict(os.environ, HOME=sh_path(tmp_path / "home"), VOLURA_PREFIX="/")
    run = subprocess.run([BASH, sh_path(script)], env=env,
                         capture_output=True, text=True, timeout=180)
    assert run.returncode != 0 and "dangerous" in run.stderr


# --------------------------------------------------------------- compiling the .iss

SIX_THREE_PROBE = """; the functions this .iss needs, added in Inno Setup 6.3
[Setup]
AppName=volura-probe
AppVersion=1.0
DefaultDirName={autopf}\\probe
DisableProgramGroupPage=yes
OutputBaseFilename=probe
[Code]
procedure InitializeWizard;
begin
  DownloadTemporaryFile('https://example.invalid/x', 'x', '', nil);
  ExtractArchive('a.zip', 'b', '', True, nil);
end;
"""


def iscc_supports_six_three(iscc, tmp_path):
    """Whether this ISCC knows the 6.3 download/archive functions; ISCC itself never
    says which version it is, so a script using them is compiled to find out."""
    folder = tmp_path / "probe"
    folder.mkdir(parents=True, exist_ok=True)
    probe = folder / "probe.iss"
    probe.write_text(SIX_THREE_PROBE, encoding="utf-8")
    run = subprocess.run([str(iscc), "/Q", "probe.iss"], cwd=str(folder),
                         capture_output=True, text=True, timeout=300)
    return run.returncode == 0


def test_the_installer_compiles(tmp_path):
    build = load()
    iscc = build.find_iscc()
    if iscc is None:
        pytest.skip("Inno Setup 6 is not installed here")
    if not iscc_supports_six_three(iscc, tmp_path / "probe"):
        pytest.skip("this build of volura.iss needs Inno Setup 6.3 or newer")
    root = tmp_path / "root"
    touch(root, "dist/Volura/Volura.exe")                  # what [Files] has to find
    shutil.copy2(ROOT / "LICENSE", root / "LICENSE")
    (root / "assets").mkdir(parents=True)
    shutil.copy2(ROOT / "assets" / "volura.ico", root / "assets" / "volura.ico")
    # the includes that packaging/build.py normally writes before ISCC runs
    (root / "build").mkdir()
    (root / "build" / "ai_files.iss").write_text(load().ai_files_iss(), encoding="utf-8")
    (root / "build" / "profiles.iss").write_text('; test\n#define ProfilesStamp "5.14.0|7.1.2|abc"\n',
                                                 encoding="utf-8")
    run = subprocess.run([str(iscc), "/Q", "/DAppVersion=0.0.0.1", f"/DRoot={root}",
                          str(ROOT / "packaging" / "windows" / "volura.iss")],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert (root / "dist" / "Volura-windows-setup.exe").is_file()
