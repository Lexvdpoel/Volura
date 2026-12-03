"""The optional AI model: advising per hardware, downloading with resume and checksum.

The download runs against a small HTTP server on localhost that serves fixed bytes and
answers Range requests, so resume, the checksum and "choice.json comes last" are tested
without a network and without ever touching the real AI folder.
"""
import hashlib
import io
import json
import os
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import ai_models  # noqa: E402


def blob(seed, n):
    return (seed * (n // len(seed) + 1))[:n]


RUNTIME_ZIP = io.BytesIO()
with zipfile.ZipFile(RUNTIME_ZIP, "w") as zf:
    zf.writestr("llama-server", "binary")
    zf.writestr("llama-server.exe", "binary")
RUNTIME_ZIP = RUNTIME_ZIP.getvalue()

EVIL_ZIP = io.BytesIO()
with zipfile.ZipFile(EVIL_ZIP, "w") as zf:
    zf.writestr("../escaped.txt", "nope")
    zf.writestr("llama-server", "binary")
EVIL_ZIP = EVIL_ZIP.getvalue()

def _tar():
    """A runtime as llama.cpp ships it for Linux: a folder, the server with its execute bit
    and a library reached through a relative symlink."""
    import tarfile
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tf:
        for name, data, mode in (("build/bin/llama-server", b"binary", 0o755),
                                 ("build/bin/libllama.so.0.0.1", b"lib", 0o644)):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tf.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("build/bin/libllama.so")
        link.type, link.linkname = tarfile.SYMTYPE, "libllama.so.0.0.1"
        tf.addfile(link)
    return out.getvalue()


def _evil_tar():
    import tarfile
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tf:
        info = tarfile.TarInfo("../escaped.txt")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"nope"))
    return out.getvalue()


CUDART_ZIP = io.BytesIO()
with zipfile.ZipFile(CUDART_ZIP, "w") as zf:
    zf.writestr("cudart64_13.dll", "runtime")
CUDART_ZIP = CUDART_ZIP.getvalue()

#: what the fake server serves: name -> bytes
FILES = {
    "runtime.tar.gz": _tar(),
    "evil.tar.gz": _evil_tar(),
    "cudart.zip": CUDART_ZIP,
    "gpu-00001-of-00002.gguf": blob(b"g", 5000),
    "gpu-00002-of-00002.gguf": blob(b"G", 3000),
    "cpu-00001-of-00001.gguf": blob(b"c", 2000),
    "runtime.zip": RUNTIME_ZIP,
    "evil.zip": EVIL_ZIP,
}


def entry(name):
    data = FILES[name]
    return {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def manifest(runtime="runtime.zip"):
    """A manifest of published files, shaped like volura/ai_models.json."""
    return {"release": "ai-test", "base_url": "",
            "options": {
                "gpu": {"model": "Gpu-Test", "label": "Gpu Test (GPU)", "think": True,
                        "ctx": 4096, "licence": "Test-1.0",
                        "files": [entry("gpu-00001-of-00002.gguf"),
                                  entry("gpu-00002-of-00002.gguf")]},
                "cpu": {"model": "Cpu-Test", "label": "Cpu Test (CPU)", "think": False,
                        "ctx": 2048, "licence": "Test-2.0",
                        "files": [entry("cpu-00001-of-00001.gguf")]}},
            "runtimes": {key: {"files": [entry(runtime)]} for key in
                         ("win-cuda", "win-vulkan", "win-cpu", "linux-vulkan",
                          "linux-cpu")}}


class Handler(BaseHTTPRequestHandler):
    """Serves FILES with Range support; counts the requests it answered."""

    requests = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        name = self.path.lstrip("/")
        rng = self.headers.get("Range") or ""
        Handler.requests.append((name, rng))
        data = FILES.get(name)
        if data is None:
            self.send_error(404)
            return
        if rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            body = data[start:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


@pytest.fixture()
def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    Handler.requests = []
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


# ------------------------------------------------------------------- advising

def test_recommend_follows_the_hardware():
    gpus = lambda name, vram: {"gpus": [{"name": name, "vendor": ai_models.vendor_of(name),
                                         "vram": vram}], "ram": 16384}
    rec = ai_models.recommend(gpus("NVIDIA GeForce RTX 3060", 8192), "win32")
    assert (rec["option"], rec["runtime"]) == ("gpu", "win-cuda")
    rec = ai_models.recommend(gpus("AMD Radeon RX 6600", 8192), "win32")
    assert (rec["option"], rec["runtime"]) == ("gpu", "win-vulkan")
    rec = ai_models.recommend(gpus("AMD Radeon RX 6600", 8192), "linux")
    assert (rec["option"], rec["runtime"]) == ("gpu", "linux-vulkan")
    rec = ai_models.recommend(gpus("Intel UHD 620", 2048), "win32")
    assert (rec["option"], rec["runtime"]) == ("cpu", "win-cpu")
    assert ai_models.recommend({"gpus": [], "ram": 4096}, "win32") is None
    assert ai_models.recommend(None, "win32") is None
    assert ai_models.recommend({"gpus": "not a list", "ram": None}, "win32") is None


def test_recommend_picks_the_biggest_card():
    hw = {"gpus": [{"name": "Intel UHD", "vendor": "intel", "vram": 2048},
                   {"name": "NVIDIA GeForce GTX 1660", "vendor": "nvidia", "vram": 6144}],
          "ram": 8192}
    rec = ai_models.recommend(hw, "win32")
    assert (rec["option"], rec["runtime"]) == ("gpu", "win-cuda")
    assert "GTX 1660" in rec["reason"]


def test_no_cuda_on_linux():
    hw = {"gpus": [{"name": "NVIDIA GeForce RTX 3060", "vendor": "nvidia", "vram": 8192}],
          "ram": 16384}
    assert ai_models.default_runtime("gpu", "linux", hw) == "linux-vulkan"
    assert ai_models.default_runtime("gpu", "win32", hw) == "win-cuda"
    assert ai_models.default_runtime("cpu", "win32", hw) == "win-cpu"
    assert ai_models.default_runtime("gpu", "darwin", hw) is None


def test_vendor_of():
    assert ai_models.vendor_of("NVIDIA GeForce RTX 4090") == "nvidia"
    assert ai_models.vendor_of("Radeon RX 7900 XTX") == "amd"
    assert ai_models.vendor_of("Intel Arc A770") == "intel"
    assert ai_models.vendor_of("llvmpipe") == "other"
    assert ai_models.vendor_of("") is None


def test_parse_helpers():
    gpus = ai_models.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288\nbroken line")
    assert gpus[0] == {"name": "NVIDIA GeForce RTX 3060", "vendor": "nvidia", "vram": 12288}
    assert len(gpus) == 1
    gpus = ai_models.parse_wmi("NVIDIA GeForce GT 1030\t2147483648\nRadeon RX 6600\t")
    assert gpus[0]["vram"] == 2048 and gpus[0]["vendor"] == "nvidia"
    assert gpus[1]["vram"] is None and gpus[1]["vendor"] == "amd"
    assert ai_models.parse_wmi("") == []
    gpus = ai_models.parse_vulkaninfo('Device Name: "AMD Radeon RX 6600"\n'
                                      "\tlocalMemory = 8192 MB")
    assert gpus == [{"name": "AMD Radeon RX 6600", "vendor": "amd", "vram": 8192}]
    gpus = ai_models.parse_lspci("00:02.0 VGA compatible controller: Intel Corporation "
                                 "UHD Graphics 620 (rev 02)\n00:1f.0 ISA bridge: x")
    assert gpus[0]["vendor"] == "intel" and gpus[0]["vram"] is None


def test_size_text():
    assert ai_models.size_text(5100000000) == "5.1 GB"
    assert ai_models.size_text(2760000000) == "2.8 GB"
    assert ai_models.size_text(850000) == "850 KB"
    assert ai_models.size_text(0) == "0 KB"


def test_read_choice_tolerates_the_installer(tmp_path):
    payload = {"option": "gpu", "runtime": "win-cuda"}
    good = json.dumps(payload)
    for i, enc in enumerate(("utf-8", "utf-8-sig", "utf-16")):
        path = tmp_path / f"choice-{i}.json"
        path.write_bytes(good.encode(enc))
        assert ai_models.read_choice(path) == payload
    broken = tmp_path / "broken.json"
    broken.write_text("not json at all", encoding="utf-8")
    assert ai_models.read_choice(broken) is None
    empty = tmp_path / "empty.json"
    empty.write_text('{"option": "gpu"}', encoding="utf-8")   # no runtime: no choice
    assert ai_models.read_choice(empty) is None
    assert ai_models.read_choice(tmp_path / "does-not-exist.json") is None


# ------------------------------------------------------ the shipped manifest

def test_the_shipped_manifest_is_consistent():
    data = ai_models.load_manifest()
    assert data["release"] == "ai-1"
    assert data["base_url"].endswith("/")
    assert set(data["options"]) == {"gpu", "cpu"}
    for name, option in data["options"].items():
        files = option["files"]
        assert files and option["label"] and option["licence"]
        names = [f["name"] for f in files]
        shards = [n for n in names if n.endswith(".gguf")]
        assert names[:len(shards)] == sorted(shards)        # the first shard comes first
        assert shards[0].endswith("-00001-of-%05d.gguf" % len(shards))
        # the licence texts lie next to the model they belong to
        assert any(n.startswith("LICENSE-") for n in names) and "NOTICE-models.txt" in names
    for key, runtime in data["runtimes"].items():
        assert key in {f"{sys_}-{kind}" for sys_ in ai_models.RUNTIME_KINDS
                       for kind in ai_models.RUNTIME_KINDS[sys_]}
        suffix = ".zip" if key.startswith("win") else ".tar.gz"
        assert all(f["name"].endswith(suffix) for f in runtime["files"])
    # everything is on the ai-1 release: every option with every runtime can be downloaded
    for option in data["options"]:
        for key in data["runtimes"]:
            assert ai_models.published(data, option=option, runtime=key), (option, key)
            assert ai_models.total_size(data, option, key) > 2_000_000_000
    assert len(data["runtimes"]["win-cuda"]["files"]) == 2  # llama.cpp and its cudart


def test_placeholder_entries_are_never_downloaded(tmp_path, serve):
    """size 0 / empty sha256 means not published: no download, a clear message."""
    data = manifest()
    data["options"]["cpu"]["files"][0].update(size=0, sha256="")
    assert not ai_models.published(data, option="cpu", runtime="linux-cpu")
    assert ai_models.total_size(data, "cpu", "linux-cpu") == 0
    with pytest.raises(ValueError):
        ai_models.download("cpu", root=tmp_path, data=data, base_url=serve,
                           runtime="linux-cpu")
    assert not (tmp_path / ai_models.CHOICE_FILE).exists()


# ---------------------------------------------------------------- downloading

def test_download_checks_everything_and_installs(tmp_path, serve):
    data = manifest()
    seen = []
    root = tmp_path / "ai"
    ai_models.download("gpu", progress=lambda d, t: seen.append((d, t)), root=root,
                       data=data, base_url=serve, runtime="win-vulkan")
    for entry_ in data["options"]["gpu"]["files"]:
        path = ai_models.models_dir(root) / entry_["name"]
        assert path.read_bytes() == FILES[entry_["name"]]
    assert ai_models.installed(root, data) == {"option": "gpu", "runtime": "win-vulkan"}
    assert ai_models.server_binary(root, "win-vulkan").exists()
    assert not any(n.endswith(".zip") for n in
                   [p.name for p in ai_models.runtimes_dir(root).glob("*")])
    assert seen[-1][0] == seen[-1][1]                       # done == total at the end
    choice = json.loads(ai_models.choice_path(root).read_text(encoding="utf-8"))
    assert choice == {"option": "gpu", "runtime": "win-vulkan",
                      "files": ai_models.expected_files(data, "gpu", "win-vulkan")}


def test_download_resumes_a_partial_file(tmp_path, serve):
    data = manifest()
    root = tmp_path / "ai"
    first = data["options"]["gpu"]["files"][0]
    partial = ai_models.models_dir(root) / first["name"]
    partial.parent.mkdir(parents=True)
    partial.write_bytes(FILES[first["name"]][:1000])
    ai_models.download("gpu", root=root, data=data, base_url=serve,
                       runtime="win-cpu")
    assert (first["name"], "bytes=1000-") in Handler.requests
    assert partial.read_bytes() == FILES[first["name"]]
    assert ai_models.installed(root, data) is not None


def test_a_wrong_checksum_is_removed_and_installs_nothing(tmp_path, serve):
    data = manifest()
    FILES["gpu-00001-of-00002.gguf"] = blob(b"x", 5000)     # server lies about content
    try:
        with pytest.raises(ValueError):
            ai_models.download("gpu", root=tmp_path, data=data, base_url=serve,
                               runtime="win-cpu")
        assert not (ai_models.models_dir(tmp_path)
                    / data["options"]["gpu"]["files"][0]["name"]).exists()
        assert not ai_models.choice_path(tmp_path).exists()
        assert ai_models.installed(tmp_path, data) is None
    finally:
        FILES["gpu-00001-of-00002.gguf"] = blob(b"g", 5000)


def test_a_cancel_keeps_the_partial_for_resume(tmp_path, serve):
    data = manifest()
    with pytest.raises(InterruptedError):
        ai_models.download("gpu", cancelled=lambda: True, root=tmp_path, data=data,
                           base_url=serve, runtime="win-cpu")
    assert not ai_models.choice_path(tmp_path).exists()
    assert ai_models.installed(tmp_path, data) is None
    ai_models.download("gpu", root=tmp_path, data=data, base_url=serve,
                       runtime="win-cpu")                    # the second attempt finishes
    assert ai_models.installed(tmp_path, data) is not None


def test_a_runtime_may_not_escape_its_folder(tmp_path, serve):
    data = manifest(runtime="evil.zip")
    with pytest.raises(ValueError):
        ai_models.download("cpu", root=tmp_path, data=data, base_url=serve,
                           runtime="win-cpu")
    assert not (tmp_path.parent / "escaped.txt").exists()
    assert not ai_models.choice_path(tmp_path).exists()


def test_download_refuses_the_unknown(tmp_path, serve):
    data = manifest()
    with pytest.raises(ValueError):
        ai_models.download("nonsense", root=tmp_path, data=data, base_url=serve)
    with pytest.raises(ValueError):
        ai_models.download("gpu", root=tmp_path, data=data, base_url=serve,
                           runtime="amiga-dos")


def test_installed_needs_everything(tmp_path, serve):
    data = manifest()
    root = tmp_path / "ai"
    ai_models.download("cpu", root=root, data=data, base_url=serve, runtime="linux-cpu")
    assert ai_models.installed(root, data) == {"option": "cpu", "runtime": "linux-cpu"}
    victim = ai_models.models_dir(root) / data["options"]["cpu"]["files"][0]["name"]
    victim.write_bytes(victim.read_bytes()[:-10])           # a truncated file
    assert ai_models.installed(root, data) is None
    assert ai_models.remove(root) is True
    assert not root.exists()
    assert ai_models.remove(root) is False


def test_server_command(tmp_path, serve):
    data = manifest()
    root = tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-cuda")
    command = ai_models.server_command(root=root, data=data, port=43210)
    first = data["options"]["gpu"]["files"][0]["name"]
    assert any(str(command[i + 1]).endswith(first) for i in range(len(command))
               if command[i] == "-m")
    assert "--jinja" in command
    assert command[command.index("-c") + 1] == "4096"
    assert command[command.index("-ngl") + 1] == "99"
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "43210"
    cpu = manifest()
    ai_models.remove(root)
    ai_models.download("cpu", root=root, data=cpu, base_url=serve, runtime="win-cpu")
    command = ai_models.server_command(root=root, data=cpu)
    assert "-ngl" not in command
    with pytest.raises(ValueError):
        ai_models.server_command(root=tmp_path / "nothing", data=data)


def test_ai_dir_can_be_moved_for_the_tests(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLURA_AI_DIR", str(tmp_path))
    assert ai_models.ai_dir() == tmp_path


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_a_linux_runtime_tar_keeps_its_links_and_execute_bit(tmp_path, serve):
    data = manifest(runtime="runtime.tar.gz")
    root = tmp_path / "ai"
    ai_models.download("cpu", root=root, data=data, base_url=serve, runtime="linux-cpu")
    folder = ai_models.runtimes_dir(root) / "linux-cpu"
    server = folder / "build" / "bin" / "llama-server"
    assert server.read_bytes() == b"binary"
    lib = folder / "build" / "bin" / "libllama.so"
    assert lib.read_bytes() == b"lib"                       # a link, or a copy on Windows
    if sys.platform != "win32":
        assert os.access(server, os.X_OK)
    assert not list(ai_models.runtimes_dir(root).glob("*.tar.gz"))
    assert ai_models.installed(root, data) == {"option": "cpu", "runtime": "linux-cpu"}


def test_a_runtime_tar_may_not_escape_its_folder(tmp_path, serve):
    data = manifest(runtime="evil.tar.gz")
    with pytest.raises(ValueError):
        ai_models.download("cpu", root=tmp_path / "ai", data=data, base_url=serve,
                           runtime="linux-cpu")
    assert not (tmp_path / "ai" / "runtimes" / "escaped.txt").exists()
    assert not (tmp_path / "ai" / ai_models.CHOICE_FILE).exists()


def test_the_cuda_runtime_unpacks_both_of_its_zips(tmp_path, serve):
    data = manifest()
    data["runtimes"]["win-cuda"]["files"].append(entry("cudart.zip"))
    root = tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-cuda")
    folder = ai_models.runtimes_dir(root) / "win-cuda"
    assert (folder / "cudart64_13.dll").exists() and ai_models.server_binary(root, "win-cuda")
    assert not list(ai_models.runtimes_dir(root).glob("*.zip"))


# ------------------------------------------------------------ an update of the manifest

def test_nothing_installed_means_no_pending_update(tmp_path):
    assert ai_models.pending_update(tmp_path / "ai", manifest()) is None


def test_an_install_that_matches_the_manifest_is_up_to_date(tmp_path, serve):
    data, root = manifest(), tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-vulkan")
    assert ai_models.pending_update(root, data) is None


def test_a_new_model_in_the_manifest_is_fetched_again_and_the_old_one_goes(tmp_path, serve):
    data, root = manifest(), tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-vulkan")
    # the next version of Volura ships another gpu model: one shard instead of two
    new = manifest()
    new["options"]["gpu"]["files"] = [entry("cpu-00001-of-00001.gguf")]
    assert ai_models.installed(root, new) is None
    assert ai_models.pending_update(root, new) == {"option": "gpu", "runtime": "win-vulkan"}
    ai_models.download("gpu", root=root, data=new, base_url=serve, runtime="win-vulkan")
    assert ai_models.pending_update(root, new) is None
    assert ai_models.installed(root, new) == {"option": "gpu", "runtime": "win-vulkan"}
    left = sorted(p.name for p in ai_models.models_dir(root).iterdir())
    assert left == ["cpu-00001-of-00001.gguf"], "the shards of the old model are removed"


def test_a_new_runtime_build_is_fetched_again(tmp_path, serve):
    data, root = manifest(), tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-vulkan")
    new = manifest()
    new["runtimes"]["win-vulkan"]["files"] = [entry("runtime.zip"), entry("cudart.zip")]
    assert ai_models.pending_update(root, new) == {"option": "gpu", "runtime": "win-vulkan"}
    ai_models.download("gpu", root=root, data=new, base_url=serve, runtime="win-vulkan")
    assert ai_models.pending_update(root, new) is None
    assert ai_models.server_binary(root, "win-vulkan") is not None


def test_an_old_install_without_its_file_record_is_adopted(tmp_path, serve):
    data, root = manifest(), tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-vulkan")
    # as an older Volura or the installer wrote it: only the option and the runtime
    ai_models.choice_path(root).write_text('{"option": "gpu", "runtime": "win-vulkan"}',
                                           encoding="utf-8")
    assert ai_models.pending_update(root, data) is None
    assert ai_models.read_choice(ai_models.choice_path(root))["files"] == \
        ai_models.expected_files(data, "gpu", "win-vulkan")


def test_an_option_the_manifest_does_not_publish_is_not_fetched(tmp_path, serve):
    data, root = manifest(), tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-vulkan")
    new = manifest()
    new["options"]["gpu"]["files"] = [{"name": "next.gguf", "size": 0, "sha256": ""}]
    assert ai_models.pending_update(root, new) is None


def test_prune_keeps_the_runtime_in_use_and_removes_the_others(tmp_path, serve):
    data, root = manifest(), tmp_path / "ai"
    ai_models.download("gpu", root=root, data=data, base_url=serve, runtime="win-vulkan")
    stray = ai_models.runtimes_dir(root) / "win-cuda"
    stray.mkdir()
    (stray / "x.dll").write_text("x")
    assert ai_models.prune(root, data) == ["win-cuda"]
    assert ai_models.server_binary(root, "win-vulkan") is not None
