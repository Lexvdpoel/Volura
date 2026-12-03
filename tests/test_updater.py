"""Checking for updates and installing the new version itself, tested without a network."""
import hashlib
import io
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import __version__, updater  # noqa: E402

PAYLOAD = b"MZ" + b"\0" * 5000


def release_json(tag="v9.0.0", **extra):
    data = {"tag_name": tag, "html_url": "https://github.com/Lexvdpoel/Volura/releases/tag/" + tag,
            "body": "New: all sorts", "draft": False, "prerelease": False,
            "assets": [{"name": "Volura-windows-x86_64.zip", "browser_download_url": "https://x/zip",
                        "size": 10},
                       {"name": updater.SETUP_ASSET, "browser_download_url": "https://x/setup",
                        "size": len(PAYLOAD),
                        "digest": "sha256:" + hashlib.sha256(PAYLOAD).hexdigest()}]}
    data.update(extra)
    return data


class FakeResponse(io.BytesIO):
    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_compare_versions():
    assert updater.parse_version("v1.2") == (1, 2, 0)
    assert updater.parse_version("0.10.1-beta") == (0, 10, 1)
    assert updater.parse_version("nonsense") == ()
    assert updater.is_newer("v0.10.0", "0.9.9")
    assert not updater.is_newer("v0.1.0", "0.1.0")
    assert not updater.is_newer("", "0.1.0")


def test_release_from_the_api(monkeypatch):
    monkeypatch.setattr(updater.urllib.request, "urlopen",
                        lambda req, timeout=None, context=None: FakeResponse(json.dumps(release_json()).encode()))
    rel = updater.latest_release()
    assert rel.version == "9.0.0" and rel.setup_url == "https://x/setup"
    assert rel.setup_sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert updater.release_from_json(release_json(prerelease=True)) is None


@pytest.fixture(autouse=True)
def own_temp(tmp_path, monkeypatch):
    """Downloads go to the temporary folder of the test, never to the one of the system."""
    monkeypatch.setattr(updater.tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_download_checks_size_and_checksum(monkeypatch):
    rel = updater.release_from_json(release_json())
    monkeypatch.setattr(updater.urllib.request, "urlopen",
                        lambda req, timeout=None, context=None: FakeResponse(PAYLOAD))
    seen = []
    path = updater.download(rel, lambda d, t: seen.append((d, t)))
    assert path.read_bytes() == PAYLOAD and seen[-1] == (len(PAYLOAD), len(PAYLOAD))
    bad = PAYLOAD[:-1] + b"X"
    monkeypatch.setattr(updater.urllib.request, "urlopen",
                        lambda req, timeout=None, context=None: FakeResponse(bad))
    with pytest.raises(ValueError):
        updater.download(rel)
    with pytest.raises(InterruptedError):
        updater.download(rel, cancelled=lambda: True)


def test_a_failed_download_leaves_no_folder_and_old_ones_are_cleared(monkeypatch, own_temp):
    rel = updater.release_from_json(release_json())
    monkeypatch.setattr(updater.urllib.request, "urlopen",
                        lambda req, timeout=None, context=None: FakeResponse(PAYLOAD[:-1]))
    with pytest.raises(ValueError):
        updater.download(rel)
    with pytest.raises(InterruptedError):
        updater.download(rel, cancelled=lambda: True)
    assert not list(own_temp.glob(updater.FOLDER_PREFIX + "*"))
    old, young = own_temp / (updater.FOLDER_PREFIX + "old"), own_temp / (updater.FOLDER_PREFIX + "new")
    for folder in (old, young):
        folder.mkdir()
        (folder / "Volura-setup.exe").write_bytes(b"MZ")
    stamp = old.stat().st_mtime - updater.STALE_AFTER - 60.0
    os.utime(old, (stamp, stamp))
    (own_temp / "something-else").mkdir()
    assert updater.tidy() == 1
    assert not old.exists() and young.exists() and (own_temp / "something-else").exists()


def test_only_an_installed_version_updates_itself(tmp_path, monkeypatch):
    exe = tmp_path / "Volura.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    assert not updater.can_self_install(exe)            # from a zip: no uninstaller
    (tmp_path / "unins000.exe").write_bytes(b"")
    assert updater.can_self_install(exe)


def test_no_update_check_in_tests_or_from_source():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication(sys.argv[:1])
    from volura.app import MainWindow
    w = MainWindow()
    try:
        assert w.check_for_updates_on_startup() is None
        assert "Check for Updates…" in [a.text().replace("&", "") for a in w.actions()]
    finally:
        w.doc.dirty = False
        w.close()


def test_notice_for_a_newer_version(monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication(sys.argv[:1])
    from volura import app as vapp
    w = vapp.MainWindow()
    offered = []
    monkeypatch.setattr(w, "offer_update", lambda rel: offered.append(rel.version))
    try:
        rel = updater.release_from_json(release_json())
        w.on_update_result(rel, None, automatic=True)
        assert offered == ["9.0.0"]
        same = updater.release_from_json(release_json(tag="v" + __version__))
        w.on_update_result(same, None, automatic=True)
        assert offered == ["9.0.0"]                     # no notice for the same version
    finally:
        w.doc.dirty = False
        w.close()


def test_certificate_problem_tries_the_next_check(monkeypatch):
    """Windows without GitHub's root certificate: fall back to the next way of checking."""
    import ssl
    import urllib.error
    tried = []

    def urlopen(req, timeout=None, context=None):
        tried.append(context)
        if len(tried) == 1:
            raise urllib.error.URLError(ssl.SSLCertVerificationError(
                1, "certificate verify failed: unable to get issuer certificate"))
        return FakeResponse(json.dumps(release_json()).encode())

    monkeypatch.setattr(updater.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(updater, "ssl_contexts", lambda: ["system", "certifi", "default"])
    assert updater.latest_release().version == "9.0.0"
    assert tried == ["system", "certifi"]


def test_other_network_errors_are_not_retried(monkeypatch):
    import urllib.error
    tried = []

    def urlopen(req, timeout=None, context=None):
        tried.append(context)
        raise urllib.error.URLError(OSError("no network"))

    monkeypatch.setattr(updater.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(updater, "ssl_contexts", lambda: ["system", "certifi"])
    with pytest.raises(urllib.error.URLError):
        updater.latest_release()
    assert tried == ["system"]


def test_github_is_checked_by_the_system_first():
    pytest.importorskip("truststore")
    assert type(updater.ssl_contexts()[0]).__module__.startswith("truststore")
