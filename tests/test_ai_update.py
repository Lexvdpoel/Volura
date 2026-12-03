"""The updater and the AI assistant: the update window offers to add the AI when it is not
installed, and the new version fetches it - or brings an installed one up to date with the
models of its manifest - in the background."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from test_ai_models import entry, manifest, serve  # noqa: E402,F401

from volura import ai_models  # noqa: E402


@pytest.fixture()
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLURA_AI_DIR", str(tmp_path / "ai"))
    QApplication.instance() or QApplication(sys.argv[:1])
    from volura import app as vapp
    w = vapp.MainWindow()
    vapp.qsettings().remove(vapp.AI_AFTER_UPDATE_KEY)
    yield w
    vapp.qsettings().remove(vapp.AI_AFTER_UPDATE_KEY)
    w.doc.dirty = False
    w.close()


def _wait(job, seconds=30.0):
    end = time.time() + seconds
    while not job.done and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    for _ in range(20):
        QApplication.processEvents()
    assert job.done, "the AI download did not finish"


def _with_manifest(monkeypatch, data, base):
    data = dict(data, base_url=base)
    monkeypatch.setattr(ai_models, "load_manifest", lambda path=None: data)
    monkeypatch.setattr(ai_models, "default_runtime", lambda option, *a, **k: "win-vulkan")
    return data


def test_the_update_window_offers_the_ai_only_when_it_is_not_installed(win, monkeypatch,
                                                                     serve):  # noqa: F811
    data = _with_manifest(monkeypatch, manifest(), serve)
    monkeypatch.setattr(ai_models, "detect", lambda *a, **k: {})
    monkeypatch.setattr(ai_models, "recommend", lambda hw, system=None: {
        "option": "gpu", "runtime": "win-vulkan", "reason": "a test card"})
    offer = win.ai_update_offer()
    assert offer["option"] == "gpu" and offer["label"] == "Gpu Test (GPU)"
    assert offer["size"] and offer["reason"] == "a test card"
    ai_models.download("gpu", data=data, runtime="win-vulkan")
    assert win.ai_update_offer() is None, "installed: nothing to offer"


def test_no_offer_for_a_computer_that_cannot_run_it(win, monkeypatch, serve):  # noqa: F811
    _with_manifest(monkeypatch, manifest(), serve)
    monkeypatch.setattr(ai_models, "detect", lambda *a, **k: {})
    monkeypatch.setattr(ai_models, "recommend", lambda hw, system=None: None)
    assert win.ai_update_offer() is None


def test_the_ai_asked_for_with_the_update_is_installed_by_the_new_version(win, monkeypatch,
                                                                         serve):  # noqa: F811
    from volura import app as vapp
    _with_manifest(monkeypatch, manifest(), serve)
    vapp.qsettings().setValue(vapp.AI_AFTER_UPDATE_KEY, "cpu")
    _wait(win.update_ai_models())
    assert ai_models.installed() == {"option": "cpu", "runtime": "win-vulkan"}
    assert not vapp.qsettings().value(vapp.AI_AFTER_UPDATE_KEY, ""), "asked once, done once"
    assert "installed" in win.hint.text()


def test_an_installed_ai_follows_a_new_model_by_itself(win, monkeypatch, serve):  # noqa: F811
    data = _with_manifest(monkeypatch, manifest(), serve)
    ai_models.download("gpu", data=data, runtime="win-vulkan")
    new = manifest()
    new["options"]["gpu"]["files"] = [entry("cpu-00001-of-00001.gguf")]
    _with_manifest(monkeypatch, new, serve)
    assert ai_models.pending_update() is not None
    _wait(win.update_ai_models())
    assert ai_models.pending_update() is None
    assert "updated" in win.hint.text()
    assert sorted(p.name for p in ai_models.models_dir().iterdir()) == \
        ["cpu-00001-of-00001.gguf"]


def test_nothing_installed_and_nothing_asked_downloads_nothing(win, monkeypatch,
                                                               serve):  # noqa: F811
    _with_manifest(monkeypatch, manifest(), serve)
    _wait(win.update_ai_models())
    assert ai_models.read_choice(ai_models.choice_path()) is None


def test_the_startup_hook_stays_away_from_tests(win, monkeypatch):
    called = []
    monkeypatch.setattr(win, "update_ai_models", lambda root=None: called.append(1))
    win.update_ai_on_startup()
    assert called == [], "offscreen and not frozen: no download at startup"
