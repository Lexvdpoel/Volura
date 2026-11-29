"""Spools that live on a Spoolman server (`volura/spoolman.py` and Window > Spools…).

A small Spoolman on 127.0.0.1 answers what the real one answers to its REST API and remembers
every PUT it gets, so nothing of this leaves the computer. Window > Spools… loads its shelf and
the print preview hands back to it what a print took off one of its rolls. A server that is slow,
gone or refuses one of the rolls is what it must be: said in the window, never a crash.

Run with:  python -m pytest tests/test_spoolman.py
"""
import http.server
import json
import os
import socket
import sys
import threading
import time
from collections import namedtuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import spools, spoolman as sm  # noqa: E402
from volura.settings import qsettings  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: one request, as the fake server took it in
Request = namedtuple("Request", "method path body")

#: a print that never changes filament
SINGLE = """\
;FLAVOR:Marlin
;LAYER:0
G0 F6000 X10 Y10 Z0.2
;TYPE:WALL-OUTER
G1 F1200 X20 Y10 E1.0
G1 X20 Y20 E2.0
;TIME_ELAPSED:6.0
"""

#: a print that changes filament: T0 for the walls, T1 for the infill
MULTI = """\
;FLAVOR:Marlin
;LAYER:0
G0 F6000 X10 Y10 Z0.2
T0
;TYPE:WALL-OUTER
G1 F1200 X20 Y10 E1.0
G1 X20 Y20 E2.0
;LAYER:1
G0 F6000 X10 Y10 Z0.4
T1
;TYPE:INFILL
G1 F1200 X20 Y10 E3.0
G1 X20 Y20 E4.0
;TIME_ELAPSED:30.0
"""

#: what the server has on its shelf: a roll with everything filled in, an archived one and one
#: without a vendor and without what is left on it
SPOOLS = [
    {"id": 1, "initial_weight": 1000.0, "remaining_weight": 750.0, "spool_weight": 230.0,
     "filament": {"name": "PLA Galaxy Black", "material": "PLA", "color_hex": "101010",
                  "weight": 1000.0, "spool_weight": 250.0, "vendor": {"name": "Prusament"}}},
    {"id": 2, "archived": True, "remaining_weight": 500.0,
     "filament": {"name": "The old roll", "material": "PLA", "color_hex": "ff0000",
                  "vendor": {"name": "Nobody"}}},
    {"id": 3, "used_weight": 100.0,
     "filament": {"name": "Matte Pink", "material": "PETG", "weight": 750.0,
                  "spool_weight": 250.0}},
]


class Fake:
    """What a fake Spoolman is, and everything it was asked to do."""

    def __init__(self):
        self.payload = SPOOLS          # what the shelf answers with
        self.raw = None                # bytes to answer the shelf with, instead of JSON
        self.codes = {}                # a path to answer with this status instead
        self.slow = 0.0                # seconds to think before an answer comes
        self.requests = []


class Handler(http.server.BaseHTTPRequestHandler):
    """Answers what Spoolman answers to its API and keeps every request."""

    def do_GET(self):
        self._taken()

    def do_PUT(self):
        self._taken()

    def _taken(self):
        fake = self.server.fake
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        fake.requests.append(Request(self.command, self.path, body))
        if fake.slow:
            time.sleep(fake.slow)
        if self.path in fake.codes:
            return self._reply(fake.codes[self.path], b'{"detail": "Not Doing That"}')
        if self.command == "GET" and self.path == "/api/v1/spool":
            data = fake.raw if fake.raw is not None else json.dumps(fake.payload).encode()
            return self._reply(200, data)
        if self.command == "PUT" and self.path.startswith("/api/v1/spool/") \
                and self.path.endswith("/use"):
            return self._reply(200, b'{"id": 1}')
        return self._reply(404, b'{"detail": "Not Found"}')

    def _reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            self.close_connection = True

    def log_message(self, *args):
        pass


class FakeServer:
    """One fake Spoolman, on a free port of this computer."""

    def __init__(self):
        self.fake = Fake()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.fake = self.fake
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def payload(self):
        return self.fake.payload

    @payload.setter
    def payload(self, value):
        self.fake.payload = value

    @property
    def raw(self):
        return self.fake.raw

    @raw.setter
    def raw(self, value):
        self.fake.raw = value

    @property
    def slow(self) -> float:
        return self.fake.slow

    @slow.setter
    def slow(self, value):
        self.fake.slow = value

    @property
    def requests(self) -> list:
        return self.fake.requests

    @property
    def puts(self) -> list:
        """Every use the server was told about, as it came in."""
        return [one for one in self.fake.requests if one.method == "PUT"]

    def refuse(self, path, code):
        """The status this server answers that path with, instead of an answer."""
        self.fake.codes[path] = code

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def free_port() -> int:
    """A port that stands open, so asking it goes against nothing."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture()
def server():
    """A fake Spoolman on a port of this computer; it is closed after the test."""
    made = FakeServer()
    yield made
    made.stop()


@pytest.fixture(scope="module")
def win():
    """The window the dialog and the print preview below sit in.

    Every setting they read is put back where it was, so this file says nothing about what the
    next one starts with."""
    from volura.app import MainWindow
    w = MainWindow()
    w.settings.spools = []
    w.settings.spool_for_slot = []
    w.settings.spoolman_url = ""
    w.settings.printers = []
    w.settings.save()
    yield w
    w.settings.spools = []
    w.settings.spool_for_slot = []
    w.settings.spoolman_url = ""
    w.settings.printers = []
    w.settings.save()
    w.doc.dirty = False
    w.close()


def shelf(win, *records, url="", slots=()):
    """Put spools on the shelf, say which filament slot came off what and where the server is."""
    win.settings.spools = [spools.to_dict(spool) for spool in records]
    win.settings.spool_for_slot = list(slots)
    win.settings.spoolman_url = url
    win.settings.save()
    return win.settings.spools


def preview(win, tmp_path, filaments, gcode=SINGLE):
    """The print preview of a small slice, with the filaments the slice says it prints with."""
    from volura import gcode_preview as gp, print_preview as pp
    path = tmp_path / "box.gcode"
    path.write_text(gcode, encoding="utf-8")
    return pp.PrintPreviewDialog(win, str(path), gp.parse(gcode.splitlines()),
                                 (0.0, 0.0, 100.0, 100.0), "", None, filaments)


def left_of(records):
    """The grams every spool on the shelf still holds, by its id."""
    return {record["id"]: record["left_g"] for record in records}


class Answer:
    """Stands in for QMessageBox: nobody who answers the question about a spool."""

    Yes, No = 1, 0

    def __init__(self, answer=1):
        self.answer = answer
        self.asked = []

    def question(self, *args, **kwargs):
        self.asked.append(args)
        return self.answer


# ------------------------------------------------------------------ the address

def test_the_address_of_a_server_is_made_into_one_to_ask():
    assert sm.normalise_url("192.168.1.50:7912") == "http://192.168.1.50:7912"
    assert sm.normalise_url(" https://spool.home/ ") == "https://spool.home"
    assert sm.normalise_url("spool.home/api/") == "http://spool.home/api"
    assert sm.normalise_url("http://spool.home//") == "http://spool.home"
    assert sm.normalise_url("spool man.home:7912") == "http://spoolman.home:7912"
    assert sm.normalise_url("HTTP://spool.home") == "HTTP://spool.home"
    assert sm.normalise_url("http://[::1]:7912") == "http://[::1]:7912"
    assert sm.normalise_url("") == "" and sm.normalise_url("   ") == ""
    assert sm.normalise_url(None) == "", "no address says there is no server"


def test_an_address_that_is_no_address_is_refused():
    for junk in ("ftp://spool.home", "file:///C:/spools", "smb://nas/spools",
                 "http://", "//spool.home", "http://spool:999999", "http://spool:0",
                 "http://spool:notaport"):
        with pytest.raises(ValueError) as wrong:
            sm.normalise_url(junk)
        assert "Spoolman" in str(wrong.value), junk


# ------------------------------------------------------------------ what the shelf holds

def test_the_spools_of_a_server_come_over_as_spools(server):
    got = sm.fetch(server.url)
    assert [one.id for one in got] == ["spoolman:1", "spoolman:3"], \
        "an archived roll is off the shelf"
    one = got[0]
    assert one.name == "Prusament PLA Galaxy Black"
    assert (one.material, one.colour) == ("PLA", "#101010")
    assert (one.full_g, one.left_g, one.tare_g) == (1000.0, 750.0, 230.0)
    # a roll without a vendor is only what its filament is called, and what is left of it is
    # what a new one held minus what the server counted as used
    other = got[1]
    assert other.name == "Matte Pink" and other.colour == spools.DEFAULT_COLOUR
    assert (other.material, other.full_g, other.left_g, other.tare_g) == \
        ("PETG", 750.0, 650.0, 250.0)
    assert spools.from_dict(spools.to_dict(one)) == one, "a server spool survives the settings"


def test_a_server_that_leaves_everything_out_still_gives_a_spool(server):
    server.payload = [{"id": 11, "filament": {}}]
    one = sm.fetch(server.url)[0]
    assert one.name == "" and one.material == spools.OTHER
    assert (one.full_g, one.left_g, one.tare_g) == (spools.FULL_G, spools.FULL_G, spools.TARE_G)
    # the number of the roll is kept in front of it, so a print can be handed back to it
    assert spools.to_dict(one)["id"] == "spoolman:11"


def test_what_the_server_describes_badly_is_left_out_and_the_rest_comes(server):
    server.payload = [{"filament": {"name": "No number at all"}},
                      {"id": "seven", "filament": {"name": "Seven"}},
                      {"id": 0}, {"id": -3}, "junk", None,
                      {"id": 9, "initial_weight": -5, "remaining_weight": 1e12,
                       "filament": {"material": 7, "color_hex": "green"}},
                      {"id": 10, "archived": "false", "initial_weight": "a lot",
                       "used_weight": "a lot", "remaining_weight": None}]
    got = sm.fetch(server.url)
    assert [one.id for one in got] == ["spoolman:9", "spoolman:10"]
    weights = got[0]
    assert weights.full_g == spools.FULL_MIN and weights.left_g == spools.FULL_MIN
    assert weights.material == spools.OTHER and weights.colour == spools.DEFAULT_COLOUR
    nothing = got[1]
    assert (nothing.full_g, nothing.left_g) == (spools.FULL_G, spools.FULL_G), \
        "a roll that says nothing about its weights is a full one"


def test_a_roll_the_server_keeps_archived_never_comes(server):
    server.payload = [{"id": 4, "archived": "true", "filament": {"name": "Old"}},
                      {"id": 5, "archived": 1, "filament": {"name": "Older"}},
                      {"id": 6, "archived": False, "filament": {"name": "Still on it"}}]
    assert [one.name for one in sm.fetch(server.url)] == ["Still on it"]


def test_a_shelf_that_is_wrapped_in_a_payload_is_still_a_shelf(server):
    server.payload = {"payload": [SPOOLS[0]]}
    assert [one.id for one in sm.fetch(server.url)] == ["spoolman:1"]


def test_an_empty_shelf_is_an_empty_list(server):
    server.payload = []
    assert sm.fetch(server.url) == []


# ------------------------------------------------------------------ what went wrong

def test_an_answer_that_is_no_json_is_said(server):
    server.raw = b"<html><body>Spoolman</body></html>"
    with pytest.raises(sm.SpoolmanError) as wrong:
        sm.fetch(server.url)
    assert "not a list of spools" in str(wrong.value)


def test_an_answer_that_is_no_shelf_is_said(server):
    server.payload = {"detail": "Not Found"}
    with pytest.raises(sm.SpoolmanError) as wrong:
        sm.fetch(server.url)
    assert "not a list of spools" in str(wrong.value)


def test_an_error_of_the_server_is_said_with_its_number(server):
    server.refuse("/api/v1/spool", 500)
    with pytest.raises(sm.SpoolmanError) as wrong:
        sm.fetch(server.url)
    assert "500" in str(wrong.value)


def test_a_port_that_stands_open_is_said(server):
    dead = f"http://127.0.0.1:{free_port()}"
    with pytest.raises(sm.SpoolmanError) as wrong:
        sm.fetch(dead, timeout=2)
    assert "Nothing answers at" in str(wrong.value)
    assert dead in str(wrong.value)


def test_an_address_that_turns_out_to_be_no_address_is_said(server):
    with pytest.raises(sm.SpoolmanError):
        sm.fetch("http://spool:999999", timeout=2)


# ------------------------------------------------------------------ what a print took

def test_a_use_goes_to_the_roll_it_belongs_to(server):
    sm.use(server.url, "spoolman:12", 20.0)
    assert len(server.puts) == 1
    put = server.puts[0]
    assert (put.method, put.path) == ("PUT", "/api/v1/spool/12/use")
    assert json.loads(put.body) == {"use_weight": 20.0}
    sm.use(server.url, "spoolman:3", 5)
    assert json.loads(server.puts[-1].body) == {"use_weight": 5.0}


def test_a_use_of_nothing_or_of_someone_elses_spool_asks_nothing(server):
    for spool_id, grams in (("pla1", 20.0), ("", 20.0), (None, 20.0), ("spoolman:", 20.0),
                            ("spoolman:seven", 20.0), ("spoolman:0", 20.0),
                            ("spoolman:1", 0.0), ("spoolman:1", -5.0),
                            ("spoolman:1", "a spool of grams"), ("spoolman:1", None)):
        sm.use(server.url, spool_id, grams)
    assert server.requests == [], f"{server.requests}"


def test_a_use_the_server_refuses_is_said(server):
    server.refuse("/api/v1/spool/7/use", 500)
    with pytest.raises(sm.SpoolmanError) as wrong:
        sm.use(server.url, "spoolman:7", 5.0)
    assert "500" in str(wrong.value)
    assert server.puts, "the roll was not even asked"


def test_a_spool_says_whether_it_stands_on_a_server():
    assert sm.is_spoolman("spoolman:1") and not sm.is_spoolman("pla1")
    assert not sm.is_spoolman("") and not sm.is_spoolman(None)
    assert sm.spool_number("spoolman:12") == 12
    assert sm.spool_number("spoolman:x") is None and sm.spool_number("pla1") is None


# ------------------------------------------------------------------ in the settings

def test_the_address_of_the_server_comes_back_out_of_the_settings(win):
    from volura.app import Settings
    win.settings.spoolman_url = "http://127.0.0.1:7912"
    win.settings.save()
    assert Settings().spoolman_url == "http://127.0.0.1:7912"
    qsettings().setValue("spoolman_url", ["junk", "list"])
    qsettings().sync()
    assert "junk" in Settings().spoolman_url, "what stands there is kept as one text"
    qsettings().remove("spoolman_url")
    qsettings().sync()
    assert Settings().spoolman_url == "", "no server is the normal case"
    win.settings.spoolman_url = ""
    win.settings.save()


# ------------------------------------------------------------------ Window > Spools…

def test_the_dialog_loads_the_server_beside_your_own_spools(win, server):
    from volura import spools_dialog as sd
    own = spools.Spool("pla1", "My own roll", "PLA", "#ff0000", 1000.0, 400.0)
    shelf(win, own, url=server.url, slots=["spoolman:1"])
    dlg = sd.SpoolsDialog(win)
    try:
        assert dlg.spm_url.text() == server.url, "the server of the settings stands in the field"
        dlg.b_load.click()
        job = dlg._job
        assert job is not None and job.wait(20000), "asking the server never came to an end"
        assert win.settings.spoolman_url == server.url
        assert [one["id"] for one in win.settings.spools] == ["pla1", "spoolman:1",
                                                              "spoolman:3"]
        assert dlg.table.rowCount() == 3
        assert dlg.table.item(0, 1).text() == "My own roll"
        assert dlg.table.item(1, 1).text() == "Prusament PLA Galaxy Black (Spoolman)"
        assert dlg.table.item(1, 3).text() == "750 g of 1000 g left (75 %)"
        assert dlg.spm_answer.text() == "2 spools loaded from Spoolman."
        # the roll of the server is read-only here, your own keeps its buttons
        dlg.table.selectRow(1)
        for button in (dlg.b_edit, dlg.b_left, dlg.b_remove):
            assert not button.isEnabled(), button.text()
            assert button.toolTip() == "Edit this spool in Spoolman"
        dlg.table.selectRow(0)
        for button in (dlg.b_edit, dlg.b_left, dlg.b_remove):
            assert button.isEnabled(), button.text()
            assert button.toolTip() != "Edit this spool in Spoolman"
        # a slot that points at a roll of the server that is still there still has it
        kept = spools.find(win.settings.spools, win.settings.spool_for_slot[0])
        assert kept is not None and kept.id == "spoolman:1"
        # asking again replaces what the server gave, not what you keep yourself
        server.payload = [SPOOLS[2]]
        dlg.b_load.click()
        job = dlg._job
        assert job is not None and job.wait(20000)
        assert [one["id"] for one in win.settings.spools] == ["pla1", "spoolman:3"]
        assert dlg.table.rowCount() == 2
        # and a roll that went off the server is off the list too
        server.payload = []
        dlg.b_load.click()
        job = dlg._job
        assert job is not None and job.wait(20000)
        assert [one["id"] for one in win.settings.spools] == ["pla1"]
        assert dlg.spm_answer.text() == "0 spools loaded from Spoolman."
    finally:
        dlg.close()


def test_the_buttons_of_the_dialog_leave_a_server_spool_alone(win, server, monkeypatch):
    from volura import spools_dialog as sd
    shelf(win, url=server.url)
    dlg = sd.SpoolsDialog(win)
    try:
        dlg.b_load.click()
        job = dlg._job
        assert job is not None and job.wait(20000)
        before = [dict(one) for one in win.settings.spools]
        monkeypatch.setattr(sd, "QMessageBox", box := Answer(Answer.Yes))
        dlg.table.selectRow(0)
        dlg._edit_spool()
        dlg._remove_spool()
        dlg._set_left()
        assert box.asked == [], "the spool was asked about while it belongs to the server"
        assert win.settings.spools == before
        # your own spool still goes off the shelf after asking
        own = spools.Spool("pla1", "My own roll", "PLA", "#ff0000", 1000.0, 400.0)
        win.settings.spools = before + [spools.to_dict(own)]
        win.settings.save()
        dlg.spools = spools.records(win.settings.spools)
        dlg._reload(2)
        dlg._remove_spool()
        assert box.asked, "your own spool went off the shelf without asking"
        assert [one["id"] for one in win.settings.spools] == ["spoolman:1", "spoolman:3"]
    finally:
        dlg.close()


def test_a_server_that_cannot_be_reached_is_said_in_the_dialog(win, monkeypatch):
    """Loading is asked off the GUI thread and what it cannot hear stands under the field."""
    from volura import spools_dialog as sd
    own = spools.Spool("pla1", "My own roll", "PLA", "#ff0000", 1000.0, 400.0)
    dead = f"http://127.0.0.1:{free_port()}"
    shelf(win, own, url=dead)
    dlg = sd.SpoolsDialog(win)
    try:
        assert dlg.b_load.isEnabled()
        dlg.b_load.click()
        job = dlg._job
        assert job is not None and job.wait(20000), "asking a dead server never came to an end"
        assert "Nothing answers at" in dlg.spm_answer.text()
        assert dlg.b_load.isEnabled(), "there is nothing to load until the address is right"
        assert [one["id"] for one in win.settings.spools] == ["pla1"], "the own shelf stands"
        # an address that is no address is said before anything is asked
        dlg.spm_url.setText("ftp://spool.home")
        dlg.b_load.click()
        assert "Spoolman" in dlg.spm_answer.text() and dlg._job is None
        # and nothing at all is typed: say so, do not ask
        dlg.spm_url.setText("   ")
        dlg.b_load.click()
        assert dlg.spm_answer.text() == "Fill in the address of the Spoolman server first."
    finally:
        dlg.close()


def test_a_dialog_closed_while_the_server_thinks_writes_nothing(win, server, monkeypatch):
    """A slow server answers to a dialog that is often gone already; an error in a Qt callback
    only reaches sys.excepthook, so that is where this looks."""
    import traceback
    from PySide6.QtCore import QCoreApplication, QEvent
    from volura import spools_dialog as sd
    own = spools.Spool("pla1", "My own roll", "PLA", "#ff0000", 1000.0, 400.0)
    shelf(win, own, url=server.url)
    errors = []
    monkeypatch.setattr(sys, "excepthook",
                        lambda *exc: errors.append("".join(traceback.format_exception(*exc))))
    server.slow = 0.6
    dlg = sd.SpoolsDialog(win)
    dlg.b_load.click()
    job = dlg._job
    dlg.hide()
    dlg.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert job is not None and job.wait(20000), "a slow server never came to an end"
    assert errors == [], "\n".join(errors)
    assert [one["id"] for one in win.settings.spools] == ["pla1"], \
        "a dialog that is gone puts no spools on the shelf"


# ------------------------------------------------------------------ in the print preview

def test_a_print_hands_what_it_took_back_to_the_server(win, server, tmp_path):
    own = spools.Spool("spoolman:1", "Prusament PLA Galaxy Black", "PLA", "#101010",
                       1000.0, 900.0)
    shelf(win, own, url=server.url, slots=["spoolman:1"])
    dlg = preview(win, tmp_path, [("T0 PLA black", "#101010", 1000.0, 20.0)])
    try:
        assert dlg.spool_combos[0].currentData() == "spoolman:1"
        dlg._mark_printed()
        job = dlg._spoolman_job
        assert job is not None and job.wait(20000), "telling the server never came to an end"
        assert left_of(win.settings.spools) == {"spoolman:1": 880.0}
        assert dlg.taken_note.text() == "Taken from the spools"
        assert len(server.puts) == 1
        assert (server.puts[0].method, server.puts[0].path) == ("PUT", "/api/v1/spool/1/use")
        assert json.loads(server.puts[0].body) == {"use_weight": 20.0}
    finally:
        dlg.close()


def test_a_server_that_does_not_answer_still_loses_the_grams_here(win, tmp_path):
    """The print really ran, so the grams go off the shelf either way; the status bar says the
    server was not told."""
    own = spools.Spool("spoolman:1", "Prusament PLA Galaxy Black", "PLA", "#101010",
                       1000.0, 900.0)
    dead = f"http://127.0.0.1:{free_port()}"
    shelf(win, own, url=dead, slots=["spoolman:1"])
    dlg = preview(win, tmp_path, [("T0 PLA black", "#101010", 1000.0, 20.0)])
    try:
        dlg._mark_printed()
        job = dlg._spoolman_job
        assert job is not None and job.wait(20000), "a dead server never came to an end"
        assert left_of(win.settings.spools) == {"spoolman:1": 880.0}
        assert win.hint.text().startswith("Spoolman was not updated")
    finally:
        dlg.close()


def test_a_shelf_of_your_own_spools_never_asks_the_server(win, server, tmp_path):
    own = spools.Spool("pla1", "My own roll", "PLA", "#ff0000", 1000.0, 900.0)
    shelf(win, own, url=server.url, slots=["pla1"])
    dlg = preview(win, tmp_path, [("T0 PLA black", "#ff0000", 1000.0, 20.0)])
    try:
        dlg._mark_printed()
        assert left_of(win.settings.spools) == {"pla1": 880.0}
        assert dlg._spoolman_job is None and server.requests == []
    finally:
        dlg.close()


def test_a_server_spool_without_a_server_takes_nothing_from_it(win, server, tmp_path):
    """The grams are off the shelf here; without an address there is nobody to tell."""
    own = spools.Spool("spoolman:1", "Prusament PLA Galaxy Black", "PLA", "#101010",
                       1000.0, 900.0)
    shelf(win, own, url="", slots=["spoolman:1"])
    dlg = preview(win, tmp_path, [("T0 PLA black", "#101010", 1000.0, 20.0)])
    try:
        dlg._mark_printed()
        assert left_of(win.settings.spools) == {"spoolman:1": 880.0}
        assert dlg._spoolman_job is None and server.requests == []
    finally:
        dlg.close()


def test_a_print_off_two_rolls_tells_the_server_about_every_one(win, server, tmp_path):
    """A roll the server refuses may not keep the other roll from being told about."""
    black = spools.Spool("spoolman:1", "Prusament PLA Galaxy Black", "PLA", "#101010",
                         1000.0, 900.0)
    pink = spools.Spool("spoolman:3", "Matte Pink", "PETG", "#ff8fbf", 750.0, 700.0)
    shelf(win, black, pink, url=server.url, slots=["spoolman:1", "spoolman:3"])
    server.refuse("/api/v1/spool/1/use", 500)     # the first roll the print came off
    dlg = preview(win, tmp_path, [("T0 PLA black", "#101010", 1000.0, 20.0),
                                  ("T1 PETG pink", "#ff8fbf", 1000.0, 30.0)], MULTI)
    try:
        dlg._mark_printed()
        job = dlg._spoolman_job
        assert job is not None and job.wait(20000), "telling the server never came to an end"
        assert left_of(win.settings.spools) == {"spoolman:1": 880.0, "spoolman:3": 670.0}, \
            "the grams are off the shelf whatever the server answers"
        assert [put.path for put in server.puts] == ["/api/v1/spool/1/use",
                                                    "/api/v1/spool/3/use"], \
            "the roll that refused kept the other one from being told"
        assert win.hint.text().startswith("Spoolman was not updated"), "one roll was refused"
    finally:
        dlg.close()
