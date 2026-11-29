"""Filament spools that live on a Spoolman server instead of on Volura's own shelf.

No Qt in this file: Window > Spools… (volura.spools_dialog) asks `fetch` what a server has on
its shelf and the print preview (volura.print_preview) tells `use` what a print took off one of
those spools. Spoolman (https://github.com/Donkie/Spoolman) is a small program on your own
network that keeps a library of filaments and a spool for every roll you bought, counts what is
left on each of them and is often kept up to date by a slicer.

A spool of such a server is a `spools.Spool` like every other one, only with an id that says
where it came from ("spoolman:12", see `PREFIX`), so the print preview points a filament at it
and says what it still holds. What that spool is, what it holds and what is left of it belong to
the server: Volura reads them and hands back what it used, but edits nothing itself (see
`is_spoolman`).

What does not answer, answers with an error or answers junk is said as a `SpoolmanError`, in
words the user can do something with. A spool the server describes badly is never an error: one
odd roll does not empty the shelf.

`urllib` is imported where it is used, as with the printer link and the updater: starting Volura
may not wait on it (tests/test_startup_imports.py).
"""
from __future__ import annotations

import json
import math
import re

from . import __version__
from . import spools
from .i18n import tr

#: the front of the id of every spool that stands on a Spoolman server
PREFIX = "spoolman:"
#: where the REST API of Spoolman begins
API = "/api/v1"
#: what Volura is called towards the server, so its log says who came asking
AGENT = f"Volura/{__version__}"

_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)://")
_HOST = re.compile(r"[\w.\-:]+")


class SpoolmanError(Exception):
    """What went wrong speaking to a Spoolman server, in words for the user."""


# ------------------------------------------------------------------ which spool is whose


def is_spoolman(spool_id) -> bool:
    """Whether a spool of that id came from a Spoolman server instead of Volura's own shelf."""
    return str(spool_id or "").startswith(PREFIX)


def spool_number(spool_id):
    """The number a Spoolman spool has on its server; None for a spool of the own shelf and for
    an id that names no number."""
    text = str(spool_id or "")
    if not text.startswith(PREFIX):
        return None
    try:
        number = int(text[len(PREFIX):])
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


# ------------------------------------------------------------------ the address


def normalise_url(text) -> str:
    """The address of a Spoolman server as it is asked: with a scheme and without a last slash.

    "192.168.1.50:7912" becomes "http://192.168.1.50:7912" and "https://spool.home/" is
    "https://spool.home"; a name before a colon is not yet a scheme, and spaces between the
    letters are a typing mistake that is quietly taken out. Everything that is not http or
    https - a machine that is not named and a port that is no port - is refused: a shelf of
    filament is nothing to hand to just any program."""
    import urllib.parse
    text = "".join(str(text or "").split())
    if not text:
        return ""
    if not _SCHEME.match(text):
        text = "http://" + text
    where = urllib.parse.urlsplit(text)
    try:
        host, port = where.hostname or "", where.port
        ok = where.scheme in ("http", "https") and _HOST.fullmatch(host) \
            and (port is None or port > 0)
    except ValueError:                            # a port that is no number or too large
        ok = False
    if not ok:
        raise ValueError(tr("{text} is not the address of a Spoolman server. Type for example "
                            "192.168.1.50:7912 or spoolman.home.").format(text=text))
    return text.rstrip("/")


def _api(base_url, path) -> str:
    """The whole address to ask of a server; a `SpoolmanError` when what was filled in is no
    address at all, so everything that is wrong about a server is said the same way."""
    try:
        return normalise_url(base_url) + API + path
    except ValueError as exc:
        raise SpoolmanError(str(exc)) from exc


# ------------------------------------------------------------------ what went wrong


def _request(method, url, body=None, timeout=5) -> str:
    """One request to a Spoolman server, as the text it answered.

    `body` is what is sent along as JSON, for the requests that tell the server something.
    Nothing answers, answers with an error status or answers in a way nothing is: all of that
    becomes a `SpoolmanError`, so a caller never sees a half-open connection."""
    import urllib.error
    import urllib.request
    head = {"User-Agent": AGENT, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        head["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=head)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise SpoolmanError(tr("{url} answered error {code}.").format(url=url,
                                                                      code=exc.code)) from exc
    except OSError as exc:                # refused, timed out, no such address
        raise SpoolmanError(tr("Nothing answers at {url}. Is Spoolman running, and is the "
                               "address right?").format(url=url)) from exc
    except ValueError as exc:             # an address that turns out to be no address
        raise SpoolmanError(tr("{url} is not the address of a Spoolman server.").format(
            url=url)) from exc
    except Exception as exc:              # an answer that is no answer at all
        raise SpoolmanError(tr("{url} does not answer as Spoolman does.").format(
            url=url)) from exc


def _answer(text, url):
    """What a server answered, as the JSON it holds; junk is said, because a shelf that cannot
    be read is something else than a shelf that is empty."""
    try:
        return json.loads(text)
    except (TypeError, ValueError) as exc:
        raise SpoolmanError(tr("{url} answered something that is not a list of "
                               "spools.").format(url=url)) from exc


def _spool_list(value, url) -> list:
    """The spools of an answer: the list itself, or the one a server wraps in {"payload": […]}.

    Anything else is not a list of spools and is said as such, so a web page or a login that
    stands where Spoolman should stand does not look like an empty shelf."""
    for _round in range(2):                   # a wrapper around a wrapper is still one shelf
        if isinstance(value, list):
            return value
        if not isinstance(value, dict):
            break
        value = value.get("payload", value.get("get_spools"))
    raise SpoolmanError(tr("{url} answered something that is not a list of "
                           "spools.").format(url=url))


# ------------------------------------------------------------------ one spool of an answer


def _object(value) -> dict:
    """A piece of an answer that holds fields of its own: nothing when the server left it out."""
    return value if isinstance(value, dict) else {}


def _text(value) -> str:
    """A word of an answer as the text it is; "" when the server put something else there."""
    return str(value).strip() if isinstance(value, str) else ""


def _weight(source, key):
    """One weight of an answer, as the server gave it; None when it gave nothing to go on."""
    try:
        got = float(source.get(key))
    except (TypeError, ValueError):
        return None
    return got if math.isfinite(got) else None


def _number(value):
    """The number a spool has on the server; None when the answer names none, which is a spool
    Volura cannot point at or ask anything about."""
    try:
        got = int(value)
    except (TypeError, ValueError):
        return None
    return got if got > 0 else None


def _colour(value) -> str:
    """The colour a server names, with the "#" before it that Volura writes; a spool that names
    no colour - or names one that is no colour - takes the one of the spool list."""
    return "#" + _text(value).lstrip("#")


def _name(spool, filament) -> str:
    """What a Spoolman spool is called: the name of its filament, with its vendor before it.
    A vendor that is not named, and a filament without a name, are left out; nothing is invented
    for a spool that has neither."""
    vendor = _object(filament.get("vendor"))
    parts = (_text(vendor.get("name")), _text(filament.get("name")))
    return " ".join(part for part in parts if part)


def _archived(spool) -> bool:
    """Whether a server keeps a spool out of the shelf; one that does not say is on it."""
    return str(spool.get("archived", "")).strip().lower() in ("true", "1", "yes", "on")


def _to_spool(value):
    """One spool of an answer as a spool of Volura; None for an answer that is no spool, for
    one without a number and for a roll that is archived.

    The weights are what the server says of this roll: a new one held `initial_weight` or,
    without that, what its filament says a full spool holds; what is left is `remaining_weight`
    or, without that, what a new one held minus what the server counted as used. Everything else
    the spool keeps from what the server left out. All of it goes through the same bounds a spool
    of the own shelf goes through (volura.spools), so a server that says a spool holds -5 g does
    not make a spool of nothing."""
    spool = _object(value)
    number = _number(spool.get("id"))
    if number is None or _archived(spool):
        return None
    filament = _object(spool.get("filament"))
    full = _weight(spool, "initial_weight")
    if full is None:
        full = _weight(filament, "weight")
    left = _weight(spool, "remaining_weight")
    if left is None:
        basis = spools.FULL_G if full is None else full
        left = basis - spools._weight(spool.get("used_weight"), 0.0)
    tare = _weight(spool, "spool_weight")
    if tare is None:
        tare = _weight(filament, "spool_weight")
    return spools.Spool(id=f"{PREFIX}{number}", name=_name(spool, filament),
                        material=_text(filament.get("material")),
                        colour=_colour(filament.get("color_hex")),
                        full_g=full, left_g=left, tare_g=tare)


# ------------------------------------------------------------------ what the server has


def fetch(base_url, timeout=5) -> list:
    """The spools of a Spoolman server, as spools of Volura.

    `GET {base}/api/v1/spool`, and every spool of that answer becomes a `spools.Spool` whose id
    says where it came from. An archived roll is no longer on the shelf and is left out, and so
    is a roll the server describes in a way nothing is made of: one odd spool does not empty the
    shelf. Nothing to report is an empty list; nothing answering, an error status and an answer
    that is no answer are all a `SpoolmanError`.
    """
    url = _api(base_url, "/spool")
    found = _spool_list(_answer(_request("GET", url, timeout=timeout), url), url)
    made = []
    for value in found:
        spool = _to_spool(value)
        if spool is not None:
            made.append(spool)
    return made


def use(base_url, spool_id, grams, timeout=5):
    """Tell a Spoolman server that `grams` came off one of its spools.

    `PUT {base}/api/v1/spool/<n>/use` with {"use_weight": grams}, which is how Spoolman counts a
    use of its own. Nothing is asked for a spool of Volura's own shelf, nor for grams that are
    no grams or are nothing at all. What the server cannot hear is a `SpoolmanError`: the print
    preview says that in the status bar and takes the grams off here anyway."""
    number = spool_number(spool_id)
    used = spools._weight(grams, 0.0)
    if number is None or used <= 0.0:
        return
    _request("PUT", _api(base_url, f"/spool/{number}/use"), {"use_weight": used}, timeout)
