"""QR codes: the code itself, the tag it is printed on, and the code that goes on a face.

`qr.encode` writes `text` the way the standard does: the shortest of the three ways of writing it
(numeric, alphanumeric, byte), the smallest version of the twenty-five that takes it, Reed-Solomon
error correction over GF(256) in the level that was asked for, the finder squares, the timing lines,
the alignment patterns, the fifteen format bits and, from version 7, the eighteen version bits, and
out of the eight masks the one that is nicest to read. `qr.qr_tag` puts such a code on a plate:
raised in its own part so it prints in a second colour, or engraved as a pocket in the plate, with
the quiet zone of light modules round it, a hole to hang the tag up and a caption in letters under
it. `face_text` knows the code as a third thing to put on a face, where the width is the width of
the whole code and the fit is checked with that same quiet zone.

These tests weigh the code against what the standard says - the example codewords of the standard
are the first thing they check - and against a camera: a code that no decoder reads is not a code.
The tag is weighed in cubic millimetres: the code of a raised tag is the number of dark modules
times the area of a module times the relief, an engraved one takes exactly that away from the
plate, and the input that cannot be printed is refused. The place in the interface is checked too:
the tag in Parts under Home and Desk, two groups in two colours in one undo step, and the dialog
that says which version its fields make and remembers what was typed.

Run with:  python -m pytest tests/test_qr.py
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QPlainTextEdit  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import enclosure, face_text, fonts, label_plate, ops, qr  # noqa: E402
from volura.face_text import Spec  # noqa: E402
from volura.part_dialogs import FaceTextDialog, QRCodeTagDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the example of the standard: eight digits, version 1, level M
ISO = "01234567"
ISO_DATA = ["10", "20", "0C", "56", "61", "80", "EC", "11", "EC", "11", "EC", "11", "EC", "11",
            "EC", "11"]
ISO_ECC = ["A5", "24", "D4", "C1", "ED", "36", "C7", "87", "2C", "55"]
#: the fields a tag is built with in these tests: five digits are a version 1 code of 21 modules
MODULE, T, R, Q, RAD = 1.6, 2.0, 0.8, 4, 2.0
TAG = dict(text="12345", ecc="M", module=MODULE, thickness=T, relief=R, mode="raised", quiet=Q,
           radius=RAD, hole=0.0, caption="")
#: the code of TAG["text"] is 21 modules of 1.6 mm wide, so 33.6 mm on a side
SIDE = qr.encode(TAG["text"], "M").shape[0] * MODULE
WHITE, BLACK = "#f2f2f2", "#111111"


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def pump_until(predicate, timeout_ms=20000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def tag(**kw):
    """The parts of one tag, as `qr.qr_tag` hands them back."""
    return qr.qr_tag(**dict(TAG, **kw))


def parts(**kw):
    return {name: m for name, m in tag(**kw)}


def picture(matrix, pixels=6, quiet=qr.QUIET_DEFAULT):
    """The code as a black and white picture, `pixels` pixels to a module and a quiet zone round
       it - what a camera is pointed at."""
    pad = qr.quiet_zone(matrix, quiet)
    grid = np.where(pad, 0, 255).astype(np.uint8)
    return np.repeat(np.repeat(grid, pixels, axis=0), pixels, axis=1)


def decode(matrix):
    """What a camera makes of `matrix`, with the detector OpenCV has."""
    cv2 = pytest.importorskip("cv2")
    maker = getattr(cv2, "QRCodeDetectorAruco", None) or getattr(cv2, "QRCodeDetector")
    try:
        detector = maker()
    except TypeError:                    # some builds only hand one out through create()
        detector = maker.create()
    text, _points, _straight = detector.detectAndDecode(picture(matrix))
    return str(text)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that starts at the values these tests read, whatever another test left behind."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    s = w.settings
    s.current_color = "#d23b3b"
    s.qr_text, s.qr_ecc = TAG["text"], "M"
    s.qr_module, s.qr_thickness, s.qr_relief = MODULE, T, R
    s.qr_mode, s.qr_quiet, s.qr_radius, s.qr_hole = "raised", Q, RAD, 0.0
    s.qr_caption, s.qr_plate_color, s.qr_code_color = "", WHITE, BLACK
    s.face_text_source, s.face_text_mode = "qr", "raised"
    s.face_text_ecc, s.face_text_file = "M", ""
    s.face_text_width, s.face_text_relief = 30.0, 0.8
    s.face_text_rotation, s.face_text_offset_x, s.face_text_offset_y = 0.0, 0.0, 0.0
    s.face_text_color = ""
    s.text3d_text, s.text3d_family = TAG["text"], ""
    s.text3d_height, s.text3d_bold = 8.0, False
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the encoder

def test_the_example_of_the_standard_encodes_the_codewords_it_shows():
    mode, version, blocks = qr.encode_blocks(ISO, "M", version=1)
    assert (mode, version) == ("numeric", 1), "eight digits are not written numerically"
    assert len(blocks) == 1, "version 1 level M is one block"
    data, ecc = blocks[0]
    assert [f"{c:02X}" for c in data] == ISO_DATA
    assert [f"{c:02X}" for c in ecc] == ISO_ECC
    # the same codeword read as one polynomial has nothing left over: it is a valid RS codeword
    assert qr.rs_syndromes(list(data) + list(ecc), len(ecc)) == [0] * len(ecc)


@pytest.mark.parametrize("level", qr.ECC_LEVELS)
def test_the_level_says_how_much_of_the_code_may_be_damaged(level):
    assert level in qr.ECC_DAMAGE
    assert qr.ECC_DAMAGE[level] == {"L": 7, "M": 15, "Q": 25, "H": 30}[level]


def test_more_error_correction_is_paid_for_in_modules():
    assert qr.ecc_codewords(5, "H") > qr.ecc_codewords(5, "Q") > qr.ecc_codewords(5, "L")
    assert qr.data_codewords(5, "L") > qr.data_codewords(5, "M") > qr.data_codewords(5, "H")
    assert (qr.data_codewords(5, "L") + qr.ecc_codewords(5, "L") == qr.total_codewords(5)), \
        "the blocks do not add up to the code"
    assert qr.capacity(4, "L", "byte") > qr.capacity(4, "H", "byte")
    assert qr.capacity(4, "M", "numeric") > qr.capacity(4, "M", "byte")


def test_the_shortest_way_of_writing_the_text_is_chosen():
    assert qr.encode_blocks("0123456789", "M")[0] == "numeric"
    assert qr.encode_blocks("VOLURA 123", "M")[0] == "alphanumeric"
    assert qr.encode_blocks("volura", "M")[0] == "byte"
    # digits are cheaper than letters, so the same length needs a smaller code
    assert qr.encode_blocks("1" * 20, "M")[1] < qr.encode_blocks("a" * 20, "M")[1]


def test_the_smallest_version_that_takes_the_text_is_chosen():
    short = qr.encode(TAG["text"], "M")
    assert qr.version_of(short.shape[0]) == 1
    assert short.shape[0] == qr.matrix_size(1) == 21
    # one character over what version 1 takes makes it version 2
    just_too_much = "1" * (qr.capacity(1, "M", "numeric") + 1)
    assert qr.version_of(qr.encode(just_too_much, "M").shape[0]) == 2
    assert qr.version_of(qr.encode(TAG["text"], "M", min_version=6).shape[0]) == 6


def test_a_bigger_level_makes_a_bigger_code_for_the_same_text():
    text = "1" * (qr.capacity(3, "H", "numeric") + 1)
    assert qr.version_of(qr.encode(text, "L").shape[0]) <= 3
    assert qr.version_of(qr.encode(text, "H").shape[0]) > 3


def test_a_code_carries_the_three_finder_squares_and_its_timing_lines():
    m = qr.encode(ISO, "M")
    finder = np.array([[1, 1, 1, 1, 1, 1, 1],
                       [1, 0, 0, 0, 0, 0, 1],
                       [1, 0, 1, 1, 1, 0, 1],
                       [1, 0, 1, 1, 1, 0, 1],
                       [1, 0, 1, 1, 1, 0, 1],
                       [1, 0, 0, 0, 0, 0, 1],
                       [1, 1, 1, 1, 1, 1, 1]], dtype=bool)
    assert np.array_equal(m[0:7, 0:7], finder), "the finder square of the upper left is wrong"
    assert np.array_equal(m[0:7, -7:], finder), "the finder square of the upper right is wrong"
    assert np.array_equal(m[-7:, 0:7], finder), "the finder square of the lower left is wrong"
    assert not m[7, 0:8].any() and not m[0:8, 7].any(), "the separator next to it is not light"
    # the timing lines alternate between the finder squares, and start dark next to the top one
    assert list(m[6, 8:13]) == [True, False, True, False, True]
    assert list(m[8:13, 6]) == [True, False, True, False, True]
    assert m[-8, 8], "the module that is always dark is light"


def format_bits(m):
    """The fifteen format bits of `m`, read where the standard puts them by the upper left."""
    bits = 0
    for i in range(15):
        row, col = ((i, 8) if i < 6 else (7, 8) if i == 6 else (8, 8) if i == 7 else
                    (8, 7) if i == 8 else (8, 14 - i))
        bits |= int(bool(m[row, col])) << i
    return bits


def test_the_format_bits_are_a_valid_word_of_the_level_that_was_asked():
    for level in qr.ECC_LEVELS:
        m = qr.encode(ISO, level)
        size = m.shape[0]
        bits = format_bits(m)
        words = [qr.format_information(level, mask) for mask in range(8)]
        assert bits in words, f"{level}: the format bits are no word of the standard"
        assert sum(bits == w for w in words) == 1, f"{level}: the mask cannot be told apart"
        # and the same word stands in two pieces by the other two finder squares
        copy = sum(int(bool(m[8, size - 1 - i])) << i for i in range(8))
        copy += sum(int(bool(m[size - 15 + i, 8])) << i for i in range(8, 15))
        assert copy == bits, f"{level}: the copy of the format bits is another word"


def test_a_code_of_version_seven_or_up_carries_its_version():
    m = qr.encode("x" * 200, "M")
    version = qr.version_of(m.shape[0])
    assert version >= 7, "this text should have pushed the code past version 6"
    size = m.shape[0]
    bits = 0
    for i in range(18):
        bits |= int(bool(m[size - 11 + i % 3, i // 3])) << i
    assert bits == qr.version_information(version)
    # the same word stands turned about the diagonal, next to the other finder square
    assert m[size - 11, 1] == m[1, size - 11]
    assert m[size - 9, 5] == m[5, size - 9]


def test_a_quiet_zone_of_light_modules_is_padded_round_the_code():
    m = qr.encode(ISO, "M")
    pad = qr.quiet_zone(m, 4)
    assert pad.shape == (m.shape[0] + 8, m.shape[0] + 8)
    assert np.array_equal(pad[4:-4, 4:-4], m)
    assert not pad[0:4, :].any() and not pad[:, 0:4].any()
    assert not pad[-4:, :].any() and not pad[:, -4:].any()
    assert qr.quiet_zone(m, 0).shape == m.shape, "no quiet zone should leave the code alone"


@pytest.mark.parametrize("kw", ({"text": ""}, {"text": "   "}, {"ecc": "X"}, {"ecc": None},
                                {"text": "a" * 4000}, {"text": "1" * 4000, "min_version": 25}))
def test_a_text_that_is_no_code_is_refused(kw):
    with pytest.raises(ValueError):
        qr.encode(**{"text": ISO, "ecc": "M", **kw})


@pytest.mark.parametrize("kw", ({"text": ""}, {"ecc": "X"}))
def test_the_blocks_of_no_code_are_refused_too(kw):
    with pytest.raises(ValueError):
        qr.encode_blocks(**{"text": ISO, "ecc": "M", **kw})


def test_a_version_that_is_no_version_is_refused():
    with pytest.raises(ValueError, match="version"):
        qr.version_information(qr.MAX_VERSION + 1)
    with pytest.raises(ValueError, match="version"):
        qr.capacity(0, "M", "numeric")
    with pytest.raises(ValueError, match="version"):
        qr.ecc_codewords(qr.MAX_VERSION + 1, "M")


@pytest.mark.parametrize("text", (ISO, "VOLURA 123", "volura.nl/gereedschap",
                                  "Zomaar tekst met € en é", "1"))
def test_a_code_reads_back_from_a_picture(text):
    assert decode(qr.encode(text, "M")) == text


@pytest.mark.parametrize("level", qr.ECC_LEVELS)
def test_a_code_reads_back_in_every_level(level):
    assert decode(qr.encode("https://volura.example", level)) == "https://volura.example"


def test_a_long_text_reads_back_too():
    text = "https://volura.example/" + "handleiding" * 6
    matrix = qr.encode(text, "Q")
    assert qr.version_of(matrix.shape[0]) > 4
    assert decode(matrix) == text


# ------------------------------------------------------------------ the geometry of a code

def test_the_modules_of_a_row_become_one_run():
    m = np.zeros((4, 4), dtype=bool)
    m[1, 1:4] = True
    m[3, 0] = m[3, 2] = True
    assert qr.module_runs(m) == [(1, 1, 3), (3, 0, 1), (3, 2, 1)]
    assert qr.module_runs(np.zeros((3, 3), dtype=bool)) == []


def test_the_rectangles_of_a_code_are_centred_and_not_mirrored():
    m = qr.encode(ISO, "M")
    side = m.shape[0] * 2.0
    rects = qr.module_rects(m, 2.0)
    xs = [v for r in rects for v in (r[0], r[2])]
    ys = [v for r in rects for v in (r[1], r[3])]
    assert min(xs) == pytest.approx(-0.5 * side) and max(xs) == pytest.approx(0.5 * side)
    assert min(ys) == pytest.approx(-0.5 * side) and max(ys) == pytest.approx(0.5 * side)
    # the first row of a matrix is the top of the code: the finder square sits in the upper left
    assert (-0.5 * side, 0.5 * side - 2.0, -0.5 * side + 14.0, 0.5 * side) in rects


def test_the_cross_section_is_the_dark_modules_with_no_hairline_between_them():
    m = qr.encode("VOLURA", "M")
    cs = qr.qr_cross_section(m, MODULE)
    assert cs.area() == pytest.approx(int(m.sum()) * MODULE * MODULE, rel=1e-9)
    side = m.shape[0] * MODULE
    x0, y0, x1, y1 = cs.bounds()
    assert x0 == pytest.approx(-0.5 * side) and x1 == pytest.approx(0.5 * side)
    assert y0 == pytest.approx(-0.5 * side) and y1 == pytest.approx(0.5 * side)


def test_a_code_without_dark_modules_is_said():
    with pytest.raises(ValueError, match="no dark modules"):
        qr.qr_cross_section(np.zeros((21, 21), dtype=bool))


def test_the_quiet_cross_section_is_the_code_with_its_band():
    m = qr.encode(ISO, "M")
    cs = qr.quiet_cross_section(m, 2.0)
    side = (m.shape[0] + 2 * qr.QUIET_FIT) * 2.0
    assert cs.area() == pytest.approx(side * side)
    assert qr.quiet_cross_section(m, 2.0, 0).area() == pytest.approx((m.shape[0] * 2.0) ** 2)


def test_the_line_that_describes_a_code_says_version_modules_and_millimetres():
    assert qr.describe(qr.encode(ISO, "M"), 2.0) == "Version 1, 21 x 21 modules, 42 x 42 mm"


# ------------------------------------------------------------------ the tag

def test_a_raised_tag_is_a_plate_and_a_code_that_stands_on_it():
    made = tag()
    assert [name for name, _m in made] == ["QR Code Tag", "QR Code"]
    plate, code = (m for _n, m in made)
    lo, hi = bbox(plate)
    assert lo[2] == pytest.approx(0.0) and hi[2] == pytest.approx(T)
    lo, hi = bbox(code)
    assert lo[2] == pytest.approx(T), "the code does not stand on the plate"
    assert hi[2] == pytest.approx(T + R)
    for m in (plate, code):
        assert m.status() == mf.Error.NoError and not m.is_empty()
    assert len(plate.decompose()) == 1, "the plate is not one piece"
    # the code itself may be a hundred little islands; they all stand on the plate
    assert all(bbox(island)[0][2] == pytest.approx(T) for island in code.decompose())


def test_the_code_of_a_raised_tag_is_the_dark_modules_times_the_relief():
    matrix = qr.encode(TAG["text"], "M")
    code = tag()[1][1]
    assert code.volume() == pytest.approx(int(matrix.sum()) * MODULE ** 2 * R, rel=1e-6)
    lo, hi = bbox(code)
    assert hi[0] - lo[0] == pytest.approx(SIDE) and hi[1] - lo[1] == pytest.approx(SIDE)
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.0), "the code is not centred"


@pytest.mark.parametrize("mode", qr.TAG_MODES)
@pytest.mark.parametrize("quiet", (0, 2, Q))
def test_the_plate_of_a_tag_is_the_code_with_its_quiet_zone_as_margin(mode, quiet):
    lo, hi = bbox(tag(mode=mode, quiet=quiet)[0][1])
    # an engraving is cut into the plate, so it keeps a cut width of plate at its edge as wall
    margin = max(quiet * MODULE, label_plate.CUT_MARGIN) if mode == "engraved" else quiet * MODULE
    want = SIDE + 2.0 * margin
    assert hi[0] - lo[0] == pytest.approx(want) and hi[1] - lo[1] == pytest.approx(want)
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.0)
    assert 0.5 * (lo[1] + hi[1]) == pytest.approx(0.0), "the plate is not centred round the code"


def test_a_raised_tag_leaves_the_plate_whole_and_adds_the_code_on_top():
    (_pn, plate), (_cn, code) = tag()
    lo, hi = bbox(plate)
    plain = mf.Manifold.extrude(enclosure.rounded_rect(hi[0] - lo[0], hi[1] - lo[1], RAD), T)
    assert plate.volume() == pytest.approx(plain.volume(), rel=1e-6)
    assert ((plate + code) - plain).volume() == pytest.approx(code.volume(), rel=1e-4)
    assert (plate - code).volume() == pytest.approx(plain.volume(), rel=1e-6), \
        "the code is cut into the plate instead of standing on it"


def test_an_engraved_tag_is_one_part_that_holds_less_than_the_plate():
    made = tag(mode="engraved")
    assert len(made) == 1 and made[0][0] == "QR Code Tag"
    m = made[0][1]
    lo, hi = bbox(m)
    assert hi[2] == pytest.approx(T), "an engraving does not keep the thickness of the plate"
    plain = mf.Manifold.extrude(enclosure.rounded_rect(hi[0] - lo[0], hi[1] - lo[1], RAD), T)
    want = int(qr.encode(TAG["text"], "M").sum()) * MODULE ** 2 * R
    assert plain.volume() - m.volume() == pytest.approx(want, rel=1e-4)
    assert (m - plain).volume() == pytest.approx(0.0, abs=1e-6), "an engraving stands up"
    assert len(m.decompose()) == 1


@pytest.mark.parametrize("mode", qr.TAG_MODES)
@pytest.mark.parametrize("quiet", (0, Q))
def test_a_hole_lies_in_a_band_of_plate_above_the_code(mode, quiet):
    d = 4.0
    plain, hung = parts(mode=mode, quiet=quiet), parts(mode=mode, quiet=quiet, hole=d)
    plate, bigger = plain["QR Code Tag"], hung["QR Code Tag"]
    plo, phi = bbox(plate)
    lo, hi = bbox(bigger)
    band = max(quiet * MODULE, label_plate.CUT_MARGIN)
    margin = band if mode == "engraved" else quiet * MODULE
    grow = 2.0 * band + d - margin
    assert bigger.genus() == 1, "the screw cannot go through"
    assert lo[0] == pytest.approx(plo[0]) and hi[0] == pytest.approx(phi[0]), \
        "the plate became wider for the hole"
    assert lo[1] == pytest.approx(plo[1]), "the plate moved down; the code has to stay where it is"
    assert hi[1] == pytest.approx(phi[1] + grow), "the plate did not grow for the hole"
    # what the plate gained is the band with the hole cut out of it, so the hole is inside it
    cyl = mf.Manifold.cylinder(T, 0.5 * d, 0.5 * d, label_plate.SEGMENTS)
    gained = (phi[0] - plo[0]) * grow * T
    # a code with no quiet zone is cut by the rounded corner of the plate over a tenth of a
    # millimetre, so there the gain is not known to the last cubic millimetre
    rel = 1e-4 if mode == "raised" or quiet else 1e-3
    assert bigger.volume() - plate.volume() == pytest.approx(gained - cyl.volume(), rel=rel)
    # and the hole is in that band: filling it closes the tag up again
    y_hole = 0.5 * SIDE + band + 0.5 * d
    plug = cyl.translate((0.0, y_hole, 0.0))
    assert (bigger + plug).genus() == 0, "the hole is not where the band is"
    assert y_hole - 0.5 * d - 0.5 * SIDE == pytest.approx(band), \
        "the hole is cut into the code"
    assert hi[1] - y_hole - 0.5 * d == pytest.approx(band), "too little plate above the hole"
    if mode == "raised":
        assert hung["QR Code"].volume() == pytest.approx(plain["QR Code"].volume()), \
            "the hole cut into the code"


def test_a_corner_radius_that_would_eat_the_band_keeps_the_hole_whole():
    d = 4.0
    hung = parts(hole=d, quiet=0, radius=200.0)
    plate = hung["QR Code Tag"]
    assert len(plate.decompose()) == 1, "the plate fell apart"
    assert plate.genus() == 1, "the corner rounded the hole open"
    cyl = mf.Manifold.cylinder(T, 0.5 * d, 0.5 * d, label_plate.SEGMENTS)
    y_hole = 0.5 * SIDE + label_plate.CUT_MARGIN + 0.5 * d
    assert (plate + cyl.translate((0.0, y_hole, 0.0))).genus() == 0, "the hole is not in the band"
    lo, hi = bbox(plate)
    assert hi[0] - lo[0] == pytest.approx(SIDE), "the plate became wider than the code"
    # without a hole the same radius is taken as far as the plate goes: a round tag
    round_about, flat = parts(radius=200.0)["QR Code Tag"], parts(radius=0.0)["QR Code Tag"]
    assert flat.volume() > round_about.volume() > 0.7 * flat.volume(), "the corners stayed put"


def test_a_caption_makes_the_tag_deeper_and_adds_letters_to_the_code():
    need_fonts()
    plain, hung = parts(), parts(caption="Tools")
    plo, phi = bbox(plain["QR Code Tag"])
    lo, hi = bbox(hung["QR Code Tag"])
    assert hi[1] - lo[1] > phi[1] - plo[1], "the caption made no room under the code"
    assert hi[0] - lo[0] == pytest.approx(phi[0] - plo[0]), "the caption made the tag wider"
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.0)
    assert hung["QR Code"].volume() > plain["QR Code"].volume(), "the letters are not on the code"
    assert bbox(hung["QR Code"])[1][2] == pytest.approx(T + R)


def test_a_hole_and_a_caption_together_make_one_tag_that_still_stands_on_the_bed():
    need_fonts()
    made = dict(tag(hole=4.0, caption="Tools\nSchroeven", quiet=qr.QUIET_MAX, ecc="H",
                    module=2.0, radius=0.0))
    assert len(made) == 2
    assert made["QR Code Tag"].genus() == 1
    assert bbox(made["QR Code Tag"])[0][2] == pytest.approx(0.0)
    assert len(made["QR Code"].decompose()) > 1, "the letters are not part of the code"


@pytest.mark.parametrize("kw, wrong", (
    ({"module": 0.5}, "module"), ({"module": 20.0}, "module"),
    ({"thickness": 0.2}, "thickness"), ({"thickness": 40.0}, "thickness"),
    ({"relief": 0.01}, "relief"), ({"relief": 40.0}, "relief"),
    ({"mode": "debossed"}, "style"), ({"mode": None}, "style"),
    ({"quiet": -1}, "quiet zone"), ({"quiet": qr.QUIET_MAX + 1}, "quiet zone"),
    ({"radius": -0.5}, "corner radius"),
    ({"hole": -1.0}, "hole"), ({"hole": qr.HOLE_MAX + 1.0}, "hole"),
    ({"text": " "}, "needs text"),
    ({"caption_height": 0.5, "caption": "Tools"}, "caption height"),
    ({"mode": "engraved", "relief": T - 0.05}, "engraving must leave")))
def test_a_tag_that_cannot_be_printed_is_refused(kw, wrong):
    with pytest.raises(ValueError, match=wrong):
        tag(**kw)


def test_a_caption_that_draws_nothing_leaves_the_tag_by_itself():
    assert len(tag(caption="   ")) == 2
    assert parts(caption="   ")["QR Code"].volume() == pytest.approx(
        parts()["QR Code"].volume(), rel=1e-9)


# ------------------------------------------------------------------ a code on a face

def box(doc, size=(60.0, 60.0, 10.0), name="Box", color="#cccccc"):
    """A closed box of `size` mm with its corner in the origin, as its own group."""
    return ops.group_from_manifold(doc, mf.Manifold.cube(size), color, name)


def face_of(g, n):
    """The id of the face of `g` whose outward normal points along `n`."""
    n = np.asarray(n, dtype=float)
    for fid, face in g.ents.F.items():
        if np.allclose(np.asarray(face.normal, dtype=float), n, atol=1e-6):
            return fid
    raise AssertionError(f"no face pointing along {n}")


def spec(**kw):
    return Spec(**{**{"source": "qr", "text": TAG["text"], "width": 30.0, "relief": R}, **kw})


def test_a_code_on_a_face_is_as_wide_as_it_was_asked():
    s = spec(width=30.0)
    matrix = qr.encode(s.text, s.ecc)
    module = 30.0 / matrix.shape[0]
    cs = face_text.cross_section(s)
    assert cs.area() == pytest.approx(int(matrix.sum()) * module * module, rel=1e-9)
    x0, _y0, _x1, _y1 = cs.bounds()
    assert x0 == pytest.approx(-15.0), "the code is not centred on the face"
    # a wider code is the same code: only the module grows
    wide = face_text.cross_section(spec(width=60.0))
    assert wide.area() == pytest.approx(4.0 * cs.area(), rel=1e-9)


def test_the_fit_of_a_code_is_tested_with_the_band_round_it():
    s = spec()
    code, grown = face_text.cross_section(s), face_text.fit_cross_section(s)
    assert grown.area() > code.area(), "the quiet zone is not part of the fit"
    module = 30.0 / qr.encode(s.text, s.ecc).shape[0]
    side = 30.0 + 2.0 * qr.QUIET_FIT * module
    assert grown.area() == pytest.approx(side * side)
    need_fonts()
    text = Spec(source="text", text="ab", height=8.0)
    assert face_text.fit_cross_section(text).area() == pytest.approx(
        face_text.cross_section(text).area()), "text is not tested as it is"


def test_a_code_whose_band_falls_off_the_face_is_said(win):
    g = box(win.doc, (40.0, 40.0, 10.0))
    check = face_text.preview(g, face_of(g, (0.0, 0.0, 1.0)), spec(width=30.0))
    assert check.shape.status() == mf.Error.NoError
    assert not check.on_face, "the band of the code may not hang over the face"
    big = box(win.doc, (60.0, 60.0, 10.0), name="Big")
    assert face_text.preview(big, face_of(big, (0.0, 0.0, 1.0)),
                            spec(width=30.0)).on_face, "the same code fits on a 60 mm face"


def test_a_code_on_a_face_adds_the_modules_of_its_ink(win):
    g = box(win.doc, (60.0, 60.0, 10.0))
    top = face_of(g, (0.0, 0.0, 1.0))
    s = spec(width=40.0, relief=0.8)
    matrix = qr.encode(s.text, s.ecc)
    module = 40.0 / matrix.shape[0]
    before = g.ents.to_manifold().volume()
    g.ents = face_text.change(g, top, s)
    after = g.ents.to_manifold()
    assert after.volume() - before == pytest.approx(
        int(matrix.sum()) * module * module * 0.8, abs=1e-4)
    assert bbox(after)[1][2] == pytest.approx(10.8), "the code does not stand on the face"


def test_an_engraved_code_on_a_face_takes_the_same_volume_off(win):
    g = box(win.doc, (60.0, 60.0, 10.0))
    top = face_of(g, (0.0, 0.0, 1.0))
    s = spec(width=40.0, relief=0.8, mode="engraved")
    matrix = qr.encode(s.text, s.ecc)
    module = 40.0 / matrix.shape[0]
    before = g.ents.to_manifold().volume()
    g.ents = face_text.change(g, top, s)
    after = g.ents.to_manifold()
    # the boolean is exact, but a code is a thousand little walls and the mesh of the part joins
    # points within a tenth of a micrometre into one vertex (volura/brep.py), which over all those
    # walls is worth a cubic millimetre
    assert before - after.volume() == pytest.approx(
        int(matrix.sum()) * module * module * 0.8, abs=1.0)
    assert bbox(after)[1][2] == pytest.approx(10.0), "an engraving stands up over the face"


@pytest.mark.parametrize("kw, wrong", (({"text": "  "}, "needs text"),
                                       ({"ecc": "X"}, "error correction")))
def test_a_code_that_is_no_code_is_refused_on_a_face(kw, wrong):
    with pytest.raises(ValueError, match=wrong):
        face_text.cross_section(spec(**kw))


def test_a_code_on_a_face_that_would_print_nothing_is_refused():
    n = qr.encode(TAG["text"], "M").shape[0]
    with pytest.raises(ValueError, match="prints nothing"):
        face_text.cross_section(spec(width=1.0))
    with pytest.raises(ValueError, match="wide"):
        face_text.fit_cross_section(spec(width=1.0))
    # the width is typed, so a code of exactly the smallest module is not refused
    assert not face_text.cross_section(spec(width=qr.MODULE_MIN * n)).is_empty(), \
        "the smallest module that prints was refused"
    assert not face_text.fit_cross_section(spec(width=qr.MODULE_MIN * n)).is_empty(), \
        "the band of the smallest module was refused too"


def face_z(g, f):
    """The lowest and highest z of the corners of face `f` of group `g`."""
    z = [g.ents.V[v][2] for loop in f.loops for v in loop]
    return min(z), max(z)


def test_a_code_raised_on_a_face_in_the_window_is_one_undo_step_in_the_picked_colour(win):
    g = box(win.doc, (60.0, 60.0, 10.0), name="Lid", color="#3aa655")
    top = face_of(g, (0.0, 0.0, 1.0))
    win.doc.set_selection([("f", g.id, top)])
    win.doc.notify()
    old = g.ents.to_manifold().volume()
    P = np.array(list(g.ents.V.values()), dtype=float)
    old_points = P[np.lexsort(P.T)]
    s = spec(width=40.0, relief=0.8, color=BLACK)
    matrix = qr.encode(s.text, s.ecc)
    module = 40.0 / matrix.shape[0]
    steps = len(win.doc.undo_stack)
    assert win._apply_face_text(g, top, s) is g
    assert pump_until(lambda: g.ents.to_manifold().volume() > old + 1.0), "no code on the lid"
    assert len(win.doc.undo_stack) == steps + 1, "the code is not one undo step"
    assert g.ents.to_manifold().volume() - old == pytest.approx(
        int(matrix.sum()) * module * module * 0.8, abs=1e-4)
    # the new faces stand on the face plane up to the relief, and only they wear the colour
    above = [f for f in g.ents.F.values()
             if face_z(g, f)[0] >= 10.0 - 1e-6 and face_z(g, f)[1] > 10.0 + 1e-6]
    assert above, "nothing stands above the lid"
    assert all(face_z(g, f)[1] <= 10.8 + 1e-6 for f in above), "the code stands too high"
    assert all(f.color == BLACK for f in above), "the code is not in the picked colour"
    below = [f.color for f in g.ents.F.values() if face_z(g, f)[1] <= 10.0 + 1e-6]
    assert below and all(c is None for c in below), "the lid took the colour of the code"
    assert (g.name, g.color) == ("Lid", "#3aa655")
    win.undo()
    assert g.ents.to_manifold().volume() == pytest.approx(old)
    P = np.array(list(g.ents.V.values()), dtype=float)
    assert np.allclose(P[np.lexsort(P.T)], old_points), "one undo did not bring the lid back"


# ------------------------------------------------------------------ the dialog of a face

def test_the_dialog_of_a_face_knows_the_code(win):
    g = box(win.doc)
    dlg = FaceTextDialog(win, g, face_of(g, (0.0, 0.0, 1.0)))
    assert dlg.source.findData("qr") >= 0, "the code is no source to choose"
    assert not dlg.ecc.isHidden(), "the error correction is hidden for a code"
    assert not dlg.text.isHidden() and not dlg.width.isHidden()
    assert dlg.height.isHidden() and dlg.drawing_row.isHidden(), "the fields of letters are on"
    assert dlg.ecc.currentData() == "M" and clean(dlg.ecc.currentText()).startswith("M")
    dlg.source.setCurrentIndex(dlg.source.findData("text"))
    assert dlg.ecc.isHidden(), "the error correction stays on for a text"
    assert not dlg.height.isHidden()
    dlg.source.setCurrentIndex(dlg.source.findData("qr"))
    dlg.ecc.setCurrentIndex(dlg.ecc.findData("H"))
    assert dlg.spec().ecc == "H" and dlg.spec().source == "qr"
    dlg.close()


def test_the_dialog_of_a_face_says_that_the_band_falls_off(win):
    g = box(win.doc, (40.0, 40.0, 10.0))
    dlg = FaceTextDialog(win, g, face_of(g, (0.0, 0.0, 1.0)))
    dlg.width.setValue(30.0)
    assert "quiet zone" in dlg.info.text(), dlg.info.text()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "hanging over is nothing to wait for"
    dlg.width.setValue(20.0)
    assert dlg.info.text() == "", "the band still falls off at 20 mm"
    dlg.close()


def test_the_dialog_of_a_face_refuses_a_code_that_would_print_nothing(win):
    g = box(win.doc)
    dlg = FaceTextDialog(win, g, face_of(g, (0.0, 0.0, 1.0)))
    dlg.width.setValue(dlg.width.minimum())
    assert "prints nothing" in dlg.info.text(), dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
        "OK stands for a code that is nothing to print"
    dlg.width.setValue(30.0)
    assert dlg.info.text() == "" and dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


# ------------------------------------------------------------------ the tag in the window

def test_the_qr_code_tag_stands_after_the_plant_pot_in_parts(win):
    labels = [clean(a.text()) for a in win.flat_actions(win.parts_category("Home and Desk"))]
    assert labels.index("QR Code Tag") == labels.index("Plant Pot") + 1


def test_a_raised_tag_comes_into_the_model_as_two_groups_in_two_colours(win):
    steps = len(win.doc.undo_stack)
    win.make_qr_tag_model(dict(TAG, plate_color=WHITE, code_color=BLACK))
    assert pump_until(lambda: len(win.doc.groups) == 2), "no tag in the model"
    assert len(win.doc.undo_stack) == steps + 1, "the tag is not one undo step"
    plate, code = win.doc.groups
    assert (plate.name, code.name) == ("QR Code Tag", "QR Code")
    assert plate.color == WHITE and code.color == BLACK
    lo, hi = bbox(code.ents.to_manifold())
    assert lo[2] == pytest.approx(T) and hi[2] == pytest.approx(T + R)
    assert [g.id for g in win.doc.selected_groups()] == [g.id for g in win.doc.groups]
    assert pump_until(lambda: win.hint.text() == "QR code tag added."), win.hint.text()
    win.doc.undo()
    assert win.doc.groups == [], "one undo does not take the whole tag away"


def test_an_engraved_tag_comes_into_the_model_as_one_group(win):
    win.make_qr_tag_model(dict(TAG, mode="engraved", plate_color=WHITE, code_color=BLACK))
    assert pump_until(lambda: len(win.doc.groups) == 1), "no tag in the model"
    assert win.doc.groups[0].name == "QR Code Tag"
    assert pump_until(lambda: win.doc.groups[0].bbox() is not None)
    lo, hi = np.asarray(win.doc.groups[0].bbox(), dtype=float)
    assert lo[2] == pytest.approx(0.0) and hi[2] == pytest.approx(T), "the tag is not engraved"


def test_the_tag_stands_on_the_bed_and_the_next_one_lands_along_it(win):
    win.make_qr_tag_model(dict(TAG, plate_color=WHITE, code_color=BLACK))
    assert pump_until(lambda: len(win.doc.groups) == 2), "no tag in the model"
    assert pump_until(lambda: win.doc.groups[0].bbox() is not None)
    lo, hi = np.asarray(win.doc.groups[0].bbox(), dtype=float)
    bx, by, _bz = win.settings.bed_size
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.5 * bx), "the tag is not in the middle"
    assert 0.5 * (lo[1] + hi[1]) == pytest.approx(0.5 * by)
    assert lo[2] == pytest.approx(0.0), "the tag does not stand on the bed"
    win.make_qr_tag_model(dict(TAG, text="1234567", mode="engraved", plate_color=WHITE,
                              code_color=BLACK))
    assert pump_until(lambda: len(win.doc.groups) == 3), "the second tag is missing"
    first = np.asarray(win.doc.groups[0].bbox(), dtype=float)
    second = np.asarray(win.doc.groups[2].bbox(), dtype=float)
    assert second[0][0] - first[1][0] == pytest.approx(10.0), "the tags are not 10 mm apart"


def test_a_tag_that_cannot_be_built_is_a_clear_text(win):
    win.make_qr_tag_model(dict(TAG, text=" ", plate_color=WHITE, code_color=BLACK))
    assert pump_until(lambda: "QR code tag failed" in win.hint.text()), win.hint.text()
    assert win.doc.groups == []


# ------------------------------------------------------------------ the dialog of the tag

def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    need_fonts()
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["text"] = dlg.text.toPlainText()
        seen["start"] = [round(dlg.module.value(), 2), round(dlg.thickness.value(), 2),
                         round(dlg.relief.value(), 2), int(dlg.quiet.value()),
                         round(dlg.radius.value(), 2), round(dlg.hole.value(), 2)]
        seen["ecc"], seen["mode"] = dlg.ecc.currentData(), dlg.mode.currentData()
        seen["colors"] = [dlg._plate, dlg._code]
        seen["edit"] = isinstance(dlg.findChild(QPlainTextEdit), QPlainTextEdit)
        dlg.text.setPlainText("https://volura.example/handleiding")
        dlg.ecc.setCurrentIndex(dlg.ecc.findData("Q"))
        dlg.module.setValue(2.5)
        dlg.thickness.setValue(3.0)
        dlg.relief.setValue(1.2)
        dlg.quiet.setValue(6)
        dlg.radius.setValue(1.0)
        dlg.hole.setValue(4.0)
        dlg.caption.setText("Handleiding")
        dlg.mode.setCurrentIndex(dlg.mode.findData("raised"))
        dlg.pick_plate_color("#3aa655")
        dlg.pick_code_color("#0000ff")
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.qr_text, win.settings.qr_ecc = TAG["text"], "L"
    win.settings.qr_module, win.settings.qr_thickness = 1.2, 1.5
    win.settings.qr_relief, win.settings.qr_mode = 0.6, "engraved"
    win.settings.qr_quiet, win.settings.qr_radius = 5, 3.0
    win.settings.qr_hole, win.settings.qr_caption = 0.0, "Oud"
    win.settings.qr_plate_color, win.settings.qr_code_color = WHITE, BLACK
    win.qr_code_tag_dialog()
    assert seen["title"] == "QR Code Tag"
    assert seen["text"] == TAG["text"]
    assert seen["start"] == [1.2, 1.5, 0.6, 5, 3.0, 0.0]
    assert seen["ecc"] == "L" and seen["mode"] == "engraved"
    assert seen["colors"] == [WHITE, BLACK]
    assert seen["edit"], "the text is not written in a multi-line box"
    assert pump_until(lambda: len(win.doc.groups) == 2), "no tag in the model"
    assert win.doc.groups[0].color == "#3aa655" and win.doc.groups[1].color == "#0000ff"
    assert win.settings.qr_text == "https://volura.example/handleiding"
    assert win.settings.qr_quiet == 6 and win.settings.qr_ecc == "Q"
    assert win.settings.qr_code_color == "#0000ff"
    s = app_module.Settings()
    assert (s.qr_text, s.qr_ecc, s.qr_module, s.qr_thickness, s.qr_relief, s.qr_mode, s.qr_quiet,
            s.qr_radius, s.qr_hole, s.qr_caption, s.qr_plate_color, s.qr_code_color) == (
        "https://volura.example/handleiding", "Q", pytest.approx(2.5), pytest.approx(3.0),
        pytest.approx(1.2), "raised", 6, pytest.approx(1.0), pytest.approx(4.0), "Handleiding",
        "#3aa655", "#0000ff")


def test_the_dialog_says_which_version_its_fields_make(win):
    win.settings.qr_text, win.settings.qr_module = TAG["text"], 2.0
    dlg = QRCodeTagDialog(win)
    assert dlg.info.text() == "Version 1, 21 x 21 modules, 42 x 42 mm", dlg.info.text()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.module.setValue(4.0)
    assert "84 x 84 mm" in dlg.info.text(), dlg.info.text()
    dlg.ecc.setCurrentIndex(dlg.ecc.findData("H"))
    assert clean(dlg.ecc.currentText()).startswith("H") and "modules" in dlg.info.text()
    dlg.close()


def test_the_dialog_waits_for_text_that_is_a_code(win):
    win.settings.qr_text = "https://volura.example"
    dlg = QRCodeTagDialog(win)
    ok = dlg.bb.button(QDialogButtonBox.Ok)
    assert ok.isEnabled()
    dlg.text.setPlainText("   ")
    assert not ok.isEnabled(), "an empty code is no tag"
    assert "needs text" in dlg.info.text(), dlg.info.text()
    dlg.text.setPlainText(TAG["text"])
    assert ok.isEnabled() and dlg.info.text().startswith("Version 1"), dlg.info.text()
    dlg.close()


def test_the_dialog_waits_for_an_engraving_that_leaves_plate(win):
    win.settings.qr_text, win.settings.qr_mode = TAG["text"], "engraved"
    win.settings.qr_thickness, win.settings.qr_relief = T, R
    dlg = QRCodeTagDialog(win)
    ok = dlg.bb.button(QDialogButtonBox.Ok)
    assert ok.isEnabled()
    dlg.relief.setValue(T - 0.05)
    assert not ok.isEnabled(), "a pocket that cuts through the plate is no tag"
    assert "engraving must leave" in dlg.info.text(), dlg.info.text()
    dlg.relief.setValue(1.0)
    assert ok.isEnabled()
    dlg.close()


def test_the_colours_of_a_code_are_only_there_for_a_raised_tag(win):
    dlg = QRCodeTagDialog(win)
    assert not dlg.plate_color.isHidden() and not dlg.code_color.isHidden()
    assert clean(dlg.layout().labelForField(dlg.relief).text()) == "Relief"
    dlg.mode.setCurrentIndex(dlg.mode.findData("engraved"))
    assert dlg.plate_color.isHidden() and dlg.code_color.isHidden(), "a pocket prints in one colour"
    assert clean(dlg.layout().labelForField(dlg.relief).text()) == "Depth"
    dlg.mode.setCurrentIndex(dlg.mode.findData("raised"))
    assert not dlg.plate_color.isHidden()
    dlg.close()


def test_a_picked_colour_that_is_no_colour_is_left_alone(win):
    dlg = QRCodeTagDialog(win)
    dlg.pick_code_color("#00ff00")
    dlg.pick_code_color("not a colour")
    dlg.pick_plate_color("")
    assert dlg.options()["code_color"] == "#00ff00"
    assert dlg.options()["plate_color"] == str(win.settings.qr_plate_color)
    dlg.close()


def test_a_setting_that_is_no_setting_falls_back(win):
    s = win.settings
    s.qr_text, s.qr_ecc, s.qr_caption = "   ", "Z", "  "
    s.qr_module, s.qr_thickness, s.qr_relief = 99.0, -3.0, "junk"
    s.qr_mode, s.qr_quiet, s.qr_hole = "debossed", 99, -2.0
    s.qr_radius, s.qr_plate_color, s.qr_code_color = "junk", "kleur", "#12"
    s.save()
    got = app_module.Settings()
    assert got.qr_text == "https://volura.example", "an empty text kept its emptiness"
    assert got.qr_caption == ""
    assert got.qr_ecc == "M" and got.qr_mode == "raised"
    assert got.qr_module == pytest.approx(qr.MODULE_MAX)
    assert got.qr_thickness == pytest.approx(qr.THICKNESS_MIN)
    assert got.qr_relief == pytest.approx(0.8), "a relief that is no number fell over"
    assert got.qr_quiet == qr.QUIET_MAX and got.qr_hole == pytest.approx(0.0)
    assert got.qr_radius == pytest.approx(2.0)
    assert got.qr_plate_color == "#f2f2f2" and got.qr_code_color == "#000000"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
