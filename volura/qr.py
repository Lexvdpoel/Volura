"""QR codes: the computational core of a printed QR code and of a QR code tag.

No Qt in this file except the caption letters, which come from `fonts` the way the letters of a
label plate do. It gives the code as a matrix of modules and, for the tag, as closed volumes, so
it can be tested on its own and reused in the model, on a face and in the export.

A **QR code** is made here as ISO/IEC 18004:2015 describes it, from scratch: byte, alphanumeric
and numeric coding, versions 1 to 25 (the versions a printed tag still reads at), the four error
correction levels with the Reed-Solomon code of the standard, the eight masks with the penalty
that chooses the best of them, and the format and version information. Nothing is a black box, so
the file is also the place where the encoder can be checked against the example codewords of the
standard, which `tests/test_qr.py` does.

The **module** is the square that a code is measured in: a code of version 3 is 29 x 29 of them,
and what a tag is worth is decided by how big they are. `MODULE_MIN` is the smallest module a
0.4 mm nozzle still prints as a square; a phone needs about 1.5 mm of module at arm's length and
considerably more from a wall.

A **QR code tag** is the code on a plate: `quiet` modules of plain plate around it - the quiet
zone the standard asks for, because a reader has to find where the code stops - and a caption in
letters under the code so the tag says what it links to. The code is a second part when it is
raised, so it prints in a second colour; engraved, it is a pocket in the plate and the tag stays
one part.
"""
from __future__ import annotations

import manifold3d as mf
import numpy as np

from .i18n import tr
from . import enclosure, label_plate

#: the highest version a tag is made with: above it a code is a poster, not a label
MAX_VERSION = 25
#: the smallest module a 0.4 mm nozzle prints as a square (two nozzle widths)
MODULE_MIN = 0.8
#: the largest module that is still a code and not a grid of tiles
MODULE_MAX = 12.0
#: the quiet zone the standard asks for, and the band a maker may choose in the dialog
QUIET_DEFAULT = 4
QUIET_MIN, QUIET_MAX = 0, 8
#: the quiet zone a code on a face is checked against, in modules
QUIET_FIT = 4
#: how far the code may be damaged and still be read, per error correction level, in percent
ECC_DAMAGE = {"L": 7, "M": 15, "Q": 25, "H": 30}

ECC_LEVELS = ("L", "M", "Q", "H")
MODES = ("numeric", "alphanumeric", "byte")

#: the characters of the alphanumeric character set (table 1)
ALPHANUMERIC = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"

_MODE_INDICATOR = {"numeric": 0b0001, "alphanumeric": 0b0010, "byte": 0b0100}
_ECC_FORMAT_BITS = {"L": 0b01, "M": 0b00, "Q": 0b11, "H": 0b10}
_PAD_BYTES = (0xEC, 0x11)
#: the mask that protects the format information from an all-zero or all-one code
_FORMAT_MASK = 0x5412
#: the generator polynomials of the BCH codes of the format and version information
_FORMAT_GENERATOR = 0x537
_VERSION_GENERATOR = 0x1F25

# ---------------------------------------------------------------------------
# Table 9: the error correction codewords per block and the number of blocks
# for every version (index = version, index 0 is unused) and every level. The
# short blocks of a version hold data_codewords(version, ecc) // blocks data
# codewords and the long blocks one more, which is all the table leaves out.
# ---------------------------------------------------------------------------
ECC_PER_BLOCK = {
    "L": (7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28,
          30, 30, 26),
    "M": (10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28,
          28, 28, 28),
    "Q": (13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30,
          30, 30, 30),
    "H": (17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24,
          30, 30, 30),
}

NUM_BLOCKS = {
    "L": (1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12),
    "M": (1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21),
    "Q": (1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29),
    "H": (1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35),
}

# Table E.1: the centres of the alignment patterns, per version.
ALIGNMENT_COORDS = [
    (),
    (6, 18), (6, 22), (6, 26), (6, 30), (6, 34),
    (6, 22, 38), (6, 24, 42), (6, 26, 46), (6, 28, 50), (6, 30, 54),
    (6, 32, 58), (6, 34, 62),
    (6, 26, 46, 66), (6, 26, 48, 70), (6, 26, 50, 74), (6, 30, 54, 78), (6, 30, 56, 82),
    (6, 30, 58, 86), (6, 34, 62, 90),
    (6, 28, 50, 72, 94), (6, 26, 50, 74, 98), (6, 30, 54, 78, 102), (6, 28, 54, 80, 106),
    (6, 26, 52, 78, 104),
]

# ---------------------------------------------------------------------------
# GF(256) with the primitive polynomial 0x11D of annex A
# ---------------------------------------------------------------------------
_EXP = [0] * 512
_LOG = [0] * 256


def _build_tables():
    """The exponential and logarithm tables of GF(256), generated by 2."""
    x = 1
    for i in range(255):
        _EXP[i] = x
        _LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        _EXP[i] = _EXP[i - 255]


_build_tables()


def _gf_mul(a, b):
    """The product of two bytes in GF(256)."""
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _gf_pow(value, power):
    """`value` to the `power` in GF(256); the zero to the zero is one, as in the standard."""
    result = 1
    base = int(value)
    while power:
        if power & 1:
            result = _gf_mul(result, base)
        base = _gf_mul(base, base)
        power >>= 1
    return result


def rs_generator(degree):
    """The generator polynomial of degree `degree`, as coefficients from the highest power down.

    It is the product of (x - alpha^0) (x - alpha^1) ... (x - alpha^(degree-1)), which is the
    Reed-Solomon code the standard prescribes.
    """
    gen = [1]
    for i in range(degree):
        out = [0] * (len(gen) + 1)
        for j, c in enumerate(gen):
            out[j] ^= c
            out[j + 1] ^= _gf_mul(c, _EXP[i])
        gen = out
    return gen


def rs_remainder(data, gen):
    """The remainder of `data` divided by `gen`: the error correction codewords of one block."""
    out = [0] * (len(gen) - 1)
    for byte in data:
        factor = byte ^ out[0]
        out[:-1] = out[1:]
        out[-1] = 0
        for i, c in enumerate(gen[1:]):
            out[i] ^= _gf_mul(c, factor)
    return out


def rs_syndromes(codeword, degree):
    """The `degree` syndromes of `codeword`: all zero when it is a valid codeword."""
    out = []
    for i in range(degree):
        s = 0
        for p, c in enumerate(codeword):
            s ^= _gf_mul(c, _gf_pow(_EXP[i], len(codeword) - 1 - p))
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------
def _check_ecc(ecc):
    if str(ecc).upper() not in ECC_LEVELS:
        raise ValueError(tr("unknown error correction level {level}")
                         .format(level=ecc))
    return str(ecc).upper()


def matrix_size(version):
    """The number of modules on a side of the matrix of `version`."""
    return 4 * int(version) + 17


def version_of(size):
    """The version a matrix of `size` modules on a side belongs to."""
    return (int(size) - 17) // 4


def _check_version(version):
    v = int(version)
    if v < 1 or v > MAX_VERSION:
        raise ValueError(tr("a QR code here is version 1 to {max}").format(max=MAX_VERSION))
    return v


def _raw_modules(version):
    """The data carrying modules of a version: the whole matrix without the function patterns."""
    result = (16 * version + 128) * version + 64
    if version >= 2:
        num_align = version // 7 + 2
        result -= (25 * num_align - 10) * num_align - 55
        if version >= 7:
            result -= 36
    return result


def total_codewords(version):
    """All the codewords of a version, data and error correction together."""
    return _raw_modules(_check_version(version)) // 8


def ecc_codewords(version, ecc):
    """The error correction codewords of a version at level `ecc`."""
    v = _check_version(version)
    return ECC_PER_BLOCK[_check_ecc(ecc)][v - 1] * NUM_BLOCKS[_check_ecc(ecc)][v - 1]


def data_codewords(version, ecc):
    """The data codewords of a version at level `ecc`."""
    return total_codewords(version) - ecc_codewords(version, ecc)


def _count_bits(mode, version):
    """How many bits tell how long the text is (table 3)."""
    if mode not in MODES:
        raise ValueError(tr("unknown QR code mode {mode}").format(mode=mode))
    band = 0 if version <= 9 else (1 if version <= 26 else 2)
    return ((10, 12, 14) if mode == "numeric" else
            (9, 11, 13) if mode == "alphanumeric" else
            (8, 16, 16))[band]


def capacity(version, ecc, mode):
    """How many characters of `mode` fit in `version` at level `ecc`."""
    v = _check_version(version)
    bits = data_codewords(v, ecc) * 8 - 4 - _count_bits(mode, v)
    if bits < 0:
        return 0
    if mode == "numeric":
        return bits * 3 // 10
    if mode == "alphanumeric":
        return bits * 2 // 11
    return bits // 8


def _text_length(text, mode):
    """How long `text` is in the characters of `mode`; the byte mode counts UTF-8 bytes."""
    if mode == "byte":
        return len(str(text).encode("utf-8"))
    return len(str(text))


def _mode_of(text):
    """The most economical mode `text` can be written in: digits, then the alphanumeric set."""
    s = str(text)
    if s.isdigit() and s:
        return "numeric"
    if all(ch in ALPHANUMERIC for ch in s):
        return "alphanumeric"
    return "byte"


# ---------------------------------------------------------------------------
# Bit stream
# ---------------------------------------------------------------------------
def _chunk_bits(value, width):
    """`value` as `width` bits, most significant first."""
    return [(int(value) >> (width - 1 - i)) & 1 for i in range(width)]


def _payload(text, mode):
    """The coded characters of `text` in `mode`, without the header."""
    s = str(text)
    bits = []
    if mode == "numeric":
        if not s.isdigit():
            raise ValueError(tr("only digits go in the numeric mode of a QR code"))
        for i in range(0, len(s), 3):
            group = s[i:i + 3]
            bits += _chunk_bits(int(group), (0, 4, 7, 10)[len(group)])
    elif mode == "alphanumeric":
        values = [ALPHANUMERIC.index(ch) for ch in s]
        for i in range(0, len(values) - 1, 2):
            bits += _chunk_bits(values[i] * 45 + values[i + 1], 11)
        if len(values) % 2:
            bits += _chunk_bits(values[-1], 6)
    else:
        for byte in s.encode("utf-8"):
            bits += _chunk_bits(byte, 8)
    return bits


def _codewords(text, version, ecc, mode):
    """The data codewords of `text` in `version` at level `ecc`, padded as the standard says."""
    bits = _chunk_bits(_MODE_INDICATOR[mode], 4)
    bits += _chunk_bits(_text_length(text, mode), _count_bits(mode, version))
    bits += _payload(text, mode)
    room = data_codewords(version, ecc) * 8
    if len(bits) > room:
        raise ValueError(tr("the text does not fit in a QR code of version {version}")
                         .format(version=version))
    bits += [0] * min(4, room - len(bits))
    if len(bits) % 8:
        bits += [0] * (8 - len(bits) % 8)
    codes = [int("".join(str(b) for b in bits[i:i + 8]), 2) for i in range(0, len(bits), 8)]
    while len(codes) < room // 8:
        codes.append(_PAD_BYTES[len(codes) % 2])
    return codes


def _interleave(codes, version, ecc):
    """The codewords in the order they are written in the matrix: interleaved data, then
    interleaved error correction, as table 9 requires."""
    blocks = NUM_BLOCKS[ecc][version - 1]
    per_block = ecc_codewords(version, ecc) // blocks
    short = blocks - len(codes) % blocks
    short_len = len(codes) // blocks
    data, ec = [], []
    pos = 0
    for i in range(blocks):
        take = short_len + (1 if i >= short else 0)
        block = codes[pos:pos + take]
        pos += take
        data.append(block)
        ec.append(rs_remainder(block, rs_generator(per_block)))
    out = []
    for i in range(short_len + 1):
        for block in data:
            if i < len(block):
                out.append(block[i])
    for i in range(per_block):
        for block in ec:
            out.append(block[i])
    return out


def encode_blocks(text, ecc="M", version=None):
    """The data and error correction codewords of `text`, grouped per block.

    Not used to build a code - `encode` does that - but the blocks are what a repair of a damaged
    code works on, and what the example codewords of the standard are written as.
    """
    s = str(text)
    if not s.strip():
        raise ValueError(tr("a QR code needs text"))
    level = _check_ecc(ecc)
    mode = _mode_of(s)
    v = _check_version(version) if version else _pick(s, level, 1)[0]
    codes = _codewords(s, v, level, mode)
    blocks = NUM_BLOCKS[level][v - 1]
    per_block = ecc_codewords(v, level) // blocks
    short = blocks - len(codes) % blocks
    short_len = len(codes) // blocks
    out, pos = [], 0
    for i in range(blocks):
        take = short_len + (1 if i >= short else 0)
        block = codes[pos:pos + take]
        pos += take
        out.append((block, rs_remainder(block, rs_generator(per_block))))
    return mode, v, out


def _pick(text, ecc, min_version):
    """The smallest version that takes `text`, with the mode it is written in."""
    mode = _mode_of(text)
    for v in range(max(1, int(min_version)), MAX_VERSION + 1):
        if capacity(v, ecc, mode) >= _text_length(text, mode):
            return v, mode
    raise ValueError(tr("the text is too long for a QR code of version {max}")
                     .format(max=MAX_VERSION))


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------
def _finder(matrix, reserved, row, col, size):
    """A finder pattern with its separators: the three squares a reader looks for first."""
    for r in range(-4, 5):
        for c in range(-4, 5):
            y, x = row + r, col + c
            if not (0 <= y < size and 0 <= x < size):
                continue
            far = max(abs(r), abs(c))
            matrix[y, x] = far != 2 and far != 4
            reserved[y, x] = True


def _alignment(matrix, reserved, size, version):
    """The alignment patterns, which are left out where a finder pattern already stands."""
    coords = ALIGNMENT_COORDS[version - 1]
    if not coords:
        return                            # version 1 has no alignment pattern at all
    corners = {(coords[0], coords[0]), (coords[0], coords[-1]), (coords[-1], coords[0])}
    for row in coords:
        for col in coords:
            if (row, col) in corners:
                continue
            for r in range(-2, 3):
                for c in range(-2, 3):
                    matrix[row + r, col + c] = bool(max(abs(r), abs(c)) != 1)
                    reserved[row + r, col + c] = True


def _timing(matrix, reserved, size):
    """The two alternating lines that tell a reader how far a module is.

    They run between the separators of the finder patterns, and the alignment patterns that stand
    on them are drawn afterwards, so neither of the three is written over."""
    for i in range(8, size - 8):
        matrix[6, i] = matrix[i, 6] = (i % 2 == 0)
        reserved[6, i] = reserved[i, 6] = True


def _reserve_format(reserved, size):
    """The places of the format information, and the dark module under it."""
    for i in range(9):
        reserved[8, i] = reserved[i, 8] = True
    for i in range(8):
        reserved[8, size - 1 - i] = reserved[size - 1 - i, 8] = True


def _draw_format(matrix, size, ecc, mask):
    """The fifteen bits of the format information, twice, and the module that is always dark."""
    bits = format_information(ecc, mask)
    for i in range(6):
        matrix[i, 8] = bool((bits >> i) & 1)
    matrix[7, 8] = bool((bits >> 6) & 1)
    matrix[8, 8] = bool((bits >> 7) & 1)
    matrix[8, 7] = bool((bits >> 8) & 1)
    for i in range(9, 15):
        matrix[8, 14 - i] = bool((bits >> i) & 1)
    for i in range(8):
        matrix[8, size - 1 - i] = bool((bits >> i) & 1)
    for i in range(8, 15):
        matrix[size - 15 + i, 8] = bool((bits >> i) & 1)
    matrix[size - 8, 8] = True


def format_information(ecc, mask):
    """The fifteen format bits of level `ecc` and `mask`: BCH(15,5) with the mask of the standard."""
    data = (_ECC_FORMAT_BITS[_check_ecc(ecc)] << 3) | (int(mask) & 0b111)
    value = data << 10
    for i in range(14, 9, -1):
        if (value >> i) & 1:
            value ^= _FORMAT_GENERATOR << (i - 10)
    return ((data << 10) | value) ^ _FORMAT_MASK


def version_information(version):
    """The eighteen bits of the version information of `version`: BCH(18,6)."""
    v = _check_version(version)
    value = v << 12
    for i in range(17, 11, -1):
        if (value >> i) & 1:
            value ^= _VERSION_GENERATOR << (i - 12)
    return (v << 12) | value


def _draw_version(matrix, reserved, size, version):
    """The version information, which only version 7 and higher carry."""
    if version < 7:
        return
    bits = version_information(version)
    for i in range(18):
        bit = bool((bits >> i) & 1)
        a, b = size - 11 + i % 3, i // 3
        matrix[a, b] = matrix[b, a] = bit
        reserved[a, b] = reserved[b, a] = True


def _function_patterns(size, version):
    """The matrix with only the function patterns in it, and where they are."""
    matrix = np.zeros((size, size), dtype=bool)
    reserved = np.zeros((size, size), dtype=bool)
    for row, col in ((3, 3), (3, size - 4), (size - 4, 3)):
        _finder(matrix, reserved, row, col, size)
    _timing(matrix, reserved, size)
    _alignment(matrix, reserved, size, version)
    _reserve_format(reserved, size)
    _draw_version(matrix, reserved, size, version)
    return matrix, reserved


def _place_codewords(matrix, reserved, size, codewords):
    """The codewords in the zigzag of the standard: two columns at a time, from the right,
    turning around under the finder pattern at the bottom and going up again."""
    bits = []
    for code in codewords:
        bits += _chunk_bits(code, 8)
    index = 0
    upward = True
    right = size - 1
    while right >= 1:
        if right == 6:
            right = 5                     # the timing column is skipped, the pair moves on
        for step in range(size):
            y = size - 1 - step if upward else step
            for j in range(2):
                x = right - j
                if reserved[y, x]:
                    continue
                matrix[y, x] = bool(bits[index]) if index < len(bits) else False
                index += 1
        upward = not upward
        right -= 2


def _mask_grid(mask, size):
    """Where mask `mask` turns a module over (table 10); the module counts from the top left."""
    y = np.arange(size, dtype=int)[:, None]
    x = np.arange(size, dtype=int)[None, :]
    if mask == 0:
        pattern = (y + x) % 2 == 0
    elif mask == 1:
        pattern = y % 2 == 0
    elif mask == 2:
        pattern = x % 3 == 0
    elif mask == 3:
        pattern = (y + x) % 3 == 0
    elif mask == 4:
        pattern = (y // 2 + x // 3) % 2 == 0
    elif mask == 5:
        pattern = (y * x) % 2 + (y * x) % 3 == 0
    elif mask == 6:
        pattern = ((y * x) % 2 + (y * x) % 3) % 2 == 0
    else:
        pattern = ((y + x) % 2 + (y * x) % 3) % 2 == 0
    return np.broadcast_to(pattern, (size, size))


def _apply_mask(matrix, reserved, mask):
    """Mask `mask` over the data modules only; the function patterns are never masked."""
    out = matrix.copy()
    out[_mask_grid(mask, matrix.shape[0]) & ~reserved] ^= True
    return out


#: the eleven modules a reader can mistake for a finder pattern, with the quiet side first
_N3_PATTERNS = ((True, False, True, True, True, False, True, False, False, False, False),
                (False, False, False, False, True, False, True, True, True, False, True))


def _line_score(line):
    """The penalty of one row or column: the long runs of rule 1 and the patterns of rule 3."""
    score = 0
    run, previous = 1, line[0]
    for value in line[1:]:
        if value == previous:
            run += 1
        else:
            if run >= 5:
                score += 3 + (run - 5)
            run, previous = 1, value
    if run >= 5:
        score += 3 + (run - 5)
    row = tuple(bool(v) for v in line)
    for i in range(len(row) - 10):
        if row[i:i + 11] in _N3_PATTERNS:
            score += 40
    return score


def penalty(matrix):
    """The penalty of rule 1 to 4 of the standard; the mask with the least of it is chosen."""
    matrix = np.asarray(matrix, dtype=bool)
    size = matrix.shape[0]
    total = sum(_line_score(matrix[i]) + _line_score(matrix[:, i]) for i in range(size))
    # rule 2: every two by two block that is one colour, also where two such blocks overlap
    corners = np.stack((matrix[:-1, :-1], matrix[1:, :-1], matrix[:-1, 1:], matrix[1:, 1:]))
    total += 3 * int((corners == corners[0]).all(axis=0).sum())
    dark = int(matrix.sum())
    percent = 100.0 * dark / (size * size)
    return total + 10 * int(abs(percent - 50.0) / 5.0)


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------
def _build(text, ecc="M", min_version=1):
    """The matrix of the code of `text` and what it was made with."""
    s = str(text)
    if not s.strip():
        raise ValueError(tr("a QR code needs text"))
    level = _check_ecc(ecc)
    version, mode = _pick(s, level, min_version)
    size = matrix_size(version)
    codewords = _interleave(_codewords(s, version, level, mode), version, level)
    matrix, reserved = _function_patterns(size, version)
    _place_codewords(matrix, reserved, size, codewords)
    best, best_penalty, best_mask = None, None, 0
    for mask in range(8):
        trial = _apply_mask(matrix, reserved, mask)
        _draw_format(trial, size, level, mask)
        score = penalty(trial)
        if best_penalty is None or score < best_penalty:
            best, best_penalty, best_mask = trial, score, mask
    return best, {"version": version, "size": size, "ecc": level, "mode": mode,
                  "mask": best_mask, "penalty": best_penalty,
                  "data_codewords": data_codewords(version, level),
                  "ecc_codewords": ecc_codewords(version, level),
                  "blocks": NUM_BLOCKS[level][version - 1]}


def encode(text, ecc="M", min_version=1) -> np.ndarray:
    """The QR code of `text` as a matrix of modules: True is dark, False is light.

    The text is written in the most economical mode it allows - digits in the numeric mode, the
    characters of the alphanumeric set in that mode, everything else as UTF-8 - and in the
    smallest version that takes it at level `ecc`, which is one of `ECC_LEVELS` and "M" by
    default. `min_version` keeps the code at least that big, which is how a code is made to fill
    a face it was drawn on. Of the eight masks the one with the least penalty is chosen, so the
    printed code is the one a reader reads best.
    """
    return _build(text, ecc, min_version)[0]


def encode_info(text, ecc="M", min_version=1):
    """The matrix of the code of `text` with a dict of what it is: version, mode, mask, blocks.

    The dialog shows these numbers, because a maker judges a code by its version and by how much
    of it may be damaged, not by the bits in it.
    """
    matrix, info = _build(text, ecc, min_version)
    return matrix, info


def quiet_zone(matrix, quiet=QUIET_DEFAULT):
    """`matrix` in a frame of `quiet` light modules on every side, as the standard asks."""
    matrix = np.asarray(matrix, dtype=bool)
    band = max(0, int(quiet))
    if not band:
        return matrix.copy()
    return np.pad(matrix, band)


def describe(matrix, module) -> str:
    """What a code becomes at this module size: "Version 3, 29 x 29 modules, 46 x 46 mm"."""
    size = int(np.asarray(matrix).shape[0])
    side = size * float(module)
    return tr("Version {version}, {n} x {n} modules, {side} x {side} mm").format(
        version=version_of(size), n=size, side=f"{side:.0f}")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
#: the thinnest and thickest plate of a tag, the relief and the hole are those of a label plate
THICKNESS_MIN, THICKNESS_MAX = label_plate.THICKNESS_MIN, label_plate.THICKNESS_MAX
RELIEF_MIN, RELIEF_MAX = label_plate.RELIEF_MIN, label_plate.RELIEF_MAX
HOLE_MAX = label_plate.HOLE_MAX
#: the smallest caption that still reads and the largest that is not the real subject
CAPTION_MIN, CAPTION_MAX = 2.0, 20.0
#: the band of plate between the code and its caption, as a multiple of the module
CAPTION_GAP = 0.5
#: the module that is the default of the dialog: read from about a hand's length away
MODULE_START = 1.6

TAG_MODES = ("raised", "engraved")


def module_runs(matrix):
    """The dark modules of `matrix` per row, as (row, first column, count).

    A code is a grid of squares, but the squares of a row that are dark next to each other become
    one run, so the cross section of a version 10 code is a few hundred polygons instead of
    several thousand.
    """
    out = []
    for y, row in enumerate(np.asarray(matrix, dtype=bool)):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            out.append((y, int(start), int(stop - start)))
    return out


def module_rects(matrix, module=1.0):
    """The runs of `matrix` as rectangles (x0, y0, x1, y1), the code centred on the origin.

    The first row of a matrix is the top of the code, so the rows are counted downwards from
    above: what the matrix shows is what the tag shows, and a code is not mirrored.
    """
    matrix = np.asarray(matrix, dtype=bool)
    m = float(module)
    offset = -0.5 * matrix.shape[0] * m
    return [(offset + start * m, -offset - (y + 1) * m, offset + (start + count) * m,
             -offset - y * m) for y, start, count in module_runs(matrix)]


def qr_cross_section(matrix, module=MODULE_START):
    """The dark modules of `matrix` as one cross section, centred on the origin.

    `module` is the size of one module in millimetres, so the code is `n * module` millimetres on
    a side. The rectangles of the runs touch along whole edges, which is what a cross section of
    a grid wants: the union is exact and the area is the number of dark modules times the area of
    one module.
    """
    loops = [np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=float)
             for x0, y0, x1, y1 in module_rects(matrix, module)]
    if not loops:
        raise ValueError(tr("a QR code has no dark modules"))
    return mf.CrossSection(loops, mf.FillRule.NonZero)


def quiet_cross_section(matrix, module=MODULE_START, quiet=QUIET_FIT):
    """The code together with `quiet` light modules all round it, as one square cross section.

    A reader only finds where a code stops when the light band around it is there too, so this is
    the shape a code that goes on a face is measured with: the dark modules are what stands on the
    face, the band is what has to lie on it as well.
    """
    size = int(np.asarray(matrix).shape[0])
    half = 0.5 * (size + 2 * max(0, int(quiet))) * float(module)
    return mf.CrossSection([np.array(((-half, -half), (half, -half), (half, half), (-half, half)),
                                     dtype=float)], mf.FillRule.NonZero)


def _caption_rows(text, family, height):
    """The caption as the lines of letters label_plate writes: centred on x = 0, baseline on 0."""
    from . import fonts           # Qt: only here, this core is Qt-free
    rows = []
    for line in str(text).split("\n"):
        try:
            loops = fonts.text_loops(line, family, height)
        except Exception:
            loops = []
        if not loops:
            rows.append([])
            continue
        pts = np.concatenate([np.asarray(L, dtype=float) for L in loops])
        mid = 0.5 * float(pts[:, 0].max() + pts[:, 0].min())
        rows.append([np.ascontiguousarray(np.asarray(L, dtype=float) - np.array([mid, 0.0]))
                     for L in loops])
    return rows


def qr_tag(text, ecc="M", module=MODULE_START, thickness=2.0, relief=0.8, mode="raised",
           quiet=QUIET_DEFAULT, radius=2.0, hole=0.0, caption="", caption_height=4.0,
           family=None) -> list:
    """A printable QR code tag: the code on a plate, as the parts to print.

    The plate stands on `z = 0` and is centred on the origin. The code is `module` millimetres
    per module and `quiet` modules of plain plate lie around it - the quiet zone a reader needs to
    find where the code stops, and the margin of the plate at the same time. An engraved code keeps
    at least a cut width of plate at its edge, whatever the quiet zone says. `caption` is a line of
    letters in cap height `caption_height` under the code, so the tag says what it links to.
    A `hole` drills a round hole of that diameter above the code and makes the plate taller for
    it, so the tag hangs on a hook or a screw; `radius` rounds the corners of the plate.

    `mode` is "raised" or "engraved". A raised code stands `relief` millimetres on the plate and
    comes back as **two** parts, the plate and the code with its caption, so the code prints in a
    second colour; an engraved code is cut `relief` millimetres into the plate and comes back as
    **one** part, because a pocket is the material it is cut in. Every part is `(name, manifold)`.
    """
    t = float(thickness)
    if t < THICKNESS_MIN or t > THICKNESS_MAX:
        raise ValueError(tr("the thickness of a QR code tag must be {lo} to {hi} mm")
                         .format(lo=f"{THICKNESS_MIN:g}", hi=f"{THICKNESS_MAX:g}"))
    r = float(relief)
    if r < RELIEF_MIN or r > RELIEF_MAX:
        raise ValueError(tr("the relief of a QR code tag must be {lo} to {hi} mm")
                         .format(lo=f"{RELIEF_MIN:g}", hi=f"{RELIEF_MAX:g}"))
    if mode not in TAG_MODES:
        raise ValueError(tr("unknown QR code tag style {mode}").format(mode=mode))
    m = float(module)
    if m < MODULE_MIN or m > MODULE_MAX:
        raise ValueError(tr("the module of a QR code must be {lo} to {hi} mm")
                         .format(lo=f"{MODULE_MIN:g}", hi=f"{MODULE_MAX:g}"))
    zone = int(quiet)
    if zone < QUIET_MIN or zone > QUIET_MAX:
        raise ValueError(tr("the quiet zone of a QR code must be {lo} to {hi} modules")
                         .format(lo=QUIET_MIN, hi=QUIET_MAX))
    rad = float(radius)
    if rad < 0.0:
        raise ValueError(tr("the corner radius of a QR code tag may not be negative"))
    d = float(hole)
    if d < 0.0 or d > HOLE_MAX:
        raise ValueError(tr("the hole of a QR code tag must be 0 to {hi} mm")
                         .format(hi=f"{HOLE_MAX:g}"))
    if mode == "engraved" and r >= t - label_plate.ENGRAVE_ROOM:
        raise ValueError(tr("an engraving must leave {room} mm of plate under it")
                         .format(room=f"{label_plate.ENGRAVE_ROOM:g}"))
    matrix = encode(text, ecc)
    side = matrix.shape[0] * m
    q = zone * m                     # the quiet zone in millimetres, which is the margin too
    gap = CAPTION_GAP * m
    rects = module_rects(matrix, m)  # the code, centred on the origin
    lo = np.array([-0.5 * side, -0.5 * side])
    hi = np.array([0.5 * side, 0.5 * side])

    # the caption under the code; one that is empty, or draws nothing, leaves the tag by itself
    loops = []
    cap = str(caption or "")
    if cap.strip():
        from . import fonts           # Qt: only here, this core is Qt-free
        face = str(family or fonts.default_family())
        if not face:
            raise ValueError(tr("No font found for the text."))
        h = float(caption_height)
        if h < CAPTION_MIN or h > CAPTION_MAX:
            raise ValueError(tr("the caption height of a QR code tag must be {lo} to {hi} mm")
                             .format(lo=f"{CAPTION_MIN:g}", hi=f"{CAPTION_MAX:g}"))
        rows = _caption_rows(cap, face, h)
        # the lines stacked under each other, 1.4 cap heights from baseline to baseline
        loops = [np.ascontiguousarray(L + np.array([0.0, -i * label_plate.LINE_SPACING * h]),
                                      dtype=float)
                 for i, row in enumerate(rows) for L in row]
    if loops:
        pts = np.concatenate(loops)
        # the top of the caption hangs `gap` under the code, and then everything is centred
        shift = np.array([0.0, -0.5 * side - gap - float(pts[:, 1].max())])
        loops = [np.ascontiguousarray(L + shift, dtype=float) for L in loops]
        lo = np.minimum(lo, pts.min(axis=0) + shift)
        hi = np.maximum(hi, pts.max(axis=0) + shift)
    mid = 0.5 * (lo + hi)
    wide, deep = float(hi[0] - lo[0]), float(hi[1] - lo[1])

    # the plate: the code and its caption with the quiet zone all round. An engraving is cut into
    # the plate, so it wants a wall at its edge too: a quiet zone of nought leaves a cut width of
    # plate round the pocket instead of cutting it open. A hole lies in a band of its own above the
    # code, and that band is never thinner than a cut, so the hole keeps a whole wall round it. The
    # plate grows upwards for the hole, so the code stays exactly where it was.
    margin = max(q, label_plate.CUT_MARGIN) if mode == "engraved" else q
    length, depth = wide + 2.0 * margin, deep + 2.0 * margin
    band = max(q, label_plate.CUT_MARGIN)
    y_hole = 0.5 * deep + band + 0.5 * d
    if d > 0.0:
        grow = 2.0 * band + d - margin
        length, depth = max(length, d + 2.0 * band), depth + grow
        # a corner radius that eats the whole top side rounds the band away and cuts the hole open,
        # so the top keeps a flat piece as wide as the hole with a cut of plate all round it
        rad = min(rad, 0.5 * (length - d - 2.0 * label_plate.CUT_MARGIN))
    plate = mf.Manifold.extrude(enclosure.rounded_rect(length, depth, rad), t)
    if d > 0.0:
        plate = plate.translate((0.0, 0.5 * grow, 0.0))

    # the ink: the modules of the code and the letters of the caption, together on one place
    shape = mf.CrossSection(
        [np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=float) - mid
         for x0, y0, x1, y1 in rects]
        + [np.ascontiguousarray(L - mid, dtype=float) for L in loops], mf.FillRule.NonZero)
    drill = mf.Manifold.cylinder(t + 2.0 * label_plate.CUT_MARGIN, 0.5 * d, 0.5 * d,
                                 label_plate.SEGMENTS).translate(
        (0.0, y_hole, -label_plate.CUT_MARGIN)) if d > 0.0 else None
    if mode == "raised":
        parts = [(tr("QR Code Tag"), plate),
                 (tr("QR Code"), mf.Manifold.extrude(shape, r).translate((0.0, 0.0, t)))]
    else:
        # the engraving is cut from the top face down, and past the top, so nothing is left
        tag = plate - mf.Manifold.extrude(shape, r + label_plate.CUT_MARGIN) \
            .translate((0.0, 0.0, t - r))
        parts = [(tr("QR Code Tag"), tag)]
    if drill is not None:
        # the screw goes through the plate, so the hole is plain all the way through
        parts = [(name, part - drill) for name, part in parts]
    return parts
