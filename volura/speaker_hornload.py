"""A horn-loaded PA top: a midbass on a straight rectangular horn and a driver on its waveguide.

Qt-free on purpose: the model, the cabinet and the curves are computed here and only drawn by
``speaker_sketch`` and the dialog, exactly as ``speaker_box``, ``speaker_horn`` and
``speaker_top`` do. :class:`Design` holds what the user asks for and :func:`response` the
curves of the finished top.

**Why a horn instead of a box.** The midbass of a PA top is a small driver with a low `Qts` and
a small `Vas`: an 8" or 10" with `Qts` around 0.2 and 30 litre of `Vas` wants a big vented box
to reach 60 Hz, which is more cabinet than a top may be. The same driver in a sealed or vented
box also has nothing holding the cone: its free-air resonance stands as a hump of several dB in
the low mids. A horn answers both, because the mouth loads the air directly instead of going
through the spring of a box: the cone is damped by the radiation, the hump is gone, and the
efficiency in the band the horn works in is several dB higher for the same watts. The price is
that the horn only works between its cutoff and the frequency where its mouth starts to beam,
which is exactly the band a crossover gives a midbass anyway.

**The model** is the one of ``speaker_horn`` for a front loaded horn: the sealed rear chamber
`Vrc` behind the cone, the small throat chamber `Vtc` in front of it, and the flare from the
throat `St` to the mouth `Sm` solved as Webster's chain of segments (`duct_chain`,
`cone_flow`, `mouth_flow`), with the radiation of the mouth and the image load of the room from
the same file. The horn of a top is *straight*: it runs from the driver baffle at the back to
the mouth in the front panel without a fold, so its walls are four flat boards that open
outwards and every angle in the cut list is the angle of the flare. The waveguide, the
compression driver, the crossover, the L-pad and the parts of the network are those of
``speaker_top``; only the woofer branch of a top is replaced by the horn of this file.

**The acoustic centre** of the midbass is not the front panel but the mouth plane of the horn
less the length of the horn: the sound of the cone has walked the whole flare before it leaves.
That is a third of a wavelength at the crossover for a horn of half a metre, so `centre_delay`
is folded into the sum of the two branches and shown in the summary, and the offset of the horn
driver is measured from the mouth plane as well.

**The time alignment** does not make the waveguide as long as the horn: a waveguide of half a
metre opens into a mouth as big as the front, and a horn-loaded top of one eight inch midbass
becomes a wardrobe of dead air. The waveguide is the normal one of ``speaker_top``, cut to
`waveguide_reach`: the length at which its mouth becomes the mouth of the horn it stands in, so
that it is never the reason the front of the cabinet has to grow. The plane of the narrow spread
then ends smaller than the rule asks and holds its angle from a higher frequency on
(`coverage_held`, which the summary says); a length the user typed wins over the reach and
`warnings` says what the front costs. The waveguide stands as far forward as it fits, its mouth
in the front plane, and the rest is a delay: `cd_delay_mm`
and `cd_delay_ms`, shown in the summary to set in the DSP and folded into the branch that lags,
so that the sum of the two branches is what the top plays once that delay is set. How big that
delay is does not come from the distance that is left between the two stands but from what the
two branches are apart at the crossover as this model plays them (`branch_delay`): the flow at
the mouth of the flare carries the time the sound walked the horn, the diaphragm of the horn
driver has a delay of its own near its resonance, and the crossover delays both branches by a
different amount. It can come out negative, and then it is the midbass that the DSP delays.
`time_align` off leaves the stand-off the user typed, as it was.

**The alignment** comes from the rules of ``speaker_horn`` and a search: `automatic` chooses the
cutoff `fc` and the length of the flare so that the band from `1.4 fc` to the crossover is as
flat as possible (see `align`), and fills `Vrc`, `Vtc` and `St` from them the way the rules of
part 2 do; `manual` takes what the user typed. `size` and `depth_max` are the cap on how big
the search may build the cabinet.

**The depth follows the horn**, because the horn is most of the box: a flare that is left to the
rules gets the length `pipe_length` asks for and the cabinet is built as deep as that horn needs.
`depth_max` only bounds the cabinet the search builds while it looks for a cutoff; it is the
depth the dialog starts with and not a depth that was asked for. Only a length or a depth the
user typed cuts the flare shorter than the rule wants, and `warnings` then says what it costs.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import boxgen
from . import speaker_box as sb
from . import speaker_horn as sh
from . import speaker_top as st
from .i18n import tr
from .speaker_drivers import Driver, holes_note
from .vector2d import Drawing, default_layer_names, VPath

RHO, C_AIR, P_REF = sb.RHO, sb.C_AIR, sb.P_REF
FREQ_TOP, SENS_VOLTS = st.FREQ_TOP, st.SENS_VOLTS

#: Hz, the low cutoff of the midbass horn and the range the dialog allows: a top is crossed
#: around 500 to 1500 Hz, so its horn is a midbass horn and not a bass horn
FC_DEFAULT, FC_MIN, FC_MAX = 110.0, 45.0, 250.0
#: mm, the length of the flare of a top and the range the dialog allows: a top is carried by
#: one hand, so a horn longer than this is a bass cabinet and not a top
LENGTH_DEFAULT, LENGTH_MIN, LENGTH_MAX = 0.0, 200.0, 900.0
#: mm, how deep the cabinet the automatic alignment searches within may be (0 = no cap): the
#: size cap of the dialog, because the length of the horn is most of the depth of the box. It is
#: what the field starts with and not a depth that was asked for, so it bounds the search but
#: does not cut the flare shorter than the rules ask (see `Design.depth_asked`).
DEPTH_MAX_DEFAULT, DEPTH_MAX_MIN, DEPTH_MAX_MAX = 550.0, 300.0, 1200.0
#: %, how big the mouth is: 100 % is the mouth that `speaker_horn._mouth_ideal` calls matched
#: for `fc`, and a midbass wants more than that. The matched mouth is small at the hundreds of
#: hertz where a midbass works, so the flare ends in the near field of its own mouth: the
#: quarter wave of the flare rings with little damping and the band above `fc` is a series of
#: peaks. A mouth two or three times the matched one is a lower pipe resonance and a mouth that
#: is large where the branch still works, and that is what real midbass horns have.
MOUTH_SIZE, MOUTH_SIZE_MIN, MOUTH_SIZE_MAX = 220.0, 100.0, 400.0
#: the throat area is Sd / compression; a midbass horn is a gentle one, because a horn that
#: compresses the cone area hard is a compression driver and not a midbass
COMPRESSION, COMPRESSION_MIN, COMPRESSION_MAX = 1.8, 1.2, 3.5
#: mm, the wood between the mouth of the horn and the edge of the front panel
MOUTH_EDGE, MOUTH_EDGE_MIN, MOUTH_EDGE_MAX = 40.0, 20.0, 150.0
#: mm, the band of the front panel the waveguide and the horn driver get above the mouth
WG_BAND, WG_BAND_MIN, WG_BAND_MAX = 220.0, 120.0, 400.0
#: how the chambers and the flare of the midbass are chosen
ALIGNS = ("automatic", "manual")
ALIGN_LABELS = {"automatic": tr("Automatic"), "manual": tr("Manual")}
#: multiples of `fc`: the band over which `align` measures the flatness, and the factor the
#: corner of a horn may stand above the `fc` it was asked for (the `FC_TOL` of part 2)
BAND_LO, FC_TOL = 1.5, sh.FC_TOL
#: the flare is a tube as well as a horn: its quarter wave rings at `c / 4 L`, and a midbass
#: horn that is too short for its cutoff has that ring right in the middle of its band. The
#: rules make the flare at least as long as `PIPE_FACTOR` times the wavelength of `fc`, which
#: pushes the ring under the band, and `align` may still make it longer. `pipe_length` is that
#: length, and the rules and `warnings` both use it so that they cannot disagree.
PIPE_FACTOR = 1.25
#: the number of cutoffs and lengths `align` compares, and the weights of its score: a lower
#: corner is worth `REACH_GAIN` dB per extra octave of band, every dB of ripple in the band
#: costs `RIPPLE_PENALTY`, and every tenth of the `fc` by which the corner of the finished horn
#: stands above what was asked for costs `CORNER_PENALTY`
ALIGN_FCS, ALIGN_LENGTHS, ALIGN_POINTS = 4, 4, 41
ALIGN_SHORT, ALIGN_LONG = 0.6, 1.4
REACH_GAIN, RIPPLE_PENALTY, CORNER_PENALTY = 0.6, 1.2, 8.0
#: Hz, the top of the band the duct of a midbass horn is resolved for; part 2 resolves a bass
#: horn to 300 Hz, but this one is crossed an octave or two higher
SEG_TOP_MID = 2000.0
#: millimetres of free air between the midbass and the boards of the rear chamber it stands in
PARTITION_CLEAR = 8.0
#: millimetres of board that also has to stand beside the motor of the midbass: the seat of the
#: driver lies against the throat plate, so this is the smallest chamber that can be built around
#: a motor, however small the tuning of the horn would like it
PART_MIN = 12.0


def _num(value, name: str) -> float:
    """A size as a float, or a ValueError with the name of the field in it."""
    return sb._num(value, name)


def align_label(alignment: str) -> str:
    """The name of an alignment in the current language."""
    return str(ALIGN_LABELS.get(alignment, ALIGN_LABELS["automatic"]))


def pipe_length(fc: float) -> float:
    """mm, the shortest flare of cutoff `fc` whose quarter wave rings under the band.

    A flare is a tube as well as a horn, and a tube rings at a quarter of its wavelength: a horn
    of `L` mm rings at `c / 4 L`. A midbass horn that is shorter than `PIPE_FACTOR` times the
    wavelength of `fc` has that ring in the middle of the band it has to cover. This is the one
    answer to "how short may a flare of `fc` be": the rules make an automatic flare at least this
    long, and `warnings` says what it costs when a typed length or an asked depth cuts it shorter.
    """
    return C_AIR * 1000.0 / (4.0 * PIPE_FACTOR * max(1.0, _num(fc, tr("Low cutoff"))))


class Design:
    """What the user asks for: the two drivers, the horn of the midbass, the waveguide and the
    crossover.

    Plain attributes so the dialog can bind a field to a widget, and the same units as
    everywhere in Volura: litres for `vtc` and `vrc`, millimetres for the lengths, m2 for the
    areas of the flare. A `fc`, `length`, `st`, `sm`, `vtc` or `vrc` of 0 means that `rules`
    fills it in, and `alignment="automatic"` lets `align` look for the cutoff and the length
    that fit the band and the size cap. `size` and `depth_max` are the cap on how big the
    cabinet it picks may be.
    """

    def __init__(self, driver: Driver, cd: st.CompressionDriver, count: int = 1,
                 wiring: str = "parallel", alignment: str = "automatic",
                 flare: str = "exponential", tau: float = sh.TAU,
                 compression: float = COMPRESSION, fc: float = FC_DEFAULT,
                 size: float = MOUTH_SIZE, length: float = LENGTH_DEFAULT,
                 depth_max: float = DEPTH_MAX_DEFAULT,
                 st_area: float = 0.0, sm: float = 0.0,
                 vtc: float = 0.0, vrc: float = 0.0, space: str = "half",
                 thickness: float = sb.THICKNESS, joints: str = "butt",
                 mouth_edge: float = MOUTH_EDGE, wg_band: float = WG_BAND,
                 th_h: float = st.TH_H, th_v: float = st.TH_V, f_ctrl: float = 0.0,
                 wg_length: float = 0.0, fx: float = 0.0, order: str = "LR4",
                 pad: float = 0.0, zobel: bool = True, cd_offset: float = 0.0,
                 time_align: bool = True,
                 thickness_wg: float = st.WALL_DEFAULT,
                 extra: float = 0.0, terminal: float = 70.0, free_space: bool = False,
                 bsc: bool = False, edge: str = "square", edge_r: float = 18.0,
                 recess: float = 0.0, power: float = 0.0, filters: bool = True,
                 hipass: float = 0.0, losses: bool = True, ql: float = 0.0,
                 service_panel: bool = True, show_driver: bool = True):
        self.driver = driver
        self.cd = cd
        self.count = int(count)
        self.wiring = wiring if wiring in ("parallel", "series") else "parallel"
        self.alignment = alignment if alignment in ALIGNS else "automatic"
        self.flare = flare if flare in sh.FLARES else "exponential"
        self.tau = _num(tau, tr("Flare shape"))
        self.compression = _num(compression, tr("Throat compression"))
        self.fc = _num(fc, tr("Low cutoff"))
        self.size = _num(size, tr("Mouth size"))
        self.length = _num(length, tr("Horn length"))
        self.depth_max = _num(depth_max, tr("Maximum depth"))
        self.st = _num(st_area, tr("Throat area"))
        self.sm = _num(sm, tr("Mouth area"))
        self.vtc = _num(vtc, tr("Throat chamber"))
        self.vrc = _num(vrc, tr("Rear chamber"))
        self.space = space if space in sh.SPACES else "half"
        self.thickness = _num(thickness, tr("Panel thickness"))
        self.joints = joints if joints in sb.JOINTS else "butt"
        self.mouth_edge = _num(mouth_edge, tr("Mouth margin"))
        self.wg_band = _num(wg_band, tr("Horn driver band"))
        self.th_h = st._angle(th_h, st.TH_H, st.TH_H_MIN, st.TH_H_MAX)
        self.th_v = st._angle(th_v, st.TH_V, st.TH_V_MIN, st.TH_V_MAX)
        self.f_ctrl = _num(f_ctrl, tr("Pattern frequency"))
        self.wg_length = _num(wg_length, tr("Waveguide length"))
        self.fx = _num(fx, tr("Crossover frequency"))
        self.order = order if order in st.ORDERS else "LR4"
        self.pad = _num(pad, tr("Attenuation"))
        self.zobel = bool(zobel)
        self.cd_offset = _num(cd_offset, tr("Driver offset"))
        self.time_align = bool(time_align)
        self.thickness_wg = _num(thickness_wg, tr("Wall"))
        self.extra = _num(extra, tr("Bracing"))
        self.terminal = _num(terminal, tr("Terminal plate"))
        self.free_space = bool(free_space)
        self.bsc = bool(bsc)
        self.edge = edge if edge in st.EDGES else "square"
        self.edge_r = _num(edge_r, tr("Edge"))
        self.recess = _num(recess, tr("Front recess"))
        self.power = _num(power, tr("Power"))
        self.filters = bool(filters)
        self.hipass = _num(hipass, tr("High-pass"))
        self.losses = bool(losses)
        self.ql = _num(ql, "Ql")
        self.service_panel = bool(service_panel)
        self.show_driver = bool(show_driver)

    # ------------------------------------------------------------- the settings

    @property
    def power_used(self) -> float:
        """The wattage the midbass is computed at: the wattage of the datasheet otherwise."""
        return self.power if self.power > 0 else max(0.0, float(self.driver.pe))

    @property
    def ql_used(self) -> float:
        """Ql of the chambers: the option, else the leakage of a normal wooden box."""
        return self.ql if self.ql > 0 else sb.QL_SEALED

    @property
    def fx_used(self) -> float:
        """Hz, the crossover frequency: the minimum of the horn driver, up to a round 100."""
        if self.fx > 0:
            return min(st.FX_MAX, max(st.FX_MIN, self.fx))
        if self.cd.f_min > 0:
            return min(st.FX_MAX, max(st.FX_MIN, 100.0 * math.ceil(self.cd.f_min / 100.0)))
        return st.FX_DEFAULT

    @property
    def f_ctrl_used(self) -> float:
        """Hz, how low the waveguide keeps its coverage: down to the crossover by default."""
        if self.f_ctrl > 0:
            return min(FREQ_TOP, max(st.F_CTRL_MIN, self.f_ctrl))
        return self.fx_used

    @property
    def hipass_used(self) -> float:
        """Hz, the subsonic filter; 0 = none. It stands in front of both branches.

        A front loaded horn keeps the cone loaded by its chamber at every frequency, so no
        filter is recommended by default; the user may still ask for one.
        """
        if not self.filters:
            return 0.0
        return self.hipass

    @property
    def depth_used(self) -> float:
        """mm, the depth the automatic alignment may not exceed; 0 = no cap."""
        if self.depth_max <= 0:
            return 0.0
        return min(DEPTH_MAX_MAX, max(DEPTH_MAX_MIN, self.depth_max))

    @property
    def depth_asked(self) -> bool:
        """whether the user asked a depth, as opposed to leaving the field the default it starts with.

        The depth of a top follows from its horn: the flare is most of the box, and a search that
        was told to keep the cabinet under the depth of an empty field would build a flare that is
        too short for its own cutoff. So the depth of the field is the bound of the search and not
        a request: only a depth that stands out from it cuts the flare shorter than the rules ask
        for, and 0 lets the horn decide how deep the box is. `warnings` has that one thing to say
        about it, and says it only then.
        """
        return self.depth_max > 0.0 and self.depth_used != DEPTH_MAX_DEFAULT

    @property
    def offset_used(self) -> float:
        """mm, how far behind the front the throat of the horn driver stands.

        The sound of the midbass has walked the whole flare before it leaves the mouth, so a horn
        driver at the front is that much earlier and the crossover fights itself: at 1600 Hz a
        flare of 350 mm is already a whole period. With `time_align` this is how far back the
        waveguide may at most go - as far as the horn reaches - and what it does not reach is made
        up by `cd_delay_mm`, which is measured on the two branches and not taken from this
        distance (`branch_delay`). Off, the distance the user typed stands, and `warnings` says
        what it costs.
        """
        if self.time_align:
            return min(st.OFFSET_MAX, max(0.0, self.length)
                       + (self.recess if self.recess > 0 else 0.0))
        return min(st.OFFSET_MAX, max(0.0, self.cd_offset))

    @property
    def wg_length_used(self) -> float:
        """mm, the length of the path the horn driver's waveguide takes; 0 is the length
        `speaker_top` gives a waveguide of this crossover.

        A real horn-loaded top keeps a normal waveguide. The mouth of its horn is already a metre
        in front of the driver of the other branch, and a waveguide as long as that flare opens
        into a mouth as big as the front of the cabinet. So the length is left to `speaker_top`
        unless the user typed one, and what the time alignment still misses is a delay for the
        DSP and not a piece of plastic (`cd_delay_mm`).
        """
        if self.wg_length > 0:
            return min(st.LENGTH_MAX, max(st.LENGTH_MIN, self.wg_length))
        return 0.0

    @property
    def cd_depth_used(self) -> float:
        """mm, how far behind the front the waveguide and its driver really reach.

        The waveguide stands as far forward as it fits, with its mouth in the front plane, so this
        is the depth that the printed path, its throat plate and the body of the driver need
        together (`speaker_top._waveguide_depth`) - and never more than the alignment asks for.
        Without `time_align` the stand-off the user typed stands.
        """
        if not self.time_align:
            return self.offset_used
        return min(self.offset_used, st._waveguide_depth(_top_design(resolved(self), 0.0)))

    @property
    def cd_delay_mm(self) -> float:
        """mm, what the time alignment still has to make up with the DSP.

        The horn driver of a horn-loaded top is delayed instead of pushed back: the waveguide
        stands at the front and the DSP plays that branch `cd_delay_ms` later. How much is not
        the distance that is left between the two stands but what the two branches are really
        apart at the crossover, and the model knows more about that than the drawing does
        (`branch_delay`). It can come out negative, and then the midbass is the branch the DSP has
        to delay. Off, there is nothing to set and the typed stand-off is all there is.
        """
        if not self.time_align:
            return 0.0
        return branch_delay(self)

    @property
    def cd_delay_ms(self) -> float:
        """ms, the same delay as the DSP sets it: the millimetres over the speed of sound."""
        return self.cd_delay_mm / C_AIR

    def with_(self, **changes) -> "Design":
        """A copy with these attributes changed; what is 0 is still left for the rules."""
        out = Design(self.driver, self.cd,
                     **{k: getattr(self, _SET_FIELDS[k]) for k in _SET_FIELDS})
        for key, value in changes.items():
            setattr(out, key, value)
        return out


_SET_FIELDS = {
    "count": "count", "wiring": "wiring", "alignment": "alignment", "flare": "flare",
    "tau": "tau", "compression": "compression", "fc": "fc", "size": "size",
    "length": "length", "depth_max": "depth_max", "st_area": "st", "sm": "sm",
    "vtc": "vtc", "vrc": "vrc", "space": "space", "thickness": "thickness",
    "joints": "joints", "mouth_edge": "mouth_edge", "wg_band": "wg_band", "th_h": "th_h",
    "th_v": "th_v", "f_ctrl": "f_ctrl", "wg_length": "wg_length", "fx": "fx",
    "order": "order", "pad": "pad", "zobel": "zobel", "cd_offset": "cd_offset",
    "time_align": "time_align",
    "thickness_wg": "thickness_wg", "extra": "extra", "terminal": "terminal",
    "free_space": "free_space", "bsc": "bsc", "edge": "edge", "edge_r": "edge_r",
    "recess": "recess", "power": "power", "filters": "filters", "hipass": "hipass",
    "losses": "losses", "ql": "ql", "service_panel": "service_panel",
    "show_driver": "show_driver",
}


def clamp(design: Design) -> Design:
    """A copy with every size within what a top can be built from.

    The dialog clamps while typing, but a design from a setting or from a script may be off;
    nothing here may make the geometry, the network or the physics hang. A 0 stays a 0: it is
    the mark that `rules` has something to fill in.
    """
    d = design.with_()
    d.count = min(4, max(1, d.count))
    d.compression = min(COMPRESSION_MAX, max(COMPRESSION_MIN, d.compression))
    d.fc = min(FC_MAX, max(FC_MIN, d.fc)) if d.fc > 0 else 0.0
    d.size = min(MOUTH_SIZE_MAX, max(MOUTH_SIZE_MIN, d.size))
    d.length = min(LENGTH_MAX, max(LENGTH_MIN, d.length)) if d.length > 0 else 0.0
    d.st = min(0.5, max(1e-4, d.st)) if d.st > 0 else 0.0
    d.sm = min(2.0, max(1e-4, d.sm)) if d.sm > 0 else 0.0
    d.vtc = min(50.0, max(0.0, d.vtc))
    d.vrc = min(400.0, max(0.0, d.vrc))
    d.tau = min(sh.TAU_MAX, max(sh.TAU_MIN, d.tau))
    d.mouth_edge = min(MOUTH_EDGE_MAX, max(MOUTH_EDGE_MIN, d.mouth_edge))
    d.wg_band = min(WG_BAND_MAX, max(WG_BAND_MIN, d.wg_band))
    d.thickness = min(sb.THICKNESS_MAX, max(sb.THICKNESS_MIN, d.thickness))
    d.recess = min(sb.RECESS_MAX, max(0.0, d.recess))
    d.hipass = min(200.0, max(0.0, d.hipass))
    d.pad = min(st.PAD_MAX, max(0.0, d.pad))
    d.cd_offset = min(st.OFFSET_MAX, max(0.0, d.cd_offset))
    d.extra = min(200.0, max(0.0, d.extra))
    d.edge_r = max(0.0, d.edge_r)
    d.thickness_wg = min(st.WALL_MAX, max(st.WALL_MIN, d.thickness_wg))
    return d


# --------------------------------------------------------------------------
#  the two branches as the designs of the files they come from
# --------------------------------------------------------------------------


def _top_design(design: Design, cd_offset: float) -> st.Design:
    """The design as `speaker_top` knows it, with the stand-off of the horn driver given.

    The box fields of a top are those of its woofer, and this file does not have a woofer in a
    box: they are filled with the midbass and a sealed box of the rear chamber, so that the
    helpers of `speaker_top` that look at the group of woofers - the resistance the low pass is
    built on, the Zobel, the baffle step - get the driver they are about. The sound of that box
    is never asked about: the branch of the midbass is the horn below.
    """
    d = resolved(design)
    out = st.Design(d.driver, d.cd, count=d.count, wiring=d.wiring, box="sealed",
                    alignment="manual", qtc=sb.QTC_FLAT, vb=max(1.0, d.vrc), fb=0.0,
                    thickness=d.thickness, joints=d.joints, extra=d.extra,
                    terminal=d.terminal, free_space=d.free_space, power=d.power,
                    filters=d.filters, hipass=d.hipass, th_h=d.th_h, th_v=d.th_v,
                    f_ctrl=d.f_ctrl, length=d.wg_length_used, fx=d.fx, order=d.order,
                    pad=d.pad, zobel=d.zobel, cd_offset=cd_offset, space=d.space,
                    bsc=d.bsc, edge=d.edge, edge_r=d.edge_r, recess=d.recess)
    if d.wg_length_used <= 0.0:
        # the waveguide a top would have, as long as the horn carries it and no further
        out.length = min(float(st.waveguide(out)["L"]), waveguide_reach(d))
    return out


def waveguide_reach(design: Design) -> float:
    """mm, the longest waveguide that still stands in the mouth of the midbass horn.

    `speaker_top` gives both planes of a waveguide one length and lets every plane open to its
    own angle over all of it, so the plane of the wide spread ends as much wider than its rule
    as the other plane needed length: a 90 x 60 spread at a crossover of 1600 Hz ends on a mouth
    of 457 mm, and in a horn-loaded top the front grows with it while the horn of an eight inch
    midbass is 300 mm wide - a wardrobe of air beside the horn that breathes with neither branch.
    So the waveguide of a top here stands in the mouth of the horn: it is as long as the plane of
    the wide spread needs to reach that mouth, and the plane of the narrow spread ends smaller
    than its rule asks and holds its angle from a higher frequency on (`coverage_held`). A
    length the user typed is never argued with; `warnings` then says what the front cost.
    """
    d = resolved(design)
    return st.rule_length(0.5 * max(1.0, d.cd.exit_mm), d.th_h, math.sqrt(max(1e-6, d.sm)))


def _held(wg: dict) -> tuple:
    """(Hz, degrees) of the plane that is the last to hold its angle."""
    fh = st.KEELE / (max(1e-3, wg["mouth_w"] * 1e-3) * wg["th_h"])
    fv = st.KEELE / (max(1e-3, wg["mouth_h"] * 1e-3) * wg["th_v"])
    return (fh, wg["th_h"]) if fh >= fv else (fv, wg["th_v"])


def coverage_held(design: Design) -> float:
    """Hz, the frequency from which both planes of the waveguide really hold their angle.

    The Keele rule of `speaker_top.mouth_width` turned back: a mouth of `w` metres holds `t`
    degrees from `KEELE / (w t)` Hz on. A waveguide that ends on its rule in both planes holds
    both angles from the frequency the pattern was asked for; one that was shortened to stand in
    the mouth of the horn holds the angle of the wide spread from lower still and the other one
    from higher, and that is the price of staying the size of the horn.
    """
    wg = st.waveguide(top_design(design))
    return _held(wg)[0]


def top_design(design: Design) -> st.Design:
    """The design as `speaker_top` knows it: the waveguide, the driver and the crossover.

    The horn driver stands behind the front for as far as its waveguide reaches
    (`cd_depth_used`); the rest of the distance the alignment asks for is a delay and rides on
    the branch in `cd_pressure`, not on the geometry.
    """
    d = resolved(design)
    return _top_design(d, d.cd_depth_used)


def _section(design: Design) -> dict:
    """The cross section of the top: what the mouth, the waveguide and the row of midbasses ask
    for, before the length of the horn and the depth of the room behind it are known.

    The width and the height of the front depend only on the horn, the waveguide and the drivers,
    never on the chambers; `cabinet` turns them into a box and the rear chamber of `_partition`
    stands inside them. They are computed here once so the cabinet and the chamber cannot drift
    apart.
    """
    d = resolved(design)
    mouth = math.sqrt(max(1e-6, d.sm)) * 1000.0
    throat = math.sqrt(max(1e-5, d.st)) * 1000.0
    wg = st.waveguide(top_design(d))
    cw, ch = float(wg["mouth_w"]), float(wg["mouth_h"])
    band = max(d.wg_band, ch + 2.0 * d.mouth_edge)
    n = max(1, int(d.count))
    od = sb._driver_od(d.driver)
    pitch = max(1.0, od) + 2.0 * sb.BAFFLE_MARGIN
    across = 0.0 if n == 1 else (n - 1) * pitch + od + 2.0 * sb.BAFFLE_MARGIN
    t = float(d.thickness)
    # the chamber is as wide as the row of motors plus the free air beside them and the board of
    # its own walls outside that; `PART_MIN` is the least wood that can stand beside a motor
    part_w = (n - 1) * pitch + od + 2.0 * (PARTITION_CLEAR + PART_MIN)
    # the rear chamber has to stand between the side walls with a board of its own on each side,
    # and its top board under the lid, so it asks for a little more room than the drivers alone.
    # That room is asked of the cabinet always, also when the horn or the waveguide is what makes
    # the front big: a motor that does not fit the box the horn gives it makes the cabinet grow
    # instead of eating a wall, and `warnings` says what the growth costs.
    base = max(mouth, cw, across)
    below = max(d.mouth_edge, 0.5 * od + sb.BAFFLE_MARGIN - 0.5 * mouth)
    y_mouth = below + 0.5 * mouth
    bw = base + 2.0 * d.mouth_edge
    bh = below + mouth + band
    bw = max(bw, part_w + 4.0 * t)
    bh = max(bh, y_mouth + 0.5 * od + PARTITION_CLEAR)
    return {"mouth": mouth, "throat": throat, "cw": cw, "ch": ch, "band": band, "n": n,
            "od": od, "pitch": pitch, "across": across, "part_w": part_w, "bw": bw,
            "front": base + 2.0 * d.mouth_edge,
            "below": below, "bh": bh,
            "y_mouth": y_mouth, "y_cd": below + mouth + 0.5 * band}


def _partition(design: Design) -> dict:
    """The sealed rear chamber the midbass really stands in, as the litres it holds and the boards
    that close it.

    The horn wants the chamber of the rules, but a chamber that small cannot hold the motor: the
    magnet is `speaker_box.DRIVER_CLEAR` from any board and the frame disc is `PARTITION_CLEAR`
    from the side walls, and `PART_MIN` of board has to stand beside the disc for those walls to
    be wood at all. So the chamber is a box against the back of the throat plate that is at least
    that deep and that wide, with the bottom panel of the cabinet as its floor and the throat plate
    as its front. When the rules ask for more air than that box holds, the box is simply made
    deeper, and the curves are the curves of the air that is really there - never less than the
    rules, never less than the motor needs.

    A cabinet that is too narrow to close around that box gets no box at all: `cabinet` then leaves
    the drivers in the free air of the horn and the volume of the rules stands in `air_volume`,
    because a driver that eats a wall is not a cabinet and the litres beside it are not dead air.
    """
    d = resolved(design)
    s = _section(d)
    t = float(d.thickness)
    od = max(1.0, s["od"])
    n = s["n"]
    clear = PARTITION_CLEAR
    w = s["part_w"]
    z1 = s["y_mouth"] + 0.5 * od + clear          # the top board stands here
    h = max(1.0, z1 - t)                          # the bottom panel is the floor of the chamber
    area = max(1.0, w) * h
    disp = sb.driver_displacement(d.driver) * n
    motor = max(0.0, float(d.driver.depth)) + sb.DRIVER_CLEAR
    tuned = float(d.vrc)                          # the chamber the horn is tuned for
    depth = max(motor, (tuned + disp) * 1e6 / area)
    gross = area * depth * 1e-6
    net = gross - disp
    return {"w": w, "h": h, "depth": depth, "gross": gross, "net": net, "disp": disp,
            "tuned": tuned, "motor_net": motor * area * 1e-6 - disp,
            "forced": motor * area * 1e-6 - disp > tuned + 1e-9,
            "center_x": 0.5 * s["bw"], "z0": t, "z1": z1,
            "y0": 2.0 * t + float(d.length)}


def horn_design(design: Design) -> sh.Design:
    """The midbass branch as `speaker_horn` knows it: a front loaded horn, straight.

    The filters of part 2 stay off: the subsonic filter of the top stands in front of the
    crossover and so in front of both branches, and the low-pass of a sub is the crossover
    itself here. The midbass stands in the rear chamber that is really built, not in the chamber
    of the rules: that is the air the cone breathes, so the curves of the branch are the curves
    of the box.
    """
    d = resolved(design)
    return sh.Design(d.driver, count=d.count, wiring=d.wiring, horn="front", fc=d.fc,
                     size=d.size, flare=d.flare, tau=d.tau, compression=d.compression,
                     st=d.st, sm=d.sm, length=d.length, vtc=d.vtc,
                     vrc=_partition(design)["net"],
                     space=d.space, thickness=d.thickness, joints=d.joints,
                     mouth_edge=d.mouth_edge, power=d.power, filters=False, hipass=0.0,
                     lowpass=0.0, losses=d.losses, ql=d.ql,
                     service_panel=d.service_panel, show_driver=d.show_driver,
                     terminal=d.terminal)


def _length_cap(design: Design) -> float:
    """mm, the longest flare that still fits the depth of `depth_used`.

    The front panel, the baffle the cone sits on and the room the motor needs behind that baffle
    are not part of the flare, and the rear chamber has to be at least as deep as the motor is
    long. What is left of the depth is the horn. `align` bounds the cabinets it searches with
    this; `rules` cuts the flare with it only when the depth was asked for (`depth_asked`), and
    not with the depth of a field the user never touched.
    """
    d = clamp(design)
    room = max(0.0, float(d.driver.depth)) + sb.DRIVER_CLEAR
    return max(0.0, d.depth_used - 2.0 * d.thickness - room)


def rules(design: Design) -> dict:
    """The sizes of the midbass horn, as a dict that `resolved` fills the design from.

    The rules of part 2 with the numbers of a top, and written here instead of calling
    `speaker_horn.rules`, because that one clamps the cutoff to what a *bass* horn is asked to
    reach and a midbass cutoff of 150 Hz would quietly come back as 120:

    * the mouth is `MOUTH_IDEAL` per cent of the matched piston of `fc` (`speaker_horn.
      _mouth_ideal`) times `size`, never smaller than a fifth of the throat over;
    * the throat is the cone area divided by the compression - a midbass horn is never tapped,
      so the cone sits at the throat itself;
    * the length is the longer of the two a midbass needs: the one at which an exponential
      between those areas has its cutoff on `fc`, and `pipe_length`, the quarter wave that keeps
      the ringing of the flare under the band. Both are cut by `LENGTH_MAX`, and by the depth
      only when the user asked one (`depth_asked`); when the length is cut, the cutoff of the
      flare that is built stands higher than `fc` and `warnings` says so;
    * the throat chamber is the room the cone and its spider need, and the rear chamber the one
      that stands the resonance of Keele on `fc` (`speaker_horn.rear_chamber`).
    """
    d = clamp(design)
    g = sb.group(d.driver, d.count, d.wiring)
    load = float(sh.SPACES.get(d.space, sh.SPACES["half"])["load"])
    fc = d.fc if d.fc > 0 else FC_DEFAULT
    mouth_ideal = sh._mouth_ideal(fc, load)
    sm = d.sm if d.sm > 0 else max(1e-4, sh.MOUTH_IDEAL * d.size / 100.0 * mouth_ideal)
    st = d.st if d.st > 0 else max(1e-5, g["sd"] / max(1.0, d.compression))
    sm = max(sm, 1.2 * st)
    length = d.length
    if length <= 0.0:
        # long enough that the cutoff of the flare itself stands under `fc`, and long enough
        # that the quarter wave of the flare stands under the band the branch has to cover
        length = pipe_length(fc)
        if sm > st:
            length = max(length, C_AIR * math.log(sm / st) / (4.0 * math.pi * fc) * 1000.0)
        if d.depth_asked:
            cap = _length_cap(d)
            if cap > 0.0:
                length = min(length, cap)
    length = min(LENGTH_MAX, max(LENGTH_MIN, length))
    need = max(sh.VTC_MIN, g["sd_one"] * (max(0.0, float(d.driver.xmax)) + sh.VTC_CLEAR_MM))
    vtc = d.vtc if d.vtc > 0 else need
    vrc = d.vrc if d.vrc > 0 else sh.rear_chamber(d.driver, fc, d.count, d.wiring)
    out = d.with_(fc=fc, st=st, sm=sm, length=length, vtc=vtc, vrc=vrc)
    return {"fc": fc, "st": st, "sm": sm, "length": length, "vtc": vtc, "vrc": vrc,
            "mouth_ideal": mouth_ideal,
            "f_hc": C_AIR * st / (2.0 * math.pi * max(1e-6, vtc) / 1000.0),
            "f_pipe": C_AIR / (4.0 * max(1.0, length) / 1000.0),
            "air": sh.flare_volume(out, 0.0, length)}


def _sizes(design: Design) -> Design:
    """The design with everything `rules` fills in filled in, and no search.

    `resolved` is this plus the search; the search itself needs a design of which the sizes are
    filled in for every candidate, so it works with this one and cannot call itself.
    """
    d = clamp(design)
    r = rules(d)
    return d.with_(fc=r["fc"], st=r["st"], sm=r["sm"], length=r["length"],
                   vtc=r["vtc"], vrc=r["vrc"])


def _filled(design: Design, fc: float = 0.0, length: float = 0.0) -> sh.Design:
    """The midbass horn of a candidate of `align`, filled in and ready for the chain."""
    d = clamp(design)
    d = d.with_(fc=fc if fc > 0.0 else d.fc, length=length if length > 0.0 else d.length)
    return horn_design(_sizes(d))


def band_score(freqs, spl, fc: float, fx: float) -> tuple:
    """`(score, plateau, ripple, corner)` of one curve over the band of the branch.

    The band of a midbass horn starts above its own cutoff - below `BAND_LO` times `fc` the
    curve is still falling towards it - and ends at the crossover. `plateau` is the mean level
    of that band, `ripple` the wave it makes around the mean and `corner` the frequency where
    the curve first comes up to 3 dB under that level, sought from the bottom of the curve up
    (`speaker_horn._low_edge`): the corner of a horn that cannot reach the `fc` it was asked
    for is the reason the score punishes it.

    The level of the band is not part of the score: the pad brings every branch to the level of
    the horn driver, so what a candidate has to win with is the shape of its band and how far
    down it reaches, not how loud it is.
    """
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    y = np.asarray(spl, dtype=float)
    inside = np.flatnonzero((f >= BAND_LO * fc) & (f <= fx))
    if y.size == 0 or not len(inside):
        return -1e18, 0.0, 0.0, 0.0
    band = y[inside]
    plateau = float(np.mean(band))
    ripple = float(np.max(band) - np.min(band))
    corner = sh._low_edge(f, y, int(inside[-1]), plateau, 3.0)
    score = -RIPPLE_PENALTY * ripple
    score -= CORNER_PENALTY * max(0.0, corner / max(1.0, BAND_LO * fc) - FC_TOL)
    return score, plateau, ripple, corner


def _branch(hd: sh.Design, freqs, power: float = 1.0) -> dict:
    """The midbass branch at `power` watts over `freqs`, for a horn that is filled in already.

    The same loop as `speaker_horn.response`, but for a midbass horn: the chain of segments is
    resolved up to `SEG_TOP_MID` and not up to the 300 Hz of a bass horn, because this branch
    is crossed an octave or two higher and its curves have to be right there. The filters stay
    off: the subsonic filter of the top stands in front of the crossover, and the low pass of
    the crossover is part of the network of `speaker_top`.
    """
    f = np.maximum(np.atleast_1d(np.asarray(freqs, dtype=float)), 0.1)
    mat, _ = sh.duct_chain(hd, f, f_top=SEG_TOP_MID)
    ud, p_drive, zload = sh.cone_flow(hd, f, max(0.0, float(power)), filtered=False, mat=mat)
    u_duct = sh.duct_flow(hd, p_drive, f, mat)
    u_mouth = sh.mouth_flow(hd, p_drive, f, mat)
    w = 2.0 * np.pi * f
    e = sb.group(hd.driver, hd.count, hd.wiring)
    s_drive = sh.horn_duct(hd, f_top=SEG_TOP_MID)[0][0]
    return {"freqs": f, "spl": sh.pressure_at(hd.space, u_mouth, f),
            "excursion_mm": math.sqrt(2.0) * np.abs(ud) / (w * e["sd"]) * 1000.0,
            "mouth_ms": math.sqrt(2.0) * np.abs(u_mouth) / max(1e-9, hd.sm),
            "throat_ms": math.sqrt(2.0) * np.abs(u_duct) / max(1e-9, s_drive),
            "impedance": sb.impedance(e, sh._filters(hd), f, zload),
            "cone": ud, "mouth_flow": u_mouth, "duct_flow": u_duct, "load": zload}


def horn_curves(design: Design, freqs=None, power: float = 1.0) -> dict:
    """The midbass horn of this top on its own, at `power` watts over `freqs`."""
    f = frequencies() if freqs is None else np.atleast_1d(np.asarray(freqs, dtype=float))
    return _branch(horn_design(design), f, power)


def align(design: Design) -> Design:
    """The design with the cutoff and the horn length the search picks.

    `fc` runs from a little above `fs` - below it `rear_chamber` needs a chamber bigger than
    `Vas` for every Hz, so no corner down there can be held - to a `BAND_LO` under the
    crossover, and for every cutoff the length runs around the length the rules ask for, from
    `ALIGN_SHORT` to `ALIGN_LONG` times it and never over `_length_cap`, so that the search does
    not compare cabinets of two metres. The candidates are compared with `band_score` and
    `REACH_GAIN` dB per extra octave of band, so the search trades a lower corner against the
    ripple a short horn makes. The chambers, the throat and the mouth of every candidate come
    from the rules, so what is searched is the pair (`fc`, length) that the rules turn into an
    alignment.

    A horn that is left to the search never comes back shorter than the rules ask for: the depth
    of `_length_cap` bounds the cabinets the search compares, while the cabinet of the alignment
    that won is built as deep as the horn it won needs (`cabinet`). Only a typed length, or a
    depth the user asked for (`depth_asked`), cuts the flare shorter, and `warnings` tells what
    that costs.

    A design that already has both numbers is returned as it is: `automatic` asks the search
    once, when the user has not typed a cutoff or a length yet, and every curve, panel and hole
    after that works with the alignment that was picked.
    """
    d = clamp(design)
    if d.fc > 0.0 and d.length > 0.0:
        return d
    fx = d.fx_used
    g = sb.group(d.driver, d.count, d.wiring)
    lo = max(FC_MIN, 1.05 * float(g["fs"]))
    hi = max(lo, min(FC_MAX, fx / BAND_LO))
    cap = _length_cap(d)
    f = np.logspace(math.log10(sb.BAND_LO), math.log10(2.0 * fx), ALIGN_POINTS)
    best, best_score = d, -1e18
    for fc in np.geomspace(lo, hi, max(1, ALIGN_FCS)):
        rule = max(LENGTH_MIN, rules(d.with_(fc=float(fc)))["length"])
        cap = _length_cap(d)
        full = min(LENGTH_MAX, rule * (ALIGN_LONG / ALIGN_SHORT))
        if cap > 0.0:
            full = min(full, cap)
        short = max(LENGTH_MIN, min(full, rule * ALIGN_SHORT))
        for length in np.geomspace(short, full, max(1, ALIGN_LENGTHS)):
            cand = d.with_(fc=float(fc), length=float(length), st=0.0, sm=0.0,
                           vtc=0.0, vrc=0.0)
            try:
                curves = _branch(_filled(cand, float(fc), float(length)), f, 1.0)
            except (ValueError, ZeroDivisionError, FloatingPointError):
                continue
            score, _plateau, _ripple, _corner = band_score(f, curves["spl"], float(fc), fx)
            score += REACH_GAIN * math.log2(max(1.0, fx / (BAND_LO * float(fc))))
            if score > best_score:
                best_score, best = score, cand
    best = best.with_(fc=best.fc if best.fc > 0.0 else lo,
                      length=best.length if best.length > 0.0 else LENGTH_MIN)
    if d.length <= 0.0 and not d.depth_asked:
        # what the search compared was bounded by the depth of the field, but a horn that was
        # left to the rules is not cut by it: the cabinet is made as deep as this horn needs
        best = best.with_(length=max(best.length, rules(best.with_(length=0.0))["length"]))
    return best


def resolved(design: Design) -> Design:
    """The design as it is built and plotted: everything the rules fill in, filled in.

    `automatic` asks `align` for the cutoff and the length as long as the user has not typed
    one of them; `manual` only fills what is missing. The result has no holes, so the geometry,
    the curves and the cut list all agree, and a design that comes back here a second time is
    not searched a second time.
    """
    d = clamp(design)
    if d.alignment == "automatic" and (d.fc <= 0.0 or d.length <= 0.0):
        d = align(d)
    return _sizes(d)


# --------------------------------------------------------------------------
#  the branches: what one volt at the terminals does at one metre
# --------------------------------------------------------------------------


def frequencies(count: int = 241):
    """Hz, the grid of the curves: the same third of an octave as part 1, up to 20 kHz."""
    return st.frequencies(count)


def spl_db(p) -> np.ndarray:
    """dB SPL of a complex pressure in pascal."""
    return 20.0 * np.log10(np.maximum(np.abs(p), 1e-30) / P_REF)


def centre_delay(design: Design) -> float:
    """mm, how far behind the front plane the acoustic centre of the midbass stands.

    The mouth of the horn is in the front panel and the cone at the back of the flare, so the
    sound of the cone has walked the whole length of the horn before it leaves: the acoustic
    centre is the mouth plane less the length of the flare. At the crossover of a top a horn of
    half a metre is already a third of a wavelength, which is why `network` delays the branch
    by it and `summary` shows it: the horn driver is often the one that is in time, and then it
    has to be played the other way round instead of the woofer of a normal top.
    """
    d = resolved(design)
    return max(0.0, d.length + (d.recess if d.recess > 0 else 0.0))


def baffle_width(design: Design) -> float:
    """mm, the width of the front the midbass radiates from: the mouth of its flare."""
    return math.sqrt(max(1e-6, _sizes(design).sm)) * 1000.0


def baffle_step(design: Design) -> float:
    """Hz, where the front of this top stops holding the midbass in front of it."""
    w = max(1.0, baffle_width(design)) / 1000.0
    return st.BAFFLE_STEP_K / w


def baffle_shelf(design: Design, freqs) -> np.ndarray:
    """The baffle step of a top that stands free, as the shelf of `speaker_top` computes it."""
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    wa = 2.0 * math.pi * baffle_step(design) / math.sqrt(2.0)
    s = 2j * math.pi * f
    return (s + wa) / (s + 2.0 * wa)


def _mid_bare(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt, before any delay the time alignment sets.

    `_branch` drives the cone from one watt, which is the voltage `sqrt(re_amp)` at the
    terminals of the group, so one volt is that flow divided by it - the motor's own electrical
    damping is already in the loop. The pressure of the flow at the mouth is the formula of
    `speaker_horn.pressure_at` without the absolute sign, so that the two branches can be added
    as waves and not as levels, and the delay of `centre_delay` rides on top of it.
    """
    d = resolved(design)
    f = np.maximum(np.atleast_1d(np.asarray(freqs, dtype=float)), 0.1)
    e = sb.group(d.driver, d.count, d.wiring)
    curves = _branch(horn_design(d), f, 1.0)
    u = np.asarray(curves["mouth_flow"], dtype=complex) / math.sqrt(max(e["re_amp"], 1e-3))
    images = float(sh.SPACES.get(d.space, sh.SPACES["half"])["images"])
    area = 4.0 * math.pi * sb.R_MIC / images
    p = 2j * np.pi * f * RHO * u / area
    if d.free_space:
        p = p * baffle_shelf(d, f)
    return p * np.exp(-2j * np.pi * f * centre_delay(d) / (1000.0 * C_AIR))


def mid_pressure(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt at the terminals of the midbass in its horn.

    The branch of `_mid_bare`, played late when the time alignment finds that the midbass is the
    one that is early: a DSP delays, it does not advance, so a delay that comes out negative on
    the horn driver (`cd_delay_mm`) is set here instead.
    """
    d = resolved(design)
    p = _mid_bare(d, freqs)
    if d.cd_delay_mm < 0.0:
        f = np.maximum(np.atleast_1d(np.asarray(freqs, dtype=float)), 0.1)
        p = p * np.exp(-2j * np.pi * f * -d.cd_delay_mm / (1000.0 * C_AIR))
    return p


def mid_impedance(design: Design, freqs) -> np.ndarray:
    """ohm (complex), the load the low pass of the crossover drives.

    The cone in its horn, not the cone in a box: the horn is what stands on the other side of
    the motor, and its mass-like load near the pipe resonance and its resistance in the passband
    are what makes a crossover for a horn-loaded top different from the same ladder on a
    woofer.
    """
    d = resolved(design)
    f = np.maximum(np.atleast_1d(np.asarray(freqs, dtype=float)), 0.1)
    return np.asarray(_branch(horn_design(d), f, 1.0)["impedance"], dtype=complex)


def _cd_bare(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt, before any delay the time alignment sets.

    `speaker_top.cd_pressure` for the waveguide that stands in the front of the horn, at the
    depth it really reaches. The offset is measured from the front plane, which here is the mouth
    plane of the horn.
    """
    d = resolved(design)
    return st.cd_pressure(_top_design(d, d.cd_depth_used), freqs)


def cd_pressure(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt at the terminals of the horn driver.

    The branch of `_cd_bare` with the delay of `cd_delay_mm` riding on top of it: the waveguide
    reaches that far behind the front and the DSP walks the rest of the distance, so the sum in
    `response` is what the top plays once that delay is set. A negative delay belongs to the
    other branch and is applied in `mid_pressure`.
    """
    d = resolved(design)
    p = _cd_bare(d, freqs)
    if d.cd_delay_mm > 0.0:
        f = np.maximum(np.atleast_1d(np.asarray(freqs, dtype=float)), 0.1)
        p = p * np.exp(-2j * np.pi * f * d.cd_delay_mm / (1000.0 * C_AIR))
    return p


_DELAYS: dict = {}

#: how many whole periods, on either side of the one the slope of the phase points at, are tried
#: for the delay of the two branches: the phase wraps every period and does not count them
PERIODS = 3


def _branch_key(design: Design) -> tuple:
    """What the two branches depend on: what the cabinet depends on, plus every parameter of
    both drivers that moves air."""
    d = resolved(design)
    return (_cabinet_key(d), repr(d.driver), repr(d.cd))


def branch_delay(design: Design) -> float:
    """mm, how much further the sound of one branch has to travel than that of the other.

    Not the distance between the two stands: the two branches are compared where they meet, at
    the crossover, and there the model knows three things the drawing does not. The flow at the
    mouth of the flare carries the time the sound walked the horn, so the midbass is later than
    its centre; the diaphragm of the horn driver is a resonance with a delay of its own; and a
    crossover is a delay in itself, of a different amount in each branch. So the two branches are
    put through `network`, at the frequencies around the crossover, and compared as waves.

    Their phase difference grows with the frequency and wraps around every period, so the phase
    at the crossover alone only says how far apart they are within one period. Which period it is
    shows in the slope of that phase across the band - the delay the two branches really are apart
    - and is checked on the one number that matters here: of the periods around it, the one under
    which the two branches add the most over the band is the one they are aligned by, because a
    period that is wrong opens a hole in the band again.

    Positive is a delay for the horn driver, negative one for the midbass: a DSP delays, it does
    not advance, so a negative number is set on the other branch. Like `cabinet`, this is solved
    once per design: the dialog asks for it on every curve it draws.
    """
    d = resolved(design)
    key = _branch_key(d)
    if key not in _DELAYS:
        _DELAYS[key] = _branch_delay(d)
    return _DELAYS[key]


def _branch_delay(d: Design) -> float:
    """mm, `branch_delay` for a design whose holes are already filled."""
    fx = d.fx_used
    rest = max(0.0, d.offset_used - d.cd_depth_used)   # what the drawing alone would say
    octaves = min(math.log2(min(st.PAD_TOP, 2.0 * fx) / fx),
                  math.log2(fx / max(st.PAD_LO, 0.5 * fx)))
    if not octaves > 0.0:
        # a crossover so far out of the band the two branches share that there is nothing to
        # measure: fall back on the distance that is left between the two stands
        return rest
    f = fx * np.geomspace(2.0 ** -octaves, 2.0 ** octaves, 121)   # odd: the middle one is fx
    i = len(f) // 2
    net = network(f, d, True)
    lo = _mid_bare(d, f) * SENS_VOLTS * net["h_lp"]
    hi = _cd_bare(d, f) * SENS_VOLTS * net["h_hp"]
    if d.order == "LR2":
        hi = -hi
    dphi = np.unwrap(np.angle(lo * np.conj(hi)))
    want = float(np.median(-np.gradient(dphi, 2.0 * np.pi * f)))
    seed = fx * want + dphi[i] / (2.0 * np.pi)
    if not np.isfinite(seed):
        return rest
    w = 2.0 * np.pi * f
    both = np.maximum(np.abs(lo) + np.abs(hi), 1e-30)
    best, best_score = rest, -1.0
    for k in range(int(round(seed)) - PERIODS, int(round(seed)) + PERIODS + 1):
        # the phase at the crossover fixes the delay within one period; which period it is shows
        # in how well the two branches add, because a wrong period is a hole in the band
        shifted = hi * np.exp(-1j * w * (2.0 * np.pi * k - dphi[i]) / (2.0 * np.pi * fx))
        score = float(np.median(np.abs(lo + shifted) / both))
        if score > best_score:
            best_score = score
            best = 1000.0 * C_AIR * (2.0 * np.pi * k - dphi[i]) / (2.0 * np.pi * fx)
    return float(best) if np.isfinite(best) else rest


def prefilter(freqs, design: Design) -> np.ndarray:
    """What the subsonic filter does; it stands in front of both branches, as in `speaker_top`."""
    return st.prefilter(freqs, top_design(design))


# --------------------------------------------------------------------------
#  the crossover
# --------------------------------------------------------------------------


#: how far around the crossover the two branches are compared, as a factor of the frequency:
#: the band they share, and the only one in which their levels may be asked to be equal
OVERLAP = 1.5


def overlap(design: Design) -> tuple:
    """Hz, the band around the crossover in which the levels of the two branches are compared."""
    fx = resolved(design).fx_used
    lo, hi = max(st.PAD_LO, fx / OVERLAP), min(st.PAD_TOP, OVERLAP * fx)
    return (st.PAD_LO, st.PAD_TOP) if hi <= lo else (lo, hi)


def mid_sensitivity(design: Design, lo: float = 0.0, hi: float = 0.0) -> float:
    """dB SPL at one metre of 2.83 V at the terminals of the midbass, in the band it shares.

    A horn has no flat midrange to take the median of: above the frequency where its mouth beams
    the curve falls away, and the level that matters for the attenuation of the horn driver is the
    one where the two branches overlap, which is the band around the crossover of `overlap`. The
    delay the DSP sets plays no part in a level, so the branch is taken as it leaves the horn.
    """
    d = resolved(design)
    if lo <= 0 or hi <= 0:
        lo, hi = overlap(d)
    f = np.geomspace(lo, hi, 61)
    return float(np.median(spl_db(np.abs(_mid_bare(d, f)) * SENS_VOLTS)))


def cd_sensitivity(design: Design, lo: float = 0.0, hi: float = 0.0) -> float:
    """dB SPL at one metre of 2.83 V at the terminals of the horn driver, in the band it shares.

    Not the figure of the datasheet: the waveguide loads the diaphragm and its own resonance sits
    in this band, so the level is the one of `_cd_bare`, the branch as it plays behind the
    waveguide that stands in the front of the horn and without the pad that is being looked for.
    """
    d = resolved(design)
    if lo <= 0 or hi <= 0:
        lo, hi = overlap(d)
    f = np.geomspace(lo, hi, 61)
    return float(np.median(spl_db(np.abs(_cd_bare(d, f)) * SENS_VOLTS)))


def pad_need(design: Design) -> float:
    """dB the horn driver is above the midbass, also when that is more than a pad can take.

    Not two figures out of two catalogues: an L-pad brings down what is really there, so both
    levels are the ones of this top, the midbass in its horn and the horn driver behind its
    waveguide, measured in the band the two branches share (`overlap`). That is also why a
    horn-loaded top needs more pad than the same drivers in a small box: the horn lends its
    efficiency to the branch that was already the loud one, and the waveguide of the horn driver
    lends a little of it back - the price of the efficiency a horn buys.
    """
    d = clamp(design)
    if d.pad > 0:
        return d.pad
    if d.cd.sens <= 0:
        return 0.0
    mid = mid_sensitivity(design)
    if d.bsc:
        mid -= st.BSC_DB
    return cd_sensitivity(d) - mid


def pad_db(design: Design) -> float:
    """dB, what the horn branch gives back: the difference of the two levels."""
    return min(st.PAD_MAX, max(0.0, pad_need(design)))


def pad_of(design: Design) -> dict:
    """The L-pad in front of the horn driver, as `speaker_top.pad_of` builds it.

    The same pair of resistors, because the load the high pass is built on has to stay `re` of
    the horn driver; only the dB it takes off come from `pad_need` of this file.
    """
    d = clamp(design)
    db = pad_db(design)
    if db <= 0.001:
        return {"db": 0.0, "series": 0.0, "parallel": 0.0, "series_real": 0.0,
                "parallel_real": 0.0, "watts_series": 0.0, "watts_parallel": 0.0}
    r = max(1.0, d.cd.re)
    n = 10.0 ** (db / 20.0)
    p = max(0.0, d.power_used) * st.POWER_MARGIN
    series, parallel = r * (n - 1.0) / n, r / (n - 1.0)
    return {"db": db, "series": series, "parallel": parallel,
            "series_real": st.preferred(series), "parallel_real": st.preferred(parallel),
            "watts_series": p * (1.0 - 1.0 / n), "watts_parallel": p * (n - 1.0) / (n * n)}


def zobel_of(design: Design) -> dict:
    """The Zobel across the midbass: `re` ohm and `le / re^2` farad, as in `speaker_top`."""
    d = clamp(design)
    re, le = float(d.driver.re), float(d.driver.le)
    if not d.zobel or re <= 0 or le <= 0:
        return {"ohm": 0.0, "uf": 0.0}
    return {"ohm": st.preferred(re), "uf": 1e3 * le / (re * re)}


def parts(design: Design) -> dict:
    """The components of both branches, the ideal ones and the ones that can be bought.

    The design values are those of the resistive case at `R`: `re` of the group of midbasses for
    the low pass and `re` of the horn driver for the high pass, exactly as `speaker_top.parts`
    does; `network` then solves what the same ladder does to the cone in its horn, which is the
    only thing that is different here.
    """
    d = resolved(design)
    w0 = 2.0 * math.pi * d.fx_used
    rl = max(1.0, sb.group(d.driver, d.count, d.wiring)["re_amp"])
    rh = max(1.0, d.cd.re)

    def ladder_of(section, r):
        ideal = [(("s" if i % 2 == 0 else "p"), kind,
                  g * r / w0 if kind == "L" else g / (w0 * r))
                 for i, (g, kind) in enumerate(section)]
        real = [(pos, kind, st.coil(v) if kind == "L" else st.preferred(v))
                for pos, kind, v in ideal]
        return ideal, real

    lp, lp_real = ladder_of(st._LR[d.order]["lp"], rl)
    hp, hp_real = ladder_of(st._LR[d.order]["hp"], rh)
    if d.bsc:
        r = rl
        l = r / (2.0 * math.pi * baffle_step(d))
        lp = [("s", "LR", (l, r))] + lp
        lp_real = [("s", "LR", (st.coil(l), st.preferred(r)))] + lp_real
    pad = pad_of(design)
    if pad["db"] > 0:
        hp = hp + [("s", "R", pad["series"])]
        hp_real = hp_real + [("s", "R", pad["series_real"])]
    return {"fx": d.fx_used, "order": d.order, "woofer_ohm": rl, "cd_ohm": rh,
            "lp": lp, "lp_real": lp_real, "hp": hp, "hp_real": hp_real,
            "pad": pad, "zobel": zobel_of(design)}


def network(freqs, design: Design, real: bool = True) -> dict:
    """The two branches solved as the network they are, at these frequencies.

    The ladder, the pad and the Zobel of `speaker_top`, but the load of the low pass is
    `mid_impedance`: a cone on a horn is not a cone on a box, and near the pipe resonance of the
    flare it is a mass that moves the corner of the low pass by a third of an octave.
    """
    d = resolved(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    w = 2.0 * math.pi * f
    p = parts(design)
    pad, zo = p["pad"], p["zobel"]
    load_w = mid_impedance(design, f)
    if zo["uf"] > 0:
        zp = zo["ohm"] - 1j / (w * zo["uf"] * 1e-6)
        load_w = 1.0 / (1.0 / load_w + 1.0 / zp)
    load_c = max(1.0, d.cd.re) + 1j * w * d.cd.le * 1e-3
    if pad["db"] > 0:
        load_c = 1.0 / (1.0 / load_c + 1.0 / (pad["parallel_real"] if real
                                             else pad["parallel"]))
    h_lp, z_lp = st.ladder(p["lp_real" if real else "lp"], load_w, w)
    h_hp, z_hp = st.ladder(p["hp_real" if real else "hp"], load_c, w)
    pre = prefilter(f, design)
    return {"freqs": f, "h_lp": pre * h_lp, "h_hp": pre * h_hp,
            "impedance": 1.0 / (1.0 / z_lp + 1.0 / z_hp), "z_lp": z_lp, "z_hp": z_hp}


def response(design: Design, freqs=None, volts: float = SENS_VOLTS) -> dict:
    """The curves of the finished top, as arrays over `freqs`.

    The keys are those of `speaker_top.response` with `woofer` renamed to `mid`, because the low
    branch here is a midbass on a horn and not a woofer in a box: `spl` is the dB SPL at one
    metre of the two branches together driven by `volts`, `spl_ideal` the same with the
    components of the drawing, `mid` and `cd` the branches on their own, `impedance` the load of
    the amplifier and `dip` how much the level near the crossover falls under the rest of the
    band. `excursion_mm`, `throat_ms` and `mouth_ms` are those of the midbass at the wattage of
    the design, with the crossover and the filter in front of it, because the two places where
    the air of a horn turns loud are the throat and the mouth.
    """
    d = resolved(design)
    f = frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    v = SENS_VOLTS if volts is None else max(0.0, _num(volts, tr("Voltage")))
    e = sb.group(d.driver, d.count, d.wiring)
    curves = _branch(horn_design(d), f, 1.0)
    pw, pc = mid_pressure(d, f), cd_pressure(d, f)
    out, ex, throat, mouth = {}, None, None, None
    for real in (True, False):
        net = network(f, design, real)
        lo = pw * net["h_lp"] * v
        hi = pc * net["h_hp"] * v
        if d.order == "LR2":
            hi = -hi
        out[real] = {"mid": spl_db(lo), "cd": spl_db(hi), "spl": spl_db(lo + hi)}
        if real:
            drive = math.sqrt(max(0.0, d.power_used) / max(e["re_amp"], 1e-3))
            u = np.asarray(curves["cone"], dtype=complex) * np.abs(net["h_lp"]) * drive
            w = 2.0 * np.pi * f
            ex = math.sqrt(2.0) * np.abs(u) / (w * e["sd"]) * 1000.0
            um = np.asarray(curves["mouth_flow"], dtype=complex) * np.abs(net["h_lp"]) * drive
            ud = np.asarray(curves["duct_flow"], dtype=complex) * np.abs(net["h_lp"]) * drive
            hd = horn_design(d)
            mouth = math.sqrt(2.0) * np.abs(um) / max(1e-9, hd.sm)
            throat = math.sqrt(2.0) * np.abs(ud) / max(1e-9, hd.st)
    z = network(f, design, True)["impedance"]
    z_min = float(np.min(np.abs(z))) if z.size else 0.0
    near = (f >= d.fx_used / 2.0) & (f <= 2.0 * d.fx_used)
    dip = 0.0
    if np.any(near):
        level = float(np.median(out[True]["spl"][(f >= st.PAD_LO) & (f <= st.PAD_TOP)])) \
            if np.any((f >= st.PAD_LO) & (f <= st.PAD_TOP)) else 0.0
        dip = level - float(np.min(out[True]["spl"][near]))
    return {"freqs": f, "spl": out[True]["spl"], "spl_ideal": out[False]["spl"],
            "mid": out[True]["mid"], "cd": out[True]["cd"], "impedance": z,
            "excursion_mm": ex, "throat_ms": throat, "mouth_ms": mouth,
            "z_min": z_min, "z_nominal": st.nominal(z_min), "volts": v,
            "dip": max(0.0, dip), "sensitivity": float(np.median(
                out[True]["spl"][(f >= st.PAD_LO) & (f <= st.PAD_TOP)]))
            if np.any((f >= st.PAD_LO) & (f <= st.PAD_TOP)) else 0.0,
            "pad_db": pad_db(design), "pad_need": pad_need(design), "fx": d.fx_used,
            "order": d.order, "cutoff": st.waveguide_cutoff(top_design(d)),
            "delay": centre_delay(d), "offset": d.offset_used}


# ---------------------------------------------------------------------------
#  the cabinet
# ---------------------------------------------------------------------------

_CABINETS: dict = {}


def _cabinet_key(design: Design) -> tuple:
    """What the cabinet depends on: the size of both drivers and every setting."""
    drv, cd = design.driver, design.cd
    return ((drv.name, drv.brand, drv.kind, drv.sd, drv.cutout, drv.frame, drv.depth,
             drv.displacement),
            (cd.name, cd.brand, cd.exit_mm, cd.body_d, cd.depth, cd.bolts, cd.bolt_circle),
            tuple(getattr(design, key) for key in sorted(_SET_FIELDS.values())))


def cabinet(design: Design) -> dict:
    """The cabinet of the top: a straight horn of four boards and the waveguide above its mouth.

    The horn of a top is not folded: it runs straight from the throat plate at the back to the
    mouth in the front panel, so its walls are four flat boards that open outwards and every
    angle in the cut list is the angle of the flare. That is also why the cabinet is rectangular
    and the flare square: the pyramid of the flare is inscribed in the box, and what is left in
    the corners is air that does not breathe with the horn - `air` says how much.

    The front panel carries the mouth at its bottom and the waveguide in the band of `wg_band`
    above it, both centred in the width; `mouth_edge` is the wood around the mouth, and the frame
    of a midbass wider than the mouth lifts the mouth from the bottom instead of standing through
    the panel. The throat
    plate is the baffle the midbass screws on, and it screws on from the back: the frame lies on
    the back face and the magnet hangs in the room behind it, while the cone fires forward through
    the seat into the throat and the flare. The plate carries that seat, the bolts around it and,
    when the body of the horn driver reaches as far as the plate, a hole for that body too.
    Behind the throat plate stands the motor needs, deep enough for the chambers the rules asked
    for and, when the design has a service panel, deep enough to put a hand behind the magnet;
    and the printed waveguide of `speaker_top`, with the plate of its throat and the horn driver
    behind it, hangs through the front into the flare, so the room behind the throat plate is
    never less than what that asks for either. The answer is remembered for the drivers and the
    settings it came from, like the cabinets of part 1 and part 2.
    """
    key = _cabinet_key(design)
    got = _CABINETS.get(key)
    if got is not None:
        return got
    d = resolved(design)
    t = float(d.thickness)
    s = _section(d)
    mouth, throat = s["mouth"], s["throat"]
    cw, ch, band = s["cw"], s["ch"], s["band"]
    n, od, pitch = s["n"], s["od"], s["pitch"]
    bw, below, bh = s["bw"], s["below"], s["bh"]
    # the rear chamber the midbass really stands in: its depth and the board that closes it are
    # what the room behind the throat plate has to hold, on top of the waveguide that hangs in
    # the flare in front of that plate
    rc = _partition(design)
    length = float(d.length)
    room = max(rc["depth"] + 2.0 * t,
               max(0.0, float(d.driver.depth)) + sb.DRIVER_CLEAR
               + (sh.SERVICE_CLEAR if d.service_panel else 0.0),
               (d.vtc + rc["net"]) * 1e6 / max(1.0, bw * bh),
               st._waveguide_depth(top_design(d)) - length)
    depth = length + room
    fw, fh, fd = bw + 2.0 * t, bh + 2.0 * t, depth + 2.0 * t
    y_mouth = below + 0.5 * mouth
    y_cd = below + mouth + 0.5 * band
    slant = math.sqrt(length ** 2 + 0.25 * (mouth - throat) ** 2)
    lean = math.degrees(math.atan2(mouth - throat, 2.0 * length))
    plate = max(0.0, float(d.terminal))
    seat = max(1.0, float(d.driver.cutout))
    centres = [(0.5 * bw + (i - 0.5 * (n - 1)) * pitch, y_mouth) for i in range(n)]
    plate_holes = [{"kind": "rect", "x": 0.5 * bw, "y": y_mouth, "w": throat, "h": throat}]
    for cx, cz in centres:
        plate_holes.append({"kind": "circle", "x": cx, "y": cz, "d": seat})
        bc = max(0.0, float(d.driver.bolt_circle))
        nb = max(0, int(d.driver.bolts))
        if bc > 0.0 and nb > 0:
            for j in range(nb):
                a = 2.0 * math.pi * (j + 0.5) / nb
                plate_holes.append({"kind": "circle", "x": cx + 0.5 * bc * math.cos(a),
                                    "y": cz + 0.5 * bc * math.sin(a),
                                    "d": max(1.0, float(d.driver.bolt_d) + sb.BOLT_CLEAR)})
    wg_len, _r0 = st._printed_length(top_design(d))
    cd_body, cd_len = st._cd_dummy(top_design(d))
    cd_face = wg_len + st.THROAT_PLATE       # the back of the waveguide, from the outside of the front
    cd_hole = cd_body + sb.CUT_CLEAR if t + length < cd_face + cd_len \
        and cd_face < t + length + t else 0.0
    if cd_hole > 0.0:
        plate_holes.append({"kind": "circle", "x": 0.5 * bw, "y": y_cd, "d": cd_hole})
    panels = [
        {"key": "front", "label": tr("Front"), "w": bw, "h": bh, "thickness": t,
         "holes": [{"kind": "rect", "x": 0.5 * bw, "y": y_mouth, "w": mouth, "h": mouth},
                   {"kind": "rect", "x": 0.5 * bw, "y": y_cd, "w": cw, "h": ch}]},
        {"key": "back", "label": tr("Back"), "w": bw, "h": bh, "thickness": t,
         "holes": [{"kind": "rect", "x": 0.5 * bw, "y": 0.25 * bh, "w": plate, "h": plate}]
         if plate > 0.0 else []},
        {"key": "plate", "label": tr("Throat plate"), "w": bw, "h": bh, "thickness": t,
         "holes": plate_holes},
    ]
    for pk, label in (("horn_left", tr("Horn side")), ("horn_right", tr("Horn side")),
                      ("horn_bottom", tr("Horn bottom")), ("horn_top", tr("Horn top"))):
        panels.append({"key": pk, "label": label, "w": slant, "h": mouth,
                       "thickness": t, "taper": (throat, mouth), "lean": lean, "holes": []})
    # the boards of the rear chamber: the walls around the midbass and the board that closes the
    # chamber at the back; the cabinet bottom and the throat plate close the other two sides
    # the sizes are those partition_boards cuts: the walls as deep and as high as the chamber, the
    # top as wide and as deep, the back as wide and as high
    for pk, label, pw, ph in (
            ("part_left", tr("Chamber wall"), rc["depth"], rc["h"]),
            ("part_right", tr("Chamber wall"), rc["depth"], rc["h"]),
            ("part_top", tr("Chamber top"), rc["w"], rc["depth"]),
            ("part_back", tr("Chamber back"), rc["w"], rc["h"])):
        panels.append({"key": pk, "label": label, "w": pw, "h": ph,
                       "thickness": t, "holes": []})
    gross = bw * bh * depth * 1e-6
    flare = max(0.0, sh.flare_volume(horn_design(d), 0.0, length))
    chamber = rc["net"]
    drv = sb.driver_displacement(d.driver) * max(1, int(d.count))
    air = {"target": flare + d.vtc + d.vrc, "gross": gross, "flare": flare,
           "chamber": chamber, "dead": max(0.0, gross - flare - chamber), "driver": drv,
           "net": max(0.0, gross - drv)}
    out = {"design": d, "thickness": t, "air": air, "panels": panels, "partition": rc,
           "inner": (bw, depth, bh), "outer": (fw, fd, fh),
           "mouth": mouth, "throat": throat, "length": length, "room": room,
           "flare_slant": slant, "flare_lean": lean, "waveguide_mouth": (cw, ch),
           "cd_center": (0.5 * bw, y_cd), "cd_cutout": (cw, ch),
           "mouth_center": (0.5 * bw, y_mouth), "band": band, "plate_at": length,
           "driver_centers": centres, "cd_hole": cd_hole,
           "grown": max(0.0, cw - mouth), "chamber_wide": max(0.0, bw - s["front"]),
           "service_panel": bool(d.service_panel)}
    if len(_CABINETS) > 64:
        _CABINETS.clear()
    _CABINETS[key] = out
    return out


def fits_note(design: Design) -> str:
    """Why the motor does not fit behind the throat plate, or "" when it does."""
    cab = cabinet(design)
    bw, _, bh = (float(v) for v in cab["inner"])
    d = cab["design"]
    frame = max(float(d.driver.cutout), float(d.driver.frame))
    if frame + 2.0 * sb.BAFFLE_MARGIN > min(bw, bh):
        return tr("The motor of {name} is {f} mm across while the room behind the throat plate "
                  "is only {b} mm: a wider cabinet or a smaller midbass fixes that.").format(
                      name=d.driver.name, f=round(frame), b=round(min(bw, bh)))
    return ""


def warnings(design: Design) -> list:
    """What is wrong with this top, as sentences for the dialog."""
    d = clamp(design)
    r = response(d)
    out = [holes_note(d.driver)] if holes_note(d.driver) else []
    note = fits_note(d)
    if note:
        out.append(note)
    cab = cabinet(d)
    if cab["grown"] > 1.0:
        out.append(tr("The waveguide of {w} mm wide is wider than the mouth of the horn, so the "
                      "front had to grow: {v} litres beside the horn do not breathe with "
                      "it.").format(w=round(cab["cd_cutout"][0]),
                                    v=round(cab["air"]["dead"], 1)))
    elif cab["chamber_wide"] > 1.0:
        out.append(tr("The chamber around the motor needs more wood than the mouth of the horn "
                      "gives: the front is {w} mm wide instead of {f} mm.").format(
                          w=round(cab["inner"][0]),
                          f=round(cab["inner"][0] - cab["chamber_wide"])))
    rc = cab["partition"]
    if rc["forced"]:
        out.append(tr("The rear chamber is as small as the motor allows, {v} litres instead of "
                      "the {t} litres the horn is tuned for; the curves are those of the air that "
                      "is really there.").format(v=round(rc["net"], 1), t=round(rc["tuned"], 1)))
    # the same `pipe_length` the rules made the flare from, measured on the cutoff of the horn
    # that was really built; the depth of the cabinet follows the horn, so there is only
    # something to say when a length was typed or a depth was asked that cut the flare shorter
    want = pipe_length(cab["design"].fc)
    if cab["length"] < want - 1.0 and (d.length > 0.0 or d.depth_asked):
        out.append(tr("The cabinet you asked for is too shallow for a horn of this cutoff: it "
                      "is {l} mm instead of {w} mm, so the ring of the flare falls in the band "
                      "and the low end comes up.").format(l=round(cab["length"]), w=round(want)))
    bad = [it["label"] for it in design_panels(d) if not it["fits"]]
    if bad:
        out.append(tr("The holes of {panels} do not fit with {m} mm of margin: this cabinet is "
                      "too small for this driver.").format(panels=", ".join(bad),
                                                           m=sb.BAFFLE_MARGIN))
    if d.cd.f_min > 0 and d.fx_used < d.cd.f_min:
        out.append(tr("The crossover is at {f} Hz while the horn driver is not made to play "
                      "below {min} Hz; the resonance of its diaphragm will be heard.").format(
                          f=round(d.fx_used), min=round(d.cd.f_min)))
    if r["cutoff"] > d.fx_used:
        out.append(tr("The waveguide only starts loading the driver at {f} Hz, above the "
                      "crossover of {fx} Hz: a longer waveguide or a higher crossover fixes "
                      "it.").format(f=round(r["cutoff"]), fx=round(d.fx_used)))
    if r["pad_need"] > st.PAD_MAX:
        out.append(tr("The horn driver is {v} dB above the midbass, more than the {max} dB an "
                      "L-pad takes away: choose a horn driver with a lower "
                      "sensitivity.").format(v=round(r["pad_need"], 1), max=round(st.PAD_MAX)))
    if r["dip"] > st.DIP_WARN:
        out.append(tr("The two branches take {v} dB from each other around the crossover: the "
                      "offset of the horn driver or the crossover frequency is not "
                      "right.").format(v=round(r["dip"], 1)))
    if r["z_min"] > 0 and r["z_min"] < st.Z_SAG * r["z_nominal"]:
        out.append(tr("The impedance falls to {v} ohm, which is low for a load rated {nom} "
                      "ohm; an amplifier does not like that.").format(
                          v=round(r["z_min"], 1), nom=round(r["z_nominal"])))
    if d.cd.power > 0 and d.power_used > st.POWER_MARGIN * d.cd.power:
        out.append(tr("The amplifier puts {w} W into this top while the horn driver takes {p} "
                      "W: the coil of the diaphragm will not last long.").format(
                          w=round(d.power_used), p=round(d.cd.power)))
    for key, limit, where in (("throat_ms", sh.THROAT_VMAX, tr("throat")),
                              ("mouth_ms", sh.MOUTH_VMAX, tr("mouth"))):
        v = r[key]
        if v is not None and np.any(v > limit):
            out.append(tr("The air in the {where} of the horn reaches {v} m/s, which is where "
                          "a horn starts to add its own noise to the sound.").format(
                              where=str(where), v=round(float(np.max(v)))))
    return out


def summary(design: Design) -> list:
    """The top as rows for the dialog: (name, value), both ready to show.

    With `time_align` one of those rows is a number the cabinet does not hold: the delay the DSP
    sets for the branch that lags, which is the horn driver as often as not but can be the
    midbass.
    """
    d = resolved(design)
    r, cab, wg = response(d), cabinet(d), st.waveguide(top_design(d))
    rows = [(tr("Midbass"), f"{d.driver.brand} {d.driver.name}".strip() or tr("unknown")),
            (tr("Drivers"), str(d.count)),
            (tr("Horn driver"), d.cd.label or tr("unknown")),
            (tr("Horn"), tr("{m} mm mouth, {l} mm long, {f} Hz cutoff").format(
                m=round(cab["mouth"]), l=round(cab["length"]), f=round(d.fc))),
            (tr("Throat"), tr("{a} cm2, {v} litres of chamber").format(
                a=round(1e4 * d.st), v=round(d.vtc + d.vrc, 1))),
            (tr("Waveguide"), tr("{w} x {h} mm mouth, {l} mm long").format(
                w=round(wg["mouth_w"]), h=round(wg["mouth_h"]), l=round(wg["L"])))]
    held, held_th = _held(wg)
    if held > wg["f_ctrl"] + 1.0:
        rows.append((tr("Coverage"), tr("{t} degrees only from {f} Hz on: the waveguide stops at "
                                        "the mouth of the horn.").format(
                                            t=round(held_th), f=round(held))))
    rows.append((tr("Offset"), tr("{v} mm behind the front").format(v=round(d.cd_depth_used))))
    if abs(d.cd_delay_mm) > 1.0:
        late = d.cd_delay_mm > 0.0
        rows.append((tr("Delay for the horn driver") if late
                     else tr("Delay for the midbass"),
                     tr("{t} ms ({m} mm) - set it in the DSP").format(
                         t=round(abs(d.cd_delay_ms), 2), m=round(abs(d.cd_delay_mm)))))
    rows += [(tr("Crossover"), tr("{f} Hz, {order}").format(
        f=round(r["fx"]), order=str(st.ORDER_LABELS[d.order]))),
        (tr("Attenuation"), tr("{v} dB").format(v=round(r["pad_db"], 1))),
        (tr("Low end -3 dB"), tr("{f} Hz").format(f=round(d.fc, 1))),
        (tr("Sensitivity"), tr("{v} dB SPL {volts} V / 1 m").format(
            v=round(r["sensitivity"], 1), volts=f"{r['volts']:g}")),
        (tr("Impedance"), tr("{nom} ohm nominal, {min} ohm minimum").format(
            nom=round(r["z_nominal"]), min=round(r["z_min"], 1))),
        (tr("Cabinet"), tr("{w} x {d} x {h} mm outside").format(
            w=round(cab["outer"][0]), d=round(cab["outer"][1]),
            h=round(cab["outer"][2]))),
        (tr("Air"), tr("{net} litres, {flare} litres of horn").format(
            net=round(cab["air"]["net"], 1), flare=round(cab["air"]["flare"], 1)))]
    rows.append((tr("Rear chamber"), tr("{v} litres behind the midbass").format(
        v=round(cab["partition"]["net"], 1))))
    if cab["air"]["dead"] > 1.0:
        rows.append((tr("Dead air"), tr("{v} litres beside the horn").format(
            v=round(cab["air"]["dead"], 1))))
    return rows


# ---------------------------------------------------------------------------
#  the panels, the cut list and the volumes
# ---------------------------------------------------------------------------

#: the four boards of the flare, with where their edge lies: the left and the right board end
#: in a vertical edge of the square, the bottom and the top in a horizontal one
FLARE_SIDES = (("horn_left", (-1.0, 0.0), boxgen.Z), ("horn_right", (1.0, 0.0), boxgen.Z),
               ("horn_bottom", (0.0, -1.0), boxgen.X), ("horn_top", (0.0, 1.0), boxgen.X))

#: the boards of the rear chamber: the left, the right and the top wall around the midbass and the
#: board that closes it at the back; the bottom of the chamber is the bottom panel of the cabinet
#: and its front is the throat plate, so those four boards are all the partition needs
PARTITION_SIDES = ("part_left", "part_right", "part_top", "part_back")


def _hole_loops(part: dict) -> list:
    """The holes of a panel dict of `cabinet`, as loops in the plane of that panel.

    The cut list, the drawing and the volumes all work on the loops part 1 puts next to a
    panel, so the dict of `cabinet` is turned into loops here and not in three places.
    """
    loops = []
    for hole in part["holes"]:
        if hole["kind"] == "circle":
            if hole["d"] > 0.0:
                loops.append(sb._circle(hole["x"], hole["y"], hole["d"]))
        elif hole["w"] > 0.0 and hole["h"] > 0.0:
            loops.append(sb._rect_loop(hole["x"], hole["y"], hole["w"], hole["h"]))
    return loops


def _flare_board(name: str, u, v, n, off, mouth: float, throat: float,
                 slant: float, t: float) -> boxgen.Panel:
    """One board of the flare: the trapezoid between two edges, standing on its matrix.

    Like `speaker_box._rect_panel` but for a contour that is not a rectangle: the columns of the
    matrix are the local u and v of the cut contour and the direction the wood is extruded in,
    which is what `cabinet_drawing` and `cabinet_manifolds` expect of a panel.
    """
    pts = np.array([[0.0, -0.5 * mouth], [0.0, 0.5 * mouth],
                    [slant, 0.5 * throat], [slant, -0.5 * throat]], dtype=float)
    M = np.eye(4, dtype=float)
    M[:3, :3] = np.column_stack([np.asarray(c, dtype=float) for c in (u, v, n)])
    M[:3, 3] = np.asarray(off, dtype=float)
    return boxgen.Panel(name, VPath(np.ascontiguousarray(pts), True, filled=True), M, t, {})


def flare_boards(design: Design, cab: dict = None) -> list:
    """The four boards of the flare, each with the place it gets in the model.

    The flare keeps a square cross section from the throat to the mouth, so every board is a
    trapezoid whose parallel sides are one edge of the mouth square and the matching edge of the
    throat square. The board leans backwards by `flare_lean`, which is why the cut length is the
    slant `flare_slant` and not the length of the horn, and the wood stands outside the line of
    the flare, so the air of the horn is the pyramid `speaker_horn.flare_volume` counts.
    """
    cab = cab if cab is not None else cabinet(design)
    t = float(cab["thickness"])
    m, a = float(cab["mouth"]), float(cab["throat"])
    s, length = float(cab["flare_slant"]), float(cab["length"])
    cx, cz = cab["mouth_center"]
    axis = np.array([t + cx, t, t + cz], dtype=float)        # the centre of the mouth square
    parts = {p["key"]: p for p in cab["panels"]}
    boards = []
    for key, (ox, oz), along in FLARE_SIDES:
        wide = np.array([ox * 0.5 * m, 0.0, oz * 0.5 * m], dtype=float)
        narrow = np.array([ox * 0.5 * a, length, oz * 0.5 * a], dtype=float)
        u = narrow - wide
        u = u / max(1e-9, float(np.linalg.norm(u)))
        n = np.cross(u, np.asarray(along, dtype=float))
        if float(np.dot(n, wide)) < 0.0:
            n = -n                     # the wood lies outside the flare, never inside it
        label = str(parts[key]["label"])
        boards.append({"name": key, "label": label, "fits": True, "holes": [],
                       "panel": _flare_board(label, u, v=along, n=n, off=axis + wide,
                                             mouth=m, throat=a, slant=s, t=t),
                       "note": tr("{t} mm at the throat, {m} mm at the mouth, "
                                  "leaning {a} degrees").format(
                                      t=round(a), m=round(m), a=round(cab["flare_lean"], 1))})
    return boards


def partition_boards(design: Design, cab: dict = None) -> list:
    """The boards of the rear chamber the midbass stands in, each with the place it gets.

    The chamber is the box of `speaker_hornload._partition`: it hangs against the back of the
    throat plate, the bottom panel of the cabinet is its floor and the throat plate is its front,
    and four boards close the rest of it - a wall on each side of the row of drivers, a board
    above them and a board behind the magnet. They butt against the plate, the bottom and each
    other, so they share no wood with anything; the air inside them is what the cone breathes.
    """
    cab = cab if cab is not None else cabinet(design)
    rc = cab["partition"]
    t = float(cab["thickness"])
    w, h, depth = float(rc["w"]), float(rc["h"]), float(rc["depth"])
    x0 = float(rc["center_x"]) - 0.5 * w
    x1 = float(rc["center_x"]) + 0.5 * w
    y0, z0, z1 = float(rc["y0"]), float(rc["z0"]), float(rc["z1"])
    parts = {p["key"]: p for p in cab["panels"]}
    note = tr("rear chamber {v} litres").format(v=round(rc["net"], 1))
    faces = {
        "part_left": sb._rect_panel(str(parts["part_left"]["label"]), depth, h,
                                    boxgen.Y, boxgen.Z, -boxgen.X, (x0, y0, z0), t),
        "part_right": sb._rect_panel(str(parts["part_right"]["label"]), depth, h,
                                     boxgen.Y, boxgen.Z, boxgen.X, (x1, y0, z0), t),
        "part_top": sb._rect_panel(str(parts["part_top"]["label"]), w, depth,
                                   boxgen.X, boxgen.Y, boxgen.Z, (x0, y0, z1), t),
        "part_back": sb._rect_panel(str(parts["part_back"]["label"]), w, h,
                                    boxgen.X, boxgen.Z, boxgen.Y, (x0, y0 + depth, z0), t),
    }
    return [{"name": key, "label": str(parts[key]["label"]), "fits": True, "holes": [],
             "panel": panel, "note": note} for key, panel in faces.items()]


def design_panels(design: Design) -> list:
    """The panels of the top, with the holes that are cut in them.

    The six walls are those of part 1, and the horn adds what is cut in the front, the throat
    plate behind the flare and the four boards of `flare_boards`. The items have the shape part
    1 gives them - the Panel of `boxgen`, the loops in its plane, a name, a label, a note for the
    saw and whether the holes fit - so `cut_list`, `cabinet_drawing` and `cabinet_manifolds` work
    on them without more.
    """
    cab = cabinet(design)
    d = cab["design"]
    t = float(cab["thickness"])
    bw, bd, bh = (float(v) for v in cab["inner"])
    if d.joints == "fingers":
        walls = boxgen.box_panels(bw, bd, bh, t, lid="closed")
    else:
        walls = sb.butt_panels(bw, bd, bh, t)
    parts = {p["key"]: p for p in cab["panels"]}
    items = []
    for key, panel in zip(sb.PANELS, walls):
        part = parts.get(key, {"holes": [], "w": 0.0, "h": 0.0})
        loops = _hole_loops(part)
        note = ""
        if key == "front":
            note = tr("mouth {m} mm, waveguide {w} x {h} mm").format(
                m=round(cab["mouth"]), w=round(cab["waveguide_mouth"][0]),
                h=round(cab["waveguide_mouth"][1]))
        elif key == "back" and part["holes"]:
            note = tr("terminal plate {s} mm").format(s=round(d.terminal))
        fits = True if not loops else sb._fits(
            loops, sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
            part["w"] - sb.BAFFLE_MARGIN, part["h"] - sb.BAFFLE_MARGIN)
        items.append({"panel": panel, "holes": loops, "name": key,
                      "label": str(boxgen.PANEL_LABELS[key]), "note": note,
                      "fits": fits})
    plate = parts["plate"]
    loops = _hole_loops(plate)
    plate_note = tr("throat {s} mm, driver seat Ø {d} mm").format(
        s=round(cab["throat"]), d=round(d.driver.cutout))
    if cab["cd_hole"] > 0.0:
        plate_note += ", " + tr("horn driver passage Ø {d} mm").format(d=round(cab["cd_hole"]))
    items.append({"panel": sb._rect_panel(str(plate["label"]), bw, bh, boxgen.X, boxgen.Z,
                                          boxgen.Y, (t, t + float(cab["length"]), t), t),
                  "holes": loops, "name": "plate", "label": str(plate["label"]),
                  "note": plate_note,
                  "fits": sb._fits(loops, sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
                                   bw - sb.BAFFLE_MARGIN, bh - sb.BAFFLE_MARGIN)})
    items.extend(flare_boards(design, cab))
    items.extend(partition_boards(design, cab))
    return items


def cut_list(design: Design) -> list:
    """The rows for the saw: the name of the panel, the size over the outline, the thickness,
    how many and what is cut in it."""
    rows = []
    for it in design_panels(design):
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        rows.append({"name": it["label"], "width": math.ceil(float(hi[0] - lo[0])),
                     "height": math.ceil(float(hi[1] - lo[1])),
                     "thickness": it["panel"].thickness, "qty": 1, "note": it["note"]})
    return rows


def cut_list_text(design: Design) -> str:
    """The cut list as text: a header and one line per panel, in columns."""
    rows = cut_list(design)
    head = (tr("Panel"), tr("Width"), tr("Height"), tr("Thickness"), tr("Note"))
    body = [(r["name"], f'{r["width"]:g}', f'{r["height"]:g}', f'{r["thickness"]:g}',
             r["note"]) for r in rows]
    table = [head] + body
    wide = [max(len(str(row[i])) for row in table) for i in range(len(head))]
    lines = ["  ".join(str(row[i]).ljust(wide[i]) for i in range(len(head))).rstrip()
             for row in table]
    return "\n".join(lines)


def cabinet_drawing(design: Design, layer: str = None, label_layer: str = None,
                    labels: bool = True, gap: float = 2.0) -> Drawing:
    """The panels of the top on a drawing, each with its holes, as part 1 draws a box.

    Every hole lies on the cut layer with the source number of its panel, so arranging the
    panels on a sheet takes the mouth, the waveguide and the driver seat along.
    """
    layer = layer or default_layer_names("cut")[0]
    if label_layer is None:
        label_layer = default_layer_names("engrave")[0]
    dr = Drawing()
    dr.ensure_layer(layer, "#ff0000", "cut")
    if labels and label_layer:
        dr.ensure_layer(label_layer, "#0000ff", "engrave")
    x = 0.0
    for i, it in enumerate(design_panels(design)):
        src = i + 1
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        off = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        dr.add_path(pts + off, closed=True, layer=layer, filled=True, src=src)
        for q in it["holes"]:
            dr.add_path(np.asarray(q, dtype=float) + off, closed=True, layer=layer,
                        filled=False, src=src)
        if labels and label_layer:
            for loop in boxgen.label_loops(it["panel"], 4.0):
                dr.add_path(loop + off, closed=True, layer=label_layer, filled=True,
                            src=src)
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    return dr


def cabinet_manifolds(design: Design) -> list:
    """The panels of the top as volumes for the 3D model, every hole cut clean through.

    The outline runs counter clockwise and the holes clockwise, so the NonZero fill rule of the
    cross section leaves the holes out, as in part 1. The printed waveguide is not one of the
    panels: `mounted_solids` places it.

    The boards of the flare lean, and the wood at their throat end is extruded backwards: left
    alone it would stand through the front face of the throat plate and through the seat of the
    midbass in it. The cut contour stays the clean trapezoid of `flare_boards` - that is what goes
    to the saw - but in the model that end is trimmed off flush with the plate, which is what the
    builder does with a plane when the horn is glued in the box.
    """
    cab = cabinet(design)
    fw, _fd, fh = (float(v) for v in cab["outer"])
    flush = mf.Manifold.cube([fw + 2.0, float(cab["thickness"]) + float(cab["length"]) + 1.0,
                              fh + 2.0]).translate((-1.0, -1.0, -1.0))
    boards = {key for key, _off, _axis in FLARE_SIDES}
    out = []
    for it in design_panels(design):
        panel = it["panel"]
        loops = [sb._orient(panel.points, True)] + [sb._orient(q, False) for q in it["holes"]]
        cs = mf.CrossSection(loops, mf.FillRule.NonZero)
        m = cs.extrude(float(panel.thickness)).transform(
            np.ascontiguousarray(panel.matrix()[:3], dtype=np.float64))
        if it["name"] in boards:
            m = mf.Manifold.batch_boolean([m, flush], mf.OpType.Intersect)
        out.append(m)
    return out


def air_volume(design: Design) -> dict:
    """The litres of the top: the horn, the room behind the plate, and what does not breathe."""
    return dict(cabinet(design)["air"])


def built_design(design: Design) -> Design:
    """The design as it is really built: what the alignment fills in, filled in."""
    return resolved(design)


def waveguide_pieces(design: Design, bed=st.BED_DEFAULT, joint: str = "pennen") -> list:
    """The printed waveguide of the top, whole or in pieces that fit on `bed`.

    The waveguide is the one of `speaker_top`: the horn around it changes the cabinet, not the
    print. The pieces are named and laid on the bed by ``speaker_top.waveguide_pieces``.
    """
    return st.waveguide_pieces(top_design(design), bed, joint)


def mounted_solids(design: Design, cab: dict = None, trim: mf.Manifold = None) -> list:
    """The printed waveguide as it stands in the front of the horn, as volumes for the model."""
    cab = cabinet(design) if cab is None else cab
    return st.mounted_solids(top_design(design), cab=cab, trim=trim)


def _mid_solids(design: Design, cab: dict, trim: mf.Manifold = None) -> list:
    """The midbass or basses on the throat plate, as dummies for the 3D preview.

    The same two parts as in part 1 - a frame disc and a barrel of the motor behind it - but the
    driver stands on the *back* of the throat plate, the plate that closes the horn: the frame
    lies against that back face, the magnet points to the back panel, and what is left in front of
    the plate is the cone firing into the throat. So the dummy lies whole behind the plate, which
    is also how the user sees whether his cabinet is deep enough for the motor.
    """
    d = cab["design"]
    seat = max(1.0, float(d.driver.cutout) + sb.CUT_CLEAR)
    frame = max(1.0, sb._driver_od(d.driver))
    depth = max(0.0, float(d.driver.depth))
    seg = sb._preview_segments(max(frame, seat))
    disc = mf.Manifold.cylinder(sb.PREVIEW_FRAME, 0.5 * frame, 0.5 * frame, seg)
    if depth > 0.0:
        barrel = mf.Manifold.cylinder(depth, 0.5 * seat, 0.5 * seat, seg)
        disc = mf.Manifold.batch_boolean(
            [disc, barrel.translate((0.0, 0.0, sb.PREVIEW_FRAME))], mf.OpType.Add)
    t = float(cab["thickness"])
    y0 = t + float(cab["length"]) + t                       # the back face of the throat plate
    R = np.column_stack([boxgen.X, -boxgen.Z, boxgen.Y])    # local z points to the back panel
    centres = cab["driver_centers"]
    n = max(1, len(centres))
    out = []
    for i, (cx, cz) in enumerate(centres):
        off = np.array([cx, y0, cz], dtype=float)
        m = disc.transform(np.ascontiguousarray(np.concatenate(
            [R, off.reshape(3, 1)], axis=1), dtype=np.float64))
        if trim is not None:
            m = m - trim
        out.append((tr("Midbass") if n == 1 else tr("Midbass {n}").format(n=i + 1), m))
    return out


def driver_solids(design: Design, cab: dict = None, trim: mf.Manifold = None) -> list:
    """The midbass on its throat plate and the horn driver on its waveguide, as dummies."""
    cab = cabinet(design) if cab is None else cab
    d = top_design(design)
    out = _mid_solids(design, cab, trim=trim) if cab["design"].show_driver else []
    R, _surface, off = st._waveguide_mount(d, cab)
    out.append((tr("Compression driver"), st._compression_driver_solid(d, cab, R, off)))
    return out


def elements(design: Design) -> list:
    """The parts of the crossover: those of `speaker_top`, with the midbass in place of the woofer."""
    rows = st.elements(top_design(design))
    woofer = str(tr("Woofer"))
    return [dict(row, branch=str(tr("Midbass"))) if row["branch"] == woofer else dict(row)
            for row in rows]
