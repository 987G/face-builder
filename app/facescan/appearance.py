"""The player appearance record (0xF1 bytes, serializer f_70017db834, game 1.0.20) and the face patch that carries the
editor values chosen from a picture.

Layout (evidence\\editor\\EDITOR.md section 2, getters in atlas fields.tsv):
- +0x00 u64 bits: 0 BatterMovesHands, 1-4 EyeColor, 5 IsFaceScan, 6-11 BrowStyle, 12-14 Sideburns, 15-17 BatStance,
  18-19 CatcherAnim, 20-21 NeckSize, 22-25 EyeLash, 26-28 BodyType, 29-30 Stride, 32+3i FacialHairLength_i (3 wide),
  44-45 RunningStyle, 46-63 makeup and head gear. +0x08 u32 more makeup colours.
- +0x0C..0x0F FacialHairStyle[4]; +0x10/0x11 SkinU/V; +0x12..0x1C body (WeightAdjust and 10 bone scales).
- +0x1D/0x1E BrowColorU/V, 0x1F/0x20 FacialHairColorU/V, 0x21/0x22 HairColorU/V, 0x23 ColorizationContrast,
  0x24 HairRoughness, 0x25 HeadShape (0..168 preset, 0xFF none), 0x26 HairStyle, 0x27 Pimples, 0x28 Moles,
  0x29..0x2D HairColorStrand U, V, Type, Slider, Alpha.
- +0x2E..0xEF m_appearanceValues[194]: 0..33 skin layers, 34..182 face shape sliders, 183..193 unused TEMP slots;
  0xFF = never touched. +0xF0 CurrentSkinEffect: the Skin Complexion type (0..3 Type A..D, 255 Normal).

The values file (values_text) is the hand-over to the game build's own reader, so its format is strict:
ASCII, '\\n' line ends, at most 4096 bytes, byte lines sorted by offset, then bits lines, then 'end <count>'.
"""
import re
from dataclasses import dataclass, field

RECORD_SIZE = 0xF1
BACKUP_SIZE = 0xF4
UNTOUCHED = 0xFF
VALUES_OFFSET = 0x2E
N_VALUES = 194
HEAD_SHAPE = 0x25
N_PRESETS = 169
SLIDER_MAX = 100
MAX_TEXT = 4096

# Bytes a patch may write: facial hair styles and skin U/V, the colour / style / mark bytes 0x1D..0x2D (none of them
# body: 0x12..0x1C are), m_appearanceValues slots 0..182 (not the TEMP slots), and +0xF0 CurrentSkinEffect, the Skin
# Complexion type (evidence\v2-look5\COMPLEXION.md: 0..3 Type A..D, 255 Normal; the C reader takes the same values).
CURRENT_SKIN_EFFECT = 0xF0
SKIN_EFFECTS = (0, 1, 2, 3, 255)
WRITABLE_OFFSETS = frozenset([*range(0x0C, 0x12), *range(0x1D, 0x2E), *range(0x2E, 0xE5), CURRENT_SKIN_EFFECT])
# (first bit, width) of the word-0 fields a patch may write: eye colour, brow style, sideburns, facial hair lengths,
# freckle pattern (bits 46-48 SKIN_FRECKLES_PATTERN, EDITOR.md; save-checked in evidence\catalogue: "Freckles 2" = 2).
# The port's values-file reader must accept the same list.
WRITABLE_BITS = frozenset({(1, 4), (6, 6), (12, 3), (32, 3), (35, 3), (38, 3), (41, 3), (46, 3)})
FACE_SCAN_BIT = 5


def _byte_field(off):
    def get(self):
        return self._b[off]

    def set_(self, v):
        self._b[off] = _byte(v)
    return property(get, set_)


def _bit_field(start, width):
    def get(self):
        return self._bits(start, width)

    def set_(self, v):
        self._set_bits(start, width, v)
    return property(get, set_)


def _byte(v):
    v = int(v)
    if not 0 <= v <= 255:
        raise ValueError(f'byte value {v} outside 0..255')
    return v


class Appearance:
    """One appearance record. Every byte and bit the named fields do not cover round-trips unchanged."""

    def __init__(self, raw=None):
        self._b = bytearray(RECORD_SIZE if raw is None else raw)
        if len(self._b) != RECORD_SIZE:
            raise ValueError(f'appearance record is {len(self._b)} bytes, expected {RECORD_SIZE}')

    @classmethod
    def from_bytes(cls, b: bytes) -> 'Appearance':
        return cls(bytes(b))

    @classmethod
    def blank(cls) -> 'Appearance':
        """The game's reset record (f_70017c33f0): skin layers 0, shape slots untouched, no preset, neck medium."""
        a = cls()
        a._b[VALUES_OFFSET + 34:VALUES_OFFSET + N_VALUES] = bytes([UNTOUCHED]) * (N_VALUES - 34)
        a.head_shape = UNTOUCHED
        a.neck_size = 1
        return a

    def to_bytes(self) -> bytes:
        return bytes(self._b)

    def copy(self) -> 'Appearance':
        return Appearance(bytes(self._b))

    def _word0(self):
        return int.from_bytes(self._b[:8], 'little')

    def _bits(self, start, width):
        return (self._word0() >> start) & ((1 << width) - 1)

    def _set_bits(self, start, width, v):
        v = int(v)
        if not 0 <= v < 1 << width:
            raise ValueError(f'value {v} does not fit {width} bits')
        mask = ((1 << width) - 1) << start
        self._b[:8] = (self._word0() & ~mask | v << start).to_bytes(8, 'little')

    eye_color = _bit_field(1, 4)
    brow_style = _bit_field(6, 6)
    sideburns = _bit_field(12, 3)
    neck_size = _bit_field(20, 2)

    @property
    def is_face_scan(self) -> bool:
        return bool(self._bits(FACE_SCAN_BIT, 1))

    @is_face_scan.setter
    def is_face_scan(self, v):
        self._set_bits(FACE_SCAN_BIT, 1, 1 if v else 0)

    def get_fh_length(self, i: int) -> int:
        return self._bits(_fh_bit(i), 3)

    def set_fh_length(self, i: int, v: int):
        self._set_bits(_fh_bit(i), 3, v)

    @property
    def facial_hair_style(self) -> memoryview:
        return memoryview(self._b)[0x0C:0x10]

    @property
    def values(self) -> memoryview:
        return memoryview(self._b)[VALUES_OFFSET:VALUES_OFFSET + N_VALUES]

    skin_u = _byte_field(0x10)
    skin_v = _byte_field(0x11)
    brow_color_u = _byte_field(0x1D)
    brow_color_v = _byte_field(0x1E)
    facial_hair_color_u = _byte_field(0x1F)
    facial_hair_color_v = _byte_field(0x20)
    hair_color_u = _byte_field(0x21)
    hair_color_v = _byte_field(0x22)
    hair_roughness = _byte_field(0x24)
    head_shape = _byte_field(HEAD_SHAPE)
    hair_style = _byte_field(0x26)
    current_skin_effect = _byte_field(CURRENT_SKIN_EFFECT)   # m_nCurrentSkinEffect: Skin Complexion type


def _fh_bit(i):
    if not 0 <= i < 4:
        raise ValueError(f'facial hair layer {i} outside 0..3')
    return 32 + 3 * i


@dataclass
class FacePatch:
    picture: str                 # file name of the picture the values came from
    picture_sha1: str            # 40 lowercase hex
    arrived_ns: int              # when the picture arrived (time.time_ns)
    bytes_: dict = field(default_factory=dict)      # record offset -> byte value
    bits: list = field(default_factory=list)        # (first bit, width, value) in word 0, kept sorted

    def __post_init__(self):
        try:                                        # one order, so a patch equals its values file read back
            self.bits = sorted(tuple(b) for b in self.bits)
        except TypeError:
            pass                                    # check() names what is wrong

    def check(self):
        """ValueError unless every field is one the values file can carry and the game's editor could have set."""
        if not self.picture or not re.fullmatch(r'[\x20-\x7e]+', self.picture):
            raise ValueError(f'picture name {self.picture!r} must be printable ASCII on one line')
        if not re.fullmatch(r'[0-9a-f]{40}', self.picture_sha1):
            raise ValueError(f'sha1 {self.picture_sha1!r} must be 40 lowercase hex digits')
        if not _is_int(self.arrived_ns) or self.arrived_ns < 0:
            raise ValueError(f'arrived {self.arrived_ns!r} must be a non-negative integer')
        for off, v in self.bytes_.items():
            if not _is_int(off) or off not in WRITABLE_OFFSETS:
                raise ValueError(f'offset {off!r} is not writable')
            if not _is_int(v):
                raise ValueError(f'value {v!r} at {off:#x} is not an integer')
            _byte(v)
            if off == HEAD_SHAPE and not (v < N_PRESETS or v == UNTOUCHED):
                raise ValueError(f'head shape {v} outside 0..{N_PRESETS - 1} or {UNTOUCHED}')
            if off == CURRENT_SKIN_EFFECT:
                if v not in SKIN_EFFECTS:
                    raise ValueError(f'skin complexion type {v} outside 0..3 or 255')
            elif off >= VALUES_OFFSET and not (v <= SLIDER_MAX or v == UNTOUCHED):
                raise ValueError(f'slot {off - VALUES_OFFSET} value {v} outside 0..{SLIDER_MAX} or {UNTOUCHED}')
        seen = set()
        for start, width, v in self.bits:
            if not (_is_int(start) and _is_int(width)) or (start, width) not in WRITABLE_BITS:
                raise ValueError(f'bits ({start!r}, {width!r}) are not writable')
            if (start, width) in seen:
                raise ValueError(f'bits {start} {width} given more than once')
            seen.add((start, width))
            if not _is_int(v) or not 0 <= v < 1 << width:
                raise ValueError(f'value {v} does not fit {width} bits')

    def apply(self, app: Appearance) -> Appearance:
        """A copy of app with the patch written and the face-scan flag cleared (a scan would turn presets off)."""
        self.check()
        out = app.copy()
        for off, v in self.bytes_.items():
            out._b[off] = v
        for start, width, v in self.bits:
            out._set_bits(start, width, v)
        out.is_face_scan = False
        return out


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def values_text(p: FacePatch) -> str:
    p.check()
    lines = ['facescan-values 1', f'picture {p.picture}', f'sha1 {p.picture_sha1}', f'arrived {p.arrived_ns}']
    lines += [f'0x{off:03x} {p.bytes_[off]}' for off in sorted(p.bytes_)]
    lines += [f'bits {s} {w} {v}' for s, w, v in sorted(p.bits)]
    lines.append(f'end {len(p.bytes_) + len(p.bits)}')
    text = '\n'.join(lines) + '\n'
    if len(text) > MAX_TEXT:
        raise ValueError(f'values file would be {len(text)} bytes, limit {MAX_TEXT}')
    return text


_HEAD = (re.compile(r'facescan-values 1'), re.compile(r'picture ([\x20-\x7e]+)'), re.compile(r'sha1 ([0-9a-f]{40})'),
         re.compile(r'arrived (0|[1-9][0-9]*)'))
_BYTE = re.compile(r'0x([0-9a-f]{3}) (0|[1-9][0-9]{0,2})')
_BITS = re.compile(r'bits ([0-9]{1,2}) ([0-9]) ([0-9]{1,2})')
_END = re.compile(r'end (0|[1-9][0-9]*)')


def parse_values_text(text: str) -> FacePatch:
    """The patch a values file holds; ValueError on anything that values_text would not have written."""
    if not isinstance(text, str) or len(text) > MAX_TEXT or not text.endswith('\n') or not text.isascii():
        raise ValueError('values file must be ASCII, end with a newline and be at most 4096 bytes')
    lines = text[:-1].split('\n')
    if len(lines) < len(_HEAD) + 1:
        raise ValueError('values file is cut short')
    heads = [r.fullmatch(line) for r, line in zip(_HEAD, lines)]
    if not all(heads):
        raise ValueError('values file header is not "facescan-values 1", picture, sha1, arrived')
    end = _END.fullmatch(lines[-1])
    if not end:
        raise ValueError('values file does not finish with "end <count>"')
    body = lines[len(_HEAD):-1]
    if int(end.group(1)) != len(body):
        raise ValueError(f'values file says {end.group(1)} lines, holds {len(body)}')
    bytes_, bits = {}, []
    for line in body:
        m, b = _BYTE.fullmatch(line), _BITS.fullmatch(line)
        if m and not bits:
            bytes_[int(m.group(1), 16)] = int(m.group(2))
        elif b:
            bits.append(tuple(int(x) for x in b.groups()))
        else:
            raise ValueError(f'values file line {line!r} is not a byte or bits line in order')
    p = FacePatch(heads[1].group(1), heads[2].group(1), int(heads[3].group(1)), bytes_, bits)
    if values_text(p) != text:                  # catches order, duplicates and every non-canonical spelling
        raise ValueError('values file is not in canonical form (order, duplicates or spelling)')
    return p
