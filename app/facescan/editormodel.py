"""The game's face editor, offline: appearance record -> 335 blendshape weights -> head mesh (game 1.0.20).

Port of the research decoders in evidence\\editor (EDITOR.md sections 3 and 4; capmod.py, morphs.py, editor_head.py):
- weights() mirrors f_700169c4f0 (+ f_700169c338 Mouth_Fix); head_for() mirrors the CPU morph path f_70012aa670,
  pos = base + sum_s w_s * delta_s, in feet.
- Tables from the exe live in data\\editor_tables.json (tools\\make_editor_tables.py); the blendshapes are decoded from
  AND\\CREATEPLAYER\\CREATEPLAYERHEAD_2017.MOD + .0.MOD in the player's install and cached in data\\cap_morphs.npz.
  Both files are generated and gitignored.

CREATEPLAYERHEAD_2017 file facts: IFF0 chunks as in gamehead.py, but .0.MOD holds one VOID_VBO per buffer (in CLAS_VBO
order). Buffer 1 = positions (f16 x 4, stride 8), buffer 4 = bit-packed blendshape deltas. Six draw records (head01,
head01 low part, teeth, lashes, inside mouth, eyes) whose vertices follow each other; the head01 base positions equal
BASE_HEAD's. Per record: +0x0C u32 vertex count, +0x10 u16 shape count N, +0x2E u16 offset of u16[N] shape indices,
+0x28/+0x2A u16 attribute descriptor count/offset (0x18 bytes each), +0x18 i32 decoder table offset (16-byte entries:
f32 scale, i32 bias, u8 bits, pad, u16 bit offset). The compressed position-delta descriptor (flags bit 1, u16 +0x0C = N)
has i32 +8 = offset of N 0x14-byte shape entries: +0 u32 data byte offset in buffer 4, +4 i32 offset of the affected
vertex count, +0x0A u16 record bits, +0x0C u16 first of 5 decoders (x, y, z, vertex index, occlusion).
"""
import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .appearance import UNTOUCHED, Appearance

DATA = Path(__file__).resolve().parent / 'data'
TABLES = DATA / 'editor_tables.json'
CACHE = DATA / 'cap_morphs.npz'
CAP = 'AND/CREATEPLAYER/CREATEPLAYERHEAD_2017'
N_SHAPES = 335
N_VERTS = 3861
N_RECORDS = 6
N_VALUES = 194

MALE_PRESETS = (*range(0, 85), *range(139, 169))
FEMALE_PRESETS = tuple(range(85, 139))
SHAPE_SLOTS = range(34, 183)
# EDITOR.md section 3: the face shape slots under each editor tile (the tile is read from the slot names).
TILES = {
    'HEAD': (*range(34, 50), 153, 154, 155, 156, 174, 175),
    'EYES': (*range(55, 66), *range(167, 172), *range(176, 182)),
    'EYEBROWS': (*range(66, 77), 161, 162),
    'NOSE': (*range(77, 99), 165),
    'EARS': (*range(99, 117), 182),
    'JAW_CHIN': (*range(117, 123), 163, *range(142, 148)),
    'MOUTH': (*range(123, 142), 166),
    'FACE': (*range(50, 55), 157, 158, 159, 160, 172, 173),
    'NECK': (*range(148, 153), 164),
}

MOUTH_FIX = 159
# f_700169c338: Mouth_Fix = sum of ramp(w[shape], a..b -> c..d) over JawProtrude, MouthRegionDepth, LipBelowDepth,
# LipBottomDepth.
MOUTH_FIX_RAMPS = ((42, 0.0, 1.0, 0.0, 0.5), (88, 0.0, 0.5, 0.0, 0.25), (82, 0.0, 1.0, 0.0, 0.25),
                   (79, 0.0, 1.0, 0.0, 0.25))
NECK_SHAPES = (142, 141, 140, 119, 120, 121, 332, 331, 333)     # zeroed after the slider loop
NECK_SMALL, NECK_LARGE = 142, 140
FEM_NECK_SMALL, FEM_NECK_FINAL, FEM_NECK_LARGE = 331, 332, 333


@dataclass
class EditorTables:
    names: list                  # 335 shape names
    slot: np.ndarray             # (335,) int16 appearance value slot per shape, -1 none
    lohi: np.ndarray             # (335, 2) weight at value 1 and at value 101
    pairs: list                  # [(pos, neg)] shapes sharing one slider
    slot_offset: dict            # JSON key -> record offset (0x2e + slot)
    eye_colours: np.ndarray      # (14, 3) RGB 0..1, same space as face_scan.csv "Iris color"


@dataclass
class EditorModel:
    base: np.ndarray             # (3861, 3) float64 feet
    deltas: np.ndarray           # (335, 3861, 3) float32 feet at weight 1
    tables: EditorTables


def load_tables(path: Path = TABLES) -> EditorTables:
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    sh = d['shapes']
    if len(sh) != N_SHAPES or len(d['eye_colours']) != 14:
        raise ValueError(f'{path}: {len(sh)} shapes and {len(d["eye_colours"])} eye colours, expected 335 and 14')
    return EditorTables(names=[s['name'] for s in sh], slot=np.array([s['slot'] for s in sh], np.int16),
                        lohi=np.array([[s['lo'], s['hi']] for s in sh], np.float64),
                        pairs=[(int(p), int(n)) for p, n in d['pairs']],
                        slot_offset={s['key']: s['offset'] for s in d['slots']},
                        eye_colours=np.array(d['eye_colours'], np.float64))


def preset_shape(head_shape: int) -> int:
    """m_nHeadShape (0..168) -> its preset shape index (f_700169c4f0)."""
    v = head_shape
    if v < 0x14: o = 0xa2
    elif v < 0x28: o = 0xa5
    elif v < 0x32: o = 0xaf
    elif v < 0x55: o = 0xb1
    elif v < 0x8b: o = 0xc0
    elif v < 0x8e: o = 0x2b
    elif v < 0x98: o = 0x3f
    else: o = 0x6c if v > 0x99 else 0x49
    return o + v


def _ramp(x, a, b, c, d):            # f_70013f1050
    t = -1.0 if a == b else (x - a) / (b - a)
    return c + min(max(t, 0.0), 1.0) * (d - c)


def weights(model: EditorModel, app: Appearance, female: bool = False) -> np.ndarray:
    """The 335 blendshape weights the game gives this record."""
    t = model.tables
    w = np.zeros(N_SHAPES)
    hs = app.head_shape
    if hs < 169 and not app.is_face_scan:
        w[preset_shape(hs)] = 1.0
    vals = app.values
    pos_of = {p: (p, n) for p, n in t.pairs} | {n: (p, n) for p, n in t.pairs}
    for s in range(N_SHAPES):
        sid = int(t.slot[s])
        if sid < 0 or sid >= N_VALUES or vals[sid] & 0x80:      # no slider, or 0xFF = never touched
            continue
        tt = (vals[sid] - 1) / 100.0
        if s in pos_of:
            p, n = pos_of[s]
            x = -t.lohi[n][1] + (t.lohi[p][1] + t.lohi[n][1]) * tt
            w[s] = max(x, 0.0) if s == p else max(-x, 0.0)
        else:
            lo, hi = t.lohi[s]
            w[s] = lo + (hi - lo) * tt
    w[MOUTH_FIX] = sum(_ramp(w[s], a, b, c, d) for s, a, b, c, d in MOUTH_FIX_RAMPS)
    w[list(NECK_SHAPES)] = 0.0
    neck = app.neck_size
    if neck == 2:
        w[FEM_NECK_LARGE if female else NECK_LARGE] = 1.0
    elif neck == 0:
        w[FEM_NECK_SMALL if female else NECK_SMALL] = 1.0
    if female:
        w[FEM_NECK_FINAL] = 1.0
    return w


def head_for(model: EditorModel, app: Appearance, female: bool = False) -> np.ndarray:
    """(3861, 3) vertex positions in feet of the head this record makes."""
    w = weights(model, app, female)
    nz = np.flatnonzero(w)
    return model.base + np.tensordot(w[nz], model.deltas[nz], axes=1)


def neutral_value(model: EditorModel, slot: int) -> float:
    """The (fractional) slider value at which the slot's shapes have weight 0."""
    t = model.tables
    shapes = np.flatnonzero(t.slot == slot)
    if not len(shapes):
        raise ValueError(f'slot {slot} drives no shape')
    for p, n in t.pairs:
        if p in shapes:
            return 1 + 100 * t.lohi[n][1] / (t.lohi[p][1] + t.lohi[n][1])
    lo, hi = t.lohi[shapes[0]]
    return 1 - 100 * lo / (hi - lo)


# ---- CREATEPLAYERHEAD_2017 decoder ----

def _chunks(b):
    """{tag: [(a, payload), ...]} of the top level of an IFF0 file, every chunk kept in order."""
    out, off = {}, 0x10
    while off + 16 <= len(b):
        tag = b[off:off + 8]
        if not re.fullmatch(rb'[A-Za-z0-9_ ]{8}', tag):
            break
        a, size = struct.unpack_from('<II', b, off + 8)
        out.setdefault(tag.decode(), []).append((a, b[off + 16:off + 16 + size]))
        off += 16 + size
    return out


def _bits(words, base_byte, bitpos, nb):
    """nb bits LSB-first at bit positions bitpos past byte base_byte (4-aligned) of little-endian u32 words."""
    if nb == 0:
        return np.zeros(len(bitpos), np.int64)
    w0 = base_byte // 4 + (bitpos >> 5)
    lo = words[w0].astype(np.uint64) | (words[w0 + 1].astype(np.uint64) << np.uint64(32))
    return ((lo >> (bitpos & 31).astype(np.uint64)) & np.uint64((1 << nb) - 1)).astype(np.int64)


def _record_shapes(r, words):
    """{shape index: (vertex index in the part, (n, 3) delta)} of one draw record."""
    nverts = struct.unpack_from('<I', r, 0x0C)[0]
    nsh = struct.unpack_from('<H', r, 0x10)[0]
    shl = struct.unpack_from(f'<{nsh}H', r, struct.unpack_from('<H', r, 0x2E)[0])
    dec_off = struct.unpack_from('<i', r, 0x18)[0]
    na, a_off = struct.unpack_from('<H', r, 0x28)[0], struct.unpack_from('<H', r, 0x2A)[0]
    pd = None
    for i in range(na):
        o = a_off + i * 0x18
        if r[o] & 2 and struct.unpack_from('<H', r, o + 0x0C)[0] == nsh:
            pd = o
    out = {}
    if nsh == 0:
        return nverts, out
    if pd is None:
        raise ValueError('draw record has shapes but no compressed position-delta descriptor')
    ent0 = pd + struct.unpack_from('<i', r, pd + 8)[0]
    for k in range(nsh):
        e = ent0 + k * 0x14
        doff, rel = struct.unpack_from('<Ii', r, e)
        stride, di = struct.unpack_from('<HH', r, e + 10)
        n = struct.unpack_from('<i', r, e + rel)[0]
        pos = np.arange(n, dtype=np.int64) * stride
        comp = []
        for j in range(4):
            sc, bias, nb, bo = struct.unpack_from('<fiBxH', r, dec_off + (di + j) * 16)
            raw = _bits(words, doff, pos + bo, nb) + bias
            comp.append(raw if j == 3 else raw * np.float64(sc))
        vidx = comp[3]
        if n and (vidx.min() < 0 or vidx.max() >= nverts):
            raise ValueError(f'shape {shl[k]}: vertex index outside the part')
        out[shl[k]] = (vidx, np.stack(comp[:3], 1))
    return nverts, out


def _decode(romfs: Path):
    desc = _chunks((romfs / f'{CAP}.MOD').read_bytes())
    data = _chunks((romfs / f'{CAP}.0.MOD').read_bytes())
    n_vbo, cv = desc['CLAS_VBO'][0]
    vbos = {}
    for i in range(n_vbo):
        cnt, bi, stride, _ = struct.unpack_from('<IIHH', cv, i * 0x40)
        vbos[bi] = (cnt, stride, data['VOID_VBO'][i][1])
    cnt, stride, raw = vbos[1]
    if (cnt, stride) != (N_VERTS, 8):
        raise ValueError(f'CAP positions: {cnt} x {stride}, expected {N_VERTS} x 8')
    base = np.frombuffer(raw[:N_VERTS * 8], '<f2').reshape(-1, 4)[:, :3].astype(np.float64)
    blob = vbos[4][2]
    words = np.concatenate([np.frombuffer(blob[:len(blob) // 4 * 4], '<u4'), np.zeros(2, '<u4')])
    n_rec, offs = desc['INT0DRBL'][0]
    _, recs = desc['VOIDDRBL'][0]
    if n_rec != N_RECORDS:
        raise ValueError(f'CAP head has {n_rec} draw records, expected {N_RECORDS}')
    starts = [struct.unpack_from('<I', offs, i * 16 + 8)[0] for i in range(n_rec)]
    deltas = np.zeros((N_SHAPES, N_VERTS, 3), np.float32)
    first = 0
    for i, o in enumerate(starts):
        e = starts[i + 1] if i + 1 < n_rec else len(recs)
        nverts, shapes = _record_shapes(recs[o:e], words)
        for s, (vi, d) in shapes.items():
            if s >= N_SHAPES:
                raise ValueError(f'draw record {i}: shape index {s}, the editor has {N_SHAPES}')
            np.add.at(deltas[s], first + vi, d.astype(np.float32))
        first += nverts
    if first != N_VERTS:
        raise ValueError(f'CAP draw records hold {first} vertices, expected {N_VERTS}')
    return base, deltas


def _stamp(romfs):
    out = []
    for suffix in ('.MOD', '.0.MOD'):
        st = (romfs / f'{CAP}{suffix}').stat()
        out += [st.st_size, st.st_mtime_ns]
    return np.array(out, np.int64)


def load_model(romfs: Path, *, cache: Path = CACHE, tables: EditorTables = None) -> EditorModel:
    """The editor model from the player's install; the decoded blendshapes are cached next to the tables and decoded
    again when either game file's size or modification time changes."""
    romfs, cache = Path(romfs), Path(cache)
    tables = tables or load_tables()
    stamp = _stamp(romfs)
    if cache.is_file():
        try:
            with np.load(cache) as z:
                if np.array_equal(z['stamp'], stamp):
                    return EditorModel(base=z['base'], deltas=z['deltas'], tables=tables)
        except (OSError, KeyError, ValueError):
            pass
    base, deltas = _decode(romfs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, stamp=stamp, base=base, deltas=deltas)
    os.replace(tmp, cache)
    return EditorModel(base=base, deltas=deltas, tables=tables)
