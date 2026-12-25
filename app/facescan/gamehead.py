"""Template head: the Switch base head (AND\\CHARACTERS\\HEADS\\BASE_HEAD\\BASE_HEAD.MOD) read from the player's install,
plus its mapping into the PS4 Base_Head2017 vertex numbering that face_scan.obj uses.

Self-contained IFF0 reader (no imports from other mods). File facts:
- BASE_HEAD.MOD: description. CLAS_VBO = 0x40-byte headers (u32 vertex count, u32 buffer index, u16 stride, u16 layout).
  VOIDDRBL = draw records, their offsets in INT0DRBL (16-byte rows, u32 offset at +8); a record starts 0xfffffffe,
  u32 word 3 = vertex count, words 12 / 13 = LOD-0 index count / index start.
- BASE_HEAD.<buffer>.MOD: one VOID_VBO each. .1 Positions (4 x float16, stride 8), .2 Normals (10-10-10-2 signed),
  .3 VertexData (Tangent 10-10-10-2, then UV_color 4 x unorm16; stride 12). .0 holds VOID_EBO (u16 indices, all LODs).
- Draw records in order: head01 (3125), head01 lowLod part (128), allTeeth, allEyeLashes, insideMouth, eyes.
  Indices of a part are relative to the part's first vertex; parts' vertices follow each other.
- CROSS\\...\\BASE_HEAD_TOPOLOGY.6.MOD: VOID_VBO of 20949 rows x 4 int32. head01 part 0 vertex j <-> row j,
  part 1 vertex j <-> row 17368 + j. Column 0 = OBJ v index, column 1 = OBJ vn index
  in the file, but the game copies column 0 over column 1 (f_70011c0810), so it reads vn by the v index.
"""
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_VERTS = 3861
N_MEX = 17800
HEAD_PARTS = ((0, 3125, 0), (3125, 128, 17368))   # (first Switch vertex, count, first topology row)
N_HEAD01 = 3253
TOPO_ROWS = 20949
BASE = 'AND/CHARACTERS/HEADS/BASE_HEAD/BASE_HEAD'
TOPOLOGY = 'CROSS/CHARACTERS/HEADS/BASE_HEAD/BASE_HEAD_TOPOLOGY.6.MOD'


@dataclass
class GameHead:
    pos: np.ndarray        # (3861, 3) float64, feet
    nrm: np.ndarray        # (3861, 3) float64
    uv: np.ndarray         # (3861, 2) float64, UV_color u, v in 0..1
    tris: np.ndarray       # (T, 3) int, head01 LOD-0 triangles of parts 0 and 1 (indices < 3253)
    mex_v: np.ndarray      # (3253,) int, OBJ v index of each head01 vertex
    mex_vn: np.ndarray     # (3253,) int, column 1 of MexIndices; the game ignores it (f_70011c0810 copies column 0
                           # over it), so the scan OBJ puts normals at mex_v rows
    n_head01: int = N_HEAD01


def chunks(b):
    """{tag: (a, payload)} of the top level of an IFF0 file (16-byte chunk headers: tag[8], u32 a, u32 size); the
    first chunk of each tag wins."""
    out, off = {}, 0x10
    while off + 16 <= len(b):
        tag = b[off:off + 8]
        if not re.fullmatch(rb'[A-Z0-9_]{8}', tag):
            break
        a, size = struct.unpack_from('<II', b, off + 8)
        out.setdefault(tag.decode(), (a, b[off + 16:off + 16 + size]))
        off += 16 + size
    return out


def _rows(raw, n, stride, off, width):
    return np.frombuffer(raw[:n * stride], np.uint8).reshape(n, stride)[:, off:off + width].copy()


def _packed_1010102(rows):
    """(n, 3) float64 from packed signed 10-10-10 (+2) words, /511."""
    w = rows.view('<u4')[:, 0]
    out = []
    for k in range(3):
        v = ((w >> (10 * k)) & 0x3FF).astype(np.int32)
        out.append(np.where(v >= 512, v - 1024, v) / 511.0)
    return np.stack(out, 1)


def _vbo(romfs, buffer):
    a, raw = chunks((romfs / f'{BASE}.{buffer}.MOD').read_bytes())['VOID_VBO']
    if a != N_VERTS:
        raise ValueError(f'BASE_HEAD.{buffer}.MOD: {a} vertices, expected {N_VERTS}')
    return raw


def load_head(romfs: Path) -> GameHead:
    romfs = Path(romfs)
    desc = chunks((romfs / f'{BASE}.MOD').read_bytes())
    a, p = desc['CLAS_VBO']
    strides = {}
    for i in range(a):
        cnt, bi, stride, _ = struct.unpack_from('<IIHH', p, i * 0x40)
        if bi in (1, 2, 3) and cnt != N_VERTS:
            raise ValueError(f'buffer {bi}: {cnt} vertices, expected {N_VERTS}')
        strides[bi] = stride
    if (strides.get(1), strides.get(2), strides.get(3)) != (8, 4, 12):
        raise ValueError(f'unexpected buffer strides {strides}')

    pos = _rows(_vbo(romfs, 1), N_VERTS, 8, 0, 6).view('<f2').astype(np.float64)
    nrm = _packed_1010102(_rows(_vbo(romfs, 2), N_VERTS, 4, 0, 4))
    uv = _rows(_vbo(romfs, 3), N_VERTS, 12, 4, 4).view('<u2').astype(np.float64) / 65535.0

    _, offs = desc['INT0DRBL']
    _, recs = desc['VOIDDRBL']
    ebo_n, ebo = chunks((romfs / f'{BASE}.0.MOD').read_bytes())['VOID_EBO']
    idx = np.frombuffer(ebo[:ebo_n * 2], '<u2').astype(np.int64)
    tris, first = [], 0
    for part, (v0, count, _) in enumerate(HEAD_PARTS):
        w = struct.unpack_from('<14I', recs, struct.unpack_from('<I', offs, part * 16 + 8)[0])
        if w[0] != 0xFFFFFFFE or w[3] != count or first != v0:
            raise ValueError(f'draw record {part} does not look like head01 ({w[0]:#x}, {w[3]} vertices)')
        n, start = w[12], w[13]
        tris.append(idx[start:start + n].reshape(-1, 3) + v0)
        first += count
    tris = np.concatenate(tris)

    _, topo = chunks((romfs / TOPOLOGY).read_bytes())['VOID_VBO']
    m = np.frombuffer(topo[:TOPO_ROWS * 16], '<i4').reshape(TOPO_ROWS, 4)
    rows = np.concatenate([m[r0:r0 + count] for _, count, r0 in HEAD_PARTS])
    mex_v, mex_vn = rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64)
    if mex_v.max() >= N_MEX or mex_vn.max() >= N_MEX or min(mex_v.min(), mex_vn.min()) < 0:
        raise ValueError('topology indices outside the mex numbering')
    return GameHead(pos=pos[:, :3].copy(), nrm=nrm, uv=uv[:, :2].copy(), tris=tris, mex_v=mex_v, mex_vn=mex_vn)
