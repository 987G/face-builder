"""iPhone photos (HEIC): the picture inside the HEIF wrapper (ISO/IEC 23008-12), decoded by the FFmpeg that comes with
OpenCV.

A HEIC file is boxes: 'meta' lists the items, where their bytes lie (iloc), their properties (ipco, ipma: the decoder's
parameter sets hvcC, turns irot, mirrors imir, the colour profile colr) and what they are made of (iref). The main item
(pitm) is one HEVC frame ('hvc1'), or on phones a 'grid' of tiles, each an HEVC frame of its own. The frames are put
behind their parameter sets as a plain HEVC stream, decoded from memory and laid together. Anything unexpected is a
ValueError: the file is untrusted, every length is checked against what is there."""
import io
import struct

import numpy as np

MAX_PIXELS = 120_000_000
MAX_TILES = 512
START = b'\x00\x00\x00\x01'


def is_heic(data: bytes) -> bool:
    from .landmarks import HEIC_BRANDS
    return data[4:8] == b'ftyp' and data[8:12] in HEIC_BRANDS


def _boxes(b: bytes, at: int = 0):
    """(type, payload) of the boxes in b."""
    while at + 8 <= len(b):
        size, kind = struct.unpack_from('>I4s', b, at)
        head = 8
        if size == 1:
            if at + 16 > len(b):
                raise ValueError('a box is cut off')
            size, head = struct.unpack_from('>Q', b, at + 8)[0], 16
        elif size == 0:
            size = len(b) - at
        if size < head or at + size > len(b):
            raise ValueError('a box is longer than its place')
        yield kind, b[at + head:at + size]
        at += size


def _first(boxes, kind):
    return next((p for k, p in boxes if k == kind), None)


class _Reader:
    """Big-endian numbers one after the other; past the end is a ValueError."""

    def __init__(self, b):
        self.b, self.at = b, 0

    def take(self, n):
        if n < 0 or self.at + n > len(self.b):
            raise ValueError('cut off')
        self.at += n
        return self.b[self.at - n:self.at]

    def num(self, n):
        return int.from_bytes(self.take(n), 'big')


def _locations(p) -> dict:
    """iloc: item -> (construction method, [(offset, length)])."""
    r = _Reader(p)
    version = r.num(4) >> 24
    a, b = r.num(1), r.num(1)
    off, length, base, index = a >> 4, a & 15, b >> 4, (b & 15 if version in (1, 2) else 0)
    out = {}
    for _ in range(r.num(2 if version < 2 else 4)):
        item = r.num(2 if version < 2 else 4)
        method = r.num(2) & 15 if version in (1, 2) else 0
        r.num(2)
        start = r.num(base)
        parts = []
        for _ in range(r.num(2)):
            r.num(index)
            parts.append((start + r.num(off), r.num(length)))
        out[item] = (method, parts)
    return out


def _items(p) -> dict:
    """iinf: item -> its four-letter type."""
    r = _Reader(p)
    version = r.num(4) >> 24
    r.num(2 if version == 0 else 4)
    out = {}
    for kind, e in _boxes(p, r.at):
        if kind == b'infe':
            q = _Reader(e)
            v = q.num(4) >> 24
            if v >= 2:
                item = q.num(2 if v == 2 else 4)
                q.num(2)
                out[item] = q.take(4)
    return out


def _made_of(p) -> dict:
    """iref: item -> the items it is derived from, in order ('dimg')."""
    wide = 4 if p[0] else 2
    out = {}
    for kind, e in _boxes(p, 4):
        if kind == b'dimg':
            r = _Reader(e)
            item = r.num(wide)
            out[item] = [r.num(wide) for _ in range(r.num(2))]
    return out


def _properties(p) -> dict:
    """iprp: item -> its [(type, payload)] in the order they apply."""
    boxes = list(_boxes(p))
    shared = list(_boxes(_first(boxes, b'ipco') or b''))
    out = {}
    for kind, e in boxes:
        if kind != b'ipma':
            continue
        r = _Reader(e)
        flags = r.num(4)
        for _ in range(r.num(4)):
            item = r.num(2 if flags >> 24 == 0 else 4)
            for _ in range(r.num(1)):
                k = r.num(2) & 0x7fff if flags & 1 else r.num(1) & 0x7f
                if 0 < k <= len(shared):
                    out.setdefault(item, []).append(shared[k - 1])
    return out


def _parameter_sets(p) -> tuple:
    """hvcC: (the bytes of each frame part's length, the parameter sets as a stream)."""
    r = _Reader(p)
    r.take(21)
    size = (r.num(1) & 3) + 1
    out = b''
    for _ in range(r.num(1)):
        r.num(1)
        for _ in range(r.num(2)):
            out += START + r.take(r.num(2))
    return size, out


def _stream(data: bytes, size: int) -> bytes:
    """A frame's length-prefixed parts as a stream."""
    r, out = _Reader(data), []
    while r.at < len(data):
        out += [START, r.take(r.num(size))]
    return b''.join(out)


def _decode(stream: bytes, n: int) -> list:
    """n frames (RGB) of an HEVC stream."""
    import cv2
    source = io.BytesIO(stream)                          # held until after release(), which still reads from it
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [])
    try:
        out = []
        while cap.isOpened() and len(out) < n:
            ok, frame = cap.read()
            if not ok:
                break
            out.append(frame[:, :, ::-1])
    finally:
        cap.release()
    if len(out) != n:
        raise ValueError(f'{len(out)} of {n} parts of the picture could be decoded')
    return out


def read(data: bytes) -> tuple:
    """((H, W, 3) uint8 RGB, colour profile or None) of a HEIC file, turned upright. ValueError when it cannot be read."""
    try:
        return _read(data)
    except (IndexError, KeyError, struct.error, MemoryError) as e:
        raise ValueError(f'not a readable HEIC file ({type(e).__name__})') from None
    except Exception as e:
        if type(e).__module__.startswith('cv2'):
            raise ValueError('the picture could not be decoded') from None
        raise


def _read(data):
    meta = _first(_boxes(data), b'meta')
    if meta is None:
        raise ValueError('no meta box')
    boxes = list(_boxes(meta, 4))
    part = {k: _first(boxes, k) for k in (b'pitm', b'iloc', b'iinf', b'iprp')}
    if None in part.values():
        raise ValueError('a part of the meta box is missing')
    main = int.from_bytes(part[b'pitm'][4:8] if part[b'pitm'][0] else part[b'pitm'][4:6], 'big')
    where, kinds, props = _locations(part[b'iloc']), _items(part[b'iinf']), _properties(part[b'iprp'])
    idat, iref = _first(boxes, b'idat') or b'', _first(boxes, b'iref')

    def content(item):
        method, parts = where[item]
        source = data if method == 0 else idat
        if method > 1 or any(o + n > len(source) for o, n in parts):
            raise ValueError('an item lies outside the file')
        return b''.join(source[o:o + n] if n else source[o:] for o, n in parts)

    if main not in where or main not in kinds:
        raise ValueError('no main picture')
    if kinds[main] == b'grid':
        r = _Reader(content(main))
        r.num(1)
        wide = 4 if r.num(1) & 1 else 2
        rows, cols = r.num(1) + 1, r.num(1) + 1
        w, h = r.num(wide), r.num(wide)
        tiles = _made_of(iref or b'\x00' * 4).get(main, [])
        if len(tiles) != rows * cols or len(tiles) > MAX_TILES or not 0 < w * h <= MAX_PIXELS:
            raise ValueError('an odd grid')
    else:
        rows, cols, w, h, tiles = 1, 1, None, None, [main]
    stream, last = [], None
    for item in tiles:
        if kinds.get(item) not in (b'hvc1', b'hev1'):
            raise ValueError(f'a {kinds.get(item)} picture')
        config = _first(props.get(item, []), b'hvcC')
        if config is None:
            raise ValueError('no parameter sets')
        size, sets = _parameter_sets(config)
        stream.append((sets if sets != last else b'') + _stream(content(item), size))
        last = sets
    frames = _decode(b''.join(stream), len(tiles))
    th, tw = frames[0].shape[:2]
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError('tiles of several sizes')
    out = np.vstack([np.hstack(frames[k * cols:(k + 1) * cols]) for k in range(rows)])
    if w is None:
        shown = _first(props.get(main, []), b'ispe')
        w, h = struct.unpack('>II', shown[4:12]) if shown else (tw, th)
    if w > out.shape[1] or h > out.shape[0]:
        raise ValueError('the tiles do not cover the picture')
    out, profile = out[:h, :w], None
    for kind, p in props.get(main, []):                  # in the order they are listed
        if kind == b'irot':
            out = np.rot90(out, p[0] & 3)                # quarter turns to the left
        elif kind == b'imir':
            out = out[::-1] if p[0] & 1 == 0 else out[:, ::-1]      # 0: top and bottom change places
        elif kind == b'colr' and p[:4] in (b'prof', b'rICC'):
            profile = p[4:]
    if profile is None:
        c = _first(props.get(tiles[0], []), b'colr') or b''
        profile = c[4:] if c[:4] in (b'prof', b'rICC') else None
    return np.ascontiguousarray(out), profile
