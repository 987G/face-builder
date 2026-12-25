"""Eyebrows, facial hair and hair from the photo, as the editor's own styles and colours (DESIGN2.md 6.3; Task M2).

The look detectors (lookdetect, Task T2: learned from our own labels of the official headshots) say the facial hair
family and length and the brow thickness class; the in-game catalogue (catalogue_match: the photo laid into the
catalogue's face frame and compared with how the game draws every option) picks the style within them:
- facial hair: clean -> no layer (never a false beard); else the family's best catalogue style at the detected length
  (choose_in_family; stubble / short / long -> Stubble / Medium / Full, the stubble family always Stubble); one
  layer (two only for moustache + chin when no combined style exists), the record's fourth always none; no sideburns;
- brows: the best-scoring catalogue brow of the detected class (match_looks) or the roster's commonest of the class
  (safe_looks, the lookalike route);
- hair: the hair model (hairdetect, Task T3: learned on capless faces) reads the photo's hair; no cap -> the game style
  of its class (hairdetect.choose_style); a cap or hat (the model's hat pixels over the crown) -> a short style, or
  the medium / long style of the hair seen below the brim; with the word model (hairwords, Task T5: learned on our
  labels of real player photos) its words decide: the cap (also one the hair model missed), the amount's class and the
  texture's styles (hairdetect.choose_style_for), a medium style for hair hanging below a brim; locs, braids or twists
  seen hanging beside a man's face (locs, look check 8) take the game's dreads of that length instead;
- a female body: the female default brow (the catalogue has the male brows only) and never facial hair.
Colours (as Task 8; match.py replaces them with lookcolour.pick's): the fitted editor head (head_for of the ShapeFit)
is posed on the photo's face points (head_camera); every texel of its texture layout (TEX_WH) gets the photo's colour
where seen (photo_view) and a hair-vs-skin map (DARK_LO..DARK_HI below the cheek skin); the colour is the median
photo colour where the chosen style's texture mask (tools\\make_editor_tables.py) and the map agree, PHOTO_GAIN /
PHOTO_CHROMA, then the nearest natural colour of the game's hair palette (HairPalette_1) as U = column, V = row.
Every look field is written, "none" values included (an unset field would keep the old face's), and so are the
colorization contrast and the hair strand colour (NEUTRAL_HAIR_EXTRAS: none).
The texture-layout helpers (texel_map, seen_by_camera, _bilinear, _smoothstep) came here from v1's paint.py (Task T4).
"""
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import skin
from .appearance import Appearance

if TYPE_CHECKING:                       # catalogue_match imports this module's constants
    from .catalogue_match import Catalogue

DATA = Path(__file__).resolve().parent / 'data'
TABLES = DATA / 'editor_tables.json'
MASKS = DATA / 'style_masks.npz'
FT = 304.8
TEX_WH = (512, 256)              # texture layout grid = the 4096 x 2048 layer canvas / 8 (the masks' scale)

# record fields (appearance.py / EDITOR.md section 2)
BROW_BITS = (6, 6)
SIDEBURN_BITS = (12, 3)
FH_STYLE = (0x0C, 0x0D, 0x0E, 0x0F)
FH_LENGTH_BITS = tuple((32 + 3 * i, 3) for i in range(4))
BROW_UV, FH_UV, HAIR_UV = (0x1D, 0x1E), (0x1F, 0x20), (0x21, 0x22)
HAIR_STYLE, HAIR_ROUGHNESS = 0x26, 0x24
BROW_NULL = 17
HEADBANDS = range(109, 113)      # hair styles 109..112: headbands and a dorag (f_7001698360), never guessed
CAP_HAIR_STYLE = 133             # CAP_ShortSweptMidFade: short, and the game's own pick for many generic players
ROUGHNESS = 0                    # what most of the game's generic players have
# no colorization contrast change and no strand colouring (preset None): of the 2,055 styled players in the roster
# save, 2,054 have 0 at 0x23 and about 2,016 have 0 at each of 0x29..0x2D (evidence\v2-labels rows). Always written,
# so an old face's highlights do not stay on the new hair
NEUTRAL_HAIR_EXTRAS = {0x23: 0, 0x29: 0, 0x2A: 0, 0x2B: 0, 0x2C: 0, 0x2D: 0}

# hair-vs-skin map of the texture view (colours)
DARK_LO, DARK_HI = 6.0, 20.0     # L* below the cheeks' skin: 0 at DARK_LO, 1 at DARK_HI
FACING_LO, FACING_HI = 0.25, 0.55
VIS_TOL_MM = 4.0                 # a texel this far behind the nearest surface the camera sees still counts as seen
VIS_SIDE = 384                   # the visibility z-buffer's longest side, pixels
COLOUR_MIN = 0.5                 # texels used for a colour: chosen mask and hair map both at least this
PHOTO_GAIN = 0.1                 # linear-light factor from the photo's hair colour to the palette's albedo: the
                                 # game's hair albedo is far darker than studio-lit hair (labelled brows: median
                                 # palette / photo luminance 0.13)
PHOTO_CHROMA = 0.5               # the photo colour's CIELAB chroma is halved (skin shows through thin hair)
# safe defaults (safe_looks, the lookalike route)
SAFE_BROW = {'male': 1, 'female': 18}   # male CAP_EBNormal2: the brow of 403 of the roster save's 2,061 styled players,
                                 # the most common (next: CAP_EBBushyShort, 287); female: the medium brow above
TRIM_BEARD = 27                  # mask_beard_fuller: the shortest full-coverage trim: drawn on the skin only (no 3D
                                 # strands, so nothing grows off the face, unlike Au Natural), covering 88 % of the
                                 # moustache, 91 % of the chin and 97 % of the jaw line masks; 53 roster players wear it
TIE_DE = 0.5                     # palette entries this close (CIELAB) to the nearest count as equally near

# cap test (picture pixels, in units of the distance between the eyes' outer corners)
EYE_OUTER = (33, 263)
BROW_TOP = (70, 63, 105, 66, 107, 336, 296, 334, 293, 300)
BROW_ENDS = (70, 300)
CAP_BAND = (0.2, 0.6)            # band from this far above the brows' top to this far
CAP_NOT_SKIN = 15.0              # CIELAB distance from the cheek skin above which a pixel is "not skin"
CAP_SHARE = 0.6                  # share of the band that must be not skin
CAP_FLAT = 6.0                   # and its median local L* contrast at most this (hair has strands)
CAP_SCALE = 100.0                # the band is measured at this many pixels between the eyes' outer corners

EYES = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
        (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466))
LIPS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)


@dataclass
class LookFields:
    bytes_: dict                                   # record offset -> byte
    bits: list                                     # (first bit, width, value) in word 0
    notes: list = field(default_factory=list)
    cap: bool = False                              # a cap was seen over the hair
    calls: object = None                           # lookdetect.LookCalls: what the detectors read from the photo
    hair: object = None                            # hairdetect.HairReading (capped = the cap decision used)
    words: object = None                           # hairwords.WordsReading of the hair's picture (Task T5), or None
    beard_words: dict = None                       # beard colour word -> probability (a beard detected), or None


@dataclass
class StyleTables:
    masks: dict                  # group -> (N, h, w) float32 0..1, cropped
    origin: dict                 # group -> (x, y) of the crop on the TEX_WH grid
    brows: list                  # JSON rows (index, mask, sex)
    facial_hair: list
    sideburns: list
    hair: list
    palette: np.ndarray          # (256, 256, 3) sRGB 0..1, [V, U]
    natural_v0: int


@lru_cache(maxsize=2)
def _load(tables: str, masks: str) -> StyleTables:
    d = json.loads(Path(tables).read_text(encoding='utf-8'))
    if 'brows' not in d:
        raise FileNotFoundError(f'{tables} has no look styles: run tools\\make_editor_tables.py with --romfs')
    with np.load(masks, allow_pickle=False) as z:
        groups = ('brows', 'facial_hair', 'sideburns', 'hair')
        m = {g: z[g].astype(np.float32) / 255 for g in groups}
        o = {g: tuple(int(v) for v in z[g + '_origin']) for g in groups}
        pal = z['hair_palette'].astype(np.float64) / 255
    return StyleTables(m, o, d['brows'], d['facial_hair'], d['sideburns'], d['hair'], pal,
                       int(d['hair_palette']['natural_v0']))


def load_style_tables(tables: Path = TABLES, masks: Path = MASKS) -> StyleTables:
    """The look styles of editor_tables.json and their masks (style_masks.npz). FileNotFoundError if either is
    missing or the JSON was made without --romfs."""
    if not Path(masks).is_file():
        raise FileNotFoundError(f'{masks} is missing: run tools\\make_editor_tables.py with --romfs')
    return _load(str(tables), str(masks))


# ---- colours --------------------------------------------------------------------------------------------------------

def palette_uv(srgb, tables: StyleTables, chroma: float = 1.0) -> tuple:
    """(U, V): the natural colour of the hair palette nearest to an sRGB colour (0..1) in CIELAB. The dark corner of
    the palette repeats colours (block compression), so among the entries within TIE_DE of the nearest the middle one
    (median U and V) is taken. chroma scales the colour's CIELAB a*, b* first."""
    pal = tables.palette[tables.natural_v0:]
    target = skin._lab(np.asarray(srgb, float)) * np.array([1.0, chroma, chroma])
    d = np.linalg.norm(skin._lab(pal) - target, axis=-1)
    v, u = np.nonzero(d <= d.min() + TIE_DE)
    return int(np.median(u).round()), int(np.median(v).round()) + tables.natural_v0


def photo_colour_uv(srgb, tables: StyleTables) -> tuple:
    """(U, V) of a hair colour measured on the photo: PHOTO_GAIN, PHOTO_CHROMA, then palette_uv."""
    return palette_uv(skin.to_srgb(skin.to_linear(np.asarray(srgb, float)) * PHOTO_GAIN), tables, PHOTO_CHROMA)


# ---- the photo in the head's texture layout -------------------------------------------------------------------------

_texel_cache = {}


def texel_map(head, w, h):
    """(tid (h, w) int32 row of head.tris or -1, bary (h, w, 3)): which head01 triangle covers each texel of a w x h
    texture in the texture layout (texel (col, row) is (u, v) = ((col + 0.5) / w, (row + 0.5) / h), v = 0 at the top).
    Cached per head and size."""
    from .raster import raster
    key = (id(head), head.uv.ctypes.data, w, h)
    if key not in _texel_cache:
        tid, bary, _ = raster(head.uv * np.array([w, h], float), head.tris, w, h)
        _texel_cache.clear()
        _texel_cache[key] = (tid, bary)
    return _texel_cache[key]


def _smoothstep(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _bilinear(img, xy):
    h, w = img.shape[:2]
    x = np.clip(xy[:, 0] - 0.5, 0, w - 1)
    y = np.clip(xy[:, 1] - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    top = im[y0, x0] * (1 - fx) + im[y0, x1] * fx
    bot = im[y1, x0] * (1 - fx) + im[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def seen_by_camera(head, pos, cam, p, xy):
    """True where a point on the head `pos` (p, feet; xy its photo pixels through `cam`) is not hidden behind
    another part of the head (a coarse z-buffer of head01 in the photo)."""
    from .raster import raster
    n = head.n_head01
    w, h = cam.image_wh
    k = min(1.0, VIS_SIDE / max(w, h))
    vxy = cam.project(pos[:n]) * k
    depth = (cam.s * pos[:n] @ cam.r.T + cam.t)[:, 2]
    gw, gh = max(1, int(np.ceil(w * k))), max(1, int(np.ceil(h * k)))
    _, _, zbuf = raster(vxy, head.tris, gw, gh, depth)
    # the farthest surface among the 3 x 3 pixels round each one: a coarse z-buffer on a steep slope (the side of the
    # nose) must not hide a point that is on that slope; real occluders (a cheek in front of an ear) are far nearer
    pad = np.pad(zbuf, 1, constant_values=-np.inf)
    zmin = np.min([pad[1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    z = (cam.s * p @ cam.r.T + cam.t)[:, 2]
    ix = np.clip((xy[:, 0] * k).astype(int), 0, gw - 1)
    iy = np.clip((xy[:, 1] * k).astype(int), 0, gh - 1)
    return z >= zmin[iy, ix] - VIS_TOL_MM / FT * cam.s


def head_camera(points, pos, head, corr, image_wh):
    """fit.Camera putting the head `pos` (feet) on the photo's face points: weighted pose of its matched surface
    points, plus a smooth pixel correction near the face (so the head's matched surface points land on the photo's
    points)."""
    from .fit import Camera, WARP_SMOOTH, _rbf, near_face, point_weights, pose, surface_points
    points = np.asarray(points, float)
    q = points[:468] * np.array([1.0, -1.0, -1.0])
    centres = surface_points(pos, head, corr)
    s, r, t = pose(centres, q, point_weights(head, corr))
    cam = Camera(s=float(s), r=r, t=t, image_wh=tuple(image_wh))
    c_mm = centres * FT
    corr_px = _rbf(c_mm, points[:468, :2] - cam.project_pose(centres), np.ones(468), WARP_SMOOTH)
    cam.warp = lambda p_mm: corr_px(p_mm) * near_face(p_mm, c_mm)[:, None]
    return cam


def _polygon_mask(points, polys, wh):
    from PIL import Image, ImageDraw
    im = Image.new('L', tuple(wh), 0)
    draw = ImageDraw.Draw(im)
    for poly in polys:
        draw.polygon([tuple(points[i, :2]) for i in poly], fill=255)
    return np.asarray(im) > 0


@dataclass
class View:
    colour: np.ndarray           # (256, 512, 3) photo sRGB 0..1 per texel
    weight: np.ndarray           # (256, 512) 0..1: how well the photo shows the texel
    hair: np.ndarray             # (256, 512) 0..1 hair-vs-skin map
    skin: np.ndarray             # (3,) cheek skin sRGB 0..1


def photo_view(rgb, points, pos, head, cam) -> View:
    """The photo in the texture layout (TEX_WH) seen through `cam`, with its hair-vs-skin map."""
    from .fit import vertex_normals
    w, h = TEX_WH
    rgb = np.asarray(rgb)
    ih, iw = rgb.shape[:2]
    tid, bary = texel_map(head, w, h)
    on = tid >= 0
    t = head.tris[tid[on]]
    b = bary[on].astype(float)
    p = np.einsum('nk,nkd->nd', b, pos[t])
    nrm = np.einsum('nk,nkd->nd', b, vertex_normals(pos, head)[t])
    xy = cam.project(p)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < iw) & (xy[:, 1] >= 0) & (xy[:, 1] < ih)
    wt = _smoothstep(FACING_LO, FACING_HI, cam.facing(nrm)) * inside
    wt *= seen_by_camera(head, pos, cam, p, xy)
    holes = _polygon_mask(np.asarray(points, float), (*EYES, LIPS), (iw, ih))
    ix = np.clip(xy[:, 0].astype(int), 0, iw - 1)
    iy = np.clip(xy[:, 1].astype(int), 0, ih - 1)
    wt *= ~holes[iy, ix]
    colour = np.zeros((h, w, 3))
    weight = np.zeros((h, w))
    colour[on] = _bilinear(rgb, xy) / 255.0
    weight[on] = wt
    sk = skin.photo_skin(rgb, points)
    dark = skin._lab(sk)[0] - skin._lab(colour)[..., 0]
    return View(colour, weight, _smoothstep(DARK_LO, DARK_HI, dark) * (weight > 0), sk)


# ---- colours and fields -----------------------------------------------------------------------------------------------

def _crop(view_arr, tables, group):
    x, y = tables.origin[group]
    hh, ww = tables.masks[group].shape[1:]
    return view_arr[y:y + hh, x:x + ww]


def _colour(view, tables, group, mask):
    """Median photo colour (sRGB 0..1) where `mask` (cropped to `group`) and the hair map are both >= COLOUR_MIN,
    or None if under 5 such texels."""
    c, H, W = (_crop(a, tables, group) for a in (view.colour, view.hair, view.weight))
    sel = (mask >= COLOUR_MIN) & (H >= COLOUR_MIN) & (W > 0.5)
    if sel.sum() < 5:
        return None
    return np.median(c[sel], 0)


def _photo_on_head(rgb, points, sf, model, head, corr, body):
    """(rgb, points, View): the photo laid over the head `sf` builds (see the module notes, steps 1-3)."""
    from .correspond import load
    from .editormodel import head_for
    if body not in ('male', 'female'):
        raise ValueError(f"body must be 'male' or 'female', got {body!r}")
    corr = load() if corr is None else corr
    points = np.asarray(points, float)
    app = Appearance.blank()
    app.head_shape = sf.head_shape
    app.values[:] = sf.values
    pos = head_for(model, app, body == 'female')
    rgb = np.asarray(rgb)
    cam = head_camera(points, pos, head, corr, (rgb.shape[1], rgb.shape[0]))
    return rgb, points, photo_view(rgb, points, pos, head, cam)


def _hair(rgb, points, view, tables, cat, body, brow_uv, notes, hair_model=None, reading=None, source=None,
          hair_words=None, words=None):
    """(hair style, its colour (U, V), cap, reading): hairdetect.read_hair with `hair_model` (hairdetect.load_model()
    by default), or `reading`, a capless picture's reading of another picture of the person (Task T4: match's
    several pictures; source names it; its colour is then the brows' here, match writes lookcolour's from the
    reading). A cap or hat: the model's hat pixels over the crown, alone (Task T3, chosen on CelebAMask-HQ
    validation faces: accuracy 0.939 against 0.674 for cap_over_hair, which called 35 % of capless men capped, and
    0.666 for either; held-out test 0.938 / 0.680 / 0.680; it finds 997 of the 998 capped MLB headshots) ->
    CAP_HAIR_STYLE and the brows' colour, unless the reading's class under the
    cap is medium or long (hair seen below the brim, only when the model trusts it: HairModel.brim_length): then the
    style of that class (hairdetect.choose_style), still the brows' colour; no cap: hairdetect.choose_style of the photo's class, coloured
    as Task 8 under the style's mask (match.py writes lookcolour.pick's colour instead, from the reading).
    hair_words (Task T5, hairwords.HairWords): the words read from the photo (or `words`, those of the other
    picture's reading) decide instead: the cap (the hair model's, or one it missed), the class (the amount word; under
    a cap a medium style for hair below the brim) and the texture (hairdetect.choose_style_for). Returns (style,
    colour (U, V), cap, reading, words or None)."""
    from . import hairdetect
    if reading is not None:
        if words is not None:
            out = _hair_of_words(reading, words, tables, cat, body, brow_uv, notes, f'from {source}, ', hair_model)
            if hair_words is None or body != 'male':
                return out
            hm = hairdetect.load_model() if hair_model is None else hair_model       # locs seen on this photo decide
            return _with_locs(out, rgb, points, hairdetect.read_hair(rgb, points, hm), hm, body, notes)
        hair, how, ranking = hairdetect.choose_style(reading, cat, tables, body)
        rest = [str(v) for v, _ in ranking if v != hair][:2]
        notes.append(f'hair: from {source}, a picture with no cap: {reading.note()}: {hair}, {how}'
                     + (f"; next: {', '.join(rest)}" if rest else ''))
        return hair, brow_uv, False, reading, None
    hm = hairdetect.load_model() if hair_model is None else hair_model
    reading = hairdetect.read_hair(rgb, points, hm)
    if hair_words is not None:
        from . import hairwords, looknet
        from .lookcolour import brow_colour
        words = hairwords.read_words(rgb, points, reading, brow_colour(rgb, points), hair_words, hm.crown_u)
        words = looknet.words_of(rgb, points, words)
        out = _hanging(_hair_of_words(reading, words, tables, cat, body, brow_uv, notes, '', hm), rgb, points, tables,
                       body, notes)
        return _with_locs(out, rgb, points, reading, hm, body, notes)
    if reading.capped:
        why = f'the hair model sees a hat over {reading.cap_share:.0%} of the band over the crown'
        if reading.hair_class in ('medium', 'long'):      # hair hanging out under the brim
            hair, how, _ = hairdetect.choose_style(reading, cat, tables, body)
            notes.append(f'hair: a cap or hat covers the hair ({why}); {reading.hair_class} hair shows below it '
                         f'({reading.geometry[9]:.2f} below the ears): {hair}, {how}')
            return hair, brow_uv, True, reading, None
        notes.append(f'hair: a cap or hat covers the hair ({why}): {CAP_HAIR_STYLE}, a short style')
        return CAP_HAIR_STYLE, brow_uv, True, reading, None
    hair, how, ranking = hairdetect.choose_style(reading, cat, tables, body)
    rest = [str(v) for v, _ in ranking if v != hair][:2]
    notes.append(f'hair: {reading.note()}: {hair}, {how}' + (f"; next: {', '.join(rest)}" if rest else ''))
    hair_srgb = _colour(view, tables, 'hair', tables.masks['hair'][hair - 1]) if hair else None
    return hair, (photo_colour_uv(hair_srgb, tables) if hair_srgb is not None else brow_uv), False, reading, None


def _hair_of_words(reading, words, tables, cat, body, brow_uv, notes, where, hair_model=None) -> tuple:
    """_hair's answer from a hairwords.WordsReading (the colour is the brows' here; match writes lookcolour.pick's
    from the words). A cap of the hair model's that the words overrule: the style comes from hairdetect.read_capless
    (look check 4, fix round 1: bangs allowed, the hat pixels counted as hair; hair_model: hairdetect.load_model() by
    default), and that reading is the look's."""
    from . import hairdetect
    vetoed = reading.capped and not words.capped
    if vetoed:
        reading = hairdetect.read_capless(reading, hairdetect.load_model() if hair_model is None else hair_model)
    cls = words.hair_class(reading.bangs if words.bangs is None else words.bangs)   # T6: the word model's bangs
    if words.capped and cls == 'short':
        notes.append(f'hair: {where}a cap or hat covers the hair (p={words.cap_p:.2f}): {_cap_reason(reading, words)}'
                     f': {CAP_HAIR_STYLE}, a short style; {words.note()}')
        return CAP_HAIR_STYLE, brow_uv, True, reading, words
    texture = 'straight' if words.capped else words.texture
    hair, how, ranking = hairdetect.choose_style_for(cls, texture, reading.geometry, cat, tables, body)
    rest = [str(v) for v, _ in ranking if v != hair][:2]
    under = (f'a cap or hat (p={words.cap_p:.2f}): {_cap_reason(reading, words)}; hair below the brim: '
             if words.capped else
             f"no cap (p={1 - words.cap_p:.2f}): the hair model's hat over {reading.cap_share:.2f} of the crown band "
             f'is read as hair; ' if vetoed else '')
    notes.append(f'hair: {where}{under}{words.note()}: {hair}, {how}' + (f"; next: {', '.join(rest)}" if rest else ''))
    return hair, brow_uv, bool(words.capped), reading, words


def _hanging(out, rgb, points, tables, body, notes) -> tuple:
    """_hair_of_words's answer `out`, its style replaced by hanging.choose's for a man whose own photo shows hair hanging
    beside the face or a fringe; its note then says so. Everything else stays."""
    from . import hanging
    _, _, capped, reading, words = out
    if body != 'male' or not words.net and (capped or hanging.face_share(points, rgb.shape) < hanging.FACE_SHARE):
        return out
    bangs = bool(reading.bangs if words.bangs is None else words.bangs) and not capped
    if words.net:
        amount = words.amount
        # an afro spreads instead of hanging: measured beside the face it is no short cut (never so on 2,400 labelled men
        # whose tight curls the networks rightly called short)
        if (amount == 'short' and words.texture == 'coily' and hanging.length(reading.geometry)
                and hanging.face_share(points, rgb.shape) >= hanging.FACE_SHARE):
            amount = 'medium'
        got = hanging.choose_read(amount, words.texture, bangs, float(reading.geometry[9]), capped)
    else:
        got = hanging.choose(reading.geometry, bangs, words.texture_p, words.hair_class(bangs))
    if got is None or got[0] not in {r['index'] for r in tables.hair}:
        return out
    i = max(k for k, n in enumerate(notes) if n.startswith('hair:'))
    notes[i] = f'hair: {got[1]}: {got[0]} (without it: {notes[i][len("hair: "):]})'
    return (got[0], *out[1:])


def _with_locs(out, rgb, points, reading, hair_model, body, notes) -> tuple:
    """_hair_of_words's answer `out`, its style replaced by the game's dreads of the seen length (hairdetect.locs_style)
    when locs, braids or twists hang beside a man's face on the photo (locs.read on its own hairdetect reading); its
    note then says so. Everything else stays."""
    if body != 'male' or reading.canvas is None:
        return out
    from . import hairdetect, locs
    seen = locs.read(rgb, points, reading, hair_model.crown_u)
    if seen.missing:
        notes.append(f'hair: may be locs or braids, not checked ({seen.missing})')
    if not seen.locs:
        return out
    style = hairdetect.locs_style(seen.hang)
    i = max(k for k, n in enumerate(notes) if n.startswith('hair:'))
    notes[i] = (f'hair: locs, braids or twists beside the face (p={seen.p:.2f}), {seen.hang:.2f} below the ears: {style}'
                f' (without them: {notes[i][len("hair: "):]})')
    return (style, *out[1:])


def _cap_reason(reading, words) -> str:
    """Why the hair is capped (hairwords.HairWords.capped), after the decision and its P(cap)."""
    if not reading.capped:
        return 'a cap the hair model missed'
    return f'the hair model sees a hat over {reading.cap_share:.2f} of the crown band'


def _runner_ups(choice, n=2) -> str:
    rest = [v for v, _ in choice.ranking if v != choice.value][:n]
    return f"; next: {', '.join(_value_text(v) for v in rest)}" if rest else ''


def _value_text(v) -> str:
    """(3,) -> '3'; ((27, 0), (3, 1)) -> '27/0+3/1'; () -> 'none'."""
    if not v:
        return 'none'
    if isinstance(v[0], tuple):
        return '+'.join('/'.join(map(str, x)) for x in v)
    return '/'.join(map(str, v))


def _fields(brow, brow_uv, layers, fh_uv, sideburns, hair, hair_uv, notes, cap, calls=None,
            reading=None) -> LookFields:
    """Every look field; layers: [(style, length)] of the facial hair, the other layers none."""
    by_ = {BROW_UV[0]: brow_uv[0], BROW_UV[1]: brow_uv[1], FH_UV[0]: fh_uv[0], FH_UV[1]: fh_uv[1],
           HAIR_UV[0]: hair_uv[0], HAIR_UV[1]: hair_uv[1], HAIR_STYLE: hair, HAIR_ROUGHNESS: ROUGHNESS,
           **NEUTRAL_HAIR_EXTRAS}
    bits = [(*BROW_BITS, brow), (*SIDEBURN_BITS, sideburns)]
    for i, off in enumerate(FH_STYLE):
        style, length = layers[i] if i < len(layers) else (0, 0)
        by_[off] = style
        bits.append((*FH_LENGTH_BITS[i], length))
    if not layers and not any(n.startswith('facial hair:') for n in notes):
        notes.append('facial hair: clean shaven')
    return LookFields(by_, bits, notes, cap, calls, reading)


def _brow_colour(view, tables, mask, notes):
    srgb = _colour(view, tables, 'brows', mask)
    if srgb is None:
        srgb = np.array([0.1, 0.08, 0.07])
        notes.append('eyebrows: too little of them seen for a colour; dark brown')
    return photo_colour_uv(srgb, tables)


def _detected(rgb, points, face, cat, calls, detectors):
    """calls as given, else lookdetect.detect with `detectors` (lookdetect.load_detectors() by default)."""
    if calls is not None:
        return calls
    from . import lookdetect, looknet
    dets = lookdetect.load_detectors() if detectors is None else detectors
    found = lookdetect.detect(rgb, points, face, cat, dets)
    net, seen = looknet.reading(rgb, points)
    return found if net is None else net.calls(found, seen)


# The styles a detected kind of facial hair is drawn with, by eye on the catalogue's front renders
# (evidence\catalogue\facial_hair\facial_hair_sheet.jpg). lookdetect.FH_FAMILY files every style somewhere, and the
# best match of the photo's pixels was then often a jaw line without a moustache for a full beard (10, 98), a handlebar,
# or a full long beard among the goatees (54). Left out: beards without a moustache, waxed and braided shapes, and
# chin styles that run along the jaw.
EVERYDAY = {'stubble': (40, 52, 73), 'moustache': (3, 4, 5, 6, 8, 22, 29, 30, 31, 68, 88, 89),
            'chin': (1, 2, 9, 13, 15, 16, 21, 33, 35, 61, 62, 69, 75, 76, 77, 80, 81, 82, 84, 85, 86, 87, 105, 106),
            'moustache_chin': (14, 17, 18, 19, 20, 23), 'short_beard': (24, 25, 26, 27, 28, 36, 41, 44, 51, 55),
            'long_beard': (38, 39, 47, 53, 56, 57, 58, 60)}
EVERYDAY_FAMILY = {style: family for family, styles in EVERYDAY.items() for style in styles}


def _facial_hair(face, cat, calls, body, view, tables, brow_uv, notes) -> tuple:
    """(layers [(style, length)], colour (U, V)) of the detected facial hair (see the module notes); one note."""
    from . import catalogue_match
    from .lookdetect import GAME_LENGTH
    if body != 'male':
        notes.append('facial hair: clean shaven: a female body')
        return [], brow_uv
    family = calls.facial_hair
    if family == 'clean':
        notes.append(f"facial hair: clean shaven (p={calls.p('facial_hair'):.2f}): the detector sees none")
        return [], brow_uv
    length = 0 if family == 'stubble' else GAME_LENGTH[calls.length]
    fc = catalogue_match.choose_in_family(face, cat, family, length, EVERYDAY_FAMILY)
    layers = list(fc.value)
    said = ', '.join(f'{st} at {catalogue_match.LENGTH_NAMES[ln]}' for st, ln in layers)
    notes.append(f"facial hair: {calls.note('facial_hair').replace('_', ' ')}, length {calls.note('length')}: "
                 f"{said}, {fc.how}" + _runner_ups(fc))
    mask = np.max([tables.masks['facial_hair'][st - 1] for st, _ in layers], 0)
    srgb = _colour(view, tables, 'facial_hair', mask)
    return layers, (photo_colour_uv(srgb, tables) if srgb is not None else brow_uv)


def _class_brows(cls) -> set:
    from .lookdetect import BROW_CLASS
    return {b for b, c in BROW_CLASS.items() if c == cls and b != BROW_NULL}


def match_looks(rgb, points, sf, model, head, tables: StyleTables = None, body: str = 'male', corr=None,
                catalogue: 'Catalogue' = None, scores=None, calls=None, detectors=None, hair_model=None,
                hair_reading=None, hair_source=None, hair_words=None, hair_words_reading=None) -> LookFields:
    """Brow style and colour, facial hair (style + length, or clean shaven), its colour, hair style, colour and
    roughness for the photo: the look detectors' calls (calls: lookdetect.LookCalls; None runs lookdetect.detect with
    `detectors`, by default lookdetect.load_detectors()) and the in-game catalogue within them (see the module notes);
    the hair by the hair model (hair_model: hairdetect.HairModel, by default hairdetect.load_model()), or from
    hair_reading, the reading of another, capless picture of the person (named hair_source; hair_words_reading: its
    hairwords reading); with hair_words (hairwords.HairWords, Task T5) the hair's cap, class and texture come from the
    word model and a detected beard gets its beard colour words (LookFields.words / beard_words); no sideburns. Colours
    as Task 8, measured on the head `sf` (shapefit.ShapeFit) builds. tables: load_style_tables() by default;
    catalogue: load_catalogue(); corr: correspond.load(); scores: MediaPipe's
    expression scores (landmarks.detect_with_scores) for the smile discount, else the mouth's width."""
    from .catalogue_match import choose_brow, load_catalogue, photo_frame
    tables = load_style_tables() if tables is None else tables
    cat = load_catalogue() if catalogue is None else catalogue
    rgb, points, view = _photo_on_head(rgb, points, sf, model, head, corr, body)
    face = photo_frame(rgb, points, cat, scores)
    calls = _detected(rgb, points, face, cat, calls, detectors)
    notes = []

    if body == 'female':                       # the catalogue has the male brows only
        brow = SAFE_BROW['female']
        notes.append('eyebrows: a female body: the medium female brow')
    else:
        bc = choose_brow(face, cat, allowed=_class_brows(calls.brows))
        brow = bc.value[0]
        notes.append(f"eyebrows: {calls.brows} brows (p={calls.p('brows'):.2f}): the best catalogue brow of the class, "
                     f"{bc.how}" + _runner_ups(bc))
    brow_uv = _brow_colour(view, tables, tables.masks['brows'][brow], notes)
    layers, fh_uv = _facial_hair(face, cat, calls, body, view, tables, brow_uv, notes)
    hair, hair_uv, cap, reading, words = _hair(rgb, points, view, tables, cat, body, brow_uv, notes, hair_model,
                                               hair_reading, hair_source, hair_words, hair_words_reading)
    return _with_words(_fields(brow, brow_uv, layers, fh_uv, 0, hair, hair_uv, notes, cap, calls, reading), words,
                       _beard_words(rgb, points, face, cat, calls, body, hair_words))


# ---- safe defaults (the lookalike route) ------------------------------------------------------------------------------

def safe_looks(rgb, points, sf, model, head, tables: StyleTables = None, body: str = 'male',
               corr=None, catalogue: 'Catalogue' = None, scores=None, calls=None, detectors=None,
               hair_model=None, hair_reading=None, hair_source=None, hair_words=None,
               hair_words_reading=None) -> LookFields:
    """The look of the lookalike route: as match_looks, except the brow is the game's commonest male style of the
    detected class (catalogue_match.BROW_ROSTER; medium: SAFE_BROW, Normal B), coloured from the photo."""
    from .catalogue_match import BROW_ROSTER, load_catalogue, photo_frame
    tables = load_style_tables() if tables is None else tables
    cat = load_catalogue() if catalogue is None else catalogue
    rgb, points, view = _photo_on_head(rgb, points, sf, model, head, corr, body)
    face = photo_frame(rgb, points, cat, scores)
    calls = _detected(rgb, points, face, cat, calls, detectors)
    notes = []
    if body == 'female':
        brow = SAFE_BROW['female']
        notes.append('eyebrows: a female body: the medium female brow')
    else:
        brow = max(_class_brows(calls.brows), key=lambda b: BROW_ROSTER[b])
        notes.append(f"eyebrows: {calls.brows} brows (p={calls.p('brows'):.2f}): the game's commonest brow of the "
                     'class')
    brow_uv = _brow_colour(view, tables, tables.masks['brows'][brow], notes)
    layers, fh_uv = _facial_hair(face, cat, calls, body, view, tables, brow_uv, notes)
    hair, hair_uv, cap, reading, words = _hair(rgb, points, view, tables, cat, body, brow_uv, notes, hair_model,
                                               hair_reading, hair_source, hair_words, hair_words_reading)
    return _with_words(_fields(brow, brow_uv, layers, fh_uv, 0, hair, hair_uv, notes, cap, calls, reading), words,
                       _beard_words(rgb, points, face, cat, calls, body, hair_words))


def _beard_words(rgb, points, face, cat, calls, body, hair_words):
    """Beard colour word probabilities (hairwords.read_beard) when the word model is given and a beard is detected on
    a male body, else None."""
    if hair_words is None or body != 'male' or calls.facial_hair == 'clean':
        return None
    from . import hairdetect, hairwords, looknet
    from .lookcolour import brow_colour
    photo = hairwords.photo_vector(hairdetect.to_canvas(rgb, points), brow_colour(rgb, points))
    colours = hairwords.read_beard(face, cat, photo, hair_words)
    net, seen = looknet.reading(rgb, points)
    return colours if net is None else net.beard(colours, seen)


def _with_words(fields: LookFields, words, beard_words) -> LookFields:
    fields.words, fields.beard_words = words, beard_words
    return fields


def look_summary(fields: LookFields, tables: StyleTables) -> dict:
    """The chosen look by the game's own names (for meta.json and reports)."""
    bits = {(s, w): v for s, w, v in fields.bits}
    b = fields.bytes_
    brow, burns, hair = bits[BROW_BITS], bits[SIDEBURN_BITS], b[HAIR_STYLE]
    return {
        'brow': tables.brows[brow]['curves'] if brow < len(tables.brows) else None,
        'brow_colour_uv': [b[BROW_UV[0]], b[BROW_UV[1]]],
        'facial_hair': [[tables.facial_hair[b[o] - 1]['mask'], bits[FH_LENGTH_BITS[i]]]
                        for i, o in enumerate(FH_STYLE) if b[o]],
        'facial_hair_colour_uv': [b[FH_UV[0]], b[FH_UV[1]]],
        'sideburns': tables.sideburns[burns - 1]['mask'] if burns else None,
        'hair': tables.hair[hair - 1]['curves'] if hair else None,
        'hair_colour_uv': [b[HAIR_UV[0]], b[HAIR_UV[1]]],
        'cap': fields.cap,
    }


def chosen_masks(fields: LookFields, tables: StyleTables) -> dict:
    """{group: (256, 512) float32 mask on the TEX_WH grid} of the styles a LookFields chose (for pictures)."""
    bits = {(s, w): v for s, w, v in fields.bits}
    picks = {'brows': [bits[BROW_BITS]] if bits[BROW_BITS] != BROW_NULL else [],
             'facial_hair': [fields.bytes_[o] - 1 for o in FH_STYLE if fields.bytes_[o]],
             'sideburns': [bits[SIDEBURN_BITS] - 1] if bits[SIDEBURN_BITS] else [],
             'hair': [fields.bytes_[HAIR_STYLE] - 1] if fields.bytes_[HAIR_STYLE] else []}
    out = {}
    for g, idx in picks.items():
        c = np.zeros((TEX_WH[1], TEX_WH[0]), np.float32)
        x, y = tables.origin[g]
        for i in idx:
            m = tables.masks[g][i]
            c[y:y + m.shape[0], x:x + m.shape[1]] = np.maximum(c[y:y + m.shape[0], x:x + m.shape[1]], m)
        out[g] = c
    return out


# ---- cap ------------------------------------------------------------------------------------------------------------

def cap_over_hair(rgb, points) -> bool:
    """True when a cap (or hat) seems to sit on the head: the band CAP_BAND above the brows' top, between the brows'
    outer ends, is mostly not skin (CAP_NOT_SKIN from the cheek skin) and flat (no hair strands)."""
    rgb = np.asarray(rgb)
    points = np.asarray(points, float)
    h, w = rgb.shape[:2]
    d = float(np.linalg.norm(points[EYE_OUTER[0], :2] - points[EYE_OUTER[1], :2]))
    top = float(points[list(BROW_TOP), 1].min())
    x0, x1 = sorted(points[list(BROW_ENDS), 0])
    y0, y1 = top - CAP_BAND[1] * d, top - CAP_BAND[0] * d
    xa, xb = int(max(0, np.floor(x0))), int(min(w, np.ceil(x1)))
    ya, yb = int(max(0, np.floor(y0))), int(min(h, np.ceil(y1)))
    if xb - xa < 4 or yb - ya < 4:
        return False
    from PIL import Image
    k = CAP_SCALE / max(d, 1.0)                     # the band at a fixed size per face, so contrast is comparable
    band = Image.fromarray(np.ascontiguousarray(rgb[ya:yb, xa:xb]).astype(np.uint8))
    band = band.resize((max(4, round((xb - xa) * k)), max(4, round((yb - ya) * k))), Image.BILINEAR)
    lab = skin._lab(np.asarray(band, float) / 255.0)
    not_skin = np.linalg.norm(lab - skin._lab(skin.photo_skin(rgb, points)), axis=-1) > CAP_NOT_SKIN
    if not_skin.mean() < CAP_SHARE:
        return False
    L = lab[..., 0]
    contrast = np.maximum(np.abs(np.diff(L, axis=0))[:, :-1], np.abs(np.diff(L, axis=1))[:-1])
    return float(np.median(contrast[not_skin[:-1, :-1]])) <= CAP_FLAT
