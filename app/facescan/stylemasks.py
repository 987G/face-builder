"""The editor's look styles (eyebrows, facial hair, sideburns, hair) and its hair colours, read from the game's own files:
their lists, and every style's mask drawn on the head's texture layout. data\\style_masks.npz and the style lists of
data\\editor_tables.json are made here, on the PC of whoever owns the game (tools\\make_editor_tables.py for us,
facetool's first start for other players), and never passed on."""
import json
import re
from pathlib import Path

import numpy as np

LAYER_DEF = 'CROSS/CREATEPLAYER/CREATEPLAYERLAYERDEF.TXT'
MASK_BANK = 'NSW/CREATEPLAYER/REGIONMASKS.TEX'
EFFECT_BANK = 'NSW/CREATEPLAYER/HAIREFFECTS.TEX'
PALETTE = 'HairPalette_1'
CANVAS = (4096, 2048)
MASK_SCALE = 8                  # style masks are stored at 512 x 256 (the canvas / 8)
NATURAL_V0 = 16                 # palette rows from here down are natural hair colours (0..15 dyed hue bands)
PALETTE_STEP = 4                # hair_palette in the JSON: the mean of each 4 x 4 block of the 256 x 256 palette
N_BROWS, BROW_NULL = 33, 17
N_BEARD_STYLES = 109            # f_7001699590 takes styles 1..109
FIRST_CURVE_BEARD = 38          # styles 38.. index CurveSets_FacialHairUnique from 0
N_SIDEBURNS = 7
N_HAIR = 136
MASKS_FILE = 'style_masks.npz'
_FORMAT_BCN = {19: 4, 20: 5, 22: 7}     # TX12 entry byte +0x12c -> BCn


def _block(text, name):
    """Lines of the top-level block `name { ... }` of the layer definition, braces included."""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.strip() == name and not ln[:1].isspace())
    depth, out = 0, []
    for ln in lines[i + 1:]:
        depth += ln.count('{') - ln.count('}')
        out.append(ln)
        if depth == 0 and '}' in ln:
            break
    return out


def curve_set(text, name):
    """Entries of a CurveSets_* block, in order (NULL kept)."""
    return [w for w in (ln.strip() for ln in _block(text, name)) if w and w not in '{}']


_RECT = re.compile(r'^\s*(\S+)\s+\((\d+),\s*(\d+)\)\s*\((\d+),\s*(\d+)\)')


def region_groups(text):
    """{group: [(style, [(texture, x, y, w, h)])]} of GroupedRegions, styles in file order (an empty style kept)."""
    groups, group, style = {}, None, None
    for ln in _block(text, 'GroupedRegions'):
        word = ln.strip()
        if not word or word in '{}':
            continue
        tabs = len(ln) - len(ln.lstrip('\t'))
        if tabs == 1:
            group = groups.setdefault(word, [])
        elif tabs == 2:
            style = (word, [])
            group.append(style)
        else:
            m = _RECT.match(ln)
            if not m:
                raise ValueError(f'{LAYER_DEF}: unexpected line {ln!r}')
            style[1].append((m.group(1), *map(int, m.group(2, 3, 4, 5))))
    return groups


def _texture(bank, name):
    from .tx12 import decode_bcn
    e = bank.find(name)
    if e is None:
        raise KeyError(f'{name} not in {bank.path}')
    lv = e.levels[0]
    return decode_bcn(bank.level0_bytes(e), lv.w, lv.h, _FORMAT_BCN[e.raw[0x12c]])


def draw_masks(items, bank):
    """(N, h, w) uint8 masks of the styles on the canvas / MASK_SCALE, cropped to their union, and the crop's (x, y)."""
    from PIL import Image
    cw, ch = CANVAS[0] // MASK_SCALE, CANVAS[1] // MASK_SCALE
    full = np.zeros((len(items), ch, cw), np.uint8)
    for i, (_, rects) in enumerate(items):
        for tex, x, y, w, h in rects:
            x0, y0 = round(x / MASK_SCALE), round(y / MASK_SCALE)
            x1, y1 = round((x + w) / MASK_SCALE), round((y + h) / MASK_SCALE)
            if x1 <= x0 or y1 <= y0:
                continue
            m = np.asarray(Image.fromarray(_texture(bank, tex)[..., 0]).resize((x1 - x0, y1 - y0), Image.BILINEAR))
            x1, y1 = min(x1, cw), min(y1, ch)
            full[i, y0:y1, x0:x1] = np.maximum(full[i, y0:y1, x0:x1], m[:y1 - y0, :x1 - x0])
    on = full.max(0) > 0
    ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    return full[:, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].copy(), np.array([xs[0], ys[0]])


def styles(romfs):
    """(JSON part, npz arrays) of the look styles and the hair palette, read from the install (each file read whole,
    then closed)."""
    from .tx12 import Bank
    romfs = Path(romfs)
    text = (romfs / LAYER_DEF).read_text(encoding='ascii', errors='replace')
    groups = region_groups(text)
    brows, beards = groups['mask_eyebrow'], groups['mask_beard']
    sideburns, hair = groups['mask_sideburns'], groups['mask_hair']
    brow_curves, hair_curves = curve_set(text, 'CurveSets_Eyebrows'), curve_set(text, 'CurveSets_Hair')
    unique = curve_set(text, 'CurveSets_FacialHairUnique')
    if (len(brows), len(brow_curves), brow_curves[BROW_NULL]) != (N_BROWS, N_BROWS, 'NULL') or brows[BROW_NULL][1]:
        raise ValueError(f'{LAYER_DEF}: eyebrow list is not 17 male, NULL, 15 female')
    if (len(hair), len(hair_curves), len(sideburns)) != (N_HAIR, N_HAIR, N_SIDEBURNS) or len(beards) < N_BEARD_STYLES:
        raise ValueError(f'{LAYER_DEF}: {len(hair)} hair masks / {len(hair_curves)} hair curves (expected {N_HAIR}), '
                         f'{len(sideburns)} sideburns (expected {N_SIDEBURNS}), {len(beards)} beard masks')
    beards = beards[:N_BEARD_STYLES]
    bank = Bank(str(romfs / MASK_BANK))
    arrays = {}
    for key, items in (('brows', brows), ('facial_hair', beards), ('sideburns', sideburns), ('hair', hair)):
        arrays[key], arrays[key + '_origin'] = draw_masks(items, bank)
    del bank

    def beard_curves(value):
        k = value - FIRST_CURVE_BEARD
        return unique[k] if 0 <= k < len(unique) and unique[k] != 'NULL' else None
    part = {
        'brows': [{'index': i, 'mask': name, 'curves': brow_curves[i],
                   'sex': None if i == BROW_NULL else 'male' if i < BROW_NULL else 'female'}
                  for i, (name, _) in enumerate(brows)],
        # every facial hair style can go on any of the four layers (FacialHair: 4 x mask_beard)
        'facial_hair': [{'index': i + 1, 'mask': name, 'layer': 'any', 'curves': beard_curves(i + 1)}
                        for i, (name, _) in enumerate(beards)],
        'sideburns': [{'index': i + 1, 'mask': name} for i, (name, _) in enumerate(sideburns)],
        'hair': [{'index': i + 1, 'mask': name, 'curves': hair_curves[i],
                  'sex': 'female' if hair_curves[i].startswith('CAP_Fem') else 'any'}
                 for i, (name, _) in enumerate(hair)],
    }
    pal = _texture(Bank(str(romfs / EFFECT_BANK)), PALETTE)[..., :3]
    if pal.shape != (256, 256, 3):
        raise ValueError(f'{PALETTE}: {pal.shape}, expected 256 x 256')
    arrays['hair_palette'] = pal
    k = PALETTE_STEP
    grid = pal.reshape(256 // k, k, 256 // k, k, 3).astype(float).mean((1, 3)) / 255
    part['hair_palette'] = {'step': k, 'natural_v0': NATURAL_V0, 'srgb': np.round(grid, 4).tolist()}
    part['style_sources'] = [
        f'{LAYER_DEF}: GroupedRegions mask_eyebrow / mask_beard / mask_sideburns / mask_hair; CurveSets_*',
        f'{MASK_BANK}: the masks (BC4), drawn at canvas / {MASK_SCALE} into {MASKS_FILE} (<key> (N, h, w) uint8 '
        'cropped to the group, <key>_origin its (x, y) on the 512 x 256 canvas)',
        f'{EFFECT_BANK}: {PALETTE}; hair_palette.srgb[i][j] = mean sRGB (0..1) of palette rows {k}i..{k}i+{k - 1}, '
        f'columns {k}j..{k}j+{k - 1}; full palette (256, 256, 3) uint8 as hair_palette in {MASKS_FILE}',
        'value -> style: brow index from 0 (17 none); facial hair, sideburns and hair 0 none, else list[value - 1] '
        '(f_7001697f80, f_7001699590, f_7001698360)',
    ]
    return part, arrays


def build(romfs, tables, base=None):
    """Write the style lists into the editor tables file `tables` (its other numbers from `base`, default itself) and
    MASKS_FILE beside it."""
    tables = Path(tables)
    data = json.loads(Path(base or tables).read_text(encoding='utf-8'))
    part, arrays = styles(romfs)
    data.update(part)
    np.savez_compressed(tables.parent / MASKS_FILE, **arrays)
    tables.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')
