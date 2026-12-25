"""Changing a matched face in the window: hairstyle, beard, eyebrows, eyes and colours. Every change goes into the face's
values.txt (what a career gets); values-photo.txt keeps what the photo gave, so "back to the photo" always works."""
import io
import json
import os
import shutil
import threading
from collections import OrderedDict
from pathlib import Path

from . import game, settings

VALUES, PHOTO_VALUES = 'values.txt', 'values-photo.txt'
HAIR, BEARD, BROW = 0x26, 0x0C, (6, 6)                          # places in the record (facescan.appearance)
BEARD_LENGTH, EYE = (32, 3), (1, 4)
COLOURS = {'hair_color': (0x21, 0x22, 'hair'), 'beard_color': (0x1F, 0x20, 'beard'), 'brow_color': (0x1D, 0x1E, 'brow'),
           'skin': (0x10, 0x11, 'skin')}
BEARD_LAYERS, LENGTHS, LAST_BROW, EYES = 4, 3, 17, 16           # brows 18.. are the women's
ONE_LENGTH = frozenset([38, 39, *range(41, 75)])                # beards the editor shows no length for
EYE_WORDS = {'brown_dark': 'dark brown'}
TILE, PALETTE = 150, 128
TILE_VIEW = {'hair': (35, None), 'beard': (20, (1.8, 0.12)), 'brow': (0, (2.4, 0.0))}      # turn, how close
TURNS = (35, 90, 180)                                           # the third picture: at an angle, the side, the back


class Studio:
    """Draws faces and changes them. One thing at a time: the head model is shared."""

    def __init__(self, faces):
        self.faces, self.lock = Path(faces), threading.RLock()
        self.game = None                                        # (romfs, what drawing needs from it)
        self.views, self.tiles = OrderedDict(), OrderedDict()

    # ---- the game's part
    def _parts(self, romfs):
        if self.game is None or self.game[0] != str(romfs):
            from facescan import lookcolour, match, styles
            self.game = (str(romfs), (*match._model_parts(Path(romfs)), styles.load_style_tables(),
                                      lookcolour.load_catalogue()))
            self.views.clear()
            self.tiles.clear()
        return self.game[1]

    def options(self, romfs) -> dict:
        """What the window can offer: names by stored value, eye colours and the size of the colour fields."""
        from facescan import preview
        from facescan.eyecolour import GAME_WORDS
        with self.lock:
            *_, tables, cat = self._parts(romfs)
            names = settings.load_names()['names']
            hair = [(0, names['CP_HAIR_STYLE'][0])] + [
                (h['index'], names['CP_HAIR_STYLE'][h['index']]) for h in tables.hair if h['sex'] != 'female']
            return {'hair': hair, 'beard': list(enumerate(names['CP_FACEHAIR1_STY'])),
                    'brow': list(enumerate(names['CP_EYEBROW_SHAPE'][:LAST_BROW + 1])),
                    'length': names['CP_FACEHAIR1_LEN'], 'one_length': sorted(ONE_LENGTH | {0}),
                    'eye': [(i, f'Eye Color {i + 1}, {EYE_WORDS.get(w, w)}') for i, w in enumerate(GAME_WORDS)],
                    'eye_shade': [_hex(preview._srgb(lab)) for lab in cat.eye_lab[:EYES]]}

    def palette(self, romfs, name) -> bytes:
        """A colour field as a picture: u to the right, v down, each colour as the heads show it."""
        from facescan import preview
        if name not in COLOURS:
            raise game.GameError('No such color.')
        with self.lock:
            cat = self._parts(romfs)[-1]
            grid = cat.dense[COLOURS[name][2]]
            step = 256 // PALETTE
            how = () if name == 'skin' else (preview.HAIR_LIGHT, preview.HAIR_CHROMA)
            return _png(preview._srgb(grid[step // 2::step, step // 2::step], *how))

    # ---- a face
    def _folder(self, key) -> Path:
        folder = self.faces / key
        if not (folder / VALUES).is_file():
            raise game.GameError("That face isn't there any more.")
        return folder

    def _patch(self, folder, name=VALUES):
        from facescan.appearance import parse_values_text
        return parse_values_text((folder / name).read_text(encoding='ascii'))

    def now(self, key) -> dict:
        """The parts of a face the window can change, as they are now; changed: not what the photo gave any more."""
        from facescan.appearance import Appearance
        folder = self._folder(key)
        a = self._patch(folder).apply(Appearance.blank())
        out = {'hair': a.hair_style, 'beard': a.facial_hair_style[0], 'length': a.get_fh_length(0), 'brow': a.brow_style,
               'eye': a.eye_color, 'layers': sum(bool(s) for s in a.facial_hair_style),
               'changed': (folder / PHOTO_VALUES).is_file()}
        raw = a.to_bytes()
        out.update({name: [raw[u], raw[v]] for name, (u, v, _) in COLOURS.items()})
        return out

    def change(self, key, romfs, what: dict) -> dict:
        """Set some parts of a face ({'hair': 34, 'hair_color': [u, v], ...}); {} goes back to what the photo gave.
        Redraws it and returns now()."""
        from facescan.appearance import values_text
        with self.lock:
            folder = self._folder(key)
            kept = folder / PHOTO_VALUES
            if what:
                patch = self._patch(folder)
                _set(patch, self._match_beard(folder, what))
                text = values_text(patch)                       # checks it
                if not kept.is_file():
                    shutil.copy(folder / VALUES, kept)
                _replace(folder / VALUES, text.encode('ascii'))
                if self._patch(folder).bytes_ == self._patch(folder, PHOTO_VALUES).bytes_ and \
                        self._patch(folder).bits == self._patch(folder, PHOTO_VALUES).bits:
                    kept.unlink()                               # changed back by hand
            elif kept.is_file():
                os.replace(kept, folder / VALUES)
            self._describe(folder)
            self.draw(key, romfs)
            return self.now(key)

    def _match_beard(self, folder, what) -> dict:
        """The first beard on a clean-shaven face takes the hair's colour, unless someone picked a beard colour."""
        from facescan.appearance import Appearance
        u, v, _ = COLOURS['beard_color']
        now = self._patch(folder).apply(Appearance.blank())
        if not what.get('beard') or 'beard_color' in what or any(now.facial_hair_style):
            return what
        photo = self._patch(folder, PHOTO_VALUES if (folder / PHOTO_VALUES).is_file() else VALUES).apply(now).to_bytes()
        mine = now.to_bytes()
        if (mine[u], mine[v]) != (photo[u], photo[v]):
            return what
        return {**what, 'beard_color': what.get('hair_color', [now.hair_color_u, now.hair_color_v])}

    def _describe(self, folder):
        face = json.loads((folder / 'face.json').read_text(encoding='utf-8'))
        face['pages'] = settings.pages(self._patch(folder))
        face['by_hand'] = settings.BY_HAND
        _replace(folder / 'settings.txt', settings.as_text(face['name'], face['pages']).encode('utf-8'))
        _replace(folder / 'face.json', json.dumps(face, indent=1).encode('utf-8'))

    def rename(self, key, name):
        with self.lock:
            folder = self._folder(key)
            face = json.loads((folder / 'face.json').read_text(encoding='utf-8'))
            _replace(folder / 'face.json', json.dumps({**face, 'name': name}, indent=1).encode('utf-8'))
            self._describe(folder)

    def remove(self, key):
        """Delete a face the tool made: its photo, pictures and values. Careers and their backups stay as they are."""
        with self.lock:
            shutil.rmtree(self._folder(key))

    # ---- pictures
    def _look(self, key, romfs):
        from facescan.appearance import Appearance
        from facescan.editormodel import head_for
        parts = self._parts(romfs)
        app = self._patch(self._folder(key)).apply(Appearance.blank())
        shape = (key, app.head_shape, bytes(app.values))

        def head():
            return head_for(parts[0], app, False)
        return parts, app, shape, head

    def _view(self, shape, head, parts, turn, size, close=None):
        from facescan import preview
        name = (shape, turn, size, close)
        if name not in self.views:
            pos = head()
            self.views[name] = (preview.View(pos, parts[2], parts[1], turn, size, close), pos)
        self.views.move_to_end(name)
        while len(self.views) > 8:                              # a face has four large ones and three small ones
            self.views.popitem(last=False)
        return self.views[name]

    def draw(self, key, romfs):
        """front.png and side.png of a face as it is now."""
        from facescan import preview, strands
        with self.lock:
            parts, app, shape, head = self._look(key, romfs)
            _, _, game_head, tables, cat = parts
            locks = None
            for name, turn in (('front', 0), ('side', 90)):
                view, pos = self._view(shape, head, parts, turn, preview.HALF)
                locks = preview.grow(strands.grown(romfs, app), pos, game_head) if locks is None else locks
                _replace(self.faces / key / f'{name}.png', _png(view.draw(app, tables, cat, locks)))

    def view(self, key, romfs, turn) -> bytes:
        """The face as it is now from another angle."""
        from facescan import preview, strands
        if turn not in TURNS:
            raise game.GameError('No such picture.')
        with self.lock:
            parts, app, shape, head = self._look(key, romfs)
            view, pos = self._view(shape, head, parts, turn, preview.HALF)
            return _png(view.draw(app, parts[3], parts[4], preview.grow(strands.grown(romfs, app), pos, parts[2])))

    def tile(self, key, romfs, kind, value) -> bytes:
        """A small picture of the face with another hairstyle, beard or eyebrows."""
        from facescan import preview, strands
        if kind not in TILE_VIEW:
            raise game.GameError('No such picture.')
        with self.lock:
            parts, app, shape, head = self._look(key, romfs)
            folder = self._folder(key)
            app = _set(self._patch(folder), self._match_beard(folder, {kind: value})).apply(app)
            name = (shape, kind, app.to_bytes())
            if name not in self.tiles:
                turn, close = TILE_VIEW[kind]
                view, pos = self._view(shape, head, parts, turn, TILE, close)
                locks = preview.grow(strands.grown(romfs, app), pos, parts[2])
                self.tiles[name] = _png(view.draw(app, parts[3], parts[4], locks))
                while len(self.tiles) > 600:
                    self.tiles.popitem(last=False)
            return self.tiles[name]


def _set(patch, what: dict):
    """Write the window's choices into a face's values; GameError for one that does not exist."""
    names = settings.load_names()['names']
    most = {'hair': len(names['CP_HAIR_STYLE']), 'beard': len(names['CP_FACEHAIR1_STY']), 'length': LENGTHS,
            'brow': LAST_BROW + 1, 'eye': EYES}
    bits = {(start, width): v for start, width, v in patch.bits}
    for part, v in what.items():
        if part in COLOURS:
            if not (isinstance(v, list) and len(v) == 2 and all(type(t) is int and 0 <= t <= 255 for t in v)):
                raise game.GameError("That color doesn't exist.")
            patch.bytes_[COLOURS[part][0]], patch.bytes_[COLOURS[part][1]] = v
            continue
        if part not in most or type(v) is not int or not 0 <= v < most[part]:
            raise game.GameError("That choice doesn't exist.")
        if part == 'hair':
            patch.bytes_[HAIR] = v
        elif part == 'beard':
            patch.bytes_.update({BEARD + i: v if i == 0 else 0 for i in range(BEARD_LAYERS)})
        else:
            bits[{'length': BEARD_LENGTH, 'brow': BROW, 'eye': EYE}[part]] = v
    patch.bits = sorted((*place, v) for place, v in bits.items())
    return patch


def _hex(rgb) -> str:
    return '#' + ''.join(f'{max(0, min(255, round(float(c)))):02x}' for c in rgb)


def _png(rgb) -> bytes:
    import numpy as np
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), 'RGB').save(out, 'PNG')
    return out.getvalue()


def _replace(path, data: bytes):
    """A whole new file or the old one, never half of it."""
    new = path.with_name(path.name + '.new')
    new.write_bytes(data)
    os.replace(new, path)
