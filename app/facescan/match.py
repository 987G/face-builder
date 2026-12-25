"""Picture -> the game's own face-editor values: out_root\\<key>\\values.txt, preview.png and meta.json.

The values are one head-shape preset and the 149 shape sliders, the look's styles (styles.match_looks: brow style,
facial hair (style, length), hair style and roughness: the look detectors, lookdetect, say the facial hair family and
length, the brow thickness and the freckles (data\\lookdetect.npz from tools\\train_lookdetect.py), and the in-game
catalogue picks the style within them, data\\catalogue_styles.npz from tools\\make_catalogue_styles.py; the hair
model, hairdetect, reads the photo's hair, data\\hair_model.npz from tools\\train_hair.py, and the word model,
hairwords, turns it into the words our labellers used: the cap (also one the hair model missed), amount, texture, hair
below a brim, hair and beard colour, data\\hair_words.npz from tools\\train_capcolour.py (Task T5); a cap gives a
short style, or a medium one for hair hanging below the brim) and its colours and complexion (lookcolour.pick: skin
U/V, eye colour (the eye word model's reading of the irises, eyecolour: our labellers' eye-colour words, the
word's game eye; data\\eye_words.npz from tools\\train_eyecolour.py; Task T9), brow colour, the hair and beard colour
of the words (word_colours; under a cap the hair below the brim), complexion slots, pimples, moles, freckles (the
detector's call); data\\catalogue_colours.npz from tools\\make_catalogue_tables.py), and the age layers
(ageskin.read_layers on the main picture: forehead wrinkles, eye bags, crow's feet, smile lines and Aging, slots 4, 6,
7, 8, 24, each written; data\\aging_model.npz from tools\\train_aging.py and antelopev2's genderage.onnx; Task T7).
Either catalogue, the detectors, the hair model, the word model, the eye word model or the age models missing, or a
FACESCAN_HEAD_MODEL value that names no head model, is a setup error raised before the picture is read. The values file
is the hand-over to `save apply` and the game build's reader (appearance.values_text), written with 'arrived 0'.
The key comes from the picture's bytes (picture_key: the same uuid as v1's scan id), so a picture is matched once
whatever its name. Any picture name is accepted: the values file, which must be ASCII, holds ascii_name of it (accents
dropped, any other character '_'); meta.json and Matched keep the name itself.
Several pictures of one person (match([main, other, ...]), `match <pic> [<pic> ...]`; Task T4): the shape, the looks
and the colours come from the first; each other picture is checked as a single one is (readable, a face at least
MIN_FACE_PX wide, turned at most shapefit.MAX_YAW_DEG) and left out with a note when it fails. The hair (class, style
and colour) comes from the best picture with no cap (hair_picture over the word model's cap decision: colour photos
first, colour_photo, then the most frontal, then the largest face): a capped photo can only give the cap style and the
colour of the hair below its brim. A black-and-white hair picture gives the style only; the colour then stays the
brows'. The key of
several pictures is pictures_key of them all, in order; one picture behaves exactly as before.
The shape comes from one of three routes (`shape`):
- 'predictor' (default): headmodel.predict_head turns the picture (its identity features, identity.features, and/or
  its face points, as the trained model reads them) into a neutral 3D head learned from the game's own sculpted
  players and their official headshots, and densefit.fit_editor finds the preset and sliders whose head is closest to
  it, vertex to vertex. Needs data\\headmodel.npz (tools\\train_headmodel.py) and, for a model that reads identity
  features, the models it names (identity.check_embedder: face recognition, and since Task P5 SHeaP's head shape
  model, data\\sheap\\model_paper.pt, CC BY-NC 4.0, run through PyTorch); without them the match is a setup error
  (FileNotFoundError), raised before the picture is read. It is the default because it builds heads closer to the
  real players than the landmarks route on the three test faces (Tasks P2-P5); it is still close to a good average
  head (Task P5: 0.40 mm better than the mean head on the test players, P4 0.37).
- 'landmarks': shapefit.match_shape, fitting the face points themselves. Its folder is out_root\\<key>-landmarks\\ so
  both can sit side by side.
- 'lookalike': lookalike.choose finds the real player in the game whose face looks most like the photo's (face
  recognition, then face proportions), and the head is lookalike.editor_fit of his sculpted head (densefit, cached per
  player). Its look uses a safer brow (styles.safe_looks: the game's most common brow of the detected class) instead
  of the catalogue's brow pick; facial hair as the other routes. meta.json's 'lookalike' names the chosen player,
  the first candidates with their scores and why he won. Needs data\\lookalike_gallery.npz
  (tools\\make_lookalike_gallery.py) and the face recognition models. Folder out_root\\<key>-lookalike\\;
  identity='sface' chooses with SFace alone (Apache-2.0; ArcFace's model is for non-commercial research only), into
  <key>-lookalike-sface\\; without the ArcFace model the default falls back to SFace alone (one line on stderr);
  exclude_self=True (evaluations) leaves out the gallery players whose headshot is the photo itself, + -noself.
A folder is written under a temporary name and renamed into place, so out_root\\<key>\\ is always complete.
meta.json records the matcher's fingerprint (route_fingerprint: the code, the data files and, for the predictor,
the selected head model file). A folder made by another matcher or for the other
body, or any folder when again=True, is matched again; otherwise it is returned as written, so its picture name is the
name of the picture that wrote it (match(), read_matched, values.txt and meta.json always agree).
allow_preset=False matches with the shape sliders alone (no head-shape preset) into out_root\\<key>-nopreset\\ (after any -landmarks), so
both versions of a picture can sit side by side; Matched.key is the folder's name.
"""
import hashlib
import io
import json
import os
import shutil
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import strands
from .errors import BadPicture

VALUES, PREVIEW, META = 'values.txt', 'preview.png', 'meta.json'
NO_PRESET_SUFFIX = '-nopreset'  # folder name suffix of a sliders-only match
SHAPES = ('predictor', 'landmarks', 'lookalike')     # shape routes; the first is the default
SHAPE_SUFFIX = {'predictor': '', 'landmarks': '-landmarks', 'lookalike': '-lookalike'}
NO_SELF_SUFFIX = '-noself'      # folder name suffix of a lookalike match with the photo's own player left out
SFACE_SUFFIX = '-sface'         # folder name suffix of a lookalike match chosen with SFace alone
IDENTITIES = ('arcface+sface', 'sface')     # lookalike.FEATURES: the face recognition of the lookalike route
MIN_FACE_PX = 80                # narrowest face (face points' width in picture pixels), as v1's build
PREVIEW_H = 512                 # preview height: the photo at this height, then render_shape's front and side
KEY_NAMESPACE = uuid.NAMESPACE_OID   # fixed: the same picture always gets the same key (v1's scan id)
FRONTAL_STEP_DEG = 10           # hair picture: turns within the same 10 degrees count as equally frontal
COLOUR_SIDE = 256               # colour_photo reads the picture scaled to at most this many pixels
COLOUR_BIN_L = 8.0              # ... in CIELAB lightness bins this wide
COLOUR_SPREAD = 2.5             # a colour photo's colours spread at least this far (a*, b*) round each bin's median
                                # (Task T4, on training / validation players' Commons pictures and 300 MiLB
                                # headshots: every MiLB colour photo >= 2.9, its black-and-white ones <= 2.33;
                                # Commons: 3 dark or dirt-brown colour photos under, 1 sepia card over)
SAME_PERSON = 0.2180            # an extra picture's face is the main picture's person from this ArcFace likeness
                                # (cosine, mirror image averaged; look check 4: a Commons photo of Ohtani with another
                                # man gave the other man's hair). Task C2's same-person cut, re-made on the larger
                                # pictures with mirrored features: the lowest score at most 1 % of 2,772,117 pairs of
                                # different players reach (its thumbnail figure was 0.2152)
_PKG = Path(__file__).resolve().parent
# What decides a match: the code (hashed by content) and the generated tables (by name, size and modification time).
MATCHER_SOURCES = tuple(_PKG / n for n in ('match.py', 'shapefit.py', 'skin.py', 'appearance.py', 'editormodel.py',
                                           'landmarks.py', 'fit.py', 'correspond.py', 'headmodel.py', 'densefit.py',
                                           'identity.py', 'styles.py', 'catalogue_match.py', 'lookcolour.py',
                                           'raster.py', 'lookalike.py', 'sheap.py', 'lookdetect.py',
                                           'hairdetect.py', 'hairwords.py', 'gamehead.py', 'preview.py', 'lz4p.py',
                                           'tx12.py', 'ageskin.py', 'aging.py', 'eyecolour.py', 'headshape.py', 'locs.py',
                                           'hanging.py', 'looknet.py', 'heic.py', 'strands.py',
                                           'stylemasks.py'))
MATCHER_DATA = tuple(_PKG / 'data' / n for n in ('face_reference.npz', 'editor_tables.json', 'skin_options.json',
                                                 'style_masks.npz', 'catalogue_styles.npz', 'catalogue_colours.npz',
                                                 'lookdetect.npz', 'hair_model.npz', 'hair_words.npz',
                                                 'look_model.npz',
                                                 'mp_to_head.npz', 'face_landmarker.task', 'headmodel.npz',
                                                 'lookalike_gallery.npz',
                                                 'sface/face_recognition_sface_2021dec.onnx',
                                                 'antelopev2/glintr100.onnx', 'sheap/model_paper.pt',
                                                 'aging_model.npz', 'antelopev2/genderage.onnx',
                                                 'eye_words.npz', 'headshape.npz', 'locs.npz', 'looknet.npz'))


class SetupError(OSError):
    """The mod is set up wrong (not the picture's fault): the command line reports it as one line, exit 1."""


@dataclass(frozen=True)
class Matched:
    key: str
    values_path: Path
    preview_path: Path
    picture_name: str


def picture_key(data: bytes) -> str:
    """Lowercase uuid5 (NAMESPACE_OID) of the picture's SHA-256 hex digest: v1's scan id."""
    return str(uuid.uuid5(KEY_NAMESPACE, hashlib.sha256(data).hexdigest())).lower()


def pictures_key(datas) -> str:
    """The key of one or more pictures of a person (the first the main one): picture_key of one; of several, uuid5
    of their SHA-256 hex digests joined by '+', in order."""
    datas = list(datas)
    if len(datas) == 1:
        return picture_key(datas[0])
    return str(uuid.uuid5(KEY_NAMESPACE, '+'.join(hashlib.sha256(d).hexdigest() for d in datas))).lower()


def ascii_name(name: str) -> str:
    """A picture name as the values file holds it (printable ASCII): accents dropped, any other character '_'."""
    s = ''.join(c for c in unicodedata.normalize('NFKD', str(name)) if not unicodedata.combining(c))
    return ''.join(c if ' ' <= c <= '~' else '_' for c in s) or '_'


@dataclass(frozen=True)
class HairPicture:
    """One usable picture of the person as a hair source."""
    index: int                    # its place among the pictures given (0: the main one)
    name: str
    capped: bool                  # the word model's cap decision (hairdetect's, or a cap it missed)
    colour: bool                  # colour_photo
    yaw: float                    # degrees
    width: float                  # face width, picture pixels
    reading: object = field(default=None, compare=False)   # hairdetect.HairReading
    words: object = field(default=None, compare=False)     # hairwords.WordsReading
    likeness: float = 1.0         # ArcFace likeness to the main picture's face (1 for the main one)


def same_person(main, faces) -> tuple:
    """(index of the face most like `main`, or None when none reaches SAME_PERSON; every face's likeness): `main` and
    each of `faces` are unit identity features (identity.embed); likeness = their dot product (cosine)."""
    likeness = [float(np.dot(main, f)) for f in faces]
    k = int(np.argmax(likeness)) if likeness else None
    return (k if k is not None and likeness[k] >= SAME_PERSON else None), likeness


def hair_picture(pictures):
    """The picture the hair comes from: among those with no cap, colour photos first, then the most frontal (to
    FRONTAL_STEP_DEG), then the largest face; None when every picture is capped."""
    capless = [p for p in pictures if not p.capped]
    return min(capless, key=lambda p: (not p.colour, int(abs(p.yaw) // FRONTAL_STEP_DEG), -p.width), default=None)


def colour_spread(lab) -> float:
    """Mean distance (a*, b*) of each pixel's colour from the median colour of its lightness bin (COLOUR_BIN_L)."""
    lab = np.asarray(lab, float).reshape(-1, 3)
    bins = np.floor(lab[:, 0] / COLOUR_BIN_L).astype(int)
    dev = np.zeros(len(lab))
    for b in np.unique(bins):
        m = bins == b
        dev[m] = np.linalg.norm(lab[m, 1:] - np.median(lab[m, 1:], 0), axis=1)
    return float(dev.mean())


def colour_photo(rgb) -> bool:
    """False for a grey or toned (sepia) picture, whose colour (CIELAB a*, b*) follows its lightness; True when the
    colours at one lightness spread COLOUR_SPREAD or more round their median (colour_spread of the picture scaled to
    at most COLOUR_SIDE px)."""
    from PIL import Image
    from .skin import _lab
    im = Image.fromarray(np.ascontiguousarray(np.asarray(rgb, np.uint8)))
    k = COLOUR_SIDE / max(im.size)
    if k < 1:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
    return colour_spread(_lab(np.asarray(im, float).reshape(-1, 3) / 255.0)) >= COLOUR_SPREAD


def matcher_fingerprint(sources=MATCHER_SOURCES, data=MATCHER_DATA) -> str:
    """16 hex digits: SHA-256 over each source file's name and bytes and each data file's name, size and modification
    time. A missing data file counts as 'missing' (the match itself reports it), so this never fails for one."""
    h = hashlib.sha256()
    for path in map(Path, sources):
        h.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    for path in map(Path, data):
        try:
            st = path.stat()
            stamp = f'{st.st_size} {st.st_mtime_ns}'
        except FileNotFoundError:
            stamp = 'missing'
        h.update(f'{path.name} {stamp}\0'.encode())
    return h.hexdigest()[:16]


def _selected_head_model() -> Path:
    """headmodel.model_path(); a FACESCAN_HEAD_MODEL value that names no model is a SetupError."""
    from . import headmodel
    try:
        return headmodel.model_path()
    except ValueError as e:
        raise SetupError(str(e)) from None


def route_fingerprint(shape: str) -> str:
    """matcher_fingerprint of a shape route: the predictor's also covers the head model file FACESCAN_HEAD_MODEL
    selects, so switching it matches again."""
    extra = (_selected_head_model(),) if shape == 'predictor' else ()
    return matcher_fingerprint(MATCHER_SOURCES, MATCHER_DATA + extra)


def _meta(folder: Path) -> dict:
    try:
        m = json.loads((folder / META).read_text(encoding='utf-8'))
        return m if isinstance(m, dict) else {}
    except (OSError, ValueError):
        return {}


def read_matched(out_root: Path, key: str) -> Matched | None:
    """The matched picture `key` in out_root, or None when its values.txt is not there."""
    folder = Path(out_root) / key
    if not (folder / VALUES).is_file():
        return None
    return Matched(key, folder / VALUES, folder / PREVIEW, str(_meta(folder).get('picture', '')))


_parts = {}


def _model_parts(romfs: Path):
    """The editor model, the face-to-head table and the game's head, loaded once per romfs folder."""
    key = str(romfs)
    if key not in _parts:
        from .correspond import load
        from .editormodel import load_model
        from .gamehead import load_head
        _parts[key] = (load_model(romfs), load(), load_head(romfs))
    return _parts[key]


def _preview(rgb, pos_ft, head, look=None):
    """The photo beside the head, front and side; look: render_look's (appearance, style tables, catalogue colours,
    face-to-head table, strands), else plain grey."""
    from PIL import Image
    from .preview import render_look, render_shape
    photo = Image.fromarray(rgb)
    photo = photo.resize((max(1, round(photo.width * PREVIEW_H / photo.height)), PREVIEW_H), Image.LANCZOS)
    shape = render_shape(pos_ft, head) if look is None else render_look(pos_ft, head, *look)
    out = Image.new('RGB', (photo.width + shape.width, PREVIEW_H))
    out.paste(photo, (0, 0))
    out.paste(shape, (photo.width, 0))
    return out


def _head_shape(hm):
    """headshape's table for the head model in use, None for the opt-in SHeaP model (it has none); one made for another
    head model is a SetupError."""
    from . import headmodel, headshape
    if headmodel.model_path() == headmodel.HEADMODEL_SHEAP:
        return None
    try:
        table = headshape.load()
    except ValueError as e:
        raise SetupError(str(e)) from None
    if table.model != headshape.model_id(hm):
        raise SetupError('headshape.npz belongs to another head model: run tools\\train_headshape.py again')
    return table


def _predicted_shape(rgb, points, scores, wh, hm, table, model, corr, head, body, allow_preset):
    """ShapeFit of the predictor route: the predicted head, fitted by the dense editor fit."""
    from dataclasses import replace
    from . import headmodel
    from .densefit import fit_editor
    from .headshape import SliderAim
    from .shapefit import MAX_YAW_DEG
    yaw = headmodel.face_yaw(points, hm)
    if abs(yaw) > MAX_YAW_DEG:
        raise BadPicture('the face is turned too far to the side')
    want = headmodel.predict_head(points, scores, wh, hm, rgb=rgb, shape=table)
    fit = fit_editor(want, model, body=body, allow_preset=allow_preset, head=head,
                     aim=SliderAim(table, corr, head, want) if table else None)
    return replace(fit, yaw_deg=yaw, notes=['shape: head predicted from the face'
                                            + (', with the proportions of the picture' if table else '')
                                            + ', then matched by the editor'])


def _lookalike_shape(rgb, points, scores, gallery, romfs, model, head, body, allow_preset, exclude_self, identity):
    """(ShapeFit, lookalike.Choice) of the lookalike route."""
    from dataclasses import replace
    from . import lookalike
    choice = lookalike.choose(rgb, points, scores, gallery, exclude_self=exclude_self, features=identity)
    fit = lookalike.editor_fit(choice.chosen.name, romfs, model, head, body=body, allow_preset=allow_preset)
    return replace(fit, yaw_deg=choice.yaw_deg, notes=[f'shape: the editor fit of the head of {choice.why}']), choice


def _turn(points, corr, head) -> float:
    """The face's turn in the picture, degrees (the pose fit against MediaPipe's canonical face, as the head
    dataset's)."""
    from .fit import point_weights, pose
    from .shapefit import DEPTH, yaw_deg
    q = np.asarray(points, float)[:468] * np.array([1.0, -1.0, -1.0])
    return yaw_deg(pose(corr.mp_canonical, q, point_weights(head, corr), DEPTH)[1])


def word_colours(words, beard_words, model, name: str = None, black_and_white: bool = False,
                 overall_age: str = None):
    """lookcolour.WordColours for pick (Task T5): the hair's colour words (None when none were read, or from a
    black-and-white picture: the brows decide) with the decision of the detector that read them, the beard's (None:
    the beard measure), the word model's anchors, cuts and beard limit; name: the hair's picture when not the main.
    Look 8: overall_age (ageskin's word for the main picture; None: not read) asks more of grey hair on a face that is
    not old (hairwords.grey_needs_age), and of a grey beard there when the hair is seen (no cap) and is not grey: under
    a cap the few grey beard calls on training + validation players were right at any age. Unsure hair below a brim
    takes a surely red beard's red (hair_of_red_beard)."""
    from .hairwords import GREY_WORDS, grey_needs_age, hair_of_red_beard
    from .lookcolour import WordColours
    hair = None if black_and_white or words is None else words.colour
    note = 'hair words' + (f' of {name}' if name else '') + (' below the brim' if hair and words.colour_from ==
                                                              'capped' else '')
    beard_note, not_grey = 'beard words', f'; not sure enough of grey for a face that reads {overall_age}'
    aged, beard = grey_needs_age(hair, overall_age), beard_words
    if aged and not words.capped and max(aged, key=aged.get) not in GREY_WORDS:
        beard = grey_needs_age(beard_words, overall_age)
    note += not_grey if aged is not hair else ''
    beard_note += not_grey if beard is not beard_words else ''
    hair = aged
    if hair and words.capped:
        hair = hair_of_red_beard(aged, beard)
        note += '; unsure, so the red of the beard' if hair is not aged else ''
    return WordColours(hair=hair, hair_note=note, beard=beard, beard_note=beard_note,
                       anchors=model.anchors, cuts=model.cuts,
                       decide={'hair': model.decide[words.colour_from] if hair else 'argmax',
                               'beard': model.decide['beard']},
                       beard_margin=model.beard_margin, beard_clear=model.beard_clear)


def _other_pictures(pictures, datas, corr, head, hair_model, hair_words, main_id):
    """([HairPicture] of the pictures after the first that pass a single picture's checks, notes on the others). In
    each, the face is the one most like the main picture's (main_id: its ArcFace features; same_person); a picture
    with no face reaching SAME_PERSON is left out."""
    from PIL import Image
    from . import hairdetect, hairwords, identity, landmarks, lookcolour, looknet
    from .shapefit import MAX_YAW_DEG
    out, notes = [], []
    for i, (path, data) in enumerate(zip(pictures, datas)):
        if i == 0:
            continue
        try:
            if not data:
                raise BadPicture('the file is empty')
            try:
                rgb = landmarks.load_picture(io.BytesIO(data))
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                raise BadPicture('not a picture the tool can read') from None
            found = landmarks.detect_all_with_scores(rgb)
            k, likeness = same_person(main_id, [identity.embed(rgb, p, 'arcface') for p, _ in found])
            if k is None:
                raise BadPicture(f'no face in it looks like the main picture\'s person (likeness '
                                 f'{max(likeness):.2f}, at least {SAME_PERSON})')
            pts = found[k][0]
            width = float(np.ptp(pts[:, 0]))
            if width < MIN_FACE_PX:
                raise BadPicture(f'the face is too small ({width:.0f} px wide, at least {MIN_FACE_PX})')
            yaw = _turn(pts, corr, head)
            if abs(yaw) > MAX_YAW_DEG:
                raise BadPicture('the face is turned too far to the side')
        except BadPicture as e:
            notes.append(f'picture {path.name}: not used ({e})')
            continue
        r = hairdetect.read_hair(rgb, pts, hair_model)
        w = hairwords.read_words(rgb, pts, r, lookcolour.brow_colour(rgb, pts), hair_words, hair_model.crown_u)
        w = looknet.words_of(rgb, pts, w)
        out.append(HairPicture(i, path.name, bool(w.capped), colour_photo(rgb), yaw, width, r, w, likeness[k]))
    return out, notes


def _words_meta(w) -> dict:
    """meta.json's 'hair_words': what the word model read from the hair's picture (Task T5)."""
    r = lambda d: None if d is None else {k: round(float(v), 3) for k, v in d.items()}   # noqa: E731
    seen = not w.capped                     # amount and texture are read only on a capless picture (review M9)
    return {'capped': bool(w.capped), 'cap_probability': round(float(w.cap_p), 3), 'colour': r(w.colour),
            'colour_from': w.colour_from, 'side_hair_px': int(w.side_px), 'amount': w.amount if seen else None,
            'amount_probabilities': r(w.amount_p) if seen else None, 'texture': w.texture if seen else None,
            'texture_probabilities': r(w.texture_p) if seen else None,
            'brim': w.brim, 'brim_probability': round(float(w.brim_p), 3),
            'bangs': None if w.bangs is None else bool(w.bangs),           # Task T6: None when not read
            'bangs_probability': None if w.bangs_p is None else round(float(w.bangs_p), 3)}


def match(picture, romfs: Path, out_root: Path, body: str = 'male', again: bool = False,
          allow_preset: bool = True, shape: str = SHAPES[0], exclude_self: bool = False,
          identity: str = IDENTITIES[0]) -> Matched:
    """Match `picture` into out_root\\<key>\\ (<key>-landmarks with shape='landmarks', <key>-lookalike with
    'lookalike', + -sface with identity='sface', + -noself with exclude_self; then -nopreset with
    allow_preset=False: the shape sliders alone, no head-shape preset). A folder already there for the same body and matcher fingerprint is
    returned as it is (with the picture name it was written with) unless `again`. Raises BadPicture for an empty file, a file that is not a
    picture, no face, a face under MIN_FACE_PX wide or turned too far; FileNotFoundError for the picture gone or a
    file the mod needs missing (the MediaPipe model, the editor tables, the face reference, the head model, a game file).
    picture: one picture, or a list of pictures of one person (the first the main one; see the module notes: the
    others' checks only leave them out, with a note)."""
    if body not in ('male', 'female'):
        raise ValueError(f"body must be 'male' or 'female', got {body!r}")
    if shape not in SHAPES:
        raise ValueError(f'shape must be one of {SHAPES}, got {shape!r}')
    if exclude_self and shape != 'lookalike':
        raise ValueError("exclude_self is for shape='lookalike' only")
    if identity not in IDENTITIES:
        raise ValueError(f'identity must be one of {IDENTITIES}, got {identity!r}')
    if identity != IDENTITIES[0] and shape != 'lookalike':
        raise ValueError("identity is for shape='lookalike' only")
    pictures = [Path(picture)] if isinstance(picture, (str, os.PathLike)) else [Path(p) for p in picture]
    if not pictures:
        raise ValueError('match needs a picture')
    picture, out_root = pictures[0], Path(out_root)
    datas = [p.read_bytes() for p in pictures]                  # a picture gone: FileNotFoundError
    data = datas[0]
    if not data:
        raise BadPicture('the file is empty')
    key = (pictures_key(datas) + SHAPE_SUFFIX[shape] + (SFACE_SUFFIX if identity == 'sface' else '')
           + (NO_SELF_SUFFIX if exclude_self else '')
           + ('' if allow_preset else NO_PRESET_SUFFIX))
    fingerprint = route_fingerprint(shape)                     # a bad FACESCAN_HEAD_MODEL: a SetupError
    done = read_matched(out_root, key)
    if done and not again:
        meta = _meta(out_root / key)
        if (meta.get('body') == body and meta.get('matcher') == fingerprint
                and meta.get('allow_preset', True) == allow_preset and meta.get('shape') == shape
                and meta.get('exclude_self', False) == exclude_self
                and meta.get('identity', IDENTITIES[0]) == identity):
            return done
    hm = None
    if shape == 'predictor':
        from . import headmodel
        hm = headmodel.load_headmodel()                         # missing: a setup error before any work
        if headmodel.uses_picture(hm):
            from .identity import check_embedder        # (identity is this function's argument)
            check_embedder(getattr(hm, 'embedder', 'sface'))
        table = _head_shape(hm)                                 # (and its proportions table)
    gallery = None
    if shape == 'lookalike':
        from . import lookalike
        gallery = lookalike.load_gallery()                      # missing: a setup error before any work
        lookalike.usable_features(identity)                     # SFace missing: a setup error; ArcFace: SFace alone

    from . import hairdetect, hairwords, lookcolour, lookdetect, looknet
    from .catalogue_match import load_catalogue
    from .styles import load_style_tables
    style_tables = load_style_tables()                          # missing: a setup error before any work
    catalogue = load_catalogue()                                # (the in-game catalogue's style maps too)
    colour_catalogue = lookcolour.load_catalogue()              # (and its colours)
    if colour_catalogue is None:
        raise lookcolour.NoCatalogue(f'no catalogue colours at {lookcolour.CATALOGUE} (make them with '
                                     'tools\\make_catalogue_tables.py)')
    detectors = lookdetect.load_detectors()                     # (and the look detectors)
    hair_model = hairdetect.load_model()                        # (and the hair model)
    hair_words = hairwords.load_words()                         # (and the word model)
    from . import ageskin, aging
    age_model = ageskin.load_model()                            # (and the age-layer detectors)
    if ageskin.needs_age(age_model):
        aging.check_model()                                     # (and the age model they read)
    from . import locs
    locs.load_model()                                           # (and the locs detector)
    from . import eyecolour
    eye_words = eyecolour.load_model()                          # (and the eye word model, Task T9)
    if len(pictures) > 1:                                       # several pictures: their faces are checked to be
        from .identity import check_model                       # the main picture's person with ArcFace
        try:
            check_model(model='arcface')
        except FileNotFoundError as e:
            raise SetupError(f'several pictures need the face recognition model: {e}') from None

    t0 = time.time()
    from PIL import Image
    from . import landmarks
    from .appearance import HEAD_SHAPE, VALUES_OFFSET, Appearance, FacePatch, values_text
    from .editormodel import SHAPE_SLOTS, head_for
    from .shapefit import match_shape
    from .styles import look_summary, match_looks, safe_looks
    try:
        rgb = landmarks.load_picture(io.BytesIO(data))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise BadPicture(landmarks.unreadable(data)) from None
    rgb, points, scores = landmarks.upright(rgb)                # NoFace is a BadPicture
    width = float(points[:, 0].max() - points[:, 0].min())
    if width < MIN_FACE_PX:
        raise BadPicture(f'the face is too small ({width:.0f} px wide, at least {MIN_FACE_PX}); use a bigger or '
                         'closer picture')

    model, corr, head = _model_parts(Path(romfs))
    h, w = rgb.shape[:2]
    choice = None
    if shape == 'predictor':
        fit = _predicted_shape(rgb, points, scores, (w, h), hm, table, model, corr, head, body, allow_preset)
    elif shape == 'lookalike':
        fit, choice = _lookalike_shape(rgb, points, scores, gallery, Path(romfs), model, head, body, allow_preset,
                                       exclude_self, identity)
    else:
        fit = match_shape(points, (w, h), scores, model, corr, head, body=body, allow_preset=allow_preset)

    # several pictures: the hair from the best one with no cap (hair_picture), when that is not the main one
    other_notes, used, from_other = [], [], None
    if len(pictures) > 1:
        from .identity import embed
        used, other_notes = _other_pictures(pictures, datas, corr, head, hair_model, hair_words,
                                            embed(rgb, points, 'arcface'))
        r0 = hairdetect.read_hair(rgb, points, hair_model)
        w0 = hairwords.read_words(rgb, points, r0, lookcolour.brow_colour(rgb, points), hair_words,
                                  hair_model.crown_u)
        w0 = looknet.words_of(rgb, points, w0)
        main = HairPicture(0, picture.name, bool(w0.capped), colour_photo(rgb), _turn(points, corr, head), width, r0,
                           w0)
        used = [main] + used
        best = hair_picture(used)
        from_other = best if best is not None and best.index > 0 else None
    hair_args = dict(hair_reading=from_other.reading, hair_source=from_other.name,
                     hair_words_reading=from_other.words) if from_other else {}
    if shape == 'lookalike':
        looks = safe_looks(rgb, points, fit, model, head, style_tables, body=body, corr=corr, catalogue=catalogue,
                           scores=scores, detectors=detectors, hair_model=hair_model, hair_words=hair_words,
                           **hair_args)
    else:
        looks = match_looks(rgb, points, fit, model, head, style_tables, body=body, corr=corr, catalogue=catalogue,
                            scores=scores, detectors=detectors, hair_model=hair_model, hair_words=hair_words,
                            **hair_args)

    # colours and complexion: lookcolour.pick (skin, eye, brow / beard / hair colour, complexion, pimples, moles,
    # freckles: the detector's call; hair and beard colour: the word model's, word_colours), over the colours the
    # look's styles measured
    freckles = (*lookdetect.freckle_values(looks.calls.freckles, detectors),
                f"detector: {looks.calls.note('freckles')}")
    hair = looks.hair
    hair_seen = (hair.render_lab, hair.note())
    if from_other is not None:
        hair_seen = ((hair.render_lab, f'{from_other.name}, {hair.note()}') if from_other.colour else
                     (None, f'{from_other.name} is black and white'))
    age = ageskin.read_layers(rgb, points, scores, age_model)   # the age layers (written below, over lookcolour's 0)
    if used[0].capped if used else looks.cap:                   # the main picture's cap (the ages are read off it)
        ageskin.smooth_under_cap(age)
    words = word_colours(looks.words, looks.beard_words, hair_words, from_other.name if from_other else None,
                         black_and_white=from_other is not None and not from_other.colour,
                         overall_age=age.classes['overall_age'])
    colours = lookcolour.pick(rgb, points, catalogue=colour_catalogue, capped=looks.cap, freckles=freckles,
                              hair=hair_seen, words=words, eye_words=eye_words)
    colour_bytes = colours.bytes_()
    looks.bytes_.update({off: v for off, v in colour_bytes.items() if off in looks.bytes_})

    patch_bytes = {HEAD_SHAPE: fit.head_shape}
    for slot in SHAPE_SLOTS:
        patch_bytes[VALUES_OFFSET + slot] = fit.values[slot]
    patch_bytes.update(looks.bytes_)
    patch_bytes.update(colour_bytes)
    patch_bytes.update({VALUES_OFFSET + slot: v for slot, v in age.values.items()})
    patch = FacePatch(picture=ascii_name(picture.name), picture_sha1=hashlib.sha1(data).hexdigest(), arrived_ns=0,
                      bytes_=patch_bytes, bits=sorted(list(colours.bits()) + list(looks.bits)))
    text = values_text(patch)                                   # checks the patch
    app = patch.apply(Appearance.blank())
    notes = (list(fit.notes) + list(looks.notes) + other_notes
             + [f'colours: {part} from {where}' for part, where in colours.sources.items()]
             + [f'age: {n}' for n in age.notes])

    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f'.matching-{key}-{os.getpid()}'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        (tmp / VALUES).write_bytes(text.encode('ascii'))
        _preview(rgb, head_for(model, app, body == 'female'), head,
                 (app, style_tables, colour_catalogue, corr, strands.grown(romfs, app))).save(tmp / PREVIEW)
        meta = {'key': key, 'picture': picture.name, 'body': body, 'matcher': fingerprint,
                'allow_preset': allow_preset, 'shape': shape, 'exclude_self': exclude_self, 'identity': identity,
                'head_shape': fit.head_shape,
                'rms_mm': round(fit.rms_mm, 2), 'yaw_deg': round(fit.yaw_deg, 1),
                'colours': {'skin_uv': [colours.skin_u, colours.skin_v], 'eye': colours.eye,
                            'complexion': list(colours.complexion), 'freckles': colours.freckles,
                            'freckle_amount': colours.freckle_amount, 'sources': dict(colours.sources)},
                'look': look_summary(looks, style_tables),
                'age_layers': {'values': {str(slot): v for slot, v in age.values.items()}, 'classes': age.classes,
                               'expected': age.scores},
                'detected': {name: getattr(looks.calls, name) for name in lookdetect.DETECTORS},
                'detected_probabilities': {name: {c: round(float(v), 3)
                                                  for c, v in zip(classes, looks.calls.proba[name])}
                                           for name, (_, classes) in lookdetect.DETECTORS.items()},
                'hair': {'capped': bool(hair.capped), 'cap_share': round(hair.cap_share, 3), 'class': hair.hair_class,
                         'amount': hair.amount,
                         'amount_probabilities': {c: round(float(v), 3)
                                                  for c, v in zip(hairdetect.AMOUNTS, hair.proba_amount)},
                         'bangs': bool(hair.bangs), 'length': hair.length,
                         'geometry': {n: round(float(v), 3) for n, v in zip(hairdetect.GEOMETRY_NAMES, hair.geometry)},
                         'colour_srgb': None if hair.colour is None else [round(float(v), 4) for v in hair.colour]},
                'hair_words': _words_meta(looks.words),
                'beard_words': (None if looks.beard_words is None else
                                {k: round(float(v), 3) for k, v in looks.beard_words.items()}),
                'other_faces': landmarks.others(rgb, points),
                'notes': notes, 'seconds': round(time.time() - t0, 1)}
        if choice is not None:
            meta['lookalike'] = choice.meta()
        if len(pictures) > 1:
            meta['pictures'] = [p.name for p in pictures]
            meta['hair_picture'] = from_other.name if from_other else picture.name
            meta['pictures_used'] = [{'name': u.name, 'capped': u.capped, 'colour': u.colour,
                                      'yaw_deg': round(u.yaw, 1), 'face_px': round(u.width),
                                      'likeness': round(u.likeness, 3)} for u in used]
        (tmp / META).write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        target = out_root / key
        if (target / 'face.zip').is_file():     # v1's built scans share the key: never mix the two
            raise FileExistsError(f'{target} holds a v1 face scan; match into another folder (--out)')
        if target.is_dir():                     # a stray folder, or one matched before (other body or matcher, again)
            shutil.rmtree(target)               # (Windows renames never replace a folder)
        try:
            os.replace(tmp, target)
        except OSError:
            if not (target / VALUES).is_file():     # anything but "another match got there first"
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return read_matched(out_root, key)
