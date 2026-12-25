"""Longer hair and fringes of a man, from the hair measured on his photo (hairdetect.hair_geometry).

hairwords' amount detector learnt mostly from small stadium photos and leans to "short" when unsure: of CelebAMask-HQ
men (training part) whose hair hangs beside the face it called 42 % of the long and 82 % of the medium ones short. On a
photo the face fills, the share of hair beside the face at ear height and how far it falls below the ears separate the
lengths by themselves (looked at on 192 such men). Not used on a photo where the face is small (people, headsets and
foliage beside the head read as hair there), or when the head's top shows no hair (a bald man before a dark crowd).

The styles are chosen by eye on the catalogue's side renders (evidence\\catalogue\\hair_style). The roster's commonest
medium styles are swept back off the forehead, and Short Forward, the commonest "fringe", leaves it bare."""
import numpy as np

SIDE_MIN = 0.30                   # share of hair beside the face at ear height
BACK_MIN = -0.9                   # hair seen beside the face below the eyes at all
LONG_SIDE, LONG_BACK = 0.35, 0.35       # long: this much beside the face, this far below the ears (eye-to-chin units)
COVER_MIN = 0.10                  # share of hair between the crown and the brows
FACE_SHARE = 0.25                 # the face's width over the picture's shorter side
CURLY_MIN = 0.40                  # P(curly) + P(coily) + P(twists): twists beside the face are locs.read's business
STRAIGHT_MIN = 0.30               # P(straight): CelebA's wavy / straight labels: 0.87 / 0.62 right here
VERY_LONG = 0.50                  # below the ears

FRINGE = {'straight': 125, 'wavy': 125, 'curly': 114, 'coily': 114}     # Low Fade Messy Bangs, Broccoli Crop
MEDIUM_FRINGE = {'straight': 128, 'wavy': 128, 'curly': 128, 'coily': 34}                       # Shag Surfer
MEDIUM = {'straight': 15, 'wavy': 115, 'curly': 22, 'coily': 34}   # Parted Middle, Bro Flow, Flowing Curly, The Fro
LONG = {'straight': 57, 'wavy': 122, 'curly': 22, 'coily': 34}     # Medium Wild Shag, Lions Mane
LONGEST = {'straight': 18, 'wavy': 123, 'curly': 123, 'coily': 123}                 # Long Straight, Long Curly Mane


def face_share(points, shape) -> float:
    """The face's width over the picture's shorter side."""
    return float(np.ptp(np.asarray(points, float)[:, 0])) / min(shape[0], shape[1])


def length(geometry) -> str:
    """'long', 'medium' or '' (not seen to be longer than short)."""
    cover, back, side = float(geometry[2]), float(geometry[9]), float(geometry[10])
    if cover < COVER_MIN or side < SIDE_MIN or back <= BACK_MIN:
        return ''
    return 'long' if side >= LONG_SIDE and back >= LONG_BACK else 'medium'


def texture(p) -> str:
    """straight / wavy / curly / coily from hairwords' texture probabilities."""
    if p.get('curly', 0.0) + p.get('coily', 0.0) + p.get('twists_or_dreads', 0.0) >= CURLY_MIN:
        return 'coily' if p.get('coily', 0.0) > max(p.get('curly', 0.0), p.get('twists_or_dreads', 0.0)) else 'curly'
    return 'straight' if p.get('straight', 0.0) >= STRAIGHT_MIN else 'wavy'


def choose_read(amount: str, tex: str, bangs: bool, back: float, capped: bool) -> tuple:
    """choose from looknet's words (hairwords' AMOUNT_WORDS and TEXTURE_WORDS): it sees the length in the picture, so
    only how far below the ears the hair reaches is measured. Under a cap only long hair takes a style here."""
    tex = 'curly' if tex == 'twists_or_dreads' else tex
    if amount == 'long' and not (bangs and back < VERY_LONG):
        return (LONGEST if back >= VERY_LONG else LONG)[tex], f'long {tex} hair' + (' below the cap' if capped else '')
    if capped:
        return None
    if amount in ('medium', 'long'):
        return (MEDIUM_FRINGE if bangs else MEDIUM)[tex], f"medium {tex} hair{' with a fringe' if bangs else ''}"
    return (FRINGE[tex], f'a fringe on short {tex} hair') if bangs and amount == 'short' else None


def choose(geometry, bangs: bool, texture_p, hair_class: str) -> tuple:
    """(style, why) for a man without a cap on a photo his face fills, or None: hair_class (hairwords' '<class>' or
    '<class>+bangs') keeps the style chosen from it."""
    tex, long_ = texture(texture_p), length(geometry)
    back, side = float(geometry[9]), float(geometry[10])
    if not long_:
        if bangs and hair_class.partition('+')[0] == 'short':
            return FRINGE[tex], f'a fringe on short {tex} hair'
        return None
    seen = f'{side:.2f} hair beside the face, {back:.2f} below the ears'
    if long_ == 'long':
        return (LONGEST if back >= VERY_LONG else LONG)[tex], f'long {tex} hair ({seen})'
    return (MEDIUM_FRINGE if bangs else MEDIUM)[tex], f"medium {tex} hair{' with a fringe' if bangs else ''} ({seen})"
