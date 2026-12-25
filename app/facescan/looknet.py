"""Beard and hair words read from the photo's pixels by two small networks (tools\\train_looknet.py -> data\\looknet.npz).

hairwords and lookdetect read measured features (shares of hair in bands, darkness on a grid): on CelebAMask-HQ men they
named a tenth of the moustaches, a twentieth of the curls and hardly a buzz cut. These networks see the picture itself:
'low' the lower face (72 x 96), 'head' the whole head (100 x 80), both laid on five points (eye centres, nose tip, mouth
corners). They first learnt CelebA's own tags on its men, then our labels of about 3,400 portraits and headshots
(evidence\\v2-looknet). Run here in numpy: a convolution is one matrix product, so nothing new is needed to use them."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / 'data' / 'looknet.npz'
# the five points in CelebA's aligned frame (178 x 218), and each crop there: (x0, y0, width), (columns, rows)
FRAME = np.array([[69.5, 111.5], [108.0, 111.5], [88.0, 134.0], [72.0, 152.0], [105.0, 152.0]])
FIVE = (468, 473, 1, 61, 291)
CROPS = {'low': ((33.0, 126.0, 110.0), (96, 72)), 'head': ((13.0, 2.0, 150.0), (80, 100))}
SHRINK = 0.5                      # a photo laid down at less than this scale is averaged smaller first
PAD = 127                         # beyond the picture
# the labels' words -> hairwords' (AMOUNT_WORDS, TEXTURE_WORDS)
AMOUNT = {'bald': 'bald', 'receding': 'receding', 'buzz': 'shaved', 'short': 'short', 'medium': 'medium', 'long': 'long'}
TEXTURE = {'locs': 'twists_or_dreads'}
# close calls go to the safer cut (chosen on 220 held-out men, checked on 390 others)
BUZZ_MIN = 0.5                    # a buzz cut needs this much, else the next likeliest
BELOW_CAP = (0.5, 0.3)            # hair out from under a cap: P(medium) + P(long), or the second with hairwords' yes
# Red is rare and shares its probability with brown and blond, so it is called before it is the likeliest: red hair from
# RED_HAIR (held-out men: 6 of 18 found, 4 of 850 others called), with a red beard from RED_WITH_BEARD (half the men with
# one have red hair); a red beard from RED_BEARD, the mean of this network and hairwords' reader.
RED_HAIR, RED_WITH_BEARD, RED_BEARD = 0.3, 0.12, 0.2


def similarity(a, b) -> np.ndarray:
    """(2, 3): the turn, scale and shift that lays points a nearest points b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb = a.mean(0), b.mean(0)
    p, q = a - ma, b - mb
    d = float((p ** 2).sum())
    c, s = float((p * q).sum()) / d, float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()) / d
    r = np.array([[c, -s], [s, c]])
    return np.column_stack([r, mb - r @ ma])


def crops(rgb, points) -> dict:
    """{'low': (72, 96, 3), 'head': (100, 80, 3)} uint8 of a photo (uint8 RGB, MediaPipe points in pixels)."""
    import cv2
    five = np.asarray(points, float)[list(FIVE), :2]
    out = {}
    for name, ((x0, y0, width), (w, h)) in CROPS.items():
        k = w / width
        goal = (FRAME - [x0, y0]) * k
        m, im = similarity(five, goal), np.ascontiguousarray(rgb, np.uint8)
        scale = float(np.hypot(m[0, 0], m[0, 1]))
        if scale < SHRINK:
            f = scale * 1.6
            im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            m = similarity(five * [im.shape[1] / rgb.shape[1], im.shape[0] / rgb.shape[0]], goal)
        out[name] = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(PAD,) * 3)
    return out


def _conv(x, weight, bias, stride=1) -> np.ndarray:
    """x (rows, cols, in) through a 3 x 3 (padded) or 1 x 1 convolution: weight (in * k * k, out)."""
    if weight.shape[0] == x.shape[2]:
        return x[::stride, ::stride] @ weight + bias
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(p, (3, 3), (0, 1))[::stride, ::stride]      # (r, c, in, 3, 3)
    return view.reshape(*view.shape[:2], -1) @ weight + bias


def _pool(x) -> np.ndarray:
    """2 x 2 maxima, an odd last row or column on its own."""
    r, c = x.shape[0] + x.shape[0] % 2, x.shape[1] + x.shape[1] % 2
    x = np.pad(x, ((0, r - x.shape[0]), (0, c - x.shape[1]), (0, 0)), constant_values=-np.inf)
    return x.reshape(r // 2, 2, c // 2, 2, -1).max((1, 3))


BLOCKS = (('b0', 1), ('b1', 2), ('b2', 1), ('b3', 2), ('b4', 1))


def forward(net: dict, image) -> np.ndarray:
    """The network's raw outputs for one uint8 crop."""
    x = np.asarray(image, np.float32) / 127.5 - 1.0
    x = np.maximum(_conv(x, net['stem_w'], net['stem_b'], 2), 0.0)
    for name, stride in BLOCKS:
        y = np.maximum(_conv(x, net[name + 'a_w'], net[name + 'a_b'], stride), 0.0)
        y = _conv(y, net[name + 'c_w'], net[name + 'c_b'])
        x = np.maximum(y + (_conv(x, net[name + 'e_w'], net[name + 'e_b'], stride) if name + 'e_w' in net else x), 0.0)
    x = _pool(x).transpose(2, 0, 1).ravel()
    return np.maximum(x @ net['fc_w'] + net['fc_b'], 0.0) @ net['out_w'] + net['out_b']


@dataclass
class LookNet:
    nets: dict                    # crop -> [weights of each network]
    tasks: dict                   # crop -> [(task, words)]
    lean: dict                    # task -> (word, share): that word is called whenever its probability reaches the share

    def read(self, rgb, points) -> dict:
        """{task: {word: probability}}: the mean over the networks and the mirrored crop."""
        out = {}
        for crop, image in crops(rgb, points).items():
            if crop not in self.nets:
                continue
            total = {}
            for net in self.nets[crop]:
                z = (forward(net, image) + forward(net, image[:, ::-1])) / 2.0
                a = 0
                for task, words in self.tasks[crop]:
                    e = np.exp(z[a:a + len(words)] - z[a:a + len(words)].max())
                    total[task] = total.get(task, 0.0) + e / e.sum() / len(self.nets[crop])
                    a += len(words)
            for task, words in self.tasks[crop]:
                out[task] = dict(zip(words, map(float, total[task])))
        return out

    def call(self, task: str, p: dict) -> str:
        """The word of a task's probabilities: the leaning word when it reaches its share, else the likeliest."""
        word, share = self.lean.get(task, ('', 2.0))
        return word if p.get(word, 0.0) >= share else max(p, key=p.get)


    def calls(self, calls, p: dict):
        """lookdetect.LookCalls with the facial hair's kind and length called here (freckles and brows stay)."""
        from .lookdetect import FAMILIES, LENGTHS
        if not {'beard', 'beard_length'} <= set(p):
            return calls
        proba = {**calls.proba, 'facial_hair': np.array([p['beard'][w] for w in FAMILIES]),
                 'length': np.array([p['beard_length'][w] for w in LENGTHS])}
        return replace(calls, facial_hair=self.call('beard', p['beard']),
                       length=self.call('beard_length', p['beard_length']), proba=proba)

    def words(self, words, p: dict):
        """hairwords.WordsReading with the amount, texture, colour, fringe and the hair below a brim read here; the cap
        stays hairwords'. Its white is a share of this grey, as hairwords split them."""
        if not {'hair_length', 'hair_texture', 'hair_colour', 'fringe'} <= set(p):
            return words
        amount = {AMOUNT[w]: v for w, v in p['hair_length'].items()}
        texture = {TEXTURE.get(w, w): v for w, v in p['hair_texture'].items()}
        long_ = self.call('hair_length', p['hair_length'])
        if long_ == 'buzz' and p['hair_length']['buzz'] < BUZZ_MIN:
            long_ = max((w for w in p['hair_length'] if w != 'buzz'), key=p['hair_length'].get)
        new = {'amount': AMOUNT[long_], 'amount_p': amount, 'texture_p': texture,
               'texture': max(texture, key=texture.get), 'net': True}
        colour = dict(p['hair_colour'])
        beard_red = p.get('beard_colour', {}).get('red', 0.0) if self.call('beard', p.get('beard', {'clean': 1.0})) != 'clean' else 0.0
        if colour['red'] >= (RED_WITH_BEARD if beard_red >= RED_HAIR else RED_HAIR):
            colour = _called(colour, 'red')
        grey = colour.pop('gray') + colour.pop('mixed_gray')
        old = words.colour or {}
        white = old.get('white', 0.0) / max(old.get('white', 0.0) + old.get('gray', 0.0), 1e-9)
        colour.update(gray=grey * (1.0 - white), white=grey * white)
        if words.colour is None:
            new.update(colour=colour, colour_from='capped')
        else:
            new['colour'] = _same_kind(words.colour, colour)
        if words.capped:
            below = p['hair_length']['medium'] + p['hair_length']['long']
            seen = below >= BELOW_CAP[words.brim == 'medium_or_long']
            new.update(brim='medium_or_long' if seen else 'short', brim_p=below)
        else:
            new.update(bangs=p['fringe']['yes'] >= 0.5, bangs_p=p['fringe']['yes'])
        return replace(words, **new)

    def beard(self, colours, p: dict):
        """hairwords.read_beard's colour words (or None) with this network's probabilities."""
        if colours is None or 'beard_colour' not in p:
            return colours
        new = dict(p['beard_colour'])
        red = (new['red'] + colours.get('red', 0.0)) / 2.0
        return _same_kind(colours, _called(new, 'red') if red >= RED_BEARD else new)


def _called(colours: dict, word: str) -> dict:
    """The probabilities with `word` made the likeliest (0.6 or its own), the others sharing the rest as they did."""
    top = max(0.6, colours[word])
    rest = sum(v for w, v in colours.items() if w != word) or 1.0
    return {w: top if w == word else v * (1.0 - top) / rest for w, v in colours.items()}


def _same_kind(old, new: dict) -> dict:
    """new, carrying the photo's own colour when old does (lookcolour.WordProbs)."""
    from .hairwords import _same_kind as keep
    return keep(old, new)


_loaded, _last = {}, {}


def reading(rgb, points) -> tuple:
    """(networks, their reading of the photo), or (None, None) without the file. The last photo's is kept."""
    net = load()
    if net is None:
        return None, None
    key = (id(net), rgb.shape, rgb[::37, ::41].tobytes(), np.asarray(points, float).tobytes())
    if key not in _last:
        _last.clear()
        _last[key] = net.read(rgb, points)
    return net, _last[key]


def words_of(rgb, points, words):
    """hairwords' reading of a photo with the networks' words in it (as it is without the file)."""
    net, seen = reading(rgb, points)
    return words if net is None else net.words(words, seen)


def load(path: Path = None):
    """The networks (cached while the file is unchanged), or None without the file: the measured readers decide."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        return None
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        nets, tasks, lean = {}, {}, {}
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                part = k.split('/')
                if part[0] == 'net':
                    seeds = nets.setdefault(part[1], {})
                    seeds.setdefault(int(part[2]), {})[part[3]] = z[k].astype(np.float32)
                elif part[0] == 'task':
                    tasks.setdefault(part[1], []).append((int(part[2]), part[3], tuple(str(w) for w in z[k])))
                elif part[0] == 'lean':
                    lean[part[1]] = (part[2], float(z[k]))
        _loaded[key] = LookNet({c: [s[i] for i in sorted(s)] for c, s in nets.items()},
                               {c: [(t, w) for _, t, w in sorted(v)] for c, v in tasks.items()}, lean)
    return _loaded[key]
