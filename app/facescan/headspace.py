"""The head model without the game's heads in it, for the tool other people get (facetool, DESIGN3.md).

headmodel.npz holds the average player head and the ways heads differ (the principal components): shapes made out of
the game's own sculpted heads, so they are not ours to pass on. pack() writes them as recipes instead: which player
heads, and how much of each. unpack() follows the recipes on the player's own copy of the game and writes the very same
headmodel.npz and headshape.npz (their other numbers are what we learned, and travel as they are)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import headmodel, headshape
from .densefit import fit_weights
from .gamehead import load_head

RECIPE = headmodel.DATA / 'headspace.npz'
FROM_GAME = ('head_mean', 'comps')                 # headmodel.npz arrays made of sculpts
SHAPE_FROM_GAME = ('face0', 'face')                # headshape.npz ones (the same heads' face points)
WORKERS = 4
MAX_ERROR_MM = 0.02


def aligned(romfs, names, base, say=lambda note: None) -> np.ndarray:
    """(n, V, 3) feet: the named sculpts on the base head, in order. KeyError-free: a missing head is a plain
    FileNotFoundError."""
    w = fit_weights(base)

    def one(name):
        return headmodel.align_head(headmodel.read_sculpt(romfs, name), base.pos, w)
    out = np.empty((len(names), headmodel.N_VERTS, 3))
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, head in enumerate(pool.map(one, names)):
            out[i] = head
            if i % 50 == 0:
                say(f'Reading player heads: {i} of {len(names)}')
    return out


def recipe(heads, comps, w) -> np.ndarray:
    """(K, n) how much of each head (minus the average) makes each component. The components are principal ones of
    these heads, so a component is the heads weighted by their own coefficients on it over the summed squares."""
    d = heads - heads.mean(0)
    sw = np.sqrt(w)[None, :, None]
    c = (d * sw).reshape(len(d), -1) @ (comps * sw).reshape(len(comps), -1).T       # (n, K)
    return (c / (c ** 2).sum(0)).T


def cook(heads, mix) -> tuple:
    """(head_mean, comps) from the heads and recipe()."""
    mean = heads.mean(0)
    return mean, np.tensordot(mix, heads - mean, axes=1)


def face_points(head, corr, mean, comps) -> tuple:
    """headshape's (face0, face): the face points (headshape.POINTS, x and y) of the average head and their motion."""
    ids = list(headshape.POINTS)
    tri = head.tris[corr.tri[ids]]
    face0, face = np.zeros((468, 2)), np.zeros((len(comps), 468, 2))
    face0[ids] = np.einsum('nk,nkd->nd', corr.bary[ids], mean[tri])[:, :2]
    face[:, ids] = np.einsum('nk,cnkd->cnd', corr.bary[ids], comps[:, tri])[..., :2]
    return face0, face


def pack(romfs, names, out=RECIPE, model=None, shape=None) -> float:
    """Write the recipe file for the head model and table in use; returns its worst error in mm (ValueError over
    MAX_ERROR_MM: `names` are not the heads the model's shape space was made from)."""
    model = Path(model or headmodel.HEADMODEL)
    shape = Path(shape or headshape.HEADSHAPE)
    base = load_head(romfs)
    heads = aligned(romfs, names, base)
    with np.load(model) as z:
        m = {k: z[k] for k in z.files}
    with np.load(shape) as z:
        s = {k: z[k] for k in z.files}
    w = headmodel.pca_weights(fit_weights(base), headmodel.N_VERTS)
    mix = recipe(heads, m['comps'].astype(float), w)
    mean, comps = cook(heads, mix)
    size = np.sqrt(np.diag(s['cov']))[:, None, None]
    err = 304.8 * max(np.abs(mean - m['head_mean']).max(), np.abs((comps - m['comps']) * size).max())
    if err > MAX_ERROR_MM:
        raise ValueError(f'the recipe misses the head model by {err:.3f} mm: these are not its heads')
    np.savez_compressed(out, names=np.array(names), mix=mix.astype(np.float64),
                        **{f'model_{k}': v for k, v in m.items() if k not in FROM_GAME},
                        **{f'shape_{k}': v for k, v in s.items() if k not in SHAPE_FROM_GAME})
    return float(err)


def unpack(romfs, say=lambda note: None, recipe_file=None, model=None, shape=None):
    """Write headmodel.npz and headshape.npz from the recipe and the player's own game files."""
    from .correspond import load as load_corr
    with np.load(Path(recipe_file or RECIPE)) as z:
        r = {k: z[k] for k in z.files}
    base = load_head(romfs)
    heads = aligned(romfs, [str(n) for n in r['names']], base, say)
    say('Working out how heads differ')
    mean, comps = cook(heads, r['mix'])
    made = {k[len('model_'):]: v for k, v in r.items() if k.startswith('model_')}
    table = {k[len('shape_'):]: v for k, v in r.items() if k.startswith('shape_')}
    comps = comps.astype(np.float32)
    table['face0'], table['face'] = face_points(base, load_corr(), mean, comps.astype(float))
    np.savez_compressed(Path(model or headmodel.HEADMODEL), **made, head_mean=mean, comps=comps)
    new = headmodel.load_headmodel(Path(model or headmodel.HEADMODEL))
    table['model'] = np.array(headshape.model_id(new))          # the last bits differ from ours: the table is theirs too
    np.savez_compressed(Path(shape or headshape.HEADSHAPE), **table)
