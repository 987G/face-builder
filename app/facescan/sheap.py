"""Face picture -> SHeaP's neutral head shape code: 300 FLAME 2020 shape coefficients that SHeaP (Schoneveld et al.,
ICCV 2025; github.com/nlml/SHeaP, weights CC BY-NC 4.0, non-commercial) reads off one photo. It is the identity branch
the authors score on the NoW benchmark ('shape_from_facenet'), so it carries the person's head shape without the
expression. Used here only as features for our own head predictor: the FLAME mesh itself is never needed.

The crop follows SHeaP's own NoW script: the face box (here the face tracker's points, min to max) grown by ZOOM_OUT
(80 %: half of it on each side, clamped to the picture), cut out, scaled so its longer side is 512 px and padded black to
a square, then scaled to 224 x 224; RGB values 0..1, no other normalisation (the network has its own).
The weights (data\\sheap\\model_paper.pt, gitignored; GitHub release nlml/SHeaP v1.0.0) are a TorchScript trace, only
ever loaded with torch.jit.load onto the CPU; none of SHeaP's own Python is used."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
MODEL = DATA / 'sheap' / 'model_paper.pt'
DIM = 300                        # FLAME 2020 shape coefficients
OUTPUT = 'shape_from_facenet'    # the neutral identity shape code (SHeaP's NoW evaluation reads this one)
ZOOM_OUT = 0.8                   # face box growth (SHeaP now.py --zoom_out default)
PAD_SIZE = 512                   # SHeaP now.py resize_to_max_size
SIZE = 224                       # network input
THREADS = 6                      # torch CPU threads (batch jobs stay at about 6 threads in all); FACESCAN_THREADS,
                                 # when set (the watcher's match process: 2), wins (identity.thread_cap)

_models = {}


def check_model(path: Path = None) -> Path:
    """The weights' path; FileNotFoundError with one plain line when they or PyTorch are missing."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'SHeaP head shape model missing: {path} (model_paper.pt from the nlml/SHeaP '
                                f'GitHub release v1.0.0)')
    try:
        import torch  # noqa: F401
    except ImportError:
        raise FileNotFoundError('PyTorch is not installed (the SHeaP head shape model needs it)') from None
    return path


def _get_model(path: Path = None):
    path = check_model(path)
    key = str(path.resolve())
    if key not in _models:
        import warnings
        import torch
        from .identity import thread_cap
        torch.set_num_threads(thread_cap() or THREADS)
        with warnings.catch_warnings():     # torch's note that jit.load may break on Python 3.14 (it loads fine)
            warnings.filterwarnings('ignore', message='.*torch.jit.load', category=FutureWarning)
            model = torch.jit.load(str(path), map_location='cpu')
        model.eval()
        _models[key] = model
    return _models[key]


def face_box(points, wh) -> tuple:
    """(top, left, bottom, right) whole pixels: the tracker's face box grown as SHeaP's add_pct_to_bbox does."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[0] < 468 or p.shape[1] < 2:
        raise ValueError(f'expected (478, 3) face points, got {p.shape}')
    w, h = wh
    left, top = (int(v) for v in np.floor(p[:, :2].min(0)))
    right, bottom = (int(v) for v in np.ceil(p[:, :2].max(0)))
    bh, bw = bottom - top, right - left
    top = max(0, top - int(bh * ZOOM_OUT * 0.5))
    bottom = min(h, top + int(bh * (1 + ZOOM_OUT)))
    left = max(0, left - int(bw * ZOOM_OUT * 0.5))
    right = min(w, left + int(bw * (1 + ZOOM_OUT)))
    return top, left, bottom, right


def crop(rgb, points) -> np.ndarray:
    """(224, 224, 3) uint8 RGB: the network's input picture (see the module notes)."""
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(np.asarray(rgb, np.uint8)))
    top, left, bottom, right = face_box(points, im.size)
    im = im.crop((left, top, right, bottom))
    w, h = im.size
    nw, nh = (int(w * PAD_SIZE / h), PAD_SIZE) if h > w else (PAD_SIZE, int(h * PAD_SIZE / w))
    im = im.resize((nw, nh), Image.BICUBIC)
    square = Image.new('RGB', (PAD_SIZE, PAD_SIZE))
    square.paste(im, ((PAD_SIZE - nw) // 2, (PAD_SIZE - nh) // 2))
    return np.asarray(square.resize((SIZE, SIZE), Image.BICUBIC))


def shape_code(rgb, points, *, path: Path = None) -> np.ndarray:
    """(300,) float64 SHeaP's neutral head shape code of the face at `points` (MediaPipe pixels, (478, 3)) in `rgb`
    ((H, W, 3) uint8 RGB). FileNotFoundError (one line) when the weights or PyTorch are missing."""
    import torch
    model = _get_model(path)
    x = torch.from_numpy(crop(rgb, points).astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        out = model(x)[OUTPUT]
    code = out.detach().cpu().numpy().astype(np.float64).reshape(-1)
    if code.shape != (DIM,) or not np.isfinite(code).all():
        raise ValueError(f'SHeaP returned {code.shape} shape numbers')
    return code
