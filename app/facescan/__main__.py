"""python -E -s -m facescan match <picture> [<picture> ...] [--romfs <dir>] [--out <dir>] [--body male|female]
                                [--again] [--no-preset] [--shape predictor|landmarks|lookalike]
                                [--identity arcface+sface|sface] [--exclude-self]
Turns a picture into the game's own face-editor values (head shape, shape sliders, skin tone, eye colour), written to
<out>\\<key>\\values.txt beside preview.png and meta.json, and prints the key. More pictures of the same person may
follow the first: the hair then comes from the best one without a cap (facescan\\match.py). Otherwise one line
'face scan: <name>: <why>' on stderr and the exit code:
  2  the picture is bad in itself (no face, too small, not a picture); the watcher remembers it;
  3  the picture is gone (renamed, moved or deleted before it was read);
  1  anything else, such as a missing model, table or game file (fix the setup; nothing is remembered).
--romfs defaults to MLB_ROMFS, then the game's usual install.
--out defaults to <mod dir>\\built\\match (not built\\ itself: v1's scans used the same key). A picture
already matched by the same matcher (code and tables) and body is not matched again unless --again is given.
--no-preset shapes the head with the sliders alone, without a head-shape preset, into <out>\\<key>-nopreset, and
prints that folder name. --shape picks how the head shape is found: 'predictor' (default) predicts a whole head from
the face (needs facescan\\data\\headmodel.npz, made by tools\\train_headmodel.py, and the face recognition models it
reads) and matches the editor to it; 'landmarks' matches the face points directly, into <out>\\<key>-landmarks;
'lookalike' uses the editor fit of the real player in the game who looks most like the picture (needs
facescan\\data\\lookalike_gallery.npz, made by tools\\make_lookalike_gallery.py), into <out>\\<key>-lookalike.
--identity sface (with lookalike) finds the player with the SFace face recognition model alone, into
<out>\\<key>-lookalike-sface (without the ArcFace model the default does that anyway, and says so).
--exclude-self (with lookalike, for tests) leaves out the player whose own headshot the picture is.

python -E -s -m facescan save show <CARR dir>
python -E -s -m facescan save apply <CARR dir> <values.txt> --backup <dir>
'show' prints the RTTS ballplayer's appearance row of a career save, one 'name value' per line. 'apply' writes a
values file onto that row (keeping a copy of the career folder under --backup first) and prints the copy's path.
The game using that profile must be closed. On failure: one line 'face scan: save: <why>' on stderr, exit code 1.

python -E -s -u -m facescan watch [--profile P] [--faces D] [--built D] [--romfs D] [--body male|female]
Face Scan's background process, started by the Mod Manager: keeps <profile>\\facescan\\editor_values.txt holding the
values of the newest picture in the faces folder that matched (facescan\\watcher.py).
"""
import argparse
import os
import sys
from pathlib import Path

from . import watcher
from .errors import EXIT_BAD, EXIT_GONE, missing_file_reason

MOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ROMFS = Path(r'C:\Games\MLB The Show 26\game\romfs')


def resolve_romfs(environ, given=None) -> Path:
    """The game's romfs folder: `given`, else MLB_ROMFS, else DEFAULT_ROMFS when it exists. Exits with a message when
    the folder named is not there, or none is named and the default is missing."""
    name = str(given if given is not None else (environ.get('MLB_ROMFS') or '')).strip()
    if name:
        if not Path(name).is_dir():
            raise SystemExit(f"face scan: MLB_ROMFS must be the game's romfs folder, not {name!r}")
        return Path(name)
    if DEFAULT_ROMFS.is_dir():
        return DEFAULT_ROMFS
    raise SystemExit(f"face scan: set MLB_ROMFS to the game's romfs folder ({DEFAULT_ROMFS} is not there)")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['watch']:                   # its own parser, and nothing heavy imported before its first line
        return watcher.main(argv[1:])
    ap = argparse.ArgumentParser(prog='python -m facescan', description='Face Scan mod tools')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('watch', help="keep the game's face values file up to date from the faces folder (the Mod Manager "
                                 'starts it)', parents=[watcher.parser(add_help=False)])
    m = sub.add_parser('match', help="turn a picture into face-editor values; prints its key")
    m.add_argument('picture', type=Path, nargs='+', help='the picture, then any more of the same person')
    m.add_argument('--romfs', help="the game's romfs folder (default: MLB_ROMFS, then the usual install)")
    m.add_argument('--out', type=Path, default=MOD_DIR / 'built' / 'match',
                   help='matched pictures folder (default: <mod>\\built\\match)')
    m.add_argument('--body', choices=('male', 'female'), default='male', help='which body the head is for')
    m.add_argument('--again', action='store_true', help='match the picture again even if it was matched before')
    m.add_argument('--no-preset', action='store_true',
                   help='shape the head with the sliders alone, without a head-shape preset')
    m.add_argument('--shape', choices=('predictor', 'landmarks', 'lookalike'), default='predictor',
                   help='predictor: guess the whole head from the face, then match it; landmarks: match the face '
                        'points; lookalike: use the head of the player in the game who looks most like the face')
    m.add_argument('--identity', choices=('arcface+sface', 'sface'), default='arcface+sface',
                   help='with --shape lookalike: the face recognition that finds the player (sface: SFace alone)')
    m.add_argument('--exclude-self', action='store_true',
                   help='with --shape lookalike: leave out the player whose own headshot the picture is (for tests)')
    s = sub.add_parser('save', help="read or write the RTTS ballplayer's appearance in a career save")
    ssub = s.add_subparsers(dest='save_cmd', required=True)
    show = ssub.add_parser('show', help='print the appearance row, one field per line')
    show.add_argument('carr', type=Path)
    apply = ssub.add_parser('apply', help='write a values file onto the appearance row; prints the backup folder')
    apply.add_argument('carr', type=Path)
    apply.add_argument('values', type=Path)
    apply.add_argument('--backup', type=Path, required=True, help='folder that receives a copy of the career folder')
    a = ap.parse_args(argv)
    if a.cmd == 'save':
        return _save(a)
    return _match(a)


def _match(a) -> int:
    from . import match
    from .errors import BadPicture
    name = a.picture[0].name
    for pic in a.picture:
        if not pic.is_file():
            print(f'face scan: {pic.name}: the picture is gone', file=sys.stderr)
            return EXIT_GONE
    romfs = resolve_romfs(os.environ, a.romfs)
    try:
        done = match.match(a.picture[0] if len(a.picture) == 1 else list(a.picture), romfs, a.out, body=a.body,
                           again=a.again, allow_preset=not a.no_preset,
                           shape=a.shape, exclude_self=a.exclude_self,
                           identity=a.identity)
    except BadPicture as e:
        print(f'face scan: {name}: {e}', file=sys.stderr)
        return EXIT_BAD
    except FileNotFoundError as e:
        gone = [pic for pic in a.picture if not pic.is_file()]
        if gone:                                    # renamed, moved or deleted before the match read it
            print(f'face scan: {gone[0].name}: the picture is gone', file=sys.stderr)
            return EXIT_GONE
        print(f'face scan: {name}: {missing_file_reason(e)}', file=sys.stderr)
        return 1                                    # the mod's or the game's file: not the picture's fault
    except OSError as e:                            # e.g. the out folder already holds a v1 scan of this picture
        print(f'face scan: {name}: {e}', file=sys.stderr)
        return 1
    print(done.key)
    return 0


def _save(a) -> int:
    from . import savefile
    try:
        if a.save_cmd == 'show':
            print('\n'.join(savefile.show_lines(savefile.load(a.carr).appearance())))
        else:
            print(savefile.apply_values(a.carr, a.values, a.backup))
    except (savefile.SaveError, ValueError, OSError) as e:
        print(f'face scan: save: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
