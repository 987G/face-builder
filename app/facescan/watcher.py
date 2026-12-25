"""python -E -s -u -m facescan watch [--profile P] [--faces D] [--built D] [--romfs D] [--body male|female]

Face Scan's background process. The Mod Manager starts it before the game (mod.json "server", with the game's launch
environment) and stops it when the game exits. It watches the faces folder (store.ScanStore) and keeps two files in
<profile>\\facescan\\ for the game's Face Scan page (the port's facevals module, switched on by MLB_FACEVALUES):
- editor_values.txt: the face-editor values of the newest picture that matched (the one that arrived last, see
  store), as match wrote them but with that picture's arrival time as 'arrived', so a picture dropped or saved again
  is offered again. Written through editor_values.txt.tmp and os.replace, and only when its text changes: a restart
  with nothing new leaves it alone. A bad picture changes nothing.
- editor_values.pending: the name of the picture being matched, there only while its match runs and touched every
  PENDING_REFRESH seconds (the page says "still working" while it is under 30 s old). One left by a watcher that was
  stopped mid-match is removed at start.
Each picture is matched in its own low-priority `python -E -s -m facescan match` process (store.process_matcher).
One log line per picture: 'face scan: <name>: ready' when its values are offered, else 'face scan: <name>: <why>'.

The first line, 'face scan: watching <faces dir>' (the manager waits up to 20 s for it), is printed before numpy or
MediaPipe are imported. --profile defaults to MLB_PROFILE (the manager sets it to the profile Play uses), --body to
FACESCAN_BODY, then male; --faces to <mod>\\faces; --built to <mod>\\built\\match (as `match`); without --romfs the
match process finds the game itself (MLB_ROMFS, then the usual install).
"""
import argparse
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

READY = 'face scan: watching'
VALUES, PENDING = 'editor_values.txt', 'editor_values.pending'
PENDING_REFRESH = 5.0       # seconds between touches of .pending while a match runs (the game ignores one over 30 s)
BODIES = ('male', 'female')
MOD_DIR = Path(__file__).resolve().parents[1]


class Unusable(Exception):
    """The watcher cannot start; the message is one plain line."""


class Watcher:
    """The faces folder -> <profile>\\facescan\\ (see the module notes). The store, and numpy with the matcher's
    module, are imported here: build a Watcher after the ready line."""

    def __init__(self, profile, faces, built, romfs=None, body='male', log=print, build_fn=None, poll=None):
        from . import store
        self.out = Path(profile) / 'facescan'
        self.values, self.pending = self.out / VALUES, self.out / PENDING
        self.log = log
        self._offered = None        # (picture name, arrival, values file) offered last
        self._said = set()          # problems logged once
        self.out.mkdir(parents=True, exist_ok=True)
        _remove(self.pending)       # a stale one: no match runs before this watcher starts one
        fn = build_fn or store.process_matcher(romfs, built, body)
        kw = {} if poll is None else {'poll': poll}
        self.store = store.ScanStore(faces, built, log, self._marked(fn), on_newest=self.offer, **kw)

    def run(self):
        """Watch until the process is ended."""
        self.store.run()

    # ---- editor_values.pending ---------------------------------------------------------------------------------------

    def _marked(self, fn):
        """fn with .pending there (and kept fresh) while it runs."""
        def run(picture: Path):
            stop = threading.Event()
            self._mark(picture.name)
            fresh = threading.Thread(target=self._keep_fresh, args=(picture.name, stop), daemon=True,
                                     name='facescan-pending')
            fresh.start()
            try:
                return fn(picture)
            finally:
                stop.set()
                fresh.join()
                _remove(self.pending)
        return run

    def _keep_fresh(self, name: str, stop: threading.Event):
        while not stop.wait(PENDING_REFRESH):
            self._mark(name)

    def _mark(self, name: str):
        try:
            self.pending.write_text(name + '\n', encoding='utf-8')
        except OSError as e:
            self._once(('pending', str(e)), f'face scan: cannot write {self.pending}: {e}')

    # ---- editor_values.txt -------------------------------------------------------------------------------------------

    def offer(self, pic, matched):
        """Offer `matched` (the newest picture that matched, `pic`) to the game: its values with pic's arrival time,
        written when the file holds anything else."""
        from .appearance import parse_values_text, values_text
        what = (pic.path.name, pic.arrived_ns, str(matched.values_path))
        if what == self._offered:
            return
        name = pic.path.name
        try:
            patch = parse_values_text(matched.values_path.read_bytes().decode('ascii'))
            data = values_text(replace(patch, arrived_ns=pic.arrived_ns)).encode('ascii')
        except (OSError, ValueError) as e:              # (UnicodeDecodeError is a ValueError)
            self._once(what, f'face scan: {name}: its values cannot be read: {e}')
            return
        try:
            same = self.values.read_bytes() == data
        except OSError:
            same = False
        if not same:
            tmp = self.values.with_name(VALUES + '.tmp')
            try:
                tmp.write_bytes(data)
                os.replace(tmp, self.values)
            except OSError as e:
                _remove(tmp)
                self._once(what, f'face scan: {name}: cannot write {self.values}: {e}')
                return
        self._offered = what
        self.log(f'face scan: {name}: ready')

    def _once(self, key, line: str):
        if key not in self._said:
            self._said.add(key)
            self.log(line)


def _remove(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


# ---- the command line --------------------------------------------------------------------------------------------------

def parser(add_help=True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -E -s -u -m facescan watch', add_help=add_help,
                                 description="Watch the faces folder and keep the game's face values file up to date.")
    ap.add_argument('--profile', help='the game profile the values go to (default: MLB_PROFILE)')
    ap.add_argument('--faces', help='the picture folder (default: <mod>\\faces)')
    ap.add_argument('--built', help='the matched pictures folder (default: <mod>\\built\\match)')
    ap.add_argument('--romfs', help="the game's romfs folder (default: the match process's own: MLB_ROMFS, then the "
                                    'usual install)')
    ap.add_argument('--body', choices=BODIES, help='which body the head is for (default: FACESCAN_BODY, then male)')
    return ap


def options(a, environ) -> tuple[Path, Path, Path, Path | None, str]:
    """(profile, faces, built, romfs, body) from the arguments and the environment; Unusable when there is no profile
    or FACESCAN_BODY names no body."""
    profile = (a.profile or environ.get('MLB_PROFILE') or '').strip()
    if not profile:
        raise Unusable('face scan: no profile to write the face values to (set MLB_PROFILE or pass --profile)')
    body = a.body or (environ.get('FACESCAN_BODY') or '').strip() or 'male'
    if body not in BODIES:
        raise Unusable(f'face scan: FACESCAN_BODY must be male or female, not {body!r}')
    return (Path(profile), Path(a.faces) if a.faces else MOD_DIR / 'faces',
            Path(a.built) if a.built else MOD_DIR / 'built' / 'match', Path(a.romfs) if a.romfs else None, body)


def _say(line: str):
    print(line, flush=True)


def main(argv=None) -> int:
    """The watcher process: prints the ready line, then watches until it is ended. 1 when it cannot start."""
    try:   # a picture name the console's code page cannot show must not stop the watcher
        sys.stdout.reconfigure(errors='backslashreplace')
    except (AttributeError, ValueError):
        pass
    a = parser().parse_args(argv)
    try:
        profile, faces, built, romfs, body = options(a, os.environ)
    except Unusable as e:
        _say(str(e))
        return 1
    _say(f'{READY} {faces}')
    try:
        w = Watcher(profile, faces, built, romfs, body, log=_say)
    except OSError as e:
        _say(f'face scan: cannot watch {faces} for {profile}: {e}')
        return 1
    try:
        w.run()
    except KeyboardInterrupt:
        pass
    return 0
