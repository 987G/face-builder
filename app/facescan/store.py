"""The faces folder and its matches (DESIGN2.md 6.1: the watcher).

The picture offered to the game is the newest one in faces\\ that is not a bad file and has matched. Newest means the
one that arrived last: the later of its modification and creation times (Windows keeps a copied file's old
modification time but gives the copy a new creation time), and a picture first seen while the watcher runs counts as
newer than every picture already there at its start (a file moved in on the same drive keeps both old times). Only
what is offered is matched: the newest picture first, and an older one only when every newer one is bad.

Each picture is matched in its own `python -E -s -m facescan match` process at below normal priority (no window),
which writes built\\match\\<key>\\values.txt (key from the picture's bytes, match.picture_key) and answers at once for
a picture it matched before with the same matcher. A picture is matched once per run (renaming it, or saving the
same bytes again, matches nothing); a picture that is bad in itself (no face, too small, not a picture) is remembered
by key in built\\match\\.bad.json, so it is not matched again on every start. Matched folders are never deleted here.

on_newest(Picture, Matched) is called after every look at the folder with the newest picture that matched (the
watcher writes the values file from it), never while the newest picture is still waiting or matching.

Threads: the look at the folder runs in one thread (run() or start()); newest() and the tables may be read from
others, so every write and check-and-log goes through self._lock (self._match_lock keeps matches one at a time).
"""
import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .errors import EXIT_BAD, EXIT_GONE, BadPicture, missing_file_reason
from .match import Matched, picture_key, read_matched

PICTURE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.heic', '.heif')
IGNORED = ('desktop.ini', 'thumbs.db')    # Windows' own files: never a picture, never logged
POLL = 2.0                  # seconds between looks at faces\ when nothing is matching
MATCH_TIMEOUT = 600         # seconds before a match process is given up (killed)
MATCH_THREADS = 1           # threads per thread pool in a match process: it runs while the user plays (Task 10 saw
                            # up to 99 threads and 249 slow frames in the minute it matched); wall time may grow
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
               'FACESCAN_THREADS')     # the last one: the mod's own networks (identity.thread_cap, OpenCV)
MOD_DIR = Path(__file__).resolve().parents[1]
BAD_FILE = '.bad.json'      # in the matches folder: {key: {"picture": name, "reason": why}} for bad pictures


class MatchFailed(Exception):
    """A match that gave no values; the message is one plain line for the log. bad: the picture itself is at fault
    (remembered across starts); otherwise the match broke (tried again on the next start)."""

    def __init__(self, message, bad=False):
        super().__init__(message)
        self.bad = bad


@dataclass(frozen=True)
class Picture:
    path: Path
    size: int
    mtime_ns: int
    arrived_ns: int = 0     # the later of the modification and creation times

    @property
    def key(self):
        return (self.path.name.lower(), self.size, self.mtime_ns)


class Offer(NamedTuple):
    picture: Picture
    matched: Matched


def _arrived_ns(st) -> int:
    """When a file arrived: the later of its modification and creation times (st_birthtime where Python has it; on
    Windows st_ctime is the creation time on older Pythons)."""
    born = getattr(st, 'st_birthtime_ns', None)
    if born is None and os.name == 'nt':
        born = st.st_ctime_ns
    return max(st.st_mtime_ns, born or 0)


def match_command(picture: Path, romfs: Path | None, built: Path, body: str) -> tuple[list[str], int]:
    """The match process's command line and creation flags (below normal priority, no window, on Windows). Without
    romfs the process finds the game itself (MLB_ROMFS, then the usual install)."""
    cmd = [sys.executable, '-E', '-s', '-m', 'facescan', 'match', str(picture), '--out', str(built), '--body', body]
    if romfs is not None:
        cmd += ['--romfs', str(romfs)]
    flags = 0
    if os.name == 'nt':
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    return cmd, flags


def match_env(environ=None) -> dict:
    """The match process's environment: the watcher's (the game's paths and switches), with every thread pool capped
    at MATCH_THREADS (THREAD_VARS)."""
    env = dict(os.environ if environ is None else environ)
    env.update({var: str(MATCH_THREADS) for var in THREAD_VARS})
    return env


def process_matcher(romfs: Path | None, built: Path, body: str = 'male'):
    """build_fn running each match in its own low-priority process with capped thread pools; returns the picture's
    Matched."""
    built = Path(built)

    def run(picture: Path) -> Matched:
        cmd, flags = match_command(picture, romfs, built, body)
        try:   # text in the console's code page, as the process writes it
            r = subprocess.run(cmd, cwd=MOD_DIR, env=match_env(), capture_output=True, text=True, errors='replace',
                               timeout=MATCH_TIMEOUT, creationflags=flags, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise MatchFailed(f'the match took over {MATCH_TIMEOUT} s and was stopped') from None
        if r.returncode == EXIT_GONE:
            raise FileNotFoundError(f'{picture.name} is gone')     # renamed, moved or deleted: not a bad picture
        out = r.stdout.strip().splitlines()
        if r.returncode == 0 and out:
            done = read_matched(built, out[-1].strip())
            if done:
                return done
        err = [ln.strip() for ln in r.stderr.splitlines() if ln.strip()]
        ours = [ln for ln in err if ln.startswith('face scan: ')]
        if ours:
            prefix = f'face scan: {picture.name}: '
            raise MatchFailed(ours[-1][len(prefix):] if ours[-1].startswith(prefix) else ours[-1][len('face scan: '):],
                              bad=r.returncode == EXIT_BAD)
        raise MatchFailed(f'the match stopped with exit code {r.returncode}' + (f': {err[-1]}' if err else ''))
    return run


class ScanStore:
    def __init__(self, faces: Path, built: Path, log, build_fn, on_newest=None, poll=POLL):
        """faces: the picture folder (created if missing); built: the matches folder (its .bad.json); log(line);
        build_fn(picture path) -> Matched, raising MatchFailed / BadPicture for a bad picture (process_matcher);
        on_newest(Picture, Matched): see the module notes."""
        self.faces, self.built = Path(faces), Path(built)
        self.log, self.build_fn, self.on_newest, self.poll = log, build_fn, on_newest, poll
        self.faces.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()   # guards the tables below
        self._ids = {}              # Picture.key -> key of its bytes (match.picture_key)
        self._matched = {}          # key of the bytes -> Matched (this run)
        self._failed = {}           # Picture.key -> reason (logged once; a changed file is tried again)
        self._skipped = set()       # keys of files that are not pictures (logged once)
        self._seen = {}             # Picture.key -> the number of the look at faces\\ that first saw it (0: at start)
        self._looks = 0
        self._runs = 0              # match processes started (build_fn calls)
        self._bad = self._load_bad()    # key -> {"picture", "reason"}: pictures bad in themselves, kept across starts
        self._cond = threading.Condition()
        self._match_lock = threading.Lock()
        self._stop = False
        self._thread = None

    # ---- the bad-picture memory -------------------------------------------------------------------------------------

    def _load_bad(self) -> dict:
        try:
            data = json.loads((self.built / BAD_FILE).read_text(encoding='utf-8'))
            return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_bad(self):
        """Write .bad.json (caller holds self._lock)."""
        try:
            self.built.mkdir(parents=True, exist_ok=True)
            tmp = self.built / (BAD_FILE + '.tmp')
            tmp.write_text(json.dumps(self._bad, indent=1, sort_keys=True) + '\n', encoding='utf-8')
            os.replace(tmp, self.built / BAD_FILE)
        except OSError as e:
            self.log(f'face scan: cannot write {self.built / BAD_FILE}: {e}')

    # ---- the folder --------------------------------------------------------------------------------------------------

    def pictures(self) -> list[Picture]:
        """Picture files in faces\\, newest first: first seen in a later look at the folder, then the later arrival
        time. Other files are logged once and left alone."""
        found = []
        try:
            entries = list(os.scandir(self.faces))
        except OSError as e:
            self.log(f'face scan: cannot read {self.faces}: {e}')
            return []
        for e in entries:
            try:
                if not e.is_file() or e.name.startswith('.') or e.name.lower() in IGNORED:
                    continue
                st = e.stat()
            except OSError:
                continue
            p = Picture(Path(e.path), st.st_size, st.st_mtime_ns, _arrived_ns(st))
            if Path(e.name).suffix.lower() not in PICTURE_SUFFIXES:
                with self._lock:
                    first = p.key not in self._skipped
                    self._skipped.add(p.key)
                if first:
                    self.log(f'face scan: {e.name}: not a picture (use a PNG or JPG)')
                continue
            found.append(p)
        with self._lock:
            look = self._looks
            self._looks += 1
            seen = [self._seen.setdefault(p.key, look) for p in found]
        order = sorted(zip(seen, found), key=lambda sp: (sp[0], sp[1].arrived_ns, sp[1].path.name), reverse=True)
        return [p for _, p in order]

    def uuid_of(self, pic: Picture) -> str | None:
        """The key of the picture's bytes (hashed once per name, size and time); None when it cannot be read."""
        uid = self._ids.get(pic.key)
        if uid is None:
            try:
                uid = picture_key(pic.path.read_bytes())
            except OSError:
                return None
            with self._lock:
                self._ids[pic.key] = uid
        return uid

    def matched_of(self, pic: Picture) -> Matched | None:
        """The picture's match in this run, if it has one."""
        uid = self.uuid_of(pic)
        return self._matched.get(uid) if uid else None

    def failed(self, pic: Picture) -> bool:
        """True for a picture known to be bad: failed this run, or remembered in .bad.json (logged once per run)."""
        if pic.key in self._failed:
            return True
        uid = self._ids.get(pic.key) or (self.uuid_of(pic) if pic.size else None)
        bad = self._bad.get(uid) if uid else None
        if bad is None:
            return False
        with self._lock:
            first = pic.key not in self._failed
            self._failed[pic.key] = bad.get('reason', '')
        if first:
            self.log(f"face scan: {pic.path.name}: {bad.get('reason', 'bad picture')} (found bad before; "
                     'change the picture to try again)')
        return True

    # ---- matching ----------------------------------------------------------------------------------------------------

    def _fail(self, pic: Picture, reason: str, bad=False):
        """Record a failed picture (logged once); bad: the picture itself is at fault, remembered across starts."""
        with self._lock:
            self._failed[pic.key] = reason
            uid = self._ids.get(pic.key)
            if bad and uid:
                self._bad[uid] = {'picture': pic.path.name, 'reason': reason}
                self._save_bad()
        self.log(f'face scan: {pic.path.name}: {reason}')

    def match_one(self, pic: Picture) -> Matched | None:
        """Match one picture (one at a time); its Matched, or None for a bad, gone or unreadable picture."""
        with self._match_lock:
            if self.failed(pic):
                return None
            if pic.size == 0:
                self._fail(pic, 'the file is empty')
                return None
            uid = self.uuid_of(pic)
            if uid is None:                         # cannot be read yet (still being copied, locked): next look
                return None
            done = self._matched.get(uid)
            if done:
                return done
            with self._lock:
                self._runs += 1
            try:
                done = self.build_fn(pic.path)
            except MatchFailed as e:
                self._fail(pic, str(e), bad=e.bad)
                return None
            except BadPicture as e:
                self._fail(pic, str(e), bad=True)
                return None
            except FileNotFoundError as e:
                if pic.path.is_file():              # the model, a table or a game file: setup, not the picture
                    self._fail(pic, missing_file_reason(e))     # (tried again on the next start)
                return None                         # the picture is gone: nothing to report
            except Exception as e:                  # never let one picture stop the watcher
                self._fail(pic, f'match error: {type(e).__name__}: {e}')
                return None
            with self._lock:
                self._matched[uid] = done
            return done

    def _waiting(self) -> Picture | None:
        """The newest picture that is not bad, when it has no match yet."""
        for p in self.pictures():
            if not self.failed(p):
                return None if self.matched_of(p) else p
        return None

    def newest(self) -> Offer | None:
        """The newest picture that is not bad, with its match; None while it waits or matches, and when the folder
        holds no usable picture."""
        for p in self.pictures():
            if not self.failed(p):
                m = self.matched_of(p)
                return Offer(p, m) if m else None
        return None

    def step(self) -> bool:
        """One look at faces\\: match the newest picture that needs it, then give on_newest the newest picture that
        matched. True when a match process ran (look again at once)."""
        runs = self._runs
        target = self._waiting()
        if target is not None:
            self.match_one(target)
        offer = self.newest()
        if offer is not None and self.on_newest is not None:
            self.on_newest(*offer)
        return self._runs != runs

    # ---- the watcher -------------------------------------------------------------------------------------------------

    def run(self):
        """Look at faces\\ in this thread until stop(): every `poll` seconds, at once again after a match."""
        _lower_thread_priority()
        while True:
            with self._cond:
                if self._stop:
                    return
            try:
                busy = self.step()
            except Exception as e:                      # keep watching whatever happens
                self.log(f'face scan: watcher error: {type(e).__name__}: {e}')
                busy = False
            with self._cond:
                if not busy and not self._stop:
                    self._cond.wait(self.poll)

    def start(self):
        """run() in a daemon thread."""
        if self.running():
            return
        self._stop = False
        self._thread = threading.Thread(target=self.run, daemon=True, name='facescan-watch')
        self._thread.start()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, timeout=None):
        """Stop the thread after the match in progress (tests; the watcher process is simply ended)."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)


def _lower_thread_priority():
    """The looking thread itself at below normal priority on Windows (the match processes are below normal too)."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority(ctypes.c_void_p(k32.GetCurrentThread()), -1)    # THREAD_PRIORITY_BELOW_NORMAL
    except Exception:
        pass
