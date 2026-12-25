"""The player's own copy of the game: where it is, its careers, and whether it is running."""
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

NEEDED = ('AND/CREATEPLAYER/CREATEPLAYERHEAD_2017.MOD', 'AND/CHARACTERS/HEADS/BASE_HEAD/BASE_HEAD.MOD')
EXE = 'mlb.exe'


_names = {}                 # (career folder, save time) -> the player's name


class GameError(Exception):
    """One plain sentence for the player."""


def find_romfs(folder) -> Path:
    """The game's romfs folder from any folder a player may point at: the game folder, its `game` folder, or romfs."""
    folder = Path(folder)

    def here(p):
        return next((r for r in (p, p / 'romfs', p / 'game' / 'romfs') if all((r / n).is_file() for n in NEEDED)), None)
    for p in (folder, folder.parent):
        if here(p):
            return here(p)
    try:                                            # Fastball keeps the game one folder down (Fastball\\MLBTS)
        inside = sorted(p for p in folder.iterdir() if p.is_dir())
    except OSError:
        inside = []
    for p in inside[:200]:
        if here(p):
            return here(p)
    raise GameError("That folder doesn't hold the game's files. Pick the folder MLB The Show 26 is installed in.")


def guess_game() -> Path | None:
    """The game folder when it is in a usual place."""
    named = os.environ.get('MLB_ROMFS')
    usual = [Path(f'{d}:\\') / p for d in 'CDEF' for p in (r'Games\MLB The Show 26', r'Games\Fastball', 'Fastball',
                                                         'MLB The Show 26')]
    for p in filter(None, (named, *usual)):
        try:
            find_romfs(p)
            return Path(p)
        except (GameError, OSError):
            pass
    return None


def profile_of(folder) -> Path | None:
    """The save profile beside the game (<game folder>\\profile), when it is there."""
    try:
        romfs = find_romfs(folder)
    except GameError:
        return None
    for p in (romfs.parent.parent / 'profile', romfs.parent / 'profile'):
        if (p / 'save').is_dir():
            return p
    return None


def careers(profile) -> list:
    """[{id, name, saved, path}] of the Road to the Show careers of a profile, the last one saved first."""
    from facescan import savefile
    out = []
    for d in savefile.career_dirs(Path(profile)) if profile else []:
        stamp = (d / savefile.SAVE).stat().st_mtime_ns
        if (d, stamp) not in _names:
            try:
                _names[d, stamp] = savefile.player_name(savefile.load(d))
            except savefile.SaveError:
                _names[d, stamp] = ''
        when = datetime.fromtimestamp(stamp / 1e9)
        out.append({'id': d.name, 'path': str(d), 'name': _names[d, stamp] or 'Career',
                    'saved': when.strftime('%b %d %Y, %I:%M %p').replace(' 0', ' ')})
    return out


def running() -> bool:
    """True when a copy of the game runs (its saves must not be written then), and when Windows will not say."""
    try:
        out = subprocess.run(['tasklist', '/FI', f'IMAGENAME eq {EXE}', '/NH'], capture_output=True, text=True,
                             timeout=20, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        return True
    return out.returncode != 0 or EXE in out.stdout.lower()


class Config:
    """The tool's few remembered choices (config.json in its own folder)."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            self.data = {}

    def get(self, name):
        return self.data.get(name)

    def set(self, name, value):
        self.data[name] = value
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, indent=1), encoding='utf-8')
        os.replace(tmp, self.path)
