"""The player's own copy of the game: where it is, its careers, and whether it is running."""
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

NEEDED = ('AND/CREATEPLAYER/CREATEPLAYERHEAD_2017.MOD', 'AND/CHARACTERS/HEADS/BASE_HEAD/BASE_HEAD.MOD')
EXE = 'mlb.exe'


class GameError(Exception):
    """One plain sentence for the player."""


def find_romfs(folder) -> Path:
    """The game's romfs folder from any folder a player may point at: the game folder, its `game` folder, or romfs."""
    folder = Path(folder)
    for p in (folder, folder / 'romfs', folder / 'game' / 'romfs', folder.parent / 'game' / 'romfs'):
        if all((p / n).is_file() for n in NEEDED):
            return p
    raise GameError("That folder doesn't hold the game's files. Pick the folder MLB The Show 26 is installed in.")


def guess_game() -> Path | None:
    """The game folder when it is in a usual place."""
    named = os.environ.get('MLB_ROMFS')
    for p in filter(None, (named, r'C:\Games\MLB The Show 26', r'D:\Games\MLB The Show 26', Path.cwd())):
        try:
            find_romfs(p)
            return Path(p)
        except (GameError, OSError):
            pass
    return None


def profile_of(folder) -> Path | None:
    """The save profile beside the game (<game folder>\\profile), when it is there."""
    folder = Path(folder)
    for p in (folder / 'profile', folder.parent / 'profile', folder.parent.parent / 'profile'):
        if (p / 'save').is_dir():
            return p
    return None


def careers(profile) -> list:
    """[{id, saved, path}] of the Road to the Show careers of a profile, the last one saved first."""
    from facescan import savefile
    out = []
    for d in savefile.career_dirs(Path(profile)) if profile else []:
        when = datetime.fromtimestamp((d / savefile.SAVE).stat().st_mtime)
        out.append({'id': d.name, 'path': str(d), 'saved': when.strftime('%b %d %Y, %I:%M %p').replace(' 0', ' ')})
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
