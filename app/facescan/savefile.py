"""Read and write the RTTS ballplayer's appearance row in a career save (game 1.0.20).

A career folder is <profile>\\save\\<user hash>\\CARR<16 hex>\\ with SAVE_000 (one zlib stream) and SAVEINFO, whose
bytes 0x88..0xA8 are the SHA-256 of SAVE_000 as stored (evidence\\editor\\APPLY.md, route B). Inside the inflated save,
tables are a 16-byte name, a u32 row count, then the rows. The live player table is the largest run of D_PLYR_ANIMS
tags; the live appearance array is the D_PLAYER_APP table whose count equals that run's length (3335); its rows are
0xF1-byte appearance records and the RTTS player is row 0xD06. The D_PLR_PROFILE copies elsewhere are stale.

Writing keeps a copy of the folder first and replaces each file through a .tmp file: SAVE_000 has hard links (the
port's save backups share them), so it is never written in place. The game using the profile must be closed.
"""
import hashlib
import os
import re
import shutil
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .appearance import RECORD_SIZE, Appearance, parse_values_text

RTTS_INDEX = 0xD06
LIVE_COUNT = 0xD07
SHA_AT = slice(0x88, 0xA8)

SAVE, INFO = 'SAVE_000', 'SAVEINFO'
ANIMS_TAG = b'D_PLYR_ANIMS\0'
APP_TAG = b'D_PLAYER_APP\0'
COUNT_AT, ROWS_AT = 16, 20            # after a table's tag: u32 row count, then the rows
STANCE_TAG = b'D_STANCE_DATA\0'
NAMES_AT = (0x46, 0x56)               # first and last name (16 bytes each) after a player's D_STANCE_DATA tag
RUN_GAP = 5000                        # D_PLYR_ANIMS tags further apart than this start a new run


class SaveError(Exception):
    pass


def career_dirs(profile: Path) -> list:
    """The career folders of a profile, the most recently saved first."""
    dirs = [d for d in Path(profile).glob('save/*/CARR*') if (d / SAVE).is_file()]
    return sorted(dirs, key=lambda d: (d / SAVE).stat().st_mtime, reverse=True)


@dataclass
class CareerSave:
    carr: Path
    data: bytearray          # the inflated SAVE_000
    row_at: int              # offset of the RTTS appearance row in data
    loaded_sha: bytes = None  # SHA-256 of SAVE_000 as load() read it; write() refuses if the file differs now

    def appearance(self) -> Appearance:
        return Appearance.from_bytes(self.data[self.row_at:self.row_at + RECORD_SIZE])

    def set_appearance(self, a: Appearance):
        self.data[self.row_at:self.row_at + RECORD_SIZE] = a.to_bytes()


def _live_run(u: bytes) -> list:
    """Offsets of the D_PLYR_ANIMS tags of the live player table (the longest run of them)."""
    runs = [[]]
    for m in re.finditer(re.escape(ANIMS_TAG), u):
        if runs[-1] and m.start() - runs[-1][-1] > RUN_GAP:
            runs.append([])
        runs[-1].append(m.start())
    return max(runs, key=len)


def _live_run_length(u: bytes) -> int:
    return len(_live_run(u))


def player_name(cs: 'CareerSave') -> str:
    """The Road to the Show player's name, '' when it cannot be read. A player's name follows the tag of the player before
    him in the live table."""
    run = _live_run(cs.data)
    if len(run) < RTTS_INDEX:
        return ''
    at = cs.data.find(STANCE_TAG, run[RTTS_INDEX - 1], run[RTTS_INDEX - 1] + RUN_GAP)
    if at < 0:
        return ''
    parts = (bytes(cs.data[at + k:at + k + 16]).split(b'\0')[0] for k in NAMES_AT)
    name = ' '.join(p.decode('utf-8', 'replace') for p in parts if p)
    return name if name.isprintable() else ''


def _rtts_row(u: bytes) -> int:
    n = _live_run_length(u)
    tables = [m.start() for m in re.finditer(re.escape(APP_TAG), u)
              if m.start() + ROWS_AT <= len(u) and struct.unpack_from('<I', u, m.start() + COUNT_AT)[0] == n]
    if n == LIVE_COUNT and len(tables) == 1:
        row = tables[0] + ROWS_AT + RTTS_INDEX * RECORD_SIZE
        if row + RECORD_SIZE <= len(u):
            return row
    raise SaveError(f'RTTS row not found (live player run {n}, expected {LIVE_COUNT}; '
                    f'{len(tables)} D_PLAYER_APP tables of that count, expected exactly 1)')


def load(carr: Path) -> CareerSave:
    carr = Path(carr)
    try:
        comp, info = (carr / SAVE).read_bytes(), (carr / INFO).read_bytes()
    except OSError as e:
        raise SaveError(f'{carr}: cannot read the save: {e}') from e
    sha = hashlib.sha256(comp).digest()
    if len(info) < SHA_AT.stop or sha != info[SHA_AT]:
        raise SaveError(f'{carr}: SAVEINFO does not hold the SHA-256 of SAVE_000; not touching it')
    try:
        z = zlib.decompressobj()
        u = bytearray(z.decompress(comp) + z.flush())
    except zlib.error as e:
        raise SaveError(f'{carr}: SAVE_000 does not inflate: {e}') from e
    if not z.eof or z.unused_data:
        raise SaveError(f'{carr}: SAVE_000 is cut short or has bytes after the zlib stream; not touching it')
    return CareerSave(carr, u, _rtts_row(u), sha)


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + '.tmp')


def write(cs: CareerSave, backup_root: Path) -> Path:
    """Copy the career folder to backup_root, then write cs.data back re-signed. Returns the backup folder."""
    carr = Path(cs.carr)
    save, info_path = carr / SAVE, carr / INFO
    info = bytearray(info_path.read_bytes())
    sha = hashlib.sha256(save.read_bytes()).digest()
    if cs.loaded_sha is None or sha != cs.loaded_sha or len(info) < SHA_AT.stop or sha != info[SHA_AT]:
        raise SaveError(f'{carr}: the save changed since it was loaded (or was not loaded by load()); not touching it')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = Path(backup_root) / f'{carr.name}-{stamp}'
    shutil.copytree(carr, backup)    # file contents copied, not linked
    comp = zlib.compress(bytes(cs.data), level=9)
    info[SHA_AT] = hashlib.sha256(comp).digest()
    # Both files go through a .tmp + os.replace: a new file, so other hard links to SAVE_000 keep the old bytes.
    # Both .tmp files are written before either replace, so only the replaces themselves can leave a mismatch.
    try:
        _tmp(save).write_bytes(comp)
        _tmp(info_path).write_bytes(bytes(info))
        os.replace(_tmp(save), save)
        try:
            os.replace(_tmp(info_path), info_path)
        except OSError:
            _restore(backup / SAVE, save)    # put the old SAVE_000 back next to the old SAVEINFO
            raise
    finally:
        for p in (_tmp(save), _tmp(info_path)):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    return backup


def _restore(src: Path, dst: Path):
    try:
        _tmp(dst).write_bytes(src.read_bytes())
        os.replace(_tmp(dst), dst)
    except OSError as e:
        raise SaveError(f'{dst.parent}: SAVEINFO could not be written and SAVE_000 could not be put back ({e}); '
                        f'copy {src.parent} back by hand') from e


def apply_values(carr: Path, values_file: Path, backup_root: Path) -> Path:
    """Write a values file's patch onto the RTTS row (face-scan flag cleared). Returns the backup folder."""
    patch = parse_values_text(Path(values_file).read_bytes().decode('ascii'))
    cs = load(carr)
    cs.set_appearance(patch.apply(cs.appearance()))
    return write(cs, backup_root)


NAMED = ('eye_color', 'is_face_scan', 'brow_style', 'sideburns', 'neck_size', 'skin_u', 'skin_v', 'brow_color_u',
         'brow_color_v', 'facial_hair_color_u', 'facial_hair_color_v', 'hair_color_u', 'hair_color_v',
         'hair_roughness', 'head_shape', 'hair_style')


def copy_face(source: Path, carr: Path, backup_root: Path) -> Path:
    """Put the face of the career folder `source` (a backup) on carr's player; everything else in carr stays as it is.
    Returns the backup folder."""
    face = load(source).appearance()
    cs = load(carr)
    cs.set_appearance(face)
    return write(cs, backup_root)


def show_lines(a: Appearance) -> list:
    """The row as 'name value' lines: named fields, facial hair, then the 194 editor slots."""
    lines = [f'{n} {int(getattr(a, n))}' for n in NAMED]
    lines += [f'facial_hair_style_{i} {v}' for i, v in enumerate(a.facial_hair_style)]
    lines += [f'facial_hair_length_{i} {a.get_fh_length(i)}' for i in range(4)]
    lines += [f'slot_{i:03d} {v}' for i, v in enumerate(a.values)]
    return lines
