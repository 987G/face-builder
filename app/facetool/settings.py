"""A face's values as the editor shows them: pages (Head, Eyes, Nose ...) of [row, what it shows], in the editor's order,
from facescan\\settings_names.json (where each value sits in the appearance record and how the editor shows it, checked on
screenshots and the game's own texts: evidence\\v2-share\\SETTINGS.md)."""
import json
import re
from functools import lru_cache
from pathlib import Path

NAMES = Path(__file__).resolve().parents[1] / 'facescan' / 'settings_names.json'
VALUES, COMPLEXION = 0x2E, 0xF0            # record offsets: slider slot 0, the Skin Complexion type
NONE = 0xFF
BY_HAND = ('Pick Head Shape first: it resets the sliders. Pick Hair Root Color before Eyebrow Color. A face typed in by '
           'hand comes close, but the editor has no row for a few sliders and no numbers for colors.')
_WORD = re.compile(r'\(word 0 bits (\d+)-(\d+)\)')
_BYTES = re.compile(r'\((0x[0-9a-fA-F]+)(?:/(0x[0-9a-fA-F]+))?\)')
_LIST = re.compile(r'names\.(\w+)\[v\]')


@lru_cache(maxsize=1)
def load_names() -> dict:
    return json.loads(NAMES.read_text(encoding='utf-8'))


def stored(item: dict, record: bytes):
    """The value of one setting in the record: a number, (u, v) for a colour, None when it has none now."""
    if item.get('slot') is not None:
        return record[VALUES + item['slot']]
    field = item['field']
    if field.startswith('slot 0..3 of the chosen'):
        kind = record[COMPLEXION]
        return record[VALUES + kind] if kind < 4 else None
    m = _WORD.search(field)
    if m:
        low, high = int(m[1]), int(m[2])
        return int.from_bytes(record[:8], 'little') >> low & (1 << (high - low + 1)) - 1
    m = _BYTES.search(field)
    if not m:
        raise ValueError(f'no place in the record for {field!r}')
    return (record[int(m[1], 16)], record[int(m[2], 16)]) if m[2] else record[int(m[1], 16)]


def shown(item: dict, value, names: dict) -> str | None:
    """What the editor shows for a stored value; None when it shows nothing worth typing in."""
    how = item['shown']
    if value is None:
        return None
    if how.startswith('color picker'):
        return f'{round(value[0] / 2.55)}% across, {round(value[1] / 2.55)}% down'
    m = _LIST.search(how)
    if m:
        options = names[m[1]]
        return options[value] if value < len(options) and options[value] else None
    if 'Male Shape' in how:
        return "None (the editor can't pick this)" if value == NONE else f'Male Shape {value + 1 if value < 85 else value - 53}'
    if 'Eye Color' in how:
        return f'Eye Color {value + 1}'
    if 'Type A' in how:
        return 'Normal' if value == NONE else f'Type {"ABCD"[value]}'
    if how == '100-v':
        return None if value == NONE else str(100 - value)
    if how == 'v' or how.startswith('v;'):
        return None if value == NONE else str(value)
    raise ValueError(f'unknown way to show a value: {how!r}')


def pages(patch, names: dict = None) -> list:
    """[{'page', 'rows': [[row, text]]}] of a face's values (facescan.appearance.FacePatch). Parts of one row (Depth /
    Height) are joined; a row under another (a length under its style) is named with it."""
    from facescan.appearance import Appearance
    names = names or load_names()
    record = patch.apply(Appearance.blank()).to_bytes()
    out = {}
    for n in names['settings']:
        if n.get('written_by_tool') is False:
            continue
        text = shown(n, stored(n, record), names['names'])
        parent = out.get(n['page'], {}).get(n.get('under'))
        if text is None or parent == 'None':                  # (the length of a beard that is not there)
            continue
        row = f'{n["under"]}: {n["row"]}' if n.get('under') else n['row']
        if n.get('part'):
            text = f'{n["part"]} {text}'
        rows = out.setdefault(n['page'], {})
        rows[row] = f'{rows[row]}, {text}' if row in rows else text
    return [{'page': p, 'rows': [list(r) for r in rows.items()]} for p, rows in out.items()]


def as_text(title: str, pages_: list) -> str:
    lines = [title, 'Road to the Show: Edit Player, Appearance, Looks', BY_HAND, '']
    for p in pages_:
        width = max(len(r[0]) for r in p['rows'])
        lines += [p['page'], *(f'  {n:{width}}  {v}' for n, v in p['rows']), '']
    return '\n'.join(lines)
