"""The parts of the tool that come out of the player's own copy of the game, made once and kept in facescan\\data."""
from pathlib import Path

BASE_TABLES = Path(__file__).with_name('editor_base.json')     # the editor's number tables, without the game's style lists


def _files():
    from facescan import editormodel, headmodel, headshape, styles
    return styles.TABLES, styles.MASKS, headmodel.HEADMODEL, headshape.HEADSHAPE, editormodel.CACHE


def ready(romfs) -> bool:
    return all(p.is_file() for p in _files())


def build(romfs, say=lambda note: None):
    from facescan import editormodel, headspace, stylemasks, styles
    say('Reading the hairstyles and beards')
    stylemasks.build(romfs, styles.TABLES, BASE_TABLES)
    say('Reading the face sliders')
    editormodel.load_model(Path(romfs))
    headspace.unpack(Path(romfs), say)
    say('Done')
