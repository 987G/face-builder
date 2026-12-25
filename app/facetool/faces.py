"""A photo through facescan's matcher -> faces\\<key>\\: photo.jpg, front.png, side.png, values.txt (what a career gets),
settings.txt (to type in by hand) and face.json (what the window shows)."""
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import settings

PHOTO_H = 900


def make(data: bytes, name: str, romfs, faces, say=lambda note: None) -> str:
    """The key of the matched photo. BadPicture (one plain sentence) for a photo without a usable face."""
    from PIL import Image

    from facescan import landmarks, match
    from facescan.appearance import parse_values_text
    faces = Path(faces)
    faces.mkdir(parents=True, exist_ok=True)
    say('Finding the face')
    with tempfile.TemporaryDirectory(dir=faces, prefix='.new-') as d:
        d = Path(d)
        picture = d / 'photo'
        picture.write_bytes(data)
        say('Building the head and reading hair, skin and eyes. This takes about 20 seconds.')
        got = match.match(picture, Path(romfs), d / 'match')
        meta = json.loads((got.values_path.parent / 'meta.json').read_text(encoding='utf-8'))
        patch = parse_values_text(got.values_path.read_text(encoding='ascii'))
        out = d / 'out'
        out.mkdir()
        shutil.copy(got.values_path, out / 'values.txt')
        with Image.open(got.values_path.parent / 'preview.png') as im:      # photo | front 512 | side 512
            for part, x in (('front', im.width - 1024), ('side', im.width - 512)):
                im.crop((x, 0, x + 512, 512)).save(out / f'{part}.png')
        photo = Image.fromarray(landmarks.load_picture(io.BytesIO(data)))
        photo.thumbnail((PHOTO_H, PHOTO_H))
        photo.save(out / 'photo.jpg', quality=90)
        pages = settings.pages(patch)
        title = Path(name).stem or 'Photo'
        (out / 'settings.txt').write_text(settings.as_text(title, pages), encoding='utf-8')
        (out / 'face.json').write_text(json.dumps({'name': title, 'pages': pages, 'tips': tips(meta), 'by_hand': settings.BY_HAND}, indent=1),
                                       encoding='utf-8')
        target = faces / got.key
        if target.is_dir():
            shutil.rmtree(target)                       # an earlier match of the same photo: ours, made above
        os.replace(out, target)
    return got.key


def tips(meta: dict) -> list:
    """Plain sentences about what to check by eye."""
    out = []
    if meta.get('other_faces'):
        out.append('There is more than one person in this photo. The tool used the biggest face; for someone else, crop the '
                   'photo to him.')
    if abs(meta.get('yaw_deg', 0)) > 10:
        out.append('The face is turned to one side. A photo looking straight at the camera gives a closer head.')
    if (meta.get('hair') or {}).get('capped') or (meta.get('look') or {}).get('cap'):
        out.append('A cap hides most of the hair, so the hairstyle is a guess. You can pick another one below.')
    if any('locs, braids or twists beside the face' in n for n in meta.get('notes', ())):
        out.append('This looks like locs or braids, so the hairstyle is one of the game\'s dreads.')
    if any('not checked' in n for n in meta.get('notes', ())):
        out.append('This might be locs or braids. The tool can\'t tell, so check the hairstyle below.')
    return out
