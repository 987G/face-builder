"""The local web server behind the window: 127.0.0.1 only, a random port, and a secret in every request, so no other
page or computer can use it. Nothing here goes online. One worker does the slow things, one at a time."""
import hashlib
import json
import re
import secrets
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import game, look

PAGE = Path(__file__).with_name('page.html')
MAX_PHOTO = 40 * 1024 * 1024
KEY = re.compile(r'[0-9a-f-]{36}')
TYPES = {'.jpg': 'image/jpeg', '.png': 'image/png', '.txt': 'text/plain; charset=utf-8'}


class Tool:
    """What the window can ask for. `job` is the slow thing running or the last one: {what, state: working | done |
    failed, note, key}."""

    def __init__(self, home, parts, matcher, log=print):
        self.home, self.parts, self.matcher, self.log = Path(home), parts, matcher, log
        self.faces = self.home / 'faces'
        self.studio = look.Studio(self.faces)
        self.config = game.Config(self.home / 'config.json')
        self.job, self.lock = None, threading.Lock()

    # ---- state
    def folder(self):
        named = self.config.get('game')
        return Path(named) if named else game.guess_game()

    def state(self) -> dict:
        folder, romfs = self.folder(), None
        if folder:
            try:
                romfs = game.find_romfs(folder)
            except (game.GameError, OSError):
                folder = None
        return {'game': str(folder) if folder else None, 'ready': bool(romfs and self.parts.ready(romfs)),
                'job': self.job, 'faces': self.recent()}

    def recent(self, n=60) -> list:
        """The newest faces. One being saved right now, or damaged on disk, is left out: the window must go on."""
        found = []
        for p in self.faces.glob('*/face.json'):
            try:
                if KEY.fullmatch(p.parent.name):
                    found.append((p.stat().st_mtime, p.parent.name, str(json.loads(p.read_text(encoding='utf-8'))['name'])))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return [{'key': key, 'name': name, 'at': int(at * 1000)} for at, key, name in sorted(found, reverse=True)[:n]]

    # ---- slow things
    def start(self, what, work) -> dict:
        with self.lock:
            if self.job and self.job['state'] == 'working':
                raise game.GameError('Still busy with the last one. Give it a moment.')
            self.job = job = {'what': what, 'state': 'working', 'note': '', 'key': None}

        def run():
            from facescan.errors import BadPicture
            try:
                job['key'] = work(lambda note: job.update(note=note))
                job['state'] = 'done'
            except (game.GameError, BadPicture) as e:
                job.update(state='failed', note=str(e)[:1].upper() + str(e)[1:])
            except ImportError as e:
                self.log(traceback.format_exc())
                job.update(state='failed', note="A part of the tool can't start on this PC. On Windows N or KN, install "
                           f"Microsoft's free Media Feature Pack first. ({str(e).splitlines()[0]})")
            except Exception as e:                          # a bug or a missing file: say so, keep the window alive
                self.log(traceback.format_exc())
                job.update(state='failed', note=f'Something went wrong: {str(e).splitlines()[0] if str(e) else type(e).__name__}')
        threading.Thread(target=run, daemon=True).start()
        return job

    def set_game(self, folder) -> dict:
        game.find_romfs(folder)
        self.config.set('game', str(folder))
        return self.state()

    def prepare(self):
        romfs = game.find_romfs(self.folder() or '')
        return self.start('prepare', lambda say: self.parts.build(romfs, say))

    def photo(self, name, data):
        romfs = game.find_romfs(self.folder() or '')
        return self.start('photo', lambda say: self.matcher(data, name, romfs, self.faces, say))

    # ---- changing a face
    def romfs(self) -> Path:
        return game.find_romfs(self.folder() or '')

    def change(self, key, what) -> dict:
        self.file(key, 'values.txt')
        if not isinstance(what, dict):
            raise game.GameError("That choice doesn't exist.")
        now = self.studio.change(key, self.romfs(), what)
        return {'look': now, 'face': json.loads(self.file(key, 'face.json').read_text(encoding='utf-8'))}

    def rename(self, key, name) -> dict:
        name = ' '.join(str(name).split())[:80]
        if not name:
            raise game.GameError('Give the face a name first.')
        self.file(key, 'face.json')
        self.studio.rename(key, name)
        return self.state()

    def remove(self, key) -> dict:
        self.file(key, 'face.json')
        self.studio.remove(key)
        return self.state()

    # ---- careers
    def careers(self) -> dict:
        folder = self.folder()
        profile = self.config.get('profile') or (game.profile_of(folder) if folder else None)
        found = [{**c, 'old_face': bool(self.old_face(c['id']))} for c in game.careers(profile)]
        return {'profile': str(profile) if profile else None, 'careers': found}

    def old_face(self, career) -> Path | None:
        """The career as it was before the tool's faces: trying several in a row still leads back to the first one."""
        name = (self.config.get('before') or {}).get(career, {}).get('backup')
        path = self.home / 'backups' / name if name else None
        return path if path and path.is_dir() else None

    def _open_career(self, career) -> Path:
        known = {c['id']: c['path'] for c in self.careers()['careers']}
        if career not in known:
            raise game.GameError("That career isn't there any more. Reopen the list.")
        if game.running():
            raise game.GameError('Close the game first: it would save over the new face.')
        return Path(known[career])

    def _face(self, carr) -> str:
        from facescan import savefile
        return hashlib.sha256(savefile.load(carr).appearance().to_bytes()).hexdigest()

    def _remember(self, career, entry):
        self.config.set('before', {**(self.config.get('before') or {}), career: entry})

    def write(self, key, career) -> dict:
        from facescan import savefile
        values = self.file(key, 'values.txt')
        carr = self._open_career(career)
        last = (self.config.get('before') or {}).get(career, {})
        try:
            ours = self._face(carr) == last.get('wrote') and self.old_face(career)
            backup = savefile.apply_values(carr, values, self.home / 'backups')
            now = self._face(carr)
        except savefile.SaveError as e:
            raise game.GameError(f"The career wasn't changed: {e}") from None
        self._remember(career, {'backup': last['backup'] if ours else backup.name, 'wrote': now})
        return {'backup': str(backup)}

    def undo(self, career) -> dict:
        """The face from before the last write, on the career as it is now: games played since are kept."""
        from facescan import savefile
        old = self.old_face(career)
        if not old:
            raise game.GameError('There is no older face for this career.')
        carr = self._open_career(career)
        try:
            backup = savefile.copy_face(old, carr, self.home / 'backups')
        except savefile.SaveError as e:
            raise game.GameError(f"The career wasn't changed: {e}") from None
        self._remember(career, {})
        return {'backup': str(backup)}

    def file(self, key, name) -> Path:
        path = self.faces / key / name
        if not KEY.fullmatch(key) or Path(name).name != name or not path.is_file():
            raise game.GameError("That face isn't there any more.")
        return path


def make_server(tool: Tool, choose_folder=None, port=0):
    """(server, url): url holds the secret and opens the window."""
    secret = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = 'FaceBuilder', ''

        def log_message(self, *a):
            pass

        def send(self, body, kind='application/json', code=200):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'none'; img-src 'self' blob:; connect-src 'self'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, url) -> bool:
            host = self.headers.get('Host', '')
            given = self.headers.get('X-Secret') or (parse_qs(url.query).get('s') or [''])[0]
            return host == f'127.0.0.1:{self.server.server_port}' and secrets.compare_digest(given, secret)

        def handle_with(self, act):
            url = urlparse(self.path)
            if not self.allowed(url):
                return self.send({'error': 'Not allowed.'}, code=403)
            try:
                act(url)
            except game.GameError as e:
                self.send({'error': str(e)}, code=409)
            except (OSError, ValueError, KeyError) as e:
                tool.log(traceback.format_exc())
                self.send({'error': f'Something went wrong: {e}'}, code=500)

        def do_GET(self):
            def act(url):
                parts = url.path.strip('/').split('/')
                if url.path == '/':
                    return self.send(PAGE.read_bytes(), 'text/html; charset=utf-8')
                if parts == ['state']:
                    return self.send(tool.state())
                if parts == ['careers']:
                    return self.send(tool.careers())
                if len(parts) == 3 and parts[0] == 'face':
                    if parts[2] == 'face.json':
                        return self.send(tool.file(parts[1], 'face.json').read_bytes())
                    p = tool.file(parts[1], parts[2])
                    return self.send(p.read_bytes(), TYPES.get(p.suffix, 'application/octet-stream'))
                if parts == ['options']:
                    return self.send(tool.studio.options(tool.romfs()))
                if len(parts) == 2 and parts[0] == 'palette':
                    return self.send(tool.studio.palette(tool.romfs(), parts[1]), 'image/png')
                if len(parts) == 2 and parts[0] == 'look':
                    tool.file(parts[1], 'values.txt')
                    return self.send(tool.studio.now(parts[1]))
                if len(parts) == 3 and parts[0] == 'view' and parts[2].isdecimal():
                    tool.file(parts[1], 'values.txt')
                    return self.send(tool.studio.view(parts[1], tool.romfs(), int(parts[2])), 'image/png')
                if len(parts) == 4 and parts[0] == 'tile' and parts[3].isdecimal():
                    tool.file(parts[1], 'values.txt')
                    return self.send(tool.studio.tile(parts[1], tool.romfs(), parts[2], int(parts[3])), 'image/png')
                self.send({'error': 'No such page.'}, code=404)
            self.handle_with(act)

        def do_POST(self):
            def act(url):
                size = int(self.headers.get('Content-Length') or 0)
                if size > MAX_PHOTO:
                    raise game.GameError('That picture is too big (40 MB at most).')
                body = self.rfile.read(size)
                if url.path == '/photo':
                    name = (parse_qs(url.query).get('name') or ['photo'])[0]
                    return self.send(tool.photo(name[:120], body))
                args = json.loads(body or b'{}')
                if url.path == '/choose':
                    folder = choose_folder(args.get('title', '')) if choose_folder else None
                    if folder and args.get('what') == 'profile':
                        if not (Path(folder) / 'save').is_dir():
                            raise game.GameError("That folder has no saves in it. Pick the game's profile folder.")
                        tool.config.set('profile', str(folder))
                        return self.send(tool.careers())
                    return self.send(tool.set_game(folder) if folder else tool.state())
                if url.path == '/prepare':
                    return self.send(tool.prepare())
                if url.path == '/write':
                    return self.send(tool.write(args['key'], args['career']))
                if url.path == '/change':
                    return self.send(tool.change(args['key'], args.get('set')))
                if url.path == '/rename':
                    return self.send(tool.rename(args['key'], args['name']))
                if url.path == '/remove':
                    return self.send(tool.remove(args['key']))
                if url.path == '/undo':
                    return self.send(tool.undo(args['career']))
                self.send({'error': 'No such page.'}, code=404)
            self.handle_with(act)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server, f'http://127.0.0.1:{server.server_port}/?s={secret}'
