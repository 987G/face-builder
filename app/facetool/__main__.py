"""python -E -s -m facetool [--home DIR] [--no-browser] [--port N]: start the tool and open its window (a browser tab)."""
import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

# Read by the math libraries when they load, so set before anything imports them. A face is thousands of tiny
# calculations, and threads sharing one mostly wait for each other: on a busy 16-thread PC two photos took 87 s with one
# thread and had not finished after 130 s with four (on a quiet one it makes no difference).
for _name in ('FACESCAN_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

HOME = Path(__file__).resolve().parents[1] / 'my-faces'


def choose_folder(title):
    """Windows' own folder dialog; None when it is closed."""
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    try:
        return filedialog.askdirectory(parent=root, title=title or 'Pick a folder', mustexist=True) or None
    finally:
        root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(prog='facetool', description=__doc__)
    ap.add_argument('--home', type=Path, default=HOME, help='where faces, backups and choices are kept')
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args(argv)
    from . import faces, parts, server
    a.home.mkdir(parents=True, exist_ok=True)
    tool = server.Tool(a.home, parts, faces.make)
    srv, url = server.make_server(tool, choose_folder, a.port)
    print(f'Face Builder is open in your browser. If it is not, go to:\n{url}\nClose this window to stop it.', flush=True)
    if not a.no_browser:
        threading.Timer(0.3, webbrowser.open, (url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
