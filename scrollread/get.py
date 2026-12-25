"""Downloads what a reading needs: the two networks, and the windings of a scroll that sheetwalk has published."""

import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

NETWORKS = {
    "argus-v3": (
        "https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
        "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
    ),
    "rectina-m6": (
        "https://huggingface.co/evilaliv3/rectina/resolve/237afe255f8bc31ba10c8e8b2f751cba47ba4b70/m6/ckpt_020000.pth",
        "586d06892d9967f86d78ca45d57f648c519e1f26cc1139633032d21ff03839b7",
    ),
}
SHEETWALK = "https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.0.0/"
WINDINGS = json.loads((Path(__file__).parent / "windings.json").read_text())  # check sums of the archives


def fetch(address, file, digest, tries=4):
    """A file from the web. It is kept only when its check sum is the one that is expected."""
    file = Path(file)
    if file.exists():
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(file.name + ".part")
    request = urllib.request.Request(address, headers={"User-Agent": "scrollread"})
    for attempt in range(1, tries + 1):
        summed = hashlib.sha256()
        try:
            with urllib.request.urlopen(request, timeout=60) as source, open(part, "wb") as target:
                lack = int(source.headers.get("Content-Length") or 0)
                while data := source.read(1 << 20):
                    target.write(data)
                    summed.update(data)
                    lack -= len(data)
            if lack > 0:
                raise OSError(f"{address}: the connection broke off")
            break
        except OSError:
            part.unlink(missing_ok=True)
            if attempt == tries:
                raise
            time.sleep(2**attempt)
    if summed.hexdigest() != digest:
        part.unlink()
        raise OSError(f"{address} has the check sum {summed.hexdigest()}, not {digest}")
    os.replace(part, file)
    return file


def get(scroll, folder, say=print):
    """Puts the networks into <folder>/models and the windings into <folder>/<scroll>/windings, gives both places."""
    folder = Path(folder)
    for name, (address, digest) in NETWORKS.items():
        say(f"{name}: {fetch(address, folder / 'models' / f'{name}.pth', digest)}", flush=True)
    windings = folder / scroll / "windings"
    if not windings.exists():
        name, part = f"{scroll}-windings.tar.xz", folder / f"{scroll}.part"
        say(f"{SHEETWALK}{name}", flush=True)
        archive = fetch(SHEETWALK + name, folder / name, WINDINGS[scroll])
        with tarfile.open(archive, "r:xz") as packed:
            packed.extractall(part, filter="data")
        windings.parent.mkdir(exist_ok=True)
        os.replace(part / scroll / "windings", windings)
        shutil.rmtree(part)
        archive.unlink()
    say(f"{scroll}: {len(list(windings.iterdir()))} windings in {windings}", flush=True)
    return folder / "models", windings
