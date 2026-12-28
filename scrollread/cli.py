"""The ink on all windings of an unrolled scroll.

scrollread get    SCROLL FOLDER             download the networks and the windings that sheetwalk has published
scrollread read   SCROLL SURFACES READING   read every surface; may be stopped and taken up again
scrollread draw   READING PICTURES          pictures of all windings, or of one place, the way the text is read
scrollread whole  READING SURFACES PICTURE  all windings in one picture, as the scroll would lie unrolled
scrollread find   READING PLACES            places that look like writing, best first
scrollread export READING TIFFS             one TIFF for each winding, in the frame of its tifxyz
scrollread volume READING SURFACES VOLUME   the ink as an OME-Zarr volume that lies on the scan
scrollread fit    SCROLL SCAN MOVE          how the surfaces of a scroll are taken to another scan of it
"""

import argparse
import importlib.util
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch

from . import nets
from . import read as reading
from .get import WINDINGS, get
from .maps import Map
from .scan import BUCKET, Scan
from .surface import Surface, axis_of, inward

SCROLLS = json.loads((Path(__file__).parent / "scrolls.json").read_text())


def number(name):
    """w035 -> 35, for choosing windings; -1 for a name without a number"""
    return int(re.sub(r"\D", "", name) or -1)


def load(folder, least=0, finer=0):
    """All surfaces in a folder in the order of their names, or the one that the folder itself is.

    finer: the points are given in voxels of the scan so many levels finer than the one that is read.
    """
    folder, scale = Path(os.path.abspath(folder)), 1 / 2**finer  # . and .. have no name
    folders = [folder] if (folder / "x.tif").exists() else sorted(f.parent for f in folder.glob("*/x.tif"))
    with ThreadPoolExecutor(12) as pool:
        surfaces = list(pool.map(lambda f: Surface(f, least, scale), folders))
    if not any(s.there.any() for s in surfaces):
        raise SystemExit(f"{folder} holds no surface (a folder with x.tif, y.tif, z.tif and meta.json for each)")
    for surface in surfaces:
        surface.points -= np.float32(0.5 - scale / 2)  # the middle of a voxel is the middle of its finer ones
    return surfaces


def mean_of_odds(readings):
    """One map from several readings: the mean of their log odds."""
    total = sum(p.clamp(1e-3, 1 - 1e-3).logit() for p in readings.values())
    return (total / len(readings)).sigmoid()


def parse_pass(text):
    """argus-v3:4 -> the network argus-v3, 4 planes toward the axis; a trailing r reads the planes in reverse order"""
    name, depth = text.split(":")
    return reading.Pass(name, int(depth.rstrip("r")), -1 if depth.endswith("r") else 1)


def scroll_of(text):
    """For the command line: a name in scrolls.json, or a JSON file that describes a scroll in the same way."""
    if text.endswith(".json"):
        try:
            more = json.loads(Path(text).read_text(encoding="utf-8-sig"))
            lack = [k for entry in more.values() for k in ("scan", "level", "um", "spiral") if k not in entry]
        except (OSError, ValueError, AttributeError, TypeError) as problem:
            raise argparse.ArgumentTypeError(f"{text} cannot be used: {problem}") from None
        if lack:
            raise argparse.ArgumentTypeError(f"{text} does not give {', '.join(lack)}")
        SCROLLS.update(more)
        text = next(iter(more))
    if text not in SCROLLS:
        raise argparse.ArgumentTypeError(f"{text} is none of {', '.join(SCROLLS)}")
    return text


def scan_of(scroll, name=None):
    """A scan of a scroll: its address or folder, the level that is read and the size of its voxels."""
    entry = SCROLLS[scroll]
    if name:
        others = entry.get("more", {})
        if name not in others:
            known = ", ".join(others) or "none"
            raise SystemExit(f"no scan of {scroll} is called {name} in scrolls.json, only: {known}")
        entry = others[name]
    place = entry["scan"]
    if "packed" in entry and importlib.util.find_spec("vc_delta3d"):
        place = entry["packed"]  # the same voxels in fewer bytes
    if "://" not in place:
        if Path(place).is_dir():
            place = str(Path(place).resolve())
        elif Path(place).is_absolute() or "\\" in place:
            raise SystemExit(f"there is no folder {place}")
        else:
            place = BUCKET + place
    return place, entry["level"], entry["um"]


def read_all(asked):
    root, level, um = scan_of(asked.scroll, asked.scan)
    entry, files = SCROLLS[asked.scroll], {p.net: asked.models / f"{p.net}.pth" for p in asked.passes}
    for file in files.values():
        if not file.exists():
            raise SystemExit(
                f"{file} is not there: say with --models where the networks are (`get` makes FOLDER/models)"
            )
    if asked.move and not asked.move.exists():
        raise SystemExit(f"{asked.move} is not there")
    finer = 0 if asked.surface_level is None else entry["level"] - asked.surface_level
    about = dict(scroll=asked.scroll, spiral=entry["spiral"], scan=root, level=level, um=um, finer=finer)
    about.update(least=asked.least, passes=asked.passes, back=asked.back)
    if asked.scan:
        about["moved"] = dict(file=str(asked.move.resolve()), size=entry["um"] / um)
    use_directml = asked.device == "directml"
    device = "cpu" if use_directml else asked.device
    if use_directml:
        about["directml"] = dict(views=asked.dml_views, adapter=asked.dml_adapter)
    same_reading(asked.out, about)
    if device != "cpu" and not torch.cuda.is_available():
        text = (
            "this PyTorch finds no graphics card: install the one for your card, see https://pytorch.org/get-started/"
        )
        raise SystemExit(f"{text}, or read without a card with --device cpu, slowly")
    scan = Scan(root, level, asked.memory * 1e9, asked.processes)  # its processes start before CUDA does
    surfaces = load(asked.surfaces, asked.least, finer)
    for s in surfaces:
        if asked.windings:
            s.wanted = s.wanted & (asked.windings[0] <= number(s.name) <= asked.windings[1])
        if asked.heights:
            with np.errstate(invalid="ignore"):
                s.chosen = (s.points[..., 2] >= asked.heights[0]) & (s.points[..., 2] < asked.heights[1])
    points = [s.points[s.wanted if s.chosen is None else s.wanted & s.chosen] for s in surfaces]
    if not sum(map(len, points)):
        z = np.concatenate([s.points[..., 2][s.there] for s in surfaces])
        where = f"{surfaces[0].name} to {surfaces[-1].name}, at heights from {z.min():.0f} to {z.max():.0f}"
        raise SystemExit(f"nothing is chosen; there are {where}")
    area = sum(s.area(entry["um"]) for s in surfaces)
    print(f"{asked.scroll}: {area:.0f} cm2 chosen, on {sum(s.wanted.any() for s in surfaces)} surfaces", flush=True)
    signs, unsure = inward(surfaces, axis_of(surfaces, entry["axis"]) if "axis" in entry else None)
    if unsure:
        print(f"careful: which side of {', '.join(unsure[:9])} faces the axis of the scroll is not clear. If the ink")
        print("makes no sense there, read the other side with --back", flush=True)
    if asked.back:
        signs = [-sign for sign in signs]
    if asked.scan:
        moved([s for s in surfaces if s.wanted.any()], **about["moved"])
    points = [s.points[s.wanted if s.chosen is None else s.wanted & s.chosen] for s in surfaces]
    end, count = np.array(scan.shape[::-1]) - 1, sum(map(len, points))
    beyond = sum(int(((p < 0) | (p > end)).any(1).sum()) for p in points) / max(count, 1)
    if beyond > 0.01:
        text = f"{beyond:.0%} of what was chosen lies outside of the scan. If the points are given in finer voxels, "
        text += "say so with --surface-level"
        if beyond > 0.99:
            raise SystemExit(text)
        print(f"careful: {text}", flush=True)
    quick = device != "cpu" and not asked.slow
    if quick and not nets.compiles():
        quick = False
        print("this PyTorch cannot compile the networks (it has no Triton): going on as with --slow", flush=True)
    if use_directml:
        from .directml import Reader

        networks = {name: Reader(file, asked.dml_views, asked.dml_adapter) for name, file in files.items()}
    else:
        networks = {name: nets.load(file, device, quick) for name, file in files.items()}
    asked.out.mkdir(parents=True, exist_ok=True)
    (asked.out / "about.json").write_text(json.dumps(about, indent=1))
    batch = asked.batch or (8 if quick else 4 if device != "cpu" else 1)
    options = dict(join=mean_of_odds, batch=batch, quick=quick, device=device)
    room = asked.cubes * 128**3 // scan.edge**3  # --cubes counts cubes of 2 MB
    options.update(most=room // 3, room=room)
    area = reading.read(scan, um, surfaces, signs, networks, asked.passes, asked.out, **options)
    print(f"done: {area:.0f} cm2 read, in whole tiles", flush=True)
    scan.close()


def same_reading(folder, about):
    """Stops if the folder holds a reading of something else: its tiles would be taken for ones that are done."""
    if (folder / "about.json").exists():
        before = about_reading(folder)
        other = [name for name, value in json.loads(json.dumps(about)).items() if before.get(name) != value]
        if "directml" in before and "directml" not in about:
            other.append("directml")
        if other:
            raise SystemExit(f"{folder} holds a reading with another {', '.join(other)}: give a new folder")


def moved(surfaces, file, size):
    """Takes surfaces from the first scan of a scroll to another one. size: voxels there for the length of one here."""
    from .move import Move

    move = Move.load(file)
    for surface in surfaces:
        move.surface(surface, size)


def about_reading(folder):
    """What `read` has noted about a reading: its scroll and its scan. There as soon as the reading begins."""
    if not (folder / "about.json").exists():
        raise SystemExit(f"{folder} is no reading: it holds no about.json")
    return json.loads((folder / "about.json").read_text())


def names_in(reading):
    """The surfaces of which a reading holds something."""
    names = sorted(f.parent.name for f in reading.glob("*/ink"))
    if not names:
        raise SystemExit(f"nothing has been read yet into {reading}")
    return names


def those_read(reading, surfaces, finer):
    """The surfaces in a folder that a reading holds."""
    names = names_in(reading)
    found = [s for s in load(surfaces, finer=finer) if s.name in names and s.there.any()]
    if not found:
        raise SystemExit(f"{surfaces} holds none of the surfaces that were read into {reading}: {', '.join(names[:3])}")
    return found


def for_file(text, *endings):
    """For the command line: a file that is written after long work. Its ending must do, and its folder is made now."""
    file = Path(text)
    if file.suffix.lower() not in endings:
        raise argparse.ArgumentTypeError(f"{text} should end with {' or '.join(endings)}")
    file.parent.mkdir(parents=True, exist_ok=True)
    return file


def paint(asked):
    from . import volume

    about = about_reading(asked.reading)
    surfaces = those_read(asked.reading, asked.surfaces, about["finer"])
    if "moved" in about:
        file = asked.move or Path(about["moved"]["file"])
        if not file.exists():
            raise SystemExit(f"this reading needs --move, the file that it was read with; {file} is not there")
        moved(surfaces, file, about["moved"]["size"])
    where = about["scan"], about["level"], about["um"]
    volume.paint(asked.reading, surfaces, asked.out, *where, asked.coarser, asked.layers)


def main(arguments=None):
    parser = argparse.ArgumentParser("scrollread", None, __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="action", required=True, metavar="ACTION")
    text = "pixels of the reading for one of the picture (%(default)s)"
    halves = dict(type=int, choices=[1, 2, 4, 8, 16, 32, 64], help=text)

    act = kinds.add_parser("get", help="download the networks and the windings of a scroll")
    act.add_argument("scroll", choices=WINDINGS, metavar="scroll", help=f"one of {', '.join(WINDINGS)}")
    act.add_argument("out", type=Path, help="folder; the networks go to its folder models")

    act = kinds.add_parser("read", help="read every surface")
    act.add_argument("scroll", type=scroll_of, help="a name in scrolls.json, or a JSON file like it")
    act.add_argument("surfaces", type=Path, help="folder with one tifxyz folder for each winding, or one of these")
    act.add_argument(
        "out", type=Path, help="folder for the reading; the same command goes on with one that was stopped"
    )
    act.add_argument("--models", type=Path, default=Path("models"), help="folder with <network>.pth (%(default)s)")
    act.add_argument(
        "--passes",
        type=lambda text: [parse_pass(one) for one in text.split(",")],
        default="argus-v3:0,rectina-m6:4",
        help="network:depth, separated by commas; the ink is the mean of their log odds (%(default)s)",
    )
    act.add_argument("--scan", help="another scan of this scroll: sharper (re-processed) or second")
    act.add_argument("--move", type=Path, help="file made by `fit`, needed with --scan")
    act.add_argument("--surface-level", type=int, help="level of the scan in whose voxels the surfaces are given")
    act.add_argument("--back", action="store_true", help="read the side of the sheet that faces away from the axis")
    act.add_argument("--least", type=int, default=0, help="leave out parts that are less sure than this (percent)")
    act.add_argument("--windings", type=int, nargs=2, metavar=("FROM", "TO"), help="the first and the last one to read")
    act.add_argument("--heights", type=float, nargs=2, metavar=("FROM", "TO"), help="voxels along the scroll")
    room = min(24, max(psutil.virtual_memory().available // 2e9, 1))
    act.add_argument("--memory", type=float, default=room, help=f"GB of main memory for the scan, here {room:.0f}")
    act.add_argument(
        "--cubes", type=int, default=6000, help="cubes of the scan on the graphics card, 2 MB each (%(default)s)"
    )
    act.add_argument("--slow", action="store_true", help="do not compile the networks (starts at once, runs slower)")
    act.add_argument("--processes", type=int, default=8, help="processes that fetch the scan, on Linux (%(default)s)")
    act.add_argument("--batch", type=int, help="windows that are read at a time: 8, with --slow 4, without a card 1")
    act.add_argument("--device", default="cuda", choices=["cuda", "cpu", "directml"], help="inference backend")
    act.add_argument("--dml-views", type=int, choices=[1, 8], help="DirectML spatial views per window (default 1)")
    act.add_argument("--dml-adapter", type=int, help="DirectML adapter index (default 0)")

    act = kinds.add_parser("draw", help="pictures of all windings, or of one place")
    act.add_argument("reading", type=Path)
    act.add_argument("out", type=Path, help="folder for the pictures")
    act.add_argument("--every", default=8, **halves)
    act.add_argument("--paper", action="store_true", help="on the papyrus as the scan shows it, not on white")
    act.add_argument(
        "--place", nargs=3, metavar=("WINDING", "ROW", "COLUMN"), help="one place at full size, as places.json gives it"
    )
    act.add_argument("--size", type=float, default=30, help="millimetres along each side of a place (%(default)s)")

    act = kinds.add_parser("whole", help="all windings in one picture")
    act.add_argument("reading", type=Path)
    act.add_argument("surfaces", type=Path, help="folder of the windings that were read")
    act.add_argument("out", type=lambda text: for_file(text, ".png", ".jpg"), help="file for the picture, .png or .jpg")
    act.add_argument("--every", default=32, **halves)
    act.add_argument("--wide", type=int, default=1600, help="pixels in a line of the picture")
    act.add_argument("--paper", action="store_true", help="on the papyrus as the scan shows it, not on white")

    act = kinds.add_parser("find", help="places that look like writing")
    act.add_argument("reading", type=Path)
    act.add_argument("out", type=Path, help="folder for the list and its pictures")
    act.add_argument("--count", type=int, default=48, help="places to draw (%(default)s)")
    act.add_argument("--surfaces", type=Path, help="folder of the surfaces, to add the points of the scan")

    act = kinds.add_parser("export", help="one TIFF for each winding")
    act.add_argument("reading", type=Path)
    act.add_argument("out", type=Path, help="folder for the TIFFs")

    act = kinds.add_parser("volume", help="the ink as an OME-Zarr volume that lies on the scan")
    act.add_argument("reading", type=Path)
    act.add_argument("surfaces", type=Path, help="folder of the surfaces that were read")
    act.add_argument("out", type=Path, help="a new folder, best with the ending .zarr")
    act.add_argument("--move", type=Path, help="file made by `fit`, if it is no longer where it was for `read`")
    act.add_argument(
        "--coarser", type=int, default=1, help="voxels of 2 (1), 4 (2), 8 (3) times the size of the scan's"
    )
    act.add_argument("--layers", type=int, default=2, help="voxels of ink above and below the sheet")

    act = kinds.add_parser("fit", help="lay another scan over the first one")
    act.add_argument("scroll", type=scroll_of)
    act.add_argument("scan", help="sharper (the re-processed one) or second, as in scrolls.json")
    act.add_argument("out", type=lambda text: for_file(text, ".npz"), help="file for the result, .npz")
    act.add_argument("--finest", type=int, default=3, help="finest level of the scans that is compared")
    act.add_argument("--apart", type=int, nargs=2, default=(500, 400), help="voxels between the places, first and last")

    asked = parser.parse_args(arguments)
    if asked.action == "read":
        if asked.device == "directml":
            if asked.batch not in (None, 1):
                parser.error("DirectML requires --batch 1")
            if asked.dml_adapter is not None and asked.dml_adapter < 0:
                parser.error("DirectML adapter index must be nonnegative")
            asked.dml_views = asked.dml_views or 1
            asked.dml_adapter = asked.dml_adapter or 0
            asked.processes = 0
        elif asked.dml_views is not None or asked.dml_adapter is not None:
            parser.error("--dml-views and --dml-adapter require --device directml")
    if asked.action == "read" and bool(asked.scan) != bool(asked.move):
        parser.error("--scan and --move belong together, see `scrollread fit`")
    # more threads get in each other's way where only a part of the processors may be used, as on many rented machines
    torch.set_num_threads(min(8, torch.get_num_threads()))
    try:
        if asked.action == "get":
            get(asked.scroll, asked.out)
        elif asked.action == "read":
            read_all(asked)
        elif asked.action == "fit":
            lay_over(asked)
        elif asked.action == "volume":
            paint(asked)
        else:
            show(asked)
    except KeyboardInterrupt:
        raise SystemExit("stopped" + "; the same command goes on from here" * (asked.action == "read")) from None
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()  # PyTorch for AMD cards on Windows does not end without it


def lay_over(asked):
    from .move import fit

    old, new = scan_of(asked.scroll), scan_of(asked.scroll, asked.scan)
    options = dict(finest=asked.finest, apart=asked.apart, device="cuda" if torch.cuda.is_available() else "cpu")
    print("comparing the two scans as a whole, which takes a minute or two", flush=True)
    fit(old[:2], new[:2], old[2] / new[2], **options).save(asked.out)


def show(asked):
    """What can be made from a reading alone, also while it is still going on: pictures, places and TIFFs."""
    from . import find, pictures, whole

    about, names = about_reading(asked.reading), names_in(asked.reading)
    spiral = about["spiral"]
    if asked.action == "whole":
        surfaces = those_read(asked.reading, asked.surfaces, about["finer"])
        axis = axis_of(surfaces, SCROLLS.get(about["scroll"], {}).get("axis"))
        picture = whole.picture(asked.reading, surfaces, spiral, axis, asked.every, asked.wide, not asked.paper)
        return pictures.save(asked.out, picture)
    asked.out.mkdir(parents=True, exist_ok=True)
    if asked.action == "find":
        if asked.surfaces and not any(asked.surfaces.glob("**/x.tif")):
            raise SystemExit(f"{asked.surfaces} holds no surfaces")
        find.search(asked.reading, asked.out, spiral, asked.count, surfaces=asked.surfaces)
    elif asked.action == "export":
        for name in names:
            Map(asked.reading / name / "ink").tiff(asked.out / f"{name}.tif")
    elif asked.place:
        name, row, column = asked.place[0], *map(float, asked.place[1:])
        if name not in names:
            raise SystemExit(f"{asked.reading} holds no {name}")
        picture = pictures.place(asked.reading / name, spiral, row, column, asked.size)
        pictures.save(asked.out / f"{name}-{row:.0f}-{column:.0f}.png", picture)
    else:
        for name in names:
            picture = pictures.winding(asked.reading / name, spiral, asked.every, not asked.paper)
            pictures.save(asked.out / f"{name}.png", picture)


if __name__ == "__main__":
    main()
