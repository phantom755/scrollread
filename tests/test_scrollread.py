"""Checks on made-up data; they need no scan, no weights and no graphics card.  python -m pytest tests"""

import argparse
import hashlib
import http.server
import json
import subprocess
import sys
import tarfile
import threading

import numpy as np
import pytest
import tifffile
import torch
from scipy import ndimage

from scrollread import cli, find, get, move, nets, pictures, read, score
from scrollread import volume as vol
from scrollread.maps import Map
from scrollread.scan import Atlas, Files, Line, Scan
from scrollread.surface import Surface, axis_of, connected, cubes_near, cut, fitted, inward, prepared

ANGLES = np.arange(1, 3.5, 4 / 30)  # two fifths of a winding


@pytest.fixture
def volume(tmp_path):
    """A small smooth volume as an OME-Zarr of 32-voxel cubes, one of which is not stored."""
    random = np.random.default_rng(0)
    data = ndimage.zoom(random.random((13, 13, 13)), 8, order=3)[:96, :96, :96]
    data = (40 + 170 * (data - data.min()) / np.ptp(data)).round().astype(np.uint8)
    data[64:, 64:, 64:] = 0
    root = tmp_path / "scan.zarr" / "0"
    root.mkdir(parents=True)
    meta = dict(zarr_format=2, shape=[96] * 3, chunks=[32] * 3, dtype="|u1", order="C", fill_value=0)
    meta.update(compressor=None, filters=None, dimension_separator="/")
    (root / ".zarray").write_text(json.dumps(meta))
    for i, j, k in np.ndindex(3, 3, 3):
        piece = data[32 * i : 32 * i + 32, 32 * j : 32 * j + 32, 32 * k : 32 * k + 32]
        if piece.any():
            file = root / str(i) / str(j) / str(k)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(piece.tobytes())
    return tmp_path / "scan.zarr", data


def roll(tmp_path, radius=30.0, rows=16, step=4.0, name="w001", angles=None, low=10):
    """A winding of a scroll that stands along z, a part of a cylinder around (48, 48): columns go around it."""
    angles = np.arange(0, 1.2 * np.pi, step / radius) if angles is None else angles
    z = low + step * np.arange(rows)
    folder = tmp_path / name
    folder.mkdir()
    around = dict(x=48 + radius * np.cos(angles), y=48 + radius * np.sin(angles))
    for axis in "xyz":
        grid = np.tile(around[axis], (rows, 1)) if axis in around else np.tile(z[:, None], (1, len(angles)))
        tifffile.imwrite(folder / f"{axis}.tif", grid.astype(np.float32))
    (folder / "meta.json").write_text(json.dumps(dict(format="tifxyz", scale=[1 / step, 1 / step])))
    return Surface(folder)


def test_look_up_is_trilinear(volume):
    root, data = volume
    scan = Scan(root, memory=32**3 * 64, processes=0)
    cubes = list(np.ndindex(3, 3, 3))
    scan.plan([cubes])
    assert scan.ask(0, 0)
    atlas = Atlas(scan, 40, device="cpu", quick=False)
    view = atlas.bring(cubes, scan.wait(0), [])
    places = np.random.default_rng(1).uniform(8, 86, (3, 500)).astype(np.float32)
    normal = np.zeros_like(places)
    normal[2] = 1
    found = view.planes(torch.from_numpy(places), torch.from_numpy(normal), [-2, 0, 3]).numpy()
    for k, offset in enumerate([-2, 0, 3]):
        z, y, x = places[2] + offset, places[1], places[0]
        want = ndimage.map_coordinates(data.astype(float), [z, y, x], order=1)
        assert np.abs(found[k] - np.clip(want, 1, 255)).max() <= 0.51
    scan.close()


def stored(root, data, edge=32):
    """Writes a volume as Zarr version 2 with cubes of this edge."""
    root.mkdir(parents=True)
    meta = dict(zarr_format=2, shape=data.shape, chunks=[edge] * 3, dtype="|u1", order="C", fill_value=0)
    meta.update(compressor=None, filters=None, dimension_separator=".")
    (root / ".zarray").write_text(json.dumps(meta))
    for place in np.ndindex(*(n // edge for n in data.shape)):
        part = data[tuple(slice(edge * k, edge * k + edge) for k in place)]
        (root / ".".join(map(str, place))).write_bytes(part.tobytes())


@pytest.mark.parametrize("codec", [None, "vc-delta3d"])
def test_many_cubes_in_one_file(volume, tmp_path, codec):
    """The format of the newest scans: Zarr version 3, small cubes in files with an index at the end."""
    data, piece, across = volume[1], 16, 4
    pack = bytes
    if codec:
        module = pytest.importorskip("vc_delta3d")
        pack = lambda voxels: bytes(module.Delta3D().encode(np.frombuffer(voxels, np.uint8).reshape((piece,) * 3)))
    inner = [dict(name="bytes")] + [dict(name=codec)] * bool(codec)
    shard = dict(
        name="sharding_indexed", configuration=dict(chunk_shape=[piece] * 3, codecs=inner, index_location="end")
    )
    grid = dict(name="regular", configuration=dict(chunk_shape=[piece * across] * 3))
    root = tmp_path / "new.zarr" / "0"
    root.mkdir(parents=True)
    meta = dict(zarr_format=3, node_type="array", shape=[96] * 3, data_type="uint8", chunk_grid=grid, codecs=[shard])
    (root / "zarr.json").write_text(json.dumps(meta))
    held = np.pad(data, ((0, 32),) * 3)
    for place in np.ndindex(2, 2, 2):
        parts, index, start = [], np.full((across,) * 3 + (2,), 2**64 - 1, "<u8"), 0
        for small in np.ndindex(*(across,) * 3):
            low = [(p * across + s) * piece for p, s in zip(place, small)]
            voxels = held[tuple(slice(a, a + piece) for a in low)]
            if voxels.any():
                parts.append(pack(voxels.tobytes()))
                index[small] = start, len(parts[-1])
                start += len(parts[-1])
        if parts:
            file = root / "c" / str(place[0]) / str(place[1]) / str(place[2])
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"".join(parts) + index.tobytes() + bytes(4))
    files = Files(f"{root}/", edge=32)
    assert files.edge == 32 and files.shape == (96, 96, 96)
    line, out = Line(files.root), np.empty(32**3, np.uint8)
    for cube in np.ndindex(3, 3, 3):
        out[:] = 7
        files.cube(line, cube, out)
        assert (out.reshape(32, 32, 32) == data[tuple(slice(32 * k, 32 * k + 32) for k in cube)]).all()


def test_another_scan_of_the_same_scroll(tmp_path):
    """A volume that was turned, shifted, magnified and bent a little: every point is found again."""
    random = np.random.default_rng(4)
    fine = sum(ndimage.gaussian_filter(random.standard_normal((160,) * 3), w) * w**1.5 for w in (1.2, 2.5, 5))
    data = np.clip(110 + 60 * fine / fine.std(), 1, 255).round().astype(np.uint8)
    turn = move.turn(torch.tensor(np.radians([4.0, 1.0, -2.0]))).numpy() * 1.03
    shift = np.array([80, 80, 80]) - turn @ np.array([80, 80, 80]) + [2.5, -3.2, 1.4]
    bent = lambda p: 1.5 * np.sin(p[..., :1] / 40) * np.array([0, 1, -1])
    # where the voxels of the new volume come from: the way back, found by going there and correcting
    places = np.stack(np.meshgrid(*[np.arange(160.0)] * 3, indexing="ij"), -1)
    back = (places - shift) @ np.linalg.inv(turn).T
    for _ in range(4):
        back = (places - shift - bent(back)) @ np.linalg.inv(turn).T
    new = ndimage.map_coordinates(data.astype(np.float32), np.moveaxis(back, -1, 0), order=1)
    stored(tmp_path / "old.zarr" / "0", data)
    stored(tmp_path / "new.zarr" / "0", new.round().astype(np.uint8))
    start = move.Move(turn, shift + [1.0, -1.5, 0.8])
    with move.ThreadPoolExecutor(4) as pool:
        pair = [move.Volume(tmp_path / f"{name}.zarr", 0, pool) for name in ("old", "new")]
        nodes = np.stack(np.meshgrid(*[np.arange(40, 121, 16)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
        start.apart = 16
        found, share, moved = move.finer(*pair, start, nodes, side=24, device="cpu")
    assert share > 0.9 and moved.max() < 0.2
    test = random.uniform(48, 112, (300, 3))
    want = test @ turn.T + shift + bent(test)
    assert np.abs(found(test) - want).max() < 0.4 and abs(found.scale - 1.03) < 1e-6
    found.save(tmp_path / "move.npz")
    assert np.abs(move.Move.load(tmp_path / "move.npz")(test) - found(test)).max() < 1e-6
    plain = move.Move(turn, shift)
    plain.save(tmp_path / "plain.npz")
    assert np.abs(move.Move.load(tmp_path / "plain.npz")(test) - (test @ turn.T + shift)).max() < 1e-9
    surface = roll(tmp_path, name="w009")
    points = surface.points[..., ::-1].astype(float)
    plain.surface(surface, 1.03)
    assert (
        np.abs(surface.points[..., ::-1] - (points @ turn.T + shift)).max() < 1e-3
        and abs(surface.step - 4 * 1.03) < 1e-6
    )


def test_whole_volumes_are_laid_over_each_other():
    random, side = np.random.default_rng(6), 72
    grid = np.stack(np.meshgrid(*[np.arange(side) - side / 2] * 3, indexing="ij"), -1)
    inside = np.hypot(grid[..., 1] / 26, grid[..., 2] / 20) < 1  # a flattened scroll
    waves = ndimage.gaussian_filter(random.standard_normal((side,) * 3), 2.5)
    old = np.where(inside, 120 + 50 * waves / waves.std(), 0).clip(0, 255).astype(np.uint8)
    turn = move.turn(torch.tensor(np.radians([137.0, 0.5, -1.0]))).numpy() * 1.04
    shift = np.full(3, side / 2) - turn @ np.full(3, side / 2) + [1.0, -2.0, 0.6]
    places = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1)
    back = (places - shift) @ np.linalg.inv(turn).T
    new = ndimage.map_coordinates(old.astype(np.float32), np.moveaxis(back, -1, 0), order=1).astype(np.uint8)
    matrix, moved, alike = move.rough(old, new, 1.04, device="cpu")
    test = random.uniform(20, 52, (100, 3))
    assert alike > 0.9 and np.abs((test @ matrix.T + moved) - (test @ turn.T + shift)).max() < 0.5


def test_scans_that_cannot_be_read_are_refused(tmp_path):
    root = tmp_path / "scan.zarr" / "0"
    stored(root, np.ones((64, 64, 64), np.uint8))
    meta = json.loads((root / ".zarray").read_text())
    Files(f"{root}/")
    wrong = [dict(chunks=[96] * 3), dict(dtype="<u2"), dict(chunks=[32, 32, 16]), dict(shape=[1, 64, 64, 64])]
    for part in (*wrong, dict(order="F"), dict(filters=[dict(id="delta", dtype="|u1")])):
        (root / ".zarray").write_text(json.dumps(dict(meta, **part)))
        with pytest.raises(ValueError, match="8-bit"):
            Files(f"{root}/")
    (root / ".zarray").unlink()
    grid = dict(name="regular", configuration=dict(chunk_shape=[32] * 3))
    plain = dict(zarr_format=3, shape=[64] * 3, data_type="uint8", chunk_grid=grid, codecs=[dict(name="bytes")])
    (root / "zarr.json").write_text(json.dumps(plain))
    with pytest.raises(ValueError, match="shards"):
        Files(f"{root}/")


def test_a_disk_that_is_gone_is_not_air(volume):
    root, data = volume
    line = Line(f"{root}/0/")
    assert line.get("2/2/2") is None and len(line.get("0/0/0")) == 32**3
    root.rename(root.with_name("gone.zarr"))
    with pytest.raises(OSError, match="not there any more"):
        line.get("0/0/0")


def test_a_scan_behind_a_proxy(monkeypatch):
    asked = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        protocol_version, log_message = "HTTP/1.1", lambda *a: None

        def do_CONNECT(self):
            asked.append((self.path, self.headers["Proxy-Authorization"]))
            self.send_response(200)
            self.end_headers()
            self.close_connection = False  # older versions of Python ask in HTTP/1.0

        def do_GET(self):  # inside of the tunnel, in place of the server
            data = b"voxels" if self.path == "/scan/0/1.2.3" else b""
            self.send_response(200 if data else 404)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("http_proxy", f"http://me:s%40y@127.0.0.1:{server.server_port}")
    line = Line("http://scans.example/scan/0/")
    assert line.get("1.2.3") == b"voxels" and line.get("4.5.6") is None and line.get("1.2.3") == b"voxels"
    assert asked == [("scans.example:80", "Basic bWU6c0B5")]
    server.shutdown()


@pytest.mark.skipif(sys.platform != "linux", reason="only there are the cubes fetched by processes of their own")
def test_the_program_ends_after_an_error(volume):
    """A queue of jobs that nobody takes any more must not hold it."""
    code = f"""
from scrollread.scan import Scan
scan = Scan({str(volume[0])!r}, memory=0, processes=2)
for k in range(50000):
    scan.jobs.put((0, (0, 0, k)))
raise SystemExit("an error")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "an error" in done.stderr


def test_levels_that_are_not_stored(tmp_path):
    data = np.random.default_rng(2).integers(0, 256, (66, 70, 64), dtype=np.uint8)
    held = np.pad(data, ((0, 62), (0, 58), (0, 64)))
    stored(tmp_path / "scan.zarr" / "2", held)
    meta = json.loads((tmp_path / "scan.zarr" / "2" / ".zarray").read_text())
    (tmp_path / "scan.zarr" / "2" / ".zarray").write_text(json.dumps(dict(meta, shape=data.shape)))
    want = data[:64, :68].reshape(16, 4, 17, 4, 16, 4).mean((1, 3, 5)).round()
    with move.ThreadPoolExecutor(4) as pool:
        coarse = move.Volume(tmp_path / "scan.zarr", 2, pool, base=2)  # level 4, of which only level 2 is stored
        part = coarse.box((3, -2, 5), (9, 4, 20))
        assert coarse.shape == want.shape and np.abs(part[:, 2:, :11] - want[3:9, :4, 5:]).max() <= 1
        assert (part[:, :2] == 0).all() and (part[..., 11:] == 0).all()
        assert np.abs(move.whole(tmp_path / "scan.zarr", 0, 4, pool, rows=5) - want).max() <= 1
        with pytest.raises(FileNotFoundError):
            move.Volume(tmp_path / "scan.zarr", 1, pool)


def test_scan_makes_room(volume):
    root, data = volume
    scan = Scan(root, memory=0, processes=0)  # the least there is: 64 cubes
    scan.slots, scan.free = 9, scan.free[:9]
    groups = [[(i, j, k) for j in range(3) for k in range(3)] for i in (0, 1, 2, 0)]
    scan.plan(groups)
    for number, group in enumerate(groups):
        assert scan.ask(number, number)
        for cube, slot in zip(group, scan.wait(number)):
            i, j, k = (32 * n for n in cube)
            assert (scan.room[slot].reshape(32, 32, 32) == data[i : i + 32, j : j + 32, k : k + 32]).all()
    scan.close()


def test_normals_point_to_the_axis(tmp_path):
    outer, inner = roll(tmp_path, 30, name="w002"), roll(tmp_path, 20, name="w001")
    signs, unsure = inward([inner, outer], small=0)
    assert signs[0] == signs[1] and not unsure
    # pieces that go only a part of the way round, with their grids turned one way or the other
    part, other = (roll(tmp_path, 30, name=n, angles=a) for n, a in (("a", ANGLES), ("b", ANGLES[::-1])))
    assert inward([part, other], small=0) == ([signs[1], -signs[1]], [])
    # a small one that seems to be turned the other way follows the others
    assert inward([outer, other], small=other.there.sum() * other.step**2 + 1) == ([signs[1]] * 2, [])
    # the bend of a flat one does not tell where the axis is, but a point on the axis does
    flat = roll(tmp_path, 1e6, name="flat", angles=np.arange(-10, 10) * 4e-6)
    assert inward([flat], small=0)[1] == ["flat"]
    here, there = (axis_of([], [(0, 48, x), (99, 48, x)]) for x in (48, 2e6))
    assert inward([flat], here, 0) == ([signs[1]], []) and inward([flat], there, 0) == ([-signs[1]], [])
    layers, middle, y, x = prepared(outer, signs[1], (8, 24, 8, 24), 1.0)
    points = layers[0, :3].numpy() + middle[:, None, None]
    toward = 48 - points[:2]
    toward /= np.linalg.norm(toward, axis=0)
    assert ((toward * layers[0, 3:5].numpy()).sum(0) > 0.99).all()


def test_cut_follows_the_surface(volume, tmp_path):
    root, data = volume
    surface = roll(tmp_path)
    scan = Scan(root, memory=32**3 * 64, processes=0)
    cubes = sorted(cubes_near(surface.points, surface.there, 8, scan))
    beyond = cubes_near(surface.points + np.float32([0, 0, 90]), surface.there, 8, scan)  # it goes on beyond the end
    assert beyond and all(0 <= n < m for cube in beyond for n, m in zip(cube, scan.grid))
    scan.plan([cubes])
    scan.ask(0, 0)
    view = Atlas(scan, 40, device="cpu", quick=False).bring(cubes, scan.wait(0), [])
    planes, papyrus = cut(prepared(surface, 1, (0, 60, 0, 60), 1.0), 1.0, [-1, 0, 1], view)
    assert papyrus[4:50, 4:50].all()
    z, turn = 10 + np.arange(4, 50), np.arange(4, 50) / 30  # rows and columns are one voxel apart
    zz, tt = np.meshgrid(z, turn, indexing="ij")
    radius = 30 - 4**2 / (2 * 30)  # the smoothing of the nodes draws a bent sheet inward by this little
    want = ndimage.map_coordinates(
        data.astype(float), [zz, 48 + radius * np.sin(tt), 48 + radius * np.cos(tt)], order=1
    )
    away = np.abs(planes[1, 4:50, 4:50].numpy() - want)
    assert away.mean() < 1 and away.max() < 5
    surface.points[..., 2] += 50  # its upper half lies beyond the end of the scan
    papyrus = cut(prepared(surface, 1, (0, 60, 0, 60), 1.0), 1.0, [-1, 0, 1], view)[1]
    assert papyrus[4:35, 4:50].all() and not papyrus[36:].any()
    scan.close()


def test_a_plane_goes_on_straight_beside_a_hole():
    rows, columns = np.meshgrid(np.arange(30.0), np.arange(30.0), indexing="ij")
    points = np.stack([columns * 18, 7 * rows + 900, rows * 16 + 0.3 * columns], -1).astype(np.float32)
    there = np.ones((30, 30), bool)
    there[10:20, 12:16] = False
    there[:, 27:] = False
    broken = np.where(there[..., None], points, np.nan)
    found, normal = fitted(broken, there)
    want = np.cross([18, 0, 0.3], [0, 7, 16])
    assert np.abs(found - points)[9:21, 11:17].max() < 2.5 and np.abs(found - points)[there].max() < 1.5
    assert (normal[:, :29] @ (want / np.linalg.norm(want)) > 0.999).all()


def test_torn_sheet():
    points = np.stack(np.meshgrid(np.arange(20.0), np.arange(10.0)), -1)
    points = np.concatenate([points, np.zeros((10, 20, 1))], -1)
    points[:, 12:, 2] = 9  # the sheet goes on somewhere else
    there = connected(points, 1.0)
    assert there[:, :11].all() and there[:, 13:].all() and not there[:, 11:13].any()


def test_tables_are_the_scaling_of_the_readers():
    blocks = torch.randint(20, 200, (3, 4, 50, 60), dtype=torch.uint8)
    blocks[1] //= 3
    table = nets.tables(nets.histograms(blocks).sum(1))
    for block, scaled in zip(blocks.numpy(), table):
        values = block.astype(np.float64)
        low, middle, high = np.percentile(values, [1, 50, 99])
        held = np.clip(values, low, high)
        want = (held - middle) / (1.4826 * np.median(np.abs(held - middle)))
        assert np.abs(scaled.numpy()[block] - want).max() < 1e-4


def test_the_quick_norm_is_the_plain_one():
    for plain, shape in ((torch.nn.InstanceNorm2d, (2, 4, 30, 20)), (torch.nn.InstanceNorm3d, (2, 4, 5, 30, 20))):
        plain = plain(4, affine=True)
        torch.nn.init.uniform_(plain.weight), torch.nn.init.uniform_(plain.bias)
        values = 3 * torch.rand(shape) + 1
        assert torch.allclose(nets.Norm(plain)(values), plain(values), atol=1e-5)


def test_seams_give_one_blended_picture():
    """Windows that reach over the tiles add up as if the whole picture had been blended at once."""
    core, rim, random = 16, 4, np.random.default_rng(3)
    places = [(0, i, j) for i in range(3) for j in range(4) if (i, j) != (1, 2)]
    whole, share = (
        np.zeros((1, 3 * core + 2 * rim, 4 * core + 2 * rim)),
        np.zeros((3 * core + 2 * rim, 4 * core + 2 * rim)),
    )
    tiles = {}
    for place in places:
        _, i, j = place
        weight = random.uniform(0.1, 1, (core + 2 * rim,) * 2)
        value = random.random((1, core + 2 * rim, core + 2 * rim)) * weight
        tiles[place] = value.astype(np.float32), weight.astype(np.float32)
        box = slice(i * core, (i + 1) * core + 2 * rim), slice(j * core, (j + 1) * core + 2 * rim)
        whole[(slice(None), *box)] += value
        share[box] += weight
    whole /= np.maximum(share, 1e-9)
    empty = (0, 1, 2)
    seams, found = read.Seams([*places, empty], core, rim), {}
    for k in random.permutation(len(places) + 1):
        done = seams.add(empty) if k == len(places) else seams.add(places[k], *tiles[places[k]], rest=k)
        found.update({place: picture for place, picture, _ in done})
    assert sorted(found) == sorted(places) and not seams.waiting
    empty, half = np.zeros((1, 24, 24), np.float32), np.ones((24, 24), np.float32)
    half[:, 14:] = 0  # no window there
    [(_, picture, _)] = read.Seams([(0, 0, 0)], core, rim).add((0, 0, 0), empty, half)
    assert (picture[0, :, :10] == 0).all() and np.isnan(picture[0, :, 10:]).all()
    for (_, i, j), picture in found.items():
        box = slice(rim + i * core, rim + (i + 1) * core), slice(rim + j * core, rim + (j + 1) * core)
        assert np.abs(picture - whole[(slice(None), *box)]).max() < 1e-5


def test_a_tile_is_read_whole_or_not_at_all(tmp_path):
    """Heights choose tiles. A window that is left out of a tile would never be read later: the tile counts as done."""
    surface = roll(tmp_path, radius=2000.0, rows=520, step=16.0)
    per, stride = 16.0, read.STRIDE  # a tile has 64 by 64 nodes
    whole = {t[1:3]: t.cells for t in read.tiles(surface, 0, per, stride)}
    last = max(whole)
    assert last[0] == 8 and all(len(cells) == 4 for place, cells in whole.items() if max(np.subtract(place, last)) < 0)
    surface.chosen = (surface.points[..., 2] > 10 + 16 * 100) & (surface.points[..., 2] < 10 + 16 * 130)
    some = {t[1:3]: t.cells for t in read.tiles(surface, 0, per, stride)}
    assert {row for row, _ in some} == {1, 2} and all(whole[place] == cells for place, cells in some.items())
    assert surface.area(10.0) == pytest.approx(surface.there[101:130].sum() * 0.016**2)


def test_surfaces_of_different_grids_are_read_together(volume, tmp_path, monkeypatch):
    """Every tile gets the cubes it needs, whatever the distance between the nodes of its surface."""
    monkeypatch.setattr(nets, "SIDE", 20)
    root, _ = volume
    scan = Scan(root, memory=0, processes=0)
    surfaces = [roll(tmp_path, 30, rows=n, step=s, name=f"s{n}") for n, s in ((16, 4.0), (31, 2.0), (61, 1.0))]
    per, reach = [s.step for s in surfaces], 3
    found = [t for k, s in enumerate(surfaces) for t in read.tiles(s, k, per[k], 16)]
    with read.ThreadPoolExecutor(2) as pool:
        groups = read.grouped(found, surfaces, per, 16, reach, scan, 8, pool)
    assert sorted(t for group, _ in groups for t in group) == sorted(found) and len(groups) > 1
    for group, cubes in groups:
        for tile in group:
            surface, span = surfaces[tile.surface], read.CELLS * 16 / per[tile.surface]
            box = tuple(slice(int(k * span), int((k + 1) * span) + 1) for k in (tile.row, tile.column))
            assert cubes_near(surface.points[box], surface.there[box], reach, scan) <= set(cubes)
    scan.close()


def middle(planes, table):
    """In place of a network: the ink is the grey value of the middle plane."""
    return planes[:, nets.PLANES // 2].float() / 255


def test_a_reading_from_end_to_end(volume, tmp_path, monkeypatch):
    monkeypatch.setattr(nets, "SIDE", 40)
    root, data = volume
    surfaces = [roll(tmp_path, r, name=f"w{r}") for r in (24, 28, 32)]

    def run(out, surfaces=surfaces, most=2000, depth=0, **options):
        scan = Scan(root, memory=0, processes=0)
        options = dict(join=cli.mean_of_odds, batch=3, quick=False, device="cpu", say=lambda *a, **k: None) | options
        passes = [read.Pass("one", depth, 1)]
        given = scan, nets.UM, surfaces, inward(surfaces)[0], dict(one=middle), passes, tmp_path / out
        area = read.read(*given, 32, most, **options)
        scan.close()
        return area, {f"{f.parent.name} {f.name}": Map(f).read() for f in (tmp_path / out).glob("*/*") if f.is_dir()}

    area, whole = run("whole")
    assert sorted(whole) == [f"w{r} {kind}" for r in (24, 28, 32) for kind in ("ink", "papyrus")]
    assert area == pytest.approx(sum((v > 0).sum() for k, v in whole.items() if "ink" in k) * (2 * nets.UM * 1e-4) ** 2)
    for r in (24, 28, 32):
        ink, papyrus = whole[f"w{r} ink"], whole[f"w{r} papyrus"]
        assert ink.shape[0] == 32 and ((ink > 0) == (papyrus > 0)).all() and (ink > 0).mean() > 0.6
        rows, columns = np.nonzero(ink[4:26, 4:40])  # two voxels for a pixel, the first between 0 and 1
        z, turn, radius = 10 + 2 * rows + 8.5, (2 * columns + 8.5) / r, r - 4**2 / (2 * r)
        want = ndimage.map_coordinates(data * 1.0, [z, 48 + radius * np.sin(turn), 48 + radius * np.cos(turn)], order=1)
        assert np.abs(ink[4:26, 4:40][rows, columns] - 1 - want * 254 / 255).mean() < 1.5
    for name, most in (("small groups", 12), ("some first", 2000)):  # in other groups; stopped and taken up again
        if name == "some first":
            surfaces[0].wanted, surfaces[1].chosen = surfaces[0].there & False, surfaces[1].points[..., 0] < 30
            assert 0 < run(name)[0] < area
            surfaces[0].wanted, surfaces[1].chosen = surfaces[0].there, None
        again = run(name, most=most)[1]
        assert again.keys() == whole.keys() and all(np.abs(again[k] - 1.0 * whole[k]).max() <= 1 for k in whole)
    assert run("whole")[0] == 0  # nothing is left to be read
    with pytest.raises(ValueError, match="another way"):
        run("whole", depth=2)
    sure = np.zeros(surfaces[0].there.shape, np.uint8)
    sure[:, :8] = 90  # the first of the windows
    tifffile.imwrite(surfaces[0].folder / "confidence.tif", sure)
    ink = run("sure", [Surface(surfaces[0].folder, least=50)])[1]["w24 ink"]
    assert (ink[2:28, :16] > 0).all() and (ink[:, 19:] == 0).all()


def test_the_command_that_reads(volume, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "SCROLLS", dict(cli.SCROLLS))
    monkeypatch.setattr(nets, "load", lambda file, device, quick: middle)
    root, _ = volume
    (tmp_path / "surfaces").mkdir()
    roll(tmp_path / "surfaces", 24, name="w001"), roll(tmp_path / "surfaces", 28, name="w002")
    mine = dict(mine=dict(scan=str(root), level=0, um=100.0, spiral="CW"))
    (tmp_path / "mine.json").write_text("\ufeff" + json.dumps(mine), encoding="utf8")  # as some editors save it
    (tmp_path / "argus-v3.pth").touch()
    common = ["read", str(tmp_path / "mine.json"), str(tmp_path / "surfaces"), str(tmp_path / "out")]
    common += ["--models", str(tmp_path), "--device", "cpu", "--batch", "1", "--memory", "0"]
    with pytest.raises(SystemExit, match="rectina-m6.pth is not there"):
        cli.main(common)
    cli.main([*common, "--passes", "argus-v3:0", "--windings", "2", "2"])
    assert "done: " in capsys.readouterr().out and not (tmp_path / "out" / "w001").exists()
    assert (Map(tmp_path / "out" / "w002" / "ink").read() > 0).mean() > 0.2
    for other in (["--passes", "argus-v3:4"], ["--least", "20"], ["--surface-level", "1"]):
        with pytest.raises(SystemExit, match="another " + dict(p="passes", l="least", s="finer")[other[0][2]]):
            cli.main([*common, "--passes", "argus-v3:0", *other])
    for wrong in (["--scan", "sharper"], ["--move", "move.npz"], ["--passes", "argus-v3"]):
        with pytest.raises(SystemExit):
            cli.main([*common, *wrong])
    assert json.loads((tmp_path / "out" / "about.json").read_text())["scroll"] == "mine"
    with pytest.raises(SystemExit, match="nothing is chosen; there are w001 to w002, at heights from 10 to 70"):
        cli.main([*common, "--passes", "argus-v3:0", "--windings", "7", "9"])
    roll(tmp_path, 300, name="finer", low=200)
    common[2:4] = [str(tmp_path / "finer"), str(tmp_path / "other")]
    with pytest.raises(SystemExit, match="100% of what was chosen lies outside of the scan.*--surface-level"):
        cli.main([*common, "--passes", "argus-v3:0"])


def test_the_order_of_the_points_on_the_axis_does_not_matter():
    points = [(10, 40, 50), (50, 44, 48), (90, 60, 40)]
    for height in (10, 30, 70, 90):
        assert axis_of([], points[::-1])(height) == axis_of([], points)(height)


def test_map(tmp_path):
    random = np.random.default_rng(5)
    picture = random.integers(1, 256, (64, 96), dtype=np.uint8)
    here = Map(tmp_path / "ink", (64, 96), 32, dict(um=17.28))
    for i, j in np.ndindex(2, 3):
        if (i, j) != (1, 1):
            here.write(i, j, picture[32 * i : 32 * i + 32, 32 * j : 32 * j + 32])
    picture[32:, 32:64] = 0
    again = Map(tmp_path / "ink")
    assert (again.read() == picture).all() and (again.read(10, 50, 20, 90) == picture[10:50, 20:90]).all()
    small = picture.reshape(16, 4, 24, 4).astype(float).mean((1, 3))
    assert np.abs(again.read(every=4) - small).max() <= 0.51
    assert again.about["um"] == 17.28 and again.has(0, 2) and not again.has(1, 1)
    (tmp_path / "ink" / "0.1").write_bytes(b"")
    with pytest.raises(ValueError, match="0.1 is damaged"):
        again.read()


def test_measure():
    random = np.random.default_rng(7)
    ink = random.random(20000) < 0.2
    value = np.clip(random.normal(0.3 + 0.2 * ink, 0.1), 0, 1)
    metrics = pytest.importorskip("sklearn.metrics")
    roc, ap, false = score.measure(value, ink)
    assert abs(roc - metrics.roc_auc_score(ink, value)) < 1e-3
    assert abs(ap - metrics.average_precision_score(ink, value)) < 2e-3
    assert abs(false - (value[~ink] >= np.quantile(value[ink], 0.2)).mean()) < 5e-3


def test_locate_finds_the_place_on_the_right_winding(tmp_path):
    surfaces = [roll(tmp_path, r, name=f"w{r}") for r in (18, 24, 30)]
    z, turn = np.random.default_rng(2).uniform([14, 0.3], [60, 3], (200, 2)).T
    radius = 24.6
    points = np.stack([48 + radius * np.cos(turn), 48 + radius * np.sin(turn), z], 1)
    number, row, column, away = score.locate(points, surfaces, near=3)
    assert (number == 1).all() and np.abs(away - 0.6).max() < 0.25
    assert np.abs(row - (z - 10) / 4).max() < 0.05 and np.abs(column - turn * 24 / 4).max() < 0.15


def test_pictures_are_turned_the_way_the_text_is_read(tmp_path):
    picture, turned = np.arange(6).reshape(2, 3), lambda **about: picture[pictures.turned(about, spiral)].tolist()
    spiral = "ACW"
    assert turned(inward=1, down=1) == [[2, 1, 0], [5, 4, 3]] and turned(inward=-1, down=1) == [[0, 1, 2], [3, 4, 5]]
    spiral = "CW"
    assert turned(inward=-1, down=1) == [[5, 4, 3], [2, 1, 0]] and turned(inward=-1, down=-1) == [[0, 1, 2], [3, 4, 5]]
    # however the grid of one surface is turned, its picture is the same
    surface = roll(tmp_path)
    seen = np.arange(surface.there.size).reshape(surface.there.shape)
    want = None
    for rows, columns in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        folder = tmp_path / f"grid{rows}{columns}"
        folder.mkdir()
        (folder / "meta.json").write_bytes((surface.folder / "meta.json").read_bytes())
        for name in "xyz":
            tifffile.imwrite(folder / f"{name}.tif", tifffile.imread(surface.folder / f"{name}.tif")[::rows, ::columns])
        one = Surface(folder)
        assert one.down == rows
        found = seen[::rows, ::columns][pictures.turned(dict(inward=inward([one])[0][0], down=one.down), spiral)]
        want = found if want is None else want
        assert (found == want).all()


def test_passes():
    assert cli.parse_pass("argus-v3:4") == read.Pass("argus-v3", 4, 1)
    assert cli.parse_pass("rectina-m6:-2r") == read.Pass("rectina-m6", -2, -1)


def written(tmp_path):
    """A made-up reading of one winding: three lines of eight letters on papyrus that is otherwise clean. As on real
    papyrus the letters do not stand below each other, else they would form rows along the scroll too.
    """
    cv2 = pytest.importorskip("cv2")
    picture = np.full((1024, 2048), 30, np.uint8)
    for k, shift in enumerate((0, 75, 20)):
        for i, letter in enumerate("AENHKTSX"):
            place = 480 + 150 * i + shift, 300 + 260 * k
            cv2.putText(picture, letter, place, cv2.FONT_HERSHEY_SIMPLEX, 4.8, 240, 22)
    about = dict(um=17.28, pixels_per_node=9.0, nodes=[110, 225], inward=1, down=1)
    here = Map(tmp_path / "reading" / "w007" / "ink", picture.shape, 512, about)
    paper = Map(tmp_path / "reading" / "w007" / "papyrus", picture.shape, 512, about)
    for i, j in np.ndindex(2, 4):
        here.write(i, j, picture[512 * i : 512 * i + 512, 512 * j : 512 * j + 512])
        paper.write(i, j, np.full((512, 512), 120, np.uint8))
    (tmp_path / "reading" / "about.json").write_text(json.dumps(dict(spiral="ACW")))
    return tmp_path / "reading", picture


def test_rows_of_letters_are_found(tmp_path):
    reading, picture = written(tmp_path)
    small, mm = Map(reading / "w007" / "ink").read(every=8), 0.13824
    assert len(find.shapes(small, mm)) >= 18
    best = find.places(small, mm)[0]
    assert best["score"] > 6 and best["lines"] >= 2 and 20 < best["row"] < 110 and 60 < best["column"] < 215
    assert best["score"] > 2 * max([p["score"] for p in find.places(small.T, mm)], default=0)
    assert not find.places(np.full((100, 100), 30, np.uint8), mm)


def test_draw_and_export(tmp_path):
    reading, picture = written(tmp_path)
    cli.main(["draw", str(reading), str(tmp_path / "pictures"), "--every", "4"])
    cli.main(["export", str(reading), str(tmp_path / "tiffs")])
    cv2 = pytest.importorskip("cv2")
    drawn = cv2.imdecode(np.fromfile(tmp_path / "pictures" / "w007.png", np.uint8), cv2.IMREAD_GRAYSCALE)
    small = picture.reshape(256, 4, 512, 4).mean((1, 3))[:, ::-1]  # this scroll is read against the columns
    assert drawn.shape == small.shape and np.corrcoef(drawn.ravel(), small.ravel())[0, 1] < -0.95
    with tifffile.TiffFile(tmp_path / "tiffs" / "w007.tif") as file:
        assert (file.asarray() == picture[:990, :2025]).all()


def test_one_place(tmp_path):
    cv2 = pytest.importorskip("cv2")
    reading, picture = written(tmp_path)
    surface = tmp_path / "surfaces" / "w007"
    surface.mkdir(parents=True)
    y, x = np.mgrid[:110, :225].astype(np.float32)
    for name, values in zip("xyz", (x + 1000, np.full_like(x, 5), y + 3000)):
        tifffile.imwrite(surface / f"{name}.tif", values)
    cli.main(["find", str(reading), str(tmp_path / "found"), "--surfaces", str(surface.parent), "--count", "2"])
    best = json.loads((tmp_path / "found" / "places.json").read_text())[0]
    assert best["winding"] == "w007" and 20 < best["row"] < 100 and 50 < best["column"] < 185
    assert best["xyz"] == [best["column"] + 1000, 5, best["row"] + 3000]
    cli.main(["find", str(reading), str(tmp_path / "found"), "--surfaces", str(surface), "--count", "1"])
    assert json.loads((tmp_path / "found" / "places.json").read_text())[0] == best  # the folder of one surface
    cli.main(["draw", str(reading), str(tmp_path / "one"), "--place", "w007", "50", "100", "--size", "10"])
    drawn = cv2.imdecode(np.fromfile(tmp_path / "one" / "w007-50-100.png", np.uint8), cv2.IMREAD_GRAYSCALE)
    side = 2 * round(5000 / 17.28)
    part = picture[450 - side // 2 : 450 + side // 2, 900 - side // 2 : 900 + side // 2][:, ::-1]
    assert drawn.shape == (side + 58, 2 * side) and (drawn[side + 25, 10 : 10 + 579] == 0).all()
    assert np.corrcoef(drawn[:side, :side].ravel(), part.ravel())[0, 1] < -0.95
    with pytest.raises(SystemExit, match="nothing was read there"):
        cli.main(["draw", str(reading), str(tmp_path / "one"), "--place", "w007", "5000", "100"])


@pytest.mark.parametrize("over", [0, 5, -8])
def test_the_whole_scroll_in_one_picture(tmp_path, over):
    """over: nodes for which the inner winding begins before the outer one ends; or that are torn off between them"""
    cv2 = pytest.importorskip("cv2")
    reading, folder, angles = tmp_path / "reading", tmp_path / "surfaces", [0.0]
    folder.mkdir()
    while angles[-1] < 4 * np.pi:  # a spiral of two windings, with nodes 4 voxels apart
        angles.append(angles[-1] + 4 / (12 + 2.5 * angles[-1]))
    angles = np.array(angles)
    outer, every = angles > 2 * np.pi, len(angles)
    inner = angles[: every - outer.sum() + max(over, 0)]
    for name, part, low, ink in (("w001", inner, 10, 250), ("w002", angles[outer][max(-over, 0) :], 30, 100)):
        surface = roll(folder, 12 + 2.5 * part, name=name, angles=part, low=low)
        shape = tuple(-(-8 * n // 64) * 64 for n in surface.there.shape)
        for kind in ("ink", "papyrus"):
            here = Map(reading / name / kind, shape, 64, dict(um=17.28, pixels_per_node=8.0, inward=1, down=1))
            for i, j in np.ndindex(shape[0] // 64, shape[1] // 64):
                here.write(i, j, np.full((64, 64), ink, np.uint8))
    (reading / "about.json").write_text(json.dumps(dict(scroll="mine", spiral="ACW", finer=0)))
    for wide in (500, 60):  # one pixel for a node of the grid
        file = tmp_path / f"{wide}.png"
        cli.main(["whole", str(reading), str(folder), str(file), "--every", "8", "--wide", str(wide)])
        picture = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert picture.shape == ((21 + 24) * -(-every // wide), wide)
        one, end = np.concatenate(np.split(picture, len(picture) // 45), 1)[:21], outer.sum()
        first, end = (end - over, end) if over >= 0 else (end, end + over)  # the inner one begins, the outer one ends
        assert (one[5:, : min(first, end)] == 161).all() and (one[:16, first:every] == 0).all()  # the outer one lower
        assert (one[:5, :first] == 255).all() and (one[16:, first:end] == 161).all()
        assert (one[16:, end:] == 255).all() and (one[:, every:] == 255).all() and (one[:, end:first] == 255).all()


def test_own_scrolls_and_surfaces(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "SCROLLS", dict(cli.SCROLLS))
    (tmp_path / "scan.zarr").mkdir()
    mine = dict(scan=str(tmp_path / "scan.zarr"), level=2, um=9.6, spiral=None)
    (tmp_path / "mine.json").write_text(json.dumps(dict(mine=mine)))
    assert cli.scroll_of(str(tmp_path / "mine.json")) == "mine"
    assert cli.scan_of("mine") == (str((tmp_path / "scan.zarr").resolve()), 2, 9.6)
    assert cli.scan_of("PHerc1447")[0].startswith("https://") and cli.scan_of("PHerc1447", "second")[2] == 8.139
    (tmp_path / "half.json").write_text(json.dumps(dict(half=dict(scan="x", level=2))))
    (tmp_path / "bad.json").write_text('{"bad": {"scan": "D:\\scan"')
    for wrong in ("PHerc9999", *(str(tmp_path / f"{name}.json") for name in ("half", "bad", "none"))):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.scroll_of(wrong)
    cli.SCROLLS["gone"] = dict(mine, scan=str(tmp_path / "gone.zarr"))
    with pytest.raises(SystemExit, match="there is no folder"):
        cli.scan_of("gone")
    for scroll, name in (("PHerc1447", "third"), ("PHerc1545", "sharper"), ("mine", "second")):
        with pytest.raises(SystemExit, match="is called " + name):
            cli.scan_of(scroll, name)
    roll(tmp_path, radius=60.0, rows=30, step=4.0)
    whole, one = cli.load(tmp_path)[0], cli.load(tmp_path / "w001", finer=2)
    assert len(one) == 1 and one[0].name == whole.name == "w001" and one[0].step == whole.step / 4 == 1
    np.testing.assert_allclose((one[0].points + 0.5) * 4, whole.points + 0.5, atol=1e-4)  # from corner to corner
    with pytest.raises(SystemExit):
        cli.load(tmp_path / "scan.zarr")


def test_downloads_are_checked(tmp_path, monkeypatch):
    (tmp_path / "net").write_bytes(b"weights")
    folder = tmp_path / "packed" / "PHerc9999" / "windings" / "w001"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}")
    with tarfile.open(tmp_path / "PHerc9999-windings.tar.xz", "w:xz") as packed:
        packed.add(tmp_path / "packed" / "PHerc9999", "PHerc9999")
    digest = lambda file: hashlib.sha256((tmp_path / file).read_bytes()).hexdigest()
    monkeypatch.setattr(get, "NETWORKS", {"net": ((tmp_path / "net").as_uri(), digest("net"))})
    monkeypatch.setattr(get, "SHEETWALK", tmp_path.as_uri() + "/")
    monkeypatch.setattr(get, "WINDINGS", {"PHerc9999": digest("PHerc9999-windings.tar.xz")})
    models, windings = get.get("PHerc9999", tmp_path / "data", say=lambda *a, **k: None)
    assert (models / "net.pth").read_bytes() == b"weights" and (windings / "w001" / "meta.json").exists()
    assert sorted(f.name for f in (tmp_path / "data").iterdir()) == ["PHerc9999", "models"]
    with pytest.raises(OSError, match="check sum"):
        get.fetch((tmp_path / "net").as_uri(), tmp_path / "bad", "0" * 64)
    assert not (tmp_path / "bad").exists() and not (tmp_path / "bad.part").exists()
    with pytest.raises(SystemExit):  # before anything is downloaded
        cli.main(["get", "PHerc0125", str(tmp_path / "none")])
    assert not (tmp_path / "none").exists()


def test_a_download_that_breaks_off_is_tried_again(tmp_path, monkeypatch):
    tries, data = [], bytes(range(256)) * 1000

    class Server(http.server.BaseHTTPRequestHandler):
        log_message = lambda *a: None

        def do_GET(self):
            tries.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data if len(tries) > 2 else data[:1000])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(get.time, "sleep", lambda seconds: None)
    address, digest = f"http://127.0.0.1:{server.server_port}/net", hashlib.sha256(data).hexdigest()
    assert get.fetch(address, tmp_path / "net", digest).read_bytes() == data and len(tries) == 3
    tries.clear()
    with pytest.raises(OSError, match="broke off"):
        get.fetch(address, tmp_path / "other", digest, tries=2)
    assert [f.name for f in tmp_path.iterdir()] == ["net"]
    server.shutdown()


def test_ink_in_the_frame_of_the_scan(tmp_path):
    surface = roll(
        tmp_path, radius=60.0, rows=30, step=4.0
    )  # around (48, 48), so the half with y > 48 is a half circle
    surface.points += np.float32([60, 20, 0])
    for level in range(3):
        stored(tmp_path / "scan.zarr" / str(level), np.zeros([256 // 2**level] * 3, np.uint8), 32)
        sets = [dict(path=str(k), coordinateTransformations=[dict(type="scale", scale=[2.0**k] * 3)]) for k in range(3)]
    (tmp_path / "scan.zarr" / ".zattrs").write_text(
        json.dumps(dict(multiscales=[dict(axes=list("zyx"), datasets=sets)]))
    )
    # a reading with pixels of two voxels: ink only in a square
    shape, about = (64, 128), dict(um=20.0, pixels_per_node=2.0, nodes=list(surface.there.shape))
    ink, picture = Map(tmp_path / "reading" / "w001" / "ink", shape, 64, about), np.ones(shape, np.uint8)
    picture[20:40, 30:60] = 255
    ink.write(0, 0, picture[:, :64])
    ink.write(0, 1, picture[:, 64:])
    vol.paint(tmp_path / "reading", [surface], tmp_path / "ink.zarr", str(tmp_path / "scan.zarr"), 0, 10.0)
    meta = json.loads((tmp_path / "ink.zarr" / ".zattrs").read_text())["multiscales"][0]
    assert [s["path"] for s in meta["datasets"]] == ["0", "1"]
    moves = meta["datasets"][1]["coordinateTransformations"]
    assert moves[0]["scale"] == [4.0] * 3 and moves[1]["translation"] == [1.5] * 3
    whole = np.zeros((128, 128, 128), np.uint8)
    for cube in vol.Level(tmp_path / "ink.zarr" / "0", (128,) * 3).cubes():
        whole[tuple(slice(128 * k, 128 * k + 128) for k in cube)] = vol.Level(
            tmp_path / "ink.zarr" / "0", (128,) * 3
        ).read(cube)
    z, y, x = np.argwhere(whole == 255).T * 2 + 0.5  # in voxels of the scan
    away = np.abs(np.hypot(x - 108, y - 68) - 60)
    assert set(np.unique(whole)) == {0, 255} and away.max() < 7 and away.mean() < 3
    turn, height = np.meshgrid(np.linspace(1.05, 1.93, 500), np.linspace(53, 86, 50))  # no holes on the sheet itself
    on = np.stack([height, 68 + 60 * np.sin(turn), 108 + 60 * np.cos(turn)])
    assert (whole[tuple(np.floor((on + 0.5) / 2).astype(int))] == 255).all()
    assert abs(z.min() - 50) <= 2 and abs(z.max() - 88) <= 2  # rows 20 to 40 of two voxels, from 10
    angle = np.arctan2(y - 68, x - 108)
    assert abs(angle.min() - 1.0) < 0.06 and abs(angle.max() - 119 / 60) < 0.06  # columns 30 to 60, along the circle
    half = vol.Level(tmp_path / "ink.zarr" / "1", (64,) * 3).read((0, 0, 0))[:64, :64, :64]
    assert (half == whole.reshape(64, 2, 64, 2, 64, 2).max((1, 3, 5))).all()
    with pytest.raises(SystemExit, match="is not empty"):  # the ink of two readings must not be mixed
        vol.paint(tmp_path / "reading", [surface], tmp_path / "ink.zarr", str(tmp_path / "scan.zarr"), 0, 10.0)


def test_the_files_that_are_written_are_checked_before_the_work(tmp_path):
    for name in ("whole", "whole.gif"):
        with pytest.raises(SystemExit):
            cli.main(["whole", str(tmp_path), str(tmp_path), str(tmp_path / name)])
    with pytest.raises(SystemExit):
        cli.main(["fit", "PHerc1447", "sharper", str(tmp_path / "move")])
    assert cli.for_file(str(tmp_path / "new" / "move.npz"), ".npz").parent.is_dir()
    with pytest.raises(SystemExit, match="is no reading"):
        cli.main(["draw", str(tmp_path), str(tmp_path / "pictures")])
    (tmp_path / "about.json").write_text(json.dumps(dict(spiral="CW", finer=0)))
    with pytest.raises(SystemExit, match="nothing has been read"):
        cli.main(["draw", str(tmp_path), str(tmp_path / "pictures")])
