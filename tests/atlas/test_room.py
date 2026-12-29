"""A scanned room: files as phones write them, what is floor, wall or a thing, and a design that moves in it, against answers that are known because the scan is made up here."""
import copy
import io
import json
import math
import struct
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from test_motion import make, part
from test_motion import put as place
from test_solve import sym, wire

from atlas.doc import COMMANDS, CommandError, Design
from atlas.elec.circuit import Circuit
from atlas.importers import scan
from atlas.mech import commands, motion, room, surroundings  # noqa: F401
from atlas.mech.model import MATERIALS, Model
from atlas.mech.room import Room
from atlas.mech.wired import motor

G = 9.80665
FOLDER = Path(tempfile.mkdtemp())
GREEN, BROWN, WHITE, BLUE = (60, 130, 60), (110, 75, 45), (235, 235, 230), (50, 80, 170)


class Made:
    """Surfaces with corners every few cm that are each a little off, as in a phone's scan. Metres, Z up."""

    def __init__(self, noise=.004, seed=1):
        self.v, self.f, self.c, self.n = [], [], [], 0
        self.noise, self.dice = noise, np.random.default_rng(seed)

    def sheet(self, at, a, b, colour, step=.05, holes=()):
        at, a, b = (np.array(x, float) for x in (at, a, b))
        n, m = (max(int(round(np.linalg.norm(x) / step)), 1) for x in (a, b))
        s, t = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
        p = at + s[..., None] * a + t[..., None] * b
        i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
        k = lambda x, y: x * (m + 1) + y
        f = np.concatenate([np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], 1), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], 1)])
        p = p.reshape(-1, 3)
        middle = p[f].mean(1)
        for x0, y0, x1, y1 in holes:
            keep = ~((middle[:, 0] > x0) & (middle[:, 0] < x1) & (middle[:, 1] > y0) & (middle[:, 1] < y1))
            f, middle = f[keep], middle[keep]
        out = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
        self.v.append(p + self.dice.normal(0, self.noise, (len(p), 1)) * out)
        self.f.append(f + self.n)
        self.c.append(np.tile(np.array(colour, np.uint8), (len(f), 1)))
        self.n += len(p)

    def box(self, low, high, colour, bottom=False, step=.04):
        (x, y, z), (X, Y, Z) = low, high
        a, b, c = X - x, Y - y, Z - z
        self.sheet((x, y, Z), (a, 0, 0), (0, b, 0), colour, step)
        for at, u in (((x, y, z), (a, 0, 0)), ((X, Y, z), (-a, 0, 0)), ((X, y, z), (0, b, 0)), ((x, Y, z), (0, -b, 0))):
            self.sheet(at, u, (0, 0, c), colour, step)
        if bottom:
            self.sheet((x, Y, z), (a, 0, 0), (0, -b, 0), colour, step)

    def scan(self, turn=0.0, lean=0.0, shift=(0, 0, 0)):
        """As a file has it: turned round z by turn and leaning by lean degrees."""
        a, b = math.radians(turn), math.radians(lean)
        R = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]) @ np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        return np.vstack(self.v) @ R.T + shift, np.vstack(self.f), np.vstack(self.c)


W, D, H = 4.0, 3.0, 2.4


def shell(m, holes=((.9, .4, 1.1, .6),), step=.05):
    """An empty room. The floor has a hole where the phone saw nothing."""
    m.sheet((0, 0, 0), (W, 0, 0), (0, D, 0), BROWN, step, holes)
    m.sheet((0, D, H), (W, 0, 0), (0, -D, 0), WHITE, .1)
    for at, u in (((0, D, 0), (0, -D, 0)), ((W, 0, 0), (0, D, 0)), ((0, 0, 0), (W, 0, 0)), ((W, D, 0), (-W, 0, 0))):
        m.sheet(at, u, (0, 0, H), WHITE, .08)


def furnished(**k):
    """A table against nothing, a cupboard with its back to a wall, a crate that can be pushed and a cup on the table."""
    m = Made(**k)
    shell(m)
    m.box((2.4, 1.6, .70), (3.4, 2.2, .74), GREEN, bottom=True)
    for x in (2.42, 3.34):
        for y in (1.62, 2.14):
            m.box((x, y, 0), (x + .04, y + .04, .70), GREEN, step=.02)
    m.box((.02, 1.2, 0), (.42, 2.0, 1.1), BLUE)
    m.box((1.6, .5, 0), (1.9, .8, .3), BROWN)
    return m


def glb(v, f, c, name="room.glb"):
    """As phone apps write it: metres, Y up, the colours in a picture."""
    from PIL import Image
    kinds, which = np.unique(c, axis=0, return_inverse=True)
    img = Image.fromarray(np.repeat(np.repeat(kinds[None], 8, 0), 8, 1).astype(np.uint8))
    png = io.BytesIO()
    img.save(png, "PNG")
    p = v[f].reshape(-1, 3)[:, [0, 2, 1]] * [1, 1, -1]
    uv = np.repeat(np.stack([(which.reshape(-1) + .5) / len(kinds), np.full(len(f), .5)], 1), 3, 0)
    blobs = [p.astype("<f4").tobytes(), uv.astype("<f4").tobytes(), np.arange(len(p), dtype="<u4").tobytes(), png.getvalue()]
    views, at, body = [], 0, b""
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": len(body), "byteLength": len(b)})
        body += b + b"\0" * (-len(b) % 4)
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"children": [1], "translation": [1, 0, 0]}, {"mesh": 0, "translation": [-1, 0, 0]}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}], "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
         "textures": [{"source": 0}], "images": [{"bufferView": 3, "mimeType": "image/png"}], "bufferViews": views, "buffers": [{"byteLength": len(body)}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(p), "type": "VEC3"}, {"bufferView": 1, "componentType": 5126, "count": len(p), "type": "VEC2"}, {"bufferView": 2, "componentType": 5125, "count": len(p), "type": "SCALAR"}]}
    text = json.dumps(g).encode()
    text += b" " * (-len(text) % 4)
    out = FOLDER / name
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(body)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(body), b"BIN\0") + body)
    return out


@lru_cache
def furnished_file():
    return glb(*furnished().scan(turn=23, lean=1.5, shift=(5, -2, .8)))


def design(*cmds):
    d = Design.from_data({})
    d.root = FOLDER
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return d


def put(d, file, **k):
    spec, text, notes = room.survey(scan.read(file), Path(file).name, **k)
    d._one({"do": "store_room", "room": spec, "triangles": text}, 0)
    return notes


BLOCK = ({"do": "add_part", "name": "block", "material": "aluminium 6061", "features": [{"id": "b", "type": "box", "size": [100, 100, 60]}]}, {"do": "add_component", "part": "block", "id": "block"})


@lru_cache
def _seen():
    d = design(*BLOCK)
    return d, put(d, furnished_file())


def seen():
    d, notes = _seen()
    return Design.from_data(copy.deepcopy(d.data)), notes


def of(d):
    return Room.of(d.data)


def thing(d, size, off=.035):
    """The thing with this size in m."""
    for k, x in of(d).things.items():
        if np.allclose(np.sort((x.high - x.low)[:2]), np.sort(size[:2]), atol=off) and abs(x.high[2] - x.low[2] - size[2]) < off:
            return k
    raise AssertionError((size, {k: np.round(x.high - x.low, 3).tolist() for k, x in of(d).things.items()}))


TABLE, CUPBOARD, CRATE = (1.0, .6, .74), (.4, .8, 1.1), (.3, .3, .3)


def test_a_turned_and_leaning_scan_is_put_straight():
    d, notes = seen()
    r = d.data["room"]
    assert abs(r["size"][0] - W * 1000) < 30 and abs(r["size"][1] - D * 1000) < 30 and abs(r["size"][2] - H * 1000) < 30 or abs(r["size"][1] - W * 1000) < 30 and abs(r["size"][0] - D * 1000) < 30, r["size"]
    assert any("leaned 1.5°" in n for n in notes), notes
    assert set(of(d).label) >= {room.FLOOR, room.WALL, room.CEILING}


def test_floor_walls_and_things_are_told_apart():
    d, _ = seen()
    r = of(d)
    assert len(r.things) == 3, {k: np.round(x.high - x.low, 2).tolist() for k, x in r.things.items()}
    for size, colour in ((TABLE, "green"), (CUPBOARD, "blue"), (CRATE, "brown")):
        x = r.things[thing(d, size)]
        assert room.shade(np.average(r.colour[x.rows], axis=0)) == colour
    n, area, _ = room._faces(r.v, r.f)
    much = lambda k: area[r.label == k].sum()
    assert abs(much(room.WALL) / (2 * (W + D) * H) - 1) < .12 and abs(much(room.CEILING) / (W * D) - 1) < .1 and much(room.FLOOR) / (W * D) > .9


def test_the_room_looks_inward_whichever_way_the_file_has_it():
    for turned in (False, True):
        v, f, c = furnished().scan()
        spec, text, _ = room.survey(scan.Scan(v, f[:, ::-1] if turned else f, c, False), "x", "m", "z")
        r = Room(spec, text)
        n, area, middle = room._faces(r.v, r.f)
        inward = (np.array([W / 2, D / 2, H / 2]) - middle)
        for k in (room.FLOOR, room.WALL, room.CEILING):
            mine = r.label == k
            assert (area[mine] * (np.einsum("ij,ij->i", n, inward)[mine] > 0)).sum() / area[mine].sum() > .995, (turned, k)


def test_every_kind_of_file_says_the_same():
    v, f, c = furnished().scan()
    zup = np.vstack([v])
    files = {}
    ply = FOLDER / "a.ply"
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n"
    own = np.zeros((len(v), 3), np.uint8)
    own[f.ravel()] = np.repeat(c, 3, 0)
    rows = np.zeros(len(v), [("p", "<f4", 3), ("c", "u1", 3)])
    rows["p"], rows["c"] = zup, own
    faces = np.zeros(len(f), [("n", "u1"), ("i", "<i4", 3)])
    faces["n"], faces["i"] = 3, f
    ply.write_bytes(head.encode() + rows.tobytes() + faces.tobytes())
    files["ply"] = ply
    words = FOLDER / "b.ply"
    words.write_text(head.replace("binary_little_endian", "ascii") + "\n".join([*(" ".join(map(str, [*p, *q])) for p, q in zip(np.round(zup, 4).tolist(), own.tolist())), *(f"3 {a} {b} {e}" for a, b, e in f.tolist())]) + "\n")
    files["ply in words"] = words
    stl = FOLDER / "c.stl"
    tri = np.zeros(len(f), [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")])
    tri["v"] = zup[f] * 1000
    stl.write_bytes(b"\0" * 80 + struct.pack("<I", len(f)) + tri.tobytes())
    files["stl in mm"] = stl
    yup = zup[:, [0, 2, 1]] * [1, 1, -1]
    kinds, which = np.unique(c, axis=0, return_inverse=True)
    lines = ["mtllib look.mtl", *(f"v {a:.5f} {b:.5f} {e:.5f}" for a, b, e in yup)]
    for k in range(len(kinds)):
        lines += [f"usemtl m{k}", *(f"f {a + 1}//1 {b + 1}//1 {e + 1}//1" for a, b, e in f[which.reshape(-1) == k])]
    pack = FOLDER / "d.zip"
    with zipfile.ZipFile(pack, "w") as z:
        z.writestr("scan/room.obj", "\n".join(lines))
        z.writestr("scan/look.mtl", "\n".join(f"newmtl m{k}\nKd {' '.join(str(x / 255) for x in kinds[k])}" for k in range(len(kinds))))
    files["obj in a zip"] = pack
    files["glb"] = glb(v, f, c, "e.glb")
    for what, file in files.items():
        d = design()
        put(d, file)
        assert np.allclose(d.data["room"]["size"], [W * 1000, D * 1000, H * 1000], atol=30), (what, d.data["room"]["size"])
        k = thing(d, TABLE)
        x = of(d).things[k]
        assert np.allclose((x.low + x.high)[:2] / 2, [2.9, 1.9], atol=.03), what
        if "stl" not in what:
            assert room.shade(np.average(of(d).colour[x.rows], axis=0)) == "green", what


def _refused(fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        return str(e)
    raise AssertionError("it was taken")


def test_what_cant_be_a_room_is_refused_with_what_to_do():
    cloud = FOLDER / "cloud.ply"
    cloud.write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n1 1 1\n")
    assert "Export the scan as a mesh" in _refused(scan.read, cloud)
    splat = FOLDER / "splat.ply"
    splat.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nend_header\n0 0 0 1\n")
    assert "Gaussian splat" in _refused(scan.read, splat)
    assert "as GLB" in _refused(scan.read, FOLDER / "room.usdz") and "no file" in _refused(scan.read, FOLDER / "gone.glb")
    bad = FOLDER / "bad.glb"
    bad.write_bytes(furnished_file().read_bytes()[:900])
    assert "can't be read" in _refused(scan.read, bad)
    out = FOLDER / "out.gltf"
    out.write_text(json.dumps({"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}], "buffers": [{"uri": "../../secret.bin", "byteLength": 36}],
                               "bufferViews": [{"buffer": 0, "byteLength": 36}], "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}]}))
    assert "can't be read" in _refused(scan.read, out)
    m = Made()
    m.sheet((0, 0, 0), (3, 0, 0), (0, 0, 2), WHITE)
    assert "no floor" in _refused(room.survey, scan.Scan(*m.scan(), metres=False), "wall", "m", "z")


def stand(at, turn=0.0, **k):
    """The block in the furnished room, at a place in mm."""
    d, _ = seen()
    d._one({"do": "place_in_room", "at": list(at), "turn": turn, **k}, 0)
    return d


def run(d, seconds, **k):
    return motion.simulate(d.data, d.params, seconds, release=True, damage=k.pop("damage", False), **k)


def trace(r, name):
    """In mm where it is a place."""
    y = np.array(next(t for t in r["traces"] if t["name"] == name)["y"])
    return y * 1000 if name[1] == "(" else y


def test_it_stands_still_on_the_floor():
    r = run(stand((2100, 1000)), 1.0, show=["x(block)", "z(block)"])
    assert np.ptp(trace(r, "z(block)")) < .1 and np.ptp(trace(r, "x(block)")) < .1, r["over"]
    assert any("It is in the scan room.glb" in n for n in r["notes"]), r["notes"]


def test_a_slide_stops_where_friction_says():
    """v²/2µg, on the part of the floor that has nothing in the way."""
    d = stand((700, 2500))
    d._one({"do": "set_thing", "id": "floor", "material": "wooden floor"}, 0)
    mu = surroundings.surroundings(d.data).grip("aluminium 6061", "wooden floor")
    r = run(d, 2.0, throw={"block": {"speed": [1.5, 0, 0]}}, show=["x(block)"])
    x = trace(r, "x(block)")
    assert abs((x[-1] - x[0]) / (1500 * 1.5 / (2 * mu * G)) - 1) < .03, (x[-1] - x[0], 1500 * 1.5 / (2 * mu * G))


def test_a_slide_stops_at_the_wall():
    """The wall is at x = 4000, the block is 100 wide and slides on nothing."""
    d = stand((3500, 2700))
    d._one({"do": "set_friction", "a": "aluminium 6061", "b": "concrete", "value": 0}, 0)
    d._one({"do": "set_thing", "id": "floor", "material": "concrete"}, 0)
    r = run(d, 1.0, throw={"block": {"speed": [1, 0, 0]}}, show=["x(block)"])
    x = trace(r, "x(block)")
    assert abs(x.max() - x[0] - 450) < 6, x.max() - x[0]
    assert any("the wall" in n for n in r["over"] + r["notes"]), (r["over"], r["notes"])


def test_turning_the_design_turns_which_wall_it_meets():
    """Turned a quarter, its own x goes along the room's y, whose wall is at 3000."""
    d = stand((3700, 2500), turn=90)
    r = run(d, 1.0, throw={"block": {"speed": [2, 0, 0]}}, show=["x(block)"])
    x = trace(r, "x(block)")
    assert abs(x.max() - x[0] - 450) < 6, x.max() - x[0]


def heavy(d, id, kg, **k):
    d._one({"do": "set_thing", "id": id, "mass_kg": kg, **k}, 0)


def test_a_crate_that_was_weighed_can_be_pushed():
    """The block pushes the crate with a steady force: both speed up by (F - friction of both) / both masses."""
    d = stand((1500, 650))
    crate = thing(d, CRATE)
    d._one({"do": "set_thing", "id": "floor", "material": "concrete"}, 0)
    still = run(d, .5, push=[{"on": "block", "force": [30, 0, 0], "from": 0, "to": .5}], show=["x(block)"])
    x = trace(still, "x(block)")
    assert x[-1] - x[0] < 70 and any("nobody said what it weighs" in n for n in still["notes"]), (x[-1] - x[0], still["notes"])

    heavy(d, crate, 2.0, material="cardboard")
    around = surroundings.surroundings(d.data)
    r = run(d, .6, push=[{"on": "block", "force": [30, 0, 0], "from": 0, "to": .6}], show=["x(block)", f"x({crate})", f"tilt({crate})"])
    m = .1 * .1 * .06 * 2700
    a = (30 - G * (m * around.grip("aluminium 6061", "concrete") + 2 * around.grip("cardboard", "concrete"))) / (m + 2)
    t, x = np.array(r["traces"][1]["x"]), trace(r, f"x({crate})")
    late = t > .3
    got = 2 * np.polyfit(t[late], x[late] / 1000, 2)[0]
    assert abs(got / a - 1) < .08, (got, a)
    assert any(f"{crate} is pushed" in n for n in r["notes"]), r["notes"]
    assert set(r["room"]["things"]) == {crate}


def test_a_thing_that_nobody_touches_stays_put():
    d = stand((700, 2500))
    crate = thing(d, CRATE)
    heavy(d, crate, 2.0)
    r = run(d, 2.0, show=[f"x({crate})", f"z({crate})", f"tilt({crate})"])
    assert np.ptp(trace(r, f"x({crate})")) < 1 and np.ptp(trace(r, f"z({crate})")) < 5 and trace(r, f"tilt({crate})").max() < 1
    assert r["room"]["things"] == {} or max(np.linalg.norm(np.array(v)[:, :3] - np.array(v)[0, :3], axis=1).max() for v in r["room"]["things"].values()) < 6


def test_it_can_stand_on_the_table_and_fall_off():
    d = stand((3300, 1900), on=thing(stand((700, 2500)), TABLE))
    r = run(d, 1.0, show=["z(block)"])
    assert np.ptp(trace(r, "z(block)")) < 1
    r = run(d, 1.5, throw={"block": {"speed": [1.5, 0, 0]}}, show=["z(block)"])
    z = trace(r, "z(block)")
    assert abs(z[0] - z.min() - 740) < 25, z[0] - z.min()


def test_a_tabletop_is_as_smooth_as_a_table():
    for weighed in ({}, {"mass_kg": 40}):
        d = stand((3000, 1900), on=thing(stand((700, 2500)), TABLE))
        if weighed:
            d._one({"do": "set_thing", "id": d.data["room"]["on"], **weighed}, 0)
            tops = np.array([b[:, 2].max() for b in of(d).loose(d.data["room"]["on"]).boxes])
            assert np.ptp(tops[tops > .72]) < 1e-3, tops[tops > .72]
        r = run(d, .6, throw={"block": {"speed": [1, 0, 0]}}, show=["z(block)", "speed(block)"])
        z, v = trace(r, "z(block)"), trace(r, "speed(block)")
        assert np.ptp(z) < .5 and np.diff(v).max() < .02 and np.diff(v).min() > -.1, (weighed, np.ptp(z), z[:3], np.diff(v).max(), np.diff(v).min())


def test_a_cushion_stays_round():
    x, y = np.meshgrid(np.linspace(0, .6, 31), np.linspace(0, .6, 31))
    v = np.stack([x, y, .4 + .05 * np.sin(np.pi * x / .6) * np.sin(np.pi * y / .6)], -1).reshape(-1, 3)
    i = (np.arange(30)[:, None] * 31 + np.arange(30)).reshape(-1)
    f = np.concatenate([np.stack([i, i + 1, i + 32], 1), np.stack([i, i + 32, i + 31], 1)])
    was = v.copy()
    room._flatten(v, f, .015)
    assert np.array_equal(v, was)


def test_a_start_inside_something_is_refused_with_a_place_that_works():
    d = stand((200, 1600))
    text = _refused(run, d, .1)
    assert thing(d, CUPBOARD) in text and "place_in_room" in text, text
    at = json.loads(text[text.index("["):text.index("]") + 1])
    run(stand(at), .1)


def test_the_picture_has_the_room_where_the_physics_had_it():
    d = stand((1500, 650), turn=30)
    r = run(d, .2)
    T = np.array(r["room"]["at"])
    a = math.radians(-30)
    assert np.allclose(T[:3, :3], [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], atol=1e-6)
    assert np.allclose(T[:3, :3] @ [1500, 650, 0] + T[:3, 3], [0, 0, -30], atol=.2) or np.allclose((T[:3, :3] @ [1500, 650, 0] + T[:3, 3])[:2], [0, 0], atol=.2)


@lru_cache
def _landing():
    """A landing of 3 x 2 m that ends at stairs of 170 down and 280 deep."""
    m = Made()
    m.sheet((0, 0, 0), (2, 0, 0), (0, 2, 0), BROWN)
    x, z = 2.0, 0.0
    for _ in range(5):
        m.sheet((x, 0, z), (0, 2, 0), (0, 0, -.17), WHITE, .04)
        z -= .17
        m.sheet((x, 0, z), (.28, 0, 0), (0, 2, 0), BROWN, .04)
        x += .28
    for y, s in ((0, 1), (2, -1)):
        m.sheet((0, y, -.9), (3.5, 0, 0), (0, 0, 3.2), WHITE, .08)
    m.sheet((0, 0, 0), (0, 2, 0), (0, 0, 2.3), WHITE, .08)
    return glb(*m.scan(), "stairs.glb")


def test_it_falls_down_the_stairs_but_not_before_them():
    d = design(*BLOCK)
    notes = put(d, _landing())
    assert any("goes down" in n for n in notes), notes
    d._one({"do": "place_in_room", "at": [800, 1000]}, 0)
    r = run(d, 1.0, show=["z(block)"])
    assert np.ptp(trace(r, "z(block)")) < .2
    r = run(d, 3.0, throw={"block": {"speed": [4.5, 0, 0]}}, show=["z(block)", "x(block)"])
    z, x = trace(r, "z(block)"), trace(r, "x(block)")
    assert z[0] - z.min() > 160 and any("goes down where the floor ends" in n for n in r["over"]), (z[0] - z.min(), r["over"])
    assert x[np.argmax(z < z[0] - 5)] - x[0] > 1130, "it fell through the floor before the edge"


def test_the_joints_of_the_floor_cant_be_felt():
    """Where the floor has drops it is made of triangles. A block that slides on nothing keeps its speed and way over them."""
    d = design(*BLOCK)
    put(d, _landing())
    for i, c in enumerate(({"do": "place_in_room", "at": [300, 700], "turn": 11}, {"do": "set_thing", "id": "floor", "material": "concrete"}, {"do": "set_friction", "a": "aluminium 6061", "b": "concrete", "value": 0})):
        d._one(c, i)
    r = run(d, 1.4, throw={"block": {"speed": [1, 0, 0]}}, show=["z(block)", "speed(block)", "y(block)", "tilt(block)"])
    v = trace(r, "speed(block)")
    assert np.ptp(trace(r, "z(block)")) < .15 and np.ptp(trace(r, "y(block)")) < .5 and abs(v[-1] / v[0] - 1) < .01, [(k, np.ptp(trace(r, k))) for k in ("z(block)", "y(block)", "speed(block)")]


def test_a_guess_never_replaces_what_somebody_knew():
    d, _ = seen()
    k = thing(d, CRATE)
    say = lambda **a: d._one({"do": "set_thing", "id": k, **a}, 0)
    of_ = lambda: d.data["room"]["things"][k]
    say(mass_kg=3, mass_between=[2, 6], material="cardboard", guess=True, why="a moving box")
    assert of_()["guess"] == ["material", "mass_kg"] and "(a guess)" in "\n".join(room.describe(of(d)))
    say(mass_kg=4.2)
    assert of_()["guess"] == ["material"] and "mass_between" not in of_() and of_()["mass_kg"] == 4.2
    assert "can't replace it" in _refused(say, mass_kg=5, guess=True)
    say(friction=.3, guess=True)
    say(friction=.4, guess=True)
    assert of_()["friction"] == .4 and of_()["mass_kg"] == 4.2
    d._one({"do": "set_thing", "id": "floor", "material": "laminate", "guess": True}, 0)
    d._one({"do": "set_thing", "id": "floor", "material": "tiles"}, 0)
    assert "can't replace it" in _refused(d._one, {"do": "set_thing", "id": "floor", "material": "vinyl", "guess": True}, 0)
    assert surroundings.surroundings(d.data).floor_material == "tiles"


def test_the_story_names_the_guesses_it_rests_on():
    d = stand((1500, 650))
    crate = thing(d, CRATE)
    heavy(d, crate, 2.0, material="cardboard", guess=True)
    r = run(d, .6, throw={"block": {"speed": [2, 0, 0]}})
    text = " ".join(r["notes"])
    assert f"the weight of {crate}" in text and "rests on guesses" in text, r["notes"]
    heavy(d, crate, 2.0, material="cardboard")
    assert "rests on guesses" not in " ".join(run(d, .6, throw={"block": {"speed": [2, 0, 0]}})["notes"])


def test_things_are_named_cut_and_joined():
    d, _ = seen()
    table, crate = thing(d, TABLE), thing(d, CRATE)
    d._one({"do": "place_in_room", "at": [2900, 1900], "on": table}, 0)
    d._one({"do": "set_thing", "id": table, "name": "desk", "mass_kg": 20}, 0)
    assert "desk" in d.data["room"]["things"] and d.data["room"]["on"] == "desk"
    assert "already" in _refused(d._one, {"do": "set_thing", "id": crate, "name": "desk"}, 0)
    new = d._one({"do": "split_thing", "id": "desk", "height": 600}, 0)
    r = of(d)
    assert abs(r.things["desk"].high[2] - .6) < .06 and abs(r.things[new].low[2] - .6) < .06 and "mass_kg" not in d.data["room"]["things"]["desk"]
    d._one({"do": "join_things", "ids": [crate, thing(d, CUPBOARD)], "name": "junk"}, 0)
    assert np.allclose((of(d).things["junk"].high - of(d).things["junk"].low)[:2], [1.9, 1.5], atol=.05)
    assert _refused(d._one, {"do": "join_things", "ids": ["junk", "desk"]}, 0) and _refused(d._one, {"do": "place_in_room", "at": [9000, 0]}, 0) and _refused(d._one, {"do": "set_thing", "id": "lamp", "mass_kg": 1}, 0)
    d._one({"do": "place_in_room", "on": "floor"}, 0)
    was = np.ptp(of(d).v, 0)
    d._one({"do": "place_in_room", "scale": 1.05}, 0)
    assert np.allclose(np.ptp(of(d).v, 0), was * 1.05) and d.data["room"]["at"] == [3045.0, 1995.0]


def test_it_is_kept_undone_and_taken_away():
    d = Design(tempfile.mkdtemp())
    notes = room.bring(d, str(furnished_file()), "you")
    assert notes and d.data["room"]["file"] == "room.glb"
    again = Design(d.root)
    assert Room.of(again.data).f.shape == of(d).f.shape
    d.apply([{"do": "remove_room"}], "you")
    assert "room" not in d.data and "solids" not in d.data
    assert d.undo() and len(of(d).things) == 3
    assert d.undo() and Room.of(d.data) is None


def test_the_assistants_words_are_guesses_until_it_says_who_knew():
    from atlas.agent import server
    d = Design(tempfile.mkdtemp())
    room.bring(d, str(furnished_file()), "you")
    was = server.ROOT, server.AUTHOR
    server.ROOT, server.AUTHOR = d.root, "claude"
    try:
        server.atlas_apply([{"do": "set_thing", "id": "thing_1", "mass_kg": 30}, {"do": "set_thing", "id": "thing_2", "mass_kg": 12, "guess": False}, {"do": "set_thing", "id": "thing_3", "name": "crate"}])
        things = Design(d.root).data["room"]["things"]
        assert things["thing_1"]["guess"] == ["mass_kg"] and "guess" not in things["thing_2"] and "guess" not in things["crate"]
        img, text = server.atlas_room(look="crate")
        assert Path(img.path).stat().st_size > 5000 and "30 kg (a guess)" in text
        assert "sees" not in server.atlas_get() and "atlas_room" in server.atlas_get()
    finally:
        server.ROOT, server.AUTHOR = was


def test_a_camera_sees_the_room():
    from atlas.draw.camera import picture
    d = stand((1000, 650))
    img = picture(d, "block", [60, 0, 100], [1, 0, 0])
    middle = img[250:300, 300:340].reshape(-1, 3).mean(0)
    assert middle[0] > 1.2 * middle[2], middle           # the brown crate in front
    assert np.ptp(img[2:20, 300:340].reshape(-1, 3).mean(0)) < .05        # the white wall over it


PING = """void setup() { Serial.begin(115200); pinMode(7, OUTPUT); pinMode(8, INPUT); }
void loop() { digitalWrite(7, HIGH); delayMicroseconds(10); digitalWrite(7, LOW); long us = pulseIn(8, HIGH, 40000); Serial.print("us: "); Serial.println(us); delay(30); }"""


def test_a_distance_sensor_sees_the_room():
    from test_coupled import UNO, sym, wire
    from atlas.doc import COMMANDS

    def us(x, y, z):
        d = stand((x, y))
        for i, c in enumerate([*UNO, sym("SONAR", "US1"), wire("US1.VCC", "A1.5V"), wire("US1.GND", "A1.GND"), wire("US1.TRIG", "A1.D7"), wire("US1.ECHO", "A1.D8")]):
            d._one(dict(c), i)
        COMMANDS["set_code"](d, "A1", {"main.ino": PING})
        COMMANDS["mount_sensor"](d, "US1", "block", [50, 0, z], [1, 0, 0])
        r = run(d, .2)
        return float(np.median([float(s.split("us: ")[1].split()[0]) for _, s in r["told"]["A1"] if "us: " in s])) * 343.2 / 2000
    crate, wall = us(1000, 650, 50), us(1900, 2700, 50)
    assert abs(crate - 550) < 20, crate         # its near side is at 1600, the sensor at 1050
    assert abs(wall - 2050) < 15, wall          # at 4000. Sound that skims the floor doesn't come back


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


SEE = """const int TRIG = 7, ECHO = 8, GO = 9;
void setup() { Serial.begin(115200); pinMode(TRIG, OUTPUT); pinMode(ECHO, INPUT); pinMode(GO, OUTPUT); digitalWrite(GO, HIGH); }
void loop() { digitalWrite(TRIG, HIGH); delayMicroseconds(10); digitalWrite(TRIG, LOW); long us = pulseIn(ECHO, HIGH, 30000); Serial.print("us: "); Serial.println(us);
  if (us > 0 && us < 2300) { digitalWrite(GO, LOW); Serial.print("off: "); Serial.println(us); while (1); } delay(25); }"""


MOTOR = {"rpm": 150, "stall_nm": .15}


def robot(at=(600, 700), turn=90, code=SEE, ground=True):
    """Two driven wheels, a skid in front, four AA cells and an Arduino Uno that switches the motors off when its distance sensor says 39 cm."""
    hub = {"type": "connector", "name": "hub", "origin": [0, 0, 0], "z": [0, -1, 0], "x": [1, 0, 0]}
    d = make(part("chassis", {"type": "box", "size": [140, 80, 20]}, {"type": "cylinder", "d": 14, "h": 12, "axis": "Y", "at": [50, -6, -6]},
                  {"type": "connector", "name": "left", "origin": [-40, 40, 17], "z": [0, 1, 0], "x": [1, 0, 0]}, {"type": "connector", "name": "right", "origin": [-40, -40, 17], "z": [0, -1, 0], "x": [1, 0, 0]}, material="nylon"),
             part("wheel_l", {"type": "cylinder", "d": 60, "h": 10, "axis": "Y"}, hub, material="rubber"), part("wheel_r", {"type": "cylinder", "d": 60, "h": 10, "axis": "Y"}, hub, material="rubber"),
             place("chassis", at=[0, 0, 13], ground=ground), place("wheel_l"), place("wheel_r"),
             {"do": "add_joint", "id": "l", "a": "chassis.left", "b": "wheel_l.hub", "type": "revolute", "offset": 2}, {"do": "add_joint", "id": "r", "a": "chassis.right", "b": "wheel_r.hub", "type": "revolute", "offset": 2},
             sym("ARDUINO_UNO", "A1", usb=True), sym("BATTERY_4AA", "BT1"), sym("NMOS", "Q1"), sym("D", "D1"), *(sym("MOTOR", m, volts=6.0, v_max=7.0, ohms=3.0, amps_run=.12) for m in ("M1", "M2")), sym("SONAR", "US1"),
             *(wire("BT1.+", f"{m}.+") for m in ("M1", "M2")), *(wire(f"{m}.-", "Q1.D") for m in ("M1", "M2")), wire("Q1.S", "BT1.-"), wire("BT1.-", "A1.GND"), wire("A1.D9", "Q1.G"), wire("D1.A", "Q1.D"), wire("D1.K", "BT1.+"),
             wire("US1.VCC", "A1.5V"), wire("US1.GND", "A1.GND"), wire("US1.TRIG", "A1.D7"), wire("US1.ECHO", "A1.D8"))
    COMMANDS["set_code"](d, "A1", {"main.ino": code})
    for j, m, back in (("l", "M1", False), ("r", "M2", True)):
        COMMANDS["wire_joint"](d, j, m, {**MOTOR, "reverse": back})
    COMMANDS["mount_sensor"](d, "US1", "chassis", [70, 0, 45], [1, 0, 0])
    spec, text, _ = room.survey(scan.read(furnished_file()), "furnished.glb")
    d._one({"do": "store_room", "room": spec, "triangles": text}, 0)
    d._one({"do": "place_in_room", "at": list(at), "turn": turn}, 0)
    return d


def test_a_wheeled_robot_with_an_uno_stops_before_the_wall():
    d = robot(at=(600, 1950))
    r = run(d, 3.0, show=["x(chassis)", "y(chassis)", "speed(chassis)", "charge(BT1)", "I(BT1)"])
    got = {t["name"]: (np.array(t["x"]), np.array(t["y"])) for t in r["traces"]}
    t, x = got["x(chassis)"]
    told = [(when, int(s.split()[1])) for when, s in r["told"]["A1"] if s.startswith("us: ")]
    seen_from = x[0] + (D - 1.95) - .07      # from the sensor to the wall as it starts
    for when, us in told[3:]:
        gap = seen_from - np.interp(when - us * 1e-6, t, x)
        assert abs(us * 1e-6 * 343.2 / 2 - gap) < .012, (when, us, gap)
    off = next(when for when, s in r["told"]["A1"] if s.startswith("off"))
    y = got["speed(chassis)"][1]
    v = float(y[(t > off - .04) & (t <= off)].mean())      # it goes up and down with the pulses that the motors get
    way = x[-1] - np.interp(off, t, x)
    # It rolls out against the drag of both gearboxes and of the skid, which carries what the wheels don't.
    solids = {k: motion.solid_of(c) for k, c in Model.of(d).components.items()}
    heavy = {k: x.volume * MATERIALS["nylon" if k == "chassis" else "rubber"][0] * 1000 for k, x in solids.items()}
    m, turns = motor(Circuit(d.data), "M1", MOTOR), .5 * heavy["wheel_l"] * .03 ** 2
    high = heavy["chassis"] * (solids["chassis"].centre[2] + .013) + 2 * heavy["wheel_l"] * .03
    rests = heavy["chassis"] * G * (solids["chassis"].centre[0] + .04) / .09
    slows = (2 * m["rubs"] / .03 + .3 * rests) / (sum(heavy.values()) + 2 * (turns + m["rotor"]) / .03 ** 2 - .3 * high / .09)       # slowing down presses the skid down
    rolls = (t > off + .02) & (y > .1)
    # 6 to 8 % quicker than that sum: starting half a millimetre further on changes it by 1 %.
    assert abs(-np.polyfit(t[rolls], y[rolls], 1)[0] / slows - 1) < .09, (np.polyfit(t[rolls], y[rolls], 1)[0], slows)
    assert abs(way / (v * v / 2 / slows) - 1) < .1, (way, v * v / 2 / slows)
    assert np.ptp(got["y(chassis)"][1]) < 15 and D - 1.95 - .07 - (x[-1] - x[0]) > .2
    used = np.trapezoid(-got["I(BT1)"][1], got["I(BT1)"][0]) / 3.6
    assert abs((100 - got["charge(BT1)"][1][-1]) / 100 * 2500 / used - 1) < .05, used


def test_parts_that_were_never_put_together_are_not_flung():
    text = _refused(motion.simulate, robot(ground=False).data, {}, .1, release=True)
    assert "wheel_l" in text and "Ground" in text, text


def test_a_hard_hit_on_the_wall_breaks_what_a_soft_one_doesnt():
    def hits(speed):
        d = stand((3700, 1100))
        d.data["parts"]["block"]["material"] = "PLA"
        return run(d, .3, damage=True, throw={"block": {"speed": [speed, 0, 0]}}), d
    soft, _ = hits(.8)
    hard, _ = hits(60)
    assert not [e for e in soft["events"] if e["what"] == "breaks"] and not soft["over"], soft["over"]
    assert any("the wall" in x for x in hard["over"] + hard["notes"]), hard["over"]
    assert hard["over"], hard["notes"]
