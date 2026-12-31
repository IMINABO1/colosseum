"""3D scans from a phone, read into plain triangles with a colour each: GLB, glTF, OBJ, PLY and STL, or a zip with one of them in it."""
from __future__ import annotations

import base64
import io
import json
import posixpath
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from ..doc import CommandError

READS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".zip")
OTHERS = (".usdz", ".usd", ".usdc", ".usda", ".fbx", ".dae", ".las", ".laz", ".xyz", ".pts", ".e57", ".splat", ".spz", ".ksplat", ".dxf")
MOST_BYTES = 2_000_000_000      # a zip can hold far more than its size says
GREY = 170


@dataclass
class Scan:
    corners: np.ndarray         # as in the file: its own unit and its own way up
    triangles: np.ndarray
    colours: np.ndarray         # 0 to 255, for each triangle
    metres: bool = False        # the format says that it is in metres and that Y is up


class _Folder:
    """The files that belong to the scan. Nothing outside the scan's own folder is read."""

    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path) if path.suffix.lower() == ".zip" else None
        self.root = path.parent

    def names(self) -> list[str]:
        return [n for n in self.zip.namelist() if not n.endswith("/") and "__MACOSX" not in n] if self.zip else []

    def read(self, name: str) -> bytes:
        if self.zip:
            info = self.zip.getinfo(posixpath.normpath(name))
            if info.file_size > MOST_BYTES:
                raise CommandError(f"{name} in the zip is too large")
            return self.zip.read(info)
        at = (self.root / name).resolve()
        if not at.is_relative_to(self.root.resolve()):
            raise KeyError(name)
        return at.read_bytes()


def read(path: str | Path) -> Scan:
    path = Path(path).expanduser()
    kind = path.suffix.lower()
    if kind in OTHERS:
        raise CommandError(f"Colosseum can't read {kind} scans. Export it again from the scanning app as GLB, or as OBJ, PLY or STL")
    if kind not in READS:
        raise CommandError(f"{path.name} isn't a 3D scan that Colosseum knows. It reads {', '.join(READS)}")
    if not path.is_file():
        raise CommandError(f"there is no file {path}")
    try:
        folder, name = _Folder(path), path.name
        if folder.zip:
            inside = [n for k in READS[:-1] for n in folder.names() if n.lower().endswith(k)]
            if not inside:
                raise CommandError(f"there is no {', '.join(READS[:-1])} in {path.name}")
            name = inside[0]
        got = {".glb": _gltf, ".gltf": _gltf, ".obj": _obj, ".ply": _ply, ".stl": _stl}[Path(name).suffix.lower()](folder, name)
    except (KeyError, IndexError, ValueError, TypeError, OSError, struct.error, zipfile.BadZipFile, UnicodeDecodeError) as e:
        if isinstance(e, CommandError):
            raise
        raise CommandError(f"{path.name} can't be read as a scan ({type(e).__name__}: {str(e)[:120]}). Export it again, best as GLB") from None
    return _clean(got, path.name)


def _clean(s: Scan, name: str) -> Scan:
    if not len(s.triangles):
        raise CommandError(f"{name} has no surfaces, only points. Export the scan as a mesh")
    if s.triangles.min() < 0 or s.triangles.max() >= len(s.corners):
        raise CommandError(f"{name} is damaged: some triangles have corners that aren't in it")
    ok = np.isfinite(s.corners[s.triangles]).all((1, 2))
    span = float(np.ptp(s.corners[np.unique(s.triangles[ok])], 0).max()) if ok.any() else 0
    if not span:
        raise CommandError(f"{name} has no size")
    # Corners are repeated wherever the picture on the surface has a seam.
    corners = np.where(np.isfinite(s.corners), s.corners, 0)
    _, first, same = np.unique(np.round(corners / span * 2e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = same.reshape(-1)[s.triangles]
    ok &= (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    return Scan(corners[first], f[ok], s.colours[ok], s.metres)


def _picture(data: bytes) -> np.ndarray | None:
    from PIL import Image
    try:
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


SPOTS = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])


def _on_picture(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The colour of each triangle, from its corners' places on the picture, counted from its top left."""
    at = np.einsum("sk,nkc->nsc", SPOTS, uv)
    h, w = img.shape[:2]
    at = np.where(np.isfinite(at), at, 0) % 1
    return img[np.minimum((at[..., 1] * h).astype(int), h - 1), np.minimum((at[..., 0] * w).astype(int), w - 1)].mean(1)


# ---- glTF

KINDS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
CANT = {"KHR_draco_mesh_compression": "Draco", "EXT_meshopt_compression": "Meshopt", "KHR_meshopt_compression": "Meshopt", "KHR_gaussian_splatting": "splat"}


def _gltf(folder: _Folder, name: str) -> Scan:
    data, body = folder.read(name), b""
    if data[:4] == b"glTF":
        at = 12
        text = b""
        while at + 8 <= len(data):
            size, kind = struct.unpack_from("<I4s", data, at)
            chunk = data[at + 8:at + 8 + size]
            text, body = (chunk, body) if kind == b"JSON" else (text, chunk) if kind == b"BIN\0" and not body else (text, body)
            at += 8 + size
        data = text
    g = json.loads(data.decode("utf-8-sig"))
    for k, what in CANT.items():
        if k in g.get("extensionsRequired", ()):
            raise CommandError(f"{name} is packed with {what} compression, which Colosseum can't open. Export it again without compression")
    beside = posixpath.dirname(name)

    def fetch(x, own=b""):
        uri = x.get("uri")
        if uri is None:
            return own
        if uri.startswith("data:"):
            return base64.b64decode(uri.partition(",")[2])
        return folder.read(posixpath.join(beside, unquote(uri)))

    buffers = {}

    def view(i):
        v = g["bufferViews"][i]
        k = v["buffer"]
        if k not in buffers:
            buffers[k] = fetch(g["buffers"][k], body)
        start = v.get("byteOffset", 0)
        return buffers[k][start:start + v["byteLength"]], v.get("byteStride", 0)

    def values(i, plain=False):
        a = g["accessors"][i]
        if "sparse" in a or "bufferView" not in a:
            raise CommandError(f"{name} is stored in a way that Colosseum can't open. Export it again as OBJ")
        kind, wide, (raw, stride) = np.dtype(KINDS[a["componentType"]]), WIDE[a["type"]], view(a["bufferView"])
        start, row = a.get("byteOffset", 0), kind.itemsize * wide
        stride = stride or row
        out = np.ndarray((a["count"], wide), kind, raw, start, (stride, kind.itemsize))
        if plain:
            return out.astype(np.int64)
        return out / np.iinfo(kind).max if a.get("normalized") else out.astype(float)

    pictures = {}

    def look(k):
        """What a material shows: its flat colour, and its picture if it has one."""
        m = g["materials"][k].get("pbrMetallicRoughness", {}) if k is not None else {}
        flat = np.array(m.get("baseColorFactor", [1, 1, 1, 1])[:3] if m else [GREY / 255] * 3, float)
        t = m.get("baseColorTexture")
        if t is None:
            return flat, None, 0
        i = g["textures"][t["index"]].get("source")
        if i is not None and i not in pictures:
            x = g["images"][i]
            pictures[i] = _picture(view(x["bufferView"])[0] if "bufferView" in x else fetch(x))
        return flat, pictures.get(i), t.get("texCoord", 0)

    V, F, C, count = [], [], [], 0

    def put(mesh, T):
        nonlocal count
        for p in g["meshes"][mesh]["primitives"]:
            if p.get("mode", 4) not in (4, 5, 6) or "POSITION" not in p.get("attributes", {}):
                continue
            v = values(p["attributes"]["POSITION"])
            f = values(p["indices"], True)[:, 0] if "indices" in p else np.arange(len(v))
            if p.get("mode", 4) == 4:
                f = f[:len(f) // 3 * 3].reshape(-1, 3)
            elif p["mode"] == 5:
                f = np.stack([f[:-2], f[1:-1], f[2:]], 1)
                f[1::2] = f[1::2, ::-1]
            else:
                f = np.stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]], 1)
            flat, img, which = look(p.get("material"))
            colour = np.tile(flat * 255, (len(f), 1))
            if img is not None and f"TEXCOORD_{which}" in p["attributes"]:
                colour = _on_picture(img, values(p["attributes"][f"TEXCOORD_{which}"])[f]) * flat
            if "COLOR_0" in p["attributes"]:
                own = values(p["attributes"]["COLOR_0"])[:, :3]
                colour = own[f].mean(1) * (255 if p.get("material") is None or img is None else colour)
            V.append(v @ T[:3, :3].T + T[:3, 3])
            F.append(f + count)
            C.append(colour)
            count += len(v)

    def walk(n, T, deep=0):
        x = g["nodes"][n]
        T = T @ _place(x)
        if "mesh" in x:
            put(x["mesh"], T)
        if deep < 100:
            for k in x.get("children", ()):
                walk(k, T, deep + 1)

    scenes = g.get("scenes")
    if scenes:
        for n in scenes[g.get("scene", 0)].get("nodes", ()):
            walk(n, np.eye(4))
    else:
        for k in range(len(g.get("meshes", ()))):
            put(k, np.eye(4))
    if not V:
        raise CommandError(f"{name} has no surfaces, only points. Export the scan as a mesh")
    return Scan(np.vstack(V), np.vstack(F), _bytes(np.vstack(C)), metres=True)


def _place(x: dict) -> np.ndarray:
    if "matrix" in x:
        return np.array(x["matrix"], float).reshape(4, 4).T
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(x.get("rotation", [0, 0, 0, 1])).as_matrix() * np.array(x.get("scale", [1, 1, 1]), float)
    T[:3, 3] = x.get("translation", [0, 0, 0])
    return T


def _bytes(c: np.ndarray) -> np.ndarray:
    return np.clip(np.round(c), 0, 255).astype(np.uint8)


# ---- OBJ

def _obj(folder: _Folder, name: str) -> Scan:
    v, own, vt, faces, uses, looks, on = [], [], [], [], [], {}, None
    for line in folder.read(name).decode("utf-8", "replace").splitlines():
        k, _, rest = line.strip().partition(" ")
        if k == "v":
            p = rest.split()
            v.append((float(p[0]), float(p[1]), float(p[2])))
            if len(p) >= 6:
                own.append((float(p[3]), float(p[4]), float(p[5])))
        elif k == "vt":
            p = rest.split()
            vt.append((float(p[0]), 1 - float(p[1]) if len(p) > 1 else 0.0))
        elif k == "f":
            c = []
            for x in rest.split():
                a, _, b = x.partition("/")
                b = b.partition("/")[0]
                i, t = int(a), int(b) if b else 0
                c.append((i - 1 if i > 0 else len(v) + i, t - 1 if t > 0 else len(vt) + t if t else -1))
            for a, b in zip(c[1:], c[2:]):
                faces.append((*c[0], *a, *b))
                uses.append(on)
        elif k == "usemtl":
            on = rest.strip()
        elif k == "mtllib":
            looks |= _mtl(folder, posixpath.dirname(name), rest.strip())
    if not faces:
        return Scan(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3), np.uint8))
    F = np.array(faces, np.int64).reshape(-1, 3, 2)
    colour = np.full((len(F), 3), float(GREY))
    if len(own) == len(v):
        c = np.array(own)
        colour = c[np.clip(F[:, :, 0], 0, len(c) - 1)].mean(1) * (255 if c.max() <= 1 else 1)
    of, UV = np.array([u or "" for u in uses]), np.array(vt).reshape(-1, 2)
    for m, (flat, img) in looks.items():
        mine = of == m
        if not mine.any():
            continue
        if flat is not None and len(own) != len(v):
            colour[mine] = flat * 255
        placed = mine & (F[:, :, 1] >= 0).all(1) & (F[:, :, 1] < len(UV)).all(1)
        if img is not None and placed.any():
            colour[placed] = _on_picture(img, UV[F[placed][:, :, 1]])
    return Scan(np.array(v), F[:, :, 0], _bytes(colour))


def _mtl(folder: _Folder, beside: str, name: str) -> dict:
    out, on = {}, None
    try:
        text = folder.read(posixpath.join(beside, name)).decode("utf-8", "replace")
    except (KeyError, OSError):
        return {}
    for line in text.splitlines():
        k, _, rest = line.strip().partition(" ")
        if k == "newmtl":
            on = rest.strip()
            out[on] = (None, None)
        elif k == "Kd" and on is not None:
            out[on] = (np.array(rest.split()[:3], float), out[on][1])
        elif k == "map_Kd" and on is not None:
            # Options such as "-s 1 1 1" can stand before the file's name.
            file = re.sub(r"^(?:-\w+(?:\s+[-\d.]+|\s+on|\s+off)*\s+)+", "", rest.strip()).replace("\\", "/")
            try:
                out[on] = (out[on][0], _picture(folder.read(posixpath.join(beside, file))))
            except (KeyError, OSError):
                pass
    return out


# ---- PLY and STL

PLY = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def _ply(folder: _Folder, name: str) -> Scan:
    data = folder.read(name)
    if data[:3] != b"ply":
        raise ValueError("it doesn't start as a PLY file does")
    end = data.index(b"end_header")
    at = data.index(b"\n", end) + 1
    head = [x.split() for x in data[:end].decode("ascii", "replace").splitlines()]
    form = next(x[1] for x in head if x and x[0] == "format")
    order = {"binary_little_endian": "<", "binary_big_endian": ">", "ascii": "="}[form]
    parts = []
    for x in head:
        if x and x[0] == "element":
            parts.append((x[1], int(x[2]), []))
        elif x and x[0] == "property":
            parts[-1][2].append((x[-1], order + PLY[x[-2]], order + PLY[x[2]] if x[1] == "list" else None))
    if any(p[0] == "f_dc_0" for _, _, props in parts for p in props):
        raise CommandError(f"{name} is a Gaussian splat: it looks like the place but has no surfaces to stand on. Export the scan as a mesh, best as GLB")
    words = data[at:].split() if form == "ascii" else None
    v = f = None
    colour = None
    at = 0 if words is not None else at
    for what, n, props in parts:
        plain = [(p, t) for p, t, many in props if many is None]
        if len(plain) == len(props):
            if words is not None:
                rows = np.array(words[at:at + n * len(props)], float).reshape(n, len(props))
                table, at = {p: rows[:, i] for i, (p, _) in enumerate(plain)}, at + n * len(props)
            else:
                rows = np.frombuffer(data, np.dtype(plain), n, at)
                table, at = {p: rows[p] for p, _ in plain}, at + rows.nbytes
            if what == "vertex":
                v = np.stack([table[k].astype(float) for k in "xyz"], 1)
                if "red" in table:
                    colour = np.stack([table[k].astype(float) for k in ("red", "green", "blue")], 1)
                    colour = colour * 255 if colour.max(initial=0) <= 1 and dict(plain)["red"][-2] == "f" else colour
            continue
        out = [] if what == "face" else None
        main = next((i for i, p in enumerate(props) if p[2] and p[0] in ("vertex_indices", "vertex_index")), -1)
        if out is not None and words is None and n and main >= 0:
            # Nearly every file has three corners for every face, and then all rows are as long as each other.
            row = np.dtype([x for i, (p, t, many) in enumerate(props) for x in ([(f"n{i}", many), (f"x{i}", t, (3,))] if many else [(p, t)])])
            if sum(1 for p in props if p[2]) == 1 and at + n * row.itemsize <= len(data):
                rows = np.frombuffer(data, row, n, at)
                if (rows[f"n{main}"] == 3).all():
                    f, at = rows[f"x{main}"].astype(np.int64), at + n * row.itemsize
                    continue
        for _ in range(n):
            for i, (p, t, many) in enumerate(props):
                if words is not None:
                    k = int(words[at]) if many else 1
                    got, at = words[at + bool(many):at + bool(many) + k], at + bool(many) + k
                else:
                    k = 1
                    if many:
                        k, at = int(np.frombuffer(data, many, 1, at)[0]), at + np.dtype(many).itemsize
                    got, at = np.frombuffer(data, t, k, at), at + k * np.dtype(t).itemsize
                if out is not None and i == main:
                    c = [int(x) for x in got]
                    out += [(c[0], a, b) for a, b in zip(c[1:], c[2:])]
        if out:
            f = np.array(out, np.int64)
    if f is None:
        f = np.zeros((0, 3), np.int64)
    paint = _bytes(colour[np.clip(f, 0, len(colour) - 1)].mean(1)) if colour is not None and len(f) else np.full((len(f), 3), GREY, np.uint8)
    return Scan(v, f, paint)


def _stl(folder: _Folder, name: str) -> Scan:
    data = folder.read(name)
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * n:
        v = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")]), n, 84)["v"].astype(float).reshape(-1, 3)
    else:
        v = np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data), float).reshape(-1, 3)
    return Scan(v, np.arange(len(v)).reshape(-1, 3), np.full((len(v) // 3, 3), GREY, np.uint8))
