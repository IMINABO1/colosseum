"""Just enough of the Parquet format to write a table: columns of whole numbers, decimals, yes or no, text, pictures, and lists of those, uncompressed."""
from __future__ import annotations

import struct

import numpy as np

BOOL, INT64, FLOAT, DOUBLE, BYTES = 0, 2, 4, 5, 6
KINDS = {"bool": BOOL, "int64": INT64, "float32": FLOAT, "float64": DOUBLE, "string": BYTES, "bytes": BYTES}
REQUIRED, OPTIONAL, REPEATED = 0, 1, 2
UTF8, LIST = 0, 3


class _Thrift:
    """Thrift's compact protocol, as far as Parquet's headers need it. Values are (field, kind, value)."""

    def __init__(self):
        self.out = bytearray()

    def number(self, n: int):
        while n > 127:
            self.out.append(n & 127 | 128)
            n >>= 7
        self.out.append(n)

    def struct(self, *fields):
        before = 0
        for id, kind, v in fields:
            if v is None:
                continue
            code = {"i32": 5, "i64": 6, "text": 8, "list": 9, "struct": 12}[kind]
            self.out.append((id - before) << 4 | code)
            before = id
            self._value(kind, v)
        self.out.append(0)

    def _value(self, kind, v):
        if kind in ("i32", "i64"):
            self.number(v << 1 ^ v >> 63)
        elif kind == "text":
            v = v.encode() if isinstance(v, str) else v
            self.number(len(v))
            self.out += v
        elif kind == "struct":
            self.struct(*v)
        else:
            of, them = v
            code = {"i32": 5, "text": 8, "struct": 12}[of]
            if len(them) < 15:
                self.out.append(len(them) << 4 | code)
            else:
                self.out.append(0xF0 | code)
                self.number(len(them))
            for x in them:
                self._value(of, x)


def _runs(levels: np.ndarray, bits: int) -> bytes:
    """How deep each value lies, as runs of the same number, with their length in front."""
    t = _Thrift()
    edges = np.flatnonzero(np.diff(levels)) + 1
    for part in np.split(levels, edges):
        t.number(len(part) << 1)
        t.out += int(part[0]).to_bytes((bits + 7) // 8, "little")
    return struct.pack("<i", len(t.out)) + bytes(t.out)


def _plain(kind: str, values) -> bytes:
    if kind == "string":
        return b"".join(struct.pack("<i", len(b)) + b for b in (str(v).encode() for v in values))
    if kind == "bytes":
        return b"".join(struct.pack("<i", len(b)) + b for b in values)
    if kind == "bool":
        return np.packbits(np.asarray(values, bool), bitorder="little").tobytes()
    return np.asarray(values, {"int64": "<i8", "float32": "<f4", "float64": "<f8"}[kind]).tobytes()


def write(path, columns: dict[str, tuple[str, list | np.ndarray]], notes: dict[str, str] = {}):
    """columns: name to (kind, one value for each row). A kind such as "float32[]" is a list in each row, and "picture" is the bytes of a picture's file, laid out as Hugging Face's datasets have them. notes: what goes in the file's own key and value metadata."""
    rows = {len(v) for _, v in columns.values()}
    if len(rows) != 1:
        raise ValueError("every column needs as many values")
    rows, body, schema, chunks = rows.pop(), bytearray(b"PAR1"), [[(4, "text", "schema"), (5, "i32", len(columns))]], []

    def put(where: list[str], kind: str, levels: bytes, flat):
        page = levels + _plain(kind, flat)
        head = _Thrift()
        head.struct((1, "i32", 0), (2, "i32", len(page)), (3, "i32", len(page)), (5, "struct", [(1, "i32", len(flat)), (2, "i32", 0), (3, "i32", 3), (4, "i32", 3)]))
        at, size = len(body), len(head.out) + len(page)
        body.extend(head.out + page)
        chunks.append([(2, "i64", at), (3, "struct", [(1, "i32", KINDS[kind]), (2, "list", ("i32", [0, 3])), (3, "list", ("text", where)), (4, "i32", 0), (5, "i64", len(flat)), (6, "i64", size), (7, "i64", size), (9, "i64", at)])])
    for name, (kind, values) in columns.items():
        many, kind = kind.endswith("[]"), kind.removesuffix("[]")
        text = UTF8 if kind == "string" else None
        if kind == "picture":
            schema += [[(3, "i32", OPTIONAL), (4, "text", name), (5, "i32", 2)], [(1, "i32", BYTES), (3, "i32", OPTIONAL), (4, "text", "bytes")], [(1, "i32", BYTES), (3, "i32", OPTIONAL), (4, "text", "path"), (6, "i32", UTF8)]]
            there = _runs(np.full(rows, 2), 2)
            put([name, "bytes"], "bytes", there, values)
            put([name, "path"], "string", there, [f"{k:06d}.png" for k in range(rows)])
        elif many:
            schema += [[(3, "i32", OPTIONAL), (4, "text", name), (5, "i32", 1), (6, "i32", LIST)], [(3, "i32", REPEATED), (4, "text", "list"), (5, "i32", 1)], [(1, "i32", KINDS[kind]), (3, "i32", OPTIONAL), (4, "text", "element"), (6, "i32", text)]]
            each = np.array([len(v) for v in values])
            if (each == 0).any():
                raise ValueError(f"{name} has an empty list")
            first = np.ones(each.sum(), int)
            first[np.concatenate([[0], np.cumsum(each)[:-1]])] = 0
            put([name, "list", "element"], kind, _runs(first, 1) + _runs(np.full(len(first), 3), 2), [x for v in values for x in v] if kind == "string" else np.concatenate([np.asarray(v) for v in values]))
        else:
            schema.append([(1, "i32", KINDS[kind]), (3, "i32", OPTIONAL), (4, "text", name), (6, "i32", text)])
            put([name], kind, _runs(np.ones(rows, int), 1), values)
    foot = _Thrift()
    foot.struct((1, "i32", 1), (2, "list", ("struct", schema)), (3, "i64", rows), (4, "list", ("struct", [[(1, "list", ("struct", chunks)), (2, "i64", len(body) - 4), (3, "i64", rows)]])),
                (5, "list", ("struct", [[(1, "text", k), (2, "text", v)] for k, v in notes.items()])) if notes else (5, "list", None), (6, "text", "Colosseum"))
    with open(path, "wb") as f:
        f.write(bytes(body) + bytes(foot.out) + struct.pack("<i", len(foot.out)) + b"PAR1")
