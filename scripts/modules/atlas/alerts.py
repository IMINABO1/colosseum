"""What the rules found, told as one alert for each cause, with the change that brought it. A part in the wrong place can break a rule in a thousand spots at once."""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .rules import ERROR, Finding, _where_key, stem

LOOK_BACK = 12          # changes to try when several were made between two checks
RUNS_INTO = {"M01": ("{hub} runs into {others}", "{pair} are in the same space in {n} places"),
             "M05": ("{hub} and {others} hit each other as things move", "{pair} hit each other as things move, in {n} places")}
PRESS = "touch already, and press on each other as things move"
TOUCHING = f"{{hub}} and {{others}} {PRESS}", f"{{pair}} {PRESS}, in {{n}} places"


@dataclass
class Alert:
    key: str
    findings: list[Finding]     # the worst first
    head: str
    hub: str = ""               # the one component that is in all of them
    others: list[str] = field(default_factory=list)

    @property
    def worst(self) -> Finding:
        return self.findings[0]

    @property
    def since(self) -> dict:
        """The change it came with: rev, note, author and time. Empty if it is older than what Atlas remembers."""
        return self.worst.since

    @property
    def parts(self) -> list[str]:
        return list(dict.fromkeys(p for f in self.findings for p in f.where.get("parts", ())))

    def as_dict(self) -> dict:
        """For the assistant: one finding as it is, many as the worst of them and what they share."""
        d = self.worst.as_dict()
        return d if len(self.findings) == 1 else {**d, "title": self.head, "message": f"For example: {self.worst.message}", "alike": len(self.findings),
                                                  "with": self.others[:40] + ([f"and {len(self.others) - 40} more"] if len(self.others) > 40 else [])}

    def brief(self) -> str:
        f, n = self.worst, len(self.findings)
        return f"[{f.key}] {f.title}: {f.message} {f.fix}" if n == 1 else f"[{f.key} and {n - 1} more like it] {self.head}. For example: {f.message} {f.fix}"


def counted(some: list[Alert], severity: str) -> str:
    """How many problems or warnings there are, and in how many places if one of them is in several."""
    mine = [a for a in some if (a.worst.severity == ERROR) == (severity == ERROR)]
    n, places = len(mine), sum(len(a.findings) for a in mine)
    return f"{n} {'problem' if severity == ERROR else 'warning'}{'s' * (n != 1)}" + (f" in {places} places" if places > n else "")


def gather(findings: list[Finding], data: dict) -> list[Alert]:
    """The findings that nobody accepted, as few alerts: errors first, and the newest first."""
    comps, piles = data["assembly"]["components"], {}
    group = {c: name for name, ids in data["assembly"].get("groups", {}).items() for c in ids}
    for f in findings:
        if not f.waived:
            piles.setdefault((f.rule, f.title, f.severity, f.since.get("rev", 0), f.touching), []).append(f)
    out = []
    for (rule, title, *_), fs in piles.items():
        named, bare = [f for f in fs if 0 < len(f.where.get("parts", ())) <= 2], [f for f in fs if not 0 < len(f.where.get("parts", ())) <= 2]
        kind = lambda f: tuple(sorted({comps.get(p, {}).get("part", p) for p in f.where["parts"]}))
        while named:
            hub, most = Counter(p for f in named for p in set(f.where["parts"])).most_common(1)[0]
            pair, alike = Counter(map(kind, named)).most_common(1)[0]
            if max(most, alike) < 2:
                break
            by_hub = most >= alike
            took = [f for f in named if (hub in f.where["parts"] if by_hub else kind(f) == pair)]
            gone = {id(f) for f in took}
            named = [f for f in named if id(f) not in gone]
            out.append(_alert(rule, title, took, hub if by_hub else "", pair, group))
        many = len(bare) > 2 and all(_where_key(f.where) for f in bare)
        if many:
            out.append(_alert(rule, title, bare))
        out += [Alert(stem(f.key), [f], f"{' and '.join(f.where['parts'])} {PRESS}" if f.touching else f.title) for f in named + (bare if not many else [])]
    order = {id(f): i for i, f in enumerate(findings)}
    return sorted(out, key=lambda a: (a.worst.severity != ERROR, -a.since.get("rev", 0), min(order[id(f)] for f in a.findings)))


def _together(others: list[str], group: dict[str, str]) -> str:
    """Many parts in few words: by the groups they are in, if that is shorter."""
    names = list(dict.fromkeys(group.get(p, "") for p in others))
    if "" in names or 2 * len(names) > len(others):
        return f"{len(others)} other parts"
    return (" and ".join(names) if len(names) < 3 else f"{names[0]}, {names[1]} and {len(names) - 2} more") + f" ({len(others)} parts)"


def _alert(rule, title, fs, hub="", pair=(), group={}) -> Alert:
    fs = sorted(fs, key=lambda f: -(f.measured or 0) if rule == "M01" else 0)
    others = list(dict.fromkeys(p for f in fs for p in f.where.get("parts", ()) if p != hub))
    runs_into = TOUCHING if fs[0].touching else RUNS_INTO.get(rule)
    if hub:
        n = len(others) or len(fs)
        text = runs_into[0] if runs_into and others else ""
        head = (text or (title + ": {hub} with {n} other parts" if others else title + ": {hub}, in {n} places")).format(hub=hub, n=n, others=_together(others, group))
        if n == 1:
            head = f"{hub} and {others[0]} {PRESS}" if fs[0].touching else f"{title}: {hub} and {others[0]}" if others else f"{title}: {hub}"
    elif pair:
        text = runs_into[1] if runs_into and len(pair) == 2 else title + ": {pair}, in {n} places"
        head = text.format(pair=" and ".join(pair), n=len(fs))
    else:
        head = f"{title}, in {len(fs)} places"
        others = list(dict.fromkeys(_where_key(f.where) for f in fs))
    since = fs[0].since.get("rev", 0)
    return Alert(f"{rule}:{title}:{hub or '+'.join(pair)}{'~' * fs[0].touching}*{since}", fs, head, hub, others)


# ---- which change brought it

def date(root: Path, data: dict, findings: list[Finding], slot: str):
    """Say of every finding since which change it is there, as far as the checks have been watching. slot: which rules these are, since they aren't all run together."""
    path = Path(root) / ".atlas" / f"checked_{slot}.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        had, rev = {stem(k): v for k, v in old["keys"].items()}, int(old["rev"])
    except (OSError, ValueError, KeyError, TypeError):
        had, rev = None, data["rev"]
    new = []
    for f in findings:
        if had is None or stem(f.key) in had:
            f.since = (had or {}).get(stem(f.key)) or {}
        else:
            new.append(f)
    if new:
        steps = _steps(Path(root), data, rev)
        models: dict = {}
        for a in [*gather(new, data), *(Alert(f.key, [f], "") for f in new if f.waived)]:
            step = _cause(steps, a.worst, data, models) or {}
            for f in a.findings:
                f.since = {"rev": data["rev"], "note": "", "author": "", **{k: step[k] for k in ("rev", "note", "author", "time") if k in step}}
    path.parent.mkdir(parents=True, exist_ok=True)
    spare = path.with_name(f"{path.name}.{os.getpid()}")
    spare.write_text(json.dumps({"rev": data["rev"], "time": time.time(), "keys": {stem(f.key): f.since for f in findings}}), encoding="utf-8")
    os.replace(spare, path)


def _steps(root: Path, data: dict, rev: int) -> list[dict]:
    """The changes after a revision that can still be undone, the oldest first, each with the design before and after it."""
    from .doc import _filled
    out = []
    for f in sorted((root / ".atlas" / "history").glob("*.json"))[-LOOK_BACK:]:
        try:
            e = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if rev < e["rev"] <= data["rev"]:
            out.append({**e, "before": _filled({**e["before"], **({"solids": data.get("solids")} if e.get("same_solids") else {})})})
    for e, later in zip(out, [*(x["before"] for x in out[1:]), data]):
        e["after"] = later
    return out


def _cause(steps: list[dict], f: Finding, data: dict, models: dict) -> dict | None:
    if len(steps) < 2:
        return steps[0] if steps else None
    if f.rule == "M01":
        for i in range(len(steps) - 1, -1, -1):
            if not _overlap(steps[i]["before"], f.where["parts"], i, models):
                return steps[i]
        return None
    from .takeover import changes
    comps = data["assembly"]["components"]
    about = {str(x) for v in f.where.values() if isinstance(v, (list, tuple)) for x in v if isinstance(x, str)}
    about |= {comps[c]["part"] for c in about if c in comps}
    about |= {x.partition(".")[0] for x in about}
    for e in reversed(steps):
        if any(about & set(line.partition(": ")[0].split(".")) for line in changes(e["before"], e["after"])):
            return e
    return steps[-1]


def _overlap(data: dict, pair: list[str], i: int, models: dict) -> bool:
    """Whether two components were in the same space in an earlier design."""
    from .doc import Design
    from .mech.model import Model, _mat
    try:
        if i not in models:
            models[i] = Model.of(Design.from_data(data))
        a, b = (models[i].components[c] for c in pair)
    except Exception:       # that design was broken, or had other parts
        return False
    return a.placed and b.placed and (a.mesh.transform(_mat(a.loc)) ^ b.mesh.transform(_mat(b.loc))).volume() > .05


def in_words(since: dict) -> str:
    """Since when, such as: your change "plate size z 3 → 12 mm"."""
    if not since:
        return ""
    if not since.get("note"):
        return "New since the last check"
    return f"New since {'your change' if since.get('author') == 'you' else 'the assistant’s change'} “{since['note']}”"
