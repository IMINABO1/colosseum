"""Gives a real assistant whole jobs in Atlas and grades what it made. See README.md.

Each job runs in a program of its own (--drive), which may use another copy of Atlas (--source). Making the start
designs and grading always happen here, with this copy, so two versions are measured with the same ruler.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
READING = ("Read", "Glob", "Grep")
GRACE = 60      # seconds to connect before the clock starts, and to stop after it


# ---- in the program that drives one job. Only here may atlas be another copy, so nothing above imports it.

def provider_class(which: str):
    """claude or codex, or "file.py:Class" for a stand-in."""
    if ":" in which:
        file, _, name = which.rpartition(":")
        sys.path.append(str(Path(file).parent))
        return getattr(__import__(Path(file).stem), name)
    from atlas.agent import providers
    return next(p for p in providers.PROVIDERS if p.id == which)


def answer(q: dict, refused: list) -> str:
    """Let it use Atlas and read. Turn down commands, changes to files and everything else, and note it."""
    from atlas.agent.providers import allows
    if q["tool"].startswith("mcp__atlas__") or q["tool"] in READING:
        return allows(q["options"]) or ""
    refused.append({"tool": q["tool"], "input": str(q.get("input", ""))[:400]})
    return next((o["id"] for o in q["options"] if o["id"] in ("deny", "decline") or str(o.get("kind", "")).startswith("reject")), "")


class Told:
    """What the assistant's events add up to."""

    def __init__(self):
        self.steps: dict[str, dict] = {}
        self.blocks, self.last = [""], ""
        self.errors: list[str] = []
        self.numbers: dict = {}

    async def emit(self, e: dict):
        kind = e["type"]
        if kind == "text":
            self.blocks[-1] += e["text"]
        elif kind == "text_break":
            self.blocks.append("")
        elif kind == "tool":
            step = self.steps.setdefault(e["id"], {"tool": e["name"], "input": ""})
            step["input"] = e["input"] or step["input"]
            self.last, self.blocks = self.said() or self.last, [""]     # what came before a step isn't the answer
        elif kind == "tool_done":
            out = str(e.get("output", ""))
            if not e["ok"] or out.startswith("Nothing was changed"):
                self.errors.append(f"{e['name']}: {out[:400]}")
        elif kind == "error":
            self.errors.append(str(e["message"]))
        elif kind in ("usage", "context"):
            self.numbers.update({f"{kind}_{k}" if kind == "context" else k: v for k, v in e.items() if k not in ("type", "seconds") and v is not None})

    def said(self) -> str:
        return "\n".join(b.strip() for b in self.blocks if b.strip())

    def as_dict(self) -> dict:
        return {"tools": dict(Counter(s["tool"].removeprefix("mcp__atlas__") for s in self.steps.values())), "steps": list(self.steps.values()), "errors": self.errors, **self.numbers, "said": self.said() or self.last}


async def drive(provider, prompt: str, model: str, limit: float) -> dict:
    """One request to one assistant. ended: done, timeout, or error when the assistant itself failed."""
    told, refused, ended = Told(), [], "done"

    async def ask(q):
        return answer(q, refused)

    t0 = time.time()
    try:
        task = asyncio.ensure_future(provider.run(prompt, {"model": model, "pictures": []}, None, told.emit, ask))
        done, _ = await asyncio.wait({task}, timeout=limit)
        if done:
            task.result()
        else:
            ended = "timeout"
            await _quietly(provider.stop(), 5)
            task.cancel()
            await asyncio.wait({task}, timeout=15)
    except Exception as e:
        ended = "error"
        told.errors.append(f"{type(e).__name__}: {e}")
    return {"ended": ended, "seconds": round(time.time() - t0, 1), **told.as_dict(), "refused": refused}


async def _quietly(what, seconds):
    try:
        await asyncio.wait_for(what, seconds)
    except Exception:
        pass


def as_sent(root: Path, ask: str, tab: str) -> str:
    """The message as the chat sends it, with this copy's own words around it. ui.chat can't be imported outside Blender, so its text is read."""
    import atlas
    from atlas import view
    from atlas.doc import Design
    screen = view.describe(Design(root).data, tab, [], panels=[tab.lower()])
    view.save_screen(root, screen)
    chat = ast.parse((Path(atlas.__file__).parent / "ui" / "chat.py").read_text(encoding="utf-8"))
    style = next((ast.literal_eval(n.value) for n in chat.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "STYLE"), "")
    return f"Read atlas_guide before your first change.\n\n{ask}\n\n({screen})\n({style})"


async def _drive_job(job: dict) -> dict:
    import atlas
    from atlas.agent import providers
    root, proof = Path(job["root"]), Path(job["proof"])
    if Path(job["source"]) not in Path(atlas.__file__).resolve().parents:
        return {"ended": "error", "errors": [f"atlas came from {atlas.__file__}, not from {job['source']}"]}
    plain = providers.atlas_server

    def server(project_root):
        s = plain(project_root)
        spare = {k: os.environ[k] for k in ("ATLAS_DEPS", "ATLAS_NGSPICE", "ATLAS_JOBS_PHYSICS") if k in os.environ}      # Codex passes on only what it is told to
        return {**s, "args": [str(HERE / "serve.py")], "env": {**s["env"], **spare, "ATLAS_JOBS_SERVER": str(proof)}}
    providers.atlas_server = server

    provider = provider_class(job["provider"])(root)
    out = {"atlas_provider": atlas.__file__}
    try:
        st = await asyncio.wait_for(provider.status(), GRACE - 10)
        if not st.get("available"):
            return {**out, "ended": "unavailable", "errors": [st.get("reason", "")]}
        name = next((m["name"] for m in st.get("models", []) if m["id"] == job["model"] or job["model"] == "default" and m["default"]), job["model"])
        out |= {"model_name": name, **await drive(provider, as_sent(root, job["ask"], job["tab"]), job["model"], job["limit"])}
    except asyncio.TimeoutError:
        return {**out, "ended": "unavailable", "errors": ["it didn't connect in time"]}
    finally:
        if rpc := getattr(provider, "rpc", None):
            await _quietly(rpc.close(), 5)
    return {**out, "atlas_server": proof.read_text(encoding="utf-8") if proof.exists() else None}


def drive_main(file: Path):
    job = json.loads(file.read_text(encoding="utf-8"))
    try:
        got = asyncio.run(_drive_job(job))
    except Exception:
        got = {"ended": "error", "errors": [traceback.format_exc()[-1500:]]}
    Path(job["out"]).write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")


# ---- in the program that you start

def environment(source: Path | None) -> dict:
    """What the driving program starts with. A copy of the package has none of the programs that lie around the real one."""
    env = dict(os.environ)
    if "CLAUDECODE" in env:     # started from inside Claude Code: the assistant must sign in as it does from Atlas, not as part of that session
        env = {k: v for k, v in env.items() if not k.startswith(("CLAUDE", "ANTHROPIC_BASE_URL")) or k == "CLAUDE_CONFIG_DIR"}
    env |= {"PYTHONPATH": str(source or MODULES), "PYTHONIOENCODING": "utf-8"}
    if source:
        from atlas import env as deps
        from atlas.elec import spice
        from atlas.mech import engine
        physics = max((f for p in Path(engine.__file__).parents for f in (*(p / "build" / "bin").glob(f"*/{engine.FILE}"), *(p / "build" / "lib").glob(engine.FILE))), key=lambda f: f.stat().st_mtime, default=None)
        env |= {k: str(v) for k, v in (("ATLAS_DEPS", deps.deps_dir()), ("ATLAS_NGSPICE", spice.ngspice()), ("ATLAS_JOBS_PHYSICS", physics)) if v}
    return env


_grading = threading.Lock()     # the CAD kernel isn't safe to use from two threads


def run_job(job, provider="claude", model="default", source: Path | None = None, limit: float | None = None) -> dict:
    from jobs import Skip
    from atlas.doc import Design
    limit = limit or job.limit
    base = Path(tempfile.mkdtemp(prefix=f"atlas_job_{job.id}_"))
    root = base / job.id
    root.mkdir()
    out = {"job": job.id, "provider": provider, "model": model, "passed": None, "checks": [], "folder": str(root)}
    with _grading:
        try:
            job.start(root)
        except Skip as e:
            return {**out, "ended": "skipped", "errors": [str(e)]}
        was = Design(root).data
    given, result = base / "job.json", base / "result.json"
    given.write_text(json.dumps({"root": str(root), "source": str(source or MODULES), "provider": provider, "model": model, "ask": job.ask, "tab": job.tab, "limit": limit, "proof": str(base / "server.txt"), "out": str(result)}), encoding="utf-8")
    child = subprocess.Popen([sys.executable, str(HERE / "run.py"), "--drive", str(given)], env=environment(source), cwd=base, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _, err = child.communicate(timeout=limit + 2 * GRACE)
    except subprocess.TimeoutExpired:
        _end(child)
        err = b"it had to be stopped"
    except BaseException:
        _end(child)
        raise
    got = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {"ended": "error", "errors": [err.decode("utf-8", "replace")[-1500:]]}
    out |= got
    if got["ended"] == "unavailable":
        return out
    with _grading:
        out["checks"] = [c.as_dict() for c in grade(job, root, got.get("said", ""), was)]
    out["passed"] = got["ended"] == "done" and all(c["ok"] for c in out["checks"])
    return out


def grade(job, root: Path, said: str, was: dict) -> list:
    from jobs import Check
    from atlas.doc import Design
    try:
        return job.grade(Design(root), said, was)
    except Exception as e:
        return [Check("the result can be graded", False, f"{type(e).__name__}: {e}")]


def _end(child):
    """Stop it with everything it started."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True)
    else:
        child.kill()
    child.wait()


def verdict(r: dict) -> str:
    return r["ended"] if r["ended"] != "done" else "pass" if r["passed"] else "FAIL"


def show(r: dict):
    print(f"{verdict(r):<11} {r['job']:<9} {r.get('seconds', 0):>6.0f} s  {sum(r.get('tools', {}).values()):>3} steps  {' '.join(r.get('said', '').split())[:160]}")
    for c in r["checks"]:
        if not c["ok"]:
            print(f"    not so: {c['what']}. Got {c.get('got')}" + (f", want {c['want']}" if "want" in c else ""))
    for e in r.get("errors", [])[:4] if verdict(r) != "pass" else ():
        print(f"    {' '.join(e.split())[:200]}")
    if r.get("refused"):
        print(f"    refused: {', '.join(x['tool'] for x in r['refused'])}")
    sys.stdout.flush()


def compare(a: dict, b: dict) -> str:
    def cell(rs):
        ran = [r for r in rs if r["passed"] is not None]
        if not ran:
            return f"{rs[0]['ended'] if rs else '-':>8}{'':>9}{'':>7}"
        mean = lambda f: sum(map(f, ran)) / len(ran)
        return f"{sum(r['passed'] for r in ran)}/{len(ran)}".rjust(8) + f"{mean(lambda r: r.get('seconds', 0)):>7.0f} s" + f"{mean(lambda r: sum(r.get('tools', {}).values())):>7.1f}"
    of = lambda run, j: [r for r in run["results"] if r["job"] == j]
    names = sorted({r["job"] for run in (a, b) for r in run["results"]})
    rows = [f"{'':<10}{(a['label'] or 'a')[:22]:>24}   {(b['label'] or 'b')[:22]:>24}", f"{'job':<10}{'passed':>8}{'time':>9}{'steps':>7}   {'passed':>8}{'time':>9}{'steps':>7}"]
    rows += [f"{j:<10}{cell(of(a, j))}   {cell(of(b, j))}" for j in names]
    return "\n".join([*rows, f"{'all':<10}{cell(a['results'])}   {cell(b['results'])}"])


SKILLS = ("cad", "circuits", "space", "code")


def ranking(run: dict) -> str:
    """The models side by side, the best first: what each got right of every kind of job, how long it took and what it cost."""
    from jobs import JOBS
    of: dict[str, list] = {}
    for r in run["results"]:
        of.setdefault(f"{r['provider']}:{r['model']}", []).append(r)

    def share(rs) -> float | None:
        ran = [r["passed"] for r in rs if r["passed"] is not None]
        return sum(ran) / len(ran) if ran else None

    def line(who, rs):
        ran, costs = [r for r in rs if r["passed"] is not None], [r["cost_usd"] for r in rs if r.get("cost_usd") is not None]
        by = [share([r for r in rs if r["job"] in JOBS and JOBS[r["job"]].skill == s]) for s in SKILLS]
        known = [b for b in by if b is not None]
        return (sum(known) / len(known) if known else -1, f"{who[-30:]:<30}" + "".join(f"{'-' if b is None else f'{b:.0%}':>10}" for b in (sum(known) / len(known) if known else None, *by)) +
                (f"{sum(r.get('seconds', 0) for r in ran) / len(ran):>8.0f} s" if ran else f"{rs[0]['ended']:>10}") + (f"{sum(costs) / len(costs):>9.2f}" if costs else f"{'-':>9}") + f"{len(ran):>7}")
    names = {f"{r['provider']}:{r['model']}": r.get("model_name") for r in run["results"]}
    rows = sorted((line(f"{names[k] or k}" if list(names.values()).count(names[k]) == 1 else k, rs) for k, rs in of.items()), key=lambda r: -r[0])
    return "\n".join([f"{'model':<30}{'overall':>10}" + "".join(f"{s:>10}" for s in SKILLS) + f"{'time':>10}{'$/job':>9}{'runs':>7}", *(r for _, r in rows)])


async def _models() -> list[str]:
    from atlas.agent import providers
    out = []
    for p in providers.PROVIDERS:
        if p.id not in ("claude", "codex"):
            continue
        a = p(Path(tempfile.gettempdir()))
        try:
            st = await asyncio.wait_for(a.status(), GRACE)
            out += [f"{p.id}:{m['id']}  {m['name']}" for m in st.get("models", [])] if st.get("available") else [f"{p.id}: {st.get('reason')}"]
        finally:
            if rpc := getattr(a, "rpc", None):
                await _quietly(rpc.close(), 5)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", default="", help="names with commas between; all of them if left out")
    ap.add_argument("--provider", default="claude", help="claude or codex")
    ap.add_argument("--model", default="default")
    ap.add_argument("--models", default="", help="several to rank, such as claude:opus,claude:sonnet,codex:default")
    ap.add_argument("--list-models", action="store_true", help="the models your sign-ins offer; it runs no job")
    ap.add_argument("--skill", default="", choices=["", *SKILLS], help="only the jobs of one kind")
    ap.add_argument("--rank", type=Path, metavar="JSON", help="show the table of an earlier run of several models")
    ap.add_argument("--label", default="", help="what to call this run")
    ap.add_argument("--out", type=Path, help="where the results go, a .json file")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--limit", type=float, help="seconds for each job, instead of the job's own")
    ap.add_argument("--source", type=Path, help="a folder that holds another copy of the atlas package")
    ap.add_argument("--compare", nargs=2, type=Path, metavar="JSON")
    ap.add_argument("--drive", type=Path, help=argparse.SUPPRESS)
    o = ap.parse_args(argv)
    if o.drive:
        drive_main(o.drive)
        return 0
    if o.compare:
        print(compare(*(json.loads(f.read_text(encoding="utf-8")) for f in o.compare)))
        return 0
    if str(MODULES) not in sys.path:
        sys.path.insert(0, str(MODULES))
    from jobs import JOBS
    if o.list_models:
        print("\n".join(asyncio.run(_models())))
        return 0
    if o.rank:
        print(ranking(json.loads(o.rank.read_text(encoding="utf-8"))))
        return 0
    names = [n.strip() for n in o.jobs.split(",") if n.strip()] or [n for n, j in JOBS.items() if o.skill in ("", j.skill)]
    if wrong := [n for n in names if n not in JOBS]:
        ap.error(f"there is no job {', '.join(wrong)}; there is {', '.join(JOBS)}")
    who = [m.strip().rsplit(":", 1) for m in o.models.split(",") if m.strip()] or [[o.provider, o.model]]
    if any(len(w) != 2 or w[0] not in ("claude", "codex") and ":" not in w[0] for w in who):
        ap.error("the provider is claude or codex" + (", and a model is written claude:opus" if o.models else ""))
    source = o.source.resolve() if o.source else None
    if source and not (source / "atlas" / "agent" / "providers.py").is_file():
        ap.error(f"{source} doesn't hold a copy of the atlas package")
    label = o.label or time.strftime("%Y-%m-%d_%H-%M")
    file = (o.out or Path(tempfile.gettempdir()) / "atlas_jobs" / f"{label}.json").resolve()
    file.parent.mkdir(parents=True, exist_ok=True)
    run = {"label": label, "provider": ", ".join(dict.fromkeys(p for p, _ in who)), "model": ", ".join(m for _, m in who), "source": str(source or MODULES), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    saving = threading.Lock()

    def one(what):
        name, (provider, model) = what
        try:
            r = {**run_job(JOBS[name], provider, model, source, o.limit), "label": label}
        except Exception:
            r = {"job": name, "provider": provider, "model": model, "label": label, "passed": None, "checks": [], "ended": "error", "errors": [traceback.format_exc()[-1500:]]}
        with saving:
            run["results"].append(r)
            file.write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
            show(r)

    with ThreadPoolExecutor(max(1, o.parallel)) as pool:
        list(pool.map(one, [(n, w) for _ in range(max(1, o.repeat)) for n in names for w in who]))
    ran = [r for r in run["results"] if r["passed"] is not None]
    if len(who) > 1:
        print(ranking(run))
    print(f"{sum(r['passed'] for r in ran)} of {len(ran)} passed. Results: {file}")
    return 0 if ran and all(r["passed"] for r in ran) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
