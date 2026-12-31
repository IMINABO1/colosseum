"""Runs the Python program of a simulated Raspberry Pi or Jetson: python run.py. Colosseum starts it, and talks to it over its standard input and output."""
import ast
import atexit
import builtins
import functools
import importlib.abc
import importlib.util
import inspect
import os
import sys
import traceback
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
sys.path.insert(0, HERE)
import atlas_sim as sim  # noqa: E402
from uncovered import uncovered  # noqa: E402

sys.path.remove(HERE)

STAND_INS = {f.partition(".")[0] for f in os.listdir(os.path.join(HERE, "lib"))}


class Program(SourceFileLoader):
    """A file of the program. A function whose time was given takes that long."""

    def source_to_code(self, data, path, **more):
        return compile(timed(ast.parse(data, path)), path, "exec", dont_inherit=True)

    def get_code(self, name):
        return self.source_to_code(self.get_data(self.path), self.path)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        root = name.partition(".")[0]
        own = os.path.join(sim.FACTS["files"], f"{name}.py")
        if os.path.isfile(own):
            return importlib.util.spec_from_file_location(name, own, loader=Program(name, own))
        if what := uncovered(root):
            sim.lacks(root, f"That is for {what}")
            raise ModuleNotFoundError(f"Colosseum has no stand-in for {root}, so a simulation can't run what uses it", name=name)
        if root in STAND_INS and root != name and not any(os.path.exists(os.path.join(HERE, "lib", *name.split(".")) + end) for end in (".py", "")):
            sim.lacks(name)
            raise ModuleNotFoundError(f"Colosseum's stand-in for {root} has no {name}", name=name)
        return None


def timed(tree):
    """Mark the functions whose time was given."""
    def walk(node, inside):
        for x in ast.iter_child_nodes(node):
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{inside}{x.name}"
                if name in sim.FACTS["takes"]:
                    mark = ast.parse(f"__atlas_takes__({name!r})", mode="eval").body
                    for n in ast.walk(mark):
                        ast.copy_location(n, x)
                    x.decorator_list.append(mark)
                walk(x, f"{name}.")
            else:
                walk(x, f"{inside}{x.name}." if isinstance(x, ast.ClassDef) else inside)
    walk(tree, "")
    return tree


def takes(name):
    seconds = sim.FACTS["takes"][name]

    def mark(f):
        if inspect.iscoroutinefunction(f):
            @functools.wraps(f)
            async def slow(*a, **k):
                import asyncio
                began = sim.now
                try:
                    return await f(*a, **k)
                finally:
                    await asyncio.sleep(max(began + seconds - sim.now, 0))
        else:
            @functools.wraps(f)
            def slow(*a, **k):
                began = sim.now
                try:
                    return f(*a, **k)
                finally:
                    sim.sleep(max(began + seconds - sim.now, 0))
        return slow
    return mark


def settle_chance():
    """Random numbers are other ones on the real board each time. Here they are the same in each run."""
    import random
    random.seed(0)
    if "numpy" in sim.FACTS["imports"]:
        import numpy
        numpy.random.seed(0)


def no_second_process():
    import multiprocessing.process as mp

    def start(self):
        sim.lacks("multiprocessing", "Colosseum can only keep the clock of one process. Use threads in a simulation")
        raise RuntimeError("Colosseum can't simulate a program that starts a second Python process")
    mp.BaseProcess.start = start


def worst(e):
    """What went wrong, in one line, and where in the program's own files."""
    text = "".join(traceback.format_exception_only(type(e), e)).strip()
    frames = traceback.extract_tb(e.__traceback__)
    own = [f for f in frames if os.path.normcase(f.filename).startswith(os.path.normcase(sim.FACTS["files"]))]
    if isinstance(e, SyntaxError) and e.filename:
        return f"{type(e).__name__}: {e.msg}", f"{os.path.basename(e.filename)}:{e.lineno}"
    return " ".join(text.split()), f"{os.path.basename(own[-1].filename)}:{own[-1].lineno}" if own else ""


def main():
    reads, writes = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    hole = os.open(os.devnull, os.O_RDWR)
    os.dup2(hole, 0)
    os.dup2(2, 1)       # what a library in C prints mustn't end up between the messages
    sim.connect(reads, writes)
    facts, _ = sim.hear()
    sim.FACTS.update(facts)
    sys.path[:0] = [facts["files"], os.path.join(HERE, "lib")]
    sys.path.append(os.path.join(HERE, "fallback"))
    sys.modules["atlas_sim"] = sim
    builtins.__atlas_takes__ = takes
    sim.take_over()
    sim.take_over_asyncio()
    sys.meta_path.insert(0, Finder())
    no_second_process()
    path = os.path.join(facts["files"], facts["main"])
    sys.argv[:] = [path]
    os.chdir(facts["files"])
    sim.look_after()
    end = {"why": "", "spot": ""}
    for part in (lambda: run(path), sim.finish_threads, atexit._run_exitfuncs):
        try:
            part()
        except SystemExit as e:
            if not isinstance(e.code, (int, type(None))):
                print(e.code, file=sys.stderr)
        except BaseException as e:
            if not end["why"]:
                end["why"], end["spot"] = worst(e)
                traceback.print_exception(type(e), e, own_part(e.__traceback__))
    sim.screen.send()
    sim.tell(op="end", at=sim.now, **end)
    os._exit(0)


def run(path):
    settle_chance()
    if "cv2" in sim.FACTS["imports"]:
        import atlas_cv
        atlas_cv.put_camera_in()
    loader = Program("__main__", path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location("__main__", path, loader=loader))
    module.__spec__ = None
    sys.modules["__main__"] = module
    exec(loader.get_code("__main__"), module.__dict__)


def own_part(tb):
    """A trace from where the program's own files begin."""
    while tb is not None and not sim.is_own(tb.tb_frame.f_code):
        tb = tb.tb_next
    return tb


if __name__ == "__main__":
    main()
