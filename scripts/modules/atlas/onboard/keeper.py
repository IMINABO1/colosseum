"""This runs on the real Raspberry Pi or Jetson, with nothing but its own Python (3.8 or later). Colosseum sends it there over SSH each time it connects.

As a visitor it answers Colosseum for as long as the connection lasts. As a keeper it stays there with the design's program, so that the program goes on when the connection ends: it holds the last of what the program printed, passes on what is typed, and ends it when asked."""
import codecs
import collections
import hashlib
import json
import os
import platform
import select
import signal
import socket
import subprocess
import sys
import time

HOME = os.path.join(os.path.expanduser("~"), "atlas_program")
OWN = os.path.join(HOME, ".atlas")
DOOR, ABOUT, LAST, TROUBLE = (os.path.join(OWN, name) for name in ("door", "about.json", "last.json", "trouble.txt"))
SETTINGS = "settings.env"
KEPT = 200000           # characters of what it printed that are kept for whoever looks later
BEHIND = 2000000        # bytes that may wait for a slow connection
ENDING = ((signal.SIGINT, 4), (signal.SIGTERM, 2), (signal.SIGKILL, 3))        # Ctrl C first, so that it can let go of its pins


def read(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write(path, body):
    new = path + ".new"
    with open(new, "wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(new, path)


def python():
    """What runs the program: the environment beside it, if the person made one there."""
    own = os.path.join(HOME, "venv", "bin", "python3")
    return own if os.path.exists(own) else sys.executable


def settings():
    """The keys and settings that the person gave the program on the board itself."""
    out = {}
    try:
        with open(os.path.join(HOME, SETTINGS), encoding="utf-8") as f:
            for line in f:
                name, sign, value = line.strip().partition("=")
                if sign and not name.startswith("#"):
                    out[name.replace("export ", "").strip()] = value.strip().strip("'\"")
    except OSError:
        pass
    return out


# ---- the keeper

class Client:
    def __init__(self, s):
        self.s, self.out, self.rest, self.lost = s, b"", b"", False

    def say(self, what):
        if len(self.out) > BEHIND:
            self.lost = True
            return
        if self.lost:
            self.lost = False
            self.out += json.dumps({"note": "Some of what it printed is missing here, because the connection was too slow for it"}).encode() + b"\n"
        self.out += json.dumps(what).encode() + b"\n"


def keep():
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    about = read(ABOUT)
    if os.path.exists(DOOR):
        os.unlink(DOOR)
    door = socket.socket(socket.AF_UNIX)
    os.umask(0o077)
    door.bind(DOOR)
    door.listen(4)
    os.umask(0o022)
    p = subprocess.Popen([python(), "-u", about["main"]], cwd=HOME, env={**os.environ, **settings(), "PYTHONUNBUFFERED": "1"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    began = time.monotonic()
    for f in (p.stdin, p.stdout, door):
        os.set_blocking(f.fileno(), False)
    text, tail, size, clients, open_ = codecs.getincrementaldecoder("utf-8")("replace"), collections.deque(), 0, [], True
    stage, due, how = -1, 0.0, ""

    def tell(what):
        for c in clients:
            c.say(what)

    def hear():
        """Take what it printed. Whether there was anything."""
        nonlocal size, open_
        try:
            got = os.read(p.stdout.fileno(), 65536)
        except BlockingIOError:
            return False
        open_ = bool(got)
        if said := text.decode(got, not got):
            row = {"t": time.monotonic(), "got": said}
            tail.append(row)
            size += len(said)
            while size > KEPT and len(tail) > 1:
                size -= len(tail.popleft()["got"])
            tell(row)
        return open_

    while True:
        ready, _, _ = select.select([door, *([p.stdout] if open_ else []), *(c.s for c in clients)], [], [], .02 if any(c.out for c in clients) else .1 if stage >= 0 else .25)
        if door in ready:
            s, _ = door.accept()
            s.setblocking(False)
            c = Client(s)
            clients.append(c)
            c.say({"runs": True, "began": began, "ref": about.get("ref"), "mark": about.get("mark")})
            for row in tail:
                c.say(row)
        if open_ and p.stdout in ready:
            hear()
        for c in list(clients):
            try:
                if c.s in ready:
                    if not (got := c.s.recv(65536)):
                        raise OSError
                    *whole, c.rest = (c.rest + got).split(b"\n")
                    for m in map(json.loads, whole):
                        if "type" in m:
                            try:
                                os.write(p.stdin.fileno(), m["type"].encode())
                            except BlockingIOError:
                                c.say({"note": "The program isn't taking what is sent to it"})
                            except OSError:
                                c.say({"note": "The program doesn't read what is sent to it"})
                        elif m.get("stop") and stage < 0:
                            stage, due = 0, 0.0
                if c.out:
                    c.out = c.out[c.s.send(c.out):]
            except BlockingIOError:
                pass
            except OSError:
                clients.remove(c)
                c.s.close()
        if p.poll() is not None:
            for _ in range(100):
                if not hear():
                    break
            break
        if stage >= 0 and time.monotonic() > due and stage < len(ENDING):
            what, wait = ENDING[stage]
            how = signal.Signals(what).name
            try:
                os.killpg(p.pid, what)
            except OSError:
                pass
            stage, due = stage + 1, time.monotonic() + wait
    if stage >= 0:
        try:
            os.killpg(p.pid, signal.SIGKILL)        # what it had started itself
        except OSError:
            pass
    end = {"runs": False, "began": began, "ended": time.monotonic(), "code": p.returncode, "how": how, "ref": about.get("ref"), "mark": about.get("mark")}
    write(LAST, json.dumps({**end, "boot": boot(), "tail": list(tail)}).encode())
    os.unlink(DOOR)
    tell(end)
    until = time.monotonic() + 3
    while any(c.out for c in clients) and time.monotonic() < until:
        for c in clients:
            try:
                c.out = c.out[c.s.send(c.out):] if c.out else b""
            except BlockingIOError:
                time.sleep(.02)
            except OSError:
                c.out = b""


# ---- the visitor

def boot():
    """Different each time the board was switched on, since its clock starts again then."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""


def model():
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            with open(path, "rb") as f:
                return f.read().decode("utf-8", "replace").strip("\0 \n")
        except OSError:
            pass
    return ""


def serial():
    """A number that is this board's own, but that tells nothing about it."""
    try:
        with open("/etc/machine-id") as f:
            return hashlib.sha256(b"atlas " + f.read().strip().encode()).hexdigest()[:16]
    except OSError:
        return ""


def called(body):
    return hashlib.sha256(body).hexdigest()


def meet():
    """The keeper, if there is one."""
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(DOOR)
        return s
    except OSError:
        s.close()
        return None


def stop():
    """End the program that runs. Returns what that took, or nothing if none ran."""
    if (s := meet()) is None:
        return ""
    s.sendall(b'{"stop": true}\n')
    s.settimeout(sum(wait for _, wait in ENDING) + 5)
    rest = b""
    try:
        while got := s.recv(65536):
            *whole, rest = (rest + got).split(b"\n")
            for m in map(json.loads, whole):
                if m.get("runs") is False:
                    return m["how"] or "itself"
    except socket.timeout:
        raise RuntimeError("the program that runs on the board couldn't be ended. Switch the board off and on")
    except OSError:
        pass
    return "itself"         # it was over just before


def put(m):
    """Put new files in the place of the old ones. Nothing changes if they can't run here."""
    files = {name: text.encode() for name, text in m["files"].items()}
    if any(os.path.basename(name) != name or name.startswith(".") for name in files):
        raise RuntimeError("a file of the program has a name that can't be used there")
    for name, body in files.items():
        if name.endswith(".py"):
            try:
                compile(body, name, "exec")
            except (SyntaxError, ValueError) as e:
                raise RuntimeError("the board has Python %s, which can't read %s%s: %s" % (platform.python_version(), name, " line %s" % e.lineno if getattr(e, "lineno", None) else "", getattr(e, "msg", e)))
    look = "import importlib.util as u, json, sys; print(json.dumps([m for m in sys.argv[1:] if u.find_spec(m) is None]))"
    got = subprocess.run([python(), "-c", look, *m["needs"]], cwd="/", stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        lacks = json.loads(got.stdout.decode().splitlines()[-1])
    except (ValueError, IndexError):
        raise RuntimeError("the board's Python doesn't run: %s" % got.stderr.decode("utf-8", "replace").strip()[-200:])
    if lacks:
        return {"lacks": lacks}
    os.makedirs(OWN, exist_ok=True)
    had = (read(ABOUT) or {}).get("files", {})
    for name, body in files.items():
        write(os.path.join(OWN, name + ".next"), body)
    how, kept = stop(), []
    for name in sorted({*files, *had}):
        path = os.path.join(HOME, name)
        try:
            with open(path, "rb") as f:
                there = f.read()
        except OSError:
            there = None
        if there is not None and called(there) != had.get(name) and there != files.get(name):
            spare = "%s.before-%s" % (name, time.strftime("%Y%m%d-%H%M%S"))
            os.replace(path, os.path.join(HOME, spare))
            kept.append([name, spare])
        elif there is not None and name not in files:
            os.unlink(path)
    for name in files:
        os.replace(os.path.join(OWN, name + ".next"), os.path.join(HOME, name))
    write(ABOUT, json.dumps({"files": {name: called(body) for name, body in files.items()}, "main": m["main"], "ref": m["ref"], "mark": m["mark"]}).encode())
    have = {**os.environ, **settings()}
    return {"lacks": [], "kept": kept, "how": how, "unset": [name for name in m["asks_for"] if name not in have]}


def start():
    """Start the program from its beginning, after ending it if it runs."""
    if read(ABOUT) is None:
        raise RuntimeError("no program was put on this board yet")
    how = stop()
    with open(os.path.join(OWN, "keeper.py"), "wb") as f:
        f.write(SOURCE)
    if os.path.exists(LAST):
        os.unlink(LAST)
    with open(TROUBLE, "wb") as trouble:
        p = subprocess.Popen([sys.executable, os.path.join(OWN, "keeper.py")], cwd=HOME, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=trouble, start_new_session=True)
    until = time.monotonic() + 10
    while time.monotonic() < until:
        if s := meet():
            return s, how
        if p.poll() is not None:
            break
        time.sleep(.02)
    last = read(LAST) or {}
    if p.poll() == 0 and last.get("boot") == boot():
        return None, how        # it was over before anybody could look
    with open(TROUBLE, encoding="utf-8", errors="replace") as f:
        raise RuntimeError("the program couldn't be started: %s" % (f.read().strip().splitlines() or ["the board is too busy"])[-1])


def visit():
    to, link, rest, came, passed, over = sys.stdout.buffer, None, b"", b"", False, False

    def say(what):
        to.write(json.dumps(what).encode() + b"\n")
        to.flush()

    def last():
        """What is left of a program that has ended."""
        was = read(LAST)
        if was and was.pop("boot") == boot():
            tail = was.pop("tail")
            if not passed:
                for row in [{**was, "runs": True}, *tail]:
                    say(row)
            say(was)
        else:
            say({"runs": False})

    say({"hello": 1, "model": model(), "system": platform.system(), "python": platform.python_version(), "serial": serial(), "clock": time.monotonic()})
    while True:
        ready, _, _ = select.select([0, *([link] if link else [])], [], [])
        if link and link in ready:
            try:
                got = link.recv(65536)
            except OSError:
                got = b""
            if got:
                *whole, rest = (rest + got).split(b"\n")
                for raw in whole:
                    passed, over = True, raw.startswith(b'{"runs": false')
                    to.write(raw + b"\n")
                to.flush()
            else:
                link.close()
                link, rest = None, b""
                if not over:
                    last()
        if 0 not in ready:
            continue
        got = os.read(0, 65536)
        if not got:
            return
        *whole, came = (came + got).split(b"\n")
        for m in map(json.loads, whole):
            try:
                out = {}
                if m["do"] == "clock":
                    out["clock"] = time.monotonic()
                elif m["do"] == "put":
                    out = put(m)
                elif m["do"] == "follow":
                    link, rest, passed = meet(), b"", False
                elif m["do"] == "start":
                    if link:
                        link.close()
                    link, passed = None, False
                    (link, out["how"]), rest = start(), b""
                elif m["do"] == "stop":
                    out["how"] = stop()
                elif m["do"] == "type":
                    if link is None:
                        raise RuntimeError("no program is running on the board")
                    link.sendall(json.dumps({"type": m["text"]}).encode() + b"\n")
                say({"id": m["id"], **out})
                if m["do"] in ("follow", "start") and link is None:
                    last()
            except (OSError, RuntimeError) as e:
                say({"id": m["id"], "error": str(e)})


if __name__ == "__main__":
    if "SOURCE" in globals():
        visit()
    else:
        keep()
