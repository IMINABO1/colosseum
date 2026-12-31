"""The clock and the pins of a simulated Raspberry Pi or Jetson, inside the program that runs on it.

Colosseum keeps the time. The program's own work takes none of it, so time only goes on while all of its threads wait, or a little with each call.
Only one thread runs at a time, and which one is decided here and not by the computer, so that the same run gives the same result again."""
import _thread
import heapq
import io
import itertools
import json
import os
import struct
import sys
import threading
import time as _time
from collections import deque

PIN_COST = 20e-6        # s that one use of a pin takes: about what Python needs for it on such a board
LOOK_COST = 1e-6        # s that looking at the clock takes
LATEST = 1e-3           # s that this clock may be ahead before Atlas is told
EPOCH = 1767258000.0    # what the board's calendar says as the program starts: 1 January 2026, 9:00 UTC

_sleep, _clock, _new_lock, _new_thread = _time.sleep, _time.monotonic, _thread.allocate_lock, _thread.start_new_thread

FACTS = {"pins": {}, "cameras": {}, "jetson": False, "takes": {}, "files": "", "model": ""}
now = 0.0
_told = 0.0             # up to when Atlas knows of our time
asked = 0               # how often Atlas was asked something, which shows that the program isn't stuck


# ---- the line to Atlas

_in = _out = None
_writing = _new_lock()


def connect(reads, writes):
    global _in, _out
    _in, _out = reads, writes


def tell(blob=b"", **what):
    """Say something that needs no answer."""
    text = json.dumps(what).encode()
    with _writing:
        _out.write(struct.pack("<II", len(text), len(blob)) + text + blob)
        _out.flush()


def hear():
    head = _in.read(8)
    if len(head) < 8:
        os._exit(0)     # Atlas is gone or has had enough
    a, b = struct.unpack("<II", head)
    return json.loads(_in.read(a)), _in.read(b) if b else b""


def _request(what, blob=b""):
    global now, _told, asked
    screen.send()
    asked += 1
    tell(blob, **what)
    got, more = hear()
    now = max(now, got["now"])
    _told = now
    for t, pin, level in got.get("edges", ()):
        for f in tuple(_watchers.get(pin, ())):
            f(level, t)
    for port, text in got.get("heard", {}).items():
        if port in ports:
            ports[port].arrived(bytes.fromhex(text))
    if got.get("typed"):
        keys.arrived(got["typed"])
    return got, more


def ask(op, blob=b"", cost=PIN_COST, **what):
    """Have Atlas do something, which is done when the call ends."""
    global now
    now += cost
    got, more = _request({"op": op, "at": now, **what}, blob)
    _others()
    if "error" in got:
        raise OSError(got["errno"], got["error"]) if got.get("errno") else RuntimeError(got["error"])
    return more if more else got.get("value")


# ---- whose turn it is

class Turn:

    def __init__(self):
        self.go = _new_lock()
        self.go.acquire()
        self.waits = self.woken = self.done = False
        self.ticket, self.joiners = 0, []


_turns = {}             # by the thread's number
_ready, _asleep, _count = deque(), [], itertools.count()
running = None


def me():
    turn = _turns.get(_thread.get_ident())
    if turn is None:
        raise RuntimeError("a thread that Python didn't start used the board; Colosseum can't follow that")
    return turn


def _next():
    global now
    while not _ready:
        while _asleep and (_asleep[0][2].ticket != _asleep[0][3] or not _asleep[0][2].waits):
            heapq.heappop(_asleep)
        until = _asleep[0][0] if _asleep else None
        if until is not None and until <= now:
            turn = heapq.heappop(_asleep)[2]
            turn.waits = False
            _ready.append(turn)
        else:
            _request({"op": "wait", "at": until})
    return _ready.popleft()


def _hand_on(mine):
    global running
    turn = _next()
    if turn is not mine:
        running = turn
        turn.go.release()
        if mine is not None:
            mine.go.acquire()


def park(until=None):
    """Wait until wake() is called for this thread, or until this moment. True if it was woken."""
    mine = me()
    mine.waits, mine.woken = True, False
    mine.ticket += 1
    if until is not None:
        heapq.heappush(_asleep, (until, next(_count), mine, mine.ticket))
    _hand_on(mine)
    return mine.woken


def wake(turn):
    if turn.waits:
        turn.waits, turn.woken = False, True
        _ready.append(turn)


def _others():
    """Let the threads go first whose time has come."""
    if _ready or _asleep and _asleep[0][0] <= now:
        mine = me()
        while _asleep and _asleep[0][0] <= now:
            turn, ticket = heapq.heappop(_asleep)[2:]
            if turn.waits and turn.ticket == ticket:
                turn.waits = False
                _ready.append(turn)
        if _ready:
            _ready.append(mine)
            _hand_on(mine)


def pass_time(cost=LOOK_COST):
    """The little that a call takes, so that a loop that waits for a time gets there."""
    global now
    if _thread.get_ident() not in _turns:
        return
    now += cost
    if now - _told > LATEST:
        _request({"op": "wait", "at": now})
    _others()


def sleep(seconds):
    if seconds < 0:
        raise ValueError("sleep length must be non-negative")
    park(now + max(float(seconds), LOOK_COST))


# ---- what threading is made of

class Lock:
    def __init__(self):
        self._held, self._line = False, deque()

    def acquire(self, blocking=True, timeout=-1):
        if not blocking and timeout != -1:
            raise ValueError("can't specify a timeout for a non-blocking call")
        if not self._held:
            self._held = True
            return True
        if not blocking or timeout == 0:
            pass_time()
            return False
        until, mine = None if timeout is None or timeout < 0 else now + timeout, me()
        while self._held:
            self._line.append(mine)
            if not park(until):
                self._line.remove(mine)
                return False
        self._held = True
        return True

    def release(self):
        if not self._held:
            raise RuntimeError("release unlocked lock")
        self._held = False
        if self._line:
            wake(self._line.popleft())

    def locked(self):
        return self._held

    acquire_lock, release_lock, locked_lock = acquire, release, locked

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()

    def _at_fork_reinit(self):
        self.__init__()


_start, _begin, _join = threading.Thread.start, threading.Thread._bootstrap, threading.Thread.join


def _thread_start(self):
    if not self._started.is_set():
        self._turn = Turn()
        _ready.append(self._turn)
    _start(self)


def _thread_begin(self):
    turn = self._turn
    _turns[_thread.get_ident()] = turn
    turn.go.acquire()
    try:
        _begin(self)
    finally:
        _leave(turn)


def _leave(turn):
    turn.done = True
    for other in turn.joiners:
        wake(other)
    del _turns[_thread.get_ident()]
    _hand_on(None)


def _thread_join(self, timeout=None):
    turn = getattr(self, "_turn", None)
    if turn is not None and turn is not me():
        until = None if timeout is None else now + max(timeout, 0)
        while not turn.done:
            turn.joiners.append(me())
            if not park(until):
                return
    _join(self, timeout)


def _bare_thread(function, args=(), kwargs=None):
    t = threading.Thread(target=function, args=args, kwargs=kwargs or {}, daemon=True)
    t.start()
    return t.ident


# ---- what is typed, and what is printed

class Keys(io.TextIOBase):
    """The keyboard: what someone sends to the board while it is simulated."""
    encoding, errors = "utf-8", "replace"

    def __init__(self):
        self.text, self.waiting = "", []

    def arrived(self, text):
        self.text += text
        for turn in self.waiting:
            wake(turn)
        self.waiting = []

    def _until(self, fine):
        while not fine():
            self.waiting.append(me())
            park()

    def readable(self):
        return True

    def fileno(self):
        raise io.UnsupportedOperation("fileno")

    def isatty(self):
        return True

    def readline(self, size=-1):
        self._until(lambda: "\n" in self.text or 0 <= size <= len(self.text))
        n = self.text.find("\n") + 1 or len(self.text)
        n = min(n, size) if size >= 0 else n
        line, self.text = self.text[:n], self.text[n:]
        return line

    def read(self, size=-1):
        self._until(lambda: 0 <= size <= len(self.text))
        text, self.text = self.text[:size], self.text[size:]
        return text


class Screen:
    """What is printed goes to Atlas a line at a time, with when it was."""

    def __init__(self):
        self.parts = []

    def put(self, text):
        self.parts.append([now, text])
        if "\n" in text:
            self.send()

    def send(self):
        if self.parts:
            parts, self.parts = self.parts, []
            tell(op="say", said=parts)


class _Bytes(io.RawIOBase):
    def writable(self):
        return True

    def write(self, data):
        screen.put(bytes(data).decode("utf-8", "replace"))
        return len(data)


class Printed(io.TextIOBase):
    encoding, errors = "utf-8", "replace"

    def __init__(self):
        self.buffer = _Bytes()

    def writable(self):
        return True

    def isatty(self):
        return False

    def reconfigure(self, **_):
        pass

    def write(self, text):
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        if text:
            screen.put(text)
            pass_time(PIN_COST)
        return len(text)

    def flush(self):
        if _thread.get_ident() in _turns:
            screen.send()


keys, screen = Keys(), Screen()


# ---- pins

_watchers = {}          # what is called at each change of a pin
_works = deque()        # the program's own functions that are to be called because a pin changed
_settling = {}          # changes that only count once the pin has kept still for a while
_worker = None
ports = {}              # the serial ports that are open


def lacks(what, why=""):
    """Note for the person that the program wanted something that isn't there."""
    tell(op="lacks", what=what, why=why)


def remark(text):
    """Something for the person to know about how this would go on the real board."""
    tell(op="remark", text=text)


def only_on(jetson, module):
    """For a library that only one kind of board has."""
    if FACTS["jetson"] != jetson:
        raise ModuleNotFoundError(f"{module} doesn't work on a {FACTS['model']}", name=module)


def missing(module):
    """What a stand-in answers when it is asked for something it doesn't have."""
    def get(name):
        if name.startswith("_"):
            raise AttributeError(name)
        lacks(f"{module}.{name}")
        raise AttributeError(f"Colosseum's stand-in for {module} has no {name}. The real one may, so this says nothing about the real board")
    return get


def pin_out(n, level):
    ask("pin", pin=n, mode="out", level=int(bool(level)))


def pin_in(n, pull="none"):
    ask("pin", pin=n, mode="in", pull=pull)


def pin_pwm(n, hz, duty, cycles=0):
    """duty: from 0 to 1. cycles: how many pulses, or 0 for no end."""
    ask("pin", pin=n, mode="pwm", hz=float(hz), duty=float(duty), cycles=int(cycles))


def pin_read(n):
    return ask("read", pin=n)


def _listen(n, note):
    if n not in _watchers:
        _watchers[n] = []
        ask("watch", pin=n, on=True)
    _watchers[n].append(note)

    def end():
        if note in _watchers.get(n, ()):
            _watchers[n].remove(note)
            if not _watchers[n]:
                del _watchers[n]
                ask("watch", pin=n, on=False)
    return end


def watch(n, function, settle=0.0):
    """Have function(level, when) called at each change of a pin, in a thread of its own like the real libraries do. Returns what ends it.
    settle: s that the pin must keep still before a change counts."""
    global _worker
    key, last = object(), [None]

    def note(level, t):
        if settle:
            _settling[key] = (t + settle, call, level, t)
        else:
            _works.append((function, level, t))
        wake(_worker._turn)

    def call(level, t):
        if level != last[0]:
            last[0] = level
            function(level, t)
    if _worker is None:
        _worker = threading.Thread(target=_work, daemon=True, name="pin changes")
        _worker.start()
    unlisten = _listen(n, note)

    def end():
        _settling.pop(key, None)
        unlisten()
    return end


def _work():
    while True:
        while _settling and _settling[key := min(_settling, key=lambda k: _settling[k][0])][0] <= now:
            _works.append(_settling.pop(key)[1:])
        if _works:
            function, level, t = _works.popleft()
            try:
                function(level, t)
            except Exception:
                sys.excepthook(*sys.exc_info())
        else:
            park(min((due for due, *_ in _settling.values()), default=None))


class Changes:
    """The changes of a pin, one after another, for a program that waits for them."""

    def __init__(self, pin):
        self.rows, self.turn = deque(), None
        self.end = _listen(pin, self._note)

    def _note(self, level, t):
        self.rows.append((level, t))
        if self.turn is not None:
            wake(self.turn)

    def wait(self, fine=lambda level: True, seconds=None):
        """When the next change came that is fine, or None if none came in time."""
        until = None if seconds is None else now + seconds
        self.turn = me()
        try:
            while True:
                while self.rows:
                    level, t = self.rows.popleft()
                    if fine(level):
                        return t
                if not park(until) and not self.rows:
                    return None
        finally:
            self.turn = None


# ---- the camera

def camera(number):
    spec = FACTS["cameras"].get(str(number))
    if spec is None:
        have = ", ".join(sorted(FACTS["cameras"]))
        lacks(f"camera {number}", f"The design has {f'only camera {have}' if have else 'no camera'} for this board. Put one on a part with set_camera")
    return spec


def shot(number, size, hz, last):
    """The next picture of a camera after the one at last, as rows of red, green and blue, and when it was taken."""
    import numpy as np
    k = int(now * hz + 1e-6) + 1
    if last is not None and k / hz <= last + 1e-9:
        k += 1
    at = k / hz
    if at > now:
        park(at)
    raw = ask("picture", cost=0, camera=str(number), size=list(size))
    return np.frombuffer(bytearray(raw), np.uint8).reshape(size[1], size[0], 3), at


def encoded(rgb, kind, quality=90):
    """A picture as the bytes of a .jpg or .png file."""
    import numpy as np
    rgb = np.ascontiguousarray(rgb, np.uint8)
    return ask("encode", rgb.tobytes(), cost=0, size=[rgb.shape[1], rgb.shape[0]], kind=kind, quality=int(quality))


# ---- taking the place of the computer's own clock

def _in_ns(seconds):
    return int(round(seconds * 1e9))


def take_over():
    """From here on the program sees the board's clock wherever it looks."""
    import datetime
    import queue
    import select
    import signal

    def looked(offset, ns=False):
        def look():
            pass_time()
            return _in_ns(now + offset) if ns else now + offset
        return look

    was = {k: getattr(_time, k) for k in ("localtime", "gmtime", "ctime", "strftime", "asctime")}
    for name, offset in (("time", EPOCH), ("monotonic", 100.0), ("perf_counter", 100.0), ("process_time", 0.0), ("thread_time", 0.0)):
        setattr(_time, name, looked(offset))
        setattr(_time, f"{name}_ns", looked(offset, True))
    _time.sleep = sleep
    _time.localtime = lambda seconds=None: was["localtime"](now + EPOCH if seconds is None else seconds)
    _time.gmtime = lambda seconds=None: was["gmtime"](now + EPOCH if seconds is None else seconds)
    _time.ctime = lambda seconds=None: was["ctime"](now + EPOCH if seconds is None else seconds)
    _time.asctime = lambda t=None: was["asctime"](_time.localtime() if t is None else t)
    _time.strftime = lambda form, t=None: was["strftime"](form, _time.localtime() if t is None else t)
    clocks = {"CLOCK_REALTIME": 0, "CLOCK_MONOTONIC": 1, "CLOCK_MONOTONIC_RAW": 4, "CLOCK_BOOTTIME": 7}
    for name, k in clocks.items():
        setattr(_time, name, k)
    _time.clock_gettime = lambda clock: _time.monotonic() if clock else _time.time()
    _time.clock_gettime_ns = lambda clock: _time.monotonic_ns() if clock else _time.time_ns()

    real = datetime.datetime

    class Kind(type(real)):
        def __instancecheck__(cls, x):
            return isinstance(x, real)

        def __subclasscheck__(cls, c):
            return issubclass(c, real)

    class DateTime(real, metaclass=Kind):
        @classmethod
        def now(cls, tz=None):
            return real.fromtimestamp(_time.time(), tz)

        @classmethod
        def utcnow(cls):
            return real.fromtimestamp(_time.time(), datetime.timezone.utc).replace(tzinfo=None)

        @classmethod
        def today(cls):
            return cls.now()

    DateTime.__name__ = DateTime.__qualname__ = "datetime"
    datetime.datetime = DateTime

    threading._time = _time.monotonic
    queue.time = _time.monotonic
    threading.Lock = threading._allocate_lock = _thread.allocate_lock = Lock
    threading.RLock = threading._PyRLock
    threading.Thread.start, threading.Thread._bootstrap, threading.Thread.join = _thread_start, _thread_begin, _thread_join
    _alive = threading.Thread.is_alive
    threading.Thread.is_alive = lambda self: _alive(self) and not (getattr(self, "_turn", None) and self._turn.done)
    _thread.start_new_thread = _bare_thread
    queue.SimpleQueue = queue._PySimpleQueue

    signal.pause = park
    _select = select.select

    def selected(r, w, x, timeout=None):
        if keys not in r:
            if r or w or x:
                return _select(r, w, x, timeout)
            park(None if timeout is None else now + timeout)
            return [], [], []
        until = None if timeout is None else now + timeout
        while not keys.text:
            keys.waiting.append(me())
            if not park(until):
                break
        return ([keys] if keys.text else []), [], []
    select.select = selected

    main = Turn()
    _turns[_thread.get_ident()] = main
    global running
    running = main
    sys.stdin, sys.stdout, sys.stderr = keys, Printed(), Printed()


def take_over_asyncio():
    """An event loop waits by this clock too. For what comes over the network it waits for real, while the board's clock stands still."""
    import asyncio
    import selectors
    slept = {}

    def patient(select, others):
        def wait(self, timeout=None):
            got = select(self, 0)
            if got or timeout is not None and timeout <= 0:
                pass_time()
                return got
            if others(self) and (timeout is None or (got := select(self, timeout))):
                return got or select(self, None)
            slept[id(self)] = me()
            park(None if timeout is None else now + timeout)
            slept.pop(id(self), None)
            return select(self, 0)
        return wait

    def nudge(self):
        turn = slept.get(id(self._selector))
        if turn is not None:
            wake(turn)
    for kind in {selectors.DefaultSelector, selectors.SelectSelector}:
        kind.select = patient(kind.select, lambda s: len(s.get_map()) > 1)
    kinds = [asyncio.SelectorEventLoop]
    if hasattr(asyncio, "ProactorEventLoop"):
        from asyncio import windows_events
        windows_events.IocpProactor.select = patient(windows_events.IocpProactor.select, lambda s: len(s._cache) > 1)
        kinds.append(asyncio.ProactorEventLoop)
    for kind in kinds:
        def write(self, _write=kind._write_to_self):
            _write(self)
            nudge(self)
        kind._write_to_self = write


def look_after():
    """Tell Atlas now and then where the program is while it asks for nothing, for when it turns out to be stuck. In a thread by the computer's own clock."""
    def watch_it():
        last, since = -1, _clock()
        while True:
            _sleep(.5)
            if asked != last:
                last, since = asked, _clock()
                continue
            if _clock() - since < 1:
                continue
            ident = next((k for k, t in tuple(_turns.items()) if t is running), None)
            tell(op="busy", spot=spot_of(sys._current_frames().get(ident)))
    _new_thread(watch_it, ())


def is_own(code):
    """Whether it is from one of the program's own files."""
    return os.path.normcase(code.co_filename).startswith(os.path.normcase(FACTS["files"]))


def spot_of(frame):
    """The place in the program's own files that a frame is in, as file:line."""
    while frame is not None:
        if is_own(frame.f_code):
            return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"
        frame = frame.f_back
    return ""


def finish_threads():
    """What Python does as a program ends: the threads that aren't daemons go on to their end first."""
    for f in reversed(getattr(threading, "_threading_atexits", [])):
        f()
    mine = threading.current_thread()
    while left := [t for t in threading.enumerate() if t is not mine and not t.daemon and t.is_alive()]:
        for t in left:
            t.join()
