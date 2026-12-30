"""A stand-in for a Raspberry Pi on the network: a small SSH server that the real SSH program connects to, in front of a real Linux, which on Windows is the one in WSL.

A user with a password, that password, and a home folder that is gone afterwards. What it can't show: the pins, the Pi's own system, its Wi-Fi and how long it takes.

    python3 stand_in_pi.py USER PASSWORD      prints its port and its home, and then takes lines: drop (cut every connection), key (another host key), quit
"""
import hashlib
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading

VERSION = b"SSH-2.0-AtlasStandIn"
KEX, HOSTKEY, CIPHER, MAC = b"curve25519-sha256", b"ssh-ed25519", b"aes128-gcm@openssh.com", b"hmac-sha2-256"


def text(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


def number(n: int) -> bytes:
    return text(n.to_bytes(n.bit_length() // 8 + 1, "big") if n else b"")


class Reader:
    def __init__(self, b):
        self.b, self.at = b, 0

    def take(self, n):
        self.at += n
        return self.b[self.at - n:self.at]

    def byte(self):
        return self.take(1)[0]

    def int(self):
        return struct.unpack(">I", self.take(4))[0]

    def text(self):
        return self.take(self.int())


class Session:
    """One connection."""

    def __init__(self, s, host):
        self.s, self.host, self.lock = s, host, threading.RLock()
        self.sealed = self.opened = None        # (AESGCM, iv, count) for each way, once keys are agreed on
        self.channels = {}

    def exactly(self, n):
        out = b""
        while len(out) < n:
            if not (got := self.s.recv(n - len(out))):
                raise OSError("closed")
            out += got
        return out

    def read(self):
        head = self.exactly(4)
        n = struct.unpack(">I", head)[0]
        if self.opened:
            cipher, iv, count = self.opened
            body = cipher.decrypt(iv[:4] + (int.from_bytes(iv[4:], "big") + count).to_bytes(8, "big"), self.exactly(n + 16), head)
            self.opened[2] += 1
        else:
            body = self.exactly(n)
        return Reader(body[1:n - body[0]])

    def write(self, body):
        with self.lock:
            size = 16 if self.sealed else 8
            pad = size - (len(body) + (1 if self.sealed else 5)) % size
            pad += size * (pad < 4)
            head = struct.pack(">I", len(body) + 1 + pad)
            body = bytes([pad]) + body + os.urandom(pad)
            if self.sealed:
                cipher, iv, count = self.sealed
                body = cipher.encrypt(iv[:4] + (int.from_bytes(iv[4:], "big") + count).to_bytes(8, "big"), body, head)
                self.sealed[2] += 1
            self.s.sendall(head + body)

    def agree(self):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        self.s.sendall(VERSION + b"\r\n")
        theirs = b""
        while not theirs.endswith(b"\n"):
            theirs += self.exactly(1)
        lists = b"".join(text(x) for x in (KEX, HOSTKEY, CIPHER, CIPHER, MAC, MAC, b"none", b"none", b"", b""))
        mine = b"\x14" + os.urandom(16) + lists + b"\0" * 5
        self.write(mine)
        got = self.read()
        their_init = got.b
        got = self.read()
        assert got.byte() == 30
        q_c, key = got.text(), X25519PrivateKey.generate()
        q_s = key.public_key().public_bytes_raw()
        k = number(int.from_bytes(key.exchange(X25519PublicKey.from_public_bytes(q_c)), "big"))
        host = text(HOSTKEY) + text(self.host.public_key().public_bytes_raw())
        h = hashlib.sha256(b"".join(map(text, (theirs.rstrip(b"\r\n"), VERSION, their_init, mine, host, q_c, q_s))) + k).digest()
        self.id = h
        self.write(b"\x1f" + text(host) + text(q_s) + text(text(HOSTKEY) + text(self.host.sign(h))))
        self.write(b"\x15")
        while self.read().byte() != 21:
            pass
        made = lambda letter, n: hashlib.sha256(k + h + letter + h).digest()[:n]
        self.opened, self.sealed = [AESGCM(made(b"C", 16)), made(b"A", 12), 0], [AESGCM(made(b"D", 16)), made(b"B", 12), 0]

    def let_in(self, user, password, home):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        while True:
            m = self.read()
            kind = m.byte()
            if kind == 5:
                self.write(b"\x06" + text(m.text()))
                continue
            if kind != 50:
                continue
            start = m.b
            who, service, how = m.text(), m.text(), m.text()
            ok = False
            if how == b"password":
                m.byte()
                ok = who == user.encode() and m.text() == password.encode()
            elif how == b"publickey":
                signed, name, blob = m.byte(), m.text(), m.text()
                try:
                    with open(os.path.join(home, ".ssh/authorized_keys"), "rb") as f:
                        known = __import__("base64").b64encode(blob) in f.read()
                except OSError:
                    known = False
                known = known and who == user.encode() and name == HOSTKEY
                if known and not signed:
                    self.write(b"\x3c" + text(name) + text(blob))
                    continue
                if known:
                    body, sig = start[:m.at], Reader(m.text())
                    sig.text()
                    Ed25519PublicKey.from_public_bytes(blob[-32:]).verify(sig.text(), text(self.id) + body)
                    ok = True
            if ok:
                self.write(b"\x34")
                return
            self.write(b"\x33" + text(b"publickey,password") + b"\0")

    def serve(self, home):
        while True:
            m = self.read()
            kind = m.byte()
            if kind == 90:
                name, theirs, window, most = m.text(), m.int(), m.int(), m.int()
                self.channels[theirs] = c = {"id": theirs, "window": window, "most": most, "p": None, "room": threading.Condition()}
                self.write(b"\x5b" + struct.pack(">IIII", theirs, theirs, 1 << 30, 32768))
            elif kind == 98:
                c, what, wants = self.channels[m.int()], m.text(), m.byte()
                if what == b"exec":
                    c["p"] = p = subprocess.Popen(["/bin/sh", "-c", m.text().decode()], cwd=home, env={"HOME": home, "PATH": "/usr/local/bin:/usr/bin:/bin", "USER": "pi"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    ts = [threading.Thread(target=self.pump, args=(c, f, err), daemon=True) for f, err in ((p.stdout, False), (p.stderr, True))]
                    for t in ts:
                        t.start()
                    threading.Thread(target=self.over, args=(c, ts), daemon=True).start()
                if wants:
                    self.write((b"\x63" if what in (b"exec", b"env") else b"\x64") + struct.pack(">I", c["id"]))
            elif kind == 93:
                c = self.channels[m.int()]
                with c["room"]:
                    c["window"] += m.int()
                    c["room"].notify_all()
            elif kind == 94:
                c = self.channels[m.int()]
                try:
                    c["p"].stdin.write(m.text())
                    c["p"].stdin.flush()
                except OSError:
                    pass
            elif kind == 96:
                try:
                    self.channels[m.int()]["p"].stdin.close()
                except OSError:
                    pass
            elif kind == 1:
                return
            elif kind == 80:
                m.text()
                if m.byte():
                    self.write(b"\x52")         # also what keeps a connection alive

    def pump(self, c, f, err):
        while got := os.read(f.fileno(), min(16384, c["most"])):
            with c["room"]:
                while c["window"] < len(got):
                    c["room"].wait()
                c["window"] -= len(got)
            try:
                self.write((b"\x5f" + struct.pack(">II", c["id"], 1) if err else b"\x5e" + struct.pack(">I", c["id"])) + text(got))
            except OSError:
                return

    def over(self, c, ts):
        for t in ts:
            t.join()
        code = c["p"].wait()
        at = struct.pack(">I", c["id"])
        try:
            self.write(b"\x62" + at + text(b"exit-status") + b"\0" + struct.pack(">I", code & 255))
            self.write(b"\x60" + at)
            self.write(b"\x61" + at)
        except OSError:
            pass


def main(user, password):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    home, host, open_ = tempfile.mkdtemp(prefix="atlas_pi_"), [Ed25519PrivateKey.generate()], set()
    door = socket.create_server(("127.0.0.1", 0))

    def meet(s):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        open_.add(s)
        it = Session(s, host[0])
        try:
            it.agree()
            it.let_in(user, password, home)
            it.serve(home)
        except (OSError, struct.error, IndexError):
            pass
        finally:
            for c in it.channels.values():
                if c["p"]:
                    try:
                        c["p"].stdin.close()
                    except OSError:
                        pass
            open_.discard(s)
            s.close()

    def wait():
        while True:
            s, _ = door.accept()
            threading.Thread(target=meet, args=(s,), daemon=True).start()
    threading.Thread(target=wait, daemon=True).start()
    print(door.getsockname()[1], home, flush=True)
    for line in sys.stdin:
        if line.strip() == "drop":
            for s in list(open_):
                s.shutdown(socket.SHUT_RDWR)
        elif line.strip() == "key":
            host[0] = Ed25519PrivateKey.generate()
        elif line.strip() == "quit":
            break
        print("ok", flush=True)
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.readlink(f"/proc/{pid}/cwd").startswith(home) and int(pid) != os.getpid():
                os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass
    shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
