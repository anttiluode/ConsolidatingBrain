"""The consolidating brain, live: a creature in a small world that thinks by day and consolidates by night.

    python serve.py            loads Qwen3-1.7B, then open http://localhost:8765
    python serve.py --tiny     random tiny model, plumbing only

The brain (its habits and its adapter) is kept in runs/live_brain/ between runs; "Reset brain" starts over.
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import lm as L
from brain import Brain
from machine import Machine, clean

HERE = os.path.dirname(os.path.abspath(__file__))


class State:
    m = None
    brain = None
    lock = threading.Lock()
    tiny = False
    model = ""


def folder():
    return os.path.join(HERE, "runs", "live_brain" + ("_tiny" if State.tiny else ""))


def new_brain(load=True):
    b = Brain(State.m, seed=int(time.time()) % 100000, steps=40 if not State.tiny else 4)
    if load:
        b.restore(folder())
    State.brain = b


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def file(self, name, ctype):
        with open(os.path.join(HERE, "web", name), encoding="utf-8") as f:
            self.send(200, f.read(), ctype)

    def sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def sse(self, event, data):
        self.wfile.write(f"event: {event}\ndata: {json.dumps(clean(data), ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.file("index.html", "text/html; charset=utf-8")
            if u.path in ("/style.css", "/duel.js", "/creature_report.js", "/brain_report.js"):
                return self.file(u.path[1:], "text/css" if u.path.endswith("css") else "text/javascript")
            if u.path == "/api/info":
                return self.send(200, json.dumps(dict(model=State.model, tiny=State.tiny, n_blocks=State.m.lm.n,
                                                      read_block=State.m.read)), "application/json")
            if u.path == "/api/brain/state":
                return self.send(200, json.dumps(clean(State.brain.state())), "application/json")
            if u.path == "/api/brain/reset":
                with State.lock:
                    shutil.rmtree(folder(), ignore_errors=True)
                    new_brain(load=False)
                return self.send(200, json.dumps(clean(State.brain.state())), "application/json")
            if u.path == "/api/brain/day":
                return self.day(q)
            if u.path == "/api/brain/sleep":
                return self.sleep()
            self.send(404, "not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def day(self, q):
        self.sse_start()
        try:
            n = max(1, min(int(q.get("n", 10)), 24))
            with State.lock:
                b = State.brain
                b.memory = []                         # a day not slept on is forgotten
                tasks = b.stones(n)
                self.sse("stones", dict(stones=[dict(start=t["start"], ops=[s["op"] for s in t["steps"]],
                                                     cues=[s["cue"] for s in t["steps"]]) for t in tasks]))
                started = set()

                def on_step(i, s, rec):
                    if i not in started:
                        started.add(i)
                        self.sse("begin", dict(i=i))
                    self.sse("step", dict(i=i, rec=rec))
                recs = b.wake(tasks, on_step=on_step, on_stone=lambda i, d: self.sse("stone", dict(i=i, **d)),
                              one_by_one=True)
                g = {}
                if q.get("ghosts", "1") == "1":
                    g = b.ghosts(tasks)
                    g["always snap, consolidated"] = b.consolidated_snap(tasks)
                    self.sse("ghosts", g)
                b.close_day(tasks, recs, g)
                b.save(folder())
                self.sse("state", b.state())
            self.sse("end", {})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.sse("fail", dict(error=str(e)))

    def sleep(self):
        self.sse_start()
        try:
            with State.lock:
                b = State.brain
                if not b.memory:
                    raise ValueError("nothing to dream about: live a day first")
                b.sleep(on_dream=lambda d: self.sse("dream", d), on_learn=lambda e: self.sse("learn", e),
                        on_habits=lambda d: self.sse("habits", d))
                b.save(folder())
                self.sse("slept", dict(state=b.state()))
            self.sse("end", {})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.sse("fail", dict(error=str(e)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    State.tiny = a.tiny
    if a.tiny:
        lm, State.model = L.tiny(), "tiny random Qwen3 (plumbing only)"
    else:
        print(f"loading {a.model} ...", flush=True)
        lm, State.model = L.load(a.model, a.revision), a.model
    State.m = Machine(lm, seed=int(time.time()) % 100000)
    new_brain()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Consolidating brain at http://localhost:{a.port}  ({lm.n} blocks; Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
