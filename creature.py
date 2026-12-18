"""The sleeping creature: a Thought Machine that learns its own thinking habits while it sleeps.

    python creature.py --days 8          headless: days and nights, against fixed habits on the same tasks;
                                         writes runs/<time>/creature.json and creature.html
    python creature.py --tiny            plumbing only
    python serve.py  ->  /creature       the same creature, live in a small world (the state is kept between runs)

Day. The creature meets stones. Each stone carries a start word and a short program of operations (March ->
season -> next -> next). To eat, it has to think the program through. Every forward pass costs energy, and a right
answer is food. At each hand-off between steps it chooses a route (snap, soft or verbal) from its habit table:

    key = does the operation change here? | which operation comes next | how sure was the last step (sure/torn/lost)

A key it has no habit for yet falls back to the p1 rule (snap when sure, soft when torn, verbal when lost).

Night. It replays the day. For every hand-off of every stone it met, it dreams the same stone again three times,
with snap, soft and verbal forced at that one hand-off and its habits everywhere else. These are real forward
passes on the same examples, but they cost no daytime energy. Each dream scores (right ? 1 : 0) - cost x passes,
and the score is credited to (that hand-off's key, that route). A key's habit becomes the route with the best mean
score once every route has been tried there at least min_n times. Habits are routing only: the weights never change.
(Consolidating into the weights is a later step.)

The measure. Every day's stones are new: new words, new programs, new examples. The same stones are also thought
through by fixed habits (always snap, always verbal, adaptive by p1, aware of operation changes). If sleep teaches
anything that carries over, the creature's daily score rises above its own day-1 level and toward or past the best
fixed habit.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import lm as L
from machine import ROUTES, Machine, clean, random_program

HERE = os.path.dirname(os.path.abspath(__file__))
FALLBACK = dict(hi=0.5, lo=0.3)              # ThoughtMachine's first duel: the adaptive thresholds it chose
GHOSTS = {"always snap": dict(route="snap"), "always verbal": dict(route="verbal"),
          "adaptive (p1)": dict(route="adaptive", **FALLBACK), "aware (op change)": dict(route="aware", hi=0.5)}


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Creature:
    def __init__(self, m, seed=0, cost=0.1, min_n=3, food=1.0):
        self.m, self.seed, self.cost, self.min_n, self.food = m, seed, cost, min_n, food
        self.day = 0
        self.values = {}            # key -> route -> [sum of scores, count]
        self.table = {}             # key -> route (the habits)
        self.history = []           # one record per day
        self.memory = []            # today's stones: (task, records)
        self.energy = 0.0

    # ------------------------------------------------------------------ state
    def policy(self):
        return dict(route="table", table=dict(self.table), floor=None, **FALLBACK)

    def score(self, recs):
        last = recs[-1]
        return (self.food if last["right"] else 0.0) - self.cost * last["passes"]

    def stones_for_next(self, n):
        return self.stones(n)

    def stones(self, n):
        rng = np.random.default_rng(self.seed * 100003 + self.day)
        out = []
        for _ in range(n):
            start, ops = random_program(rng)
            out.append(self.m.task(start, ops))
        return out

    def state(self):
        return dict(day=self.day, energy=self.energy, table=self.table, history=self.history, cost=self.cost, seed=self.seed,
                    min_n=self.min_n, values={k: {r: [round(v[0], 4), v[1]] for r, v in d.items()}
                                              for k, d in self.values.items()})

    def load(self, st):
        self.day, self.energy = st.get("day", 0), st.get("energy", 0.0)
        self.table, self.history = dict(st.get("table", {})), list(st.get("history", []))
        self.values = {k: {r: [float(v[0]), int(v[1])] for r, v in d.items()} for k, d in st.get("values", {}).items()}

    # ------------------------------------------------------------------ day
    def wake(self, tasks, on_step=None, on_stone=None, one_by_one=False):
        """Think every stone through with today's habits. -> list of records per stone"""
        self.day += 1
        self.memory, self.energy = [], 0.0
        pol = self.policy()
        if one_by_one:
            recs = []
            for i, t in enumerate(tasks):
                rr = self.m.chain([t], pol, lens=True, on_step=(lambda _, s, rec, i=i: on_step(i, s, rec)) if on_step else None)[0]
                recs.append(rr)
                self._eat(t, rr, i, on_stone)
        else:
            recs = self.m.chain(tasks, pol)
            for i, (t, rr) in enumerate(zip(tasks, recs)):
                self._eat(t, rr, i, on_stone)
        return recs

    def _eat(self, t, rr, i, on_stone):
        self.memory.append((t, rr))
        sc = self.score(rr)
        self.energy += sc
        if on_stone:
            on_stone(i, dict(right=rr[-1]["right"], passes=rr[-1]["passes"], score=sc, energy=self.energy,
                             answer=rr[-1]["top"][0][0], wanted=rr[-1]["answers"],
                             routes=[r["route"] for r in rr[1:]], habit=[r["reason"].startswith("learned") for r in rr[1:]]))

    def ghosts(self, tasks):
        """The same stones, thought through by fixed habits."""
        out = {}
        for name, pol in GHOSTS.items():
            recs = self.m.chain(tasks, pol)
            out[name] = dict(right=float(np.mean([bool(rr[-1]["right"]) for rr in recs])),
                             passes=float(np.mean([rr[-1]["passes"] for rr in recs])),
                             score=float(np.mean([self.score(rr) for rr in recs])))
        return out

    def close_day(self, tasks, recs, ghosts=None):
        rec = dict(day=self.day, stones=len(tasks), right=float(np.mean([bool(rr[-1]["right"]) for rr in recs])),
                   passes=float(np.mean([rr[-1]["passes"] for rr in recs])),
                   score=float(np.mean([self.score(rr) for rr in recs])), habits=len(self.table),
                   from_habit=float(np.mean([r["reason"].startswith("learned") for rr in recs for r in rr[1:]] or [0])),
                   ghosts=ghosts or {})
        self.history.append(rec)
        return rec

    # ------------------------------------------------------------------ night
    def sleep(self, on_dream=None):
        """Dream every hand-off of the day with each route forced there. -> number of dreams"""
        pol = self.policy()
        dreams, meta = [], []
        for ti, (t, rr) in enumerate(self.memory):
            for h in range(1, len(t["steps"])):
                for route in ROUTES:
                    dreams.append(dict(t, force={h: route}))
                    meta.append((ti, h, route, rr[h]["key"]))
        if not dreams:
            self.slept, self.dreamt, self.changed = self.memory, [], {}
            self.memory = []
            return 0
        recs = self.m.chain(dreams, pol)
        by = {}
        for (ti, h, route, key), rr in zip(meta, recs):
            sc = self.score(rr)
            v = self.values.setdefault(key, {}).setdefault(route, [0.0, 0])
            v[0] += sc
            v[1] += 1
            by.setdefault((ti, h), dict(key=key, start=self.memory[ti][0]["start"],
                                        ops=[s["op"] for s in self.memory[ti][0]["steps"]], h=h, tries={}))
            by[(ti, h)]["tries"][route] = dict(right=rr[-1]["right"], passes=rr[-1]["passes"], score=sc,
                                               answer=rr[-1]["top"][0][0])
        before = dict(self.table)
        for key, d in self.values.items():
            ok = {r: v[0] / v[1] for r, v in d.items() if v[1] >= self.min_n}
            if len(ok) == len(ROUTES):
                self.table[key] = max(ok, key=ok.get)
        if on_dream:
            for d in by.values():
                on_dream(d)
        self.changed = {k: (before.get(k), v) for k, v in self.table.items() if before.get(k) != v}
        self.slept, self.dreamt = self.memory, list(zip(meta, recs))     # what a consolidating sleep learns from
        self.memory = []
        return len(dreams)


# ---------------------------------------------------------------------- headless experiment
def report_html(res):
    css = open(os.path.join(HERE, "web", "style.css"), encoding="utf-8").read()
    js = open(os.path.join(HERE, "web", "creature_report.js"), encoding="utf-8").read()
    data = json.dumps(res, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sleeping creature</title><style>{css}</style></head><body><header><h1>Sleeping creature</h1>
<span class="meta">habits learned in sleep, measured each new day against fixed habits on the same stones</span></header>
<main id="rep"></main><script>{js}</script><script>const R = {data}; document.getElementById("rep").innerHTML = renderCreature(R);</script></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--per-day", type=int, default=40)
    ap.add_argument("--cost", type=float, default=0.1, help="score lost per forward pass (a right answer is 1)")
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    began = time.time()
    if a.tiny:
        lm = L.tiny()
        a.days, a.per_day = 3, 6
    else:
        say(f"loading {a.model} ...")
        lm = L.load(a.model, a.revision)
    folder = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + "_creature" + ("_tiny" if a.tiny else ""))
    os.makedirs(folder, exist_ok=True)
    c = Creature(Machine(lm, seed=a.seed), seed=a.seed, cost=a.cost, min_n=a.min_n)
    res = dict(settings=dict(vars(a)), n_blocks=lm.n)

    def dump():
        res.update(creature=c.state(), minutes=round((time.time() - began) / 60, 1))
        with open(os.path.join(folder, "creature.json"), "w", encoding="utf-8") as f:
            json.dump(clean(res), f, indent=1, ensure_ascii=False)
    for _ in range(a.days):
        tasks = c.stones(a.per_day)
        recs = c.wake(tasks)
        g = c.ghosts(tasks)
        d = c.close_day(tasks, recs, g)
        say(f"day {d['day']}: score {d['score']:+.3f} (right {d['right']:.2f}, passes {d['passes']:.2f}, "
            f"{d['from_habit']:.0%} of hand-offs from habits) | " + "  ".join(f"{k} {v['score']:+.3f}" for k, v in g.items()))
        n = c.sleep()
        say(f"  night {d['day']}: {n} dreams; {len(c.table)} habits; changed: "
            + ", ".join(f"{k}: {a_}->{b}" for k, (a_, b) in c.changed.items()) if c.changed else f"  night {d['day']}: {n} dreams; no habit changed")
        dump()
    dump()
    with open(os.path.join(folder, "creature.html"), "w", encoding="utf-8") as f:
        f.write(report_html(clean(res)))
    say(f"done in {res['minutes']} min. Open {os.path.join(folder, 'creature.html')}")
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
