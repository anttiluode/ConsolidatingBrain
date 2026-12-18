"""ConsolidatingBrain: a creature whose sleep moves inner speech into silent thought.

    python brain.py --days 8       headless: the brain, its twin that only learns habits, and fixed habits, on the
                                   same new stones every day; writes runs/<time>_brain/brain.json and brain.html
    python brain.py --tiny         plumbing only
    python serve.py                the brain's world, live, at http://localhost:8765

What ThoughtMachine's duels found: while the same operation repeats, the silent hand-off (snap: the top token's
own state written into the next step's slot after block 8) beats speaking the answer and reading it again, at
about half the forward passes. When the operation changes (capital -> kind), speaking wins: 0.91 against 0.68.

The brain lives days and nights, like ThoughtMachine's sleeping creature.

Day. It thinks stones through (a start word and a program such as March -> season -> next -> next). At each
hand-off it picks snap, soft or verbal from its habit table (does the operation change | next operation | was the
last step sure, torn or lost). A right answer is worth 1, and every forward pass costs 0.1.

Night, part 1: dreams. Every hand-off of the day is dreamt three times, with each route forced there, and the
habit table is updated from the dream scores. This part is unchanged from ThoughtMachine.

Night, part 2: consolidation. This part is new. A small adapter sits on the silent hand-off:

    v' = v + s * U gelu(V^T v / s + e[next op])          rank 32, U starts at zero, so day 1 is unchanged

It is trained by gradient through the frozen Qwen (blocks 9-27) on the day's hand-offs, with two kinds of
target and NO answer labels:
    gear shift (the operation changes)   the next step's distribution when the creature SPOKE the word (its own
                                         verbal dream). Silent thought learns to do what speech did.
    groove (the same operation again)    the next step's distribution under the plain, unadapted snap. Keep the
                                         groove as it was.
Cases from every night go into a replay buffer (newest kept), so older days are not forgotten. Only the adapter
changes. Qwen's weights and everything that is not a silent hand-off are untouched.

If consolidation works, then night after night, on new stones:
    - the silent route at gear shifts closes in on the spoken route (measured in each night's dreams, before that
      night's training, so it is always on stones the adapter has not seen);
    - the habit table moves gear shifts from verbal to snap, and the passes per stone fall;
    - the brain's daily score rises above its twin's (same stones, same habit learning, no consolidation).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import lm as L
from creature import Creature
from machine import OPS, Machine, clean

HERE = os.path.dirname(os.path.abspath(__file__))


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _hs(o):
    return o[0] if isinstance(o, (tuple, list)) else o


class Adapter(nn.Module):
    """What sleep writes: a low-rank change to the silent hand-off vector, told which operation comes next."""

    def __init__(self, d, rank=32, ops=OPS):
        super().__init__()
        self.ops = list(ops)
        self.V = nn.Parameter(torch.randn(d, rank) / math.sqrt(d))
        self.U = nn.Parameter(torch.zeros(rank, d))
        self.e = nn.Parameter(torch.zeros(len(self.ops) + 1, rank))      # the last row: an operation never seen
        self.register_buffer("s", torch.ones(()))
        self.trained = False

    def op_index(self, op):
        return self.ops.index(op) if op in self.ops else len(self.ops)

    def forward(self, v, op_idx):
        h = nn.functional.gelu(v @ self.V / self.s + self.e[op_idx])
        return v + self.s * (h @ self.U)

    @torch.no_grad()
    def apply(self, v, op):
        p = self.U
        x = torch.as_tensor(np.asarray(v, np.float32), device=p.device, dtype=p.dtype)[None]
        return self(x, torch.tensor([self.op_index(op)], device=p.device))[0].float().cpu().numpy()


class Brain(Creature):
    def __init__(self, m, seed=0, cost=0.1, min_n=3, rank=32, steps=60, batch=8, lr=1e-3, buffer=2000, topk=16):
        super().__init__(m, seed=seed, cost=cost, min_n=min_n)
        lm = m.lm
        for p in lm.model.parameters():
            p.requires_grad_(False)
        self.adapter = Adapter(lm.d, rank).to(lm.dev)
        self.steps, self.batch, self.lr, self.cap, self.topk = steps, batch, lr, buffer, topk
        self.buffer = []
        self.nights = []            # one record per night: gaps in the dreams, consolidation losses
        self.opt = torch.optim.AdamW(self.adapter.parameters(), lr=lr, weight_decay=1e-4)

    # the brain thinks with its adapter on; everything else in the session thinks without it
    def _on(self):
        self.m.adapter = self.adapter

    def _off(self):
        self.m.adapter = None

    def wake(self, *a, **k):
        self._on()
        try:
            return super().wake(*a, **k)
        finally:
            self._off()

    def consolidated_snap(self, tasks):
        """The same stones, always snap, through the adapter (the silent route on its own)."""
        self._on()
        try:
            recs = self.m.chain(tasks, dict(route="snap"))
        finally:
            self._off()
        return dict(right=float(np.mean([bool(rr[-1]["right"]) for rr in recs])),
                    passes=float(np.mean([rr[-1]["passes"] for rr in recs])),
                    score=float(np.mean([self.score(rr) for rr in recs])))

    # ------------------------------------------------------------------ night
    def sleep(self, on_dream=None, on_learn=None, on_habits=None):
        self._on()
        try:
            n = super().sleep(on_dream=on_dream)
        finally:
            self._off()
        night = dict(night=self.day, dreams=n, gaps=self.gaps(), changed={k: list(v) for k, v in self.changed.items()})
        if on_habits:
            on_habits(dict(changed=night["changed"], gaps=night["gaps"]))
        cases = self.cases()
        self.buffer = (self.buffer + cases)[-self.cap:]
        night.update(new_cases=len(cases), buffer=len(self.buffer),
                     shift_cases=sum(c["kind"] == "shift" for c in self.buffer))
        night.update(self.consolidate(on_learn))
        self.nights.append(night)
        return n

    def gaps(self):
        """From tonight's dreams (new stones, adapter from earlier nights): how often the stone came out right when
        snap / soft / verbal was forced at a gear shift, and at a groove."""
        out = {}
        for kind in ("shift", "groove"):
            for route in ("snap", "soft", "verbal"):
                v = [bool(rr[-1]["right"]) for (ti, h, r, key), rr in self.dreamt
                     if r == route and (key.startswith("change") == (kind == "shift"))]
                out[f"{kind} {route}"] = float(np.mean(v)) if v else None
                out[f"{kind} n"] = len(v)
        return out

    def cases(self):
        """Tonight's training cases: the silent hand-off's input, and what the next step should look like."""
        mem = self.slept
        teach = {}
        for (ti, h, route, key), rr in self.dreamt:
            if route == "verbal" and key.startswith("change"):
                teach[(ti, h)] = (rr[h]["_ids"][:self.topk], np.exp(rr[h]["_lp"][:self.topk]))
        out, groove = [], []
        for ti, (t, wr) in enumerate(mem):
            for h in range(1, len(t["steps"])):
                st = t["steps"][h]
                v, _ = self.m.mix(wr[h - 1]["_ids"], wr[h - 1]["_lp"], 1)
                c = dict(row=self.m.frame(st["cue"], st["demos"], None), v=v.astype(np.float32), op=st["op"])
                if wr[h]["key"].startswith("change"):
                    if (ti, h) in teach:
                        c.update(kind="shift", ids=teach[(ti, h)][0], p=teach[(ti, h)][1])
                        out.append(c)
                else:
                    c["kind"] = "groove"
                    groove.append(c)
        if groove:                                       # groove targets: the plain snap, adapter off
            r = self.m.run([c["row"] for c in groove], writes=[c["v"] for c in groove])
            for j, c in enumerate(groove):
                c.update(ids=r["ids"][j, :self.topk].copy(), p=np.exp(r["lp"][j, :self.topk]))
            out += groove
        return out

    def _student(self, cases, grad=True):
        """log-probabilities of the next step for each case, with the adapted vector written in its slot."""
        lm, ad = self.m.lm, self.adapter
        out = [None] * len(cases)
        cur = {}

        def put(m, i, o):
            h = _hs(o).clone()
            for j, pos in enumerate(cur["pos"]):
                h[j, pos] = cur["v"][j].to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hook = lm.layers[self.m.read].register_forward_hook(put)
        try:
            with torch.set_grad_enabled(grad):
                idx = list(range(len(cases)))                  # one batch, padded on the right (see Machine.run)
                if idx:
                    V = torch.as_tensor(np.stack([cases[i]["v"] for i in idx]), device=lm.dev, dtype=torch.float32)
                    ops = torch.tensor([ad.op_index(cases[i]["op"]) for i in idx], device=lm.dev)
                    cur["v"], cur["pos"] = ad(V, ops), [cases[i]["row"][1] for i in idx]
                    width = max(len(cases[i]["row"][0]) for i in idx)
                    ids = [cases[i]["row"][0] for i in idx]
                    x = torch.tensor([r + [r[-1]] * (width - len(r)) for r in ids], device=lm.dev)
                    last = torch.tensor([len(r) - 1 for r in ids], device=lm.dev)
                    hh = lm.model.model(input_ids=x, use_cache=False).last_hidden_state[torch.arange(len(idx), device=lm.dev), last]
                    lp = torch.log_softmax(lm.model.lm_head(hh).float(), -1)
                    for j, i in enumerate(idx):
                        out[i] = lp[j]
        finally:
            hook.remove()
        return out

    def _loss(self, cases, grad=True):
        """KL(target || student) over the target's top tokens plus the rest of its mass as one bucket."""
        lps = self._student(cases, grad)
        tot = 0.0
        for c, lp in zip(cases, lps):
            ids = torch.as_tensor(np.asarray(c["ids"]), device=lp.device)
            p = torch.as_tensor(np.asarray(c["p"], np.float32), device=lp.device)
            q = lp[ids]
            tail_p = (1 - p.sum()).clamp_min(1e-6)
            tail_q = (1 - q.exp().sum()).clamp_min(1e-6)
            tot = tot + (p * (torch.log(p.clamp_min(1e-9)) - q)).sum() + tail_p * (torch.log(tail_p) - torch.log(tail_q))
        return tot / max(len(cases), 1)

    def agreement(self, cases):
        """How often the adapted snap's top token equals the target's top token."""
        if not cases:
            return None
        self.adapter.eval()
        hits = []
        for s in range(0, len(cases), 16):
            part = cases[s:s + 16]
            lps = self._student(part, grad=False)
            hits += [int(lp.argmax()) == int(c["ids"][0]) for c, lp in zip(part, lps)]
        return float(np.mean(hits))

    def consolidate(self, on_learn=None):
        shift = [c for c in self.buffer if c["kind"] == "shift"]
        groove = [c for c in self.buffer if c["kind"] == "groove"]
        if not shift:
            return dict(trained=False, note="no gear shifts to learn from yet")
        if not self.adapter.trained:                     # set the scale once, from the vectors it will see
            self.adapter.s.fill_(float(np.mean([np.linalg.norm(c["v"]) for c in self.buffer])) / math.sqrt(self.m.lm.d))
        probe_shift, probe_groove = shift[-32:], groove[-32:]
        before = dict(shift_agree=self.agreement(probe_shift), groove_agree=self.agreement(probe_groove))
        lm = self.m.lm
        ck = getattr(lm.model, "gradient_checkpointing_enable", None)
        use_ck = ck is not None and lm.dev != "cpu"
        if use_ck:
            try:
                lm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                nn.Module.train(lm.model, True)
            except Exception:
                use_ck = False
        losses = []
        rnd = random.Random(self.seed * 7 + self.day)
        try:
            for step in range(self.steps):
                hb = self.batch // 2
                batch = rnd.sample(shift, min(len(shift), hb if groove else self.batch))
                if groove:
                    batch += rnd.sample(groove, min(len(groove), self.batch - len(batch)))
                self.adapter.train()
                self.opt.zero_grad()
                loss = self._loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.0)
                self.opt.step()
                self.adapter.trained = True
                losses.append(float(loss.detach()))
                if on_learn and (step % 5 == 0 or step == self.steps - 1):
                    on_learn(dict(step=step + 1, steps=self.steps, loss=losses[-1]))
        finally:
            if use_ck:
                lm.model.gradient_checkpointing_disable()
            nn.Module.train(lm.model, False)
            self.adapter.eval()
        after = dict(shift_agree=self.agreement(probe_shift), groove_agree=self.agreement(probe_groove))
        return dict(trained=True, loss_first=float(np.mean(losses[:5])), loss_last=float(np.mean(losses[-5:])),
                    losses=[round(x, 4) for x in losses], before=before, after=after,
                    note="agreement on the newest buffer cases (training cases: an in-sample check, not a test)")

    # ------------------------------------------------------------------ state
    def state(self):
        st = super().state()
        st.update(nights=self.nights, buffer=len(self.buffer), adapter_trained=self.adapter.trained)
        return st

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        torch.save(dict(adapter=self.adapter.state_dict(), trained=self.adapter.trained,
                        opt=self.opt.state_dict()), os.path.join(folder, "adapter.pt"))
        with open(os.path.join(folder, "brain_state.json"), "w", encoding="utf-8") as f:
            json.dump(clean(self.state()), f, ensure_ascii=False)

    def restore(self, folder):
        p = os.path.join(folder, "brain_state.json")
        if not os.path.exists(p):
            return False
        with open(p, encoding="utf-8") as f:
            st = json.load(f)
        self.load(st)
        self.seed = st.get("seed", self.seed)
        self.nights = st.get("nights", [])
        w = os.path.join(folder, "adapter.pt")
        if os.path.exists(w):
            d = torch.load(w, map_location=self.m.lm.dev)
            self.adapter.load_state_dict(d["adapter"])
            self.adapter.trained = d.get("trained", False)
            try:
                self.opt.load_state_dict(d["opt"])
            except Exception:
                pass
        return True      # the replay buffer is not kept between runs: it refills from the next nights


# ---------------------------------------------------------------------- headless experiment
def report_html(res):
    css = open(os.path.join(HERE, "web", "style.css"), encoding="utf-8").read()
    js = open(os.path.join(HERE, "web", "creature_report.js"), encoding="utf-8").read()
    js2 = open(os.path.join(HERE, "web", "brain_report.js"), encoding="utf-8").read()
    data = json.dumps(res, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Consolidating brain</title><style>{css}</style></head><body><header><h1>Consolidating brain</h1>
<span class="meta">does sleep move inner speech into silent thought?</span></header>
<main id="rep"></main><script>{js}</script><script>{js2}</script><script>const R = {data}; document.getElementById("rep").innerHTML = renderBrain(R);</script></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--per-day", type=int, default=32)
    ap.add_argument("--cost", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=60, help="consolidation steps per night")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    began = time.time()
    if a.tiny:
        lm = L.tiny()
        a.days, a.per_day, a.steps = 3, 6, 4
    else:
        say(f"loading {a.model} ...")
        lm = L.load(a.model, a.revision)
    import torch as _t
    if not a.tiny:
        say(f"device: {lm.dev}" + (f" ({_t.cuda.get_device_name(0)})" if str(lm.dev).startswith("cuda") else
                                "  <- NO GPU: torch cannot see CUDA, so everything runs on the CPU and is many times slower"))
    folder = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + "_brain" + ("_tiny" if a.tiny else ""))
    os.makedirs(folder, exist_ok=True)
    m = Machine(lm, seed=a.seed)
    brain = Brain(m, seed=a.seed, cost=a.cost, rank=a.rank, steps=a.steps, batch=a.batch, lr=a.lr)
    twin = Creature(m, seed=a.seed, cost=a.cost)
    res = dict(settings=dict(vars(a)), n_blocks=lm.n)

    def dump():
        res.update(brain=brain.state(), twin=twin.state(), minutes=round((time.time() - began) / 60, 1))
        with open(os.path.join(folder, "brain.json"), "w", encoding="utf-8") as f:
            json.dump(clean(res), f, indent=1, ensure_ascii=False)
    for _ in range(a.days):
        tasks = brain.stones(a.per_day)
        rb = brain.wake(tasks)
        rt = twin.wake(tasks)
        g = brain.ghosts(tasks)
        g["always snap, consolidated"] = brain.consolidated_snap(tasks)
        d = brain.close_day(tasks, rb, g)
        dt = twin.close_day(tasks, rt, g)
        d["twin"] = dict(score=dt["score"], right=dt["right"], passes=dt["passes"])
        say(f"day {d['day']}: brain {d['score']:+.3f} (right {d['right']:.2f}, passes {d['passes']:.2f}) | twin "
            f"{dt['score']:+.3f} (right {dt['right']:.2f}, passes {dt['passes']:.2f}) | "
            + "  ".join(f"{k} {v['score']:+.3f}" for k, v in g.items()))
        t0 = time.time()
        brain.sleep(on_learn=lambda e: None)
        twin.sleep()
        n = brain.nights[-1]
        gp = n["gaps"]
        say(f"  night {n['night']}: gear shifts in dreams (new stones): snap {gp['shift snap']}, soft {gp['shift soft']}, "
            f"verbal {gp['shift verbal']} (n={gp['shift n']}); grooves: snap {gp['groove snap']}, verbal {gp['groove verbal']}")
        if n.get("trained"):
            say(f"    consolidated on {n['buffer']} cases ({n['shift_cases']} gear shifts): loss {n['loss_first']:.3f} -> "
                f"{n['loss_last']:.3f}; agreement shift {n['before']['shift_agree']} -> {n['after']['shift_agree']}, "
                f"groove {n['before']['groove_agree']} -> {n['after']['groove_agree']}")
        else:
            say(f"    {n.get('note')}")
        say(f"    the night took {time.time() - t0:.0f} s")
        say(f"    habits: brain {len(brain.table)}, twin {len(twin.table)}; brain changed "
            + (", ".join(f"{k}: {x}->{y}" for k, (x, y) in brain.changed.items()) or "nothing"))
        dump()
    brain.save(folder)
    dump()
    with open(os.path.join(folder, "brain.html"), "w", encoding="utf-8") as f:
        f.write(report_html(clean(res)))
    say(f"done in {res['minutes']} min. Open {os.path.join(folder, 'brain.html')}")
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
