"""The Thought Machine: a frozen Qwen that thinks in steps, handing each step's result to the next one either as a
word it reads again or as a state written straight into the next step's input.

A step is one operation taught in context and named by a made-up word (zorp = opposite, blick = capital, vurn =
female, vlorb = past, plim = young, drask = kind, plunk = next): five examples, then "Word: <x>\\n<cue>:". The
first step reads the start word. Every later step gets the previous result through one of three routes:

    verbal   the previous answer, finished into a whole word (extra forward passes) and read again as text
    snap     the previous top token's own state, written into a neutral slot after block 8 (one canonical meaning)
    soft     the probability-weighted mixture of the top-4 tokens' slot states (keeps the alternatives alive)

The routes come from ComputationalPathAtlas: snap was best on the sequences it had seen, soft 4 on held-out ones,
text on two of the compositions, and the top token's probability (p1) was the one signal that told ahead of time
whether the next step would go right (AUC ~0.73). So the machine can route:

    adaptive   p1 >= hi: snap;  lo <= p1 < hi: soft;  p1 < lo: verbal
    + check    after a written (latent) hand-off, if the new step's p1 < floor, run that step again from the
               spoken word and keep whichever is more confident (the extra passes are counted)

Every forward pass is counted. A step can also be watched block by block (the logit lens: what the model would say
if it had to answer at block l), and the "commit block" is the first block from which that answer never changes.
"""
import math

import numpy as np
import torch

import data as Dt

ROUTES = ("verbal", "snap", "soft")
NEUTRALS = (" thing", " something", " stuff")


def _hs(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def cue_of(op):
    return Dt.NEXT_CUE if op == "next" else Dt.CUES[op]


def family_of(word):
    for f, (items, _) in Dt.SEQUENCES.items():
        if word in items:
            return f
    return None


def answers_for(start, ops):
    """The right answer after each step, as far as the data knows (None where it does not)."""
    out, cur = [], [start]
    for op in ops:
        nxt = []
        for w in cur:
            if op == "next":
                f = family_of(w)
                a = Dt.step(f, w, 1) if f else None
                if a:
                    nxt.append(a)
            else:
                nxt += [b for a, b, _ in Dt.R[op] if a.lower() == w.lower()]
                if op == "opposite":                                  # opposite goes both ways
                    nxt += [a for a, b, _ in Dt.R[op] if b.lower() == w.lower()]
        cur = list(dict.fromkeys(nxt))
        out.append(cur or None)
        if not cur:
            out += [None] * (len(ops) - len(out))
            break
    return out


OPS = ["next", "opposite", "capital", "female", "past", "young", "kind", "season", "rank"]
STARTS = sorted({w for f in Dt.SEQUENCES.values() for w in f[0]} | {a for p in Dt.R.values() for a, _, _ in p})


def random_program(rng, lo=2, hi=4, change=0.7):
    """A start word and 2-4 ops, every step with a known answer: mixed programs such as Monday next next,
    bull female young, buy opposite past."""
    while True:
        start = str(rng.choice(STARTS))
        ops = []
        for _ in range(int(rng.integers(lo, hi + 1))):
            opts = [o for o in OPS if (answers_for(start, ops + [o]) or [None])[-1]]
            if not opts:
                break
            other = [o for o in opts if not ops or o != ops[-1]]
            if other and rng.random() < change:                      # lean toward changing the operation
                opts = other
            ops.append(str(rng.choice(opts)))
        if len(ops) >= lo:
            return start, ops


class Machine:
    def __init__(self, lm, seed=0, soft_k=4, keep=16):
        self.lm, self.soft_k, self.keep = lm, soft_k, keep
        self.read = min(8, lm.n - 2)
        self.rng = np.random.default_rng(seed)
        self.neutral_id = lm.enc(next((w for w in NEUTRALS if len(lm.enc(w)) == 1), " thing"))[0]
        self._ws = {}
        self.adapter = None            # ConsolidatingBrain: what sleep wrote into the silent (snap) hand-off
        self.lexicon_passes = 0

    # ------------------------------------------------------------------ frames
    def ids(self, before, after, word=None):
        b, a_ = self.lm.enc(before), self.lm.enc(after)
        if word is None:
            return b + [self.neutral_id] + a_, len(b)
        return b + self.lm.enc(" " + word.strip()) + a_, None

    def frame(self, cue, demos, word=None):
        before = "".join(f"Word: {x}\n{cue}: {y}\n\n" for x, y in demos) + "Word:"
        return self.ids(before, f"\n{cue}:", word)

    def demos(self, op, word, k=5, family=None):
        """Five examples of op that do not contain the word (for next: from other sequences than the word's)."""
        if op == "next":
            fam = family or family_of(word)
            pool = [(x, Dt.step(o, x, 1)) for o in Dt.SEQUENCES if o != fam for x in Dt.SEQUENCES[o][0]
                    if Dt.step(o, x, 1)]
        else:
            pool = [(a, b) for a, b, f in Dt.R[op] if a.lower() != str(word).lower() and b.lower() != str(word).lower()
                    and f != "city"]          # capitals are kind "city" for the answer key only, never shown
        return [pool[i] for i in self.rng.choice(len(pool), size=min(k, len(pool)), replace=False)]

    def task(self, start, ops, answers=None, family=None):
        """A program: start word, then ops. Demos are drawn once here, so every route sees the same examples."""
        family = family or family_of(start)
        ans = answers if answers is not None else answers_for(start, ops)
        return dict(start=start, family=family,
                    steps=[dict(op=op, cue=cue_of(op), demos=self.demos(op, start, family=family),
                                answers=ans[s] if ans and s < len(ans) else None) for s, op in enumerate(ops)])

    # ------------------------------------------------------------------ one batched forward pass
    @torch.no_grad()
    def run(self, rows, writes=None, read=(), lens=False, batch=32):
        """rows: [(ids, slot)] or [(ids, [slots])]. writes: per row a vector for the slot after block self.read (or a
        list of vectors, one per slot), or None.
        -> dict(ids [n, keep], lp [n, keep], entropy [n], states {block: [n, d]}, and with lens: lens_top [n, L],
        lens_p [n, L] (the lens's own top probability), lens_final [n, L] (probability of the final answer token),
        commit [n])"""
        lm, keep = self.lm, self.keep
        n, L = len(rows), lm.n
        out = dict(ids=np.zeros((n, keep), np.int64), lp=np.zeros((n, keep), np.float32),
                   entropy=np.zeros(n, np.float32), states={l: np.zeros((n, lm.d), np.float32) for l in read})
        if lens:
            out.update(lens_top=np.zeros((n, L), np.int64), lens_p=np.zeros((n, L), np.float32),
                       lens_final=np.zeros((n, L), np.float32), commit=np.zeros(n, np.int64))
        # Rows of different lengths share a batch, padded on the RIGHT: a causal model never lets a token see
        # what comes after it, so the padding cannot change any real position, and each row is read at its own
        # last real token. (Grouping only rows of equal length left most batches with one row.)
        order = sorted(range(n), key=lambda i: len(rows[i][0]))
        cur, got = {}, {}

        def put(m, i, o):
            if not cur.get("w"):
                return None
            h = _hs(o).clone()
            for j, pos, v in cur["w"]:
                h[j, pos] = v
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hooks = [lm.layers[self.read].register_forward_hook(put)]
        want = sorted(set(read) | (set(range(L)) if lens else set()))
        for l in want:
            hooks.append(lm.layers[l].register_forward_hook(
                lambda m, i, o, l=l: got.__setitem__(l, _hs(o)[cur["ar"], cur["last"]])))
        norm, head = lm.model.model.norm, lm.model.lm_head
        try:
            for s in range(0, n, batch):
                part = order[s:s + batch]
                cur["w"] = []
                for j, i in enumerate(part):
                    if writes is None or writes[i] is None:
                        continue
                    slots, vecs = rows[i][1], writes[i]
                    if not isinstance(slots, (list, tuple)):          # one slot, one vector
                        slots, vecs = [slots], [vecs]
                    cur["w"] += [(j, p, torch.as_tensor(v, device=lm.dev, dtype=lm.dtype)) for p, v in zip(slots, vecs)]
                width = max(len(rows[i][0]) for i in part)
                x = torch.tensor([rows[i][0] + [rows[i][0][-1]] * (width - len(rows[i][0])) for i in part],
                                 device=lm.dev)
                cur["ar"] = torch.arange(len(part), device=lm.dev)
                cur["last"] = torch.tensor([len(rows[i][0]) - 1 for i in part], device=lm.dev)
                h = lm.model.model(input_ids=x, use_cache=False).last_hidden_state[cur["ar"], cur["last"]]
                lp = torch.log_softmax(head(h).float(), -1)
                v, ix = lp.topk(keep, -1)
                out["ids"][part], out["lp"][part] = ix.cpu().numpy(), v.cpu().numpy()
                out["entropy"][part] = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
                for l in read:
                    out["states"][l][part] = got[l].float().cpu().numpy()
                if lens:
                    fin = ix[:, :1]
                    for l in range(L):
                        ll = torch.log_softmax(head(norm(got[l])).float(), -1)
                        pv, pi = ll.max(-1)
                        out["lens_top"][part, l] = pi.cpu().numpy()
                        out["lens_p"][part, l] = pv.exp().cpu().numpy()
                        out["lens_final"][part, l] = ll.gather(1, fin)[:, 0].exp().cpu().numpy()
        finally:
            for hk in hooks:
                hk.remove()
            cur.clear()
        if lens:
            for j in range(n):
                same = out["lens_top"][j] == out["ids"][j, 0]
                c = L - 1
                while c > 0 and same[c - 1]:
                    c -= 1
                out["commit"][j] = c
        return out

    # ------------------------------------------------------------------ words and their states
    def tok(self, i):
        return self.lm.word(int(i)).strip() or "thing"

    def hit(self, top, answers):
        answers = [x for x in (answers or []) if x]
        return bool(answers) and int(top) in {self.lm.first(x) for x in answers}

    def word_states(self, words):
        """A word's state after block self.read at its last token in "Word: <word>" (the lexicon the latent routes
        write from). Each new word costs one forward pass, counted in self.lexicon_passes."""
        new = [w for w in dict.fromkeys(words) if w not in self._ws]
        if new:
            r = self.run([self.ids("Word:", "", w) for w in new], read=[self.read])
            self.lexicon_passes += len(new)
            for w, s in zip(new, r["states"][self.read]):
                self._ws[w] = s
        return np.stack([self._ws[w] for w in words])

    def mix(self, ids, lp, k):
        p = np.exp(lp[:k] - lp[:k].max())
        p /= p.sum()
        words = [self.tok(t) for t in ids[:k]]
        return (p[:, None] * self.word_states(words)).sum(0), [(w, round(float(q), 3)) for w, q in zip(words, p)]

    @torch.no_grad()
    def finish(self, rows, writes, first_ids, max_extra=3):
        """Greedy continuation of each row's first answer token into a whole word: stops at a token that starts with
        whitespace or is not a letter. The slot writes stay in place. -> (words, extra passes per row)"""
        n = len(rows)
        toks = [[int(t)] for t in first_ids]
        done, extra = [False] * n, [0] * n
        for _ in range(max_extra):
            act = [i for i in range(n) if not done[i]]
            if not act:
                break
            r = self.run([(rows[i][0] + toks[i], rows[i][1]) for i in act],
                         writes=[writes[i] for i in act] if writes is not None else None)
            for j, i in enumerate(act):
                extra[i] += 1
                t = int(r["ids"][j, 0])
                s = self.lm.word(t)
                if not s or s[0].isspace() or not s.strip().isalpha():
                    done[i] = True
                else:
                    toks[i].append(t)
        words = []
        for t in toks:
            w = self.lm.tok.decode(t).strip()
            words.append(w or self.tok(t[0]))
        return words, extra

    # ------------------------------------------------------------------ the chain
    @staticmethod
    def p1_bin(p1):
        return "sure" if p1 >= 0.7 else "torn" if p1 >= 0.3 else "lost"

    @staticmethod
    def key(prev_op, next_op, p1):
        """What a learned router sees at a hand-off: does the operation change, which one comes next, how sure."""
        return f"{'change' if prev_op != next_op else 'same'}|{next_op}|{Machine.p1_bin(p1)}"

    @staticmethod
    def decide(policy, p1, prev_op=None, next_op=None):
        route = policy["route"]
        if route in ROUTES:
            return route, f"always {route}"
        hi, lo = policy.get("hi", 0.7), policy.get("lo", 0.2)
        if route == "table":
            k = Machine.key(prev_op, next_op, p1)
            got = policy.get("table", {}).get(k)
            if got:
                return got, f"learned in sleep for {k.replace('|', ', ')}"
            route = "adaptive"
        if route == "aware":
            if prev_op != next_op:
                return "verbal", f"the operation changes ({prev_op} -> {next_op}): say it and read it again"
            if p1 >= hi:
                return "snap", f"same operation, p1 {p1:.2f} >= {hi:g}: commit to the top token"
            return "soft", f"same operation, p1 {p1:.2f} < {hi:g}: keep the top few alive"
        if p1 >= hi:
            return "snap", f"p1 {p1:.2f} >= {hi:g}: commit to the top token"
        if p1 >= lo:
            return "soft", f"{lo:g} <= p1 {p1:.2f} < {hi:g}: keep the top few alive"
        return "verbal", f"p1 {p1:.2f} < {lo:g}: say it and read it again"

    def chain(self, tasks, policy, lens=False, on_step=None):
        """Run every task's steps, batched across tasks. policy: dict(route = verbal | snap | soft | adaptive | aware |
        table, hi, lo, floor (None = no check), table {key: route}). -> per task a list of step records;
        record["passes"] is cumulative; record["key"] is what a learned router saw at the hand-off into the step."""
        n = len(tasks)
        recs = [[] for _ in range(n)]
        prev = [None] * n                    # dict(row, write, ids, lp, p1, word)
        passes = [0] * n
        floor = policy.get("floor") if policy["route"] not in ROUTES else None
        smax = max(len(t["steps"]) for t in tasks)
        for s in range(smax):
            act = [i for i in range(n) if len(tasks[i]["steps"]) > s]
            routes, reasons, keys = {}, {}, {}
            for i in act:
                if s == 0:
                    routes[i], reasons[i], keys[i] = "start", "the start word, read as text", None
                else:
                    po, no = tasks[i]["steps"][s - 1]["op"], tasks[i]["steps"][s]["op"]
                    forced = (tasks[i].get("force") or {}).get(s)
                    if forced:
                        routes[i], reasons[i] = forced, f"dream: trying {forced} at this hand-off"
                    else:
                        routes[i], reasons[i] = self.decide(policy, prev[i]["p1"], po, no)
                    keys[i] = self.key(po, no, prev[i]["p1"])
            self._ensure_words([i for i in act if routes[i] == "verbal"], prev, passes)
            rows, writes, inputs = self._inputs(tasks, act, s, routes, prev)
            r = self.run(rows, writes=writes, lens=lens)
            for i in act:
                passes[i] += 1
            out = {i: self._record(tasks[i], s, r, j, routes[i], reasons[i], inputs[j], lens) for j, i in enumerate(act)}
            # the check: a written hand-off that left the step unsure is redone from the spoken word
            if floor is not None and s > 0:
                redo = [i for i in act if routes[i] in ("snap", "soft") and out[i]["p1"] < floor]
                if redo:
                    self._ensure_words(redo, prev, passes)
                    rr = {i: "verbal" for i in redo}
                    rows2, writes2, inputs2 = self._inputs(tasks, redo, s, rr, prev)
                    r2 = self.run(rows2, writes=writes2, lens=lens)
                    for j, i in enumerate(redo):
                        passes[i] += 1
                        alt = self._record(tasks[i], s, r2, j, "verbal",
                                           f"checked: {routes[i]} gave p1 {out[i]['p1']:.2f} < {floor:g}", inputs2[j], lens)
                        if alt["p1"] > out[i]["p1"]:
                            alt["checked"] = f"redone from the word: p1 {out[i]['p1']:.2f} -> {alt['p1']:.2f}, kept"
                            out[i] = alt
                            rows[act.index(i)], writes[act.index(i)] = rows2[j], writes2[j]
                        else:
                            out[i]["checked"] = f"redone from the word: p1 {alt['p1']:.2f}, not better, kept {routes[i]}"
            for j, i in enumerate(act):
                rec = out[i]
                rec["passes"] = passes[i]
                rec["key"], rec["chosen"] = keys[i], routes[i]
                recs[i].append(rec)
                prev[i] = dict(row=rows[j], write=writes[j], ids=rec["_ids"], lp=rec["_lp"], p1=rec["p1"], word=None)
                if on_step:
                    on_step(i, s, rec)
        return recs

    def _ensure_words(self, idx, prev, passes):
        need = [i for i in idx if prev[i]["word"] is None]
        if not need:
            return
        words, extra = self.finish([prev[i]["row"] for i in need], [prev[i]["write"] for i in need],
                                   [prev[i]["ids"][0] for i in need])
        for i, w, e in zip(need, words, extra):
            prev[i]["word"] = w
            passes[i] += e

    def _inputs(self, tasks, act, s, routes, prev):
        rows, writes, inputs = [], [], []
        for i in act:
            st = tasks[i]["steps"][s]
            rt = routes[i]
            if rt in ("start", "verbal"):
                w = tasks[i]["start"] if rt == "start" else prev[i]["word"]
                rows.append(self.frame(st["cue"], st["demos"], w))
                writes.append(None)
                inputs.append(dict(kind="text", word=w))
            else:
                k = 1 if rt == "snap" else self.soft_k
                v, m = self.mix(prev[i]["ids"], prev[i]["lp"], k)
                adapted = rt == "snap" and self.adapter is not None and self.adapter.trained
                if adapted:
                    v = self.adapter.apply(v, st["op"])
                rows.append(self.frame(st["cue"], st["demos"], None))
                writes.append(v.astype(np.float32))
                inputs.append(dict(kind=rt, mix=m, adapted=adapted))
        return rows, writes, inputs

    def _record(self, task, s, r, j, route, reason, inp, lens):
        st = task["steps"][s]
        lp = r["lp"][j]
        top = int(r["ids"][j, 0])
        rec = dict(step=s + 1, op=st["op"], cue=st["cue"], route=route, reason=reason, input=inp,
                   top=[(self.tok(t), round(float(math.exp(v)), 3)) for t, v in zip(r["ids"][j][:5], lp[:5])],
                   top_id=top, p1=float(math.exp(lp[0])), margin=float(lp[0] - lp[1]),
                   entropy=float(r["entropy"][j]), answers=st["answers"],
                   right=self.hit(top, st["answers"]) if st["answers"] else None,
                   _ids=r["ids"][j].copy(), _lp=lp.copy())
        if lens:
            rec["commit"] = int(r["commit"][j])
            rec["lens"] = [(self.tok(a), round(float(b), 3), round(float(c), 3))
                           for a, b, c in zip(r["lens_top"][j], r["lens_p"][j], r["lens_final"][j])]
        return rec

    # ------------------------------------------------------------------ baselines that do not hand anything off
    def aloud(self, tasks, restate=False):
        """Think aloud in one context: the examples of every op in the program, then the start word, then each
        step's answer written out as a word and the next cue.
            list      "Word: Monday\\nplunk: Tuesday\\nplunk:"   (the next cue may be read as applying to Monday)
            restate   "Word: Monday\\nplunk: Tuesday\\n\\nWord: Tuesday\\nplunk:"   (the answer becomes the new word)
        -> per task list of dict(word, right, passes)"""
        n = len(tasks)
        ctx = []
        for t in tasks:
            seen, demo = set(), ""
            for st in t["steps"]:
                if st["op"] not in seen:
                    seen.add(st["op"])
                    demo += "".join(f"Word: {x}\n{st['cue']}: {y}\n\n" for x, y in st["demos"])
            ctx.append(demo + f"Word: {t['start']}\n")
        recs = [[] for _ in range(n)]
        passes = [0] * n
        smax = max(len(t["steps"]) for t in tasks)
        for s in range(smax):
            act = [i for i in range(n) if len(tasks[i]["steps"]) > s]
            rows = [(self.lm.enc(ctx[i] + tasks[i]["steps"][s]["cue"] + ":"), None) for i in act]
            r = self.run(rows)
            words, extra = self.finish(rows, None, [r["ids"][j, 0] for j in range(len(act))])
            for j, i in enumerate(act):
                st = tasks[i]["steps"][s]
                passes[i] += 1 + extra[j]
                top = int(r["ids"][j, 0])
                recs[i].append(dict(word=words[j], p1=float(math.exp(r["lp"][j, 0])), passes=passes[i],
                                    right=self.hit(top, st["answers"]) if st["answers"] else None))
                ctx[i] += f"{st['cue']}: {words[j]}\n" + (f"\nWord: {words[j]}\n" if restate else "")
        return recs

    def latent_list(self, tasks, k=1, restate=False):
        """Think aloud in one context, but the answers are never spoken: each answer is written as a state (the top
        token's, k=1, or the top-k mixture) into a neutral slot where its word would have stood.
            list      "Word: Monday\\nplunk: [s1]\\nplunk: [s2]\\nplunk:"
            restate   "Word: Monday\\nplunk: [s1]\\n\\nWord: [s1]\\nplunk:"
        The whole history stays in the context, and a step costs one forward pass.
        -> per task list of dict(word, right, p1, passes)"""
        n = len(tasks)
        enc, nid = self.lm.enc, self.neutral_id
        head = []
        for t in tasks:
            seen, demo = set(), ""
            for st in t["steps"]:
                if st["op"] not in seen:
                    seen.add(st["op"])
                    demo += "".join(f"Word: {x}\n{st['cue']}: {y}\n\n" for x, y in st["demos"])
            head.append(enc(demo + "Word:") + enc(" " + t["start"]) + enc("\n"))
        body = [[] for _ in range(n)]          # token ids after the head
        slots = [[] for _ in range(n)]         # positions (relative to the body) and the vector for each
        recs = [[] for _ in range(n)]
        smax = max(len(t["steps"]) for t in tasks)
        for s in range(smax):
            act = [i for i in range(n) if len(tasks[i]["steps"]) > s]
            rows, writes = [], []
            for i in act:
                ids = head[i] + body[i] + enc(tasks[i]["steps"][s]["cue"] + ":")
                rows.append((ids, [len(head[i]) + p for p, _ in slots[i]]))
                writes.append([v for _, v in slots[i]] or None)
            r = self.run(rows, writes=writes)
            for j, i in enumerate(act):
                st = tasks[i]["steps"][s]
                top = int(r["ids"][j, 0])
                recs[i].append(dict(word=self.tok(top), p1=float(math.exp(r["lp"][j, 0])), passes=s + 1,
                                    right=self.hit(top, st["answers"]) if st["answers"] else None))
                v, _ = self.mix(r["ids"][j], r["lp"][j], k)
                v = v.astype(np.float32)
                b = body[i] + enc(st["cue"] + ":")
                slots[i].append((len(b), v))
                b = b + [nid] + enc("\n")
                if restate:
                    b = b + enc("\nWord:")
                    slots[i].append((len(b), v))
                    b = b + [nid] + enc("\n")
                body[i] = b
        return recs

    def one_pass(self, prompts, answers):
        """One forward pass per task: the whole question in one prompt. -> list of bool"""
        r = self.run([(self.lm.enc(p), None) for p in prompts])
        return [self.hit(t, a) for t, a in zip(r["ids"][:, 0], answers)]


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o
