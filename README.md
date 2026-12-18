# ConsolidatingBrain

A creature whose sleep moves inner speech into silent thought.

It thinks with a frozen Qwen3-1.7B, using the Thought Machine from
[ThoughtMachine](https://github.com/anttiluode/ThoughtMachine). A program is thought through step by step
(`March → season → next → next`). Each step's answer is handed to the next step in one of three ways:

- **verbal**: spoken as a word and read again (costs extra forward passes)
- **snap**: the top token's own state, written silently into the next step's slot after block 8
- **soft**: a mixture of the top 4 tokens' states, written the same way

ThoughtMachine's duels found two things:
- **In a groove** (the same operation repeating), silence wins. Snap gets 0.95 at six steps against 0.64 for
  verbal, at about half the passes.
- **At a gear shift** (the operation changes), speech wins. On kind of capital it is 0.91 against 0.68.

The question here: **can sleep teach the silent route to do what speech does at a gear shift?**

## Days and nights

**Day.** The brain walks between stones. Each stone has a start word and a program of 2–4 operations: next,
opposite, capital, female, past, young, kind, season and rank, each taught by five examples under a made-up name.
A right answer is worth 1, and each forward pass costs 0.1. At each hand-off the brain picks a route from its
**habit table**, keyed by three things:
- whether the operation changes
- which operation comes next
- whether the last step was sure, torn or lost

A key with no habit yet uses the p1 rule.

**Night, part 1: dreams** (as in ThoughtMachine). Every hand-off of the day is dreamt three times, with snap, soft
and verbal forced there. The habit for a key becomes whichever route scores best in its dreams.

**Night, part 2: consolidation** (new). A small adapter sits on the silent (snap) hand-off:

    v' = v + s · U gelu(Vᵀ v / s + e[next operation])        rank 32; U starts at zero, so day 1 is unchanged

It is trained by gradient through the frozen Qwen (blocks 9–27) on the day's hand-offs, toward two kinds of
target. **Neither uses answer labels:**

| hand-off | target for the next step's distribution |
|---|---|
| gear shift (the operation changes) | the brain's own **spoken** dream of that hand-off: silent thought learns to do what speech did |
| groove (the same operation again) | the plain, unadapted snap: keep the groove as it was |

Cases from every night go into a replay buffer (the newest 2000 are kept), so earlier days are not overwritten.
**Qwen's weights never change.** The adapter only touches the vector written at a silent hand-off, so ordinary
text, the spoken route and the soft route are untouched. The tests check that the weights are unchanged.

## What would count as it working

Every day brings new stones (new words, new programs, new examples). Four measures:

1. **The gear-shift gap closes on stones the adapter has not seen.** Each night, before training, the dreams
   show how often a stone comes out right with snap versus verbal forced at a gear shift. Those stones are new,
   and the adapter comes from earlier nights. If consolidation works, the snap line climbs toward the verbal line.
2. **Habits move from speech to silence.** Keys where the operation changes flip from verbal to snap, and the
   passes per stone fall.
3. **The brain beats its twin.** The twin is the same creature on the same stones, with the same habit learning
   but no consolidation.
4. **The groove survives.** The dashed lines (same operation) must not fall.

Fixed habits are also scored on the same stones: always snap, always verbal, the p1 rule, aware of operation
changes, and always snap through the adapter.

## Run it

```
pip install -r requirements.txt
python brain.py --days 8         # headless: brain vs twin vs fixed habits; runs/<time>_brain/brain.json, brain.html
python serve.py                  # the brain's world, live: http://localhost:8765
python -m unittest test_brain    # plumbing tests on a random tiny model
```

`--tiny` on either script runs a random tiny model, which only tests the plumbing.

The headless run takes about 32 stones a day plus dreams for two creatures, plus training. My guess is a few
minutes a day on the 3060. Consolidation uses gradient checkpointing on the GPU so that it fits in 12 GB. If it
still runs out of memory, try `--batch 4`.

**The live world.**
- **Day:** the brain walks to each stone and thinks in a bubble, one line per step, with the route as a colored
  dot. Click a stone in the log to see the full trace with the logit lens.
- **Night:** it curls up. The dream bubble shows each hand-off's three outcomes, then a consolidation bar with
  the loss.
- **Side panel:** the gear-shift chart, the habit table, daily scores against fixed habits, and the nights.
- **Saving:** the brain (its habits and its adapter) is kept in `runs/live_brain/` between runs. "Reset brain"
  starts over.

## Files

- `brain.py`: the adapter, the brain (sleep = dreams + consolidation), and the headless experiment
- `creature.py`, `machine.py`, `lm.py`, `data.py`: from ThoughtMachine (the creature's days, dreams and habits;
  the machine; the frozen model; the operations)
- `serve.py` and `web/`: the live world
- `test_brain.py`: tests. They check that the adapter starts as the identity, that gradient reaches it and the
  loss falls, that Qwen's weights never change, that brain and twin share stones but not the adapter, and that
  saving and restoring works.

## Results

Not run yet on the real model. Everything has only been tested on the tiny random model.

## Honest limits, before any result

- **Gear shifts are not evenly spread.** They are mostly capital → kind, next ↔ rank, season → next and
  female → young. If the adapter helps, it may help only on the kinds of shift it has seen. The dreams report
  every night, so this will show.
- **Speech is not always right.** The gear-shift target is the spoken distribution, wrong answers included. That
  keeps consolidation label-free, but it can only close the gap toward speech, never past it.
- **The agreement numbers are in-sample** (the newest training cases). The test is the next night's dreams on
  new stones.
