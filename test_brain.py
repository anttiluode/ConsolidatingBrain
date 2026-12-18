"""Plumbing tests on a random tiny Qwen.    python -m unittest test_brain -v"""
import unittest

import numpy as np
import torch

import lm as L
from brain import Adapter, Brain
from creature import Creature
from machine import Machine


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Machine(L.tiny(), seed=0)

    def test_adapter_starts_as_identity(self):
        a = Adapter(self.m.lm.d, 8)
        v = np.random.default_rng(0).normal(size=self.m.lm.d).astype(np.float32)
        self.assertTrue(np.allclose(a.apply(v, "next"), v))
        self.assertTrue(np.allclose(a.apply(v, "never-seen-op"), v))

    def test_gradient_reaches_the_adapter_and_the_loss_falls(self):
        b = Brain(self.m, seed=1, rank=8, steps=1, batch=4, lr=3e-2)
        t = self.m.task("Monday", ["next", "next"])
        v, _ = self.m.mix(np.arange(16), np.zeros(16, np.float32) - 3, 1)
        case = dict(row=self.m.frame("plunk", t["steps"][1]["demos"], None), v=v.astype(np.float32), op="next",
                    kind="shift", ids=np.array([7, 8]), p=np.array([0.9, 0.05], np.float32))
        b.adapter.s.fill_(1.0)
        first = float(b._loss([case]).detach())
        for _ in range(40):
            b.opt.zero_grad()
            loss = b._loss([case])
            loss.backward()
            b.opt.step()
        self.assertTrue(b.adapter.U.grad is not None and float(b.adapter.U.grad.abs().sum()) > 0)
        self.assertLess(float(b._loss([case]).detach()), first)

    def test_model_weights_never_change(self):
        before = [p.detach().clone() for p in self.m.lm.model.parameters()]
        b = Brain(self.m, seed=2, rank=8, steps=3, batch=4)
        tasks = b.stones(4)
        b.close_day(tasks, b.wake(tasks))
        b.sleep()
        self.assertTrue(all(torch.equal(a, p) for a, p in zip(before, self.m.lm.model.parameters())))
        self.assertIsNone(self.m.adapter)                     # the adapter is only on while the brain thinks

    def test_brain_and_twin_share_stones_but_not_the_adapter(self):
        b, tw = Brain(self.m, seed=3, rank=8, steps=2), Creature(self.m, seed=3)
        tasks = b.stones(3)
        b.wake(tasks)
        tw.wake(tasks)
        b.sleep()
        tw.sleep()
        self.assertEqual(len(b.nights), 1)
        self.assertIn("shift snap", b.nights[0]["gaps"])

    def test_right_padding_changes_nothing(self):
        t1, t2 = self.m.task("Monday", ["next"]), self.m.task("bull", ["female", "young"])
        rows = [self.m.frame("plunk", t1["steps"][0]["demos"], "Monday"), self.m.frame("vurn", t2["steps"][0]["demos"], None),
                self.m.frame("vurn", t2["steps"][0]["demos"][:2], "bull")]
        self.assertGreater(len({len(r[0]) for r in rows}), 1)
        w = [None, np.ones(self.m.lm.d, np.float32), None]
        together = self.m.run(rows, writes=w, read=[3], lens=True)
        for i in range(3):
            alone = self.m.run([rows[i]], writes=[w[i]], read=[3], lens=True)
            self.assertTrue(np.allclose(together["lp"][i], alone["lp"][0], atol=1e-4))
            self.assertTrue(np.array_equal(together["ids"][i], alone["ids"][0]))
            self.assertTrue(np.allclose(together["states"][3][i], alone["states"][3][0], atol=1e-4))
            self.assertEqual(together["commit"][i], alone["commit"][0])

    def test_save_and_restore(self):
        import tempfile
        b = Brain(self.m, seed=4, rank=8, steps=2)
        tasks = b.stones(3)
        b.close_day(tasks, b.wake(tasks))
        b.sleep()
        with torch.no_grad():
            b.adapter.U.add_(0.01)
        with tempfile.TemporaryDirectory() as d:
            b.save(d)
            c = Brain(self.m, seed=0, rank=8)
            self.assertTrue(c.restore(d))
            self.assertTrue(torch.equal(c.adapter.U, b.adapter.U))
            self.assertEqual(c.day, b.day)


if __name__ == "__main__":
    unittest.main()
