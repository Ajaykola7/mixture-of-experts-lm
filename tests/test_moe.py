import itertools
import pathlib
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from moe import data
from moe.model import GPT, Config, Experts, rotary, save, load
from moe.tokenizer import END, Tokenizer

TEXT = ("Once upon a time there was a cat. The cat sat on the mat and the dog sat on the log.\n" * 20
        + END + "Tom said, \"I'm here!\" 42 times; caf\u00e9, na\u00efve, \u65e5\u672c and emoji \U0001f642.\n")
SMALL = Config(vocab=300, width=32, layers=2, heads=4, context=16, hidden=48)


def experts(**change):
    torch.manual_seed(0)
    return Experts(Config(**{**SMALL.__dict__, "experts": 4, "top_k": 2, **change}))


class Tokenizing(unittest.TestCase):
    def test_round_trip(self):
        tokenizer = Tokenizer.train(TEXT, 300)
        rng = np.random.default_rng(0)
        for text in (TEXT, "", " ", "x" * 50, bytes(rng.integers(32, 127, 500).astype(np.uint8)).decode(), "\n\n  a  b \t"):
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.encode(END), [tokenizer.end])
        self.assertEqual(tokenizer.encode("a" + END + "b"), [ord("a"), tokenizer.end, ord("b")])
        self.assertLess(len(tokenizer.encode(TEXT)), len(TEXT.encode()) / 3)

    def test_learns_the_commonest_pair_first(self):
        # words: "ab" once, " ab" 4 times, " cd" twice; pairs: "ab" 5, " a" 4, " c" 2, "cd" 2 (a tie: smaller pair first)
        tokenizer = Tokenizer.train("ab ab ab ab cd cd ab", 260)
        self.assertEqual(tokenizer.merges, [(ord("a"), ord("b")), (ord(" "), 256), (ord(" "), ord("c"))])

    def test_merges_apply_in_the_learned_order(self):
        tokenizer = Tokenizer([(ord("a"), ord("b")), (256, ord("c")), (ord("b"), ord("c"))])
        self.assertEqual(tokenizer.encode("abc"), [257])
        self.assertEqual(tokenizer.encode("bc"), [258])
        self.assertEqual(tokenizer.encode("abab"), [256, 256])

    def test_saving(self):
        tokenizer = Tokenizer.train(TEXT, 300)
        with tempfile.TemporaryDirectory() as folder:
            tokenizer.save(pathlib.Path(folder) / "t.json")
            again = Tokenizer.load(pathlib.Path(folder) / "t.json")
        self.assertEqual(again.encode(TEXT), tokenizer.encode(TEXT))

    def test_chunks_end_at_story_boundaries(self):
        stories = [f"Story {k} " + "word " * (k % 7) for k in range(200)]
        text = END.join(stories) + END
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "s.txt"
            path.write_text(text)
            pieces = list(data.chunks(path, 10 ** 9, size=97))
            self.assertEqual("".join(pieces), text)
            self.assertTrue(all(p.endswith(END) for p in pieces))
            limited = "".join(data.chunks(path, 1000, size=97))
            self.assertTrue(text.startswith(limited) and limited.endswith(END) and len(limited) <= 1000)

    def test_batches_predict_the_next_token(self):
        tokens = np.arange(1000, dtype=np.uint16)
        x, y = data.batch(tokens, 8, 16, torch.Generator().manual_seed(0), "cpu")
        self.assertEqual(x.shape, (8, 16))
        self.assertTrue(torch.equal(y, x + 1))


class Model(unittest.TestCase):
    def test_rotary_depends_only_on_distance(self):
        half = 8
        angle = torch.arange(40)[:, None] * 10000.0 ** (-torch.arange(half) / half)
        cos, sin = angle.cos(), angle.sin()
        q, k = torch.randn(16), torch.randn(16)
        dot = lambda m, n: (rotary(q.expand(40, 16), cos, sin)[m] @ rotary(k.expand(40, 16), cos, sin)[n]).item()   # noqa: E731
        self.assertAlmostEqual(dot(5, 2), dot(30, 27), places=4)
        self.assertNotAlmostEqual(dot(5, 2), dot(5, 3), places=2)

    def test_the_future_is_hidden(self):
        for experts_ in (0, 4):
            torch.manual_seed(0)
            model = GPT(Config(**{**SMALL.__dict__, "experts": experts_})).eval()
            a = torch.randint(0, 300, (2, 16))
            b = a.clone()
            b[:, 10:] = torch.randint(0, 300, (2, 6))
            torch.testing.assert_close(model(a)[0][:, :10], model(b)[0][:, :10])
            self.assertGreater((model(a)[0][:, 10:] - model(b)[0][:, 10:]).abs().max(), 1e-3)

    def test_experts_match_a_token_by_token_loop(self):
        layer = experts()
        x = torch.randn(3, 5, 32)
        out, stats = layer(x)
        weight, chosen, probs, _ = layer.route(x.reshape(-1, 32))
        for n, token in enumerate(x.reshape(-1, 32)):
            expected = sum(w * (F.silu(token @ layer.gate[e]) * (token @ layer.up[e])) @ layer.down[e] for w, e in zip(weight[n], chosen[n]))
            torch.testing.assert_close(out.reshape(-1, 32)[n], expected, atol=1e-6, rtol=1e-5)
        self.assertAlmostEqual(stats["load"].sum().item(), 1.0, places=6)
        torch.testing.assert_close(weight.sum(-1), torch.ones(15))

    def test_groups_hold_every_pair_once_with_its_own_expert(self):
        layer = experts(top_k=2)
        layer.group = 4                                                               # small, so that experts need several groups
        g = torch.Generator().manual_seed(0)
        splits = {"mixed": torch.stack([torch.randperm(4, generator=g)[:2] for _ in range(23)]),
                  "all to two experts": torch.tensor([[1, 3]] * 23), "one expert left out": torch.stack([torch.randperm(3, generator=g)[:2] for _ in range(23)])}
        shapes = set()
        for name, chosen in splits.items():
            owner, pair, real, counts = layer.groups(chosen)
            shapes.add((tuple(owner.shape), tuple(pair.shape), tuple(real.shape)))
            self.assertEqual(sorted(pair[real].tolist()), list(range(46)), name)            # each (token, slot) pair exactly once
            self.assertTrue(torch.equal(chosen.reshape(-1)[pair][real], owner[:, None].expand_as(pair)[real]), name)
            self.assertEqual(counts.tolist(), torch.bincount(chosen.reshape(-1), minlength=4).tolist(), name)
        self.assertEqual(shapes, {((16,), (16, 4), (16, 4))})                               # the same shapes however the pairs fall

    def test_small_groups_change_nothing(self):
        """Many groups per expert, and gradients, against the token-by-token loop."""
        for top_k in (1, 2, 3):
            layer = experts(top_k=top_k)
            layer.group = 3
            x = torch.randn(4, 7, 32)
            out, _ = layer(x)
            weight, chosen, _, _ = layer.route(x.reshape(-1, 32))
            slow = torch.stack([sum(w * (F.silu(token @ layer.gate[e]) * (token @ layer.up[e])) @ layer.down[e] for w, e in zip(weight[n], chosen[n]))
                                for n, token in enumerate(x.reshape(-1, 32))])
            torch.testing.assert_close(out.reshape(-1, 32), slow, atol=1e-6, rtol=1e-5)
            fast_gradients = torch.autograd.grad(out.pow(2).sum(), [layer.gate, layer.down, layer.router.weight])
            slow_gradients = torch.autograd.grad(slow.pow(2).sum(), [layer.gate, layer.down, layer.router.weight])
            for fast, reference in zip(fast_gradients, slow_gradients):
                torch.testing.assert_close(fast, reference, atol=1e-5, rtol=1e-4)

    def test_identical_experts_are_one_dense_layer(self):
        for top_k in (1, 2, 4):
            layer = experts(top_k=top_k)
            with torch.no_grad():
                for p in (layer.gate, layer.up, layer.down):
                    p[:] = p[0]
            x = torch.randn(10, 32)
            out = layer(x)[0]
            dense = (F.silu(x @ layer.gate[0]) * (x @ layer.up[0])) @ layer.down[0]
            if top_k == 1:                                                   # one expert keeps its router probability
                dense = dense * layer.route(x)[0]
            torch.testing.assert_close(out, dense, atol=1e-6, rtol=1e-5)

    def test_balance_loss(self):
        layer = experts()
        x = torch.randn(4000, 32)
        with torch.no_grad():
            layer.router.weight.zero_()
            layer.router.weight += 1e-4 * torch.randn_like(layer.router.weight)   # nearly even
        self.assertAlmostEqual(layer(x)[1]["balance"].item(), 1.0, delta=0.05)
        with torch.no_grad():
            layer.router.weight.zero_()
            layer.router.weight[0] = 1.0                                        # every token prefers expert 0, then expert 1:
            layer.router.weight[1] = 0.5                                        # without this, 1 to 3 tie and any could be second
        x = x.abs()
        stats = layer(x)[1]
        self.assertGreater(stats["balance"].item(), 1.8)
        torch.testing.assert_close(stats["load"][2:], torch.zeros(2))

    def test_balance_and_z_losses_reach_the_router(self):
        """Counting who was chosen has no gradient; the losses must go through the router's probabilities and scores."""
        layer = experts()
        x = torch.randn(500, 32)
        stats = layer(x)[1]
        scores = layer.router(x).float()
        torch.testing.assert_close(stats["balance"], 4 * (stats["load"] * scores.softmax(-1).mean(0)).sum())
        torch.testing.assert_close(stats["z"], torch.logsumexp(scores, -1).pow(2).mean())
        for name in ("balance", "z"):
            gradient = torch.autograd.grad(stats[name], layer.router.weight, retain_graph=True)[0]
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_the_router_learns(self):
        layer = experts()
        layer(torch.randn(6, 32))[0].pow(2).sum().backward()
        self.assertGreater(layer.router.weight.grad.abs().max(), 0)
        unused = layer.gate.grad.abs().sum((1, 2)) == 0
        self.assertFalse(unused.all())

    def test_parameter_counts(self):
        dense, wide = GPT(SMALL), GPT(Config(**{**SMALL.__dict__, "hidden": 96}))
        mixture = GPT(Config(**{**SMALL.__dict__, "experts": 4, "top_k": 2}))
        total, active = mixture.counts()
        router = 2 * 4 * 32
        self.assertEqual(active, wide.counts()[0] + router)
        self.assertEqual(total - active, 2 * 2 * 3 * 32 * 48)
        self.assertEqual(dense.counts()[0], dense.counts()[1])

    def test_learns_a_pattern(self):
        for experts_ in (0, 4):
            torch.manual_seed(0)
            model = GPT(Config(**{**SMALL.__dict__, "experts": experts_}))
            optimiser = torch.optim.AdamW(model.parameters(), 3e-3)
            pattern = torch.tensor([list(itertools.islice(itertools.cycle([5, 17, 99, 3, 250]), k, k + 17)) for k in range(5)])
            for _ in range(150):
                losses = model(pattern[:, :-1], pattern[:, 1:])[1]
                optimiser.zero_grad()
                losses["loss"].backward()
                optimiser.step()
            self.assertLess(losses["cross_entropy"].item(), 0.05)
            start = pattern[:1, :3]
            out = model.eval().generate(start, 10, temperature=0.01, top_k=1)
            self.assertEqual(out[0].tolist(), pattern[0, :13].tolist())

    def test_routing_report(self):
        """A router that always follows the word: the word decides all of the choice, and each expert's favourites
        are exactly its words."""
        import evaluate
        tokenizer = Tokenizer([])
        words = np.repeat(np.arange(97, 101), 400)
        routes = np.stack([words - 97, (words - 96) % 4], 1)[:, None, :].repeat(2, 1)
        report = evaluate.routing(routes, words, 4, tokenizer, layer=1, top=1)
        self.assertAlmostEqual(report["word_decides"], 1.0)
        self.assertEqual([f[0]["word"] for f in report["favourites"]], ["a", "b", "c", "d"])
        np.testing.assert_allclose(report["load"], 0.25)
        mixed = evaluate.routing(np.random.default_rng(0).integers(0, 4, routes.shape), words, 4, tokenizer, layer=0)
        self.assertLess(mixed["word_decides"], 0.01)

    def test_saving(self):
        model = GPT(Config(**{**SMALL.__dict__, "experts": 4})).eval()
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "m.pt", note=1)
            again, stored = load(pathlib.Path(folder) / "m.pt")
        x = torch.randint(0, 300, (1, 16))
        torch.testing.assert_close(again(x)[0], model(x)[0])
        self.assertEqual(stored["note"], 1)


if __name__ == "__main__":
    unittest.main()
