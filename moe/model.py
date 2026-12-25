"""A small GPT (pre-norm, RMSNorm, rotary positions, SwiGLU), with either a dense feed-forward layer in every block or
a mixture of experts: a router sends each token to its top k of E smaller feed-forward networks (Shazeer et al., 2017;
Fedus, Zoph and Shazeer, 2022). No token is ever dropped for lack of room in an expert.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int = 4097
    width: int = 256
    layers: int = 6
    heads: int = 8
    context: int = 256
    hidden: int = 688            # of each feed-forward network (each expert, in a mixture)
    experts: int = 0             # 0 for a dense model
    top_k: int = 2
    balance: float = 0.01        # weight of the load-balancing loss
    z_loss: float = 0.001        # weight of the router z-loss (Zoph et al., 2022)


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rotary(x, cos, sin):
    """Rotate each pair (first half, second half) of every head's channels by a position-dependent angle (Su et al.,
    2021), so that a query and a key meet with an angle that depends only on how far apart they are."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Dense(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.width, config.hidden, bias=False)
        self.up = nn.Linear(config.width, config.hidden, bias=False)
        self.down = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x)), {}


class Experts(nn.Module):
    """E SwiGLU networks and a router. Returns the output and the router's losses and statistics.

    Every token goes to its top k experts, which makes n x k (token, expert) pairs of work, and how many of them each
    expert gets changes from batch to batch. They are handled in groups of one fixed size: an expert's last group is
    filled up with places that count for nothing. Every batch then runs the same operations on the same shapes. With
    one differently sized piece per expert instead, an Apple GPU kept memory for every size it had ever seen and ran
    out within a few steps."""

    group = 512                                                                  # pairs in a group, at most

    def __init__(self, config):
        super().__init__()
        e, d, h = config.experts, config.width, config.hidden
        self.top_k = config.top_k
        self.router = nn.Linear(d, e, bias=False)
        self.gate = nn.Parameter(torch.randn(e, d, h) * 0.02)
        self.up = nn.Parameter(torch.randn(e, d, h) * 0.02)
        self.down = nn.Parameter(torch.randn(e, h, d) * 0.02)

    def route(self, x):
        """(weights (n, k), chosen experts (n, k), all router probabilities (n, E), router logits (n, E))."""
        logits = self.router(x).float()
        probs = logits.softmax(-1)
        weight, chosen = probs.topk(self.top_k, -1)
        if self.top_k > 1:
            weight = weight / weight.sum(-1, keepdim=True)
        return weight, chosen, probs, logits

    def groups(self, chosen):
        """Split the pairs into same-sized groups, each for one expert.

        chosen (n, k). Returns (expert of each group (g,), pair in each place (g, size), whether the place is real
        (g, size), pairs per expert (E,)). A pair is numbered token * k + slot. g and size depend only on n and k."""
        pairs, experts = chosen.numel(), len(self.gate)
        size = max(1, min(self.group, -(-pairs // experts)))
        count = -(-pairs // size) + experts                                       # enough however uneven the split
        flat = chosen.reshape(-1)
        order = torch.argsort(flat)                                              # the pairs, one expert after another
        counts = torch.bincount(flat, minlength=experts)
        need = (counts + size - 1) // size                                       # groups each expert takes
        end, last = counts.cumsum(0), need.cumsum(0)
        index = torch.arange(count, device=flat.device)
        owner = (index[:, None] >= last).sum(1).clamp(max=experts - 1)
        place = (end - counts)[owner, None] + (index - (last - need)[owner])[:, None] * size + torch.arange(size, device=flat.device)
        real = (place < end[owner, None]) & (index < last[-1])[:, None]
        return owner, order[place.clamp(max=pairs - 1)], real, counts

    def forward(self, x):
        shape, x = x.shape, x.reshape(-1, x.shape[-1])
        weight, chosen, probs, logits = self.route(x)
        owner, pair, real, counts = self.groups(chosen)
        token = pair // self.top_k
        h = x[token]                                                             # (groups, size, width)
        y = torch.bmm(F.silu(torch.bmm(h, self.gate[owner])) * torch.bmm(h, self.up[owner]), self.down[owner])
        y = y * (weight.reshape(-1)[pair] * real).to(x.dtype)[..., None]
        out = torch.zeros_like(x).index_add_(0, token.reshape(-1), y.reshape(-1, y.shape[-1]))
        load = counts.float() / chosen.numel()
        balance = len(self.gate) * torch.sum(load * probs.mean(0))              # 1 when perfectly even, E when collapsed
        z = torch.logsumexp(logits, -1).pow(2).mean()
        return out.reshape(shape), {"balance": balance, "z": z, "load": load.detach(), "chosen": chosen.detach()}


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.width), RMSNorm(config.width)
        self.attention = Attention(config)
        self.ffn = Experts(config) if config.experts else Dense(config)

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        y, stats = self.ffn(self.norm2(x))
        return x + y, stats


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        half = config.width // config.heads // 2
        angle = torch.arange(config.context)[:, None] * 10000.0 ** (-torch.arange(half) / half)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for name, p in self.named_parameters():
            if p.dim() >= 2 and "router" not in name:
                nn.init.normal_(p, 0.0, 0.02 / (math.sqrt(2 * config.layers) if name.endswith(("out.weight", "down.weight", "down")) else 1))

    def forward(self, idx, targets=None):
        """Logits (b, t, vocab); with targets also the loss to minimise and its parts."""
        t = idx.shape[1]
        x = self.embed(idx)
        stats = []
        for block in self.blocks:
            x, s = block(x, self.cos[:t], self.sin[:t])
            stats.append(s)
        logits = self.norm(x) @ self.embed.weight.T                              # tied input and output embeddings
        if targets is None:
            return logits, None, stats
        cross = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss = cross
        if self.config.experts:
            loss = loss + self.config.balance * sum(s["balance"] for s in stats) + self.config.z_loss * sum(s["z"] for s in stats)
        return logits, {"loss": loss, "cross_entropy": cross}, stats

    def counts(self):
        """(all parameters, parameters used for one token), embeddings included once."""
        total = sum(p.numel() for p in self.parameters())
        if not self.config.experts:
            return total, total
        c = self.config
        unused = c.layers * (c.experts - c.top_k) * 3 * c.width * c.hidden
        return total, total - unused

    @torch.no_grad()
    def generate(self, idx, steps, temperature=0.8, top_k=40, generator=None, end=None):
        for _ in range(steps):
            logits = self(idx[:, -self.config.context:])[0][:, -1].float() / temperature
            logits[logits < logits.topk(top_k, -1).values[:, -1:]] = -float("inf")
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], 1)
            if end is not None and bool((nxt == end).all()):
                break
        return idx


def save(model, path, **extra):
    torch.save({"config": asdict(model.config), "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**stored["config"]))
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
