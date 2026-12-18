"""Models: Decision Transformer (main, hookable) + two baselines.

All three share one interface so train.py / eval code treat them identically:

    logits = model(states, actions, rtg, timesteps)   # (B, T, N_ACTIONS)

where, for every real step t, logits[:, t] predicts actions[:, t] using only
information available before that action is taken (states <= t, actions < t,
rtg <= t). Padded actions are -1 and are mapped to a dedicated pad index.

Inputs (from env.TrajectoryDataset):
    states    (B, T, 3, S, S) float
    actions   (B, T) long, -1 = padding
    rtg       (B, T, 1) float
    timesteps (B, T) long

Models
------
DecisionTransformer : GPT-style, tokens (R_t, s_t, a_t) interleaved, action
                      predicted from the s_t token. Exposes hook points and a
                      per-head gate (head_mask) for patching / circuit masks.
CNNBehaviorCloning  : action from the current state only (no history, no RTG).
GRUPolicy           : recurrent sequence model over (R_t, s_t, a_{t-1}), no attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from env import N_ACTIONS

PAD_ACTION = N_ACTIONS  # embedding index used for -1 (padding / "no previous action")


class StateEncoder(nn.Module):
    """Small CNN: (3, S, S) maze grid -> d_model vector. Shared by all models."""

    def __init__(self, d_model: int, size: int = 11, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
        )
        self.proj = nn.Linear(channels * size * size, d_model)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        B, T = states.shape[:2]
        x = self.conv(states.flatten(0, 1))
        return self.proj(x.flatten(1)).view(B, T, -1)


def _clean_actions(actions: torch.Tensor) -> torch.Tensor:
    return torch.where(actions < 0, torch.full_like(actions, PAD_ACTION), actions)


# --------------------------------------------------------------------------
# Hook points
# --------------------------------------------------------------------------

class HookPoint(nn.Module):
    """Identity layer. Attach torch forward hooks to read or overwrite activations.

    A forward hook that returns a tensor replaces the activation, so patching is:
        handle = model.blocks[l].attn.hook_head_out.register_forward_hook(
            lambda mod, inp, out: patched_tensor)
    Use model.cache_activations(...) for the common "record everything" case.
    """

    def forward(self, x):
        return x


# --------------------------------------------------------------------------
# Decision Transformer
# --------------------------------------------------------------------------

@dataclass
class DTConfig:
    size: int = 11
    max_steps: int = 50
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_mlp: int = 512
    dropout: float = 0.1


class Attention(nn.Module):
    """Multi-head causal self-attention written out explicitly so that each
    head's output is a separate, hookable tensor.

    Hook points (shapes for B batch, N tokens, H heads, Dh head dim):
        hook_pattern   (B, H, N, N)   attention probabilities
        hook_head_out  (B, N, H, D)   each head's contribution to the residual
                                      stream (already through W_O), before summing
    """

    def __init__(self, cfg: DTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.H, self.Dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        # W_O stored per head: (H, Dh, D) so head outputs can be kept separate.
        self.W_O = nn.Parameter(torch.empty(self.H, self.Dh, cfg.d_model))
        nn.init.normal_(self.W_O, std=0.02)
        self.b_O = nn.Parameter(torch.zeros(cfg.d_model))
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.hook_pattern = HookPoint()
        self.hook_head_out = HookPoint()

    def forward(self, x: torch.Tensor, head_gate: torch.Tensor | None) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.H, self.Dh).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))           # (B, H, N, Dh)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.Dh)
        causal = torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        pattern = self.hook_pattern(scores.softmax(-1))
        z = self.attn_drop(pattern) @ v                             # (B, H, N, Dh)
        head_out = torch.einsum("bhnd,hdm->bnhm", z, self.W_O)      # (B, N, H, D)
        if head_gate is not None:                                   # (H,) or (B, H)
            g = head_gate if head_gate.dim() == 2 else head_gate.unsqueeze(0)
            head_out = head_out * g[:, None, :, None]
        head_out = self.hook_head_out(head_out)
        return head_out.sum(2) + self.b_O


class Block(nn.Module):
    def __init__(self, cfg: DTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_mlp), nn.GELU(), nn.Linear(cfg.d_mlp, cfg.d_model)
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.hook_resid_pre = HookPoint()   # (B, N, D)
        self.hook_attn_out = HookPoint()    # (B, N, D)
        self.hook_mlp_out = HookPoint()     # (B, N, D)

    def forward(self, x, head_gate=None):
        x = self.hook_resid_pre(x)
        x = x + self.drop(self.hook_attn_out(self.attn(self.ln1(x), head_gate)))
        x = x + self.drop(self.hook_mlp_out(self.mlp(self.ln2(x))))
        return x


class DecisionTransformer(nn.Module):
    """Token sequence per step t: R_t, s_t, a_t  ->  3T tokens.

    The action a_t is predicted from the output at the s_t token, which (by the
    causal mask) sees R_<=t, s_<=t, a_<t only.
    """

    def __init__(self, cfg: DTConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DTConfig()
        D = cfg.d_model
        self.embed_state = StateEncoder(D, cfg.size)
        self.embed_rtg = nn.Linear(1, D)
        self.embed_action = nn.Embedding(N_ACTIONS + 1, D)
        self.embed_timestep = nn.Embedding(cfg.max_steps, D)
        self.embed_type = nn.Embedding(3, D)   # 0 = rtg, 1 = state, 2 = action
        self.embed_ln = nn.LayerNorm(D)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, N_ACTIONS)
        self.hook_embed = HookPoint()       # (B, 3T, D)
        self.hook_resid_final = HookPoint() # (B, 3T, D)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, states, actions, rtg, timesteps, head_mask=None):
        """head_mask: optional (n_layers, n_heads) or (B, n_layers, n_heads)
        multiplicative gates on each head's output. 1 = keep, 0 = ablate.
        Values in (0, 1) are allowed (learned circuit masks)."""
        B, T = actions.shape
        time = self.embed_timestep(timesteps)
        r = self.embed_rtg(rtg) + time
        s = self.embed_state(states) + time
        a = self.embed_action(_clean_actions(actions)) + time
        x = torch.stack([r, s, a], dim=2)                    # (B, T, 3, D)
        x = x + self.embed_type.weight                       # broadcast over (3, D)
        x = x.reshape(B, 3 * T, -1)
        x = self.hook_embed(self.drop(self.embed_ln(x)))
        for l, block in enumerate(self.blocks):
            gate = None
            if head_mask is not None:
                gate = head_mask[l] if head_mask.dim() == 2 else head_mask[:, l]
            x = block(x, gate)
        x = self.hook_resid_final(self.ln_f(x))
        state_tokens = x.view(B, T, 3, -1)[:, :, 1]          # outputs at s_t tokens
        return self.head(state_tokens)

    # -- interpretability helpers -----------------------------------------
    def hook_points(self) -> dict[str, HookPoint]:
        return {n: m for n, m in self.named_modules() if isinstance(m, HookPoint)}

    @torch.no_grad()
    def cache_activations(self, *inputs, names: list[str] | None = None, **kw):
        """Run forward and return (logits, {hook_name: activation}).

        Token layout of every (B, 3T, ...) activation: position 3t = R_t,
        3t+1 = s_t, 3t+2 = a_t. Head outputs are (B, 3T, H, D).
        """
        cache, handles = {}, []
        for n, hp in self.hook_points().items():
            if names is None or n in names:
                handles.append(hp.register_forward_hook(
                    lambda mod, inp, out, n=n: cache.__setitem__(n, out.detach())))
        try:
            logits = self(*inputs, **kw)
        finally:
            for h in handles:
                h.remove()
        return logits, cache


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

class CNNBehaviorCloning(nn.Module):
    """Markovian baseline: a_t from s_t only. No history, no return conditioning."""

    def __init__(self, size: int = 11, d_model: int = 128):
        super().__init__()
        self.encoder = StateEncoder(d_model, size)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(d_model, d_model), nn.ReLU(),
                                 nn.Linear(d_model, N_ACTIONS))

    def forward(self, states, actions=None, rtg=None, timesteps=None, **_):
        return self.mlp(self.encoder(states))


class GRUPolicy(nn.Module):
    """Recurrent baseline with the same inputs as the DT but no attention.

    Input at step t: [embed(s_t), embed(R_t), embed(a_{t-1})] -> GRU -> a_t.
    """

    def __init__(self, size: int = 11, d_model: int = 128, n_layers: int = 2):
        super().__init__()
        self.encoder = StateEncoder(d_model, size)
        self.embed_rtg = nn.Linear(1, d_model)
        self.embed_action = nn.Embedding(N_ACTIONS + 1, d_model)
        self.gru = nn.GRU(3 * d_model, d_model, num_layers=n_layers, batch_first=True)
        self.head = nn.Linear(d_model, N_ACTIONS)

    def forward(self, states, actions, rtg, timesteps=None, **_):
        acts = _clean_actions(actions)
        prev = torch.cat([torch.full_like(acts[:, :1], PAD_ACTION), acts[:, :-1]], dim=1)
        x = torch.cat([self.encoder(states), self.embed_rtg(rtg),
                       self.embed_action(prev)], dim=-1)
        out, _ = self.gru(x)
        return self.head(out)


def build_model(name: str, **kw) -> nn.Module:
    """name in {'dt', 'cnn', 'gru'}."""
    if name == "dt":
        return DecisionTransformer(DTConfig(**kw))
    if name == "cnn":
        return CNNBehaviorCloning(**kw)
    if name == "gru":
        return GRUPolicy(**kw)
    raise ValueError(f"unknown model {name!r}")


def action_loss(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over real steps only (padding = -1 is ignored)."""
    return F.cross_entropy(logits.flatten(0, 1), actions.flatten(), ignore_index=-1)


# --------------------------------------------------------------------------
# Sanity checks:  python models.py
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from env import TrajectoryDataset, generate_dataset

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = generate_dataset(2000, p_random_goal=0.0, seed=0)
    loader = DataLoader(TrajectoryDataset(data), batch_size=64, shuffle=True)

    for name in ("dt", "cnn", "gru"):
        model = build_model(name).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"])
            loss = action_loss(logits, batch["actions"])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"{name:3s} | params {n_params:>9,} | loss first {losses[0]:.3f} -> "
              f"last {losses[-1]:.3f}")
        assert losses[-1] < losses[0]

    # Causality: changing a future action must not change earlier predictions.
    model = build_model("dt").to(device).eval()
    b = {k: v[:4].to(device) for k, v in next(iter(loader)).items()}
    out1 = model(b["states"], b["actions"], b["rtg"], b["timesteps"])
    acts2 = b["actions"].clone(); acts2[:, 5] = (acts2[:, 5] + 1) % N_ACTIONS
    out2 = model(b["states"], acts2, b["rtg"], b["timesteps"])
    assert torch.allclose(out1[:, :6], out2[:, :6], atol=1e-5), "action leak!"
    assert not torch.allclose(out1[:, 6:], out2[:, 6:]), "later steps should change"

    # Hooks and head mask.
    logits, cache = model.cache_activations(b["states"], b["actions"], b["rtg"], b["timesteps"])
    print("hook points:", len(cache), "| head_out shape:",
          tuple(cache["blocks.0.attn.hook_head_out"].shape))
    cfg = model.cfg
    ones = torch.ones(cfg.n_layers, cfg.n_heads, device=device)
    assert torch.allclose(model(b["states"], b["actions"], b["rtg"], b["timesteps"],
                                head_mask=ones), out1, atol=1e-5)
    zero_l0 = ones.clone(); zero_l0[0] = 0
    out3 = model(b["states"], b["actions"], b["rtg"], b["timesteps"], head_mask=zero_l0)
    assert not torch.allclose(out3, out1)
    print("causality, hooks and head_mask checks passed")
