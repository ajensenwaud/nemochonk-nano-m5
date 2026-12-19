"""GDP recurrence against vLLM's plain recurrence and against the expanded-step form."""
import torch
import torch.nn.functional as F

from tools.ref.model import causal_conv_silu, gated_rms_norm, gdp_step, l2norm

KEY, VALUE = 128, 64


def _normalize(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    x = x.to(dtype)
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _step(A_log, dt_bias, num_householder, state, q, k, v, a, b):
    """Ported from vLLM tests/models/nemotron_shortcut/test_gdp_kernels.py:65-81.

    state [rows, heads, VALUE, KEY]; k [rows, n, heads, KEY]; v [rows, n, heads, VALUE];
    a [rows, heads] decay logits; b [rows, n, heads] beta logits.
    """
    dtype = state.dtype
    A_log, dt_bias = A_log.to(dtype), dt_bias.to(dtype)
    decay = (-A_log.exp() * F.softplus(a.to(dtype) + dt_bias)).exp()
    state *= decay[:, :, None, None]
    for j in range(num_householder):
        key = _normalize(k[:, j], dtype)
        residual = v[:, j].to(dtype) - (state * key[:, :, None]).sum(-1)
        beta = b[:, j].to(dtype).sigmoid()[:, :, None]
        state += (beta * residual)[:, :, :, None] * key[:, :, None]
    return (state * _normalize(q, dtype)[:, :, None]).sum(-1) / KEY**0.5


def _expanded(state, q, k, v, g, beta):
    """vLLM's kernel layout (gdp.py:122-148): each Householder update is one gated delta
    step; only the first step decays, only the last reads with q."""
    n = k.shape[1]
    out = None
    for j in range(n):
        if j == 0:
            state *= torch.exp(g)[:, None, None]
        kj = l2norm(k[:, j])
        v_new = (v[:, j] - torch.einsum("hvk,hk->hv", state, kj)) * beta[:, j, None]
        state += v_new[:, :, None] * kj[:, None, :]
        qj = q if j == n - 1 else torch.zeros_like(q)
        out = torch.einsum("hvk,hk->hv", state, l2norm(qj) * KEY**-0.5)
    return out


def _inputs(tokens: int, heads: int, n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, heads, KEY, generator=g).bfloat16().float()
    k = torch.randn(tokens, heads, n, KEY, generator=g).bfloat16().float()
    v = torch.randn(tokens, heads, n, VALUE, generator=g).bfloat16().float()
    a = torch.randn(tokens, heads, generator=g).bfloat16().float()
    b = torch.randn(tokens, heads, n, generator=g).bfloat16().float()
    A_log = torch.rand(heads, generator=g) * 2 - 1
    dt_bias = torch.randn(heads, generator=g)
    init = torch.randn(heads, VALUE, KEY, generator=g) * 0.1
    return q, k, v, a, b, A_log, dt_bias, init


def test_gdp_step_matches_vllm_recurrence():
    tokens, heads, n = 12, 4, 3
    q, k, v, a, b, A_log, dt_bias, init = _inputs(tokens, heads, n)
    mine, theirs = init.clone(), init.clone()[None].double()
    for t in range(tokens):
        g = -A_log.exp() * F.softplus(a[t] + dt_bias)
        out = gdp_step(mine, q[t], k[t], v[t], g, b[t].sigmoid())
        # The vLLM test lays k, v, b out as [rows, n, heads, ...].
        ref = _step(A_log, dt_bias, n, theirs, q[t][None], k[t].transpose(0, 1)[None], v[t].transpose(0, 1)[None], a[t][None], b[t].T[None])
        torch.testing.assert_close(out.double(), ref[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mine.double(), theirs[0], atol=1e-5, rtol=1e-5)


def test_gdp_step_matches_expanded_steps():
    tokens, heads, n = 8, 3, 3
    q, k, v, a, b, A_log, dt_bias, init = _inputs(tokens, heads, n, seed=1)
    s1, s2 = init.clone(), init.clone()
    for t in range(tokens):
        g = -A_log.exp() * F.softplus(a[t] + dt_bias)
        o1 = gdp_step(s1, q[t], k[t], v[t], g, b[t].sigmoid())
        o2 = _expanded(s2, q[t], k[t], v[t], g, b[t].sigmoid())
        torch.testing.assert_close(o1, o2, atol=1e-5, rtol=1e-5)


def test_causal_conv_chunked_equals_stepwise():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(7, 5, generator=g)
    w = torch.randn(5, 4, generator=g)
    full, state = causal_conv_silu(x, torch.zeros(3, 5), w)
    s = torch.zeros(3, 5)
    for t in range(7):
        out, s = causal_conv_silu(x[t : t + 1], s, w)
        torch.testing.assert_close(out[0], full[t])
    torch.testing.assert_close(s, state)
    # Token 0 sees only itself: silu(w[:, -1] * x0).
    torch.testing.assert_close(full[0], F.silu(w[:, -1] * x[0]))


def test_gated_rms_norm_per_group():
    x = torch.tensor([[1.0, 1.0, 2.0, 2.0]])
    gate = torch.full((1, 4), 30.0)  # silu(30) ~ 30
    out = gated_rms_norm(x, gate, torch.ones(4), group=2, eps=0.0)
    # Each group of 2 is constant, so it normalises to ones.
    torch.testing.assert_close(out, torch.ones(1, 4))
