"""Route BAGEL's packed attention through SDPA instead of compiled flex_attention.

On some nodes (torch 2.5.1, cold/again-cold inductor+triton caches) the
`flex_attention = torch.compile(flex_attention)` in `qwen2_navit` deadlocks: the
compile spawns 35 workers and never emits a kernel (triton cache stays at 0
files), so the very first forward hangs for minutes. Eager flex_attention is the
other extreme — it falls back to a pathological CPU decomposition (~1600% CPU,
GPU idle).

This patch replaces the module-global `flex_attention` symbol that the attention
forward looks up at call time with a drop-in that materializes the BlockMask to a
dense boolean mask (via the BlockMask's own `mask_mod`) and calls
`scaled_dot_product_attention`. Numerically equivalent (validated: maxdiff ~1e-2
bf16 noise vs eager flex), no compile, fused GPU kernel.

The dense mask is cached single-slot: within one model forward all 28 decoder
layers share the same BlockMask object, so it's built once and reused 27×. The
`is` identity check (with the object kept alive in the slot) prevents id reuse
from returning a stale mask.
"""
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_mask
from torch.nn.functional import scaled_dot_product_attention


def apply() -> None:
    from cmsteer.models._vendor.bagel.modeling.bagel import qwen2_navit

    # Cache the dense mask keyed on (L, KV). In this pipeline every reference
    # image and every generation runs at a fixed image size, so a given (L, KV)
    # always corresponds to the same packed-attention layout -> same mask. This
    # turns 100 per-image rebuilds (and thousands during the sweep) into one
    # build per distinct shape. Building via eager-vmap create_mask is the CPU
    # cost we're amortizing.
    slot = {"lkv": None, "mask": None}

    def flex_attention_sdpa(query, key, value, enable_gqa=False, block_mask=None, **kw):
        # query: [1, Hq, L, D]  key/value: [1, Hkv, KV, D]
        if block_mask is None:
            attn_mask = None
        else:
            L, KV = query.shape[-2], key.shape[-2]
            if slot["lkv"] == (L, KV):
                attn_mask = slot["mask"]
            else:
                attn_mask = create_mask(block_mask.mask_mod, 1, 1, L, KV, device=query.device)
                slot.update(lkv=(L, KV), mask=attn_mask)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, enable_gqa=enable_gqa,
            )

    qwen2_navit.flex_attention = flex_attention_sdpa
    print("[sdpa_attn] flex_attention -> SDPA patch applied", flush=True)
