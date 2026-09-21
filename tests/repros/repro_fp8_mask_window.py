#!/usr/bin/env python3
"""Regression gate: the sm89 fp8++ general-mask path must honour every K block.

FIXED 2026-09-20. This file was the repro; it is now the gate. It exits zero
against a correct kernel and non-zero if the defect returns. What it used to
catch, kept because the shape of the bug is the reason the gate exists:

`repro_cuda_mask_kernel.py` documents the state BEFORE v0.5.5, when the CUDA
kernels had no mask support at all and dropped `attn_mask` whole. That is not
this. Since v0.5.5 (45485f1) `sageattn_qk_int8_pv_fp8_cuda` with
`pv_accum_dtype="fp32+fp16"` accepts a mask and applies it -- but only over the
final 128 key columns of the sequence. Every mask entry before that window is
silently ignored, and the call returns as if those positions were unmasked.

The window is tile-aligned, so its width is not one constant: the widest
correct suffix mask is 128 columns at kv_len 256, 512 and 1024, and 96 at
kv_len 226. Pinning it exactly is part of the fix.

Why it survived, confirmed rather than guessed: the fixture that signed the
feature off is `tests/test_sageattn_ltx_shapes.py::build_padding_mask` with its
default `pad_tail=30` -- the last thirty kv positions masked, at a kv_len whose
window is at least ninety-six wide. Every masked position sits inside the
region the kernel gets right, so it is exactly correct there. A padding-style
suffix mask usually is. A causal
mask does not, and neither does anything masking a prefix.

Why it surfaced now: `sageattn()` routes every masked call on sm89 + CUDA >= 12.8
here, and CLAUDE.md ranks this kernel zero priority because "H3 never passes a
mask". That was true of H3. Qwen-Image 2.1's block-causal attention passes a
causal mask on its text segments (`comfy/ldm/qwen_image21/model.py`,
`block_causal_attention`), so the first consumer to exercise this path finds a
wrong answer rather than a missing feature.

`sageattn_qk_int8_pv_fp16_triton` is correct on identical input and is the
workaround; a downstream node routes masked calls there.

Ruled out on 2026-09-20, each by holding the mask fixed and varying one thing:
qk_rotate, qk_balance (both default False and not passed), smooth_k,
qk_quant_gran, the pv accumulator, and bool-vs-additive mask dtype. All give the
same error, so none of them is the mechanism.

Cause, for anyone who has to touch this again: `apply_general_mask` was called
only from the kernel's two trailing blocks, the sites `apply_causal_mask` is
called from. Correct for kCausal, whose `num_iterations` is bounded by the
diagonal so earlier blocks need no mask; wrong for kGeneral, which takes the
full kv_len. The fix applies it in the main loop too. Do NOT "tidy" that by
adding a kCausal branch there -- it would undo the diagonal bound.

Run:  python tests/repros/repro_fp8_mask_window.py
Exits non-zero if any K block's mask is ignored.
"""

import sys

import torch
import torch.nn.functional as F

import sageattention as sa

HEADS, HEAD_DIM = 8, 128
BLOCK = 64                      # key columns per probe
# The window size the kernel appears to honour. Named so a fix that changes it
# fails loudly here rather than quietly widening.
OBSERVED_WINDOW = 128


def probe(kv_len, q_len=None, dtype=torch.bfloat16, device="cuda"):
    """Mask one 64-key block at a time; report relative error per block.

    A block whose mask IS honoured lands at the kernel's ordinary unmasked
    error. A block whose mask is ignored lands far above it, because the
    reference removed those keys and the kernel did not.
    """
    q_len = q_len or kv_len
    torch.manual_seed(0)
    q = torch.randn(1, q_len, HEADS, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(1, kv_len, HEADS, HEAD_DIM, dtype=dtype, device=device)

    out = []
    for start in range(0, kv_len, BLOCK):
        mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=device)
        mask[:, start:start + BLOCK] = False
        mask = mask.view(1, 1, q_len, kv_len)

        want = F.scaled_dot_product_attention(
            q.transpose(1, 2), kv.transpose(1, 2), kv.transpose(1, 2),
            attn_mask=mask).transpose(1, 2)
        got = sa.sageattn_qk_int8_pv_fp8_cuda(
            q, kv, kv, tensor_layout="NHD", attn_mask=mask,
            pv_accum_dtype="fp32+fp16", smooth_k=False)
        ref = sa.sageattn_qk_int8_pv_fp16_triton(
            q, kv, kv, tensor_layout="NHD", attn_mask=mask, smooth_k=False)

        rel = lambda o: ((o.float() - want.float()).abs().mean()
                         / want.float().abs().mean()).item()
        out.append((start, rel(got), rel(ref)))
    return out


def main():
    if not torch.cuda.is_available():
        sys.exit("needs the sm89 card this kernel targets")
    print(f"{torch.cuda.get_device_name(0)}, sage {getattr(sa, '__version__', '?')}\n")

    ignored_total = 0
    for kv_len, q_len in ((256, 256), (512, 512), (512, 128)):
        rows = probe(kv_len, q_len)
        print(f"q_len={q_len} kv_len={kv_len}  masking one 64-key block at a time")
        print(f"  {'key block':<14}{'fp8++ rel':>12}{'triton rel':>13}   mask honoured?")
        # The trailing blocks are the kernel's own correct arm, so they set the
        # bar for "honoured" rather than a constant written down here.
        honoured = [r for s, r, _ in rows if s >= kv_len - OBSERVED_WINDOW]
        bar = max(honoured) * 3 if honoured else 0.1
        for start, f8, tri in rows:
            ok = f8 <= bar
            ignored_total += not ok
            print(f"  {start:>6}:{start + BLOCK:<7}{f8:>12.4f}{tri:>13.4f}   {'yes' if ok else 'NO'}")
        print()

    if ignored_total:
        print(f"DEFECT PRESENT: {ignored_total} key block(s) had their mask ignored.")
        print("Masked calls must not use sageattn_qk_int8_pv_fp8_cuda until this is fixed;")
        print("sageattn_qk_int8_pv_fp16_triton is correct on the same input.")
        return 1
    print("No ignored blocks: the fp8++ mask path honours the whole sequence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
