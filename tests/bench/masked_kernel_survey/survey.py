#!/usr/bin/env python3
"""Which sage entry points serve a mask correctly, and what each costs.

Three questions, all raised by the sm89 fp8++ mask-window defect
(`tests/repros/repro_fp8_mask_window.py`, CHANGELOG "Known kernel bugs"):

1. Which entry points honour `attn_mask` at all, and which drop it?
2. How wide is the fp8++ window, and does it move with the sequence?
3. Of the ones that are correct, what does each cost at a real shape?

Only question 3 is a measurement with conditions; it is synthetic (isolated
kernel calls, one process, no surrounding model) and therefore says which
kernel is faster in isolation, never what a render saves. Per repo discipline
the numbers live in the JSON this writes, not in prose anywhere.

    python tests/bench/masked_kernel_survey/survey.py
"""

import pathlib
import sys
import time

import torch
import torch.nn.functional as F

import sageattention as sa

# tests/, for the shared result-file writer.
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
import _result_json  # noqa: E402

OUT = pathlib.Path(__file__).parent

# Qwen-Image 2.1's DiT, the workload that surfaced the defect: 32 heads,
# head_dim 128, bf16, one attention per block.
HEADS, HEAD_DIM, DTYPE = 32, 128, torch.bfloat16


def entry_points():
    """(label, callable(q,k,v,mask,layout)) for every path a caller can pick."""
    def fp8pp(q, k, v, m, layout):
        return sa.sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout=layout, attn_mask=m,
                                               pv_accum_dtype="fp32+fp16", smooth_k=False)

    def fp8(q, k, v, m, layout):
        return sa.sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout=layout, attn_mask=m,
                                               pv_accum_dtype="fp32+fp32", smooth_k=False)

    def fp16_cuda(q, k, v, m, layout):
        return sa.sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout=layout, attn_mask=m,
                                                pv_accum_dtype="fp32", smooth_k=False)

    def fp16_triton(q, k, v, m, layout):
        return sa.sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout=layout,
                                                  attn_mask=m, smooth_k=False)

    def dispatcher(q, k, v, m, layout):
        return sa.sageattn(q, k, v, tensor_layout=layout, attn_mask=m, smooth_k=False)

    return [
        ("fp8_cuda++ (fp32+fp16)", fp8pp),
        ("fp8_cuda   (fp32+fp32)", fp8),
        ("fp16_cuda  (fp32)", fp16_cuda),
        ("fp16_triton", fp16_triton),
        ("sageattn() dispatcher", dispatcher),
    ]


def masks(n, device):
    """The mask shapes a caller plausibly passes, named by what they test."""
    ones = lambda: torch.ones((n, n), dtype=torch.bool, device=device)  # noqa: E731
    causal = ones().tril()
    prefix = ones(); prefix[:, :64] = False
    suffix = ones(); suffix[:, n - 64:] = False
    return [("causal (what Qwen 2.1 passes)", causal),
            ("prefix masked (first 64 keys)", prefix),
            ("suffix masked (last 64 keys)", suffix)]


def rel(got, want):
    return ((got.float() - want.float()).abs().mean()
            / want.float().abs().mean()).item()


def fn_causal(q, k, v, device):
    """The fp8++ kernel's own native causal mode: its correct answer for a
    causal mask, with the same V quantization the masked path has."""
    return sa.sageattn_qk_int8_pv_fp8_cuda(
        q, k, v, tensor_layout="NHD", is_causal=True,
        pv_accum_dtype="fp32+fp16", smooth_k=False)


def correctness(n=512, device="cuda"):
    """Relative error per (entry point, mask), plus the structural row-0 check.

    Row 0 under a causal mask attends to exactly one key, so its output must BE
    that key's value. That is a yes/no a wrong mask cannot pass, unlike an rtol
    summary which a partially-applied mask can sit inside.
    """
    torch.manual_seed(0)
    q = torch.randn(1, n, HEADS, HEAD_DIM, dtype=DTYPE, device=device)
    kv = torch.randn(1, n, HEADS, HEAD_DIM, dtype=DTYPE, device=device)
    rows = []
    for label, fn in entry_points():
        entry = {"entry_point": label, "per_mask": {}}
        for mask_label, m2 in masks(n, device):
            m4 = m2.view(1, 1, n, n)
            want = F.scaled_dot_product_attention(
                q.transpose(1, 2), kv.transpose(1, 2), kv.transpose(1, 2),
                attn_mask=m4).transpose(1, 2)
            try:
                got = fn(q, kv, kv, m4, "NHD")
                e = rel(got, want)
                extra = {}
                if mask_label.startswith("causal"):
                    # Row 0 must be v[0], but "must be" is only exact for a
                    # kernel that does not quantize V. fp8 V-quantization puts
                    # a correct fp8 kernel a visible distance from v[0], so the
                    # bar is the SAME kernel's native is_causal arm -- its own
                    # correct answer for this mask, carrying the same
                    # quantization error. A constant threshold here read a
                    # fixed kernel as broken on 2026-09-20.
                    drift = (got[0, 0].float() - kv[0, 0].float()).abs().max().item()
                    try:
                        native = fn_causal(q, kv, kv, device)
                        bar = (native[0, 0].float() - kv[0, 0].float()).abs().max().item()
                    except Exception:
                        bar = None
                    extra["row0_vs_v0_max_abs"] = drift
                    extra["row0_bar_from_native_causal"] = bar
                    extra["row0_ok"] = bar is not None and drift <= max(bar * 2, 1e-4)
                entry["per_mask"][mask_label] = {"rel_err": e, **extra}
            except Exception as exc:
                entry["per_mask"][mask_label] = {"raised": f"{type(exc).__name__}: {exc}"}
        rows.append(entry)
    return {"seq_len": n, "results": rows}


def window(device="cuda"):
    """Where the fp8++ mask starts being honoured, per kv_len.

    Masks one 64-key block at a time and finds the lowest block index whose
    masking actually changes the output. Reported as a count of honoured
    trailing columns so a fix that widens it shows up as a different number
    rather than as silence.
    """
    BLOCK = 64
    out = []
    for n in (256, 512, 1024, 2048):
        torch.manual_seed(0)
        q = torch.randn(1, n, HEADS, HEAD_DIM, dtype=DTYPE, device=device)
        kv = torch.randn(1, n, HEADS, HEAD_DIM, dtype=DTYPE, device=device)
        honoured_from = None
        per_block = []
        for start in range(0, n, BLOCK):
            m = torch.ones((n, n), dtype=torch.bool, device=device)
            m[:, start:start + BLOCK] = False
            m4 = m.view(1, 1, n, n)
            want = F.scaled_dot_product_attention(
                q.transpose(1, 2), kv.transpose(1, 2), kv.transpose(1, 2),
                attn_mask=m4).transpose(1, 2)
            got = sa.sageattn_qk_int8_pv_fp8_cuda(
                q, kv, kv, tensor_layout="NHD", attn_mask=m4,
                pv_accum_dtype="fp32+fp16", smooth_k=False)
            ref = sa.sageattn_qk_int8_pv_fp16_triton(
                q, kv, kv, tensor_layout="NHD", attn_mask=m4, smooth_k=False)
            # "Honoured" is measured against the triton arm on the same mask,
            # not a constant: that is the same kernel family's correct answer.
            ok = rel(got, want) <= rel(ref, want) * 3
            per_block.append({"key_block_start": start, "honoured": ok})
            if ok and honoured_from is None:
                honoured_from = start
        out.append({"kv_len": n,
                    "honoured_from_key": honoured_from,
                    "honoured_trailing_columns": None if honoured_from is None else n - honoured_from,
                    "per_block": per_block})
    return out


def timing(shapes, device="cuda", iters=20, warmup=5):
    """Wall time per call for the paths that are correct, plus SDPA.

    Synthetic and isolated: no model around it, no L2 pressure from anything
    else, one process. It ranks kernels at a shape; it does not predict a
    render.
    """
    out = []
    for q_len, kv_len, masked in shapes:
        torch.manual_seed(0)
        q = torch.randn(1, q_len, HEADS, HEAD_DIM, dtype=DTYPE, device=device)
        kv = torch.randn(1, kv_len, HEADS, HEAD_DIM, dtype=DTYPE, device=device)
        m4 = None
        if masked:
            m4 = torch.ones((q_len, kv_len), dtype=torch.bool,
                            device=device).tril(kv_len - q_len).view(1, 1, q_len, kv_len)

        arms = {
            "fp16_triton": lambda: sa.sageattn_qk_int8_pv_fp16_triton(
                q, kv, kv, tensor_layout="NHD", attn_mask=m4, smooth_k=False),
            "sdpa": lambda: F.scaled_dot_product_attention(
                q.transpose(1, 2), kv.transpose(1, 2), kv.transpose(1, 2),
                attn_mask=m4).transpose(1, 2),
        }
        if not masked:
            # Only correct without a mask, so only offered here.
            arms["fp8_cuda++"] = lambda: sa.sageattn_qk_int8_pv_fp8_cuda(
                q, kv, kv, tensor_layout="NHD", pv_accum_dtype="fp32+fp16", smooth_k=False)
            arms["fp16_cuda"] = lambda: sa.sageattn_qk_int8_pv_fp16_cuda(
                q, kv, kv, tensor_layout="NHD", pv_accum_dtype="fp32", smooth_k=False)

        row = {"q_len": q_len, "kv_len": kv_len, "masked": masked, "ms_per_call": {}}
        for name, fn in arms.items():
            try:
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
                row["ms_per_call"][name] = (time.perf_counter() - t0) / iters * 1e3
            except Exception as exc:
                row["ms_per_call"][name] = f"{type(exc).__name__}: {exc}"
        out.append(row)
    return out


def main():
    if not torch.cuda.is_available():
        sys.exit("needs the sm89 card these kernels target")

    # Qwen-Image 2.1 at its 16x latent downscale: 1328x1328 and 2048x2048
    # canvases, a 300-row text prefix, and the text segment itself.
    shapes = [(6889, 7189, False), (16384, 16684, False), (300, 300, True)]

    record = {
        "generated": time.strftime("%Y-%m-%d"),
        "device": torch.cuda.get_device_name(0),
        "sage_version": getattr(sa, "__version__", "unknown"),
        "torch": torch.__version__,
        "head_config": {"heads": HEADS, "head_dim": HEAD_DIM, "dtype": str(DTYPE)},
        "what_this_is": (
            "Synthetic, isolated kernel calls. Ranks kernels at a shape; says "
            "nothing about what a render saves."),
        "correctness": correctness(),
        "fp8pp_mask_window": window(),
        "timing": timing(shapes),
    }

    path = OUT / f"survey_{record['generated']}.json"
    # rel_err and the row-0 drift are NaN when a kernel returns NaN.
    _result_json.write(path, record)

    print(f"{record['device']}, sage {record['sage_version']}\n")
    print("correctness at seq=512 (rel err; lower is better)")
    hdr = [m for m, _ in masks(512, "cuda")]
    print(f"  {'entry point':<26}" + "".join(f"{h[:26]:>28}" for h in hdr))
    for row in record["correctness"]["results"]:
        cells = ""
        for h in hdr:
            cell = row["per_mask"][h]
            cells += f"{cell.get('rel_err', float('nan')):>28.4f}"
        print(f"  {row['entry_point']:<26}{cells}")
    print("\n  row 0 under a causal mask must equal v[0] exactly:")
    for row in record["correctness"]["results"]:
        cell = row["per_mask"][hdr[0]]
        v = cell.get("row0_vs_v0_max_abs")
        if v is not None:
            bar = cell.get("row0_bar_from_native_causal")
            verdict = "ok" if cell.get("row0_ok") else "WRONG"
            bar_s = "n/a" if bar is None else f"{bar:.5f}"
            print(f"    {row['entry_point']:<26} max_abs={v:.5f} "
                  f"(native-causal bar {bar_s})  {verdict}")
    print("\nfp8++ mask window")
    for w in record["fp8pp_mask_window"]:
        print(f"  kv_len={w['kv_len']:<6} honoured trailing columns: "
              f"{w['honoured_trailing_columns']}")
    print(f"\nwrote {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
