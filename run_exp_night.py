#!/usr/bin/env python3
"""Night run — companion measurements for the Compression of Knowledge paper.

Parts (each guarded: completed parts/levels are skipped on rerun):
  L  Lossless coding of the raw Qwen2.5-1.5B-Instruct safetensors artifact:
     zstd-3 / zstd-19 on the whole file; zstd-19 on BF16 byte-split streams
     (high byte = sign+exponent side, low byte = mantissa side); byte entropies.
  W  Wanda pruning (calibration on eval-text tokens [0:3584], i.e. BEFORE the
     perplexity window) at sparsity 0.30/0.50/0.70/0.90, same accounting and
     eval harness as Experiment A.
  E  Embedding factorisation: svd_lowrank of the (tied) embedding at ranks
     768/384/192, rest of model dense; perplexity + probes per rank.
  Q  Quantization control: per-output-channel symmetric RTN INT8 / INT4 on the
     same Linear set Experiment A pruned; embeddings dense; perplexity + probes.

Perplexity/probes/accounting are imported from run_exp_a so every number is
directly comparable with Experiment A (window [4000:8096], 512-token chunks,
24 probes, 12-token cap).
"""
import glob, json, math, os, sys, time, traceback
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_exp_a as A

torch.set_num_threads(4)
OUT = os.path.join(HERE, "night_results.json")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_out():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {}


def save_out(res):
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)


def eval_row(model, tok, text_ids, packed, dense):
    ppl = A.perplexity(model, tok, text_ids)
    correct, samples = A.run_probes(model, tok)
    sample_text = A.open_sample(model, tok)
    return {
        "packed_bytes": packed,
        "dense_bytes": dense,
        "packed_ratio_vs_dense": round(packed / dense, 4),
        "perplexity": round(ppl, 3),
        "probes_correct": correct,
        "probes_total": len(A.PROBES),
        "probe_samples": samples,
        "open_sample": sample_text[:400],
    }


# ---------------------------------------------------------------- Part L
def part_lossless(res):
    out = res.get("lossless", {})
    if "split_ratio" in out:
        log("L skip (done)")
        return
    import numpy as np
    import zstandard as zstd
    path = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/model.safetensors"))[0]
    raw_size = os.path.getsize(path)
    out.setdefault("file", os.path.basename(os.path.dirname(path)) + "/model.safetensors")
    out.setdefault("raw_bytes", raw_size)
    res["lossless"] = out
    CH = 512 * 1024 * 1024

    def compress_stream(level, transform=None):
        total = 0
        cctx = zstd.ZstdCompressor(level=level)
        with open(path, "rb") as f:
            while True:
                chunk = f.read(CH)
                if not chunk:
                    break
                if transform:
                    chunk = transform(chunk)
                total += len(cctx.compress(chunk))
        return total

    for lvl in (3, 19):
        if f"zstd{lvl}_bytes" in out:
            log(f"L zstd-{lvl} skip (saved)")
            continue
        n = compress_stream(lvl)
        out[f"zstd{lvl}_bytes"] = n
        out[f"zstd{lvl}_ratio"] = round(raw_size / n, 4)
        save_out(res)
        log(f"L zstd-{lvl}: {n/1e9:.3f} GB ratio {raw_size/n:.3f}")

    arr_counts_hi = np.zeros(256, dtype=np.int64)
    arr_counts_lo = np.zeros(256, dtype=np.int64)
    # byte-split pass (also accumulates entropies); chunks are even-sized reads
    hi_total = lo_total = 0
    cctx = zstd.ZstdCompressor(level=19)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CH)
            if not chunk:
                break
            a = np.frombuffer(chunk, dtype=np.uint8)
            hi, lo = a[1::2], a[0::2]
            arr_counts_hi += np.bincount(hi, minlength=256)
            arr_counts_lo += np.bincount(lo, minlength=256)
            hi_total += len(cctx.compress(hi.tobytes()))
            lo_total += len(cctx.compress(lo.tobytes()))
    out["split_high_bytes"] = hi_total
    out["split_low_bytes"] = lo_total
    out["split_total_bytes"] = hi_total + lo_total
    out["split_ratio"] = round(raw_size / (hi_total + lo_total), 4)

    def entropy(counts):
        p = counts / counts.sum()
        p = p[p > 0]
        return round(float(-(p * np.log2(p)).sum()), 3)
    out["high_byte_entropy_bits"] = entropy(arr_counts_hi)
    out["low_byte_entropy_bits"] = entropy(arr_counts_lo)
    res["lossless"] = out
    save_out(res)
    log(f"L DONE split ratio {out['split_ratio']} hi-ent {out['high_byte_entropy_bits']}")


# ---------------------------------------------------------------- Part W
def wanda_calibrate(tok, text_ids):
    _, model = A.load_model()
    scalers = {}

    def make_hook(name):
        def hook(mod, inp, out):
            x = inp[0].detach().float()
            s = (x * x).sum(dim=tuple(range(x.dim() - 1)))
            scalers[name] = scalers.get(name, 0) + s
        return hook

    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "embed" not in name and name != "lm_head":
            hooks.append(mod.register_forward_hook(make_hook(name)))
    ids = text_ids[:3584]
    with torch.no_grad():
        for i in range(0, len(ids) - 512, 512):
            model(input_ids=ids[i:i + 512].unsqueeze(0))
    for h in hooks:
        h.remove()
    del model
    return {k: v.sqrt() for k, v in scalers.items()}


def part_wanda(res, tok, text_ids):
    res.setdefault("wanda", {})
    todo = [s for s in (0.30, 0.50, 0.70, 0.90) if str(s) not in res["wanda"]]
    if not todo:
        log("W skip (done)")
        return
    scalers = wanda_calibrate(tok, text_ids)
    log(f"W calibration done ({len(scalers)} layers)")
    for s in todo:
        t0 = time.time()
        _, model = A.load_model()
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and name in scalers:
                    W = mod.weight.detach().float()
                    metric = W.abs() * scalers[name].unsqueeze(0)
                    k = int(s * metric.shape[1])
                    if k <= 0:
                        continue
                    thresh = torch.kthvalue(metric, k, dim=1).values
                    mask = metric > thresh.unsqueeze(1)
                    mod.weight.mul_(mask.to(mod.weight.dtype))
        packed = A.packed_bytes(model, 1)
        dense = A.dense_bytes(model)
        row = eval_row(model, tok, text_ids, packed, dense)
        row["target_sparsity"] = s
        row["seconds"] = round(time.time() - t0, 1)
        res["wanda"][str(s)] = row
        save_out(res)
        log(f"W DONE s={s} ratio={packed/dense:.3f} ppl={row['perplexity']} "
            f"probes={row['probes_correct']}/24 in {row['seconds']}s")
        del model


# ---------------------------------------------------------------- Part E
def part_embedding(res, tok, text_ids):
    res.setdefault("embedding", {})
    for r in (768, 384, 192):
        if str(r) in res["embedding"]:
            continue
        t0 = time.time()
        _, model = A.load_model()
        emb = model.get_input_embeddings().weight
        W = emb.detach().float()
        U, S, V = torch.svd_lowrank(W, q=r, niter=2)
        Wr = (U * S) @ V.T
        with torch.no_grad():
            emb.copy_(Wr.to(emb.dtype))
        dense = A.dense_bytes(model)
        fact = (W.shape[0] * r + r * W.shape[1] + r) * 2
        total = dense - W.numel() * 2 + fact
        row = eval_row(model, tok, text_ids, total, dense)
        row["rank"] = r
        row["embedding_bytes_orig"] = W.numel() * 2
        row["embedding_bytes_factored"] = fact
        row["seconds"] = round(time.time() - t0, 1)
        res["embedding"][str(r)] = row
        save_out(res)
        log(f"E DONE rank={r} ratio={total/dense:.3f} ppl={row['perplexity']} "
            f"probes={row['probes_correct']}/24 in {row['seconds']}s")
        del model


# ---------------------------------------------------------------- Part Q
def part_quant(res, tok, text_ids):
    res.setdefault("quant", {})
    for bits in (8, 4):
        if str(bits) in res["quant"]:
            continue
        t0 = time.time()
        _, model = A.load_model()
        lin = A.linear_weights(model)
        lin_ids = {id(w) for _, w in lin}
        with torch.no_grad():
            for name, w in lin:
                wf = w.detach().float()
                maxv = wf.abs().amax(dim=1, keepdim=True)
                hi = 2 ** (bits - 1) - 1
                scale = (maxv / hi).clamp(min=1e-8)
                q = torch.clamp(torch.round(wf / scale), -2 ** (bits - 1), hi)
                w.copy_((q * scale).to(w.dtype))
        total = 0
        for name, p in model.named_parameters():
            if id(p) in lin_ids:
                total += p.numel() * bits // 8 + p.shape[0] * 4  # values + fp32 scales
            else:
                total += p.numel() * 2
        dense = A.dense_bytes(model)
        row = eval_row(model, tok, text_ids, total, dense)
        row["bits"] = bits
        row["seconds"] = round(time.time() - t0, 1)
        res["quant"][str(bits)] = row
        save_out(res)
        log(f"Q DONE bits={bits} ratio={total/dense:.3f} ppl={row['perplexity']} "
            f"probes={row['probes_correct']}/24 in {row['seconds']}s")
        del model


def main():
    res = load_out()
    with open(os.path.join(HERE, "eval_text.txt"), encoding="utf-8") as f:
        eval_text = f.read()
    tok, _m = A.load_model()
    text_ids = tok(eval_text, return_tensors="pt")["input_ids"][0]
    del _m
    for name, fn in (("W", lambda: part_wanda(res, tok, text_ids)),
                     ("E", lambda: part_embedding(res, tok, text_ids)),
                     ("Q", lambda: part_quant(res, tok, text_ids)),
                     ("L", lambda: part_lossless(res))):
        try:
            fn()
        except Exception:
            res.setdefault("errors", []).append(
                {"part": name, "trace": traceback.format_exc()[-1500:]})
            save_out(res)
            log(f"PART {name} FAILED — continuing")
    log("NIGHT ALL DONE")


if __name__ == "__main__":
    main()
