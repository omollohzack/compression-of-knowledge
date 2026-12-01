#!/usr/bin/env python3
"""Experiment A (preliminary run) — pruning cost curve for Qwen2.5-1.5B-Instruct.

Method (as run):
- Uniform per-matrix magnitude pruning of every nn.Linear weight in the
  transformer blocks (embeddings / lm_head left dense; they are tied in
  Qwen2.5-1.5B). No quantization, no recovery training.
- Artifact bytes: dense control = raw BF16 bytes of all parameters.
  Packed = for each pruned matrix: 1 bit/param mask + BF16 per nonzero;
  unpruned tensors at raw BF16 bytes. Payload bytes only (metadata < 0.1%).
- Perplexity: WikiText-2 test set (Salesforce/wikitext, wikitext-2-raw-v1),
  fixed token window [4000:12288], 512-token chunks, identical for every
  sparsity level. Reported absolutely and as relative change vs baseline.
- Probes: 24 fixed verifiable questions, greedy decoding, chat template,
  answer checked by normalized containment.
- One fixed open prompt continuation per level as qualitative evidence.
"""
import json, math, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.json")
LEVELS = [0.0, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95]

PROBES = [
    ("What is 17 + 25?", "42"),
    ("What is 9 x 8?", "72"),
    ("What is 100 - 37?", "63"),
    ("What is 144 / 12?", "12"),
    ("What is 15% of 200?", "30"),
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Kenya?", "Nairobi"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the chemical symbol for water?", "H2O"),
    ("How many days are there in a leap year?", "366"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("How many sides does a hexagon have?", "6"),
    ("What is the square root of 81?", "9"),
    ("What is 2 to the power of 10?", "1024"),
    ("Which gas do plants absorb from the air?", "carbon dioxide"),
    ("What is the currency of Japan?", "yen"),
    ("How many minutes are in three hours?", "180"),
    ("What is the boiling point of water in degrees Celsius?", "100"),
    ("Which is the longest river in the world?", "Nile"),
    ("What is the first element in the periodic table?", "hydrogen"),
    ("How many legs does a spider have?", "8"),
    ("What is 56 + 44?", "100"),
]
OPEN_PROMPT = "Explain in two or three sentences why the sky appears blue."


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.eval()
    return tok, model


def linear_weights(model):
    """All nn.Linear weights inside transformer blocks (not embed/lm_head)."""
    out = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "embed" not in name and name != "lm_head":
            out.append((name, module.weight))
    return out


def prune_magnitude(model, sparsity):
    if sparsity <= 0:
        return
    with torch.no_grad():
        for name, w in linear_weights(model):
            flat = w.detach().abs().flatten()
            k = int(sparsity * flat.numel())
            if k <= 0:
                continue
            thresh = torch.kthvalue(flat, k).values
            mask = w.detach().abs() > thresh
            w.mul_(mask)


def packed_bytes(model, sparsity):
    total = 0
    pruned_ids = {id(w) for _, w in linear_weights(model)} if sparsity > 0 else set()
    for name, p in model.named_parameters():
        n = p.numel()
        if id(p) in pruned_ids:
            nnz = int((p.detach() != 0).sum().item())
            total += (n + 7) // 8 + nnz * 2  # bitmask + bf16 values
        else:
            total += n * 2
    return total


def dense_bytes(model):
    return sum(p.numel() * 2 for p in model.parameters())


def perplexity(model, tok, text_ids, start=4000, length=4096, chunk=512):
    """Explicit shifted cross-entropy over the segment (no HF label shifting:
    passing pre-shifted labels to HF would double-shift and score token t+2)."""
    import torch.nn.functional as F
    ids = text_ids[start:start + length]
    nll, ntok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - chunk, chunk):
            seg = ids[i:i + chunk + 1].unsqueeze(0)
            logits = model(input_ids=seg).logits
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                seg[:, 1:].reshape(-1))
            nll += loss.item() * chunk
            ntok += chunk
    return math.exp(nll / ntok)


def run_probes(model, tok):
    correct = 0
    samples = []
    for q, expected in PROBES:
        msgs = [{"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = expected.lower() in text.lower().replace(",", "")
        correct += ok
        if len(samples) < 4:
            samples.append({"q": q, "expected": expected, "got": text.strip()[:120], "ok": bool(ok)})
    return correct, samples


def open_sample(model, tok):
    msgs = [{"role": "user", "content": OPEN_PROMPT}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    only = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else LEVELS
    with open(os.path.join(HERE, "eval_text.txt"), encoding="utf-8") as f:
        eval_text = f.read()
    results = []
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            results = json.load(f)
    done = {r["sparsity"] for r in results}
    base_ppl = next((r["perplexity"] for r in results if r["sparsity"] == 0.0), None)

    for sparsity in only:
        if sparsity in done:
            log(f"skip {sparsity} (already done)")
            continue
        t0 = time.time()
        tok, model = load_model()
        text_ids = tok(eval_text, return_tensors="pt")["input_ids"][0]
        prune_magnitude(model, sparsity)
        pb = packed_bytes(model, sparsity)
        db = dense_bytes(model)
        ppl = perplexity(model, tok, text_ids)
        if sparsity == 0.0:
            base_ppl = ppl
        correct, samples = run_probes(model, tok)
        sample_text = open_sample(model, tok)
        row = {
            "sparsity": sparsity,
            "packed_bytes": pb,
            "dense_bytes": db,
            "packed_ratio_vs_dense": round(pb / db, 4),
            "perplexity": round(ppl, 3),
            "ppl_change_pct_vs_baseline": (round(100 * (ppl / base_ppl - 1), 2) if base_ppl else None),
            "probes_correct": correct,
            "probes_total": len(PROBES),
            "probe_samples": samples,
            "open_sample": sample_text[:400],
            "seconds": round(time.time() - t0, 1),
        }
        results.append(row)
        with open(RESULTS, "w") as f:
            json.dump(results, f, indent=2)
        log(f"DONE sparsity={sparsity} packed={pb/1e9:.3f}GB ratio={pb/db:.3f} "
            f"ppl={ppl:.2f} probes={correct}/{len(PROBES)} in {row['seconds']}s")
        del model
    log("ALL DONE")


if __name__ == "__main__":
    main()
