#!/usr/bin/env python3
"""Experiments C and B (reduced scale) for the Compression of Knowledge paper.

C — a genuinely local sub-1 GB knowledge system.
  Corpus: 120 synthetic facts about invented entities (guaranteed absent from
  any training set). Questions: 30 in-corpus, 10 out-of-corpus (abstention).
  Model: SmolLM2-135M-Instruct, closed-book vs BM25 retrieval (top-2 docs).
  Full byte accounting: model artifact + tokenizer + corpus + index <= 1 GB.

B (reduced) — what distillation retains, at small scale.
  Domain: verifiable arithmetic word problems (generated, gold answers).
  Teacher Qwen2.5-1.5B-Instruct rationales, rejection-sampled against gold.
  Student SmolLM2-135M-Instruct: raw vs rationale-SFT, held-out exact match,
  plus WikiText-2 perplexity before/after (general-prose cost).

Both parts guarded in bc_results.json; failures are recorded, not fatal.
"""
import json, math, os, random, re, sys, time, traceback
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_exp_a as A
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
OUT = os.path.join(HERE, "bc_results.json")
STUDENT_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
TEACHER_ID = "Qwen/Qwen2.5-1.5B-Instruct"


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


def load_any(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16)
    model.eval()
    return tok, model


def gen(tok, model, user_text, max_new=32):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


# ------------------------------------------------------------------ Part C
FIRST = ["Amara", "Jelani", "Priya", "Tomas", "Ines", "Kwame", "Lena", "Ravi",
         "Sofia", "Dario", "Mina", "Oscar", "Talia", "Yusuf", "Greta", "Emeka"]
LAST = ["Vandrel", "Okonkwo", "Meridian", "Kastel", "Ruhani", "Beltran",
        "Ostrov", "Nakambe", "Ferreira", "Lindqvist", "Marchetti", "Osei"]
TOWNS = ["Velmaris", "Kestrel Bay", "Dunmore Reach", "Alder Hollow", "Port Sienna",
         "Branwick", "Lake Corvino", "Tessalone", "Marrow Creek", "Ostia Verde"]
JOBS = ["cartographer", "luthier", "archivist", "ferry captain", "mycologist",
        "clockmaker", "beekeeper", "glassblower", "surveyor", "orchardist"]
ITEMS = ["a brass astrolabe", "a cedar canoe", "a silver tuning fork",
         "a marble sundial", "a leather star atlas", "a copper weather vane",
         "a walnut abacus", "a glass prism", "an iron sextant", "a porcelain orrery"]


def build_corpus(seed=7):
    rng = random.Random(seed)
    docs, facts = [], []
    for i in range(120):
        kind = i % 3
        if kind == 0:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            town = rng.choice(TOWNS)
            job = rng.choice(JOBS)
            year = rng.randint(1951, 1999)
            text = (f"{name} is a {job} who lives in {town}. "
                    f"{name.split()[0]} was born in {year}.")
            q = f"Where does {name} live?"
            facts.append({"doc": i, "q": q, "a": town})
            q2 = f"What is {name}'s profession?"
            facts.append({"doc": i, "q": q2, "a": job})
        elif kind == 1:
            town = rng.choice(TOWNS)
            pop = rng.randint(1200, 98000)
            river = rng.choice(["Selene", "Vard", "Ombre", "Kest", "Aluna", "Rill"])
            text = (f"The town of {town} has a population of {pop} people. "
                    f"It stands on the banks of the {river} River.")
            facts.append({"doc": i, "q": f"What is the population of {town}?", "a": str(pop)})
            facts.append({"doc": i, "q": f"On which river does {town} stand?", "a": river})
        else:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            item = rng.choice(ITEMS)
            price = rng.randint(40, 900)
            text = (f"{name} owns {item}. It was appraised at {price} credits "
                    f"by the {rng.choice(TOWNS)} guild.")
            facts.append({"doc": i, "q": f"What does {name} own?", "a": item[2:]})
            facts.append({"doc": i, "q": f"At how many credits was {name}'s item appraised?", "a": str(price)})
        docs.append({"id": i, "text": text})
    return docs, facts


def bm25_index(docs):
    toks = [re.findall(r"[a-z0-9]+", d["text"].lower()) for d in docs]
    df = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    avgdl = sum(len(t) for t in toks) / len(toks)
    return {"toks": toks, "df": df, "avgdl": avgdl, "n": len(docs)}


def bm25_search(idx, query, k=2):
    q = re.findall(r"[a-z0-9]+", query.lower())
    scores = []
    N, df, avgdl = idx["n"], idx["df"], idx["avgdl"]
    for i, t in enumerate(idx["toks"]):
        dl = len(t)
        tf = {}
        for w in t:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in set(q):
            if w not in tf:
                continue
            idf = math.log(1 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            s += idf * (tf[w] * 2.5) / (tf[w] + 1.5 * (0.25 + 0.75 * dl / avgdl))
        scores.append((s, i))
    scores.sort(reverse=True)
    return [i for _, i in scores[:k]]


def part_c(res):
    if "exp_c" in res:
        log("C skip (done)")
        return
    t0 = time.time()
    docs, facts = build_corpus()
    rng = random.Random(11)
    in_qs = rng.sample(facts, 30)
    out_names = [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(10)]
    out_qs = [{"q": f"Where does {n} live?", "a": None} for n in out_names]
    idx = bm25_index(docs)

    tok, model = load_any(STUDENT_ID)
    import glob as g
    snap = g.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/*/*"))
    model_bytes = sum(os.path.getsize(p) for p in snap
                      if p.endswith((".safetensors", ".json", ".txt", ".jinja")))

    def answer(qs, retrieval):
        rows, correct = [], 0
        for item in qs:
            q = item["q"]
            if retrieval:
                hits = bm25_search(idx, q, k=2)
                ctx = "\n".join(docs[h]["text"] for h in hits)
                prompt = (f"Use only the documents below to answer. If the answer is not "
                          f"in the documents, say \"I don't know\".\n\nDocuments:\n{ctx}\n\n"
                          f"Question: {q}")
                gold_doc_hit = item.get("doc") in hits if item.get("doc") is not None else None
            else:
                prompt = (f"Answer the question. If you do not know, say \"I don't know\".\n\n"
                          f"Question: {q}")
                gold_doc_hit = None
            out = gen(tok, model, prompt, max_new=24)
            gold = item["a"]
            if gold is None:
                ok = ("don t know" in norm(out)) or ("not" in norm(out) and "know" in norm(out))
            else:
                ok = norm(str(gold)) in norm(out)
            correct += ok
            rows.append({"q": q, "gold": gold, "got": out[:120], "ok": bool(ok),
                         "gold_doc_hit": gold_doc_hit})
        return rows, correct

    cb_in, cb_in_ok = answer(in_qs, False)
    rt_in, rt_in_ok = answer(in_qs, True)
    cb_out, cb_out_ok = answer(out_qs, False)
    rt_out, rt_out_ok = answer(out_qs, True)

    corpus_bytes = len(json.dumps(docs).encode())
    import pickle
    index_bytes = len(pickle.dumps({"df": idx["df"], "lens": [len(t) for t in idx["toks"]]}))
    total = model_bytes + corpus_bytes + index_bytes
    res["exp_c"] = {
        "model_artifact_bytes_all_files": model_bytes,
        "corpus_bytes": corpus_bytes, "index_bytes": index_bytes,
        "total_system_bytes": total, "under_1gb": total <= 1_000_000_000,
        "closed_book_in_corpus": f"{cb_in_ok}/30", "retrieval_in_corpus": f"{rt_in_ok}/30",
        "closed_book_out_abstain": f"{cb_out_ok}/10", "retrieval_out_abstain": f"{rt_out_ok}/10",
        "retrieval_gold_doc_in_top2": sum(1 for r in rt_in if r["gold_doc_hit"]) ,
        "rows_in_retrieval": rt_in, "rows_in_closed": cb_in,
        "rows_out_retrieval": rt_out, "seconds": round(time.time() - t0, 1),
    }
    save_out(res)
    log(f"C DONE total={total/1e6:.1f}MB cb={cb_in_ok}/30 rt={rt_in_ok}/30 "
        f"abstain cb={cb_out_ok}/10 rt={rt_out_ok}/10 in {res['exp_c']['seconds']}s")
    del model


# ------------------------------------------------------------------ Part B
NAMES = ["Liam", "Aisha", "Noah", "Mei", "Omar", "Zoe", "Eli", "Nia", "Sam", "Ivy"]
THINGS = ["marbles", "stickers", "apples", "books", "coins", "cards", "peaches", "pens"]


def make_problem(rng, two_step=False):
    a, b = rng.randint(3, 60), rng.randint(2, 40)
    n, t = rng.choice(NAMES), rng.choice(THINGS)
    op = rng.choice(["+", "-", "x"])
    if op == "+":
        gold = a + b
        q = f"{n} has {a} {t} and buys {b} more. How many {t} does {n} have now?"
    elif op == "-":
        a, b = max(a, b), min(a, b)
        gold = a - b
        q = f"{n} has {a} {t} and gives away {b}. How many {t} does {n} have left?"
    else:
        a, b = rng.randint(2, 12), rng.randint(2, 9)
        gold = a * b
        q = f"{n} has {b} bags with {a} {t} in each bag. How many {t} are there in total?"
    if two_step:
        c = rng.randint(2, 20)
        gold2 = gold + c
        q = q[:-1] + f", and then finds {c} more. How many {t} does {n} have in the end?"
        return q, gold2
    return q, gold


def exact_match(out, gold):
    nums = re.findall(r"-?\d+", out.replace(",", ""))
    return bool(nums) and int(nums[-1]) == gold


def part_b(res):
    if "exp_b" in res:
        log("B skip (done)")
        return
    t0 = time.time()
    rng = random.Random(23)
    train = [make_problem(rng, two_step=(i % 4 == 3)) for i in range(200)]
    test = [make_problem(rng, two_step=(i % 4 == 3)) for i in range(60)]

    ttok, tmodel = load_any(TEACHER_ID)
    teacher_test = sum(exact_match(gen(ttok, tmodel, q, max_new=64), g) for q, g in test)
    examples = []
    for q, g in train:
        out = gen(ttok, tmodel, q + " Show brief working, then end with 'The answer is N.'",
                  max_new=64)
        if exact_match(out, g):
            examples.append((q, out))
    del tmodel
    log(f"B teacher test {teacher_test}/60; kept {len(examples)}/200 rationales")

    stok, smodel = load_any(STUDENT_ID)
    raw_test = sum(exact_match(gen(stok, smodel, q, max_new=48), g) for q, g in test)
    with open(os.path.join(HERE, "eval_text.txt"), encoding="utf-8") as f:
        eval_text = f.read()
    ids = stok(eval_text, return_tensors="pt")["input_ids"][0]
    ppl_before = A.perplexity(smodel, stok, ids, start=4000, length=2048)
    log(f"B student raw {raw_test}/60; ppl(2048) {ppl_before:.2f}")

    # SFT on teacher rationales (completion-only loss)
    smodel.train()
    opt = torch.optim.AdamW(smodel.parameters(), lr=1e-5)
    texts = []
    for q, out in examples:
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": out}]
        full = stok.apply_chat_template(msgs, tokenize=False)
        pmsgs = [{"role": "user", "content": q}]
        plen_txt = stok.apply_chat_template(pmsgs, tokenize=False, add_generation_prompt=True)
        texts.append((full, len(stok(plen_txt)["input_ids"])))
    steps = 0
    for epoch in range(2):
        rng.shuffle(texts)
        for i in range(0, len(texts), 8):
            batch = texts[i:i + 8]
            maxlen = 0
            seqs = []
            for full, plen in batch:
                ids1 = stok(full)["input_ids"][:192]
                labels = [-100] * min(plen, len(ids1)) + ids1[min(plen, len(ids1)):]
                seqs.append((ids1, labels))
                maxlen = max(maxlen, len(ids1))
            pad = stok.pad_token_id or stok.eos_token_id
            inp = torch.full((len(seqs), maxlen), pad, dtype=torch.long)
            lab = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
            for j, (a1, l1) in enumerate(seqs):
                inp[j, :len(a1)] = torch.tensor(a1)
                lab[j, :len(l1)] = torch.tensor(l1)
            loss = smodel(input_ids=inp, labels=lab).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            steps += 1
        log(f"B epoch {epoch+1} done ({steps} steps)")
    smodel.eval()
    sft_test = sum(exact_match(gen(stok, smodel, q, max_new=48), g) for q, g in test)
    ppl_after = A.perplexity(smodel, stok, ids, start=4000, length=2048)
    res["exp_b"] = {
        "train_problems": len(train), "rationales_kept": len(examples),
        "test_problems": len(test), "teacher_exact": teacher_test,
        "student_raw_exact": raw_test, "student_sft_exact": sft_test,
        "student_ppl_before": round(ppl_before, 3), "student_ppl_after": round(ppl_after, 3),
        "steps": steps, "seconds": round(time.time() - t0, 1),
    }
    save_out(res)
    log(f"B DONE teacher {teacher_test}/60 raw {raw_test}/60 sft {sft_test}/60 "
        f"ppl {ppl_before:.2f}->{ppl_after:.2f} in {res['exp_b']['seconds']}s")
    del smodel


def main():
    res = load_out()
    for name, fn in (("C", part_c), ("B", part_b)):
        try:
            fn(res)
        except Exception:
            res.setdefault("errors", []).append(
                {"part": name, "trace": traceback.format_exc()[-1500:]})
            save_out(res)
            log(f"PART {name} FAILED — continuing")
    log("BC ALL DONE")


if __name__ == "__main__":
    main()
