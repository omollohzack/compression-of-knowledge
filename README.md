# Compression of Knowledge — experiment code

Code and results for the paper:

**Odiwuor Zacharia Omollo, "Compression of Knowledge: Can a Trillion-Parameter Model Fit in a Gigabyte?"** (2026)
DOI: [10.5281/zenodo.24492922](https://doi.org/10.5281/zenodo.24492922) · ORCID: [0009-0000-5988-0039](https://orcid.org/0009-0000-5988-0039)

The paper asks whether the knowledge of a trillion-parameter model could fit in about one gigabyte — roughly a 1000× reduction — without quantization, while staying coherent. The measured answer is no: no method tested comes within two orders of magnitude of the target. This repository holds the experiments behind that answer, sized for commodity hardware.

## What was run

- **Experiment A — magnitude pruning cost curve** (`run_exp_a.py`): Qwen2.5-1.5B-Instruct pruned at increasing sparsity. The pre-registered test at 50% sparsity was **rejected**: the packed artifact reached 0.628× of baseline bytes, but perplexity rose 1972% and verifiable probes fell to 0/24.
- **Experiments B/C — student + retrieval store** (`run_exp_bc.py`, `run_exp_night.py`): a 135M-parameter student with a small BM25 retrieval store — 272 MB total system — answered 20/30 questions about facts absent from its training data, against 0/30 closed-book. It never abstained on unanswerable questions (0/10).
- **Companion measurements** (in the results files): lossless coding of the 3.09 GB weight file reaches 1.463×; Wanda (calibration-based) pruning holds 18/24 probes at 30% sparsity (+8.4% perplexity) and 14/24 at 50% (+58.7%); low-rank factorisation of the tied embedding collapses the model at every rank; quantisation controls reach 1.73× (INT8) and 2.75× (INT4, doubled perplexity).

## Files

- `run_exp_a.py`, `run_exp_bc.py`, `run_exp_night.py` — the experiment scripts
- `make_chart.py` — builds `chart.png` from the results
- `chart.png` — the pruning cost curve
- `results/` — the raw result JSON files, including the runs made on a second machine (`kali_*`)

## Reproducing

The scripts were run with Python 3.12 and PyTorch on consumer hardware (a laptop i5 and a phone-class workload split). Model weights are downloaded from Hugging Face at run time and are not stored in this repo.

## License

CC BY 4.0 — © 2026 Odiwuor Zacharia Omollo.
