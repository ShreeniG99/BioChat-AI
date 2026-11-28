"""
PubMedQA evaluation: base BioGPT vs LoRA-fine-tuned BioGPT, with and without context.

What it measures
----------------
PubMedQA (pqa_labeled) gives a biomedical question, the abstract it came from, and a
yes / no / maybe label. For every question we score the three options by the model's
log-likelihood after the prompt and pick the most likely one, then report accuracy and
macro-F1 for four configurations:

    base BioGPT,  no context      (closed-book)
    base BioGPT,  with context    (abstract given, i.e. retrieval that found the right paper)
    LoRA BioGPT,  no context
    LoRA BioGPT,  with context

Held-out split
--------------
services/quick_finetune.py trained on rows 0-49 of pqa_labeled. This script never uses
those rows: by default it evaluates rows 50-249 (200 questions). Change with --start/--n.

Honest reading of the numbers
-----------------------------
* "with context" uses the gold PubMed abstract, so it is an upper bound for retrieval,
  not a measurement of the FAISS + BM25 retriever itself.
* The majority-class baseline (always "yes") is reported too. A model that does not beat
  it has learned nothing useful for this task.
* 95% confidence intervals come from bootstrap resampling. If two intervals overlap a
  lot, do not claim one configuration beats the other.

Usage (from the repo root)
--------------------------
    pip install torch transformers peft datasets sacremoses
    python Backend/evaluation/pubmedqa_eval.py                # 200 questions, all 4 configs
    python Backend/evaluation/pubmedqa_eval.py --n 20         # quick smoke test

Outputs: Backend/evaluation/results/pubmedqa_results.json and pubmedqa_results.md
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = ["yes", "no", "maybe"]
TRAIN_ROWS = 50  # rows 0-49 were used by services/quick_finetune.py
HERE = Path(__file__).resolve().parent
DEFAULT_ADAPTER = HERE.parent / "services" / "finetuned_biogpt_lora"


def build_prompt(question: str, context: str | None) -> str:
    # Same "Question / Context / Answer" layout the LoRA adapter was trained on.
    if context:
        return f"Question: {question}\nContext: {context}\nAnswer (yes, no, or maybe):"
    return f"Question: {question}\nAnswer (yes, no, or maybe):"


@torch.no_grad()
def option_logprob(model, tok, prompt: str, option: str, max_ctx_tokens: int) -> float:
    """Sum of log-probs of the option tokens, conditioned on the prompt."""
    prompt_ids = tok(prompt, add_special_tokens=True)["input_ids"]
    option_ids = tok(" " + option, add_special_tokens=False)["input_ids"]
    # Truncate the prompt from the left (keeps the question tail + answer cue).
    budget = max_ctx_tokens - len(option_ids)
    if len(prompt_ids) > budget:
        prompt_ids = prompt_ids[:1] + prompt_ids[-(budget - 1):]
    ids = torch.tensor([prompt_ids + option_ids])
    logits = model(ids).logits[0, :-1]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    targets = ids[0, 1:]
    start = len(prompt_ids) - 1
    return sum(logprobs[start + i, targets[start + i]].item() for i in range(len(option_ids)))


def predict(model, tok, question, context, max_ctx_tokens):
    scores = {lab: option_logprob(model, tok, build_prompt(question, context), lab, max_ctx_tokens)
              for lab in LABELS}
    return max(scores, key=scores.get)


def macro_f1(golds, preds):
    f1s = []
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(golds, preds))
        fp = sum(g != lab and p == lab for g, p in zip(golds, preds))
        fn = sum(g == lab and p != lab for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def accuracy(golds, preds):
    return sum(g == p for g, p in zip(golds, preds)) / len(golds)


def bootstrap_ci(golds, preds, metric, n_boot=1000, seed=0):
    rng = random.Random(seed)
    n = len(golds)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(metric([golds[i] for i in idx], [preds[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]


def load_models(adapter_path: Path):
    tok = AutoTokenizer.from_pretrained("microsoft/biogpt")
    base = AutoModelForCausalLM.from_pretrained("microsoft/biogpt", torch_dtype=torch.float32).eval()
    lora = None
    if adapter_path.exists():
        from peft import PeftModel
        lora_base = AutoModelForCausalLM.from_pretrained("microsoft/biogpt", torch_dtype=torch.float32)
        lora = PeftModel.from_pretrained(lora_base, str(adapter_path)).eval()
    else:
        print(f"[warn] adapter not found at {adapter_path}; skipping LoRA configs")
    return tok, base, lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=TRAIN_ROWS, help="first row (>= 50 to stay held out)")
    ap.add_argument("--n", type=int, default=200, help="number of questions")
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--max-ctx-tokens", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    if args.start < TRAIN_ROWS:
        raise SystemExit(f"--start must be >= {TRAIN_ROWS}; rows 0-{TRAIN_ROWS - 1} were used for training")

    torch.set_grad_enabled(False)
    ds = load_dataset("pubmed_qa", "pqa_labeled", split="train")
    rows = ds.select(range(args.start, min(args.start + args.n, len(ds))))
    golds = [r["final_decision"] for r in rows]
    print(f"Evaluating {len(rows)} held-out PubMedQA questions (rows {args.start}-{args.start + len(rows) - 1})")
    print("Label distribution:", dict(Counter(golds)))

    tok, base, lora = load_models(args.adapter)
    configs = [("BioGPT base", base, False), ("BioGPT base + context", base, True)]
    if lora is not None:
        configs += [("BioGPT LoRA", lora, False), ("BioGPT LoRA + context", lora, True)]

    majority = Counter(golds).most_common(1)[0][0]
    results = {"n": len(rows), "rows": [args.start, args.start + len(rows) - 1],
               "label_distribution": dict(Counter(golds)),
               "majority_baseline": {"label": majority,
                                     "accuracy": accuracy(golds, [majority] * len(golds)),
                                     "macro_f1": macro_f1(golds, [majority] * len(golds))},
               "configs": {}}

    for name, model, use_ctx in configs:
        t0 = time.time()
        preds = []
        for i, r in enumerate(rows, 1):
            ctx = " ".join(r["context"]["contexts"]) if use_ctx else None
            preds.append(predict(model, tok, r["question"], ctx, args.max_ctx_tokens))
            if i % 25 == 0:
                print(f"  {name}: {i}/{len(rows)}")
        acc, f1 = accuracy(golds, preds), macro_f1(golds, preds)
        results["configs"][name] = {
            "accuracy": acc, "accuracy_95ci": bootstrap_ci(golds, preds, accuracy),
            "macro_f1": f1, "macro_f1_95ci": bootstrap_ci(golds, preds, macro_f1),
            "pred_distribution": dict(Counter(preds)), "seconds": round(time.time() - t0, 1)}
        print(f"{name}: accuracy {acc:.3f}, macro-F1 {f1:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pubmedqa_results.json").write_text(json.dumps(results, indent=2))
    mb = results["majority_baseline"]
    lines = [f"# PubMedQA results ({results['n']} held-out questions, rows {results['rows'][0]}-{results['rows'][1]})", "",
             "| Configuration | Accuracy (95% CI) | Macro-F1 (95% CI) |", "|---|---|---|",
             f"| Majority class (always '{mb['label']}') | {mb['accuracy']:.3f} | {mb['macro_f1']:.3f} |"]
    for name, m in results["configs"].items():
        a_lo, a_hi = m["accuracy_95ci"]; f_lo, f_hi = m["macro_f1_95ci"]
        lines.append(f"| {name} | {m['accuracy']:.3f} ({a_lo:.3f}-{a_hi:.3f}) | {m['macro_f1']:.3f} ({f_lo:.3f}-{f_hi:.3f}) |")
    lines += ["", "'+ context' gives the model the gold PubMed abstract (upper bound for retrieval)."]
    (args.out / "pubmedqa_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
