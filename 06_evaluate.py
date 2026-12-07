"""Step 6: compare the untouched base model (zero-shot) vs the final model on held-out data."""
import collections, gc, json, os, torch
from rouge_score import rouge_scorer
from config import *
from common import *

N = int(os.environ.get("N_EVAL", 60))
by = collections.defaultdict(list)
for l in open(f"{INSTR_DIR}/test.jsonl"):
    r = json.loads(l); by[r["task"]].append(r)


def f1(P, G):
    tp = len(P & G)
    if not P and not G:
        return 1.0
    p, r = tp / len(P) if P else 0, tp / len(G) if G else 0
    return 2 * p * r / (p + r) if p + r else 0


def evaluate(path):
    tok, model = load_model(path); rs = rouge_scorer.RougeScorer(["rougeL"]); res = {}
    for task, rows in by.items():
        rows, valid, sc = rows[:N], 0, []
        for r in rows:
            out = generate(model, tok, r["prompt"], max_new_tokens=120 if task == "sum" else 200)
            if task == "sum":
                pred = out.split("###")[0].strip(); valid += bool(pred)
                sc.append(rs.score(r["response"], pred)["rougeL"].fmeasure); continue
            j = parse_json(out); valid += j is not None
            j = j if isinstance(j, dict) else {}; gold = json.loads(r["response"])
            if task == "ner":
                P = {(str(e.get("text", "")).lower(), e.get("type")) for e in j.get("entities", []) if isinstance(e, dict)}
                G = {(e["text"].lower(), e["type"]) for e in gold["entities"]}
            else:
                lab = j.get("labels", []); P = {x for x in lab if isinstance(x, str)} if isinstance(lab, list) else set()
                G = set(gold["labels"])
            sc.append(f1(P, G))
        res[task] = {"n": len(rows), "score": round(sum(sc) / max(len(sc), 1), 4), "valid_output": round(valid / max(len(rows), 1), 3)}
    del model; gc.collect(); torch.cuda.empty_cache()
    return res


held = [r["text"] for r in load_corpus() if is_heldout(r["text"])][:150]
report = {"zero_shot_base": evaluate(BASE_MODEL), "ours": evaluate(FINAL_DIR)}
for name, path in (("base", BASE_MODEL), ("cpt", CPT_DIR)):
    tok, model = load_model(path); report.setdefault("bits_per_char", {})[name] = round(bits_per_char(model, tok, held), 4)
    del model; gc.collect(); torch.cuda.empty_cache()
os.makedirs("results", exist_ok=True)
json.dump(report, open("results/eval_report.json", "w"), indent=2)
print("\n| Task | Metric | Base (zero-shot) | Ours |\n|---|---|---|---|")
for t in by:
    m = "ROUGE-L" if t == "sum" else "F1"
    print(f"| {t} | {m} | {report['zero_shot_base'][t]['score']} | {report['ours'][t]['score']} |")
    print(f"| {t} | valid output | {report['zero_shot_base'][t]['valid_output']} | {report['ours'][t]['valid_output']} |")
print("Bits/char (lower is better):", report["bits_per_char"])
