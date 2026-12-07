"""CPU-only evaluation: no language model needed."""
import json, os
from config import *
from kb import KB
from pipeline import extract_entities, map_techniques

read = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
avg = lambda xs: round(sum(xs) / max(len(xs), 1), 4)
inp = lambda prompt: prompt.split("### Input:\n", 1)[1].rsplit("\n\n### Response:", 1)[0]


def f1(P, G):
    tp = len(P & G)
    if not P and not G:
        return 1.0
    p, r = tp / len(P) if P else 0, tp / len(G) if G else 0
    return 2 * p * r / (p + r) if p + r else 0.0


kb, gold = KB(), read("data/gold.jsonl")
print(f"Gold examples: {len(gold)}")
ent = [f1({(e["text"].lower(), e["type"]) for e in extract_entities(g["text"])[1] if e["type"] in ENTITY_TYPES},
          {(e["text"].lower(), e["type"]) for e in g["entities"]}) for g in gold]
print("Gold entity F1 (regex + knowledge base):", avg(ent))
tg = [g for g in gold if "techniques" in g]
for th in (0.1, 0.2, 0.3, 0.4):
    print(f"Gold technique F1 (retrieval, threshold {th}):",
          avg([f1({t["id"] for t in map_techniques(g["text"], kb, th)}, set(g["techniques"])) for g in tg]), f"(n={len(tg)})")
test = [r for r in read(f"{V2_INSTR_DIR}/test.jsonl") if r["task"] == "tech_map"][:100]
for k in (1, 3):
    print(f"Technique mapping, unseen actors, retrieval top-{k} F1:",
          avg([f1({m["id"] for m in kb.search(inp(r["prompt"]), k=k, min_score=0.0)}, set(json.loads(r["response"])["techniques"])) for r in test]), f"(n={len(test)})")
