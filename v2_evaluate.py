"""Tier C: stronger evaluation. Actor-held-out test, baselines, gold set, tokenizer/CPT ablation.
Env: MODELS=base,v1,v2  N_EVAL=40  ABLATION=1  GOLD_MODEL=v2"""
import collections, gc, json, os, re
try:
    import torch
except ImportError:
    torch = None
from config import *
from common import load_corpus, is_heldout, load_model, generate, parse_json, bits_per_char
from kb import KB
from pipeline import extract_entities, map_techniques

N = int(os.environ.get("N_EVAL", 40))
MODELS = os.environ.get("MODELS", "base,v1,v2").split(",")
PATHS = {"base": BASE_MODEL, "v1": FINAL_DIR, "v2": V2_DIR}
MAXNEW = {"ner": 200, "tech_map": 80, "brief": 220, "qa": 100, "cls_sev": 60}
read = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
ids = lambda s: set(re.findall(r"T\d{4}(?:\.\d{3})?", s))
inp = lambda prompt: prompt.split("### Input:\n", 1)[1].rsplit("\n\n### Response:", 1)[0]
avg = lambda xs: round(sum(xs) / max(len(xs), 1), 4)


def f1(P, G):
    tp = len(P & G)
    if not P and not G:
        return 1.0
    p, r = tp / len(P) if P else 0, tp / len(G) if G else 0
    return 2 * p * r / (p + r) if p + r else 0.0


def tokf1(p, g):
    a, b = re.findall(r"\w+", p.lower()), re.findall(r"\w+", g.lower())
    if not a or not b:
        return float(a == b)
    c = sum((collections.Counter(a) & collections.Counter(b)).values())
    pr, rc = c / len(a), c / len(b)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


lst = lambda j, k: j.get(k, []) if isinstance(j.get(k, []), list) else []


def bset(d):
    s = set()
    for k in ("actors", "malware_tools", "techniques"):
        s |= {(k, str(x).lower()) for x in lst(d, k)}
    return s


def score(task, out, row):
    if task == "qa":
        o = out.split("###")[0].strip()
        return tokf1(o, row["response"]), bool(o)
    j = parse_json(out)
    valid = isinstance(j, dict)
    j = j if valid else {}
    g = json.loads(row["response"])
    if task == "ner":
        P = {(str(e.get("text", "")).lower(), e.get("type")) for e in lst(j, "entities") if isinstance(e, dict)}
        G = {(e["text"].lower(), e["type"]) for e in g["entities"]}
    elif task == "tech_map":
        P, G = ids(str(lst(j, "techniques"))), set(g["techniques"])
    elif task == "brief":
        P, G = bset(j), bset(g)
    else:
        P, G = {x for x in lst(j, "labels") if isinstance(x, str)}, set(g["labels"])
    return f1(P, G), valid


v2 = collections.defaultdict(list)
for r in read(f"{V2_INSTR_DIR}/test.jsonl"):
    v2[r["task"]].append(r)
data = {t: v2[t][:N] for t in ("ner", "tech_map", "brief", "qa") if v2.get(t)}
sev = [r for r in read(f"{INSTR_DIR}/test.jsonl") if r["task"] == "cls_sev"][:N]
if sev:
    data["cls_sev"] = sev
kb = KB()


def free(model):
    del model
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def gold_eval(model, tok, use_model_techs):
    gold = read("data/gold.jsonl")
    if not gold:
        return None
    S, T = collections.defaultdict(list), collections.defaultdict(list)
    clean = lambda ents: {(e["text"].lower(), e["type"]) for e in ents if e["type"] in ENTITY_TYPES}
    for g in gold:
        G = {(e["text"].lower(), e["type"]) for e in g["entities"]}
        S["regex+KB (no model)"].append(f1(clean(extract_entities(g["text"])[1]), G))
        S["hybrid (regex+KB+model)"].append(f1(clean(extract_entities(g["text"], model, tok)[1]), G))
        j = parse_json(generate(model, tok, build_prompt("ner", g["text"]), 200)) or {}
        S["model alone"].append(f1({(str(e.get("text", "")).lower(), e.get("type")) for e in lst(j, "entities") if isinstance(e, dict)}, G))
        if "techniques" in g:
            Gt = set(g["techniques"])
            T["technique retrieval"].append(f1({t["id"] for t in map_techniques(g["text"], kb, 0.2)}, Gt))
            if use_model_techs:
                T["retrieval+model"].append(f1({t["id"] for t in map_techniques(g["text"], kb, 0.2, model, tok)}, Gt))
    return {"entities_F1": {k: avg(v) for k, v in S.items()}, "techniques_F1": {k: avg(v) for k, v in T.items()}, "n": len(gold)}


report = {"systems": {}, "baselines": {}, "gold": None, "ablation_bits_per_char": {}}
gold_name = os.environ.get("GOLD_MODEL", "v2" if os.path.isdir(V2_DIR) else "v1")
for name in MODELS:
    path = PATHS[name]
    if name != "base" and not os.path.isdir(path):
        print(f"[skip] {name}: {path} not found"); continue
    tok, model = load_model(path)
    res = {}
    for task, rows in data.items():
        sc, valid = [], 0
        for r in rows:
            s, v = score(task, generate(model, tok, r["prompt"], MAXNEW[task]), r)
            sc.append(s); valid += v
        res[task] = {"score": avg(sc), "valid": round(valid / max(len(rows), 1), 3), "n": len(rows)}
    report["systems"][name] = res
    if name == gold_name:
        report["gold"] = gold_eval(model, tok, name == "v2")
    free(model)

if "tech_map" in data:
    for k in (1, 3):
        report["baselines"][f"retrieval_top{k}_tech_map"] = avg([f1({m["id"] for m in kb.search(inp(r["prompt"]), k=k, min_score=0.0)}, set(json.loads(r["response"])["techniques"])) for r in data["tech_map"]])
if "cls_sev" in data:
    c = collections.Counter(json.loads(r["response"])["labels"][0] for r in read(f"{INSTR_DIR}/train.jsonl") if r["task"] == "cls_sev")
    if c:
        maj = c.most_common(1)[0][0]
        report["baselines"]["majority_severity"] = avg([f1({maj}, set(json.loads(r["response"])["labels"])) for r in data["cls_sev"]])
        report["baselines"]["majority_label"] = maj

if os.environ.get("ABLATION", "1") == "1":
    held = [r["text"] for r in load_corpus() if is_heldout(r["text"])][:150]
    for name, p in (("base", BASE_MODEL), ("base + tokenizer (untrained)", EXT_DIR), ("+ continued pre-training", CPT_DIR)):
        if name != "base" and not os.path.isdir(p):
            continue
        tok, model = load_model(p)
        report["ablation_bits_per_char"][name] = round(bits_per_char(model, tok, held), 4)
        free(model)

os.makedirs("results", exist_ok=True)
json.dump(report, open("results/v2_eval_report.json", "w"), indent=2)
print("\n=== Task scores (F1; QA = token F1) | valid-output rate ===")
for name, res in report["systems"].items():
    print(name, {t: f'{v["score"]} ({int(v["valid"]*100)}%, n={v["n"]})' for t, v in res.items()})
print("\n=== Baselines ===", report["baselines"])
print("\n=== Gold set ===", report["gold"])
print("\n=== Ablation (bits/char, lower is better) ===", report["ablation_bits_per_char"])
print("\nNote: ner/tech_map/brief test labels are structural or weak; the gold set is the human-checked measure.")
