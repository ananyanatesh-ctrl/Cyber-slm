"""Step 4: build instruction data (NER, classification, summarization) from the corpus.
NER labels use weak supervision (regex IOCs + ATT&CK name gazetteer). Severity labels come from CVSS,
tactic labels from ATT&CK. Summaries default to extractive lead sentences -- replace with real/LLM-written ones if you can."""
import collections, json, os, random, re
from config import *
from common import load_corpus, is_heldout
from ioc import extract_iocs

random.seed(0)
gaz = json.load(open(f"{RAW_DIR}/gazetteer.json"))
STOP = {"Ping", "Empire", "Dust", "Rover", "Net", "Mis"}
name2type = {}
for ty, lst in gaz.items():
    for n in lst:
        if len(n) >= 4 and n not in STOP:
            name2type.setdefault(n, ty)
rx = re.compile(r"(?<![\w])(" + "|".join(re.escape(n) for n in sorted(name2type, key=len, reverse=True)) + r")(?![\w])")


def ner_labels(text):
    sp = [(e["start"], e["end"], e["text"], e["type"]) for e in extract_iocs(text)]
    sp += [(m.start(), m.end(), m.group(1), name2type[m.group(1)]) for m in rx.finditer(text)]
    sp.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, last, seen = [], -1, set()
    for s, e, t, ty in sp:
        if s < last:
            continue
        last = e
        if (t, ty) not in seen:
            seen.add((t, ty)); out.append({"text": t, "type": ty})
    return out


CAP = {"train": {"ner": 4000, "cls_sev": 2500, "cls_tac": 2500, "sum": 1500}, "test": {k: 150 for k in ("ner", "cls_sev", "cls_tac", "sum")}}
rows, cnt = {"train": [], "test": []}, collections.Counter()


def add(split, task, prompt, resp):
    if cnt[(split, task)] < CAP[split][task]:
        cnt[(split, task)] += 1
        rows[split].append({"task": task, "prompt": prompt, "response": resp})


recs = load_corpus(); random.shuffle(recs)
for r in recs:
    split = "test" if is_heldout(r["text"]) else "train"
    text = r["text"][:1500]
    ents = ner_labels(text)
    if ents:
        add(split, "ner", build_prompt("ner", text), json.dumps({"entities": ents}))
    if r["kind"] == "cve" and r["meta"].get("severity") in SEVERITIES:
        add(split, "cls_sev", build_prompt("classify", text, SEVERITIES), json.dumps({"labels": [r["meta"]["severity"]]}))
    if r["kind"] == "technique":
        tac = [t for t in r["meta"]["tactics"] if t in TACTICS]
        if tac:
            add(split, "cls_tac", build_prompt("classify", text, TACTICS), json.dumps({"labels": tac}))
    sents = re.split(r"(?<=[.!?])\s+", r["text"])
    if len(r["text"]) >= 600 and len(sents) >= 5:
        add(split, "sum", build_prompt("sum", text), " ".join(sents[:2]))

os.makedirs(INSTR_DIR, exist_ok=True)
for split in rows:
    random.shuffle(rows[split])
    with open(f"{INSTR_DIR}/{split}.jsonl", "w") as f:
        for x in rows[split]:
            f.write(json.dumps(x) + "\n")
print({f"{s}/{t}": c for (s, t), c in sorted(cnt.items())})
