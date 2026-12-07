"""v2 data: ATT&CK 'uses' relationships give incident-style sentences with expert technique labels.
Test split holds out whole threat actors (by hash of the source name), so test actors are never seen in training."""
import collections, hashlib, json, os, random, re
import requests
from config import *
from weaklabel import ner_labels

random.seed(0)
URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
CACHE = f"{RAW_DIR}/attack_rel.jsonl"
TYPE_OF = {"intrusion-set": "THREAT_ACTOR", "malware": "MALWARE", "tool": "TOOL"}


def clean(t):
    t = re.sub(r"\(Citation:[^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"\s+", " ", t).strip()


def fetch_relationships():
    if os.path.exists(CACHE):
        return [json.loads(l) for l in open(CACHE, encoding="utf-8")]
    objs = requests.get(URL, timeout=180).json()["objects"]
    byid = {o["id"]: o for o in objs}
    ok = lambda o: bool(o) and not o.get("revoked") and not o.get("x_mitre_deprecated")
    ext = lambda o: next((r.get("external_id") for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), "")
    out = []
    for o in objs:
        if o["type"] != "relationship" or o.get("relationship_type") != "uses" or not ok(o) or not o.get("description"):
            continue
        s, t = byid.get(o["source_ref"]), byid.get(o["target_ref"])
        if not (ok(s) and ok(t)):
            continue
        if s["type"] not in ("intrusion-set", "malware", "tool", "campaign") or t["type"] not in ("attack-pattern", "malware", "tool"):
            continue
        d = clean(o["description"])
        if len(d) >= 60:
            out.append({"text": d, "src": {"name": s["name"], "type": s["type"]},
                        "tgt": {"name": t["name"], "type": t["type"], "id": ext(t)}})
    with open(CACHE, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return out


split_of = lambda key: "test" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 10 == 0 else "train"
CAPS = {"train": {"tech_map": 2200, "ner": 1800, "brief": 600, "qa": 500, "neg": 200}, "test": {k: 100 for k in ("tech_map", "ner", "brief", "qa", "neg")}}
rows, cnt = {"train": [], "test": []}, collections.Counter()


def add(split, task, prompt, resp, capkey=None):
    k = capkey or task
    if cnt[(split, k)] < CAPS[split][k]:
        cnt[(split, k)] += 1
        rows[split].append({"task": task, "prompt": prompt, "response": resp})


rels = fetch_relationships()
random.shuffle(rels)
print("relationships:", len(rels))

# 1) technique mapping (labels = ATT&CK relationship targets)
by_text = collections.defaultdict(lambda: {"ids": set(), "src": ""})
for r in rels:
    if r["tgt"]["type"] == "attack-pattern" and r["tgt"]["id"]:
        g = by_text[r["text"]]; g["ids"].add(r["tgt"]["id"]); g["src"] = r["src"]["name"]
items = list(by_text.items()); random.shuffle(items)
for text, g in items:
    add(split_of(g["src"]), "tech_map", build_prompt("tech_map", text[:700]), json.dumps({"techniques": sorted(g["ids"])}))

# 2) entities with type context from the relationship structure
for r in rels:
    text = r["text"][:700]
    ov = {r["src"]["name"]: TYPE_OF.get(r["src"]["type"])}
    if r["tgt"]["type"] in ("malware", "tool"):
        ov[r["tgt"]["name"]] = TYPE_OF[r["tgt"]["type"]]
    ents = ner_labels(text, {k: v for k, v in ov.items() if v})
    if ents:
        add(split_of(r["src"]["name"]), "ner", build_prompt("ner", text), json.dumps({"entities": ents}))

# 3) multi-sentence threat profiles per actor
by_src = collections.defaultdict(list)
for r in rels:
    if r["src"]["type"] == "intrusion-set":
        by_src[r["src"]["name"]].append(r)
for name, lst in by_src.items():
    if len(lst) < 4:
        continue
    for _ in range(2):
        sel = random.sample(lst, min(len(lst), random.randint(3, 6)))
        text, used = f"{name}: ", []
        for x in sel:
            if len(text) + len(x["text"]) > 1400:
                break
            text += x["text"] + " "; used.append(x)
        if len(used) < 2:
            continue
        resp = {"actors": [name],
                "malware_tools": sorted({x["tgt"]["name"] for x in used if x["tgt"]["type"] in ("malware", "tool") and x["tgt"]["name"] in text}),
                "techniques": sorted({x["tgt"]["id"] for x in used if x["tgt"]["type"] == "attack-pattern" and x["tgt"]["id"]})}
        add(split_of(name), "brief", build_prompt("brief", text.strip()), json.dumps(resp))

# 4) negatives for technique mapping (CVE text describes no technique)
corpus = [json.loads(l) for l in open(f"{RAW_DIR}/corpus.jsonl", encoding="utf-8")]
cves = [r for r in corpus if r["kind"] == "cve"]; random.shuffle(cves)
for r in cves[:600]:
    add(split_of(r["text"]), "tech_map", build_prompt("tech_map", r["text"][:700]), json.dumps({"techniques": []}), "neg")

# 5) grounded QA from the CISA KEV catalogue (+ unanswerable questions)
KEV = re.compile(r"^(CVE-\d{4}-\d{4,7}) .*Affected product: (.*?)\. Known to be exploited in the wild\. Required action: (.*)$", re.S)
kev = [(m.group(1), m.group(2), m.group(3), r["text"]) for r in corpus if r["kind"] == "kev" for m in [KEV.match(r["text"])] if m]
random.shuffle(kev)
for i, (cid, prod, act, ctx) in enumerate(kev):
    sp = split_of(cid)
    add(sp, "qa", build_prompt("qa", ctx[:1200], question=f"What action is required for {cid}?"), act)
    add(sp, "qa", build_prompt("qa", ctx[:1200], question=f"Which product is affected by {cid}?"), prod)
    if i % 6 == 0 and len(kev) > 1:
        other = kev[(i + 1) % len(kev)]
        add(sp, "qa", build_prompt("qa", other[3][:1200], question=f"What action is required for {cid}?"), "The context does not say.")

# 6) keep some v1 tasks so severity / summary skills are not forgotten
V1_MIX = {"cls_sev": 1200, "cls_tac": 800, "sum": 500, "ner": 400}
c1 = collections.Counter()
if os.path.exists(f"{INSTR_DIR}/train.jsonl"):
    for l in open(f"{INSTR_DIR}/train.jsonl"):
        r = json.loads(l)
        if c1[r["task"]] < V1_MIX.get(r["task"], 0):
            c1[r["task"]] += 1; rows["train"].append(r)

os.makedirs(V2_INSTR_DIR, exist_ok=True)
for sp in rows:
    random.shuffle(rows[sp])
    with open(f"{V2_INSTR_DIR}/{sp}.jsonl", "w") as f:
        for x in rows[sp]:
            f.write(json.dumps(x) + "\n")
print({f"{s}/{k}": c for (s, k), c in sorted(cnt.items())}, "| v1 mix:", dict(c1))
print("train examples:", len(rows["train"]), "| test examples:", len(rows["test"]))
