"""Hybrid analysis pipeline: regex + knowledge base + (optional) model, with verification of model output."""
import re
from config import build_prompt
from common import generate
from ioc import extract_iocs
from weaklabel import NAME2TYPE as GAZ, RX as GAZ_RX

MODEL_TYPES = ("MALWARE", "TOOL", "THREAT_ACTOR")
DOMAIN_RX = re.compile(r"(?<![\w@/.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
                       r"(?:com|net|org|io|ru|cn|info|biz|xyz|top|co|in|de|uk|gov|edu|me|cc|tk|onion)\b", re.I)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def chunks(text, size=300):
    out, cur = [], ""
    for s in sentences(text):
        if cur and len(cur) + len(s) > size:
            out.append(cur); cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return out


def salvage_entities(raw):
    pat = r'\{"text":\s*"((?:[^"\\]|\\.)*)",\s*"type":\s*"([A-Z_]+)"\}'
    return [{"text": t, "type": ty} for t, ty in re.findall(pat, raw)]


def extract_entities(text, model=None, tok=None):
    """Returns (rows, verified). rows = [text, type, source, status]; verified = accepted entities only."""
    rows, verified, index = [], [], {}

    def add(t, ty, src, status="found in text"):
        key = (t.lower(), ty)
        if key in index:
            row, v = index[key]
            if src == "model" and "model" not in row[2]:
                row[2] += "+model"
                if v:
                    v["source"] = row[2]
            return
        row = [t, ty, src, status]
        v = {"text": t, "type": ty, "source": src} if status == "found in text" else None
        rows.append(row); index[key] = (row, v)
        if v:
            verified.append(v)

    iocs = extract_iocs(text)
    for e in iocs:
        add(e["text"], e["type"], "regex")
    url_spans = [(e["start"], e["end"]) for e in iocs if e["type"] == "URL"]
    for m in DOMAIN_RX.finditer(text):
        if not any(s <= m.start() < e for s, e in url_spans):
            add(m.group(0), "DOMAIN", "regex")
    for m in GAZ_RX.finditer(text):
        add(m.group(1), GAZ[m.group(1)], "knowledge-base")
    if model is not None:
        for chunk in chunks(text):
            masked = chunk
            for ioc in extract_iocs(chunk):
                masked = masked.replace(ioc["text"], "[indicator]")
            for e in salvage_entities(generate(model, tok, build_prompt("ner", masked), 200)):
                t, ty = e["text"], e["type"]
                if ty not in MODEL_TYPES:
                    continue
                if t not in text:
                    add(t, ty, "model", "NOT in text - discarded")
                elif t in GAZ:
                    add(t, GAZ[t], "model")
                else:
                    add(t, ty, "model", "unverified (not in ATT&CK) - excluded")
    return rows, verified


def map_techniques(text, kb, min_score=0.2, model=None, tok=None):
    found = {}
    for t in kb.explicit(text):
        found[t["id"]] = dict(t, source="explicit ID", evidence="mentioned in text")
    for s in sentences(text):
        if len(s) < 40:
            continue
        for m in kb.search(s, k=2, min_score=min_score):
            cur = found.get(m["id"])
            if cur is None or (cur["source"] == "retrieval" and m["score"] > cur["score"]):
                found[m["id"]] = dict(m, source="retrieval", evidence=s[:160])
    if model is not None:
        for chunk in chunks(text, 400):
            raw = generate(model, tok, build_prompt("tech_map", chunk), 80)
            for tid in set(re.findall(r"T\d{4}(?:\.\d{3})?", raw)):
                if tid not in kb.by_id:
                    continue
                if tid in found:
                    if "model" not in found[tid]["source"]:
                        found[tid]["source"] += "+model"
                else:
                    found[tid] = dict(kb.by_id[tid], score=0.0, source="model", evidence=chunk[:160])
    return sorted(found.values(), key=lambda x: -x["score"])


def segments(text, spans):
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    segs, pos = [], 0
    for s, e, label in spans:
        if s < pos:
            continue
        if s > pos:
            segs.append((text[pos:s], None))
        segs.append((text[s:e], label)); pos = e
    if pos < len(text):
        segs.append((text[pos:], None))
    return segs
