"""Shared analysis logic used by the single-report tab and the batch tab."""
import csv, os, re
import requests
from config import build_prompt
from common import generate
from exports import defang
from features import brief_md, lookup_links, tactic_coverage
from pipeline import extract_entities, map_techniques


def get_text(text, url, file, max_chars=6000):
    if file:
        if file.lower().endswith(".pdf"):
            from pypdf import PdfReader
            text = "\n".join((p.extract_text() or "") for p in PdfReader(file).pages)
        else:
            text = open(file, encoding="utf-8", errors="ignore").read()
    elif url and url.strip():
        r = requests.get(url.strip(), timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        t = re.sub(r"(?is)<(script|style).*?</\1>", " ", r.text)
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))
    return (text or "").strip()[:max_chars]


def run_analysis(text, kb, model, tok, is_v2, min_score=0.2, use_model=True):
    use_model = bool(use_model and model is not None)
    m, t = (model, tok) if use_model else (None, None)
    rows, ents = extract_entities(text, m, t)
    spans = []
    for r in rows:
        if r[3] == "found in text":
            spans += [(x.start(), x.end(), r[1]) for x in re.finditer(re.escape(r[0]), text)]
    ent_tbl = []
    for r in rows:
        d = defang(r[0], r[1])
        ent_tbl.append(r + [d if d != r[0] else ""])
    techs = map_techniques(text, kb, min_score, m if is_v2 else None, t)
    cve_rows = []
    for e in ents:
        if e["type"] == "CVE":
            c = kb.lookup_cve(e["text"])
            cve_rows.append([e["text"], "YES" if c and c["kev"] else ("no" if c else "not in local KB"),
                             (c or {}).get("severity") or "unknown", ((c or {}).get("text") or "")[:150]])
    summary = generate(model, tok, build_prompt("sum", text[:1500]), 120).split("###")[0].strip() if use_model else ""
    return {"text": text, "rows": rows, "ents": ents, "spans": spans, "ent_tbl": ent_tbl, "techs": techs,
            "cve_rows": cve_rows, "summary": summary, "brief": brief_md(ents, techs, cve_rows, summary),
            "coverage": tactic_coverage(techs), "links": lookup_links(ents, techs)}


def batch_analyze(paths, kb, model, tok, is_v2, min_score, use_model, max_chars=6000):
    rows, iocs = [], {}
    for p in paths or []:
        name = os.path.basename(p)
        try:
            r = run_analysis(get_text("", "", p, max_chars), kb, model, tok, is_v2, min_score, use_model)
        except Exception as e:
            rows.append([name, f"error: {e}", "", "", "", "", ""]); continue
        names = lambda ty: ", ".join(sorted({e["text"] for e in r["ents"] if e["type"] == ty}))
        rows.append([name, len(r["ents"]), names("THREAT_ACTOR"), ", ".join(x for x in (names("MALWARE"), names("TOOL")) if x),
                     names("CVE"), ", ".join(t["id"] for t in r["techs"][:8]), len(r["text"])])
        for e in r["ents"]:
            if e["type"] in ("IP", "URL", "DOMAIN", "HASH", "CVE"):
                iocs.setdefault((e["type"], e["text"]), set()).add(name)
    os.makedirs("exports", exist_ok=True)
    out = "exports/batch_indicators.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type", "indicator", "defanged", "files"])
        for (ty, v), fs in sorted(iocs.items()):
            w.writerow([ty, v, defang(v, ty), "; ".join(sorted(fs))])
    return rows, out
