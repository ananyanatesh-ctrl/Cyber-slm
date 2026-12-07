"""Step 1: build the raw corpus from public sources (MITRE ATT&CK, CISA KEV, NVD)."""
import json, os, re, sys, time
import requests
from config import RAW_DIR

os.makedirs(RAW_DIR, exist_ok=True)
NVD_N = int(os.environ.get("NVD_RECORDS", 6000))  # latest N CVEs; set NVD_API_KEY env var to go faster


def clean(t):
    t = re.sub(r"\(Citation:[^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"\s+", " ", t).strip()


def attack():
    url = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
    objs = requests.get(url, timeout=180).json()["objects"]
    out, gaz = [], {"MALWARE": set(), "TOOL": set(), "THREAT_ACTOR": set()}
    for o in objs:
        if o.get("revoked") or o.get("x_mitre_deprecated") or not o.get("description"):
            continue
        t, name, desc = o["type"], o.get("name", ""), clean(o["description"])
        ext = next((r.get("external_id") for r in o.get("external_references", [])
                    if r.get("source_name") == "mitre-attack"), "")
        if t == "attack-pattern":
            tac = [p["phase_name"] for p in o.get("kill_chain_phases", [])]
            out.append({"source": "attack", "kind": "technique", "text": f"{name} ({ext}): {desc}", "meta": {"tactics": tac}})
        elif t in ("malware", "tool", "intrusion-set"):
            key = {"malware": "MALWARE", "tool": "TOOL", "intrusion-set": "THREAT_ACTOR"}[t]
            for n in [name] + o.get("aliases", []):
                gaz[key].add(n)
            out.append({"source": "attack", "kind": "software" if t != "intrusion-set" else "group",
                        "text": f"{name} ({ext}): {desc}", "meta": {}})
    return out, {k: sorted(v) for k, v in gaz.items()}


def kev():
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    out = []
    for v in requests.get(url, timeout=120).json()["vulnerabilities"]:
        txt = (f"{v['cveID']} {v['vulnerabilityName']}: {v['shortDescription']} Affected product: "
               f"{v['vendorProject']} {v['product']}. Known to be exploited in the wild. Required action: {v['requiredAction']}")
        out.append({"source": "cisa-kev", "kind": "kev", "text": clean(txt), "meta": {}})
    return out


def nvd():
    url, hdr = "https://services.nvd.nist.gov/rest/json/cves/2.0", {}
    if os.environ.get("NVD_API_KEY"):
        hdr["apiKey"] = os.environ["NVD_API_KEY"]
    wait = 1 if hdr else 6
    total = requests.get(url, params={"resultsPerPage": 1}, headers=hdr, timeout=120).json()["totalResults"]
    start, out, fails = max(0, total - NVD_N), [], 0
    while start < total and fails < 5:
        r = requests.get(url, params={"resultsPerPage": 2000, "startIndex": start}, headers=hdr, timeout=180)
        if r.status_code != 200:
            fails += 1; time.sleep(15); continue
        for v in r.json()["vulnerabilities"]:
            c = v["cve"]
            d = next((x["value"] for x in c["descriptions"] if x["lang"] == "en"), "")
            if not d or d.startswith("** REJECT"):
                continue
            sev = None
            for k in ("cvssMetricV31", "cvssMetricV40", "cvssMetricV30"):
                if c.get("metrics", {}).get(k):
                    sev = c["metrics"][k][0]["cvssData"].get("baseSeverity"); break
            out.append({"source": "nvd", "kind": "cve", "text": f"{c['id']}: {clean(d)}", "meta": {"severity": sev}})
        start += 2000; time.sleep(wait)
    return out


if __name__ == "__main__":
    recs, gaz = attack(); print("ATT&CK:", len(recs))
    k = kev(); print("KEV:", len(k)); recs += k
    n = nvd(); print("NVD:", len(n)); recs += n
    with open(f"{RAW_DIR}/corpus.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(gaz, open(f"{RAW_DIR}/gazetteer.json", "w"))
    print("Total records:", len(recs), "-> add your own .txt reports to data/extra/ for a richer corpus")
