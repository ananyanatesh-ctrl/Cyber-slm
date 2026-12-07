"""v3 features: threat brief, kill-chain coverage, lookup links, actor/tool profiles (all knowledge-base grounded)."""
import json, os, urllib.parse
from collections import Counter, defaultdict
from config import RAW_DIR, TACTICS
from exports import defang


def brief_md(ents, techs, cve_rows, summary):
    names = lambda ty: sorted({e["text"] for e in ents if e["type"] == ty})
    L = ["### Threat brief", f"**Summary:** {summary or 'n/a (language model off)'}"]
    for label, ty in (("Threat actors", "THREAT_ACTOR"), ("Malware", "MALWARE"), ("Tools", "TOOL")):
        if names(ty):
            L.append(f"**{label}:** " + ", ".join(names(ty)))
    if techs:
        L.append("**ATT&CK techniques:** " + "; ".join(f'{t["id"]} {t["name"]}' for t in techs[:10]))
    if cve_rows:
        L.append("**Vulnerabilities:** " + "; ".join(f"{r[0]} (CISA KEV: {r[1]}, severity: {r[2]})" for r in cve_rows))
    ioc = [f'`{defang(e["text"], e["type"])}`' for e in ents if e["type"] in ("IP", "URL", "DOMAIN", "HASH")]
    if ioc:
        L.append("**Indicators (defanged):** " + ", ".join(ioc[:15]))
    return "\n\n".join(L)


def tactic_coverage(techs):
    seen = defaultdict(set)
    for t in techs:
        for x in t["tactics"]:
            seen[x].add(t["id"])
    n = sum(1 for x in TACTICS if seen.get(x))
    L = ["### ATT&CK kill-chain coverage", f"{n} of {len(TACTICS)} tactics observed.", "",
         "| Tactic | Observed | Techniques |", "|---|---|---|"]
    for x in TACTICS:
        ids = sorted(seen.get(x, []))
        L.append(f"| {x} | {'YES' if ids else '-'} | {', '.join(ids)} |")
    return "\n".join(L)


def lookup_links(ents, techs):
    q = lambda s: urllib.parse.quote(s, safe="")
    L = ["### Lookup links", "*These open third-party sites. Never browse to a malicious indicator directly.*", ""]
    for e in ents:
        t, ty = e["text"], e["type"]
        url = {"IP": f"https://www.virustotal.com/gui/ip-address/{q(t)}", "HASH": f"https://www.virustotal.com/gui/file/{q(t)}",
               "DOMAIN": f"https://www.virustotal.com/gui/domain/{q(t)}", "URL": f"https://www.virustotal.com/gui/search/{q(t)}",
               "CVE": f"https://nvd.nist.gov/vuln/detail/{q(t)}"}.get(ty)
        if url:
            L.append(f"- [{defang(t, ty)}]({url}) ({ty})")
    for t in techs[:12]:
        L.append(f"- [{t['id']} {t['name']}](https://attack.mitre.org/techniques/{t['id'].replace('.', '/')}/)")
    return "\n".join(L) if len(L) > 3 else ""


class Profiles:
    """Actor / malware / tool profiles built from the ATT&CK 'uses' relationships cached by v2_build_data.py."""
    TYPES = {"intrusion-set": "Threat actor", "malware": "Malware", "tool": "Tool", "campaign": "Campaign"}

    def __init__(self, kb):
        self.kb, p = kb, f"{RAW_DIR}/attack_rel.jsonl"
        self.rels = [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
        names = {r["src"]["name"] for r in self.rels} | {r["tgt"]["name"] for r in self.rels if r["tgt"]["type"] != "attack-pattern"}
        self.names = sorted(names)

    def profile(self, query):
        if not self.rels:
            return "Relationship data not found. Run `python v2_build_data.py` once (needs internet)."
        q = (query or "").strip().lower()
        if not q:
            return "Type an actor, malware or tool name, for example APT29 or Mimikatz."
        exact = [n for n in self.names if n.lower() == q]
        if not exact:
            sug = [n for n in self.names if q in n.lower()][:8]
            return "No exact match." + (" Did you mean: " + ", ".join(sug) + "?" if sug else "")
        name = exact[0]
        used = [r for r in self.rels if r["src"]["name"] == name]
        by = [r for r in self.rels if r["tgt"]["name"] == name and r["tgt"]["type"] != "attack-pattern"]
        kind = self.TYPES.get((used or by)[0]["src" if used else "tgt"]["type"], "Entity")
        L = [f"## {name}", f"**Type:** {kind}", ""]
        ids = Counter(r["tgt"]["id"] for r in used if r["tgt"]["type"] == "attack-pattern" and r["tgt"]["id"])
        if ids:
            L += [f"**ATT&CK techniques used ({len(ids)}):**", "", "| ID | Technique | Tactics |", "|---|---|---|"]
            for tid in sorted(ids)[:40]:
                t = self.kb.by_id.get(tid)
                L.append(f"| {tid} | {t['name'] if t else ''} | {', '.join(t['tactics']) if t else ''} |")
            L.append("")
        soft = sorted({r["tgt"]["name"] for r in used if r["tgt"]["type"] in ("malware", "tool")})
        if soft:
            L.append("**Malware and tools used:** " + ", ".join(soft[:30]) + "\n")
        users = sorted({r["src"]["name"] for r in by})
        if users:
            L.append("**Used by:** " + ", ".join(users[:30]) + "\n")
        ex = [r["text"][:240] for r in (used or by)[:3]]
        if ex:
            L.append("**Sample ATT&CK evidence:**\n\n" + "\n\n".join(f"> {x}" for x in ex))
        return "\n".join(L)
