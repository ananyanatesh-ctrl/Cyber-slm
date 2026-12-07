"""High-precision regex extraction of indicators. Used for weak labels AND as a safety net in the app."""
import re

PATTERNS = {
    "CVE": r"\bCVE-\d{4}-\d{4,7}\b",
    "ATTACK_ID": r"\b(?:T|S|G)\d{4}(?:\.\d{3})?\b",
    "HASH": r"\b(?:[a-fA-F0-9]{64}|[a-fA-F0-9]{40}|[a-fA-F0-9]{32})\b",
    "URL": r"https?://[^\s\"'<>)\]]+",
    "IP": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}


def extract_iocs(text):
    out = []
    for typ, pat in PATTERNS.items():
        for m in re.finditer(pat, text):
            s, e, t = m.start(), m.end(), m.group(0)
            if typ == "URL":
                t = t.rstrip(".,;:")
                e = s + len(t)
            if typ == "IP" and any(int(x) > 255 for x in t.split(".")):
                continue
            out.append({"text": t, "type": typ, "start": s, "end": e})
    return out
