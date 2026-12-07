"""Gazetteer + regex weak labelling, shared by v2 data building and the app pipeline."""
import json, re
from config import RAW_DIR
from ioc import extract_iocs

_STOP = {"Ping", "Empire", "Dust", "Rover", "Net", "Mis", "Word", "Sample"}


def _load():
    gaz = json.load(open(f"{RAW_DIR}/gazetteer.json"))
    n2t = {}
    for ty, lst in gaz.items():
        for n in lst:
            if len(n) >= 4 and n not in _STOP:
                n2t.setdefault(n, ty)
    return n2t


NAME2TYPE = _load()
RX = re.compile(r"(?<![\w])(" + "|".join(re.escape(n) for n in sorted(NAME2TYPE, key=len, reverse=True)) + r")(?![\w])")


def ner_labels(text, overrides=None):
    overrides = overrides or {}
    sp = [(e["start"], e["end"], e["text"], e["type"]) for e in extract_iocs(text)]
    sp += [(m.start(), m.end(), m.group(1), NAME2TYPE[m.group(1)]) for m in RX.finditer(text)]
    sp.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, last, seen = [], -1, set()
    for s, e, t, ty in sp:
        if s < last:
            continue
        last = e
        ty = overrides.get(t, ty)
        if (t, ty) not in seen:
            seen.add((t, ty)); out.append({"text": t, "type": ty})
    return out
