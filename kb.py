"""Local knowledge base built from data/raw/corpus.jsonl: ATT&CK technique retrieval + CVE/KEV lookup."""
import json, re
from config import RAW_DIR

TID = re.compile(r"^(.*?) \((T\d{4}(?:\.\d{3})?)\): (.*)$", re.S)
CVE_RX = re.compile(r"\bCVE-\d{4}-\d{4,7}\b")


class KB:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tech, self.cves = [], {}
        for line in open(f"{RAW_DIR}/corpus.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["kind"] == "technique":
                m = TID.match(r["text"])
                if m:
                    self.tech.append({"id": m.group(2), "name": m.group(1), "tactics": r["meta"].get("tactics", []), "desc": m.group(3)})
            elif r["kind"] in ("cve", "kev"):
                m = CVE_RX.search(r["text"])
                if m:
                    d = self.cves.setdefault(m.group(0), {"id": m.group(0), "kev": False, "severity": None, "text": ""})
                    if r["kind"] == "kev":
                        d["kev"] = True; d["text"] = r["text"]
                    else:
                        d["severity"] = r["meta"].get("severity"); d["text"] = d["text"] or r["text"]
        self.by_id = {t["id"]: t for t in self.tech}
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.M = self.vec.fit_transform([f'{t["name"]} {t["name"]} {t["desc"]}' for t in self.tech])
        self.passages = [(f'{t["id"]} {t["name"]}', t["desc"]) for t in self.tech] + \
                        [(c["id"], c["text"]) for c in self.cves.values() if c["kev"]]
        self.pvec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.PM = self.pvec.fit_transform([a + " " + b for a, b in self.passages])

    def search(self, text, k=3, min_score=0.2):
        sims = (self.M @ self.vec.transform([text]).T).toarray().ravel()
        low = text.lower()
        for i, t in enumerate(self.tech):  # exact technique-name mention is strong evidence
            n = t["name"].lower()
            if len(n) >= 5 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", low):
                sims[i] += 0.5
        idx = sims.argsort()[::-1][:k]
        return [dict(self.tech[i], score=float(sims[i])) for i in idx if sims[i] >= min_score]

    def explicit(self, text):
        out, seen = [], set()
        for tid in re.findall(r"\bT\d{4}(?:\.\d{3})?\b", text):
            if tid in self.by_id and tid not in seen:
                seen.add(tid); out.append(dict(self.by_id[tid], score=1.0))
        return out

    def lookup_cve(self, cve_id):
        return self.cves.get(cve_id.strip().upper())

    def retrieve(self, query, k=3):
        s = (self.PM @ self.pvec.transform([query]).T).toarray().ravel()
        for i, (label, _) in enumerate(self.passages):
            if label and label in query:
                s[i] += 1.0
        idx = s.argsort()[::-1][:k]
        return [self.passages[i] for i in idx if s[i] > 0.05]
