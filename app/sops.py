"""Keyword search over the SOP files (BM25). Four short files do not justify an embedding model."""
import math
import re
from collections import Counter
from pathlib import Path

STOP = set("the a an of to in on at is are was were be do does did our we i it this that what which who say "
           "says should about for and or if with any how when sop sops procedure policy rule there "
           "need go ahead us me you building buildings".split())
SYNONYMS = {"cooling": "chilled", "chw": "chilled", "chiller": "chilled", "pm2": "pm25", "dust": "pm25",
            "filters": "ahu", "overnight": "after", "night": "after", "electricity": "energy",
            "power": "energy", "kwh": "energy", "leaking": "leak", "plumbing": "leak", "pollution": "air"}


def _tokens(text: str) -> list[str]:
    text = re.sub(r"pm\s?2\.5", "pm25", text.lower())
    words = re.findall(r"[a-z0-9]+", text)
    return [SYNONYMS.get(w, w) for w in words if w not in STOP and len(w) > 1]


class SopIndex:
    def __init__(self, sop_dir: Path) -> None:
        self.docs = {}
        for path in sorted(sop_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            title = text.splitlines()[0].lstrip("# ").strip()
            sop_id = re.match(r"SOP-\w+", title)[0]
            # The title is repeated so that a topic match outranks a passing mention.
            self.docs[sop_id] = {"id": sop_id, "title": title, "text": text,
                                 "tf": Counter(_tokens(text) + _tokens(title) * 3)}
        self.avg_len = sum(sum(d["tf"].values()) for d in self.docs.values()) / len(self.docs)

    @property
    def titles(self) -> str:
        return "; ".join(d["title"] for d in self.docs.values())

    def search(self, query: str) -> dict | None:
        exact = re.search(r"SOP-?(\w\d+)", query, re.I)
        if exact and f"SOP-{exact[1].upper()}" in self.docs:
            return self.docs[f"SOP-{exact[1].upper()}"]
        scored = [(self._score(d, set(_tokens(query))), d["id"]) for d in self.docs.values()]
        best, sop_id = max(scored)
        return self.docs[sop_id] if best > 0 else None

    def _score(self, doc: dict, terms: set[str]) -> float:
        k1, b, n, length = 1.5, 0.75, len(self.docs), sum(doc["tf"].values())
        score = 0.0
        for term in terms:
            tf = doc["tf"][term]
            df = sum(term in d["tf"] for d in self.docs.values())
            if tf and df < n:  # a word in every SOP cannot tell them apart
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / self.avg_len))
        return score
