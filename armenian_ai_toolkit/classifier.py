"""Tiny supervised text classifier using multinomial Naive Bayes."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from .text import tokenize


def _features(text):
    return Counter(t.casefold() for t in tokenize(text))


class TextClassifier:
    """Train from labeled Armenian text samples; works entirely offline."""

    def __init__(self):
        self.documents = Counter()
        self.words = defaultdict(Counter)
        self.vocabulary = set()

    def fit(self, examples):
        """Replace the model with a fit on (text, label) pairs."""
        documents = Counter()
        words = defaultdict(Counter)
        vocabulary = set()
        for text, label in examples:
            if not isinstance(text, str) or not isinstance(label, str) or not label.strip():
                raise ValueError("each example needs text and a nonempty label")
            features = _features(text)
            if not features:
                raise ValueError("each training example must have at least one token")
            documents[label] += 1
            words[label].update(features)
            vocabulary.update(features)
        if len(documents) < 2:
            raise ValueError("provide training examples for at least two labels")
        self.documents, self.words, self.vocabulary = documents, words, vocabulary
        return self

    @classmethod
    def from_jsonl(cls, path):
        def rows():
            with Path(path).open(encoding="utf-8-sig") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        yield item["text"], item["label"]
                    except (ValueError, TypeError, KeyError) as error:
                        raise ValueError(f"invalid classifier example on line {number}") from error
        return cls().fit(rows())

    def predict(self, text):
        """Return ranked relative model scores; not calibrated confidence."""
        if not self.documents:
            raise ValueError("train the classifier first")
        features = _features(text)
        known = {token: count for token, count in features.items() if token in self.vocabulary}
        if not known:
            return {"label": None, "known_tokens": 0, "scores": [],
                    "reason": "no tokens from training vocabulary"}
        totals = {label: sum(self.words[label].values()) + len(self.vocabulary)
                  for label in self.documents}
        total_docs = sum(self.documents.values())
        raw = {}
        for label, count in self.documents.items():
            raw[label] = math.log(count / total_docs) + sum(
                n * math.log((self.words[label][token] + 1) / totals[label])
                for token, n in known.items())
        peak = max(raw.values())
        weights = {label: math.exp(score - peak) for label, score in raw.items()}
        total = sum(weights.values())
        ranked = sorted(weights, key=lambda label: (-weights[label], label))
        return {"label": ranked[0], "known_tokens": sum(known.values()),
                "scores": [{"label": label, "score": round(weights[label] / total, 6)}
                           for label in ranked]}

