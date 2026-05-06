"""
Simple EDA implementation for text classification.

Operations follow the original EDA paper at a practical level:
- synonym replacement
- random insertion
- random swap
- random deletion

This implementation is intentionally conservative: it avoids stopwords for synonym
operations and falls back to deletion/swap when WordNet has no useful synonym.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterable, List

try:
    import nltk
    from nltk.corpus import wordnet as wn
except Exception:  # pragma: no cover
    nltk = None
    wn = None


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "can", "will", "just", "don", "should", "now", "is", "am", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "this", "that", "these", "those", "it", "its", "i", "you", "he", "she", "they", "we",
}

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _ensure_wordnet() -> None:
    if nltk is None or wn is None:
        raise RuntimeError("nltk/wordnet is not available. Install requirements.txt first.")
    try:
        _ = wn.synsets("good")
    except LookupError:
        nltk.download("wordnet")
        nltk.download("omw-1.4")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def detokenize(tokens: Iterable[str]) -> str:
    text = " ".join(tokens)
    # remove spaces before punctuation and normalize contractions/punctuation spacing enough for classifiers
    text = re.sub(r"\s+([,.!?;:%\)\]\}])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = text.replace(" n't", "n't").replace(" 's", "'s").replace(" 're", "'re").replace(" 've", "'ve")
    return re.sub(r"\s+", " ", text).strip()


def is_word(tok: str) -> bool:
    return tok.isalpha()


def get_synonyms(word: str) -> List[str]:
    _ensure_wordnet()
    lower = word.lower()
    synonyms = set()
    for syn in wn.synsets(lower):
        for lemma in syn.lemmas():
            cand = lemma.name().replace("_", " ").lower().strip()
            if cand and cand != lower and cand.isalpha() and cand not in STOPWORDS:
                synonyms.add(cand)
    return sorted(synonyms)


def _candidate_indices(tokens: List[str]) -> List[int]:
    return [i for i, t in enumerate(tokens) if is_word(t) and t.lower() not in STOPWORDS]


def synonym_replacement(tokens: List[str], rng: random.Random, n: int) -> List[str]:
    out = list(tokens)
    indices = _candidate_indices(out)
    rng.shuffle(indices)
    replaced = 0
    for idx in indices:
        syns = get_synonyms(out[idx])
        if not syns:
            continue
        out[idx] = rng.choice(syns)
        replaced += 1
        if replaced >= n:
            break
    return out


def random_insertion(tokens: List[str], rng: random.Random, n: int) -> List[str]:
    out = list(tokens)
    for _ in range(n):
        indices = _candidate_indices(out)
        rng.shuffle(indices)
        inserted = False
        for idx in indices:
            syns = get_synonyms(out[idx])
            if not syns:
                continue
            insert_at = rng.randint(0, len(out))
            out.insert(insert_at, rng.choice(syns))
            inserted = True
            break
        if not inserted:
            break
    return out


def random_swap(tokens: List[str], rng: random.Random, n: int) -> List[str]:
    out = list(tokens)
    word_indices = [i for i, t in enumerate(out) if is_word(t)]
    if len(word_indices) < 2:
        return out
    for _ in range(n):
        i, j = rng.sample(word_indices, 2)
        out[i], out[j] = out[j], out[i]
    return out


def random_deletion(tokens: List[str], rng: random.Random, p: float) -> List[str]:
    word_indices = [i for i, t in enumerate(tokens) if is_word(t)]
    if len(word_indices) <= 1:
        return list(tokens)
    out = []
    for t in tokens:
        if is_word(t) and rng.random() < p:
            continue
        out.append(t)
    # ensure at least one word survives
    if not any(is_word(t) for t in out):
        out.append(rng.choice([tokens[i] for i in word_indices]))
    return out


@dataclass(frozen=True)
class EDAConfig:
    alpha_sr: float = 0.10
    alpha_ri: float = 0.10
    alpha_rs: float = 0.10
    p_rd: float = 0.10
    num_aug: int = 1


def augment_one(text: str, rng: random.Random, config: EDAConfig) -> str:
    tokens = tokenize(text)
    words = [t for t in tokens if is_word(t)]
    if len(words) < 2:
        return text

    op = rng.choice(["sr", "ri", "rs", "rd"])
    n_sr = max(1, int(config.alpha_sr * len(words)))
    n_ri = max(1, int(config.alpha_ri * len(words)))
    n_rs = max(1, int(config.alpha_rs * len(words)))

    try:
        if op == "sr":
            new_tokens = synonym_replacement(tokens, rng, n_sr)
        elif op == "ri":
            new_tokens = random_insertion(tokens, rng, n_ri)
        elif op == "rs":
            new_tokens = random_swap(tokens, rng, n_rs)
        else:
            new_tokens = random_deletion(tokens, rng, config.p_rd)
    except Exception:
        # Conservative fallback: do not fail the experiment because WordNet has an issue.
        new_tokens = random_swap(tokens, rng, n_rs)

    return detokenize(new_tokens)


def augment_dataset(texts: List[str], labels: List[int], seed: int, config: EDAConfig) -> tuple[List[str], List[int]]:
    """Return originals plus augmented copies."""
    rng = random.Random(seed)
    aug_texts = list(texts)
    aug_labels = list(labels)
    for text, label in zip(texts, labels):
        for _ in range(config.num_aug):
            aug_texts.append(augment_one(text, rng, config))
            aug_labels.append(label)
    return aug_texts, aug_labels
