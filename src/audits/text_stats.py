"""Vocabulary, long-tail and Leave-One-Speaker-Out (LOSO) coverage statistics.

Input is a list of *utterance* dicts::

    {"spk_anon": "SPK_042", "block": "B3", "prompt_id": "CW50", "word": "crayon",
     "kind": "common_word"}

Everything here is pure Python over text: no audio is read.
"""

from __future__ import annotations

from collections import Counter, defaultdict

FREQ_BUCKETS = (
    ("freq_1", 1, 1),
    ("freq_2", 2, 2),
    ("freq_3_9", 3, 9),
    ("freq_10_99", 10, 99),
    ("freq_100_plus", 100, None),
)


def _bucket(count: int) -> str:
    for name, lo, hi in FREQ_BUCKETS:
        if count >= lo and (hi is None or count <= hi):
            return name
    return "freq_1"


def analyse_text(utterances) -> dict:
    word_counts: Counter = Counter()
    kind_counts: Counter = Counter()
    spk_words: dict[str, set] = defaultdict(set)
    spk_tokens: Counter = Counter()
    word_speakers: dict[str, set] = defaultdict(set)
    prompt_ids = set()

    for u in utterances:
        word = (u.get("word") or "").strip().lower()
        spk = u.get("spk") or u.get("spk_anon") or "UNKNOWN"
        prompt_ids.add(u["prompt_id"])
        kind_counts[u.get("kind") or "other"] += 1
        spk_tokens[spk] += 1
        if not word:
            continue
        word_counts[word] += 1
        spk_words[spk].add(word)
        word_speakers[word].add(spk)

    total_tokens = sum(word_counts.values())
    distinct_words = len(word_counts)

    buckets = {name: 0 for name, _, _ in FREQ_BUCKETS}
    for w, c in word_counts.items():
        buckets[_bucket(c)] += 1

    # head/medium/tail by frequency, plus the head size needed for 80 % of tokens
    ordered = word_counts.most_common()
    cum = 0
    head_size_80 = 0
    for _w, c in ordered:
        cum += c
        head_size_80 += 1
        if total_tokens and cum / total_tokens >= 0.80:
            break
    top20 = ordered[:20]
    top20_share = (sum(c for _w, c in top20) / total_tokens) if total_tokens else 0.0

    def _tier(lo, hi):
        return sorted(w for w, c in word_counts.items() if c >= lo and (hi is None or c <= hi))

    exclusive = sorted(w for w, spks in word_speakers.items() if len(spks) == 1)
    exclusive_by_spk = {spk: sorted(w for w in ws if len(word_speakers[w]) == 1)
                        for spk, ws in spk_words.items()}

    # LOSO coverage: words a held-out speaker says that no training speaker says
    all_speakers = sorted(spk_words)
    loso_zero: dict[str, list] = {}
    for spk in all_speakers:
        train = set()
        for other in all_speakers:
            if other != spk:
                train |= spk_words[other]
        loso_zero[spk] = sorted(spk_words[spk] - train)

    chars = Counter()
    for w, c in word_counts.items():
        for ch in w:
            chars[ch] += c
    lengths = [len(w) for w in word_counts]

    return {
        "n_utterance_tokens": total_tokens,
        "n_distinct_prompts": len(prompt_ids),
        "n_distinct_words": distinct_words,
        "prompt_kind_tokens": dict(kind_counts),
        "freq_buckets_words": buckets,
        "freq_buckets_share_tokens": {
            name: (sum(c for w, c in word_counts.items() if _bucket(c) == name) / total_tokens
                   if total_tokens else 0.0)
            for name, _, _ in FREQ_BUCKETS
        },
        "head_size_for_80pct_tokens": head_size_80,
        "top20_words": [{"word": w, "count": c} for w, c in top20],
        "top20_token_share": round(top20_share, 4),
        "examples_freq_1": _tier(1, 1)[:40],
        "examples_freq_3_9": _tier(3, 9)[:20],
        "n_single_speaker_words": len(exclusive),
        "single_speaker_words": exclusive[:200],
        "single_speaker_words_by_speaker": {k: v[:50] for k, v in exclusive_by_spk.items() if v},
        "loso_zero_training_words": {spk: words[:50] for spk, words in
                                     sorted(loso_zero.items()) if words},
        "loso_zero_training_word_counts": {spk: len(words) for spk, words in sorted(loso_zero.items())},
        "char_inventory": dict(sorted(chars.items(), key=lambda kv: -kv[1])),
        "word_length": {
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
            "mean": round(sum(lengths) / len(lengths), 2) if lengths else None,
        },
        "tokens_per_speaker": dict(sorted(spk_tokens.items())),
    }
