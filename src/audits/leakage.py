"""Leakage and shortcut-risk audit.

Covers the four contamination surfaces that matter for a dysarthric ASR corpus:

1. **Exact duplicate audio** (SHA256 collisions) — within a speaker and, more
   dangerously, *across* speakers (a file copied between speakers would let a
   model memorise a test item through the training set).
2. **Channel duplication** — two microphones of the same utterance carrying
   byte-identical audio, i.e. a silently cloned channel.
3. **Prompt overlap** across speakers — the corpus is prompt-shared (everyone
   reads the same word list) or prompt-disjoint (open text).  This decides how
   a LOSO protocol can be drawn up.
4. **`group_id` definition** — which unit may never be split across a fold.

Pure Python over the scan records; no audio is decoded.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


EXPECTED_MIC_COUNT = 7   # M2..M8; M1 is the synchronisation channel and is not released


def analyse_leakage(file_records, utt_records=None, anon_map=None) -> dict:
    """Return the leakage / shortcut audit.

    ``anon_map`` maps real speaker ids to ``SPK_xxx``; every speaker identifier
    that leaves this function is anonymised.
    """
    anon_map = anon_map or {}
    ok = []
    for r in file_records:
        if r.get("err"):
            continue
        r2 = dict(r)
        r2["spk"] = anon_map.get(r.get("spk"), r.get("spk"))
        ok.append(r2)

    # ---------------- 1. exact duplicates by SHA256 ----------------
    by_sha: dict[str, list] = defaultdict(list)
    for r in ok:
        sha = r.get("sha256")
        if sha:
            by_sha[sha].append(r)

    dup_groups = {sha: recs for sha, recs in by_sha.items() if len(recs) > 1}
    cross_spk_groups = []
    within_spk_groups = []
    for sha, recs in dup_groups.items():
        spks = {r["spk"] for r in recs}
        if len(spks) > 1:
            cross_spk_groups.append({
                "sha256": sha,
                "speakers": sorted(spks),
                "paths": sorted(r["path"] for r in recs)[:6],
            })
        else:
            within_spk_groups.append({
                "sha256": sha,
                "speakers": sorted(spks),
                "paths": sorted(r["path"] for r in recs)[:6],
            })

    n_dup_files = sum(len(recs) - 1 for recs in dup_groups.values())

    # ---------------- 2. identical audio across microphones ----------------
    by_utt: dict[tuple, list] = defaultdict(list)
    for r in ok:
        by_utt[(r["spk"], r["block"], r["prompt_id"])].append(r)

    cloned_channels = []
    mic_hist = Counter()
    missing_mic_utts = []
    all_mics = Counter()
    mic_utt_coverage = Counter()
    for key, recs in by_utt.items():
        mics = sorted(r["mic"] for r in recs)
        mic_hist[len(mics)] += 1
        for m in set(mics):
            mic_utt_coverage[m] += 1
        for r in recs:
            all_mics[r["mic"]] += 1
        sha_to_mics = defaultdict(list)
        for r in recs:
            sha_to_mics[r.get("sha256")].append(r["mic"])
        for sha, ms in sha_to_mics.items():
            if len(ms) > 1:
                cloned_channels.append({"utt": key, "mics": sorted(ms), "sha256": sha})
        if len(set(mics)) < EXPECTED_MIC_COUNT:
            missing_mic_utts.append({"utt": key, "mics": mics})

    # ---------------- 3. prompt overlap across speakers ----------------
    spk_prompts: dict[str, set] = defaultdict(set)
    for key in by_utt:
        spk_prompts[key[0]].add((key[1], key[2]))
    spk_words: dict[str, set] = defaultdict(set)
    for key in by_utt:
        spk_words[key[0]].add(key[2])

    pair_jaccard = {}
    for a, b in combinations(sorted(spk_prompts), 2):
        pair_jaccard[(a, b)] = _jaccard(spk_prompts[a], spk_prompts[b])
    vals = sorted(pair_jaccard.values())

    def _q(v, p):
        if not v:
            return None
        k = (len(v) - 1) * p
        lo = int(k)
        hi = min(lo + 1, len(v) - 1)
        return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 4)

    low_pairs = sorted(
        ((round(j, 4), a, b) for (a, b), j in pair_jaccard.items()),
        key=lambda t: t[0])[:10]

    # ---------------- 4. group_id / fold-unit bookkeeping ----------------
    utt_keys = list(by_utt)
    group_ids = defaultdict(int)
    session_ids = defaultdict(int)
    for spk, block, _pid in utt_keys:
        group_ids[spk] += 1
        session_ids[(spk, block)] += 1

    return {
        "sha256": {
            "n_files": len(ok),
            "n_unique": len(by_sha),
            "n_duplicate_files": n_dup_files,
            "n_dup_groups": len(dup_groups),
            "n_cross_speaker_dup_groups": len(cross_spk_groups),
            "n_within_speaker_dup_groups": len(within_spk_groups),
            "cross_speaker_examples": cross_spk_groups[:10],
            "within_speaker_examples": within_spk_groups[:10],
        },
        "channels": {
            "n_utterances": len(by_utt),
            "expected_mics_per_utterance": EXPECTED_MIC_COUNT,
            "mics_per_utterance_hist": {str(k): v for k, v in sorted(mic_hist.items())},
            "mic_file_counts": {str(k): v for k, v in sorted(all_mics.items())},
            "mic_utterance_coverage": {
                str(k): {
                    "n_utterances": v,
                    "coverage_pct": round(100.0 * v / max(len(by_utt), 1), 2),
                }
                for k, v in sorted(mic_utt_coverage.items())
            },
            "n_utterances_missing_some_mic": len(missing_mic_utts),
            "missing_mic_examples": missing_mic_utts[:10],
            "n_cloned_channels": len(cloned_channels),
            "cloned_channel_examples": cloned_channels[:10],
        },
        "prompt_overlap": {
            "n_speakers": len(spk_prompts),
            "n_pairs": len(pair_jaccard),
            "jaccard_min": _q(vals, 0.0),
            "jaccard_median": _q(vals, 0.5),
            "jaccard_max": vals[-1] if vals else None,
            "n_pairs_below_0_9": sum(1 for v in vals if v < 0.9),
            "lowest_pairs": low_pairs,
            "verdict": ("prompt_shared" if vals and vals[0] > 0.9
                        else "prompt_disjoint_or_ragged"),
        },
        "group_units": {
            "n_groups_speaker": len(group_ids),
            "n_sessions_speaker_block": len(session_ids),
            "utterances_per_speaker": dict(sorted(group_ids.items())),
            "sessions_per_speaker": {spk: sorted({b for (s, b) in session_ids if s == spk})
                                     for spk in sorted(group_ids)},
        },
    }
