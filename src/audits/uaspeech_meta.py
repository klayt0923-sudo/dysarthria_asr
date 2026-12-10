"""UASpeech metadata readers: speaker demographics, word list, MLF transcriptions.

All readers are tolerant of the typos and field-shifts present in the released
``doc/speaker_wordlist.xls``: one dysarthric row is missing its *Age* cell (the
remaining cells shift left), and one row carries a wrapped "*(or mixed)*"
continuation line on the following spreadsheet row.
"""

from __future__ import annotations

import re
from pathlib import Path

from .common import AUDIO_SUBDIR, DOC_SUBDIR, MLF_SUBDIR, SPEAKER_XLS, parse_filename

# ---------------------------------------------------------------------------
# Clinical vocabulary
# ---------------------------------------------------------------------------
DIAGNOSIS_VOCAB = {
    "spastic",
    "athetoid",
    "ataxic",
    "ataxia",
    "flaccid",
    "mixed",
    "not sure",
    "unknown",
    "hypokinetic",
    "hyperkinetic",
}

# Intelligibility -> 4-level clinical band.  The corpus' own adjectives
# ("very low / low / mid / high") map 1:1 onto these bands, which is why the
# 25 / 50 / 75 % cut-points are used rather than literature cut-points that
# would disagree with the released labels.
SEVERITY_BANDS = (
    (25.0, "profound"),   # < 25 % intelligible
    (50.0, "severe"),     # 25 - < 50 %
    (75.0, "moderate"),   # 50 - < 75 %
    (101.0, "mild"),      # >= 75 %
)

_PCT_RE = re.compile(r"([\d.]+)\s*%")
_SPK_RE = re.compile(r"^[A-Z]{1,3}\d{1,3}$")
_AGE_RE = re.compile(r"^>?\s*\d{1,3}$")
_NAN = {"", "nan", "none", "nat"}


def severity_band(intel_pct: float | None) -> str:
    if intel_pct is None:
        return "unrated"
    for cut, name in SEVERITY_BANDS:
        if intel_pct < cut:
            return name
    return "mild"


# ---------------------------------------------------------------------------
# Speaker demographics
# ---------------------------------------------------------------------------
def load_speaker_table(xls_path: str | Path) -> dict:
    """Parse the ``Speaker`` sheet into {speaker: {...}}.

    The sheet lists *dysarthric* speakers only; control speakers (CF/CM) have no
    clinical row and are therefore absent here by design.
    """
    import pandas as pd

    raw = pd.read_excel(xls_path, sheet_name="Speaker", header=None, engine="xlrd")
    speakers: dict[str, dict] = {}
    current = None

    for _, row in raw.iterrows():
        cells = [str(c).strip() for c in row.tolist()]
        cells = [c for c in cells if c.lower() not in _NAN]

        if not cells:
            continue

        head = cells[0].upper().replace(" ", "")
        if _SPK_RE.match(head):
            current = head
            speakers[current] = {
                "speaker": current,
                "age": None,
                "intelligibility_pct": None,
                "intelligibility_label": None,
                "diagnosis": None,
                "motor_control": None,
                "notes": [],
            }
            rest = cells[1:]
        elif current and cells[0].startswith("("):
            # wrapped continuation of the previous row's diagnosis, e.g. "(or mixed)"
            frag = cells[0].strip("() ")
            prev = speakers[current]["diagnosis"]
            speakers[current]["diagnosis"] = f"{prev} ({frag})" if prev else frag
            continue
        elif current and len(cells) == 1 and len(cells[0]) < 20 and cells[0].islower():
            speakers[current]["notes"].append(cells[0])
            continue
        else:
            continue  # header / footer prose

        for cell in rest:
            low = cell.lower()
            m = _PCT_RE.search(cell)
            if m and speakers[current]["intelligibility_pct"] is None:
                speakers[current]["intelligibility_pct"] = float(m.group(1))
                label = _PCT_RE.sub("", cell).strip(" ()") or None
                speakers[current]["intelligibility_label"] = label
            elif "not obtained" in low and speakers[current]["intelligibility_label"] is None:
                speakers[current]["intelligibility_label"] = "not obtained"
            elif _AGE_RE.match(cell) and speakers[current]["age"] is None:
                speakers[current]["age"] = cell
            elif low in DIAGNOSIS_VOCAB and speakers[current]["diagnosis"] is None:
                speakers[current]["diagnosis"] = cell
            elif low in DIAGNOSIS_VOCAB:
                speakers[current]["diagnosis"] = f"{speakers[current]['diagnosis']} ({cell})"
            else:
                if speakers[current]["motor_control"] is None:
                    speakers[current]["motor_control"] = cell
                else:
                    speakers[current]["notes"].append(cell)

    for rec in speakers.values():
        rec["severity_band"] = severity_band(rec["intelligibility_pct"])
    return speakers


# ---------------------------------------------------------------------------
# Word list
# ---------------------------------------------------------------------------
def load_word_table(xls_path: str | Path) -> dict:
    """Return {prompt_id: word} for all 455 prompt codes.

    ``prompt_id`` is block-qualified for uncommon words (``B1_UW31``) and bare
    otherwise (``CW50``, ``D3``, ``LA``, ``C19``).
    """
    import pandas as pd

    wf = pd.read_excel(xls_path, sheet_name="Word_filename", engine="xlrd")
    wf.columns = [str(c).strip() for c in wf.columns]
    word_col = next(c for c in wf.columns if c.upper().startswith("WORD"))
    code_col = next(c for c in wf.columns if "FILE" in c.upper())

    table: dict[str, str] = {}
    for word, code in zip(wf[word_col], wf[code_col]):
        if word is None or code is None:
            continue
        word = str(word).strip()
        code = str(code).strip().upper()
        if not word or word.lower() == "nan":
            continue
        table[code] = word
    return table


def prompt_kind(prompt_id: str) -> str:
    """Classify a prompt id into its lexical sub-list."""
    pid = prompt_id.upper()
    if pid.startswith("UW") or "_UW" in pid:
        return "uncommon_word"
    if pid.startswith("CW"):
        return "common_word"
    if pid.startswith("D") and pid[1:].isdigit():
        return "digit"
    if pid.startswith("L") and len(pid) == 2:
        return "letter"
    if pid.startswith("C") and pid[1:].isdigit():
        return "command_word"
    return "other"


# ---------------------------------------------------------------------------
# MLF transcriptions (independent cross-check of the filename-derived labels)
# ---------------------------------------------------------------------------
def parse_mlf_words(mlf_path: str | Path) -> dict:
    """Parse a *_word.mlf into {stem: WORD}.  Phone-alignments are skipped."""
    out: dict[str, str] = {}
    stem = None
    with open(mlf_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#!"):
                continue
            if line.startswith('"') and line.endswith('"'):
                inner = line.strip('"')
                base = Path(inner).name
                stem = base[:-4] if base.endswith(".lab") else base
                stem = stem[:-4] if stem.endswith(".wav") else stem
                continue
            if line == ".":
                stem = None
                continue
            if stem is not None:
                # word MLFs hold exactly one token; phone MLFs hold numbers
                if not re.match(r"^\d", line):
                    out[stem] = line
                stem = None
    return out


def load_mlf_dir(mlf_root: str | Path) -> tuple[dict, list]:
    """Parse every ``*_word.mlf`` under ``mlf_root``.

    Returns ({stem: word}, [speakers having a word MLF]).
    """
    mlf_root = Path(mlf_root)
    labels: dict[str, str] = {}
    speakers = []
    if not mlf_root.is_dir():
        return labels, speakers
    for spk_dir in sorted(p for p in mlf_root.iterdir() if p.is_dir()):
        got = False
        for mlf in sorted(spk_dir.glob("*_word.mlf")):
            labels.update(parse_mlf_words(mlf))
            got = True
        if got:
            speakers.append(spk_dir.name.upper())
    return labels, speakers


# ---------------------------------------------------------------------------
# Convenience bundle
# ---------------------------------------------------------------------------
def load_all(data_root: str | Path) -> dict:
    root = Path(data_root)
    xls = root / SPEAKER_XLS
    speaker_tbl = load_speaker_table(xls) if xls.exists() else {}
    word_tbl = load_word_table(xls) if xls.exists() else {}
    mlf_labels, mlf_speakers = load_mlf_dir(root / MLF_SUBDIR)
    return {
        "data_root": str(root),
        "audio_root": str(root / AUDIO_SUBDIR),
        "speakers": speaker_tbl,
        "words": word_tbl,
        "mlf_labels": mlf_labels,
        "mlf_speakers": mlf_speakers,
    }


def resolve_word(rec: dict, word_tbl: dict) -> str | None:
    """Resolve the orthographic word for a parsed filename record."""
    return word_tbl.get(rec["prompt_id"])


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    import json
    import sys

    from .common import DEFAULT_DATA_ROOT

    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_ROOT
    bundle = load_all(root)
    print("speakers in xls:", len(bundle["speakers"]))
    for spk, rec in bundle["speakers"].items():
        print(f"  {spk:5s} intel={rec['intelligibility_pct']!s:6s} "
              f"band={rec['severity_band']:9s} diag={rec['diagnosis']}")
    print("word codes:", len(bundle["words"]))
    print("distinct words:", len(set(bundle["words"].values())))
    print("mlf speakers:", len(bundle["mlf_speakers"]), bundle["mlf_speakers"])
    print("mlf entries:", len(bundle["mlf_labels"]))
    sample = sorted(bundle["words"].items())[:5]
    print("sample word map:", json.dumps(dict(sample)))
    try:
        print("parse check:", parse_filename("ZZ99_B3_CW50_M5.wav"))
    except Exception as exc:  # noqa: BLE001
        print("parse check failed:", exc)
