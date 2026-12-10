"""Shared constants, filename parsing and anonymisation helpers for Day-0 audits.

Pure CPU / pure stdlib + numpy.  Never imports torch, never touches CUDA.
All functions in this module are read-only with respect to the dataset.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

# --------------------------------------------------------------------------
# Repository / dataset locations
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]

# The corpus never lives inside the repository; resolve it from the environment.
DEFAULT_DATA_ROOT = os.environ.get("DSR_DATA_ROOT", "datasets/UASpeech")
AUDIO_SUBDIR = "audio/noisereduce"
MLF_SUBDIR = "mlf"
DOC_SUBDIR = "doc"
SPEAKER_XLS = "doc/speaker_wordlist.xls"

# Control speakers carry a leading "C" (CF / CM); dysarthric speakers are F/M.
CONTROL_PREFIX = "C"

# --------------------------------------------------------------------------
# Filename grammar:  <speaker>_<block>_<wordcode>_M<mic>.wav
#   <spk>_B3_CW50_M5.wav  -> spk block=B3 code=CW50 mic=5
#   <spk>_B2_UW90_M5.wav  -> spk block=B2 code=UW90 mic=5
#   <spk>_B2_LS_M4.wav    -> spk block=B2 code=LS   mic=4
# --------------------------------------------------------------------------
FILENAME_RE = re.compile(
    r"^(?P<spk>[A-Z]{1,3}\d{1,3})_(?P<block>B\d+)_(?P<code>[A-Z]{1,3}\d{0,4})_M(?P<mic>\d+)\.wav$",
    re.IGNORECASE,
)

# Word codes that are re-read in *every* block (digits, letters, commands, common words)
# versus codes that exist in exactly one block (uncommon words, block-prefixed).
BLOCK_SPECIFIC_PREFIX = "UW"


class FilenameParseError(ValueError):
    pass


def parse_filename(path: str) -> dict:
    """Parse a UASpeech audio filename into its 4 structured fields.

    Returns dict with keys: spk, block, code, mic, prompt_id, stem.
    ``prompt_id`` is the stable corpus-wide prompt key: for uncommon words it is
    block-qualified (``B2_UW73``), for everything else it is the bare code (``CW50``).
    """
    name = os.path.basename(path)
    m = FILENAME_RE.match(name)
    if not m:
        raise FilenameParseError(f"unparseable UASpeech filename: {name!r}")
    spk = m.group("spk").upper()
    block = m.group("block").upper()
    code = m.group("code").upper()
    mic = int(m.group("mic"))
    if code.startswith(BLOCK_SPECIFIC_PREFIX):
        prompt_id = f"{block}_{code}"
    else:
        prompt_id = code
    return {
        "spk": spk,
        "block": block,
        "code": code,
        "mic": mic,
        "prompt_id": prompt_id,
        "stem": os.path.splitext(name)[0],
    }


def is_control_speaker(spk: str) -> bool:
    return spk.upper().startswith(CONTROL_PREFIX)


def cohort_of(spk: str) -> str:
    return "control" if is_control_speaker(spk) else "dysarthric"


# --------------------------------------------------------------------------
# Anonymisation (salt-based, irreversible without the private salt file)
# --------------------------------------------------------------------------
DEFAULT_SALT_FILE = Path.home() / ".dsr_private" / "anon_salt.txt"


def load_salt(path: str | os.PathLike | None = None, create: bool = True) -> str:
    """Return the anonymisation salt.

    Resolution order: $DSR_ANON_SALT, $DSR_ANON_SALT_FILE, ~/.dsr_private/anon_salt.txt.
    The salt never enters git: the default location lives outside the repository and
    is chmod 600 on creation.
    """
    env_salt = os.environ.get("DSR_ANON_SALT")
    if env_salt:
        return env_salt.strip()

    env_path = os.environ.get("DSR_ANON_SALT_FILE")
    p = Path(path or env_path or DEFAULT_SALT_FILE)

    if p.exists():
        return p.read_text(encoding="utf-8").strip()

    if not create:
        raise FileNotFoundError(f"anonymisation salt file not found: {p}")

    p.parent.mkdir(parents=True, exist_ok=True)
    salt = hashlib.sha256(os.urandom(32)).hexdigest()
    p.write_text(salt + "\n", encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return salt


def build_speaker_map(speakers, salt: str) -> dict:
    """Map real speaker ids -> SPK_001.. in a salt-determined (irreversible) order."""
    uniq = sorted({s.upper() for s in speakers})
    ranked = sorted(uniq, key=lambda s: hashlib.sha256((salt + "|" + s).encode()).hexdigest())
    return {s: f"SPK_{i + 1:03d}" for i, s in enumerate(ranked)}


# --------------------------------------------------------------------------
# Misc helpers
# --------------------------------------------------------------------------
def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def pct(values, q):
    """Percentile that is safe on empty input."""
    import numpy as np

    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(np.percentile(np.asarray(vals, dtype=float), q))
