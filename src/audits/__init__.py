"""Pure-CPU audit tooling for the dysarthric-speech (DSR) repository.

Modules
-------
common        : paths, UASpeech filename grammar, salt-based anonymisation
uaspeech_meta : speaker demographics / word list / MLF readers
scan_audio    : parallel acoustic scan (SHA256, duration, level, clipping, SNR)
leakage       : duplicate detection, group_id rules, prompt-overlap analysis
text_stats    : vocabulary long-tail statistics
build_manifest: assemble the anonymised textual manifest
report        : assemble dsr_data_audit.json + DATA_AUDIT_REPORT.md
run_all       : orchestration entry point

No module here may import torch, touch CUDA, or write to the dataset.
"""

__all__ = [
    "common",
    "uaspeech_meta",
    "scan_audio",
    "leakage",
    "text_stats",
    "build_manifest",
    "report",
]
