"""Optional Mandarin visual-speech recognition bridge.

Calls the published CMLR visual-only inference pipeline in a separate checkout
and environment. Missing checkpoints never produce a fabricated transcript.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

UPSTREAM_REPOSITORY = "https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages"
DEFAULT_CONFIG_RELATIVE = Path("configs/CMLR_V_WER8.0.ini")


def _runtime_paths() -> Tuple[Path, Path, Path]:
    root = Path(os.getenv("AUTOAVSR_ROOT", "pretrained_AVSR/Visual_Speech_Recognition_for_Multiple_Languages")).expanduser()
    config = Path(os.getenv("AUTOAVSR_CMLR_CONFIG", str(root / DEFAULT_CONFIG_RELATIVE))).expanduser()
    python = Path(os.getenv("AUTOAVSR_PYTHON", sys.executable)).expanduser()
    return root, config, python


def cmlr_setup_status() -> Tuple[bool, str]:
    """Check whether the external CMLR visual recognizer is ready to run."""
    root, config, python = _runtime_paths()
    if not root.is_dir():
        return False, f"Auto-AVSR checkout not found at {root}. Clone the upstream repository and set AUTOAVSR_ROOT; see README.md."
    if not (root / "infer.py").is_file():
        return False, f"AUTOAVSR_ROOT does not contain infer.py: {root}"
    if not config.is_file():
        return False, f"CMLR config not found: {config}"
    required = (
        root / "benchmarks/CMLR/models/CMLR_V_WER8.0/model.pth",
        root / "benchmarks/CMLR/models/CMLR_V_WER8.0/model.json",
        root / "benchmarks/CMLR/language_models/lm_zh/model.pth",
        root / "benchmarks/CMLR/language_models/lm_zh/model.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        return False, "CMLR pretrained files are missing: " + ", ".join(missing) + ". Download the CMLR visual model and Chinese language model from the upstream model zoo and extract them to the paths shown."
    if python.is_dir() or (not python.is_file() and shutil.which(str(python)) is None):
        return False, f"AUTOAVSR_PYTHON is not an executable Python interpreter: {python}"
    return True, "CMLR visual lip-reading model is configured."


def _extract_hypothesis(output: str) -> str:
    """Parse the official Auto-AVSR infer.py hyp output."""
    matches = re.findall(r"^hyp:\s*(.*?)\s*$", output, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError("Auto-AVSR completed but did not print its expected hyp transcript.")
    transcript = matches[-1].strip()
    if not transcript:
        raise RuntimeError("CMLR lip reader returned an empty transcript.")
    return transcript


def transcribe_cmlr_video(video_path: Optional[Path], timeout: int = 900) -> Tuple[str, str]:
    """Return (Mandarin lip-reading hypothesis, status). Empty means safe fallback."""
    if video_path is None:
        return "", "No video supplied; CMLR lip reading was skipped."
    video_path = Path(video_path)
    if not video_path.is_file():
        return "", f"Video file not found: {video_path}"
    ready, status = cmlr_setup_status()
    if not ready:
        return "", status
    root, config, python = _runtime_paths()
    try:
        import torch
        gpu_idx = "0" if torch.cuda.is_available() else "-1"
    except Exception:
        gpu_idx = "-1"
    command = [
        str(python), str(root / "infer.py"),
        f"config_filename={config}",
        f"data_filename={video_path.resolve()}",
        "detector=mediapipe",
        f"gpu_idx={gpu_idx}",
    ]
    try:
        completed = subprocess.run(
            command, cwd=str(root), capture_output=True, text=True,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return "", f"CMLR lip reading exceeded the {timeout}-second timeout."
    except OSError as exc:
        return "", f"Could not start the CMLR runtime: {exc}"
    combined_output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if completed.returncode != 0:
        tail = combined_output[-1800:].strip() or "No diagnostic output."
        return "", f"CMLR inference exited with code {completed.returncode}. Runtime output: {tail}"
    try:
        transcript = _extract_hypothesis(completed.stdout or "")
    except RuntimeError as exc:
        return "", f"{exc} Runtime output: {combined_output[-1200:].strip()}"
    return transcript, "CMLR visual-only Mandarin lip reading completed successfully."
