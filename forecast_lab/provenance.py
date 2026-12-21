"""Portable source identity, including in archives without Git metadata."""

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parents[1]


def revision():
    if (ROOT / ".git").exists():
        try:

            def git(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
                ).strip()

            if not git(
                "status",
                "--porcelain",
                "--",
                "forecast_lab",
                "eval",
                "requirements.txt",
            ):
                return git("rev-parse", "HEAD")
        except (OSError, subprocess.CalledProcessError):
            pass
    return None


def provenance(chronos=False):
    code = hashlib.sha256()
    for path in sorted((ROOT / "forecast_lab").glob("*.py")):
        code.update(path.name.encode() + b"\0" + path.read_bytes())
    packages = ["numpy", "scipy", "scikit-learn"]
    if chronos:
        packages += ["torch", "transformers", "chronos-forecasting", "huggingface-hub"]
    return dict(
        commit=revision(),
        build_id=__version__ + "-" + code.hexdigest(),
        environment=dict(
            python=platform.python_version(),
            device="cpu",
            packages={p: version(p) for p in packages},
        ),
    )
