"""CodeSentinel AI v1.0 is inference-only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "releases/v1.0/manifest.json"


def require_training_allowed(output=None):
    """Block launchers and workspace runs while preserving isolated test fixtures."""
    if output is not None and not Path(output).resolve().is_relative_to(ROOT):
        return
    if MANIFEST.is_file():
        raise RuntimeError("CodeSentinel AI v1.0 training is frozen. See releases/v1.0/README.md.")
