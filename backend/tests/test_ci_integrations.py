"""The GitHub Action, the scan workflow and the pre-commit hook stay in step
with the CLI and the language registry."""

import re
from pathlib import Path

import yaml

from app.cli import _parser
from app.language_registry import LANGUAGES

ROOT = Path(__file__).resolve().parents[2]


def test_pre_commit_hook_covers_every_extension():
    hooks = yaml.safe_load((ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8"))
    hook = next(h for h in hooks if h["id"] == "codesentinel")
    pattern = re.compile(hook["files"])

    for spec in LANGUAGES.values():
        for extension in spec.extensions:
            assert pattern.search(f"src/file{extension}"), extension
    assert not pattern.search("README.md")
    assert hook["entry"].startswith("codesentinel scan")


def test_hook_and_action_only_use_existing_cli_options():
    options = {o for a in _parser()._subparsers._group_actions[0].choices["scan"]._actions
               for o in a.option_strings}

    hooks = (ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    action = (ROOT / "action.yml").read_text(encoding="utf-8")
    used = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", hooks + action))
    assert used <= options | {"--quiet"}, used - options


def test_action_passes_inputs_through_the_environment():
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    scan = next(s for s in action["runs"]["steps"] if s.get("name") == "Scan")

    # Inputs must not be interpolated into the script itself.
    assert "${{" not in scan["run"]
    assert set(scan["env"]) == {"CS_PATHS", "CS_EXCLUDE", "CS_FAIL_ON", "CS_SARIF"}


def test_scan_workflow_uploads_sarif_with_write_permission():
    workflow = yaml.safe_load((ROOT / ".github/workflows/codesentinel-scan.yml").read_text(encoding="utf-8"))

    assert workflow["permissions"]["security-events"] == "write"
    steps = workflow["jobs"]["scan"]["steps"]
    assert any(s.get("uses") == "./" for s in steps)
    assert any(str(s.get("uses", "")).startswith("github/codeql-action/upload-sarif") for s in steps)
