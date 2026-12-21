"""Preview an RTX 4050 profile with python -m backend.ml.training.rtx4050 gatv2.

Add --run to train, or --run --resume to continue the same configuration.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = json.loads(Path(__file__).with_suffix(".json").read_bytes())
FEATURES = ROOT / "artifacts/features/primevul_project_disjoint"
GRAPHS = ROOT / "artifacts/cpg/primevul_project_disjoint"


def profile(name):
    options = {**CONFIG["common"], **CONFIG["profiles"][name]}
    arch = options["architecture"]
    seed = str(options["seed"])
    env = {**CONFIG["environment"], "PYTHONHASHSEED": seed, "CODESENTINEL_SEED": seed}
    dev = FEATURES / "development"
    options["checkpoint-dir"] = str(ROOT / "artifacts/checkpoints/rtx4050" / name / f"seed{seed}")
    if options.get("amp-dtype") == "bf16":
        options["checkpoint-dir"] = str(Path(options["checkpoint-dir"]) / "bf16")
    if arch in ("gatv2", "rgcn", "hybrid"):
        options.update(CONFIG["graph"])
        options["graph-dir"] = str(GRAPHS)
        options["embedding-cache"] = str(dev)
        options["vocabulary"] = str(FEATURES / "node_types.json")
    if arch in ("codebert", "graphcodebert", "hybrid"):
        encoder = "codebert" if arch == "codebert" else "graphcodebert"
        options["model"] = f"microsoft/{encoder}-base"
        options["chunked-dir"] = str(dev / encoder)
    return options, env


def arguments(options):
    args = []
    for key, value in options.items():
        if value is not False:
            args.append(f"--{key}")
            if value is not True:
                args.append(str(value))
    return args


def check_inputs(options):
    """Check development artifacts only, without instantiating any models."""
    for split in ("train", "valid"):
        report = json.loads((FEATURES / "development" / f"{split}.verified.json").read_bytes())
        spec = report["spec"]
        if spec["split"] != split:
            raise ValueError(f"wrong feature split for {split}")
        if "chunked-dir" in options:
            directory = Path(options["chunked-dir"])
            with (directory / f"primevul_{split}_chunked.jsonl").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != spec[f"{directory.name}_sha256"]:
                    raise ValueError(f"{split} token cache checksum mismatch")
        if "graph-dir" in options:
            manifest = json.loads((GRAPHS / split / "graph-manifest.json").read_bytes())
            cache = Path(options["embedding-cache"]) / f"{split}.sqlite3"
            if manifest["split"] != split or manifest["count"] != report["verified"]:
                raise ValueError(f"{split} graph manifest mismatch")
            if cache.stat().st_size != report["bytes"]:
                raise ValueError(f"{split} cache size mismatch")
            if hashlib.sha256(Path(options["vocabulary"]).read_bytes()).hexdigest() != spec["vocabulary"]:
                raise ValueError("training vocabulary checksum mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CONFIG["profiles"])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from backend.ml.training.freeze import require_training_allowed
    if args.run:
        require_training_allowed()
    options, env = profile(args.name)
    check_inputs(options)
    spec = json.dumps(dict(options=options, environment=env), indent=2, sort_keys=True)
    print(spec, flush=True)
    if not args.run:
        return
    directory = Path(options["checkpoint-dir"])
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "profile.json"
    if args.resume:
        if not (directory / "latest_checkpoint.pt").is_file() or snapshot.read_text() != spec:
            parser.error("resume requires a checkpoint and identical saved profile")
        options["resume"] = True
    else:
        if any(directory.glob("*.pt")):
            parser.error("existing checkpoint found, use --run --resume to continue")
        snapshot.write_text(spec)
    # Set interpreter and CUDA controls before importing torch or the ML config.
    subprocess.run([sys.executable, "-m", "backend.ml.training.train", *arguments(options)],
                   cwd=ROOT, env={**os.environ, **env}, check=True)


if __name__ == "__main__":
    main()
