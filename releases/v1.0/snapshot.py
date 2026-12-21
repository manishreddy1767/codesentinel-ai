"""One-time, create-only archival of the two approved checkpoints."""
import json
import shutil
from pathlib import Path

import torch
from verify import EXPECTED, HERE, ROOT, sha, verify

models = {}
for role, name, folder in [
    ("primary", "Hybrid R-GCN V2", "primevul_v2/hybrid-rgcn/seed42-g2-w100"),
    ("secondary", "GATv2", "rtx4050/gatv2/seed42/bf16"),
]:
    src = ROOT / "artifacts/checkpoints" / folder
    best = src / "best_codebert.pt"
    if sha(best) != EXPECTED[role]:
        raise ValueError(name)
    state = torch.load(best, map_location="cpu", weights_only=False, mmap=True)
    profile = json.loads((src / "profile.json").read_bytes())
    hist = json.loads((src / "training_history.json").read_bytes())
    if state["epoch"] != 1 or state["extra"]["best_epoch"] != 2 or hist["best_epoch"] != 2:
        raise ValueError("Wrong epoch")
    if hist["best_score"] != state["extra"]["best_score"] or hist["best_threshold"] != state["best_threshold"]:
        raise ValueError("History mismatch")
    target = ROOT / "artifacts/releases/v1.0" / role
    target.mkdir(parents=True, exist_ok=True)
    def entry(path):
        return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path))
    def archive(path, target=target):
        copy = target / path.name
        if not copy.exists():
            with path.open("rb") as source, copy.open("xb") as dest:
                shutil.copyfileobj(source, dest)
        if sha(copy) != sha(path):
            raise ValueError(copy)
        copy.chmod(0o444)
        return entry(copy)
    vocab = archive(ROOT / profile["options"]["vocabulary"])
    for k,v in profile["options"].items():
        if isinstance(v,str) and v.startswith(str(ROOT)):
            profile["options"][k] = Path(v).relative_to(ROOT).as_posix()
    config = dict(architecture=state["config"], selection=state["extra"],
                  saved_threshold=state["best_threshold"], training_profile=profile)
    path = HERE / (role + ".json")
    if path.exists():
        if json.loads(path.read_bytes()) != config:
            raise ValueError(path)
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(config, f, indent=2, sort_keys=True)
    models[role] = dict(name=name, epoch=2, source=entry(best), checkpoint=archive(best),
                        vocabulary=vocab, configuration=entry(path))
with (HERE / "manifest.json").open("x",encoding="utf8") as f:
    json.dump(dict(version="1.0", training="frozen", models=models), f, indent=2)
verify()
