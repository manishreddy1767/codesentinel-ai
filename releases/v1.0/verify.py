"""Verify the frozen release from the repository root without importing PyTorch."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED = {
    "primary": "080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0",
    "secondary": "9b6df9e587e53c10d821db28cf9effdfdabaeb51a471bad31a2a4e76263053ea",
}

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify():
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    if manifest["training"] != "frozen" or set(manifest["models"]) != set(EXPECTED):
        raise ValueError("Invalid v1.0 freeze manifest")
    for role, digest in EXPECTED.items():
        model = manifest["models"][role]
        if model["checkpoint"]["sha256"] != digest or model["epoch"] != 2:
            raise ValueError(role)
        for key in ("checkpoint", "configuration", "vocabulary"):
            item = model[key]
            if sha(ROOT / item["path"]) != item["sha256"]:
                raise ValueError(f"{role} {key} fingerprint mismatch")
        print(role, model["name"], digest)

if __name__ == "__main__":
    verify()
