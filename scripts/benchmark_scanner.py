"""Offline scanner smoke benchmark. Run each device in a fresh process."""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import psutil
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import settings
from app.main import app
from app.services import ml_service

FIXTURES = {
    "c": ("void copy(char *s) {\n  char b[8];\n  strcpy(b, s);\n}\n", "copy"),
    "cpp": ("int twice(int x) {\n  return x * 2;\n}\n", "twice"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    process = psutil.Process()
    expected = json.loads((ROOT / "releases/v1.0/production.json").read_bytes())
    settings.ml_device = args.device
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not settings.ml_enabled or settings.ml_backend != "hybrid":
        raise RuntimeError("Enable the Hybrid scanner before benchmarking")
    result = {"device": args.device}
    with tempfile.TemporaryDirectory() as tmp, patch.object(
        ml_service, "_build_torch_predictor", side_effect=AssertionError("legacy text loader called")
    ):
        settings.database_path = str(Path(tmp) / "analysis.db")
        with TestClient(app) as client:
            def request(lang):
                code, name = FIXTURES[lang]
                headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
                start = time.perf_counter()
                response = client.post("/analyze", json={"language": lang, "code": code}, headers=headers)
                elapsed = (time.perf_counter() - start) * 1000
                response.raise_for_status()
                body = response.json()
                ml = body["ml_prediction"]
                if not ml["available"]:
                    raise RuntimeError(ml["reason"])
                model = ml["model"]
                if (model["device"] != args.device or model["checkpoint_sha256"] != expected["checkpoint"]["sha256"]
                        or model["epoch"] != 2 or ml["threshold"] != expected["policy"]["threshold"]
                        or ml["functions_skipped"] or len(ml["functions"]) != 1
                        or ml["functions"][0]["name"] != name or ml["scope"] != "function"
                        or not body["stored"] or not 0 <= ml["max_score"] <= 1):
                    raise RuntimeError("unexpected scanner result")
                if lang == "c" and not any(v["line"] == 3 for v in body["vulnerabilities"]):
                    raise RuntimeError("missing localized finding")
                return elapsed, ml["max_score"], len(body["vulnerabilities"])

            result["rss_before_mib"] = process.memory_info().rss / 2**20
            result["cold_c_ms"] = request("c")[0]
            for lang in FIXTURES:
                request(lang)
                times, scores, counts = zip(*(request(lang) for _ in range(10)), strict=True)
                result[lang] = dict(median_ms=statistics.median(times), max_ms=max(times),
                                    score_range=[min(scores), max(scores)], static_findings=counts[0])
            memory = process.memory_info()
            result["rss_after_mib"] = memory.rss / 2**20
            if hasattr(memory, "peak_wset"):
                result["peak_working_set_mib"] = memory.peak_wset / 2**20
            if args.device == "cuda":
                import torch

                result.update(
                    gpu=torch.cuda.get_device_name(),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
