"""Local Windows benchmark. Run from the repo root with the frozen assets installed."""

import ctypes as ct
import hashlib
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import winreg
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("measurements.jsonl")
CLOCK = time.perf_counter
MIB = 1024**2


class Memory(ct.Structure):
    _fields_ = [(key, ct.c_ulonglong) for key in ("total", "free", "used")]


def checked(status):
    if status:
        raise RuntimeError(f"NVML returned {status}")


nvml = ct.WinDLL("nvml.dll")
checked(nvml.nvmlInit_v2())
gpu = ct.c_void_p()
checked(nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(gpu)))


def sample(process):
    info = Memory()
    checked(nvml.nvmlDeviceGetMemoryInfo(gpu, ct.byref(info)))
    rss = 0
    for proc in [process, *process.children(recursive=True)]:
        try:
            rss += proc.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return round(rss / MIB, 2), round(info.used / MIB, 2)


def emit(**row):
    with OUT.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")


def measure(process, action):
    observations = [sample(process)]
    stop = threading.Event()

    def collect():
        while not stop.wait(0.05):
            observations.append(sample(process))

    thread = threading.Thread(target=collect)
    thread.start()
    try:
        start = CLOCK()
        result = action()
        ms = (CLOCK() - start) * 1000
    finally:
        stop.set()
        thread.join()
    observations.append(sample(process))
    return result, dict(ms=round(ms, 3), samples=len(observations), before=observations[0],
                        peak=list(map(max, zip(*observations, strict=True))), after=observations[-1])


def snippet(count, steps=2):
    return "".join(
        f"unsigned mix_{i}(unsigned x) {{\n"
        + "".join(f"    x = (x ^ {j+1}u) * 31u;\n" for j in range(steps))
        + "    return x;\n}\n" for i in range(count)
    )


def fixtures():
    for count in (1, 4, 16, 52):
        yield f"c{count}", "c", snippet(count)
    yield "long", "c", snippet(1, 120)
    yield "cpp", "cpp", snippet(4)
    prefix = "def add(x, y):\n    return x + y\n"
    yield "python", "python", prefix.ljust(1_000_000, "#")


def run(device, trial, directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode()).hexdigest()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "backend"), ML_DEVICE=device, ML_BACKEND="hybrid",
               ML_ENABLED="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ML_OFFLINE="true",
               ACCOUNT_KEY_HASHES=json.dumps({"benchmark": digest}), RATE_LIMIT_PER_MINUTE="0",
               DATABASE_PATH=str(Path(directory) / f"{device}{trial}.db"))
    begin = CLOCK()
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen([sys.executable, "-B", "-m", "uvicorn", "app.main:app", "--host",
                                 "127.0.0.1", "--port", str(port), "--no-access-log"],
                                env=env, cwd=ROOT, stdout=log, stderr=log)
        process = psutil.Process(proc.pid)

        def fetch(path, body=None):
            req = urllib.request.Request(url + path, data=body,
                                         headers={"Content-Type": "application/json", "X-API-Key": token})
            with urllib.request.urlopen(req, timeout=200) as response:
                return json.load(response)

        try:
            while CLOCK() - begin < 60 and proc.poll() is None:
                try:
                    health = fetch("/health")
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Server did not start")
            assert health["checks"]["ml_model"]["status"] == "not_loaded", health
            elapsed = CLOCK() - begin
            emit(device=device, trial=trial, case="ready", ms=round(elapsed*1000, 3), idle=sample(process))
            print(device, trial, "ready", round(elapsed, 2), flush=True)
            for case, lang, code in fixtures():
                if trial == 2 and case != "c1":
                    continue
                payload = json.dumps({"language": lang, "code": code}).encode()
                repeats = 1 if trial == 2 else (6 if case == "c1" else 5)
                for i in range(repeats):
                    phase = "cold" if case == "c1" and i == 0 else "warm"
                    result, timing = measure(process, lambda data=payload: fetch("/analyze", data))
                    ml = result["ml_prediction"]
                    assert result["stored"] and result["language"] == lang
                    if lang != "python":
                        assert ml["available"] and ml["model"]["device"] == device, ml.get("reason")
                        assert ml["model"]["epoch"] == 2 and ml["threshold"] == 0.642432451248169
                    else:
                        assert ml["unsupported_language"]
                    emit(device=device, trial=trial, phase=phase, case=case, iteration=i,
                         size=len(code.encode()), lines=len(code.splitlines()), language=lang,
                         input_sha256=hashlib.sha256(code.encode()).hexdigest(),
                         findings=len(result["vulnerabilities"]), model=ml.get("model"),
                         threshold=ml.get("threshold"), score=ml.get("max_score"),
                         scored=len(ml.get("functions", [])), limited=ml.get("functions_limited", 0),
                         truncated=ml.get("functions_truncated", 0), unscored=ml.get("unscored", []), **timing)
                    print(device, trial, phase, case, timing["ms"], timing["peak"], flush=True)
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace")[-800:])
            raise
        finally:
            children = process.children(recursive=True) if process.is_running() else []
            proc.terminate()
            proc.wait(timeout=15)
            _, remaining = psutil.wait_procs(children, timeout=10)
            for child in remaining:
                child.kill()
            psutil.wait_procs(remaining, timeout=10)


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit("Archive the prior measurements before rerunning.")
    ct.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        emit(case="host", cpu=cpu, ram_mib=round(psutil.virtual_memory().total/MIB),
             python=platform.python_version(), os=platform.platform(),
             gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                          "--format=csv,noheader"], text=True).strip())
        with tempfile.TemporaryDirectory() as directory:
            for trial, device in ((1, "cpu"), (1, "cuda"), (2, "cuda"), (2, "cpu")):
                run(device, trial, directory)
    finally:
        nvml.nvmlShutdown()
        ct.windll.kernel32.SetThreadExecutionState(0x80000000)
