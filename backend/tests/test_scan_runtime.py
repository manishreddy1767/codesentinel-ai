import asyncio
import multiprocessing
import os
import threading
import time

import pytest
from fastapi import HTTPException

from app.api import scan_runtime as runtime
from app.config import settings


@pytest.mark.parametrize("repository", [False, True])
def test_timeout_kills_uncooperative_worker_before_readmission(monkeypatch, repository):
    monkeypatch.setattr(runtime, "_slots", threading.BoundedSemaphore(1))

    async def run():
        pid = await runtime.run_scan(os.getpid)
        assert pid != os.getpid()
        timeout = "repository_timeout_seconds" if repository else "analysis_timeout_seconds"
        with monkeypatch.context() as patch:
            patch.setattr(settings, timeout, 0.25)
            busy = asyncio.create_task(runtime.run_scan(time.sleep, 60, repository=repository))
            await asyncio.sleep(0.03)
            with pytest.raises(HTTPException) as full:
                await runtime.run_scan(os.getpid)
            assert full.value.status_code == 503
            with pytest.raises(HTTPException) as error:
                await busy
            assert error.value.status_code == 504
        assert pid not in {child.pid for child in multiprocessing.active_children()}
        assert await runtime.run_scan(os.getpid) != pid

    asyncio.run(run())


def test_failed_scan_releases_slot_and_hides_details(monkeypatch):
    monkeypatch.setattr(runtime, "_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(settings, "debug", False)
    with pytest.raises(HTTPException) as error:
        asyncio.run(runtime.run_scan(int, "private detail"))
    assert error.value.status_code == 500
    assert "private detail" not in error.value.detail
    assert asyncio.run(runtime.run_scan(str, "ready")) == "ready"
