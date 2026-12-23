"""Spawn bounded, disposable scan processes. Only the parent persists results."""

import asyncio
import atexit
import json
import multiprocessing
import threading

from fastapi import HTTPException

from app.api.errors import internal_error
from app.config import settings

_context = multiprocessing.get_context("spawn")
_slots = threading.BoundedSemaphore(settings.max_concurrent_scans)
_lock = threading.Lock()
_idle = []


def _options():
    return {k: v for k, v in settings.model_dump().items() if k.startswith(("ml_", "max_")) or k == "debug"}


def _execute(operation, args):
    try:
        return 200, operation(*args)
    except HTTPException as error:
        return error.status_code, error.detail
    except Exception as error:
        return 500, internal_error(error, "Analysis").detail


def _serve(channel, options):
    from app.services.ml_service import ml_status

    for key, value in options.items():
        setattr(settings, key, value)
    with channel:
        while True:
            try:
                # Only the parent sends Python objects. Operations are fixed route
                # functions, never a callable or a path supplied by the client.
                operation, args = channel.recv()
            except EOFError:
                return
            result = _execute(operation, args)
            channel.send_bytes(json.dumps([*result, ml_status()], allow_nan=False).encode())
            del result, operation, args


class _Worker:
    def __init__(self, options):
        self.options = options
        self.status = None
        self.channel, child = _context.Pipe()
        self.process = _context.Process(target=_serve, args=(child, options), daemon=True)
        try:
            self.process.start()
        finally:
            child.close()

    def exchange(self, operation, args):
        self.channel.send((operation, args))
        # Never unpickle a reply from the process parsing untrusted input.
        code, value, self.status = json.loads(self.channel.recv_bytes())
        return code, value

    def close(self):
        if self.process.is_alive():
            self.process.kill()
        self.process.join()
        self.channel.close()
        self.process.close()


def worker_status():
    options = _options()
    with _lock:
        for worker in _idle:
            if worker.options == options and worker.process.is_alive() and worker.status.get("status") == "loaded":
                return worker.status
    return None


@atexit.register
def close_workers():
    with _lock:
        while _idle:
            _idle.pop().close()


async def run_scan(operation, *args, repository=False):
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "Analysis capacity reached.", headers={"Retry-After": "2"})
    worker = None
    try:
        options = _options()
        timeout = settings.repository_timeout_seconds if repository else settings.analysis_timeout_seconds
        async with asyncio.timeout(timeout):
            with _lock:
                if _idle:
                    worker = _idle.pop()
            if worker and (worker.options != options or not worker.process.is_alive()):
                worker.close()
                worker = None
            if worker is None:
                worker = _Worker(options)
            status, value = await asyncio.to_thread(worker.exchange, operation, args)
        with _lock:
            _idle.append(worker)
            worker = None
        if status != 200:
            raise HTTPException(status, value)
        return value
    except TimeoutError as error:
        raise HTTPException(504, "Analysis timed out.") from error
    except HTTPException:
        raise
    except Exception as error:
        raise internal_error(error, "Analysis") from error
    finally:
        # On timeout, cancellation or a broken pipe, reap before readmission.
        if worker is not None:
            worker.close()
        _slots.release()
