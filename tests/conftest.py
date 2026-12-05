"""Shared fixtures. No test may start a real process or open a real connection."""

import contextlib
import os
import subprocess
import urllib.request
from unittest import mock

import pytest

from polyollama import OllamaServer


class FakeProcess:
    """Stand-in for subprocess.Popen."""

    def __init__(self, args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.hangs_on_wait = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        if self.hangs_on_wait and not self.killed:
            raise subprocess.TimeoutExpired(self.args, timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


class _BlockedPopen:
    def __init__(self, *args, **kwargs):
        raise AssertionError(f"test tried to start a real process: {args}")


def _blocked(*args, **kwargs):
    raise AssertionError(f"test tried to reach the outside world: {args}")


@pytest.fixture(autouse=True)
def isolated_env():
    """Restore os.environ after each test."""
    with mock.patch.dict(os.environ):
        yield


@pytest.fixture(autouse=True)
def sandbox(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", _BlockedPopen)
    monkeypatch.setattr(subprocess, "run", _blocked)
    monkeypatch.setattr(urllib.request, "urlopen", _blocked)
    # Results must not depend on which ports are busy on this machine
    monkeypatch.setattr(OllamaServer, "_ensure_port_free", lambda self: None)


@pytest.fixture
def spawned(monkeypatch):
    """Replace Popen with FakeProcess and collect the instances created."""
    processes = []

    def popen(args, **kwargs):
        process = FakeProcess(args, **kwargs)
        processes.append(process)
        return process

    class Popen:
        def __new__(cls, args, **kwargs):
            return popen(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    return processes


@pytest.fixture
def ready(monkeypatch):
    """Make every readiness probe succeed."""
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *args, **kwargs: contextlib.nullcontext()
    )
