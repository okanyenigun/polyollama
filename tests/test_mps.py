import os
import shutil
import subprocess
import time

import pytest

from polyollama import MPSContext


class FakeMPSControl:
    """Stand-in for the nvidia-cuda-mps-control executable."""

    def __init__(self):
        self.calls = []
        self.running = False
        self.daemon_returncode = 0

    def run(self, args, **kwargs):
        self.calls.append((args, kwargs))
        if "-d" in args:
            code = self.daemon_returncode
        elif kwargs["input"] == "quit\n":
            code = 0
        else:
            code = 0 if self.running else 1
        return subprocess.CompletedProcess(args, code, stdout="", stderr="no GPU")

    @property
    def daemon_starts(self):
        return [kwargs for args, kwargs in self.calls if "-d" in args]

    @property
    def inputs(self):
        return [kwargs.get("input") for _, kwargs in self.calls]


@pytest.fixture
def control(monkeypatch):
    fake = FakeMPSControl()
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    for key in list(os.environ):
        if key.startswith("CUDA_"):
            del os.environ[key]
    return fake


@pytest.fixture
def make_context(tmp_path):
    def make(**kwargs):
        return MPSContext(
            pipe_dir=str(tmp_path / "pipe"), log_dir=str(tmp_path / "log"), **kwargs
        )

    return make


@pytest.mark.parametrize("path, expected", [("/usr/bin/x", True), (None, False)])
def test_is_available(monkeypatch, path, expected):
    monkeypatch.setattr(shutil, "which", lambda name: path)

    assert MPSContext.is_available() is expected


@pytest.mark.parametrize("running", [True, False])
def test_is_running(control, running):
    control.running = running

    assert MPSContext.is_running() is running


def test_start_requires_executable(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="not found in PATH"):
        MPSContext().start()


def test_start_launches_daemon_and_exports_env(control, make_context, tmp_path):
    make_context(gpu_id=1).start()

    (daemon,) = control.daemon_starts
    assert daemon["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path / "pipe")
    assert os.environ["CUDA_MPS_LOG_DIRECTORY"] == str(tmp_path / "log")
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in os.environ
    assert (tmp_path / "pipe").is_dir()
    assert (tmp_path / "log").is_dir()


def test_thread_percentage_is_exported(control, make_context):
    make_context(thread_percentage=50).start()

    (daemon,) = control.daemon_starts
    assert daemon["env"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "50"
    assert os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "50"


def test_start_failure_raises(control, make_context):
    control.daemon_returncode = 1

    with pytest.raises(RuntimeError, match="no GPU"):
        make_context().start()

    assert "CUDA_MPS_PIPE_DIRECTORY" not in os.environ


def test_context_manager_quits_daemon_and_cleans_env(control, make_context):
    with make_context(thread_percentage=50):
        assert "CUDA_MPS_PIPE_DIRECTORY" in os.environ

    assert control.inputs[-1] == "quit\n"
    assert not any(key.startswith("CUDA_MPS_") for key in os.environ)


def test_running_daemon_is_reused_and_left_running(control, make_context):
    control.running = True

    with make_context():
        assert "CUDA_MPS_PIPE_DIRECTORY" in os.environ

    assert not control.daemon_starts
    assert "quit\n" not in control.inputs


def test_stop_without_start_does_nothing(control, make_context):
    make_context().stop()

    assert not control.calls


def test_is_running_sends_a_valid_command(control):
    MPSContext.is_running()

    assert control.inputs == ["get_default_active_thread_percentage\n"]
