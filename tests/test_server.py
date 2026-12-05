import contextlib
import os
import socket
import urllib.error
import urllib.request

import pytest

from polyollama import OllamaServer

# Captured at import time, before the sandbox fixture replaces it
ENSURE_PORT_FREE = OllamaServer._ensure_port_free


@pytest.fixture
def port_check(monkeypatch):
    monkeypatch.setattr(OllamaServer, "_ensure_port_free", ENSURE_PORT_FREE)


@pytest.fixture
def listener():
    """A loopback socket that some other program is listening on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        yield sock


def test_start_refuses_a_taken_port(port_check, listener, spawned):
    server = OllamaServer(port=listener.getsockname()[1])

    with pytest.raises(RuntimeError, match="is not available"):
        server.start()

    assert not spawned
    assert not server.is_running


def test_start_accepts_a_free_port(port_check, listener, spawned, ready):
    port = listener.getsockname()[1]
    listener.close()

    assert OllamaServer(port=port).start().is_running


def test_start_on_a_running_server_skips_the_port_check(spawned, ready, monkeypatch):
    server = OllamaServer(port=11435).start()
    monkeypatch.setattr(
        OllamaServer, "_ensure_port_free", lambda self: pytest.fail("port checked")
    )

    server.start()

    assert len(spawned) == 1


def test_url():
    assert OllamaServer(port=11435).url == "http://127.0.0.1:11435"
    assert OllamaServer(port=1, host="0.0.0.0").url == "http://0.0.0.0:1"
    assert OllamaServer.server_url(11436) == "http://127.0.0.1:11436"


def test_not_running_before_start():
    assert not OllamaServer(port=11435).is_running


def test_start_spawns_ollama_serve(spawned, ready):
    os.environ.pop("OLLAMA_HOST", None)

    server = OllamaServer(port=11435, num_parallel=3).start()

    assert server.is_running
    (process,) = spawned
    assert process.args == ["ollama", "serve"]
    assert process.kwargs["env"]["OLLAMA_HOST"] == "127.0.0.1:11435"
    assert process.kwargs["env"]["OLLAMA_NUM_PARALLEL"] == "3"
    assert "OLLAMA_HOST" not in os.environ


def test_start_is_idempotent(spawned, ready):
    server = OllamaServer(port=11435)
    server.start()
    server.start()

    assert len(spawned) == 1


def test_start_retries_until_ready(spawned, monkeypatch):
    attempts = []

    def urlopen(url, timeout):
        attempts.append(url)
        if len(attempts) < 3:
            raise urllib.error.URLError("not yet")
        return contextlib.nullcontext()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    OllamaServer(port=11435, poll_interval=0).start()

    assert attempts == ["http://127.0.0.1:11435/api/tags"] * 3


def test_start_fails_if_process_exits(spawned, monkeypatch):
    def urlopen(url, timeout):
        spawned[0].returncode = 1
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        OllamaServer(port=11435, poll_interval=0).start()


def test_start_timeout_terminates_process(spawned):
    server = OllamaServer(port=11435, startup_timeout=0)

    with pytest.raises(TimeoutError, match="did not become ready"):
        server.start()

    assert spawned[0].terminated
    assert not server.is_running


def test_interrupted_start_terminates_process(spawned, monkeypatch):
    def urlopen(url, timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    with pytest.raises(KeyboardInterrupt):
        OllamaServer(port=11435).start()

    assert spawned[0].terminated


def test_stop_terminates_process(spawned, ready):
    server = OllamaServer(port=11435).start()

    server.stop()
    server.stop()

    assert spawned[0].terminated
    assert not spawned[0].killed
    assert not server.is_running


def test_stop_kills_process_that_does_not_exit(spawned, ready):
    server = OllamaServer(port=11435).start()
    spawned[0].hangs_on_wait = True

    server.stop()

    assert spawned[0].killed


def test_context_manager_stops_on_error(spawned, ready):
    with pytest.raises(KeyError), OllamaServer(port=11435):
        raise KeyError("boom")

    assert spawned[0].terminated


def test_num_ctx_is_passed_to_ollama(spawned, ready):
    OllamaServer(port=11435, num_ctx=2048).start()

    assert spawned[0].kwargs["env"]["OLLAMA_CONTEXT_LENGTH"] == "2048"


def test_context_length_is_inherited_without_num_ctx(spawned, ready):
    os.environ["OLLAMA_CONTEXT_LENGTH"] = "8192"

    OllamaServer(port=11435).start()

    assert spawned[0].kwargs["env"]["OLLAMA_CONTEXT_LENGTH"] == "8192"
