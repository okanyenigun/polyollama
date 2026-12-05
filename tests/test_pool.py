import asyncio
import time

import pytest

from polyollama import OllamaPool, OllamaServer

PORTS = [11435, 11436, 11437]


def test_urls_follow_ports():
    assert OllamaPool(ports=PORTS).urls == [f"http://127.0.0.1:{p}" for p in PORTS]


def test_options_are_passed_to_servers():
    pool = OllamaPool(ports=PORTS, host="0.0.0.0", num_parallel=4, num_ctx=2048)

    for server in pool.servers:
        assert (server.host, server.num_parallel, server.num_ctx) == (
            "0.0.0.0",
            4,
            2048,
        )


def test_servers_returns_a_copy():
    pool = OllamaPool(ports=PORTS)
    pool.servers.clear()

    assert len(pool.servers) == len(PORTS)


def test_context_manager_starts_and_stops_all(spawned, ready):
    with OllamaPool(ports=PORTS) as pool:
        assert all(server.is_running for server in pool.servers)

    assert len(spawned) == len(PORTS)
    assert all(process.terminated for process in spawned)


def test_start_async_starts_all(spawned, ready):
    pool = OllamaPool(ports=PORTS)

    assert asyncio.run(pool.start_async()) is pool

    assert all(server.is_running for server in pool.servers)
    pool.stop()
    assert not any(server.is_running for server in pool.servers)


def fail_on_port(monkeypatch, port, delay_others=0):
    """Make one server fail to start, optionally while the others are still busy."""
    original_start = OllamaServer.start

    def start(server):
        if server.port == port:
            raise RuntimeError("boom")
        time.sleep(delay_others)
        return original_start(server)

    monkeypatch.setattr(OllamaServer, "start", start)


def test_failed_start_stops_started_servers(spawned, ready, monkeypatch):
    fail_on_port(monkeypatch, PORTS[-1])

    with pytest.raises(RuntimeError, match="boom"), OllamaPool(ports=PORTS):
        pass

    assert len(spawned) == 2
    assert all(process.terminated for process in spawned)


def test_failed_start_async_waits_then_stops_all(spawned, ready, monkeypatch):
    fail_on_port(monkeypatch, PORTS[0], delay_others=0.05)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(OllamaPool(ports=PORTS).start_async())

    assert len(spawned) == 2
    assert all(process.terminated for process in spawned)


def test_cancelled_start_async_stops_all(spawned, ready, monkeypatch):
    original_start = OllamaServer.start

    def slow_start(server):
        time.sleep(0.05)
        return original_start(server)

    monkeypatch.setattr(OllamaServer, "start", slow_start)

    async def main():
        pool = OllamaPool(ports=PORTS)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(pool.start_async(), timeout=0.01)

    asyncio.run(main())

    assert len(spawned) == len(PORTS)
    assert all(process.terminated for process in spawned)
