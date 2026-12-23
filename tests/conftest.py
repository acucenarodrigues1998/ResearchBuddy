import socket

import pytest

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    """Fail any test that tries to leave this machine, even if the code hides the error."""
    attempts = []

    def guard(original, get_host):
        def guarded(*args, **kwargs):
            host = get_host(*args)
            if host is not None and host not in LOCAL_HOSTS:
                attempts.append(host)
                raise OSError(f"Network access blocked in tests: {host}")
            return original(*args, **kwargs)
        return guarded

    def address_host(sock, address):
        return address[0] if isinstance(address, tuple) else None  # Unix sockets use a path

    monkeypatch.setattr(socket, "getaddrinfo", guard(socket.getaddrinfo, lambda host, *args: host))
    for method in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, method, guard(getattr(socket.socket, method), address_host))
    yield attempts
    assert not attempts, f"The test tried to access the network: {attempts}"


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    """Keep the reports and run records of the tests out of the real transcript_runs/ folder."""
    from scripts import run_records, transcripts

    folder = tmp_path / "transcript_runs"
    monkeypatch.setattr(run_records, "RUNS_DIR", folder)
    monkeypatch.setattr(transcripts, "RUNS_DIR", folder)
    return folder
