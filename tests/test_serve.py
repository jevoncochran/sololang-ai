import socket
from collections.abc import Iterator

import pytest

from sololang_ai.__main__ import listening_socket


@pytest.fixture
def open_socket() -> Iterator[socket.socket]:
    sock = listening_socket(0)  # port 0: the system picks a free port
    yield sock
    sock.close()


def port_of(sock: socket.socket) -> int:
    return int(sock.getsockname()[1])


def test_accepts_ipv4_connections(open_socket: socket.socket) -> None:
    with socket.create_connection(("127.0.0.1", port_of(open_socket)), timeout=2):
        pass


@pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="this machine has no dual-stack IPv6")
def test_accepts_ipv6_connections(open_socket: socket.socket) -> None:
    with socket.create_connection(("::1", port_of(open_socket)), timeout=2):
        pass


def test_listens_on_all_interfaces(open_socket: socket.socket) -> None:
    assert open_socket.getsockname()[0] in ("::", "0.0.0.0")
