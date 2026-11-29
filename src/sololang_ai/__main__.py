"""Starts the service in production: `python -m sololang_ai`.

Hosts such as Railway tell the service which port to use in the PORT environment variable, and the
sololang-server reaches this service over the host's private network, which may hand out IPv4 or
IPv6 addresses. Uvicorn's own `--host ::` listens on IPv6 only, so this opens one socket that
accepts both, and gives it to uvicorn. For local development, keep using `uvicorn ... --reload`
as the README says.
"""

import os
import socket

import uvicorn

from .main import create_app

DEFAULT_PORT = 8000


def listening_socket(port: int) -> socket.socket:
    """A socket on all interfaces that accepts both IPv4 and IPv6 connections where the machine
    supports it, and IPv4 only where it does not."""
    if socket.has_dualstack_ipv6():
        return socket.create_server(("::", port), family=socket.AF_INET6, dualstack_ipv6=True)
    return socket.create_server(("0.0.0.0", port))


def main() -> None:
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    server = uvicorn.Server(uvicorn.Config(create_app()))
    server.run(sockets=[listening_socket(port)])


if __name__ == "__main__":
    main()
