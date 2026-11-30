"""Outbound URL validation helpers to prevent SSRF and credential leakage."""
import ipaddress
import os
import socket
from urllib.parse import urlparse


_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
}


def _allow_private_urls() -> bool:
    return os.getenv("ALLOW_PRIVATE_URLS", "false").lower() in ("true", "1", "yes")


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool | None = None,
    allowed_hosts: tuple[str, ...] | None = None,
    require_https: bool = False,
) -> str:
    """Validate an outbound URL before issuing a server-side HTTP request.

    Raises ValueError if the URL uses an unsupported scheme, violates an
    explicit host allowlist, or resolves to a loopback/private/link-local
    address when private URLs are disallowed.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("URL is required")

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    allowed_schemes = ("https",) if require_https else ("http", "https")
    if scheme not in allowed_schemes:
        raise ValueError(
            "URL must use https://" if require_https else "URL must use http:// or https://"
        )

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("URL must include a valid host")

    if allowed_hosts is not None:
        normalized_hosts = tuple(h.lower().rstrip(".") for h in allowed_hosts)
        if not any(host == h or host.endswith(f".{h}") for h in normalized_hosts):
            raise ValueError(f"Host '{host}' is not allowed for this service")
        return raw

    if allow_private is None:
        allow_private = _allow_private_urls()
    if allow_private:
        return raw

    if host in _BLOCKED_HOSTNAMES or host.endswith(".localhost") or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("Requests to local or internal hosts are blocked")

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if _is_blocked_ip(host):
            raise ValueError("Requests to private, loopback, or link-local IP addresses are blocked")
        return raw

    # DNS resolution check to catch hostnames pointing to private/metadata IPs
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve host '{host}': {e}") from e

    resolved_ips = {info[4][0] for info in infos if info and info[4]}
    if not resolved_ips:
        raise ValueError(f"Could not resolve host '{host}'")

    for ip_str in resolved_ips:
        if _is_blocked_ip(ip_str):
            raise ValueError("Requests to hosts resolving to private, loopback, or link-local IPs are blocked")

    return raw
