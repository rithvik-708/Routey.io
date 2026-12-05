"""Gateway authentication, inbound rate limiting and SSRF protection for custom endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from .exceptions import GatewayError

# ---------------------------------------------------------------------------- authentication


def key_id(key: str) -> str:
    """Stable, non-reversible identifier for a gateway key (safe to store in telemetry)."""
    return "key_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class KeyStore:
    """Holds SHA-256 digests of gateway keys only; compares in constant time."""

    def __init__(self, inference_keys: list[str], admin_key: str):
        self._inference = [hashlib.sha256(k.encode()).digest() for k in inference_keys]
        self._admin = hashlib.sha256(admin_key.encode()).digest()

    @staticmethod
    def _match(candidate: str, digests: list[bytes]) -> bool:
        d = hashlib.sha256(candidate.encode()).digest()
        ok = False
        for ref in digests:  # no early exit: constant time w.r.t. which key matched
            ok |= hmac.compare_digest(d, ref)
        return ok

    def is_inference_key(self, key: str) -> bool:
        return self._match(key, self._inference)

    def is_admin_key(self, key: str) -> bool:
        return self._match(key, [self._admin])


def bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def unauthorized(message: str = "Invalid or missing API key. Provide 'Authorization: Bearer <key>'.") -> GatewayError:
    return GatewayError(401, message, code="invalid_api_key", error_type="authentication_error",
                        headers={"WWW-Authenticate": "Bearer"})


# ------------------------------------------------------------------------- rate limiting


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """Per-key token bucket for *inbound* requests: rejects (never sleeps) when empty.

    Single-process, in-memory (Phase 1 single-node). The clock is injectable for tests, following
    the pattern of Orco-ai's outbound RateLimiter."""

    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic, max_keys: int = 100_000):
        self.rpm = rpm
        self.capacity = float(rpm)
        self.rate = rpm / 60.0
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()
        self._max_keys = max_keys

    def check(self, key: str, rpm: int | None = None) -> float | None:
        """Consume one token. Returns None if admitted, else seconds until a token is available.

        ``rpm`` overrides the gateway default for this key (per-key limits from the database)."""
        limit = self.rpm if rpm is None else rpm
        if limit <= 0:
            return None
        capacity, rate = float(limit), limit / 60.0
        now = self._clock()
        with self._lock:
            b = self._buckets.get(key)
            if b is None:
                if len(self._buckets) >= self._max_keys:
                    self._buckets.clear()
                b = self._buckets[key] = _Bucket(capacity, now)
            b.tokens = min(capacity, b.tokens + (now - b.updated) * rate)
            b.updated = now
            if b.tokens >= 1.0:
                b.tokens -= 1.0
                return None
            return (1.0 - b.tokens) / rate


# ----------------------------------------------------------------------------- SSRF guard

# Cloud metadata endpoints: blocked unconditionally, even for trusted private-network providers.
_METADATA_HOSTS = {"metadata.google.internal", "metadata", "metadata.azure.com"}
_METADATA_IPS = {ipaddress.ip_address("169.254.169.254"), ipaddress.ip_address("169.254.170.2"),
                 ipaddress.ip_address("100.100.100.200"), ipaddress.ip_address("fd00:ec2::254")}
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


class EndpointNotAllowed(ValueError):
    pass


def _ip_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_private: bool) -> str | None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip in _METADATA_IPS:
        return "cloud metadata address"
    if ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        return "non-routable address"
    if ip.is_link_local:
        return "link-local address"
    if allow_private:
        return None
    if ip.is_loopback:
        return "loopback address"
    if ip.is_private or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT):
        return "private network address"
    if not ip.is_global:
        return "non-global address"
    return None


def validate_endpoint_url(url: str, *, allow_private: bool = False) -> tuple[str, int, str]:
    """Static checks on a custom provider base URL. Returns (host, port, scheme)."""
    try:
        parts = urlsplit(url)
    except ValueError as e:
        raise EndpointNotAllowed(f"invalid URL: {e}") from None
    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise EndpointNotAllowed("only http(s) URLs are allowed")
    if scheme == "http" and not allow_private:
        raise EndpointNotAllowed("plain http is only allowed for private-network providers; use https")
    if parts.username or parts.password:
        raise EndpointNotAllowed("credentials in the URL are not allowed; use api_key_env")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise EndpointNotAllowed("URL has no host")
    if host in _METADATA_HOSTS:
        raise EndpointNotAllowed("cloud metadata hosts are not allowed")
    if not allow_private and (host == "localhost" or host.endswith(".localhost") or host.endswith(".internal")
                              or host.endswith(".local")):
        raise EndpointNotAllowed("local hostnames are not allowed")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError:
        raise EndpointNotAllowed("invalid port") from None
    try:
        literal = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        literal = None
    if literal is not None:
        reason = _ip_blocked(literal, allow_private)
        if reason:
            raise EndpointNotAllowed(f"{reason} is not allowed")
    return host, port, scheme


Resolver = Callable[[str, int], "asyncio.Future[list[str]] | object"]


async def _default_resolve(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list({str(info[4][0]) for info in infos})


async def check_endpoint_resolves_safely(url: str, *, allow_private: bool = False, resolver=None) -> None:
    """Static checks plus DNS resolution: every resolved address must be allowed.

    Called at registration and before each request to a custom endpoint. Note: there is a small
    TOCTOU window between this lookup and the HTTP client's own lookup (DNS rebinding); see
    docs/security.md. Redirects are never followed by provider clients."""
    host, port, _ = validate_endpoint_url(url, allow_private=allow_private)
    resolve = resolver or _default_resolve
    try:
        addrs = await resolve(host, port)
    except OSError as e:
        raise EndpointNotAllowed(f"could not resolve host {host!r}: {e}") from None
    if not addrs:
        raise EndpointNotAllowed(f"host {host!r} did not resolve")
    for a in addrs:
        reason = _ip_blocked(ipaddress.ip_address(a.split("%")[0]), allow_private)
        if reason:
            raise EndpointNotAllowed(f"host {host!r} resolves to a {reason}, which is not allowed")
