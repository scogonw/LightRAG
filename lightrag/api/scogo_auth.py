"""Sign-in with a Scogo access token, next to the shared API key.

Scogo's web app calls this server with the signed-in user's own access token
(the Zitadel token it sends to iceberg-api) instead of the shared ``X-API-Key``.
LightRAG does not check that token itself: it asks iceberg-api for the caller's
profile with it, which validates it against Zitadel and lists the caller's
organizations and roles. The caller must hold an allowed role in the
organization named by ``X-Org-Id``.

One server is shared by several organizations. A token opens only the
read routes in ``SCOGO_TOKEN_ROUTES``, each of which keeps to ``X-Org-Id``;
writes and server-wide operations stay API-key only.

Configuration (environment):

- ``SCOGO_AUTH_PROFILE_URL``: iceberg-api ``…/v1/users/profile/me``. Unset
  turns token sign-in off.
- ``SCOGO_AUTH_ROLES``: comma-separated roles allowed, default ``OWNER,ADMIN``.
- ``SCOGO_AUTH_ALLOWED_ORG_IDS``: comma-separated organizations this server
  serves; empty means any. A dedicated customer server sets its own org here.
- ``SCOGO_AUTH_CACHE_TTL_SECONDS``: how long a verified token and org pair is
  reused, default 60. ``0`` disables the cache.
- ``SCOGO_AUTH_TIMEOUT_SECONDS``: iceberg-api request timeout, default 5.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import HTTPException, Request, status

logger = logging.getLogger("lightrag")

# (method, route template) a Scogo token may call. Each one keeps to X-Org-Id
# (see org_scope). Writes (upload, delete, graph edits) are scoped too but stay
# API-key only: Scogo makes them through its own resource records, and a direct
# write from a signed-in browser would leave those records out of step.
SCOGO_TOKEN_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/graphs/by_org"),
        ("GET", "/graphs"),
        ("GET", "/graph/label/list"),
        ("GET", "/graph/label/popular"),
        ("GET", "/graph/label/search"),
        ("GET", "/graph/entity/exists"),
        ("GET", "/graph/org/list"),
        ("GET", "/documents"),
        ("POST", "/documents/paginated"),
        ("GET", "/documents/status_counts"),
        ("GET", "/documents/pipeline_status"),
        ("GET", "/documents/health"),
        ("GET", "/documents/track_status/{track_id}"),
        ("GET", "/documents/deletion_status/{doc_id}"),
        ("GET", "/documents/{doc_id}"),
        ("POST", "/query"),
        ("POST", "/query/stream"),
        ("POST", "/query/data"),
    }
)

_MAX_CACHE_ENTRIES = 2048


@dataclass(frozen=True)
class ScogoPrincipal:
    """A signed-in Scogo user acting in one organization."""

    user_id: str
    org_id: str
    role: str


def _split(value: str | None) -> frozenset[str]:
    return frozenset(item.strip() for item in (value or "").split(",") if item.strip())


class ScogoTokenVerifier:
    """Verifies a Scogo access token for one organization through iceberg-api."""

    def __init__(
        self,
        profile_url: str | None,
        roles: frozenset[str] = frozenset({"OWNER", "ADMIN"}),
        allowed_org_ids: frozenset[str] = frozenset(),
        cache_ttl_seconds: float = 60.0,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.profile_url = (profile_url or "").strip() or None
        self.roles = frozenset(role.upper() for role in roles)
        self.allowed_org_ids = allowed_org_ids
        self.cache_ttl_seconds = max(0.0, cache_ttl_seconds)
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self._cache: OrderedDict[str, tuple[float, ScogoPrincipal]] = OrderedDict()

    @classmethod
    def from_env(cls) -> ScogoTokenVerifier:
        return cls(
            profile_url=os.getenv("SCOGO_AUTH_PROFILE_URL"),
            roles=_split(os.getenv("SCOGO_AUTH_ROLES"))
            or frozenset({"OWNER", "ADMIN"}),
            allowed_org_ids=_split(os.getenv("SCOGO_AUTH_ALLOWED_ORG_IDS")),
            cache_ttl_seconds=float(os.getenv("SCOGO_AUTH_CACHE_TTL_SECONDS", "60")),
            timeout_seconds=float(os.getenv("SCOGO_AUTH_TIMEOUT_SECONDS", "5")),
        )

    @property
    def enabled(self) -> bool:
        return self.profile_url is not None

    async def verify(self, token: str, org_id: str) -> ScogoPrincipal:
        """Return the caller in ``org_id``, or raise 401/403/503.

        401: iceberg-api rejected the token. 403: the caller is not in the org
        with an allowed role, or this server does not serve the org. 503:
        iceberg-api could not answer, so the request fails closed.
        """
        if not self.enabled:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "Invalid token. Please login again."
            )
        if self.allowed_org_ids and org_id not in self.allowed_org_ids:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "This knowledge graph does not serve the organization.",
            )

        # The token is never stored or logged: the cache is keyed by its hash.
        key = hashlib.sha256(f"{org_id}\0{token}".encode()).hexdigest()
        cached = self._cache.get(key)
        now = time.monotonic()
        if cached and cached[0] > now:
            self._cache.move_to_end(key)
            return cached[1]

        profile = await self._fetch_profile(token)
        principal = self._principal_in_org(profile, org_id)

        if self.cache_ttl_seconds:
            self._cache[key] = (now + self.cache_ttl_seconds, principal)
            self._cache.move_to_end(key)
            while len(self._cache) > _MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return principal

    async def _fetch_profile(self, token: str) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds, transport=self._transport
            ) as client:
                response = await client.get(
                    self.profile_url,  # type: ignore[arg-type]
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/json",
                    },
                )
        except httpx.HTTPError as error:
            logger.warning(
                "Scogo sign-in: profile request failed: %s", type(error).__name__
            )
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Sign-in service unavailable."
            ) from error

        if response.status_code == status.HTTP_401_UNAUTHORIZED:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "Invalid token. Please login again."
            )
        if response.status_code >= 500:
            logger.warning("Scogo sign-in: profile returned %s", response.status_code)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Sign-in service unavailable."
            )
        if response.status_code != status.HTTP_200_OK:
            # iceberg-api answers 400/404 for a deleted user and similar; none is a sign-in.
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "Invalid token. Please login again."
            )
        try:
            body = response.json()
        except ValueError as error:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Sign-in service unavailable."
            ) from error
        return body if isinstance(body, dict) else {}

    def _principal_in_org(self, profile: dict[str, Any], org_id: str) -> ScogoPrincipal:
        user = profile.get("user") if isinstance(profile.get("user"), dict) else {}
        user_id = str(user.get("id") or "")
        organizations = profile.get("organizations")
        for organization in organizations if isinstance(organizations, list) else []:
            if not isinstance(organization, dict) or organization.get("id") != org_id:
                continue
            role = str(organization.get("role") or "").upper()
            if user_id and role in self.roles:
                return ScogoPrincipal(user_id=user_id, org_id=org_id, role=role)
            break
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "You do not have access to this organization's knowledge graph.",
        )


scogo_verifier = ScogoTokenVerifier.from_env()


def looks_like_lightrag_token(token: str, algorithm: str) -> bool:
    """Whether ``token`` is shaped like one this server signs (a JWT with its algorithm).

    A Scogo token is opaque or signed with another algorithm, so it is sent to
    iceberg-api instead of LightRAG's own JWT check, which would reject it.
    """
    import jwt

    try:
        return jwt.get_unverified_header(token).get("alg") == algorithm
    except jwt.PyJWTError:
        return False


async def authorize_scogo_token(
    request: Request, token: str, verifier: ScogoTokenVerifier
) -> ScogoPrincipal:
    """Sign a request in with a Scogo token, or raise. Sets ``request.state.scogo_principal``."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if (request.method.upper(), route_path) not in SCOGO_TOKEN_ROUTES:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "This endpoint needs the service API key."
        )

    org_id = (request.headers.get("X-Org-Id") or "").strip()
    if not org_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "X-Org-Id header is required.")

    principal = await verifier.verify(token, org_id)
    request.state.scogo_principal = principal
    return principal


def scogo_principal(request: Request) -> ScogoPrincipal | None:
    """The Scogo user a request was signed in as, if it used a Scogo token."""
    principal = getattr(request.state, "scogo_principal", None)
    return principal if isinstance(principal, ScogoPrincipal) else None
