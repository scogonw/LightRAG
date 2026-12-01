"""Keep a request to one organization: the ``X-Org-Id`` it names.

A request is org-scoped when it names an organization: a Scogo-token caller
always does (the org it was verified for), an API-key caller does when it sends
``X-Org-Id``. Without one, API-key callers keep server-wide access as before.

Documents have one owner (``org_id`` on the doc-status record). Entities and
relations do not: there is one node per entity name, merged from every
document that mentions it, whatever its org. Each source document leaves an
entry in ``metadata``, and the top-level ``org_id`` is whichever org wrote last.
So a graph record *belongs* to an org when any entry is that org's, and is
*exclusively* that org's only when every entry is. Changing or deleting a
record another org also draws on would change that org's graph, so writes
need exclusive ownership.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request, status

from lightrag.api.scogo_auth import scogo_principal


def request_org_id(request: Request) -> str | None:
    """The organization a request is scoped to, or None for server-wide access."""
    principal = scogo_principal(request)
    if principal is not None:
        return principal.org_id
    org_id = (request.headers.get("X-Org-Id") or "").strip()
    return org_id or None


def refuse_org_scoped(request: Request, what: str) -> None:
    """Reject an org-scoped call to a route that acts on the whole server.

    Sending ``X-Org-Id`` means "only my organization"; running the server-wide
    operation anyway would silently affect every organization.
    """
    if request_org_id(request) is not None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"{what} acts on every organization on this server and cannot be "
            "limited to one. Call it without X-Org-Id, with the service API key.",
        )


def refuse_token_filters(request: Request, metadata_filter: Any) -> None:
    """Refuse a caller-supplied knowledgebase filter from a Scogo-token caller.

    ``metadata_filter`` selects documents by knowledgebase and access level,
    and its agent, team and user paths match without the organization. API-key
    callers (Scogo's backend) compute it from their own records; a signed-in
    browser could put any knowledgebase id in it. Without one, a query is
    limited to the verified organization's documents.
    """
    if scogo_principal(request) is not None and metadata_filter:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "metadata_filter cannot be sent with a user access token; the query "
            "is already limited to your organisation's documents.",
        )


def record_org(record: Any) -> str:
    """The owner of a single-owner record (doc status, full doc), or ''."""
    if isinstance(record, dict):
        value = record.get("org_id")
    else:
        value = getattr(record, "org_id", None)
    return value if isinstance(value, str) else ""


def _entries(record: dict) -> list[dict]:
    meta = record.get("metadata")
    if isinstance(meta, dict):
        return [meta]
    if isinstance(meta, list):
        return [entry for entry in meta if isinstance(entry, dict)]
    return []


def source_orgs(record: dict | None) -> set[str]:
    """Every organization a graph record draws on.

    An entry without its own ``org_id`` (written before entries carried one)
    counts as the record's top-level org, as the query filter treats it.
    """
    if not record:
        return set()
    top = record_org(record)
    orgs = {entry.get("org_id") or top for entry in _entries(record)}
    if not orgs and top:
        orgs = {top}
    return {org for org in orgs if org}


def belongs_to_org(record: dict | None, org_id: str) -> bool:
    return org_id in source_orgs(record)


def exclusively_org(record: dict | None, org_id: str) -> bool:
    """True when the record draws on this organization and no other."""
    return source_orgs(record) == {org_id}
