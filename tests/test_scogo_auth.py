"""Offline coverage for signing in with a Scogo access token (SIA-793).

Scogo's web app calls this server with the user's own access token instead of
the shared API key. iceberg-api verifies the token (mocked here with
httpx.MockTransport). The token opens only the org-scoped routes, and only for
an owner or admin of the X-Org-Id organization.
"""

import sys
import tempfile
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.argv = sys.argv[:1]

import httpx  # noqa: E402
from fastapi import APIRouter, Depends, FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from lightrag.api import scogo_auth  # noqa: E402
from lightrag.api.routers import document_routes  # noqa: E402
from lightrag.api.routers.document_routes import create_document_routes  # noqa: E402
from lightrag.api.scogo_auth import ScogoTokenVerifier  # noqa: E402
from lightrag.api.utils_api import get_combined_auth_dependency  # noqa: E402
from lightrag.base import DocStatus  # noqa: E402
from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage  # noqa: E402
from lightrag.kg.shared_storage import initialize_share_data  # noqa: E402

pytestmark = pytest.mark.offline

API_KEY = "svc-key"
PROFILE_URL = "http://iceberg-api.test/v1/users/profile/me"
ADMIN_TOKEN = "opaque-admin-token"
MEMBER_TOKEN = "opaque-member-token"


class Profiles:
    """Stands in for iceberg-api's GET /v1/users/profile/me."""

    def __init__(self):
        self.calls = 0
        self.status = 200
        self.raise_error = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.raise_error:
            raise httpx.ConnectError("down", request=request)
        if self.status != 200:
            return httpx.Response(self.status, json={"message": "nope"})
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        roles = {ADMIN_TOKEN: "ADMIN", MEMBER_TOKEN: "MEMBER"}
        if token not in roles:
            return httpx.Response(401, json={"message": "Unauthorized"})
        return httpx.Response(
            200,
            json={
                "user": {"id": f"user_{roles[token].lower()}"},
                "organizations": [
                    {"id": "org_a", "name": "A", "role": roles[token]},
                    {"id": "org_c", "name": "C", "role": "OWNER"},
                ],
            },
        )


@pytest.fixture
def profiles():
    return Profiles()


def make_verifier(profiles, **overrides):
    options = {
        "profile_url": PROFILE_URL,
        "transport": httpx.MockTransport(profiles.handler),
    }
    options.update(overrides)
    return ScogoTokenVerifier(**options)


@pytest.fixture
def client(monkeypatch, profiles):
    """Stub routes with the real auth dependency, on the real route templates."""
    monkeypatch.setattr(scogo_auth, "scogo_verifier", make_verifier(profiles))
    auth = Depends(get_combined_auth_dependency(API_KEY))
    app = FastAPI()

    @app.get("/graphs/by_org", dependencies=[auth])
    async def by_org():
        return {"ok": True}

    @app.post("/documents/paginated", dependencies=[auth])
    async def paginated():
        return {"ok": True}

    @app.post("/query", dependencies=[auth])
    async def query():
        return {"ok": True}

    @app.post("/documents/scan", dependencies=[auth])
    async def scan():
        return {"ok": True}

    @app.delete("/documents", dependencies=[auth])
    async def clear():
        return {"ok": True}

    @app.get("/graph/label/list", dependencies=[auth])
    async def labels():
        return {"ok": True}

    @app.get("/documents/health", dependencies=[auth])
    async def health():
        return {"ok": True}

    @app.delete("/documents/delete_document", dependencies=[auth])
    async def delete_document():
        return {"ok": True}

    return TestClient(app)


def bearer(token, org="org_a"):
    headers = {"Authorization": f"Bearer {token}"}
    if org is not None:
        headers["X-Org-Id"] = org
    return headers


# --- sign-in through the auth dependency -------------------------------------


def test_api_key_still_works_even_with_a_foreign_bearer_token(client, profiles):
    response = client.post(
        "/documents/scan",
        headers={"X-API-Key": API_KEY, "Authorization": "Bearer junk"},
    )
    assert response.status_code == 200
    assert profiles.calls == 0


def test_admin_token_opens_the_org_scoped_routes(client):
    assert client.get("/graphs/by_org", headers=bearer(ADMIN_TOKEN)).status_code == 200
    assert (
        client.post("/documents/paginated", headers=bearer(ADMIN_TOKEN)).status_code
        == 200
    )
    assert client.post("/query", headers=bearer(ADMIN_TOKEN)).status_code == 200


def test_admin_token_opens_the_scoped_read_routes(client):
    assert client.get("/graph/label/list", headers=bearer(ADMIN_TOKEN)).status_code == 200
    assert client.get("/documents/health", headers=bearer(ADMIN_TOKEN)).status_code == 200


@pytest.mark.parametrize(
    "method,path",
    [
        ("post", "/documents/scan"),
        ("delete", "/documents"),
        ("delete", "/documents/delete_document"),
    ],
)
def test_writes_and_server_wide_routes_stay_api_key_only(client, profiles, method, path):
    response = getattr(client, method)(path, headers=bearer(ADMIN_TOKEN))
    assert response.status_code == 403
    assert profiles.calls == 0


def test_another_orgs_id_is_refused(client):
    assert (
        client.post("/query", headers=bearer(ADMIN_TOKEN, org="org_b")).status_code
        == 403
    )


def test_a_member_is_not_an_admin(client):
    assert client.post("/query", headers=bearer(MEMBER_TOKEN)).status_code == 403


def test_an_unknown_token_is_401(client):
    assert client.post("/query", headers=bearer("stolen")).status_code == 401


def test_x_org_id_is_required(client, profiles):
    assert (
        client.post("/query", headers=bearer(ADMIN_TOKEN, org=None)).status_code == 400
    )
    assert profiles.calls == 0


def test_no_credentials_is_still_refused(client):
    assert client.post("/query").status_code == 403


def test_iceberg_api_down_fails_closed_with_503(client, profiles):
    profiles.raise_error = True
    assert client.post("/query", headers=bearer(ADMIN_TOKEN)).status_code == 503
    profiles.raise_error = False
    profiles.status = 502
    assert client.post("/query", headers=bearer(ADMIN_TOKEN)).status_code == 503


def test_token_sign_in_is_off_without_a_profile_url(monkeypatch, client, profiles):
    monkeypatch.setattr(
        scogo_auth, "scogo_verifier", ScogoTokenVerifier(profile_url=None)
    )
    # Falls through to LightRAG's own JWT check, which rejects a foreign token.
    assert client.post("/query", headers=bearer(ADMIN_TOKEN)).status_code == 401
    assert profiles.calls == 0


# --- the verifier itself ----------------------------------------------------


async def test_verification_is_cached_per_token_and_org(profiles):
    verifier = make_verifier(profiles)
    first = await verifier.verify(ADMIN_TOKEN, "org_a")
    second = await verifier.verify(ADMIN_TOKEN, "org_a")
    assert first == second
    assert (first.user_id, first.org_id, first.role) == ("user_admin", "org_a", "ADMIN")
    assert profiles.calls == 1
    await verifier.verify(ADMIN_TOKEN, "org_c")
    assert profiles.calls == 2


async def test_cache_never_holds_the_raw_token(profiles):
    verifier = make_verifier(profiles)
    await verifier.verify(ADMIN_TOKEN, "org_a")
    assert all(ADMIN_TOKEN not in key for key in verifier._cache)


async def test_allowed_org_list_limits_a_dedicated_server(profiles):
    verifier = make_verifier(profiles, allowed_org_ids=frozenset({"org_c"}))
    with pytest.raises(HTTPException) as refused:
        await verifier.verify(ADMIN_TOKEN, "org_a")
    assert refused.value.status_code == 403
    assert profiles.calls == 0
    assert (await verifier.verify(ADMIN_TOKEN, "org_c")).role == "OWNER"


async def test_a_refused_lookup_is_not_cached(profiles):
    verifier = make_verifier(profiles)
    with pytest.raises(HTTPException):
        await verifier.verify(MEMBER_TOKEN, "org_a")
    with pytest.raises(HTTPException):
        await verifier.verify(MEMBER_TOKEN, "org_a")
    assert profiles.calls == 2


# --- /documents/paginated keeps to the signed-in org --------------------------


def _paginated_client(monkeypatch, profiles, doc_status):
    monkeypatch.setattr(scogo_auth, "scogo_verifier", make_verifier(profiles))
    monkeypatch.setattr(
        document_routes, "router", APIRouter(prefix="/documents", tags=["documents"])
    )
    rag = MagicMock()
    rag.doc_status = doc_status
    rag.full_docs.get_metadata_batch = AsyncMock(return_value={})
    app = FastAPI()
    app.include_router(create_document_routes(rag, MagicMock(), API_KEY))
    return TestClient(app)


def test_paginated_filters_by_the_signed_in_org(monkeypatch, profiles):
    doc_status = MagicMock()
    doc_status.get_docs_paginated = AsyncMock(return_value=([], 0))
    doc_status.get_all_status_counts = AsyncMock(return_value={"all": 0})
    client = _paginated_client(monkeypatch, profiles, doc_status)

    response = client.post("/documents/paginated", json={}, headers=bearer(ADMIN_TOKEN))
    assert response.status_code == 200
    assert doc_status.get_docs_paginated.await_args.kwargs["org_id"] == "org_a"
    assert doc_status.get_all_status_counts.await_args.kwargs["org_id"] == "org_a"


def test_paginated_for_the_api_key_follows_the_header(monkeypatch, profiles):
    doc_status = MagicMock()
    doc_status.get_docs_paginated = AsyncMock(return_value=([], 0))
    doc_status.get_all_status_counts = AsyncMock(return_value={"all": 0})
    client = _paginated_client(monkeypatch, profiles, doc_status)

    scoped = client.post(
        "/documents/paginated", json={}, headers={"X-API-Key": API_KEY, "X-Org-Id": "org_b"}
    )
    assert scoped.status_code == 200
    assert doc_status.get_docs_paginated.await_args.kwargs["org_id"] == "org_b"

    everything = client.post("/documents/paginated", json={}, headers={"X-API-Key": API_KEY})
    assert everything.status_code == 200
    assert "org_id" not in doc_status.get_docs_paginated.await_args.kwargs
    assert "org_id" not in doc_status.get_all_status_counts.await_args.kwargs


# --- JSON doc status storage org filter ---------------------------------------

NOW = "2026-01-01T00:00:00"


@pytest.fixture
async def storage():
    initialize_share_data()
    store = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": tempfile.mkdtemp()},
        embedding_func=None,
        # Its own workspace: JSON storages share in-memory data per workspace,
        # and other test modules fill "test_ws".
        workspace=f"scogo_auth_{uuid.uuid4().hex}",
    )
    await store.initialize()
    rows = {
        "a1": ("org_a", "a-report.pdf", DocStatus.PROCESSED),
        "a2": ("org_a", "a-notes.md", DocStatus.FAILED),
        "b1": ("org_b", "b-report.pdf", DocStatus.PROCESSED),
        "n1": ("", "legacy.txt", DocStatus.PROCESSED),
    }
    await store.upsert(
        {
            doc_id: {
                "content_summary": doc_id,
                "content_length": 1,
                "file_path": file_path,
                "status": status.value,
                "org_id": org_id,
                "created_at": NOW,
                "updated_at": NOW,
            }
            for doc_id, (org_id, file_path, status) in rows.items()
        }
    )
    return store


async def test_json_storage_lists_only_the_orgs_documents(storage):
    rows, total = await storage.get_docs_paginated(org_id="org_a")
    assert sorted(doc_id for doc_id, _ in rows) == ["a1", "a2"]
    assert total == 2
    rows, _ = await storage.get_docs_paginated(
        org_id="org_a", file_path_filter="report"
    )
    assert [doc_id for doc_id, _ in rows] == ["a1"]
    rows, total = await storage.get_docs_paginated()
    assert total == 4


async def test_json_storage_counts_only_the_orgs_documents(storage):
    counts = await storage.get_all_status_counts(org_id="org_a")
    assert counts["all"] == 2
    assert counts[DocStatus.PROCESSED.value] == 1
    assert counts[DocStatus.FAILED.value] == 1
    assert (await storage.get_all_status_counts())["all"] == 4
    assert (
        await storage.get_all_status_counts(org_id="org_a", file_path_filter="notes")
    )["all"] == 1


def test_opensearch_doc_status_query_adds_the_org_clause():
    from lightrag.kg.opensearch_impl import _build_doc_status_query, _org_id_clause

    assert _build_doc_status_query(None, None) == {"bool": {"must": []}}
    scoped = _build_doc_status_query(DocStatus.PROCESSED, "report", "org_a")
    assert _org_id_clause("org_a") in scoped["bool"]["must"]
    assert {"term": {"status": DocStatus.PROCESSED.value}} in scoped["bool"]["must"]


# --- query filters from a token caller (review: query filters bypass org limits) ---


def _query_client(monkeypatch, profiles):
    from lightrag.api.routers import query_routes

    monkeypatch.setattr(scogo_auth, "scogo_verifier", make_verifier(profiles))
    monkeypatch.setattr(query_routes, "router", APIRouter(tags=["query"]))
    rag = MagicMock()
    rag.aquery_data = AsyncMock(
        return_value={"status": "success", "message": "", "data": {}, "metadata": {}}
    )
    app = FastAPI()
    app.include_router(query_routes.create_query_routes(rag, API_KEY))
    return TestClient(app), rag


def test_a_token_caller_cannot_widen_a_query_with_metadata_filter(monkeypatch, profiles):
    client, rag = _query_client(monkeypatch, profiles)
    # The agent path of the knowledgebase filter matches without the org.
    widened = {"query": "what is acme", "mode": "naive", "metadata_filter": {"agent_kb_ids": ["kb_of_org_b"]}}
    response = client.post("/query/data", json=widened, headers=bearer(ADMIN_TOKEN))
    assert response.status_code == 400
    rag.aquery_data.assert_not_awaited()


def test_a_token_query_is_limited_to_the_verified_org(monkeypatch, profiles):
    client, rag = _query_client(monkeypatch, profiles)
    response = client.post("/query/data", json={"query": "what is acme", "mode": "naive"}, headers=bearer(ADMIN_TOKEN))
    assert response.status_code == 200
    param = rag.aquery_data.await_args.kwargs["param"]
    assert param.org_id == "org_a" and not param.metadata_filter


def test_the_backend_still_sends_its_own_knowledgebase_filter(monkeypatch, profiles):
    client, rag = _query_client(monkeypatch, profiles)
    body = {"query": "what is acme", "mode": "naive", "metadata_filter": {"user_id": "u", "team_kb_ids": ["kb"]}}
    response = client.post("/query/data", json=body, headers={"X-API-Key": API_KEY, "X-Org-Id": "org_a"})
    assert response.status_code == 200
    assert rag.aquery_data.await_args.kwargs["param"].metadata_filter == body["metadata_filter"]
