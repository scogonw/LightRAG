"""Offline coverage for keeping LightRAG routes to one organization (SIA-793).

A request that names an organization (``X-Org-Id``, or the org a Scogo token
was verified for) sees and changes only that organization's data. Server-wide
operations refuse such a request instead of acting on every organization.
Entities and relations are shared across organizations, so writes to them need
exclusive ownership.
"""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.argv = sys.argv[:1]

from fastapi import APIRouter, FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from lightrag.api import org_scope  # noqa: E402
from lightrag.api.routers import document_routes, graph_routes  # noqa: E402
from lightrag.api.scogo_auth import ScogoPrincipal  # noqa: E402
from lightrag.base import DeletionResult, DocProcessingStatus, DocStatus  # noqa: E402
from lightrag.kg import opensearch_audit, opensearch_impl  # noqa: E402
from lightrag.operate import _filter_records_by_kb_access  # noqa: E402

pytestmark = pytest.mark.offline

A, B = "org_a", "org_b"
NOW = "2026-01-01T00:00:00"


def org(org_id):
    return {"X-Org-Id": org_id}


def doc(org_id, status=DocStatus.PROCESSED, track_id="t1"):
    return DocProcessingStatus(
        content_summary="s",
        content_length=1,
        file_path="f.txt",
        status=status,
        created_at=NOW,
        updated_at=NOW,
        org_id=org_id,
        track_id=track_id,
    )


def node(top, *entry_orgs):
    """A graph record: top-level org (last writer) plus one entry per source."""
    return {"org_id": top, "metadata": [{"org_id": o} if o else {} for o in entry_orgs]}


# --- ownership helpers ---------------------------------------------------------


def test_source_orgs_reads_entries_and_legacy_top_level():
    assert org_scope.source_orgs(node(A, A, B)) == {A, B}
    # An entry without its own org_id counts as the record's top-level org.
    assert org_scope.source_orgs(node(B, A, None)) == {A, B}
    assert org_scope.source_orgs({"org_id": A}) == {A}
    assert org_scope.source_orgs(None) == set()


def test_shared_record_belongs_to_both_but_is_exclusive_to_neither():
    shared = node(B, A, B)
    assert org_scope.belongs_to_org(shared, A)
    assert org_scope.belongs_to_org(shared, B)
    assert not org_scope.exclusively_org(shared, A)
    assert org_scope.exclusively_org(node(A, A, A), A)
    assert not org_scope.belongs_to_org(node(B, B), A)


def test_request_org_prefers_the_verified_principal():
    def request(header=None, principal=None):
        return SimpleNamespace(
            headers={"X-Org-Id": header} if header else {},
            state=SimpleNamespace(scogo_principal=principal),
        )

    assert org_scope.request_org_id(request()) is None
    assert org_scope.request_org_id(request(header=" org_b ")) == B
    principal = ScogoPrincipal(user_id="u", org_id=A, role="ADMIN")
    assert org_scope.request_org_id(request(header=B, principal=principal)) == A


def test_org_only_query_recheck_prunes_other_orgs_entries():
    # The query path now runs this with an empty metadata_filter when only an
    # org is named: the shared entity is kept, minus the other org's entry.
    records = [node(B, A, B), node(B, B)]
    kept = _filter_records_by_kb_access(records, {}, A)
    assert len(kept) == 1
    assert kept[0]["metadata"] == [{"org_id": A}]


def test_org_only_storage_filter_matches_per_source_entries():
    clause = opensearch_impl._build_knowledgebase_filter(None, A)
    assert {"term": {"metadata.org_id.keyword": A}} in clause["bool"]["should"]
    assert opensearch_impl._org_id_clause(A) in clause["bool"]["should"]


# --- document routes -------------------------------------------------------------


@pytest.fixture
def docs(monkeypatch):
    monkeypatch.setattr(
        document_routes, "router", APIRouter(prefix="/documents", tags=["documents"])
    )
    rag = MagicMock()
    rag.doc_status.get_all_status_counts = AsyncMock(return_value={"all": 1})
    records = {"a1": {"org_id": A}, "b1": {"org_id": B}}
    rag.doc_status.get_by_id = AsyncMock(side_effect=lambda doc_id: records.get(doc_id))
    rag.aget_docs_by_track_id = AsyncMock(return_value={"a1": doc(A), "b1": doc(B)})
    rag.get_docs_by_status = AsyncMock(
        side_effect=lambda status: (
            {"a1": doc(A, status), "b1": doc(B, status)}
            if status == DocStatus.PROCESSED
            else {}
        )
    )
    rag.aclear_cache = AsyncMock()
    rag.chunk_entity_relation_graph.get_node = AsyncMock(
        side_effect=lambda name: {
            "mine": node(A, A),
            "shared": node(B, A, B),
            "theirs": node(B, B),
        }.get(name)
    )
    rag.chunk_entity_relation_graph.get_edge = AsyncMock(return_value=node(A, A, B))
    rag.adelete_by_entity = AsyncMock(
        return_value=DeletionResult(status="success", doc_id="x", message="")
    )

    pipeline = {
        "busy": True,
        "request_pending": False,
        "job_name": "Indexing other-org.pdf",
        "history_messages": ["Deleting b1 secret.pdf"],
        "latest_message": "x",
    }
    shared_storage = __import__("lightrag.kg.shared_storage", fromlist=["x"])
    monkeypatch.setattr(
        shared_storage, "get_namespace_data", AsyncMock(return_value=pipeline)
    )
    monkeypatch.setattr(
        shared_storage, "get_namespace_lock", lambda *a, **k: asyncio.Lock()
    )
    background = AsyncMock()
    monkeypatch.setattr(document_routes, "background_delete_documents", background)

    app = FastAPI()
    app.include_router(document_routes.create_document_routes(rag, MagicMock(), None))
    return SimpleNamespace(client=TestClient(app), rag=rag, background=background)


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/documents/scan", None),
        ("delete", "/documents", None),
        ("post", "/documents/reprocess_failed", None),
        ("post", "/documents/cancel_pipeline", None),
        ("post", "/documents/clear_cache", {}),
    ],
)
def test_server_wide_operations_refuse_an_org_scoped_call(docs, method, path, body):
    kwargs = {"headers": org(A)}
    if body is not None:
        kwargs["json"] = body
    response = docs.client.request(method.upper(), path, **kwargs)
    assert response.status_code == 400
    assert "every organization" in response.json()["detail"]


def test_status_counts_are_the_orgs(docs):
    assert (
        docs.client.get("/documents/status_counts", headers=org(A)).status_code == 200
    )
    assert docs.rag.doc_status.get_all_status_counts.await_args.kwargs == {"org_id": A}
    docs.client.get("/documents/status_counts")
    assert docs.rag.doc_status.get_all_status_counts.await_args.kwargs == {}


def test_track_status_lists_only_the_orgs_documents(docs):
    body = docs.client.get("/documents/track_status/t1", headers=org(A)).json()
    assert [d["id"] for d in body["documents"]] == ["a1"]
    body = docs.client.get("/documents/track_status/t1").json()
    assert sorted(d["id"] for d in body["documents"]) == ["a1", "b1"]


def test_deletion_status_hides_other_orgs_documents(docs):
    assert (
        docs.client.get("/documents/deletion_status/b1", headers=org(A)).json()[
            "deleted"
        ]
        is True
    )
    assert (
        docs.client.get("/documents/deletion_status/a1", headers=org(A)).json()[
            "deleted"
        ]
        is False
    )


def test_delete_document_refuses_a_batch_with_another_orgs_document(docs):
    response = docs.client.request(
        "DELETE",
        "/documents/delete_document",
        json={"doc_ids": ["a1", "b1"]},
        headers=org(A),
    )
    assert response.status_code == 404
    assert "b1" in response.json()["detail"]
    docs.background.assert_not_awaited()


def test_deprecated_document_list_is_the_orgs(docs):
    statuses = docs.client.get("/documents", headers=org(A)).json()["statuses"]
    assert [d["id"] for d in statuses["processed"]] == ["a1"]


def test_pipeline_status_shows_an_org_only_busy_and_its_backlog(docs):
    docs.rag.doc_status.get_all_status_counts = AsyncMock(
        return_value={
            DocStatus.PENDING.value: 2,
            DocStatus.PROCESSING.value: 1,
            "all": 9,
        }
    )
    body = docs.client.get("/documents/pipeline_status", headers=org(A)).json()
    assert body["busy"] is True
    assert body["docs"] == 3
    assert body["job_name"] == ""
    assert body["history_messages"] == []
    assert "other-org" not in str(body) and "secret" not in str(body)


def test_delete_entity_needs_exclusive_ownership(docs):
    def delete(name):
        return docs.client.request(
            "DELETE",
            "/documents/delete_entity",
            json={"entity_name": name},
            headers=org(A),
        )

    assert delete("theirs").status_code == 404
    assert delete("shared").status_code == 409
    docs.rag.adelete_by_entity.assert_not_awaited()
    assert delete("mine").status_code == 200
    docs.rag.adelete_by_entity.assert_awaited_once()


def test_delete_relation_refuses_a_shared_relation(docs):
    response = docs.client.request(
        "DELETE",
        "/documents/delete_relation",
        json={"source_entity": "x", "target_entity": "y"},
        headers=org(A),
    )
    assert response.status_code == 409


# --- graph routes ----------------------------------------------------------------


class ScopedGraph:
    def __init__(self):
        self.nodes = {
            "mine": node(A, A),
            "mine2": node(A, A),
            "shared": node(B, A, B),
            "theirs": node(B, B),
        }
        self.calls = []

    async def get_node(self, name):
        return self.nodes.get(name)

    async def has_node(self, name):
        return name in self.nodes

    async def get_edge(self, src, tgt):
        return node(A, A)

    async def get_all_labels(self, org_id=None):
        self.calls.append(("all", org_id))
        return ["mine"]

    async def get_popular_labels(self, limit=300, org_id=None):
        self.calls.append(("popular", limit, org_id))
        return ["mine"]

    async def search_labels(self, query, limit=50, org_id=None):
        self.calls.append(("search", query, limit, org_id))
        return ["mine"]


class UnscopedGraph(ScopedGraph):
    async def get_all_labels(self):
        return ["everyone"]


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(graph_routes, "router", APIRouter(tags=["graph"]))
    rag = MagicMock()
    rag.chunk_entity_relation_graph = ScopedGraph()
    for name in (
        "aedit_entity",
        "aedit_relation",
        "acreate_entity",
        "acreate_relation",
        "amerge_entities",
    ):
        setattr(rag, name, AsyncMock(return_value={}))
    rag.get_knowledge_graph = AsyncMock(return_value={"nodes": [], "edges": []})
    app = FastAPI()
    app.include_router(graph_routes.create_graph_routes(rag, None))
    return SimpleNamespace(
        client=TestClient(app), rag=rag, store=rag.chunk_entity_relation_graph
    )


def test_label_routes_pass_the_org_to_storage(graph):
    graph.client.get("/graph/label/list", headers=org(A))
    graph.client.get("/graph/label/popular?limit=5", headers=org(A))
    graph.client.get("/graph/label/search?q=mi", headers=org(A))
    assert graph.store.calls == [("all", A), ("popular", 5, A), ("search", "mi", 50, A)]


def test_a_backend_that_cannot_filter_refuses_an_org_scoped_call(graph):
    graph.rag.chunk_entity_relation_graph = UnscopedGraph()
    assert graph.client.get("/graph/label/list", headers=org(A)).status_code == 501


def test_graphs_and_org_list_keep_to_the_org(graph):
    graph.client.get("/graphs?label=*", headers=org(A))
    assert graph.rag.get_knowledge_graph.await_args.kwargs["org_id"] == A
    assert graph.client.get("/graph/org/list", headers=org(A)).json() == [A]


def test_entity_exists_only_for_the_org(graph):
    def exists(name):
        return graph.client.get(
            f"/graph/entity/exists?name={name}", headers=org(A)
        ).json()["exists"]

    assert exists("mine") and exists("shared")
    assert not exists("theirs")


def test_edit_needs_exclusive_ownership_and_cannot_change_tenancy(graph):
    def edit(name, data):
        return graph.client.post(
            "/graph/entity/edit",
            json={"entity_name": name, "updated_data": data},
            headers=org(A),
        )

    assert edit("shared", {"description": "x"}).status_code == 409
    assert edit("theirs", {"description": "x"}).status_code == 404
    assert edit("mine", {"entity_name": "theirs"}).status_code == 409
    assert (
        edit(
            "mine", {"description": "x", "org_id": B, "metadata": [], "source_id": "s"}
        ).status_code
        == 200
    )
    assert graph.rag.aedit_entity.await_args.kwargs["updated_data"] == {
        "description": "x"
    }


def test_created_records_are_stamped_with_the_org(graph):
    response = graph.client.post(
        "/graph/entity/create",
        json={"entity_name": "new", "entity_data": {"description": "d", "org_id": B}},
        headers=org(A),
    )
    assert response.status_code == 200
    data = graph.rag.acreate_entity.await_args.kwargs["entity_data"]
    assert data["org_id"] == A and data["metadata"] == [{"org_id": A}]
    # A name another organization uses is "not available", without saying whose.
    taken = graph.client.post(
        "/graph/entity/create",
        json={"entity_name": "theirs", "entity_data": {}},
        headers=org(A),
    )
    assert taken.status_code == 409 and B not in taken.text

    relation = graph.client.post(
        "/graph/relation/create",
        json={"source_entity": "mine", "target_entity": "theirs", "relation_data": {}},
        headers=org(A),
    )
    assert relation.status_code == 404


def test_merge_needs_every_entity_to_be_the_orgs(graph):
    def merge(sources, target):
        return graph.client.post(
            "/graph/entities/merge",
            json={"entities_to_change": sources, "entity_to_change_into": target},
            headers=org(A),
        )

    assert merge(["shared"], "mine").status_code == 409
    assert merge(["mine"], "theirs").status_code == 409
    graph.rag.amerge_entities.assert_not_awaited()
    assert merge(["mine2"], "mine").status_code == 200


# --- OpenSearch request bodies ---------------------------------------------------


def opensearch_graph(search_response):
    store = object.__new__(opensearch_impl.OpenSearchGraphStorage)
    store._indices_ready = True
    store._nodes_index = "g-nodes"
    store._edges_index = "g-edges"
    store._refresh_graph_indices_if_dirty = AsyncMock()
    store.client = MagicMock()
    store.client.search = AsyncMock(return_value=search_response)
    store.client.mget = AsyncMock(return_value={"docs": []})
    return store


async def test_search_labels_keeps_its_match_clauses_required_under_the_org_filter():
    store = opensearch_graph({"hits": {"hits": [{"_id": "mine"}]}})
    assert await store.search_labels("mi", 10, org_id=A) == ["mine"]
    query = store.client.search.await_args.kwargs["body"]["query"]["bool"]
    assert query["minimum_should_match"] == 1
    assert query["filter"] == [opensearch_impl._org_record_clause(A)]


async def test_popular_labels_count_only_the_orgs_relations():
    store = opensearch_graph(
        {"aggregations": {"src": {"buckets": []}, "tgt": {"buckets": []}}}
    )
    await store.get_popular_labels(5, org_id=A)
    assert store.client.search.await_args.kwargs["body"][
        "query"
    ] == opensearch_impl._org_record_clause(A)


async def test_graph_reads_filter_by_org_without_a_metadata_filter():
    store = opensearch_graph({"hits": {"hits": []}})
    await store.get_nodes_batch(["mine"], metadata_filter=None, org_id=A)
    store.client.mget.assert_not_awaited()
    must = store.client.search.await_args.kwargs["body"]["query"]["bool"]["must"]
    assert opensearch_impl._org_record_clause(A) in must


# --- health audit ----------------------------------------------------------------


class AuditClient:
    """Serves the four indices the audit scrolls, honouring ids and org queries."""

    def __init__(self, indices):
        self.indices = indices
        self.queries = []

    async def search(self, index, scroll, body):
        query = body.get("query")
        self.queries.append((index, query))
        rows = self.indices[index]
        if query and "ids" in query:
            rows = {k: v for k, v in rows.items() if k in query["ids"]["values"]}
        elif query:
            wanted = query["bool"]["should"][0]["term"]["org_id"]
            rows = {k: v for k, v in rows.items() if v.get("org_id") == wanted}
        return {
            "_scroll_id": "s",
            "hits": {"hits": [{"_id": k, "_source": v} for k, v in rows.items()]},
        }

    async def scroll(self, scroll_id, scroll):
        return {"_scroll_id": "s", "hits": {"hits": []}}


async def test_health_audit_reports_only_the_orgs_documents():
    entry = {"org_id": A, "access_level": "ORGANIZATION", "resource_id": "r"}
    client = AuditClient(
        {
            "status": {
                "a1": {
                    "org_id": A,
                    "chunks_count": 1,
                    "chunks_list": ["c1"],
                    "file_path": "a.txt",
                },
                "b1": {
                    "org_id": B,
                    "chunks_count": 1,
                    "chunks_list": ["c2"],
                    "file_path": "secret.txt",
                },
            },
            "kv": {
                "c1": {"full_doc_id": "a1", "metadata": entry, "org_id": A},
                "c2": {
                    "full_doc_id": "b1",
                    "metadata": {**entry, "org_id": B},
                    "org_id": B,
                },
            },
            "vdb": {"c1": {"metadata": entry}, "c2": {"metadata": entry}},
            "full": {
                "a1": {"metadata": {"resource_id": "ra"}},
                "b1": {"metadata": {"resource_id": "rb"}},
            },
        }
    )
    result = await opensearch_audit.audit_document_health(
        client,
        status_index="status",
        kv_index="kv",
        vdb_index="vdb",
        full_index="full",
        include_class="all",
        org_id=A,
    )
    assert result["documents"] == 1
    assert result["chunks"] == {"kv": 1, "vector": 1}
    listed = result["class_listing"]["documents"]
    assert [row["doc_id"] for row in listed] == ["a1"]
    assert "secret" not in str(result) and "rb" not in str(result)
    # Chunks and full docs are read by id, never scanned whole.
    assert all(
        query and "ids" in query for index, query in client.queries if index != "status"
    )


# --- shared graph records in an org's graph (review: shared graphs expose foreign sources) ---


def _graph(*nodes, edges=()):
    from lightrag.types import KnowledgeGraph, KnowledgeGraphEdge, KnowledgeGraphNode

    return KnowledgeGraph(
        nodes=[KnowledgeGraphNode(id=i, labels=[i], properties=p) for i, p in nodes],
        edges=[
            KnowledgeGraphEdge(id=f"{s}-{t}", type="r", source=s, target=t, properties=p)
            for s, t, p in edges
        ],
    )


def entry(org_id, resource):
    return {"org_id": org_id, "resource_id": resource, "knowledgebase_id": f"kb_{resource}"}


def test_org_graph_strips_other_orgs_sources_from_shared_nodes():
    shared = {"org_id": A, "metadata": [entry(A, "ra"), entry(B, "rb")], "description": "d"}
    view = _graph(("acme", shared)).filter_by_org(A)
    props = view.nodes[0].properties
    assert props["metadata"] == [entry(A, "ra")]
    assert "rb" not in str(props) and props["org_id"] == A


def test_org_graph_keeps_a_shared_node_another_org_wrote_last():
    shared = {"org_id": B, "metadata": [entry(A, "ra"), entry(B, "rb")]}
    view = _graph(("acme", shared)).filter_by_org(A)
    assert [n.id for n in view.nodes] == ["acme"]
    assert view.nodes[0].properties["org_id"] == A
    assert view.nodes[0].properties["metadata"] == [entry(A, "ra")]


def test_org_graph_drops_other_orgs_records_and_prunes_edges():
    theirs = {"org_id": B, "metadata": [entry(B, "rb")]}
    mine = {"org_id": A, "metadata": [entry(A, "ra")]}
    edge = {"org_id": B, "metadata": [entry(A, "ra"), entry(B, "rb")]}
    view = _graph(
        ("x", mine), ("y", mine), ("z", theirs),
        edges=[("x", "y", edge), ("x", "z", mine)],
    ).filter_by_org(A)
    assert sorted(n.id for n in view.nodes) == ["x", "y"]
    assert [(e.source, e.target) for e in view.edges] == [("x", "y")]
    assert view.edges[0].properties["metadata"] == [entry(A, "ra")]


def test_org_graph_handles_legacy_and_encoded_metadata():
    import json

    legacy = {"org_id": A, "metadata": [{"resource_id": "ra"}]}  # entry predates per-entry org_id
    encoded = {"org_id": B, "metadata": json.dumps([entry(A, "ra"), entry(B, "rb")])}
    bare = {"org_id": A}
    view = _graph(("l", legacy), ("e", encoded), ("b", bare)).filter_by_org(A)
    props = {n.id: n.properties for n in view.nodes}
    assert set(props) == {"l", "e", "b"}
    assert json.loads(props["e"]["metadata"]) == [entry(A, "ra")]
