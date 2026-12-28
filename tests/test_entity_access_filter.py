"""Offline unit tests for per-entry access control on entities and relations.

Entities and relations are merged across every document they were extracted
from, so their ``metadata`` is a LIST of per-document entries. The OpenSearch
knowledgebase filter evaluates that list under ``object`` mapping, where the
``knowledgebase_id`` and ``access_level`` clauses are matched against flattened
arrays and can therefore be satisfied by *different* entries. These tests pin
the Python-side per-entry re-check that closes that gap.
"""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.offline

from lightrag.operate import (
    _chunk_meta_matches_kb_filter,
    _filter_chunks_by_kb_access,
    _filter_records_by_kb_access,
)

FIXTURE = Path(__file__).parent / "fixtures" / "entity_access_trace.json"

ORG = "org-1"
TEAM_KB = "drive-team"
USER_KB = "drive-user"
OTHER_KB = "drive-forbidden"

FILTER = {
    "user_id": "user-1",
    "agent_kb_ids": [],
    "user_kb_ids": [USER_KB],
    "team_kb_ids": [TEAM_KB],
}


def _entry(kb, access, resource="res-x"):
    return {
        "resource_id": resource,
        "knowledgebase_id": kb,
        "access_level": access,
    }


def test_cross_entry_match_is_rejected():
    """The exact shape the object-mapping bug lets through: the permitted
    knowledgebase_id comes from one entry and the permitted access_level from
    another, so neither entry on its own grants access."""
    record = {
        "entity_name": "E",
        "metadata": [
            _entry(TEAM_KB, "ONLY_ME"),  # right KB, wrong level for a team KB
            _entry(OTHER_KB, "TEAM_MEMBERS"),  # right level, forbidden KB
        ],
    }
    assert _filter_records_by_kb_access([record], FILTER, ORG) == []


def test_record_kept_when_one_entry_grants_access():
    record = {
        "entity_name": "E",
        "metadata": [_entry(OTHER_KB, "TEAM_MEMBERS"), _entry(TEAM_KB, "TEAM_MEMBERS")],
    }
    (kept,) = _filter_records_by_kb_access([record], FILTER, ORG)
    assert kept["entity_name"] == "E"


def test_inaccessible_entries_are_pruned_from_the_kept_record():
    """The kept record must not carry the resource_ids and knowledgebase_ids of
    documents the caller cannot access — those reach the API response."""
    allowed = _entry(TEAM_KB, "TEAM_MEMBERS", "res-ok")
    record = {
        "entity_name": "E",
        "metadata": [
            _entry(OTHER_KB, "TEAM_MEMBERS", "res-secret-1"),
            allowed,
            _entry(OTHER_KB, "ONLY_ME", "res-secret-2"),
        ],
    }
    (kept,) = _filter_records_by_kb_access([record], FILTER, ORG)
    assert kept["metadata"] == [allowed]


def test_input_record_is_not_mutated():
    record = {
        "entity_name": "E",
        "metadata": [_entry(OTHER_KB, "TEAM_MEMBERS"), _entry(TEAM_KB, "TEAM_MEMBERS")],
    }
    _filter_records_by_kb_access([record], FILTER, ORG)
    assert len(record["metadata"]) == 2


def test_user_owned_and_org_paths():
    user_owned = {"metadata": [_entry(USER_KB, "ONLY_ME")]}
    org_wide = {"metadata": [{**_entry(OTHER_KB, "ORGANIZATION"), "org_id": ORG}]}
    wrong_org = {"metadata": [{**_entry(OTHER_KB, "ORGANIZATION"), "org_id": "org-2"}]}

    assert len(_filter_records_by_kb_access([user_owned], FILTER, ORG)) == 1
    # Org-wide content is readable by anyone in the org, regardless of KB.
    assert len(_filter_records_by_kb_access([org_wide], FILTER, ORG)) == 1
    assert _filter_records_by_kb_access([wrong_org], FILTER, ORG) == []


def test_dict_metadata_is_preserved_as_dict():
    """Chunk-shaped (single-dict) metadata must not be turned into a list."""
    record = {"metadata": _entry(TEAM_KB, "TEAM_MEMBERS")}
    (kept,) = _filter_records_by_kb_access([record], FILTER, ORG)
    assert isinstance(kept["metadata"], dict)


def test_records_without_metadata_are_dropped():
    assert _filter_records_by_kb_access([{"entity_name": "E"}], FILTER, ORG) == []
    assert _filter_records_by_kb_access([{"metadata": None}], FILTER, ORG) == []
    assert _filter_records_by_kb_access([{"metadata": "junk"}], FILTER, ORG) == []


def test_agent_path_is_exclusive():
    """When agent_kb_ids is set, only CHAT_WIDGET entries in those KBs match."""
    agent_filter = {"agent_kb_ids": [TEAM_KB], "user_id": None}
    widget = {"metadata": [_entry(TEAM_KB, "CHAT_WIDGET")]}
    team = {"metadata": [_entry(TEAM_KB, "TEAM_MEMBERS")]}
    assert len(_filter_records_by_kb_access([widget], agent_filter, ORG)) == 1
    assert _filter_records_by_kb_access([team], agent_filter, ORG) == []


ALL_LEVELS = ["CHAT_WIDGET", "ORGANIZATION", "TEAM_MEMBERS", "ONLY_ME"]


def test_agent_path_admits_the_levels_the_caller_lists():
    """A member's query on an agent's knowledgebases: the listed levels match,
    in those knowledgebases only."""
    member = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ALL_LEVELS}
    for level in ALL_LEVELS:
        assert _chunk_meta_matches_kb_filter(_entry(TEAM_KB, level), member, ORG)
        assert not _chunk_meta_matches_kb_filter(_entry(OTHER_KB, level), member, ORG)
    some = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ["ORGANIZATION"]}
    assert _chunk_meta_matches_kb_filter(_entry(TEAM_KB, "ORGANIZATION"), some, ORG)
    assert not _chunk_meta_matches_kb_filter(_entry(TEAM_KB, "CHAT_WIDGET"), some, ORG)
    assert not _chunk_meta_matches_kb_filter(_entry(TEAM_KB, "ONLY_ME"), some, ORG)


@pytest.mark.parametrize("value", [None, [], "TEAM_MEMBERS", ["EVERYONE"], 1])
def test_agent_path_fails_closed_on_a_missing_or_malformed_level_list(value):
    agent_filter = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": value}
    assert _chunk_meta_matches_kb_filter(_entry(TEAM_KB, "CHAT_WIDGET"), agent_filter, ORG)
    for level in ALL_LEVELS[1:]:
        assert not _chunk_meta_matches_kb_filter(_entry(TEAM_KB, level), agent_filter, ORG)


def test_agent_access_levels_prune_records_entry_by_entry():
    """An entity merged from the agent's knowledgebase and another one keeps
    only the entry the query may read."""
    member = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ALL_LEVELS}
    record = {
        "entity_name": "E",
        "metadata": [_entry(TEAM_KB, "TEAM_MEMBERS"), _entry(OTHER_KB, "TEAM_MEMBERS")],
    }
    kept = _filter_records_by_kb_access([record], member, ORG)
    assert [r["metadata"] for r in kept] == [[_entry(TEAM_KB, "TEAM_MEMBERS")]]
    chunk = {"content": "c", "metadata": [_entry(TEAM_KB, "ONLY_ME")]}
    assert len(_filter_chunks_by_kb_access([chunk], member, ORG)) == 1
    assert _filter_chunks_by_kb_access([chunk], {"agent_kb_ids": [TEAM_KB]}, ORG) == []


def test_kept_chunks_carry_only_the_entries_the_query_may_read():
    """A chunk shared with a document outside the agent's knowledgebases keeps
    its content and loses that document's entry; the stored shape survives."""
    member = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ["ORGANIZATION"]}
    mine = _entry(TEAM_KB, "ORGANIZATION", "res-mine")
    private = _entry(OTHER_KB, "ONLY_ME", "res-private")
    shared = {"content": "c", "chunk_id": "c1", "metadata": [mine, private]}
    kept = _filter_chunks_by_kb_access([shared], member, ORG)
    assert kept == [{"content": "c", "chunk_id": "c1", "metadata": [mine]}]
    # The input is not modified, and a fully readable chunk is returned as it is.
    assert shared["metadata"] == [mine, private]
    whole = {"content": "d", "metadata": mine}
    assert _filter_chunks_by_kb_access([whole], member, ORG)[0] is whole
    both = {"content": "e", "metadata": [mine, _entry(TEAM_KB, "ORGANIZATION", "res-2")]}
    assert _filter_chunks_by_kb_access([both], member, ORG)[0] is both


def test_a_cross_entry_match_does_not_admit_a_chunk_on_the_agent_path():
    """The knowledgebase from one entry and the level from another: the shape
    the flattened storage filter lets through."""
    member = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ["TEAM_MEMBERS"]}
    chunk = {
        "content": "c",
        "metadata": [_entry(TEAM_KB, "ONLY_ME"), _entry(OTHER_KB, "TEAM_MEMBERS")],
    }
    assert _filter_chunks_by_kb_access([chunk], member, ORG) == []


class _FakeChunksVdb:
    cosine_better_than_threshold = 0.2

    def __init__(self, hits):
        self.hits = hits

    async def query(self, query, top_k, query_embedding=None, metadata_filter=None, org_id=None):
        return [dict(hit) for hit in self.hits]


def _vector_context(hits, metadata_filter):
    import asyncio

    from lightrag.base import QueryParam
    from lightrag.operate import _get_vector_context

    param = QueryParam(mode="naive", metadata_filter=metadata_filter, org_id=ORG)
    return asyncio.run(_get_vector_context("q", _FakeChunksVdb(hits), param))


def test_direct_vector_hits_are_rechecked_entry_by_entry_on_the_agent_path():
    mine = _entry(TEAM_KB, "TEAM_MEMBERS", "res-mine")
    hits = [
        {"id": "ok", "content": "ok", "distance": 0.9, "metadata": mine},
        # Returned by the storage filter on a cross-entry match.
        {
            "id": "cross",
            "content": "cross",
            "distance": 0.95,
            "metadata": [_entry(TEAM_KB, "ONLY_ME"), _entry(OTHER_KB, "TEAM_MEMBERS")],
        },
        {
            "id": "shared",
            "content": "shared",
            "distance": 0.8,
            "metadata": [mine, _entry(OTHER_KB, "ONLY_ME", "res-private")],
        },
        {"id": "bare", "content": "bare", "distance": 0.7},
    ]
    member = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ["TEAM_MEMBERS"]}
    chunks = _vector_context(hits, member)
    assert [c["chunk_id"] for c in chunks] == ["ok", "shared"]
    assert chunks[1]["metadata"] == [mine]


def test_direct_vector_hits_are_rechecked_on_the_team_and_user_paths_too():
    """A member with a team knowledgebase: a hit that the flattened storage
    filter admits on a cross-entry match is dropped, the rest are kept."""
    team = _entry(TEAM_KB, "TEAM_MEMBERS", "res-team")
    hits = [
        {"id": "team", "content": "team", "distance": 0.9, "metadata": team},
        {
            "id": "cross",
            "content": "cross",
            "distance": 0.95,
            "metadata": [_entry(TEAM_KB, "ONLY_ME"), _entry(OTHER_KB, "TEAM_MEMBERS")],
        },
        {"id": "mine", "content": "mine", "distance": 0.8, "metadata": _entry(USER_KB, "ONLY_ME")},
        # Org-wide access, on an entry written before entries carried the org.
        {
            "id": "org",
            "content": "org",
            "distance": 0.7,
            "org_id": ORG,
            "metadata": _entry(OTHER_KB, "ORGANIZATION"),
        },
        {"id": "other", "content": "other", "distance": 0.6, "metadata": _entry(OTHER_KB, "ONLY_ME")},
    ]
    assert [c["chunk_id"] for c in _vector_context(hits, FILTER)] == ["team", "mine", "org"]


def test_direct_vector_hits_are_left_to_the_storage_filter_without_access_rules():
    """Unfiltered and org-only queries: nothing is re-checked, and a hit
    without metadata is kept."""
    hits = [
        {"id": "a", "content": "a", "distance": 0.9, "metadata": _entry(OTHER_KB, "ONLY_ME")},
        {"id": "b", "content": "b", "distance": 0.8},
    ]
    org_only = {"user_id": None, "agent_kb_ids": [], "user_kb_ids": [], "team_kb_ids": []}
    for metadata_filter in (None, {}, org_only):
        assert [c["chunk_id"] for c in _vector_context(hits, metadata_filter)] == ["a", "b"]


def test_a_pruned_chunk_does_not_name_the_file_it_was_ingested_from_last():
    """A shared chunk stores the file name of the document ingested last. Once
    an entry is dropped that name may be the dropped document's."""
    member = {"agent_kb_ids": [TEAM_KB], "agent_access_levels": ["ORGANIZATION"]}
    mine = _entry(TEAM_KB, "ORGANIZATION", "res-mine")
    shared = {
        "content": "c",
        "file_path": "private-salaries.pdf",
        "metadata": [mine, _entry(OTHER_KB, "ONLY_ME", "res-private")],
    }
    assert _filter_chunks_by_kb_access([shared], member, ORG) == [
        {"content": "c", "file_path": "unknown_source", "metadata": [mine]}
    ]
    # Nothing dropped: the name stays. No name stored: none is added.
    whole = {"content": "d", "file_path": "handbook.pdf", "metadata": [mine]}
    assert _filter_chunks_by_kb_access([whole], member, ORG)[0]["file_path"] == "handbook.pdf"
    bare = {"content": "e", "metadata": [mine, _entry(OTHER_KB, "ONLY_ME")]}
    assert "file_path" not in _filter_chunks_by_kb_access([bare], member, ORG)[0]
    hits = [{"id": "s", "distance": 0.9, **shared}]
    assert _vector_context(hits, member)[0]["file_path"] == "unknown_source"


def test_a_pruned_record_does_not_name_the_files_of_its_removed_sources():
    """An entity's file_path joins the names of all its source documents."""
    readable = _entry(TEAM_KB, "TEAM_MEMBERS", "res-handbook")
    record = {
        "entity_name": "E",
        "file_path": "handbook.pdf<SEP>private-salaries.pdf",
        "metadata": [readable, _entry(OTHER_KB, "ONLY_ME", "res-private")],
    }
    (kept,) = _filter_records_by_kb_access([record], FILTER, ORG)
    assert kept["file_path"] == "unknown_source"
    assert kept["metadata"] == [readable]
    assert record["file_path"] == "handbook.pdf<SEP>private-salaries.pdf"
    # Every source readable: the names stay. No name stored: none is added.
    whole = {"entity_name": "F", "file_path": "handbook.pdf", "metadata": [readable]}
    assert _filter_records_by_kb_access([whole], FILTER, ORG)[0]["file_path"] == "handbook.pdf"
    bare = {"entity_name": "G", "metadata": [readable, _entry(OTHER_KB, "ONLY_ME")]}
    assert "file_path" not in _filter_records_by_kb_access([bare], FILTER, ORG)[0]


def test_agent_access_levels_do_not_touch_the_other_paths():
    widened = {**FILTER, "agent_access_levels": ALL_LEVELS}
    for kb in (TEAM_KB, USER_KB, OTHER_KB):
        for level in ALL_LEVELS:
            entry = _entry(kb, level)
            assert _chunk_meta_matches_kb_filter(
                entry, widened, ORG
            ) == _chunk_meta_matches_kb_filter(entry, FILTER, ORG)


def test_matches_chunk_filter_semantics_entry_by_entry():
    """The record filter must agree with the chunk filter on every single entry,
    so entities and chunks cannot disagree about who may read a document."""
    entries = [
        _entry(TEAM_KB, "TEAM_MEMBERS"),
        _entry(TEAM_KB, "ONLY_ME"),
        _entry(USER_KB, "ONLY_ME"),
        _entry(OTHER_KB, "ORGANIZATION"),
        _entry(OTHER_KB, "TEAM_MEMBERS"),
    ]
    for entry in entries:
        expected = _chunk_meta_matches_kb_filter(entry, FILTER, ORG)
        got = bool(_filter_records_by_kb_access([{"metadata": [entry]}], FILTER, ORG))
        assert got == expected, entry


# ---------------------------------------------------------------------------
# Grounded in a captured (pseudonymised) query response
#
# The synthetic cases above pin the logic; this one pins it against the shape
# real data takes — entities merged across hundreds of documents, metadata lists
# well over a hundred entries long, spanning far more knowledge bases than any
# one caller can read.
# ---------------------------------------------------------------------------


def test_captured_response_entries_are_pruned():
    """Replays the entity metadata a two-knowledge-base user actually received.

    Every one of the 13 entities legitimately keeps at least one accessible
    entry, so none is dropped — that is correct, not a miss. What the filter
    removes is the 770 entries belonging to knowledge bases the user has no
    access to, which were being disclosed in the query response.
    """
    fixture = json.loads(FIXTURE.read_text())
    records = fixture["entities"]
    metadata_filter = fixture["metadata_filter"]
    org_id = fixture["org_id"]

    entries_before = sum(len(r["metadata"]) for r in records)
    assert len(records) == 13
    assert entries_before == 894

    kept = _filter_records_by_kb_access(records, metadata_filter, org_id)
    entries_after = sum(len(r["metadata"]) for r in kept)

    assert len(kept) == 13
    assert entries_after == 124
    assert entries_before - entries_after == 770

    allowed_kbs = set(metadata_filter["team_kb_ids"]) | set(
        metadata_filter["user_kb_ids"]
    )
    for record in kept:
        for entry in record["metadata"]:
            assert entry["knowledgebase_id"] in allowed_kbs, entry


# ---------------------------------------------------------------------------
# OpenSearchGraphStorage.get_edges_batch / edge_degrees_batch
#
# Without these overrides the base implementations run, and they accept
# metadata_filter and org_id then ignore both — so every relation fetched by
# pair reaches the caller with no access check at all.
# ---------------------------------------------------------------------------

opensearch_impl = pytest.importorskip("lightrag.kg.opensearch_impl")


class _FakeGraphClient:
    def __init__(self, hits=(), docs=()):
        self._hits = list(hits)
        self._docs = list(docs)
        self.search_bodies = []
        self.mget_bodies = []

    async def search(self, index, body):
        self.search_bodies.append(body)
        if "aggs" in body:
            return {
                "aggregations": {
                    "source_degrees": {"buckets": [{"key": "A", "doc_count": 2}]},
                    "target_degrees": {"buckets": [{"key": "B", "doc_count": 3}]},
                }
            }
        return {"hits": {"hits": self._hits}}

    async def mget(self, index, body):
        self.mget_bodies.append(body)
        return {"docs": self._docs}


def _make_graph(client):
    g = opensearch_impl.OpenSearchGraphStorage.__new__(
        opensearch_impl.OpenSearchGraphStorage
    )
    g.client = client
    g._nodes_index = "nodes"
    g._edges_index = "edges"
    g._indices_ready = True
    g.workspace = "ws"

    async def _noop(*args, **kwargs):
        return None

    g._refresh_graph_indices_if_dirty = _noop
    return g


def _edge_hit(src, tgt, metadata):
    edge_id = opensearch_impl.compute_mdhash_id(f"{src}-{tgt}", prefix="edge-")
    return {
        "_id": edge_id,
        "_source": {
            "source_node_id": src,
            "target_node_id": tgt,
            "weight": 1.0,
            "metadata": metadata,
        },
    }


async def test_get_edges_batch_applies_the_filter():
    client = _FakeGraphClient(hits=[_edge_hit("A", "B", [_entry(TEAM_KB, "TEAM_MEMBERS")])])
    graph = _make_graph(client)

    result = await graph.get_edges_batch(
        [{"src": "A", "tgt": "B"}], metadata_filter=FILTER, org_id=ORG
    )

    assert list(result) == [("A", "B")]
    # It went through search (filtered), not the unfiltered mget path.
    assert client.mget_bodies == []
    must = client.search_bodies[0]["query"]["bool"]["must"]
    assert any("ids" in clause for clause in must)
    assert len(must) == 2, "the knowledgebase filter clause is missing"


async def test_get_edges_batch_resolves_reverse_orientation():
    """Edges are bidirectional and stored under one orientation only; a request
    for (A, B) must still find an edge indexed as B-A."""
    client = _FakeGraphClient(hits=[_edge_hit("B", "A", [_entry(TEAM_KB, "TEAM_MEMBERS")])])
    graph = _make_graph(client)

    result = await graph.get_edges_batch(
        [{"src": "A", "tgt": "B"}], metadata_filter=FILTER, org_id=ORG
    )
    assert list(result) == [("A", "B")]


async def test_get_edges_batch_without_filter_uses_mget():
    src, tgt = "A", "B"
    edge_id = opensearch_impl.compute_mdhash_id(f"{src}-{tgt}", prefix="edge-")
    client = _FakeGraphClient(
        docs=[{"found": True, "_id": edge_id, "_source": {"weight": 1.0}}]
    )
    graph = _make_graph(client)

    result = await graph.get_edges_batch([{"src": src, "tgt": tgt}])
    assert list(result) == [(src, tgt)]
    assert client.search_bodies == []


async def test_get_edges_batch_empty_input():
    graph = _make_graph(_FakeGraphClient())
    assert await graph.get_edges_batch([]) == {}


async def test_edge_degrees_batch_sums_endpoint_degrees():
    """Matches BaseGraphStorage.edge_degree: source degree + target degree."""
    graph = _make_graph(_FakeGraphClient())
    result = await graph.edge_degrees_batch(
        [("A", "B")], metadata_filter=FILTER, org_id=ORG
    )
    assert result == {("A", "B"): 5}  # 2 + 3 from the aggregation buckets


async def test_edge_degrees_batch_passes_the_filter_through():
    client = _FakeGraphClient()
    graph = _make_graph(client)
    await graph.edge_degrees_batch([("A", "B")], metadata_filter=FILTER, org_id=ORG)
    query = client.search_bodies[0]["query"]
    assert "must" in query["bool"], "filter was dropped; degrees would count unreadable edges"


def test_opensearch_overrides_the_unfiltered_base_methods():
    base = opensearch_impl.BaseGraphStorage
    impl = opensearch_impl.OpenSearchGraphStorage
    assert impl.get_edges_batch is not base.get_edges_batch
    assert impl.edge_degrees_batch is not base.edge_degrees_batch


# ---------------------------------------------------------------------------
# aquery_data must carry org_id onto the QueryParam it builds
#
# Without it the org condition is never added to the knowledgebase filter, and
# a /query/data request with no metadata_filter produces no filter at all —
# i.e. cross-org results. The omission is a single missing keyword in a large
# literal, so pin it structurally.
# ---------------------------------------------------------------------------


def test_aquery_data_copies_access_control_fields():
    import ast
    import inspect

    from lightrag.lightrag import LightRAG

    tree = ast.parse(inspect.getsource(LightRAG.aquery_data).lstrip())
    # The QueryParam copy assigned to data_param — not the signature default.
    calls = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "QueryParam"
        and any(isinstance(t, ast.Name) and t.id == "data_param" for t in node.targets)
    ]
    assert calls, "aquery_data no longer assigns a QueryParam to data_param"

    for call in calls:
        passed = {kw.arg for kw in call.keywords}
        for field in ("metadata_filter", "org_id"):
            assert field in passed, (
                f"aquery_data drops {field!r} when copying QueryParam, "
                f"which disables access-control filtering on /query/data"
            )


# ---------------------------------------------------------------------------
# Org-wide access with no knowledge-base lists
#
# The two enforcement layers keep org_id in different places: the OpenSearch
# filter matches the record's top-level org_id field, the Python check reads it
# from inside the metadata entry — where ingested entries never put it. A caller
# with no team or personal knowledge bases has only the org-wide path available,
# so getting this wrong makes every org-wide entity and relation invisible while
# chunks (filtered server-side) still come back.
# ---------------------------------------------------------------------------

ORG_ONLY_FILTER = {
    "user_id": "user-1",
    "agent_kb_ids": [],
    "user_kb_ids": [],
    "team_kb_ids": [],
}

# Exactly the shape ingestion writes — no org_id key.
STORED_ENTRY = {
    "resource_id": "res-1",
    "knowledgebase_id": "kb-99",
    "access_level": "ORGANIZATION",
}


def test_org_wide_record_kept_when_org_is_on_the_record():
    record = {"entity_name": "E", "org_id": ORG, "metadata": [STORED_ENTRY]}
    assert len(_filter_records_by_kb_access([record], ORG_ONLY_FILTER, ORG)) == 1


def test_org_wide_chunk_kept_when_org_is_on_the_record():
    chunk = {"org_id": ORG, "metadata": dict(STORED_ENTRY)}
    assert len(_filter_chunks_by_kb_access([chunk], ORG_ONLY_FILTER, ORG)) == 1


def test_org_wide_record_rejected_when_record_org_differs():
    record = {"entity_name": "E", "org_id": "org-other", "metadata": [STORED_ENTRY]}
    assert _filter_records_by_kb_access([record], ORG_ONLY_FILTER, ORG) == []


def test_org_wide_record_rejected_when_record_has_no_org():
    """Fail closed: nothing establishes which organization owns this record."""
    record = {"entity_name": "E", "metadata": [STORED_ENTRY]}
    assert _filter_records_by_kb_access([record], ORG_ONLY_FILTER, ORG) == []


def test_record_org_does_not_widen_restricted_levels():
    """The org path admits ORGANIZATION and CHAT_WIDGET only — supplying the
    record's org must not let TEAM_MEMBERS or ONLY_ME through the back door."""
    for level in ("TEAM_MEMBERS", "ONLY_ME"):
        record = {
            "entity_name": "E",
            "org_id": ORG,
            "metadata": [{**STORED_ENTRY, "access_level": level}],
        }
        assert _filter_records_by_kb_access([record], ORG_ONLY_FILTER, ORG) == [], level


def test_entry_org_id_wins_over_record_org_id():
    """An entry that carries its own org is authoritative for that entry."""
    record = {
        "entity_name": "E",
        "org_id": ORG,
        "metadata": [{**STORED_ENTRY, "org_id": "org-other"}],
    }
    assert _filter_records_by_kb_access([record], ORG_ONLY_FILTER, ORG) == []


def test_org_path_and_team_path_agree_on_the_same_record():
    """A record reachable by either path is kept, and keeps both entries."""
    team_entry = _entry(TEAM_KB, "TEAM_MEMBERS", "res-team")
    record = {
        "entity_name": "E",
        "org_id": ORG,
        "metadata": [STORED_ENTRY, team_entry],
    }
    combined = {**FILTER, "user_kb_ids": [], "team_kb_ids": [TEAM_KB]}
    (kept,) = _filter_records_by_kb_access([record], combined, ORG)
    assert kept["metadata"] == [STORED_ENTRY, team_entry]
