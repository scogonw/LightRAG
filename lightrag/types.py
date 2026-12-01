from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel


def org_view(properties: dict[str, Any], org_id: str) -> dict[str, Any] | None:
    """One organization's view of a graph record's properties, or None if it has no part in it.

    Entities and relations are shared across organizations: one node per entity
    name, with one ``metadata`` entry per source document, and a top-level
    ``org_id`` that is just whichever organization wrote last. A record belongs
    to ``org_id`` when any entry is that organization's (an entry without its
    own ``org_id`` counts as the top-level one). The view keeps only that
    organization's entries and reports ``org_id`` as the caller's, so another
    organization's ``resource_id``, ``knowledgebase_id`` and authorship are not
    returned. A record with no entries belongs only to its top-level org.
    """
    top = properties.get("org_id") or ""
    meta = properties.get("metadata")
    encoded = isinstance(meta, str)
    if encoded:
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = None
    if isinstance(meta, dict):
        entries = [meta]
    elif isinstance(meta, list):
        entries = [entry for entry in meta if isinstance(entry, dict)]
    else:
        entries = []

    if not entries:
        return dict(properties) if top == org_id else None
    mine = [entry for entry in entries if (entry.get("org_id") or top) == org_id]
    if not mine:
        return None
    kept: Any = mine[0] if isinstance(meta, dict) else mine
    view = dict(properties)
    view["metadata"] = json.dumps(kept) if encoded else kept
    view["org_id"] = org_id
    return view


class GPTKeywordExtractionFormat(BaseModel):
    high_level_keywords: list[str]
    low_level_keywords: list[str]


class KnowledgeGraphNode(BaseModel):
    id: str
    labels: list[str]
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraphEdge(BaseModel):
    id: str
    type: Optional[str]
    source: str  # id of source node
    target: str  # id of target node
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraph(BaseModel):
    nodes: list[KnowledgeGraphNode] = []
    edges: list[KnowledgeGraphEdge] = []
    is_truncated: bool = False

    def filter_by_org(self, org_id: str) -> "KnowledgeGraph":
        """
        Return a copy restricted to the given org's view of the graph.

        Used by graph storage backends as a uniform post-filter when the
        underlying query language can't easily push down a property-level
        org_id predicate. A node or edge is kept when one of its source
        entries is the org's (see ``org_view``), with the other orgs'
        entries removed. Edges are also dropped if either endpoint was
        filtered out. Records with no org at all are treated as not matching
        (fail-closed) so cross-tenant data cannot leak.
        """
        kept_nodes = []
        for node in self.nodes:
            view = org_view(node.properties, org_id)
            if view is not None:
                kept_nodes.append(node.model_copy(update={"properties": view}))
        kept_node_ids = {n.id for n in kept_nodes}
        kept_edges = []
        for edge in self.edges:
            if edge.source not in kept_node_ids or edge.target not in kept_node_ids:
                continue
            view = org_view(edge.properties, org_id)
            if view is not None:
                kept_edges.append(edge.model_copy(update={"properties": view}))
        return KnowledgeGraph(
            nodes=kept_nodes, edges=kept_edges, is_truncated=self.is_truncated
        )
