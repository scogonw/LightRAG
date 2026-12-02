"""
This module contains all document-related routes for the LightRAG API.
"""

import asyncio
import time
from uuid import uuid4
from functools import lru_cache
from lightrag.utils import logger, get_pinyin_sort_key, performance_timing_log
import aiofiles
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any, Literal
from io import BytesIO
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from lightrag import LightRAG
from lightrag.base import (
    DeletionResult,
    DocProcessingStatus,
    DocStatus,
    strict_storage_errors,
)
from lightrag.utils import (
    DOC_STATUS_ONLY_METADATA_KEYS,
    build_metadata_entry,
    generate_track_id,
    compute_mdhash_id,
    sanitize_text_for_encoding,
)
from lightrag.api.utils_api import get_combined_auth_dependency
from lightrag.api.org_scope import (
    belongs_to_org,
    exclusively_org,
    record_org,
    refuse_org_scoped,
    request_org_id,
)
from ..config import global_args


@lru_cache(maxsize=1)
def _is_docling_available() -> bool:
    """Check if docling is available (cached check).

    This function uses lru_cache to avoid repeated import attempts.
    The result is cached after the first call.

    Returns:
        bool: True if docling is available, False otherwise
    """
    try:
        import docling  # noqa: F401  # type: ignore[import-not-found]

        return True
    except ImportError:
        return False


# Function to format datetime to ISO format string with timezone information
def format_datetime(dt: Any) -> Optional[str]:
    """Format datetime to ISO format string with timezone information

    Args:
        dt: Datetime object, string, or None

    Returns:
        ISO format string with timezone information, or None if input is None
    """
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt

    # Check if datetime object has timezone information
    if isinstance(dt, datetime):
        # If datetime object has no timezone info (naive datetime), add UTC timezone
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

    # Return ISO format string with timezone information
    return dt.isoformat()


router = APIRouter(
    prefix="/documents",
    tags=["documents"],
)

# Temporary file prefix
temp_prefix = "__tmp__"
UNKNOWN_FILE_SOURCE = "unknown_source"
LEGACY_EMPTY_FILE_PATH_SENTINELS = {"", "no-file-path"}


def normalize_file_path(file_path: str | None) -> str:
    """Normalize missing document sources to a single non-null sentinel."""
    if file_path is None:
        return UNKNOWN_FILE_SOURCE

    normalized = file_path.strip()
    if normalized in LEGACY_EMPTY_FILE_PATH_SENTINELS:
        return UNKNOWN_FILE_SOURCE

    return normalized


def _shallow_merge_metadata(
    existing: dict | None, patch: dict
) -> dict:
    """Shallow-merge ``patch`` into ``existing`` and return a new dict.

    A key whose patch value is ``None`` is removed from the result; any other
    value overwrites or adds. ``existing`` is treated as ``{}`` when ``None``
    and is never mutated.
    """
    result = dict(existing or {})
    for k, v in patch.items():
        if v is None:
            result.pop(k, None)
        else:
            result[k] = v
    return result


# Kept as a module-local alias for readability at the use sites below; the set
# itself lives in lightrag.utils so ingestion and the cascade strip the same keys.
_DOC_STATUS_ONLY_METADATA_KEYS = DOC_STATUS_ONLY_METADATA_KEYS


def _zero_counts() -> dict:
    """A no-op cascade summary, shaped like ``update_metadata_for_ids`` output."""
    return {"updated": 0, "failures": 0, "not_found": 0}


def _zero_graph_counts() -> dict:
    """A no-op summary for every stage of the graph cascade."""
    return {
        "nodes": _zero_counts(),
        "edges": _zero_counts(),
        "entities_vdb": _zero_counts(),
        "relations_vdb": _zero_counts(),
    }


def _clean_cascade_entry(metadata: dict | None, org_id: str | None = None) -> dict:
    """The metadata entry to store on this document's chunks/entities/relations.

    Thin alias for ``lightrag.utils.build_metadata_entry``, which ingestion uses
    too — the two writers must produce identical entries or a document looks
    un-cascaded to the health audit.
    """
    return build_metadata_entry(metadata, org_id)


def _extract_access_level(metadata: dict | None) -> str | None:
    """Pull ``access_level`` out of a document's ``full_docs`` metadata.

    Metadata is client-supplied and unvalidated, so a non-string or empty value is
    reported as absent rather than rendered into the document listing.
    """
    value = (metadata or {}).get("access_level")
    return value if isinstance(value, str) and value else None


def _extract_resource_id(metadata: dict | None) -> str | None:
    """Pull ``resource_id`` out of a document's ``full_docs`` metadata.

    Metadata is client-supplied and unvalidated, so a non-string or empty
    value is reported as absent rather than rendered into the document
    listing.
    """
    value = (metadata or {}).get("resource_id")
    return value if isinstance(value, str) and value else None


def sanitize_filename(filename: str, input_dir: Path) -> str:
    """
    Sanitize uploaded filename to prevent Path Traversal attacks.

    Args:
        filename: The original filename from the upload
        input_dir: The target input directory

    Returns:
        str: Sanitized filename that is safe to use

    Raises:
        HTTPException: If the filename is unsafe or invalid
    """
    # Basic validation
    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="Filename cannot be empty")

    # Remove path separators and traversal sequences
    clean_name = filename.replace("/", "").replace("\\", "")
    clean_name = clean_name.replace("..", "")

    # Remove control characters and null bytes
    clean_name = "".join(c for c in clean_name if ord(c) >= 32 and c != "\x7f")

    # Remove leading/trailing whitespace and dots
    clean_name = clean_name.strip().strip(".")

    # Check if anything is left after sanitization
    if not clean_name:
        raise HTTPException(
            status_code=400, detail="Invalid filename after sanitization"
        )

    # Verify the final path stays within the input directory
    try:
        final_path = (input_dir / clean_name).resolve()
        if not final_path.is_relative_to(input_dir.resolve()):
            raise HTTPException(status_code=400, detail="Unsafe filename detected")
    except (OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid filename")

    return clean_name


class ScanResponse(BaseModel):
    """Response model for document scanning operation

    Attributes:
        status: Status of the scanning operation
        message: Optional message with additional details
        track_id: Tracking ID for monitoring scanning progress
    """

    status: Literal["scanning_started"] = Field(
        description="Status of the scanning operation"
    )
    message: Optional[str] = Field(
        default=None, description="Additional details about the scanning operation"
    )
    track_id: str = Field(description="Tracking ID for monitoring scanning progress")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "scanning_started",
                "message": "Scanning process has been initiated in the background",
                "track_id": "scan_20250729_170612_abc123",
            }
        }
    )


class ReprocessResponse(BaseModel):
    """Response model for reprocessing failed documents operation

    Attributes:
        status: Status of the reprocessing operation
        message: Message describing the operation result
        track_id: Always empty string. Reprocessed documents retain their original track_id.
    """

    status: Literal["reprocessing_started"] = Field(
        description="Status of the reprocessing operation"
    )
    message: str = Field(description="Human-readable message describing the operation")
    track_id: str = Field(
        default="",
        description="Always empty string. Reprocessed documents retain their original track_id from initial upload.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "reprocessing_started",
                "message": "Reprocessing of failed documents has been initiated in background",
                "track_id": "",
            }
        }
    )


class CancelPipelineResponse(BaseModel):
    """Response model for pipeline cancellation operation

    Attributes:
        status: Status of the cancellation request
        message: Message describing the operation result
    """

    status: Literal["cancellation_requested", "not_busy"] = Field(
        description="Status of the cancellation request"
    )
    message: str = Field(description="Human-readable message describing the operation")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "cancellation_requested",
                "message": "Pipeline cancellation has been requested. Documents will be marked as FAILED.",
            }
        }
    )


class InsertTextRequest(BaseModel):
    """Request model for inserting a single text document

    Attributes:
        text: The text content to be inserted into the RAG system
        file_source: Source of the text (optional)
        metadata: Optional metadata dict for filtering during queries (optional)
    """

    text: str = Field(
        min_length=1,
        description="The text to insert",
    )
    file_source: Optional[str] = Field(
        default=None, min_length=0, description="File Source"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata dict attached to the document. Propagates to chunks, entities, and relations. Used for filtering during queries. Example: {\"department\": \"engineering\", \"year\": 2024}",
    )

    @field_validator("text", mode="after")
    @classmethod
    def strip_text_after(cls, text: str) -> str:
        return text.strip()

    @field_validator("file_source", mode="before")
    @classmethod
    def normalize_source_before(cls, file_source: Optional[str]) -> str:
        return normalize_file_path(file_source)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "This is a sample text to be inserted into the RAG system.",
                "file_source": "Source of the text (optional)",
                "metadata": {"department": "engineering", "year": 2024},
            }
        }
    )


class InsertTextsRequest(BaseModel):
    """Request model for inserting multiple text documents

    Attributes:
        texts: List of text contents to be inserted into the RAG system
        file_sources: Sources of the texts (optional)
        metadata: Optional metadata dict for filtering during queries (optional)
    """

    texts: list[str] = Field(
        min_length=1,
        description="The texts to insert",
    )
    file_sources: Optional[list[str]] = Field(
        default=None, min_length=0, description="Sources of the texts"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata dict attached to all documents in this batch. Propagates to chunks, entities, and relations. Used for filtering during queries.",
    )

    @field_validator("texts", mode="after")
    @classmethod
    def strip_texts_after(cls, texts: list[str]) -> list[str]:
        return [text.strip() for text in texts]

    @field_validator("file_sources", mode="before")
    @classmethod
    def normalize_sources_before(
        cls, file_sources: Optional[list[str]]
    ) -> Optional[list[str]]:
        if file_sources is None:
            return None

        return [normalize_file_path(file_source) for file_source in file_sources]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "texts": [
                    "This is the first text to be inserted.",
                    "This is the second text to be inserted.",
                ],
                "file_sources": [
                    "First file source (optional)",
                ],
                "metadata": {"department": "engineering", "year": 2024},
            }
        }
    )


class InsertResponse(BaseModel):
    """Response model for document insertion operations

    Attributes:
        status: Status of the operation (success, duplicated, partial_success, failure)
        message: Detailed message describing the operation result
        track_id: Tracking ID for monitoring processing status
    """

    status: Literal["success", "duplicated", "partial_success", "failure"] = Field(
        description="Status of the operation"
    )
    message: str = Field(description="Message describing the operation result")
    track_id: str = Field(description="Tracking ID for monitoring processing status")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "success",
                "message": "File 'document.pdf' uploaded successfully. Processing will continue in background.",
                "track_id": "upload_20250729_170612_abc123",
            }
        }
    )


class ClearDocumentsResponse(BaseModel):
    """Response model for document clearing operation

    Attributes:
        status: Status of the clear operation
        message: Detailed message describing the operation result
    """

    status: Literal["success", "partial_success", "busy", "fail"] = Field(
        description="Status of the clear operation"
    )
    message: str = Field(description="Message describing the operation result")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "success",
                "message": "All documents cleared successfully. Deleted 15 files.",
            }
        }
    )


class ClearCacheRequest(BaseModel):
    """Request model for clearing cache

    This model is kept for API compatibility but no longer accepts any parameters.
    All cache will be cleared regardless of the request content.
    """

    model_config = ConfigDict(json_schema_extra={"example": {}})


class ClearCacheResponse(BaseModel):
    """Response model for cache clearing operation

    Attributes:
        status: Status of the clear operation
        message: Detailed message describing the operation result
    """

    status: Literal["success", "fail"] = Field(
        description="Status of the clear operation"
    )
    message: str = Field(description="Message describing the operation result")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "success",
                "message": "Successfully cleared cache for modes: ['default', 'naive']",
            }
        }
    )


"""Response model for document status

Attributes:
    id: Document identifier
    content_summary: Summary of document content
    content_length: Length of document content
    status: Current processing status
    created_at: Creation timestamp (ISO format string)
    updated_at: Last update timestamp (ISO format string)
    chunks_count: Number of chunks (optional)
    error: Error message if any (optional)
    metadata: Additional metadata (optional)
    file_path: Path to the document file
"""


class DeleteDocRequest(BaseModel):
    doc_ids: List[str] = Field(..., description="The IDs of the documents to delete.")
    delete_file: bool = Field(
        default=False,
        description="Whether to delete the corresponding file in the upload directory.",
    )
    delete_llm_cache: bool = Field(
        default=False,
        description="Whether to delete cached LLM extraction results for the documents.",
    )

    @field_validator("doc_ids", mode="after")
    @classmethod
    def validate_doc_ids(cls, doc_ids: List[str]) -> List[str]:
        if not doc_ids:
            raise ValueError("Document IDs list cannot be empty")

        validated_ids = []
        for doc_id in doc_ids:
            if not doc_id or not doc_id.strip():
                raise ValueError("Document ID cannot be empty")
            validated_ids.append(doc_id.strip())

        # Check for duplicates
        if len(validated_ids) != len(set(validated_ids)):
            raise ValueError("Document IDs must be unique")

        return validated_ids


class UpdateDocumentMetadataRequest(BaseModel):
    """Request model for partial metadata update on a document.

    The ``metadata`` field is a patch dict applied with shallow-merge
    semantics: keys with non-null values are added or overwritten, keys
    whose value is ``null`` are removed. An empty dict is a no-op.
    """

    metadata: Dict[str, Any] = Field(
        description=(
            "Patch dict applied to the document's metadata. Non-null values "
            "are merged in (added or overwritten); null values delete the "
            "corresponding key. Empty dict is a no-op."
        ),
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "metadata": {
                    "department": "marketing",
                    "year": 2026,
                    "old_tag": None,
                }
            }
        },
    )


class UpdateDocumentMetadataResponse(BaseModel):
    """Response model for the update-document-metadata endpoint."""

    status: Literal[
        "update_started", "metadata_updated", "no_change", "busy"
    ] = Field(description="Outcome of the update request")
    message: str = Field(description="Human-readable status message")
    doc_id: str = Field(description="The document ID that was targeted")
    metadata: Dict[str, Any] = Field(
        description="The document's metadata after applying the patch"
    )
    cascade: Optional[Dict[str, Dict[str, int]]] = Field(
        default=None,
        description=(
            "Per-stage cascade counts, present only when the request was made "
            "with wait=true. Each stage maps to "
            "{updated, failures, not_found}."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "update_started",
                "message": (
                    "Metadata updated. Cascade to chunks scheduled in "
                    "background."
                ),
                "doc_id": "doc-abc123",
                "metadata": {"department": "marketing", "year": 2026},
            }
        }
    )


class DeleteEntityRequest(BaseModel):
    entity_name: str = Field(..., description="The name of the entity to delete.")

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        if not entity_name or not entity_name.strip():
            raise ValueError("Entity name cannot be empty")
        return entity_name.strip()


class DeleteRelationRequest(BaseModel):
    source_entity: str = Field(..., description="The name of the source entity.")
    target_entity: str = Field(..., description="The name of the target entity.")

    @field_validator("source_entity", "target_entity", mode="after")
    @classmethod
    def validate_entity_names(cls, entity_name: str) -> str:
        if not entity_name or not entity_name.strip():
            raise ValueError("Entity name cannot be empty")
        return entity_name.strip()


class DocStatusResponse(BaseModel):
    id: str = Field(description="Document identifier")
    content_summary: str = Field(description="Summary of document content")
    content_length: int = Field(description="Length of document content in characters")
    status: DocStatus = Field(description="Current processing status")
    created_at: str = Field(description="Creation timestamp (ISO format string)")
    updated_at: str = Field(description="Last update timestamp (ISO format string)")
    track_id: Optional[str] = Field(
        default=None, description="Tracking ID for monitoring progress"
    )
    chunks_count: Optional[int] = Field(
        default=None, description="Number of chunks the document was split into"
    )
    error_msg: Optional[str] = Field(
        default=None, description="Error message if processing failed"
    )
    metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Additional metadata about the document"
    )
    file_path: str = Field(description="Path to the document file")
    org_id: Optional[str] = Field(
        default=None, description="Organization ID for multi-tenancy"
    )
    access_level: Optional[str] = Field(
        default=None,
        description=(
            "Access level governing who can retrieve this document (ORGANIZATION, "
            "CHAT_WIDGET, TEAM_MEMBERS, ONLY_ME). Read from the document's "
            "full_docs metadata; None when unset. Only populated by the paginated "
            "listing endpoint."
        ),
    )
    resource_id: Optional[str] = Field(
        default=None,
        description=(
            "Client-supplied identifier anchoring this document's metadata "
            "cascade onto its chunks/entities/relations. Read from the "
            "document's full_docs metadata; None when unset. Only populated "
            "by the paginated listing endpoint."
        ),
    )
    token_usage: Optional[dict[str, Any]] = Field(
        default=None,
        description="Token usage accumulated during document ingestion, broken down by stage",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "doc_123456",
                "content_summary": "Research paper on machine learning",
                "content_length": 15240,
                "status": "processed",
                "created_at": "2025-03-31T12:34:56",
                "updated_at": "2025-03-31T12:35:30",
                "track_id": "upload_20250729_170612_abc123",
                "chunks_count": 12,
                "error": None,
                "metadata": {"author": "John Doe", "year": 2025},
                "file_path": "research_paper.pdf",
                "org_id": "org_abc123",
                "access_level": "ORGANIZATION",
                "resource_id": "res_abc123",
            }
        }
    )


class DocsStatusesResponse(BaseModel):
    """Response model for document statuses

    Attributes:
        statuses: Dictionary mapping document status to lists of document status responses
    """

    statuses: Dict[DocStatus, List[DocStatusResponse]] = Field(
        default_factory=dict,
        description="Dictionary mapping document status to lists of document status responses",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "statuses": {
                    "PENDING": [
                        {
                            "id": "doc_123",
                            "content_summary": "Pending document",
                            "content_length": 5000,
                            "status": "pending",
                            "created_at": "2025-03-31T10:00:00",
                            "updated_at": "2025-03-31T10:00:00",
                            "track_id": "upload_20250331_100000_abc123",
                            "chunks_count": None,
                            "error": None,
                            "metadata": None,
                            "file_path": "pending_doc.pdf",
                        }
                    ],
                    "PREPROCESSED": [
                        {
                            "id": "doc_789",
                            "content_summary": "Document pending final indexing",
                            "content_length": 7200,
                            "status": "preprocessed",
                            "created_at": "2025-03-31T09:30:00",
                            "updated_at": "2025-03-31T09:35:00",
                            "track_id": "upload_20250331_093000_xyz789",
                            "chunks_count": 10,
                            "error": None,
                            "metadata": None,
                            "file_path": "preprocessed_doc.pdf",
                        }
                    ],
                    "PROCESSED": [
                        {
                            "id": "doc_456",
                            "content_summary": "Processed document",
                            "content_length": 8000,
                            "status": "processed",
                            "created_at": "2025-03-31T09:00:00",
                            "updated_at": "2025-03-31T09:05:00",
                            "track_id": "insert_20250331_090000_def456",
                            "chunks_count": 8,
                            "error": None,
                            "metadata": {"author": "John Doe"},
                            "file_path": "processed_doc.pdf",
                        }
                    ],
                }
            }
        }
    )


class TrackStatusResponse(BaseModel):
    """Response model for tracking document processing status by track_id

    Attributes:
        track_id: The tracking ID
        documents: List of documents associated with this track_id
        total_count: Total number of documents for this track_id
        status_summary: Count of documents by status
    """

    track_id: str = Field(description="The tracking ID")
    documents: List[DocStatusResponse] = Field(
        description="List of documents associated with this track_id"
    )
    total_count: int = Field(description="Total number of documents for this track_id")
    status_summary: Dict[str, int] = Field(description="Count of documents by status")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "track_id": "upload_20250729_170612_abc123",
                "documents": [
                    {
                        "id": "doc_123456",
                        "content_summary": "Research paper on machine learning",
                        "content_length": 15240,
                        "status": "PROCESSED",
                        "created_at": "2025-03-31T12:34:56",
                        "updated_at": "2025-03-31T12:35:30",
                        "track_id": "upload_20250729_170612_abc123",
                        "chunks_count": 12,
                        "error": None,
                        "metadata": {"author": "John Doe", "year": 2025},
                        "file_path": "research_paper.pdf",
                    }
                ],
                "total_count": 1,
                "status_summary": {"PROCESSED": 1},
            }
        }
    )


class DocumentsRequest(BaseModel):
    """Request model for paginated document queries

    Attributes:
        status_filter: Filter by document status, None for all statuses
        page: Page number (1-based)
        page_size: Number of documents per page (10-200)
        sort_field: Field to sort by ('created_at', 'updated_at', 'id', 'file_path')
        sort_direction: Sort direction ('asc' or 'desc')
        file_path_filter: Case-insensitive substring matched against file_path
    """

    status_filter: Optional[DocStatus] = Field(
        default=None, description="Filter by document status, None for all statuses"
    )
    page: int = Field(default=1, ge=1, description="Page number (1-based)")
    page_size: int = Field(
        default=50, ge=10, le=200, description="Number of documents per page (10-200)"
    )
    sort_field: Literal["created_at", "updated_at", "id", "file_path"] = Field(
        default="updated_at", description="Field to sort by"
    )
    sort_direction: Literal["asc", "desc"] = Field(
        default="desc", description="Sort direction"
    )
    file_path_filter: Optional[str] = Field(
        default=None,
        description=(
            "Case-insensitive substring matched against the document file path. "
            "None or blank means no filtering. Note that documents with a missing "
            "file path are listed as 'unknown_source' but stored with an empty "
            "path, so that display value is not matchable."
        ),
    )

    @field_validator("file_path_filter", mode="after")
    @classmethod
    def _normalize_file_path_filter(cls, value: Optional[str]) -> Optional[str]:
        """Treat blank/whitespace-only input as 'no filter' rather than match-all."""
        if value is None:
            return None
        return value.strip() or None

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status_filter": "PROCESSED",
                "page": 1,
                "page_size": 50,
                "sort_field": "updated_at",
                "sort_direction": "desc",
                "file_path_filter": "report",
            }
        }
    )


class PaginationInfo(BaseModel):
    """Pagination information

    Attributes:
        page: Current page number
        page_size: Number of items per page
        total_count: Total number of items
        total_pages: Total number of pages
        has_next: Whether there is a next page
        has_prev: Whether there is a previous page
    """

    page: int = Field(description="Current page number")
    page_size: int = Field(description="Number of items per page")
    total_count: int = Field(description="Total number of items")
    total_pages: int = Field(description="Total number of pages")
    has_next: bool = Field(description="Whether there is a next page")
    has_prev: bool = Field(description="Whether there is a previous page")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "page": 1,
                "page_size": 50,
                "total_count": 150,
                "total_pages": 3,
                "has_next": True,
                "has_prev": False,
            }
        }
    )


class PaginatedDocsResponse(BaseModel):
    """Response model for paginated document queries

    Attributes:
        documents: List of documents for the current page
        pagination: Pagination information
        status_counts: Count of documents by status for all documents
    """

    documents: List[DocStatusResponse] = Field(
        description="List of documents for the current page"
    )
    pagination: PaginationInfo = Field(description="Pagination information")
    status_counts: Dict[str, int] = Field(
        description="Count of documents by status for all documents"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "documents": [
                    {
                        "id": "doc_123456",
                        "content_summary": "Research paper on machine learning",
                        "content_length": 15240,
                        "status": "PROCESSED",
                        "created_at": "2025-03-31T12:34:56",
                        "updated_at": "2025-03-31T12:35:30",
                        "track_id": "upload_20250729_170612_abc123",
                        "chunks_count": 12,
                        "error_msg": None,
                        "metadata": {"author": "John Doe", "year": 2025},
                        "file_path": "research_paper.pdf",
                    }
                ],
                "pagination": {
                    "page": 1,
                    "page_size": 50,
                    "total_count": 150,
                    "total_pages": 3,
                    "has_next": True,
                    "has_prev": False,
                },
                "status_counts": {
                    "PENDING": 10,
                    "PROCESSING": 5,
                    "PREPROCESSED": 5,
                    "PROCESSED": 130,
                    "FAILED": 5,
                },
            }
        }
    )


class StatusCountsResponse(BaseModel):
    """Response model for document status counts

    Attributes:
        status_counts: Count of documents by status
    """

    status_counts: Dict[str, int] = Field(description="Count of documents by status")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status_counts": {
                    "PENDING": 10,
                    "PROCESSING": 5,
                    "PREPROCESSED": 5,
                    "PROCESSED": 130,
                    "FAILED": 5,
                }
            }
        }
    )


class PipelineStatusResponse(BaseModel):
    """Response model for pipeline status

    Attributes:
        autoscanned: Whether auto-scan has started
        busy: Whether the pipeline is currently busy
        job_name: Current job name (e.g., indexing files/indexing texts)
        job_start: Job start time as ISO format string with timezone (optional)
        docs: Total number of documents to be indexed
        batchs: Number of batches for processing documents
        cur_batch: Current processing batch
        request_pending: Flag for pending request for processing
        latest_message: Latest message from pipeline processing
        history_messages: List of history messages
        update_status: Status of update flags for all namespaces
    """

    autoscanned: bool = False
    busy: bool = False
    job_name: str = "Default Job"
    job_start: Optional[str] = None
    docs: int = 0
    batchs: int = 0
    cur_batch: int = 0
    request_pending: bool = False
    latest_message: str = ""
    history_messages: Optional[List[str]] = None
    update_status: Optional[dict] = None

    @field_validator("job_start", mode="before")
    @classmethod
    def parse_job_start(cls, value):
        """Process datetime and return as ISO format string with timezone"""
        return format_datetime(value)

    model_config = ConfigDict(extra="allow")


class DocumentManager:
    def __init__(
        self,
        input_dir: str,
        workspace: str = "",  # New parameter for workspace isolation
        supported_extensions: tuple = (
            ".txt",
            ".md",
            ".mdx",  # MDX (Markdown + JSX)
            ".pdf",
            ".docx",
            ".pptx",
            ".xlsx",
            ".rtf",  # Rich Text Format
            ".odt",  # OpenDocument Text
            ".tex",  # LaTeX
            ".epub",  # Electronic Publication
            ".html",  # HyperText Markup Language
            ".htm",  # HyperText Markup Language
            ".csv",  # Comma-Separated Values
            ".json",  # JavaScript Object Notation
            ".xml",  # eXtensible Markup Language
            ".yaml",  # YAML Ain't Markup Language
            ".yml",  # YAML
            ".log",  # Log files
            ".conf",  # Configuration files
            ".ini",  # Initialization files
            ".properties",  # Java properties files
            ".sql",  # SQL scripts
            ".bat",  # Batch files
            ".sh",  # Shell scripts
            ".c",  # C source code
            ".h",  # C header
            ".cpp",  # C++ source code
            ".hpp",  # C++ header
            ".py",  # Python source code
            ".java",  # Java source code
            ".js",  # JavaScript source code
            ".ts",  # TypeScript source code
            ".swift",  # Swift source code
            ".go",  # Go source code
            ".rb",  # Ruby source code
            ".php",  # PHP source code
            ".css",  # Cascading Style Sheets
            ".scss",  # Sassy CSS
            ".less",  # LESS CSS
        ),
    ):
        # Store the base input directory and workspace
        self.base_input_dir = Path(input_dir)
        self.workspace = workspace
        self.supported_extensions = supported_extensions
        self.indexed_files = set()

        # Create workspace-specific input directory
        # If workspace is provided, create a subdirectory for data isolation
        if workspace:
            self.input_dir = self.base_input_dir / workspace
        else:
            self.input_dir = self.base_input_dir

        # Create input directory if it doesn't exist
        self.input_dir.mkdir(parents=True, exist_ok=True)

    def scan_directory_for_new_files(self) -> List[Path]:
        """Scan input directory for new files"""
        new_files = []
        for ext in self.supported_extensions:
            logger.debug(f"Scanning for {ext} files in {self.input_dir}")
            for file_path in self.input_dir.glob(f"*{ext}"):
                if file_path not in self.indexed_files:
                    new_files.append(file_path)
        return new_files

    def mark_as_indexed(self, file_path: Path):
        self.indexed_files.add(file_path)

    def is_supported_file(self, filename: str) -> bool:
        return any(filename.lower().endswith(ext) for ext in self.supported_extensions)


def validate_file_path_security(file_path_str: str, base_dir: Path) -> Optional[Path]:
    """
    Validate file path security to prevent Path Traversal attacks.

    Args:
        file_path_str: The file path string to validate
        base_dir: The base directory that the file must be within

    Returns:
        Path: Safe file path if valid, None if unsafe or invalid
    """
    if not file_path_str or not file_path_str.strip():
        return None

    try:
        # Clean the file path string
        clean_path_str = file_path_str.strip()

        # Check for obvious path traversal patterns before processing
        # This catches both Unix (..) and Windows (..\) style traversals
        if ".." in clean_path_str:
            # Additional check for Windows-style backslash traversal
            if (
                "\\..\\" in clean_path_str
                or clean_path_str.startswith("..\\")
                or clean_path_str.endswith("\\..")
            ):
                # logger.warning(
                #     f"Security violation: Windows path traversal attempt detected - {file_path_str}"
                # )
                return None

        # Normalize path separators (convert backslashes to forward slashes)
        # This helps handle Windows-style paths on Unix systems
        normalized_path = clean_path_str.replace("\\", "/")

        # Create path object and resolve it (handles symlinks and relative paths)
        candidate_path = (base_dir / normalized_path).resolve()
        base_dir_resolved = base_dir.resolve()

        # Check if the resolved path is within the base directory
        if not candidate_path.is_relative_to(base_dir_resolved):
            # logger.warning(
            #     f"Security violation: Path traversal attempt detected - {file_path_str}"
            # )
            return None

        return candidate_path

    except (OSError, ValueError, Exception) as e:
        logger.warning(f"Invalid file path detected: {file_path_str} - {str(e)}")
        return None


def get_unique_filename_in_enqueued(target_dir: Path, original_name: str) -> str:
    """Generate a unique filename in the target directory by adding numeric suffixes if needed

    Args:
        target_dir: Target directory path
        original_name: Original filename

    Returns:
        str: Unique filename (may have numeric suffix added)
    """
    import time

    original_path = Path(original_name)
    base_name = original_path.stem
    extension = original_path.suffix

    # Try original name first
    if not (target_dir / original_name).exists():
        return original_name

    # Try with numeric suffixes 001-999
    for i in range(1, 1000):
        suffix = f"{i:03d}"
        new_name = f"{base_name}_{suffix}{extension}"
        if not (target_dir / new_name).exists():
            return new_name

    # Fallback with timestamp if all 999 slots are taken
    timestamp = int(time.time())
    return f"{base_name}_{timestamp}{extension}"


# Document processing helper functions (synchronous)
# These functions run in thread pool via asyncio.to_thread() to avoid blocking the event loop


def _convert_with_docling(file_path: Path) -> str:
    """Convert document using docling (synchronous).

    Args:
        file_path: Path to the document file

    Returns:
        str: Extracted markdown content
    """
    from docling.document_converter import DocumentConverter  # type: ignore

    converter = DocumentConverter()
    result = converter.convert(file_path)
    return result.document.export_to_markdown()


def _extract_pdf_pypdf(file_bytes: bytes, password: str = None) -> str:
    """Extract PDF content using pypdf (synchronous).

    Args:
        file_bytes: PDF file content as bytes
        password: Optional password for encrypted PDFs

    Returns:
        str: Extracted text content

    Raises:
        Exception: If PDF is encrypted and password is incorrect or missing
    """
    from pypdf import PdfReader  # type: ignore

    pdf_file = BytesIO(file_bytes)
    reader = PdfReader(pdf_file)

    # Check if PDF is encrypted
    if reader.is_encrypted:
        # Try empty password first (covers permission-only encrypted PDFs)
        decrypt_result = reader.decrypt(password or "")
        if decrypt_result == 0:
            if password:
                raise Exception("Incorrect PDF password")
            else:
                raise Exception("PDF is encrypted but no password provided")

    # Extract text from all pages
    content = ""
    for page in reader.pages:
        content += page.extract_text() + "\n"

    return content


def _extract_docx(file_bytes: bytes) -> str:
    """Extract DOCX content including tables in document order (synchronous).

    Args:
        file_bytes: DOCX file content as bytes

    Returns:
        str: Extracted text content with tables in their original positions.
             Tables are separated from paragraphs with blank lines for clarity.
    """
    from docx import Document  # type: ignore
    from docx.table import Table  # type: ignore
    from docx.text.paragraph import Paragraph  # type: ignore

    docx_file = BytesIO(file_bytes)
    doc = Document(docx_file)

    def escape_cell(cell_value: str | None) -> str:
        """Escape characters that would break tab-delimited layout.

        Escape order is critical: backslashes first, then tabs/newlines.
        This prevents double-escaping issues.

        Args:
            cell_value: The cell value to escape (can be None or str)

        Returns:
            str: Escaped cell value safe for tab-delimited format
        """
        if cell_value is None:
            return ""
        text = str(cell_value)
        # CRITICAL: Escape backslash first to avoid double-escaping
        return (
            text.replace("\\", "\\\\")  # Must be first: \ -> \\
            .replace("\t", "&emsp;&emsp;")  # Tab -> \t (visible)
            .replace("\r\n", "<br>")  # Windows newline -> \n
            .replace("\r", "<br>")  # Mac newline -> \n
            .replace("\n", "<br>")  # Unix newline -> \n
        )

    content_parts = []
    in_table = False  # Track if we're currently processing a table

    # Iterate through all body elements in document order
    for element in doc.element.body:
        # Check if element is a paragraph
        if element.tag.endswith("p"):
            # If coming out of a table, add blank line after table
            if in_table:
                content_parts.append("")  # Blank line after table
                in_table = False

            paragraph = Paragraph(element, doc)
            text = paragraph.text
            # Always append to preserve document spacing (including blank paragraphs)
            content_parts.append(text)

        # Check if element is a table
        elif element.tag.endswith("tbl"):
            # Add blank line before table (if content exists)
            if content_parts and not in_table:
                content_parts.append("")  # Blank line before table

            in_table = True
            table = Table(element, doc)
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    cell_text = cell.text
                    # Escape special characters to preserve tab-delimited structure
                    row_text.append(escape_cell(cell_text))
                # Only add row if at least one cell has content
                if any(cell for cell in row_text):
                    content_parts.append("\t".join(row_text))

    return "\n".join(content_parts)


def _extract_pptx(file_bytes: bytes) -> str:
    """Extract PPTX content (synchronous).

    Args:
        file_bytes: PPTX file content as bytes

    Returns:
        str: Extracted text content
    """
    from pptx import Presentation  # type: ignore

    pptx_file = BytesIO(file_bytes)
    prs = Presentation(pptx_file)
    content = ""
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                content += shape.text + "\n"
    return content


def _extract_xlsx(file_bytes: bytes) -> str:
    """Extract XLSX content in tab-delimited format with clear sheet separation.

    This function processes Excel workbooks and converts them to a structured text format
    suitable for LLM prompts and RAG systems. Each sheet is clearly delimited with
    separator lines, and special characters are escaped to preserve the tab-delimited structure.

    Features:
    - Each sheet is wrapped with '====================' separators for visual distinction
    - Special characters (tabs, newlines, backslashes) are escaped to prevent structure corruption
    - Column alignment is preserved across all rows to maintain tabular structure
    - Empty rows are preserved as blank lines to maintain row structure
    - Uses sheet.max_column to determine column width efficiently

    Args:
        file_bytes: XLSX file content as bytes

    Returns:
        str: Extracted text content with all sheets in tab-delimited format.
             Format: Sheet separators, sheet name, then tab-delimited rows.

    Example output:
        ==================== Sheet: Data ====================
        Name\tAge\tCity
        Alice\t30\tNew York
        Bob\t25\tLondon

        ==================== Sheet: Summary ====================
        Total\t2
        ====================
    """
    from openpyxl import load_workbook  # type: ignore

    xlsx_file = BytesIO(file_bytes)
    wb = load_workbook(xlsx_file)

    def escape_cell(cell_value: str | int | float | None) -> str:
        """Escape characters that would break tab-delimited layout.

        Escape order is critical: backslashes first, then tabs/newlines.
        This prevents double-escaping issues.

        Args:
            cell_value: The cell value to escape (can be None, str, int, or float)

        Returns:
            str: Escaped cell value safe for tab-delimited format
        """
        if cell_value is None:
            return ""
        text = str(cell_value)
        # CRITICAL: Escape backslash first to avoid double-escaping
        return (
            text.replace("\\", "\\\\")  # Must be first: \ -> \\
            .replace("\t", "\\t")  # Tab -> \t (visible)
            .replace("\r\n", "\\n")  # Windows newline -> \n
            .replace("\r", "\\n")  # Mac newline -> \n
            .replace("\n", "\\n")  # Unix newline -> \n
        )

    def escape_sheet_title(title: str) -> str:
        """Escape sheet title to prevent formatting issues in separators.

        Args:
            title: Original sheet title

        Returns:
            str: Sanitized sheet title with tabs/newlines replaced
        """
        return str(title).replace("\n", " ").replace("\t", " ").replace("\r", " ")

    content_parts: list[str] = []
    sheet_separator = "=" * 20

    for idx, sheet in enumerate(wb):
        if idx > 0:
            content_parts.append("")  # Blank line between sheets for readability

        # Escape sheet title to handle edge cases with special characters
        safe_title = escape_sheet_title(sheet.title)
        content_parts.append(f"{sheet_separator} Sheet: {safe_title} {sheet_separator}")

        # Use sheet.max_column to get the maximum column width directly
        max_columns = sheet.max_column if sheet.max_column else 0

        # Extract rows with consistent width to preserve column alignment
        for row in sheet.iter_rows(values_only=True):
            row_parts = []

            # Build row up to max_columns width
            for idx in range(max_columns):
                if idx < len(row):
                    row_parts.append(escape_cell(row[idx]))
                else:
                    row_parts.append("")  # Pad short rows

            # Check if row is completely empty
            if all(part == "" for part in row_parts):
                # Preserve empty rows as blank lines (maintains row structure)
                content_parts.append("")
            else:
                # Join all columns to maintain consistent column count
                content_parts.append("\t".join(row_parts))

    # Final separator for symmetry (makes parsing easier)
    content_parts.append(sheet_separator)
    return "\n".join(content_parts)


async def pipeline_enqueue_file(
    rag: LightRAG, file_path: Path, track_id: str = None, org_id: str = None
) -> tuple[bool, str]:
    """Add a file to the queue for processing

    Args:
        rag: LightRAG instance
        file_path: Path to the saved file
        track_id: Optional tracking ID, if not provided will be generated
        org_id: Optional organization ID for multi-tenancy
    Returns:
        tuple: (success: bool, track_id: str)
    """

    # Generate track_id if not provided
    if track_id is None:
        track_id = generate_track_id("unknown")

    try:
        content = ""
        ext = file_path.suffix.lower()
        file_size = 0

        # Get file size for error reporting
        try:
            stat = await asyncio.to_thread(file_path.stat)
            file_size = stat.st_size
        except Exception:
            file_size = 0

        file = None
        try:
            async with aiofiles.open(file_path, "rb") as f:
                file = await f.read()
        except PermissionError as e:
            error_files = [
                {
                    "file_path": str(file_path.name),
                    "error_description": "[File Extraction]Permission denied - cannot read file",
                    "original_error": str(e),
                    "file_size": file_size,
                }
            ]
            await rag.apipeline_enqueue_error_documents(error_files, track_id)
            logger.error(
                f"[File Extraction]Permission denied reading file: {file_path.name}"
            )
            return False, track_id
        except FileNotFoundError as e:
            error_files = [
                {
                    "file_path": str(file_path.name),
                    "error_description": "[File Extraction]File not found",
                    "original_error": str(e),
                    "file_size": file_size,
                }
            ]
            await rag.apipeline_enqueue_error_documents(error_files, track_id)
            logger.error(f"[File Extraction]File not found: {file_path.name}")
            return False, track_id
        except Exception as e:
            error_files = [
                {
                    "file_path": str(file_path.name),
                    "error_description": "[File Extraction]File reading error",
                    "original_error": str(e),
                    "file_size": file_size,
                }
            ]
            await rag.apipeline_enqueue_error_documents(error_files, track_id)
            logger.error(
                f"[File Extraction]Error reading file {file_path.name}: {str(e)}"
            )
            return False, track_id

        # Process based on file type
        try:
            match ext:
                case (
                    ".txt"
                    | ".md"
                    | ".mdx"
                    | ".html"
                    | ".htm"
                    | ".tex"
                    | ".json"
                    | ".xml"
                    | ".yaml"
                    | ".yml"
                    | ".rtf"
                    | ".odt"
                    | ".epub"
                    | ".csv"
                    | ".log"
                    | ".conf"
                    | ".ini"
                    | ".properties"
                    | ".sql"
                    | ".bat"
                    | ".sh"
                    | ".c"
                    | ".h"
                    | ".cpp"
                    | ".hpp"
                    | ".py"
                    | ".java"
                    | ".js"
                    | ".ts"
                    | ".swift"
                    | ".go"
                    | ".rb"
                    | ".php"
                    | ".css"
                    | ".scss"
                    | ".less"
                ):
                    try:
                        # Try to decode as UTF-8 (offloaded to thread to avoid blocking the event loop)
                        content = await asyncio.to_thread(file.decode, "utf-8")

                        # Validate content
                        if not content or len(content.strip()) == 0:
                            error_files = [
                                {
                                    "file_path": str(file_path.name),
                                    "error_description": "[File Extraction]Empty file content",
                                    "original_error": "File contains no content or only whitespace",
                                    "file_size": file_size,
                                }
                            ]
                            await rag.apipeline_enqueue_error_documents(
                                error_files, track_id
                            )
                            logger.error(
                                f"[File Extraction]Empty content in file: {file_path.name}"
                            )
                            return False, track_id

                        # Check if content looks like binary data string representation
                        if content.startswith("b'") or content.startswith('b"'):
                            error_files = [
                                {
                                    "file_path": str(file_path.name),
                                    "error_description": "[File Extraction]Binary data in text file",
                                    "original_error": "File appears to contain binary data representation instead of text",
                                    "file_size": file_size,
                                }
                            ]
                            await rag.apipeline_enqueue_error_documents(
                                error_files, track_id
                            )
                            logger.error(
                                f"[File Extraction]File {file_path.name} appears to contain binary data representation instead of text"
                            )
                            return False, track_id

                    except UnicodeDecodeError as e:
                        error_files = [
                            {
                                "file_path": str(file_path.name),
                                "error_description": "[File Extraction]UTF-8 encoding error, please convert it to UTF-8 before processing",
                                "original_error": f"File is not valid UTF-8 encoded text: {str(e)}",
                                "file_size": file_size,
                            }
                        ]
                        await rag.apipeline_enqueue_error_documents(
                            error_files, track_id
                        )
                        logger.error(
                            f"[File Extraction]File {file_path.name} is not valid UTF-8 encoded text. Please convert it to UTF-8 before processing."
                        )
                        return False, track_id

                case ".pdf":
                    try:
                        # Try DOCLING first if configured and available
                        if (
                            global_args.document_loading_engine == "DOCLING"
                            and _is_docling_available()
                        ):
                            content = await asyncio.to_thread(
                                _convert_with_docling, file_path
                            )
                        else:
                            if (
                                global_args.document_loading_engine == "DOCLING"
                                and not _is_docling_available()
                            ):
                                logger.warning(
                                    f"DOCLING engine configured but not available for {file_path.name}. Falling back to pypdf."
                                )
                            # Use pypdf (non-blocking via to_thread)
                            content = await asyncio.to_thread(
                                _extract_pdf_pypdf,
                                file,
                                global_args.pdf_decrypt_password,
                            )
                    except Exception as e:
                        error_files = [
                            {
                                "file_path": str(file_path.name),
                                "error_description": "[File Extraction]PDF processing error",
                                "original_error": f"Failed to extract text from PDF: {str(e)}",
                                "file_size": file_size,
                            }
                        ]
                        await rag.apipeline_enqueue_error_documents(
                            error_files, track_id
                        )
                        logger.error(
                            f"[File Extraction]Error processing PDF {file_path.name}: {str(e)}"
                        )
                        return False, track_id

                case ".docx":
                    try:
                        # Try DOCLING first if configured and available
                        if (
                            global_args.document_loading_engine == "DOCLING"
                            and _is_docling_available()
                        ):
                            content = await asyncio.to_thread(
                                _convert_with_docling, file_path
                            )
                        else:
                            if (
                                global_args.document_loading_engine == "DOCLING"
                                and not _is_docling_available()
                            ):
                                logger.warning(
                                    f"DOCLING engine configured but not available for {file_path.name}. Falling back to python-docx."
                                )
                            # Use python-docx (non-blocking via to_thread)
                            content = await asyncio.to_thread(_extract_docx, file)
                    except Exception as e:
                        error_files = [
                            {
                                "file_path": str(file_path.name),
                                "error_description": "[File Extraction]DOCX processing error",
                                "original_error": f"Failed to extract text from DOCX: {str(e)}",
                                "file_size": file_size,
                            }
                        ]
                        await rag.apipeline_enqueue_error_documents(
                            error_files, track_id
                        )
                        logger.error(
                            f"[File Extraction]Error processing DOCX {file_path.name}: {str(e)}"
                        )
                        return False, track_id

                case ".pptx":
                    try:
                        # Try DOCLING first if configured and available
                        if (
                            global_args.document_loading_engine == "DOCLING"
                            and _is_docling_available()
                        ):
                            content = await asyncio.to_thread(
                                _convert_with_docling, file_path
                            )
                        else:
                            if (
                                global_args.document_loading_engine == "DOCLING"
                                and not _is_docling_available()
                            ):
                                logger.warning(
                                    f"DOCLING engine configured but not available for {file_path.name}. Falling back to python-pptx."
                                )
                            # Use python-pptx (non-blocking via to_thread)
                            content = await asyncio.to_thread(_extract_pptx, file)
                    except Exception as e:
                        error_files = [
                            {
                                "file_path": str(file_path.name),
                                "error_description": "[File Extraction]PPTX processing error",
                                "original_error": f"Failed to extract text from PPTX: {str(e)}",
                                "file_size": file_size,
                            }
                        ]
                        await rag.apipeline_enqueue_error_documents(
                            error_files, track_id
                        )
                        logger.error(
                            f"[File Extraction]Error processing PPTX {file_path.name}: {str(e)}"
                        )
                        return False, track_id

                case ".xlsx":
                    try:
                        # Try DOCLING first if configured and available
                        if (
                            global_args.document_loading_engine == "DOCLING"
                            and _is_docling_available()
                        ):
                            content = await asyncio.to_thread(
                                _convert_with_docling, file_path
                            )
                        else:
                            if (
                                global_args.document_loading_engine == "DOCLING"
                                and not _is_docling_available()
                            ):
                                logger.warning(
                                    f"DOCLING engine configured but not available for {file_path.name}. Falling back to openpyxl."
                                )
                            # Use openpyxl (non-blocking via to_thread)
                            content = await asyncio.to_thread(_extract_xlsx, file)
                    except Exception as e:
                        error_files = [
                            {
                                "file_path": str(file_path.name),
                                "error_description": "[File Extraction]XLSX processing error",
                                "original_error": f"Failed to extract text from XLSX: {str(e)}",
                                "file_size": file_size,
                            }
                        ]
                        await rag.apipeline_enqueue_error_documents(
                            error_files, track_id
                        )
                        logger.error(
                            f"[File Extraction]Error processing XLSX {file_path.name}: {str(e)}"
                        )
                        return False, track_id

                case _:
                    error_files = [
                        {
                            "file_path": str(file_path.name),
                            "error_description": f"[File Extraction]Unsupported file type: {ext}",
                            "original_error": f"File extension {ext} is not supported",
                            "file_size": file_size,
                        }
                    ]
                    await rag.apipeline_enqueue_error_documents(error_files, track_id)
                    logger.error(
                        f"[File Extraction]Unsupported file type: {file_path.name} (extension {ext})"
                    )
                    return False, track_id

        except Exception as e:
            error_files = [
                {
                    "file_path": str(file_path.name),
                    "error_description": "[File Extraction]File format processing error",
                    "original_error": f"Unexpected error during file extracting: {str(e)}",
                    "file_size": file_size,
                }
            ]
            await rag.apipeline_enqueue_error_documents(error_files, track_id)
            logger.error(
                f"[File Extraction]Unexpected error during {file_path.name} extracting: {str(e)}"
            )
            return False, track_id

        # Insert into the RAG queue
        if content:
            # Check if content contains only whitespace characters
            if not content.strip():
                error_files = [
                    {
                        "file_path": str(file_path.name),
                        "error_description": "[File Extraction]File contains only whitespace",
                        "original_error": "File content contains only whitespace characters",
                        "file_size": file_size,
                    }
                ]
                await rag.apipeline_enqueue_error_documents(error_files, track_id)
                logger.warning(
                    f"[File Extraction]File contains only whitespace characters: {file_path.name}"
                )
                return False, track_id

            try:
                await rag.apipeline_enqueue_documents(
                    content, file_paths=file_path.name, track_id=track_id, org_id=org_id
                )

                logger.info(
                    f"Successfully extracted and enqueued file: {file_path.name}"
                )

                # Move file to __enqueued__ directory after enqueuing
                try:
                    enqueued_dir = file_path.parent / "__enqueued__"
                    await asyncio.to_thread(enqueued_dir.mkdir, exist_ok=True)

                    # Generate unique filename to avoid conflicts
                    unique_filename = get_unique_filename_in_enqueued(
                        enqueued_dir, file_path.name
                    )
                    target_path = enqueued_dir / unique_filename

                    # Move the file
                    await asyncio.to_thread(file_path.rename, target_path)
                    logger.debug(
                        f"Moved file to enqueued directory: {file_path.name} -> {unique_filename}"
                    )

                except Exception as move_error:
                    logger.error(
                        f"Failed to move file {file_path.name} to __enqueued__ directory: {move_error}"
                    )
                    # Don't affect the main function's success status

                return True, track_id

            except Exception as e:
                error_files = [
                    {
                        "file_path": str(file_path.name),
                        "error_description": "Document enqueue error",
                        "original_error": f"Failed to enqueue document: {str(e)}",
                        "file_size": file_size,
                    }
                ]
                await rag.apipeline_enqueue_error_documents(error_files, track_id)
                logger.error(f"Error enqueueing document {file_path.name}: {str(e)}")
                return False, track_id
        else:
            error_files = [
                {
                    "file_path": str(file_path.name),
                    "error_description": "No content extracted",
                    "original_error": "No content could be extracted from file",
                    "file_size": file_size,
                }
            ]
            await rag.apipeline_enqueue_error_documents(error_files, track_id)
            logger.error(f"No content extracted from file: {file_path.name}")
            return False, track_id

    except Exception as e:
        # Catch-all for any unexpected errors
        try:
            file_size = file_path.stat().st_size if file_path.exists() else 0
        except Exception:
            file_size = 0

        error_files = [
            {
                "file_path": str(file_path.name),
                "error_description": "Unexpected processing error",
                "original_error": f"Unexpected error: {str(e)}",
                "file_size": file_size,
            }
        ]
        await rag.apipeline_enqueue_error_documents(error_files, track_id)
        logger.error(f"Enqueuing file {file_path.name} error: {str(e)}")
        logger.error(traceback.format_exc())
        return False, track_id
    finally:
        if file_path.name.startswith(temp_prefix):
            try:
                file_path.unlink()
            except Exception as e:
                logger.error(f"Error deleting file {file_path}: {str(e)}")


async def pipeline_index_file(rag: LightRAG, file_path: Path, track_id: str = None, org_id: str = None):
    """Index a file with track_id

    Args:
        rag: LightRAG instance
        file_path: Path to the saved file
        track_id: Optional tracking ID
        org_id: Optional organization ID for multi-tenancy
    """
    try:
        success, returned_track_id = await pipeline_enqueue_file(
            rag, file_path, track_id, org_id=org_id
        )
        if success:
            await rag.apipeline_process_enqueue_documents()

    except Exception as e:
        logger.error(f"Error indexing file {file_path.name}: {str(e)}")
        logger.error(traceback.format_exc())


async def pipeline_index_files(
    rag: LightRAG, file_paths: List[Path], track_id: str = None
):
    """Index multiple files sequentially to avoid high CPU load

    Args:
        rag: LightRAG instance
        file_paths: Paths to the files to index
        track_id: Optional tracking ID to pass to all files
    """
    if not file_paths:
        return
    try:
        enqueued = False

        # Use get_pinyin_sort_key for Chinese pinyin sorting
        sorted_file_paths = sorted(
            file_paths, key=lambda p: get_pinyin_sort_key(str(p))
        )

        # Process files sequentially with track_id
        for file_path in sorted_file_paths:
            success, _ = await pipeline_enqueue_file(rag, file_path, track_id)
            if success:
                enqueued = True

        # Process the queue only if at least one file was successfully enqueued
        if enqueued:
            await rag.apipeline_process_enqueue_documents()
    except Exception as e:
        logger.error(f"Error indexing files: {str(e)}")
        logger.error(traceback.format_exc())


async def pipeline_index_texts(
    rag: LightRAG,
    texts: List[str],
    file_sources: List[str] = None,
    track_id: str = None,
    metadata: dict = None,
    org_id: str = None,
):
    """Index a list of texts with track_id

    Args:
        rag: LightRAG instance
        texts: The texts to index
        file_sources: Sources of the texts
        track_id: Optional tracking ID
        metadata: Optional metadata to associate with the documents
        org_id: Optional organization ID for multi-tenancy
    """
    if not texts:
        return

    normalized_file_sources: list[str] | None = None
    if file_sources:
        normalized_file_sources = [
            normalize_file_path(source) for source in file_sources
        ]
        if len(normalized_file_sources) > len(texts):
            raise ValueError("Number of file sources must not exceed number of texts")
        if len(normalized_file_sources) < len(texts):
            normalized_file_sources.extend(
                [UNKNOWN_FILE_SOURCE] * (len(texts) - len(normalized_file_sources))
            )

    await rag.apipeline_enqueue_documents(
        input=texts, file_paths=normalized_file_sources, track_id=track_id, metadata=metadata, org_id=org_id
    )
    await rag.apipeline_process_enqueue_documents()


async def run_scanning_process(
    rag: LightRAG, doc_manager: DocumentManager, track_id: str = None
):
    """Background task to scan and index documents

    Args:
        rag: LightRAG instance
        doc_manager: DocumentManager instance
        track_id: Optional tracking ID to pass to all scanned files
    """
    try:
        new_files = doc_manager.scan_directory_for_new_files()
        total_files = len(new_files)
        logger.info(f"Found {total_files} files to index.")

        if new_files:
            # Check for files with PROCESSED status and filter them out
            valid_files = []
            processed_files = []

            for file_path in new_files:
                filename = file_path.name
                existing_doc_data = await rag.doc_status.get_doc_by_file_path(filename)

                if existing_doc_data and existing_doc_data.get("status") == "processed":
                    # File is already PROCESSED, skip it with warning
                    processed_files.append(filename)
                    logger.warning(f"Skipping already processed file: {filename}")
                else:
                    # File is new or in non-PROCESSED status, add to processing list
                    valid_files.append(file_path)

            # Process valid files (new files + non-PROCESSED status files)
            if valid_files:
                await pipeline_index_files(rag, valid_files, track_id)
                if processed_files:
                    logger.info(
                        f"Scanning process completed: {len(valid_files)} files Processed {len(processed_files)} skipped."
                    )
                else:
                    logger.info(
                        f"Scanning process completed: {len(valid_files)} files Processed."
                    )
            else:
                logger.info(
                    "No files to process after filtering already processed files."
                )
        else:
            # No new files to index, check if there are any documents in the queue
            logger.info(
                "No upload file found, check if there are any documents in the queue..."
            )
            await rag.apipeline_process_enqueue_documents()

    except Exception as e:
        logger.error(f"Error during scanning process: {str(e)}")
        logger.error(traceback.format_exc())


async def cascade_metadata_to_chunks(
    rag: "LightRAG",
    doc_id: str,
    org_id: str,
    chunk_ids: list[str],
    resource_id: str,
    entry: dict,
) -> dict[str, dict[str, int]]:
    """Background task: propagate a metadata change to the chunks vector index.

    Idempotent. The document's metadata ``entry`` is upserted on each chunk,
    anchored on ``resource_id``: the matching list entry is replaced (or
    appended if absent), preserving other documents' entries on shared chunks.

    Returns ``{"chunks": {updated, failures, not_found}}``. The return value is
    ignored when dispatched via ``BackgroundTasks`` and consumed when the caller
    runs the cascade inline (``wait=true``).
    """
    from lightrag.kg.opensearch_impl import (
        OpenSearchKVStorage,
        OpenSearchVectorDBStorage,
    )
    from lightrag.kg.shared_storage import (
        get_namespace_data,
        get_namespace_lock,
    )

    async def _record_history(message: str) -> None:
        """Append a warning to pipeline_status history_messages."""
        try:
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=rag.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=rag.workspace
            )
            async with pipeline_status_lock:
                history = pipeline_status.get("history_messages")
                if history is None:
                    history = []
                    pipeline_status["history_messages"] = history
                history.append(message)
        except Exception as inner:
            logger.error(
                f"chunk metadata cascade: failed to record pipeline history: {inner}"
            )

    # Chunks are written to two places at ingest — the chunks vector index and
    # ``text_chunks`` KV — so the cascade has to reach both. Only the vector
    # index was ever updated, which is why KG-derived chunks (fetched from KV by
    # id, with no DSL to fall back on) were dropped wholesale by the query-side
    # access filter. Each target is guarded independently so an unexpected
    # backend on one does not silently skip the other.
    text_chunks = getattr(rag, "text_chunks", None)
    vdb_ok = isinstance(rag.chunks_vdb, OpenSearchVectorDBStorage)
    kv_ok = isinstance(text_chunks, OpenSearchKVStorage)
    if not vdb_ok:
        logger.warning(
            f"chunk metadata cascade: doc_id={doc_id} org_id={org_id} "
            f"chunks_vdb is not OpenSearchVectorDBStorage "
            f"({type(rag.chunks_vdb).__name__}) — vector stage skipped"
        )
    if not kv_ok:
        logger.warning(
            f"chunk metadata cascade: doc_id={doc_id} org_id={org_id} "
            f"text_chunks is not OpenSearchKVStorage "
            f"({type(text_chunks).__name__}) — KV stage skipped"
        )
    if not (vdb_ok or kv_ok):
        return {"chunks": _zero_counts(), "text_chunks": _zero_counts()}

    if not chunk_ids:
        logger.info(
            f"chunk metadata cascade: doc_id={doc_id} org_id={org_id} "
            f"no chunks to update"
        )
        return {"chunks": _zero_counts(), "text_chunks": _zero_counts()}

    if not resource_id:
        logger.warning(
            f"chunk metadata cascade skipped: doc_id={doc_id} org_id={org_id} "
            f"document metadata has no resource_id to anchor on"
        )
        return {"chunks": _zero_counts(), "text_chunks": _zero_counts()}

    try:
        result = (
            await rag.chunks_vdb.update_metadata_for_ids(
                record_ids=chunk_ids,
                resource_id=resource_id,
                entry=entry,
            )
            if vdb_ok
            else _zero_counts()
        )
        kv_result = (
            await text_chunks.update_metadata_for_ids(
                record_ids=chunk_ids,
                resource_id=resource_id,
                entry=entry,
            )
            if kv_ok
            else _zero_counts()
        )
        logger.info(
            f"chunk metadata cascade: doc_id={doc_id} org_id={org_id} "
            f"updated={result['updated']} "
            f"failures={result['failures']} "
            f"not_found={result['not_found']} "
            f"kv_updated={kv_result['updated']} "
            f"kv_failures={kv_result['failures']} "
            f"kv_not_found={kv_result['not_found']} "
            f"total_chunks={len(chunk_ids)}"
        )
        # Only report stages that actually ran — a skipped stage already logged
        # its own warning above, and would otherwise look like a zero-update run.
        ran = []
        if vdb_ok:
            ran.append(("chunks", result))
        if kv_ok:
            ran.append(("text_chunks", kv_result))
        for stage, counts in ran:
            if counts["failures"] > 0:
                warning_msg = (
                    f"chunk metadata cascade [{stage}]: doc_id={doc_id} "
                    f"org_id={org_id} had {counts['failures']} failures — "
                    f"see prior logs for details"
                )
                logger.warning(warning_msg)
                await _record_history(warning_msg)
            elif counts["updated"] == 0 and len(chunk_ids) > 0:
                warning_msg = (
                    f"chunk metadata cascade [{stage}]: doc_id={doc_id} "
                    f"org_id={org_id} updated 0 of {len(chunk_ids)} chunks "
                    f"(not_found={counts['not_found']}; chunks may have been deleted)"
                )
                logger.warning(warning_msg)
                await _record_history(warning_msg)
        return {"chunks": result, "text_chunks": kv_result}
    except Exception as e:
        # Never propagate — response may already have been sent. Log loudly.
        error_msg = (
            f"chunk metadata cascade failed: doc_id={doc_id} org_id={org_id} "
            f"error={e}"
        )
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        await _record_history(error_msg)
        failed = {"updated": 0, "failures": len(chunk_ids), "not_found": 0}
        return {"chunks": dict(failed), "text_chunks": dict(failed)}


async def cascade_metadata_to_graph(
    rag: "LightRAG",
    doc_id: str,
    org_id: str,
    chunk_ids: list[str],
    resource_id: str,
    entry: dict,
) -> dict[str, dict[str, int]]:
    """Background task: propagate a metadata change to graph nodes/edges and the
    entity/relation vector indices.

    Locates the document's entities/relations via its chunk IDs and upserts the
    document's metadata ``entry`` on each, anchored on ``resource_id`` (matching
    entry replaced, or appended if absent — so the change reaches even shared
    records that never carried this doc's entry). Other documents' entries are
    preserved. Mirrors the change onto ``entities_vdb`` / ``relationships_vdb``
    using record IDs derived from the affected entity names and edge pairs.

    Idempotent. Never raises — the HTTP response may already have been sent.

    Returns ``{"nodes": ..., "edges": ..., "entities_vdb": ...,
    "relations_vdb": ...}``, each a ``{updated, failures, not_found}`` dict. The
    return value is ignored when dispatched via ``BackgroundTasks`` and consumed
    when the caller runs the cascade inline (``wait=true``).
    """
    from lightrag.kg.opensearch_impl import (
        OpenSearchGraphStorage,
        OpenSearchVectorDBStorage,
    )
    from lightrag.kg.shared_storage import (
        get_namespace_data,
        get_namespace_lock,
    )

    async def _record_history(message: str) -> None:
        """Append a warning to pipeline_status history_messages."""
        try:
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=rag.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=rag.workspace
            )
            async with pipeline_status_lock:
                history = pipeline_status.get("history_messages")
                if history is None:
                    history = []
                    pipeline_status["history_messages"] = history
                history.append(message)
        except Exception as inner:
            logger.error(
                f"graph metadata cascade: failed to record pipeline history: {inner}"
            )

    # Defensive: route should already have guarded this, but if a backend was
    # swapped at runtime we still want to fail soft.
    if (
        not isinstance(rag.chunk_entity_relation_graph, OpenSearchGraphStorage)
        or not isinstance(rag.entities_vdb, OpenSearchVectorDBStorage)
        or not isinstance(rag.relationships_vdb, OpenSearchVectorDBStorage)
    ):
        logger.warning(
            f"graph metadata cascade skipped: doc_id={doc_id} org_id={org_id} "
            f"graph/entity/relation storage is not OpenSearch-backed"
        )
        return _zero_graph_counts()

    if not chunk_ids:
        logger.info(
            f"graph metadata cascade: doc_id={doc_id} org_id={org_id} "
            f"no chunks to resolve entities/relations from"
        )
        return _zero_graph_counts()

    if not resource_id:
        logger.warning(
            f"graph metadata cascade skipped: doc_id={doc_id} org_id={org_id} "
            f"document metadata has no resource_id to anchor on"
        )
        return _zero_graph_counts()

    try:
        graph_result = await rag.chunk_entity_relation_graph.update_metadata_by_chunk_ids(
            chunk_ids=chunk_ids,
            resource_id=resource_id,
            entry=entry,
        )

        # Derive vector-index record IDs from the affected names/pairs. The
        # relation vdb stores a record under whichever orientation it was
        # created with, so try both forward and reverse IDs; the missing one is
        # counted as not_found and is harmless.
        entity_ids = [
            compute_mdhash_id(str(name), prefix="ent-")
            for name in graph_result["entity_names"]
        ]
        rel_ids = set()
        for src, tgt in graph_result["edge_pairs"]:
            if src is None or tgt is None:
                continue
            rel_ids.add(compute_mdhash_id(f"{src}{tgt}", prefix="rel-"))
            rel_ids.add(compute_mdhash_id(f"{tgt}{src}", prefix="rel-"))

        entity_vdb_result = await rag.entities_vdb.update_metadata_for_ids(
            record_ids=entity_ids,
            resource_id=resource_id,
            entry=entry,
        )
        relation_vdb_result = await rag.relationships_vdb.update_metadata_for_ids(
            record_ids=list(rel_ids),
            resource_id=resource_id,
            entry=entry,
        )

        logger.info(
            f"graph metadata cascade: doc_id={doc_id} org_id={org_id} "
            f"nodes={graph_result['nodes']} edges={graph_result['edges']} "
            f"entities_vdb={entity_vdb_result} relations_vdb={relation_vdb_result}"
        )

        total_failures = (
            graph_result["nodes"]["failures"]
            + graph_result["edges"]["failures"]
            + entity_vdb_result["failures"]
            + relation_vdb_result["failures"]
        )
        total_updated = (
            graph_result["nodes"]["updated"]
            + graph_result["edges"]["updated"]
            + entity_vdb_result["updated"]
            + relation_vdb_result["updated"]
        )
        matched = len(graph_result["entity_names"]) + len(graph_result["edge_pairs"])
        if total_failures > 0:
            warning_msg = (
                f"graph metadata cascade: doc_id={doc_id} org_id={org_id} "
                f"had {total_failures} failures — see prior logs for details"
            )
            logger.warning(warning_msg)
            await _record_history(warning_msg)
        elif matched > 0 and total_updated == 0:
            warning_msg = (
                f"graph metadata cascade: doc_id={doc_id} org_id={org_id} "
                f"updated 0 of {matched} matched entities/relations (drift between "
                f"doc-status snapshot and stored graph metadata)"
            )
            logger.warning(warning_msg)
            await _record_history(warning_msg)
        return {
            "nodes": graph_result["nodes"],
            "edges": graph_result["edges"],
            "entities_vdb": entity_vdb_result,
            "relations_vdb": relation_vdb_result,
        }
    except Exception as e:
        # Never propagate — response may already have been sent. Log loudly.
        error_msg = (
            f"graph metadata cascade failed: doc_id={doc_id} org_id={org_id} "
            f"error={e}"
        )
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        await _record_history(error_msg)
        failed = _zero_graph_counts()
        for stage in failed.values():
            stage["failures"] = 1
        return failed


_MAX_DELETION_JOBS = 100


class DeletionJobStatus(BaseModel):
    status: Literal["running", "completed", "failed"]
    deleted_count: int = 0
    failed_count: int = 0


async def background_delete_documents(
    rag: LightRAG,
    doc_manager: DocumentManager,
    doc_ids: list[str],
    job_id: str,
    delete_file: bool = False,
    delete_llm_cache: bool = False,
):
    """Background task to delete multiple documents"""
    from lightrag.kg.shared_storage import (
        get_namespace_data,
        get_namespace_lock,
    )

    pipeline_status = await get_namespace_data(
        "pipeline_status", workspace=rag.workspace
    )
    pipeline_status_lock = get_namespace_lock(
        "pipeline_status", workspace=rag.workspace
    )
    deletion_jobs = await get_namespace_data("deletion_jobs", workspace=rag.workspace)

    total_docs = len(doc_ids)
    deleted_count = 0

    # Double-check pipeline status before proceeding
    async with pipeline_status_lock:
        if pipeline_status.get("busy", False):
            logger.warning("Error: Unexpected pipeline busy state, aborting deletion.")
            deletion_jobs[job_id] = DeletionJobStatus(
                status="failed", failed_count=total_docs
            ).model_dump()
            return  # Abort deletion operation

        # Set pipeline status to busy for deletion
        pipeline_status.update(
            {
                "busy": True,
                # Job name can not be changed, it's verified in adelete_by_doc_id()
                "job_name": f"Deleting {total_docs} Documents",
                "job_start": datetime.now().isoformat(),
                "docs": total_docs,
                "batchs": total_docs,
                "cur_batch": 0,
                "latest_message": "Starting document deletion process",
            }
        )
        # Use slice assignment to clear the list in place
        pipeline_status["history_messages"][:] = ["Starting document deletion process"]
        if delete_llm_cache:
            pipeline_status["history_messages"].append(
                "LLM cache cleanup requested for this deletion job"
            )

    try:
        # Loop through each document ID and delete them one by one
        for i, doc_id in enumerate(doc_ids, 1):
            # Check for cancellation at the start of each document deletion
            async with pipeline_status_lock:
                if pipeline_status.get("cancellation_requested", False):
                    cancel_msg = f"Deletion cancelled by user at document {i}/{total_docs}. {deleted_count} deleted, {total_docs - i + 1} remaining."
                    logger.info(cancel_msg)
                    pipeline_status["latest_message"] = cancel_msg
                    pipeline_status["history_messages"].append(cancel_msg)
                    break  # Exit the loop, remaining documents unchanged

                start_msg = f"Deleting document {i}/{total_docs}: {doc_id}"
                logger.info(start_msg)
                pipeline_status["cur_batch"] = i
                pipeline_status["latest_message"] = start_msg
                pipeline_status["history_messages"].append(start_msg)

            file_path = "#"
            try:
                result = await rag.adelete_by_doc_id(
                    doc_id, delete_llm_cache=delete_llm_cache
                )
                file_path = (
                    getattr(result, "file_path", "-") if "result" in locals() else "-"
                )
                if result.status == "success":
                    deleted_count += 1
                    success_msg = (
                        f"Document deleted {i}/{total_docs}: {doc_id}[{file_path}]"
                    )
                    logger.info(success_msg)
                    async with pipeline_status_lock:
                        pipeline_status["history_messages"].append(success_msg)

                    # Handle file deletion if requested and file_path is available
                    if (
                        delete_file
                        and result.file_path
                        and result.file_path != "unknown_source"
                    ):
                        try:
                            deleted_files = []
                            # SECURITY FIX: Use secure path validation to prevent arbitrary file deletion
                            safe_file_path = validate_file_path_security(
                                result.file_path, doc_manager.input_dir
                            )

                            if safe_file_path is None:
                                # Security violation detected - log and skip file deletion
                                security_msg = f"Security violation: Unsafe file path detected for deletion - {result.file_path}"
                                logger.warning(security_msg)
                                async with pipeline_status_lock:
                                    pipeline_status["latest_message"] = security_msg
                                    pipeline_status["history_messages"].append(
                                        security_msg
                                    )
                            else:
                                # check and delete files from input_dir directory
                                if safe_file_path.exists():
                                    try:
                                        safe_file_path.unlink()
                                        deleted_files.append(safe_file_path.name)
                                        file_delete_msg = f"Successfully deleted input_dir file: {result.file_path}"
                                        logger.info(file_delete_msg)
                                        async with pipeline_status_lock:
                                            pipeline_status["latest_message"] = (
                                                file_delete_msg
                                            )
                                            pipeline_status["history_messages"].append(
                                                file_delete_msg
                                            )
                                    except Exception as file_error:
                                        file_error_msg = f"Failed to delete input_dir file {result.file_path}: {str(file_error)}"
                                        logger.debug(file_error_msg)
                                        async with pipeline_status_lock:
                                            pipeline_status["latest_message"] = (
                                                file_error_msg
                                            )
                                            pipeline_status["history_messages"].append(
                                                file_error_msg
                                            )

                                # Also check and delete files from __enqueued__ directory
                                enqueued_dir = doc_manager.input_dir / "__enqueued__"
                                if enqueued_dir.exists():
                                    # SECURITY FIX: Validate that the file path is safe before processing
                                    # Only proceed if the original path validation passed
                                    base_name = Path(result.file_path).stem
                                    extension = Path(result.file_path).suffix

                                    # Search for exact match and files with numeric suffixes
                                    for enqueued_file in enqueued_dir.glob(
                                        f"{base_name}*{extension}"
                                    ):
                                        # Additional security check: ensure enqueued file is within enqueued directory
                                        safe_enqueued_path = (
                                            validate_file_path_security(
                                                enqueued_file.name, enqueued_dir
                                            )
                                        )
                                        if safe_enqueued_path is not None:
                                            try:
                                                enqueued_file.unlink()
                                                deleted_files.append(enqueued_file.name)
                                                logger.info(
                                                    f"Successfully deleted enqueued file: {enqueued_file.name}"
                                                )
                                            except Exception as enqueued_error:
                                                file_error_msg = f"Failed to delete enqueued file {enqueued_file.name}: {str(enqueued_error)}"
                                                logger.debug(file_error_msg)
                                                async with pipeline_status_lock:
                                                    pipeline_status[
                                                        "latest_message"
                                                    ] = file_error_msg
                                                    pipeline_status[
                                                        "history_messages"
                                                    ].append(file_error_msg)
                                        else:
                                            security_msg = f"Security violation: Unsafe enqueued file path detected - {enqueued_file.name}"
                                            logger.warning(security_msg)

                            if deleted_files == []:
                                file_error_msg = f"File deletion skipped, missing or unsafe file: {result.file_path}"
                                logger.warning(file_error_msg)
                                async with pipeline_status_lock:
                                    pipeline_status["latest_message"] = file_error_msg
                                    pipeline_status["history_messages"].append(
                                        file_error_msg
                                    )

                        except Exception as file_error:
                            file_error_msg = f"Failed to delete file {result.file_path}: {str(file_error)}"
                            logger.error(file_error_msg)
                            async with pipeline_status_lock:
                                pipeline_status["latest_message"] = file_error_msg
                                pipeline_status["history_messages"].append(
                                    file_error_msg
                                )
                    elif delete_file:
                        no_file_msg = (
                            f"File deletion skipped, missing file path: {doc_id}"
                        )
                        logger.warning(no_file_msg)
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = no_file_msg
                            pipeline_status["history_messages"].append(no_file_msg)
                else:
                    error_msg = f"Failed to delete {i}/{total_docs}: {doc_id}[{file_path}] - {result.message}"
                    logger.error(error_msg)
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = error_msg
                        pipeline_status["history_messages"].append(error_msg)

            except Exception as e:
                error_msg = f"Error deleting document {i}/{total_docs}: {doc_id}[{file_path}] - {str(e)}"
                logger.error(error_msg)
                logger.error(traceback.format_exc())
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = error_msg
                    pipeline_status["history_messages"].append(error_msg)

    except Exception as e:
        error_msg = f"Critical error during batch deletion: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        async with pipeline_status_lock:
            pipeline_status["history_messages"].append(error_msg)
    finally:
        # Final summary and check for pending requests
        async with pipeline_status_lock:
            pipeline_status["busy"] = False
            pipeline_status["pending_requests"] = False  # Reset pending requests flag
            pipeline_status["cancellation_requested"] = (
                False  # Always reset cancellation flag
            )
            failed_count = total_docs - deleted_count
            deletion_jobs[job_id] = DeletionJobStatus(
                status="failed" if failed_count else "completed",
                deleted_count=deleted_count,
                failed_count=failed_count,
            ).model_dump()
            completion_msg = f"Deletion completed: {deleted_count} successful, {failed_count} failed"
            pipeline_status["latest_message"] = completion_msg
            pipeline_status["history_messages"].append(completion_msg)

            # Check if there are pending document indexing requests
            has_pending_request = pipeline_status.get("request_pending", False)

        # If there are pending requests, start document processing pipeline
        if has_pending_request:
            try:
                logger.info(
                    "Processing pending document indexing requests after deletion"
                )
                await rag.apipeline_process_enqueue_documents()
            except Exception as e:
                logger.error(f"Error processing pending documents after deletion: {e}")


def create_document_routes(
    rag: LightRAG, doc_manager: DocumentManager, api_key: Optional[str] = None
):
    # Create combined auth dependency for document routes
    combined_auth = get_combined_auth_dependency(api_key)

    @router.post(
        "/scan", response_model=ScanResponse, dependencies=[Depends(combined_auth)]
    )
    async def scan_for_new_documents(
        background_tasks: BackgroundTasks, http_request: Request
    ):
        """
        Trigger the scanning process for new documents.

        This endpoint initiates a background task that scans the input directory for new documents
        and processes them. If a scanning process is already running, it returns a status indicating
        that fact.

        Returns:
            ScanResponse: A response object containing the scanning status and track_id
        """
        # Files in the input folder carry no organization.
        refuse_org_scoped(http_request, "Scanning the input folder")
        # Generate track_id with "scan" prefix for scanning operation
        track_id = generate_track_id("scan")

        # Start the scanning process in the background with track_id
        background_tasks.add_task(run_scanning_process, rag, doc_manager, track_id)
        return ScanResponse(
            status="scanning_started",
            message="Scanning process has been initiated in the background",
            track_id=track_id,
        )

    @router.post(
        "/upload", response_model=InsertResponse, dependencies=[Depends(combined_auth)]
    )
    async def upload_to_input_dir(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        x_org_id: str = Header(..., alias="X-Org-Id", description="Organization ID for multi-tenancy (required)"),
    ):
        """
        Upload a file to the input directory and index it.

        This API endpoint accepts a file through an HTTP POST request, checks if the
        uploaded file is of a supported type, saves it in the specified input directory,
        indexes it for retrieval, and returns a success status with relevant details.

        **File Size Limit:**
        - Configurable via `MAX_UPLOAD_SIZE` environment variable (default: 100MB)
        - Set to `None` or `0` for unlimited upload size
        - Returns HTTP 413 (Request Entity Too Large) if file exceeds limit

        **Duplicate Detection Behavior:**

        This endpoint handles two types of duplicate scenarios differently:

        1. **Filename Duplicate (Synchronous Detection)**:
           - Detected immediately before file processing
           - Returns `status="duplicated"` with the existing document's track_id
           - Two cases:
             - If filename exists in document storage: returns existing track_id
             - If filename exists in file system only: returns empty track_id ("")

        2. **Content Duplicate (Asynchronous Detection)**:
           - Detected during background processing after content extraction
           - Returns `status="success"` with a new track_id immediately
           - The duplicate is detected later when processing the file content
           - Use `/documents/track_status/{track_id}` to check the final result:
             - Document will have `status="FAILED"`
             - `error_msg` contains "File already exists. Original doc_id: xxx"
             - `metadata.is_duplicate=true` with reference to original document
             - `metadata.original_doc_id` points to the existing document
             - `metadata.original_track_id` shows the original upload's track_id

        **Why Different Behavior?**
        - Filename check is fast (simple lookup), done synchronously
        - Content extraction is expensive (PDF/DOCX parsing), done asynchronously
        - This design prevents blocking the client during expensive operations

        Args:
            background_tasks: FastAPI BackgroundTasks for async processing
            file (UploadFile): The file to be uploaded. It must have an allowed extension.

        Returns:
            InsertResponse: A response object containing the upload status and a message.
                - status="success": File accepted and queued for processing
                - status="duplicated": Filename already exists (see track_id for existing document)

        Raises:
            HTTPException: If the file type is not supported (400), file too large (413), or other errors occur (500).
        """
        try:
            # Sanitize filename to prevent Path Traversal attacks
            safe_filename = sanitize_filename(file.filename, doc_manager.input_dir)

            if not doc_manager.is_supported_file(safe_filename):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type. Supported types: {doc_manager.supported_extensions}",
                )

            # Check file size limit (if configured)
            if (
                global_args.max_upload_size is not None
                and global_args.max_upload_size > 0
            ):
                # Safe access to file size (not available in older Starlette versions)
                file_size = getattr(file, "size", None)

                # Pre-flight size check (only if size is available)
                if file_size is not None:
                    if file_size > global_args.max_upload_size:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File too large. Maximum size: {global_args.max_upload_size / 1024 / 1024:.1f}MB, uploaded: {file_size / 1024 / 1024:.1f}MB",
                        )
                else:
                    # If size not available, we'll check during streaming
                    logger.debug(
                        f"File size not available in UploadFile for {safe_filename}, will check during streaming"
                    )

            # Check if filename already exists in doc_status storage
            existing_doc_data = await rag.doc_status.get_doc_by_file_path(safe_filename)
            if existing_doc_data and record_org(existing_doc_data) != x_org_id:
                # File names are unique across the whole server, so another
                # organization's file still blocks this one; say so without
                # revealing its status or track.
                return InsertResponse(
                    status="duplicated",
                    message=f"A file named '{safe_filename}' already exists on this server. Rename the file and upload it again.",
                    track_id="",
                )
            if existing_doc_data:
                # Get document status and track_id from existing document
                status = existing_doc_data.get("status", "unknown")
                # Use `or ""` to handle both missing key and None value (e.g., legacy rows without track_id)
                existing_track_id = existing_doc_data.get("track_id") or ""
                return InsertResponse(
                    status="duplicated",
                    message=f"File '{safe_filename}' already exists in document storage (Status: {status}).",
                    track_id=existing_track_id,
                )

            file_path = doc_manager.input_dir / safe_filename
            # Check if file already exists in file system
            if file_path.exists():
                return InsertResponse(
                    status="duplicated",
                    message=f"File '{safe_filename}' already exists in the input directory.",
                    track_id="",
                )

            # Async streaming write with size check
            bytes_written = 0
            chunk_size = 1024 * 1024  # 1MB chunks
            needs_cleanup = False

            async with aiofiles.open(file_path, "wb") as out_file:
                while True:
                    # Read chunk from upload stream
                    chunk = await file.read(chunk_size)
                    if not chunk:
                        break

                    # Check size limit during streaming (if not checked before)
                    if (
                        global_args.max_upload_size is not None
                        and global_args.max_upload_size > 0
                    ):
                        bytes_written += len(chunk)
                        if bytes_written > global_args.max_upload_size:
                            needs_cleanup = True
                            break

                    # Write chunk to file
                    await out_file.write(chunk)

            # Cleanup after file is closed
            if needs_cleanup:
                try:
                    file_path.unlink()
                except Exception as cleanup_error:
                    logger.error(
                        f"Error cleaning up oversized file {safe_filename}: {cleanup_error}"
                    )

                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum size: {global_args.max_upload_size / 1024 / 1024:.1f}MB, uploaded: {bytes_written / 1024 / 1024:.1f}MB",
                )

            track_id = generate_track_id("upload")

            # Add to background tasks and get track_id
            background_tasks.add_task(pipeline_index_file, rag, file_path, track_id, org_id=x_org_id)

            return InsertResponse(
                status="success",
                message=f"File '{safe_filename}' uploaded successfully. Processing will continue in background.",
                track_id=track_id,
            )

        except HTTPException:
            # Re-raise HTTP exceptions (400, 413, etc.)
            raise
        except Exception as e:
            logger.error(f"Error /documents/upload: {file.filename}: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/text", response_model=InsertResponse, dependencies=[Depends(combined_auth)]
    )
    async def insert_text(
        request: InsertTextRequest,
        background_tasks: BackgroundTasks,
        x_org_id: str = Header(..., alias="X-Org-Id", description="Organization ID for multi-tenancy (required)"),
    ):
        """
        Insert text into the RAG system.

        This endpoint allows you to insert text data into the RAG system for later retrieval
        and use in generating responses.

        Args:
            request (InsertTextRequest): The request body containing the text to be inserted.
            background_tasks: FastAPI BackgroundTasks for async processing

        Returns:
            InsertResponse: A response object containing the status of the operation.

        Raises:
            HTTPException: If an error occurs during text processing (500).
        """
        try:
            # Check whether this (knowledgebase_id, file_source) tuple already
            # exists in doc_status. Reproduce the doc_id hash used at ingestion
            # (kb_id + normalized file_path) and look it up by ID — this is
            # naturally tenant-scoped without needing extra fields on the
            # doc_status schema.
            kb_id_for_lookup = (request.metadata or {}).get("knowledgebase_id") or ""
            if (
                request.file_source
                and request.file_source.strip()
                and request.file_source != "unknown_source"
            ):
                normalized_source = normalize_file_path(request.file_source)
                expected_doc_id = compute_mdhash_id(
                    f"{kb_id_for_lookup}::{normalized_source}", prefix="doc-"
                )
                existing_doc_data = await rag.doc_status.get_by_id(expected_doc_id)
                if existing_doc_data:
                    # Get document status and track_id from existing document
                    status = existing_doc_data.get("status", "unknown")
                    # Use `or ""` to handle both missing key and None value (e.g., legacy rows without track_id)
                    existing_track_id = existing_doc_data.get("track_id") or ""
                    return InsertResponse(
                        status="duplicated",
                        message=f"File source '{request.file_source}' already exists in document storage (Status: {status}).",
                        track_id=existing_track_id,
                    )

            # Generate track_id for text insertion
            track_id = generate_track_id("insert")

            background_tasks.add_task(
                pipeline_index_texts,
                rag,
                [request.text],
                file_sources=[request.file_source],
                track_id=track_id,
                metadata=request.metadata,
                org_id=x_org_id,
            )

            return InsertResponse(
                status="success",
                message="Text successfully received. Processing will continue in background.",
                track_id=track_id,
            )
        except Exception as e:
            logger.error(f"Error /documents/text: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/texts",
        response_model=InsertResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def insert_texts(
        request: InsertTextsRequest,
        background_tasks: BackgroundTasks,
        x_org_id: str = Header(..., alias="X-Org-Id", description="Organization ID for multi-tenancy (required)"),
    ):
        """
        Insert multiple texts into the RAG system.

        This endpoint allows you to insert multiple text entries into the RAG system
        in a single request.

        Args:
            request (InsertTextsRequest): The request body containing the list of texts.
            background_tasks: FastAPI BackgroundTasks for async processing

        Returns:
            InsertResponse: A response object containing the status of the operation.

        Raises:
            HTTPException: If an error occurs during text processing (500).
        """
        try:
            # Check whether any (knowledgebase_id, file_source) tuple already
            # exists in doc_status. Reproduce the doc_id hash used at ingestion
            # (kb_id + normalized file_path) and look it up by ID — naturally
            # tenant-scoped without extra fields on the doc_status schema.
            kb_id_for_lookup = (request.metadata or {}).get("knowledgebase_id") or ""
            if request.file_sources:
                for file_source in request.file_sources:
                    if (
                        file_source
                        and file_source.strip()
                        and file_source != "unknown_source"
                    ):
                        normalized_source = normalize_file_path(file_source)
                        expected_doc_id = compute_mdhash_id(
                            f"{kb_id_for_lookup}::{normalized_source}",
                            prefix="doc-",
                        )
                        existing_doc_data = await rag.doc_status.get_by_id(
                            expected_doc_id
                        )
                        if existing_doc_data:
                            # Get document status and track_id from existing document
                            status = existing_doc_data.get("status", "unknown")
                            # Use `or ""` to handle both missing key and None value (e.g., legacy rows without track_id)
                            existing_track_id = existing_doc_data.get("track_id") or ""
                            return InsertResponse(
                                status="duplicated",
                                message=f"File source '{file_source}' already exists in document storage (Status: {status}).",
                                track_id=existing_track_id,
                            )

            # Generate track_id for texts insertion
            track_id = generate_track_id("insert")

            background_tasks.add_task(
                pipeline_index_texts,
                rag,
                request.texts,
                file_sources=request.file_sources,
                track_id=track_id,
                metadata=request.metadata,
                org_id=x_org_id,
            )

            return InsertResponse(
                status="success",
                message="Texts successfully received. Processing will continue in background.",
                track_id=track_id,
            )
        except Exception as e:
            logger.error(f"Error /documents/texts: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.delete(
        "", response_model=ClearDocumentsResponse, dependencies=[Depends(combined_auth)]
    )
    async def clear_documents(http_request: Request):
        """
        Clear all documents from the RAG system.

        This endpoint deletes all documents, entities, relationships, and files from the system.
        It uses the storage drop methods to properly clean up all data and removes all files
        from the input directory.

        Returns:
            ClearDocumentsResponse: A response object containing the status and message.
                - status="success":           All documents and files were successfully cleared.
                - status="partial_success":   Document clear job exit with some errors.
                - status="busy":              Operation could not be completed because the pipeline is busy.
                - status="fail":              All storage drop operations failed, with message
                - message: Detailed information about the operation results, including counts
                  of deleted files and any errors encountered.

        Raises:
            HTTPException: Raised when a serious error occurs during the clearing process,
                          with status code 500 and error details in the detail field.
        """
        refuse_org_scoped(http_request, "Clearing all documents")
        from lightrag.kg.shared_storage import (
            get_namespace_data,
            get_namespace_lock,
        )

        # Get pipeline status and lock
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=rag.workspace
        )

        # Check and set status with lock
        async with pipeline_status_lock:
            if pipeline_status.get("busy", False):
                return ClearDocumentsResponse(
                    status="busy",
                    message="Cannot clear documents while pipeline is busy",
                )
            # Set busy to true
            pipeline_status.update(
                {
                    "busy": True,
                    "job_name": "Clearing Documents",
                    "job_start": datetime.now().isoformat(),
                    "docs": 0,
                    "batchs": 0,
                    "cur_batch": 0,
                    "request_pending": False,  # Clear any previous request
                    "latest_message": "Starting document clearing process",
                }
            )
            # Cleaning history_messages without breaking it as a shared list object
            del pipeline_status["history_messages"][:]
            pipeline_status["history_messages"].append(
                "Starting document clearing process"
            )

        try:
            # Use drop method to clear all data
            drop_tasks = []
            storages = [
                rag.text_chunks,
                rag.full_docs,
                rag.full_entities,
                rag.full_relations,
                rag.entity_chunks,
                rag.relation_chunks,
                rag.entities_vdb,
                rag.relationships_vdb,
                rag.chunks_vdb,
                rag.chunk_entity_relation_graph,
                rag.doc_status,
            ]

            # Log storage drop start
            if "history_messages" in pipeline_status:
                pipeline_status["history_messages"].append(
                    "Starting to drop storage components"
                )

            for storage in storages:
                if storage is not None:
                    drop_tasks.append(storage.drop())

            # Wait for all drop tasks to complete
            drop_results = await asyncio.gather(*drop_tasks, return_exceptions=True)

            # Check for errors and log results
            errors = []
            storage_success_count = 0
            storage_error_count = 0

            for i, result in enumerate(drop_results):
                storage_name = storages[i].__class__.__name__
                if isinstance(result, Exception):
                    error_msg = f"Error dropping {storage_name}: {str(result)}"
                    errors.append(error_msg)
                    logger.error(error_msg)
                    storage_error_count += 1
                else:
                    namespace = storages[i].namespace
                    workspace = storages[i].workspace
                    logger.info(
                        f"Successfully dropped {storage_name}: {workspace}/{namespace}"
                    )
                    storage_success_count += 1

            # Log storage drop results
            if "history_messages" in pipeline_status:
                if storage_error_count > 0:
                    pipeline_status["history_messages"].append(
                        f"Dropped {storage_success_count} storage components with {storage_error_count} errors"
                    )
                else:
                    pipeline_status["history_messages"].append(
                        f"Successfully dropped all {storage_success_count} storage components"
                    )

            # If all storage operations failed, return error status and don't proceed with file deletion
            if storage_success_count == 0 and storage_error_count > 0:
                error_message = "All storage drop operations failed. Aborting document clearing process."
                logger.error(error_message)
                if "history_messages" in pipeline_status:
                    pipeline_status["history_messages"].append(error_message)
                return ClearDocumentsResponse(status="fail", message=error_message)

            # Log file deletion start
            if "history_messages" in pipeline_status:
                pipeline_status["history_messages"].append(
                    "Starting to delete files in input directory"
                )

            # Delete only files in the current directory, preserve files in subdirectories
            deleted_files_count = 0
            file_errors_count = 0

            for file_path in doc_manager.input_dir.glob("*"):
                if file_path.is_file():
                    try:
                        file_path.unlink()
                        deleted_files_count += 1
                    except Exception as e:
                        logger.error(f"Error deleting file {file_path}: {str(e)}")
                        file_errors_count += 1

            # Log file deletion results
            if "history_messages" in pipeline_status:
                if file_errors_count > 0:
                    pipeline_status["history_messages"].append(
                        f"Deleted {deleted_files_count} files with {file_errors_count} errors"
                    )
                    errors.append(f"Failed to delete {file_errors_count} files")
                else:
                    pipeline_status["history_messages"].append(
                        f"Successfully deleted {deleted_files_count} files"
                    )

            # Prepare final result message
            final_message = ""
            if errors:
                final_message = f"Cleared documents with some errors. Deleted {deleted_files_count} files."
                status = "partial_success"
            else:
                final_message = f"All documents cleared successfully. Deleted {deleted_files_count} files."
                status = "success"

            # Log final result
            if "history_messages" in pipeline_status:
                pipeline_status["history_messages"].append(final_message)

            # Return response based on results
            return ClearDocumentsResponse(status=status, message=final_message)
        except Exception as e:
            error_msg = f"Error clearing documents: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            if "history_messages" in pipeline_status:
                pipeline_status["history_messages"].append(error_msg)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            # Reset busy status after completion
            async with pipeline_status_lock:
                pipeline_status["busy"] = False
                completion_msg = "Document clearing process completed"
                pipeline_status["latest_message"] = completion_msg
                if "history_messages" in pipeline_status:
                    pipeline_status["history_messages"].append(completion_msg)

    @router.get(
        "/pipeline_status",
        dependencies=[Depends(combined_auth)],
        response_model=PipelineStatusResponse,
    )
    async def get_pipeline_status(http_request: Request) -> PipelineStatusResponse:
        """
        Get the current status of the document indexing pipeline.

        This endpoint returns information about the current state of the document processing pipeline,
        including the processing status, progress information, and history messages.

        Returns:
            PipelineStatusResponse: A response object containing:
                - autoscanned (bool): Whether auto-scan has started
                - busy (bool): Whether the pipeline is currently busy
                - job_name (str): Current job name (e.g., indexing files/indexing texts)
                - job_start (str, optional): Job start time as ISO format string
                - docs (int): Total number of documents to be indexed
                - batchs (int): Number of batches for processing documents
                - cur_batch (int): Current processing batch
                - request_pending (bool): Flag for pending request for processing
                - latest_message (str): Latest message from pipeline processing
                - history_messages (List[str], optional): List of history messages (limited to latest 1000 entries,
                  with truncation message if more than 1000 messages exist)

        Raises:
            HTTPException: If an error occurs while retrieving pipeline status (500)
        """
        try:
            from lightrag.kg.shared_storage import (
                get_namespace_data,
                get_namespace_lock,
                get_all_update_flags_status,
            )

            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=rag.workspace
            )

            org_id = request_org_id(http_request)
            if org_id is not None:
                # One pipeline serves every organization, and its job name and
                # history name other organizations' files, documents and
                # entities. An organization sees whether it is busy and its own
                # backlog (pending and processing documents) only.
                async with get_namespace_lock(
                    "pipeline_status", workspace=rag.workspace
                ):
                    busy = bool(pipeline_status.get("busy", False))
                    request_pending = bool(pipeline_status.get("request_pending", False))
                counts = await rag.doc_status.get_all_status_counts(org_id=org_id)
                backlog = sum(
                    counts.get(key, 0)
                    for key in (DocStatus.PENDING.value, DocStatus.PROCESSING.value)
                )
                return PipelineStatusResponse(
                    busy=busy,
                    request_pending=request_pending,
                    job_name="",
                    docs=backlog,
                    latest_message="",
                    history_messages=[],
                )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=rag.workspace
            )

            # Get update flags status for all namespaces
            update_status = await get_all_update_flags_status(workspace=rag.workspace)

            # Convert MutableBoolean objects to regular boolean values
            processed_update_status = {}
            for namespace, flags in update_status.items():
                processed_flags = []
                for flag in flags:
                    # Handle both multiprocess and single process cases
                    if hasattr(flag, "value"):
                        processed_flags.append(bool(flag.value))
                    else:
                        processed_flags.append(bool(flag))
                processed_update_status[namespace] = processed_flags

            async with pipeline_status_lock:
                # Convert to regular dict if it's a Manager.dict
                status_dict = dict(pipeline_status)

            # Add processed update_status to the status dictionary
            status_dict["update_status"] = processed_update_status

            # Convert history_messages to a regular list if it's a Manager.list
            # and limit to latest 1000 entries with truncation message if needed
            if "history_messages" in status_dict:
                history_list = list(status_dict["history_messages"])
                total_count = len(history_list)

                if total_count > 1000:
                    # Calculate truncated message count
                    truncated_count = total_count - 1000

                    # Take only the latest 1000 messages
                    latest_messages = history_list[-1000:]

                    # Add truncation message at the beginning
                    truncation_message = (
                        f"[Truncated history messages: {truncated_count}/{total_count}]"
                    )
                    status_dict["history_messages"] = [
                        truncation_message
                    ] + latest_messages
                else:
                    # No truncation needed, return all messages
                    status_dict["history_messages"] = history_list

            # Ensure job_start is properly formatted as a string with timezone information
            if "job_start" in status_dict and status_dict["job_start"]:
                # Use format_datetime to ensure consistent formatting
                status_dict["job_start"] = format_datetime(status_dict["job_start"])

            return PipelineStatusResponse(**status_dict)
        except Exception as e:
            logger.error(f"Error getting pipeline status: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/health", dependencies=[Depends(combined_auth)])
    async def document_health(
        http_request: Request,
        include_class: Optional[str] = Query(
            None,
            description=(
                "Also return the full listing for one class "
                "(healthy, orphan, shared, inert, empty)"
            ),
        ),
    ) -> Dict[str, Any]:
        """Audit chunk ownership and tenant metadata across every document.

        Chunk IDs are content hashes, so one chunk record can belong to several
        documents and ``full_doc_id`` names only one owner. A document can
        therefore own its chunks, share them with a sibling, or point at chunks
        that no longer exist — and "it appears in the list" distinguishes none
        of those. This classifies all of them and reports the storage integrity
        invariants (KV/vector divergence, chunks missing metadata, cross-org
        entries), which should all read zero.

        It does not decide whether a document is live: that lives in the
        upstream system of record. ``resource_id`` is returned for the
        actionable ones so the caller can adjudicate.

        Scans the full chunk and document indices, so it is proportional to
        corpus size — seconds for tens of thousands of chunks, not milliseconds.

        Returns 501 when the storage backend cannot support the audit.
        """
        from lightrag.kg.opensearch_audit import CLASSES, audit_document_health

        if include_class is not None and include_class not in (*CLASSES, "all"):
            raise HTTPException(
                status_code=422,
                detail=f"include_class must be one of {', '.join(CLASSES)}, all",
            )

        stores = {
            "doc_status": rag.doc_status,
            "text_chunks": rag.text_chunks,
            "chunks_vdb": rag.chunks_vdb,
            "full_docs": rag.full_docs,
        }
        missing = [
            name
            for name, store in stores.items()
            if not hasattr(store, "_index_name") or getattr(store, "client", None) is None
        ]
        if missing:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Document health audit requires OpenSearch-backed storage; "
                    f"unsupported for: {', '.join(missing)}"
                ),
            )

        try:
            return await audit_document_health(
                rag.doc_status.client,
                status_index=rag.doc_status._index_name,
                kv_index=rag.text_chunks._index_name,
                vdb_index=rag.chunks_vdb._index_name,
                full_index=rag.full_docs._index_name,
                include_class=include_class,
                org_id=request_org_id(http_request),
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error auditing document health: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    # TODO: Deprecated, use /documents/paginated instead
    @router.get(
        "", response_model=DocsStatusesResponse, dependencies=[Depends(combined_auth)]
    )
    async def documents(http_request: Request) -> DocsStatusesResponse:
        """
        Get the status of all documents in the system. This endpoint is deprecated; use /documents/paginated instead.
        To prevent excessive resource consumption, a maximum of 1,000 records is returned.

        This endpoint retrieves the current status of all documents, grouped by their
        processing status (PENDING, PROCESSING, PREPROCESSED, PROCESSED, FAILED). The results are
        limited to 1000 total documents with fair distribution across all statuses.

        Returns:
            DocsStatusesResponse: A response object containing a dictionary where keys are
                                DocStatus values and values are lists of DocStatusResponse
                                objects representing documents in each status category.
                                Maximum 1000 documents total will be returned.

        Raises:
            HTTPException: If an error occurs while retrieving document statuses (500).
        """
        try:
            statuses = (
                DocStatus.PENDING,
                DocStatus.PROCESSING,
                DocStatus.PREPROCESSED,
                DocStatus.PROCESSED,
                DocStatus.FAILED,
            )

            tasks = [rag.get_docs_by_status(status) for status in statuses]
            results: List[Dict[str, DocProcessingStatus]] = await asyncio.gather(*tasks)
            org_id = request_org_id(http_request)

            response = DocsStatusesResponse()
            total_documents = 0
            max_documents = 1000

            # Convert results to lists for easier processing
            status_documents = []
            for idx, result in enumerate(results):
                status = statuses[idx]
                docs_list = []
                for doc_id, doc_status in result.items():
                    if org_id is not None and record_org(doc_status) != org_id:
                        continue
                    docs_list.append((doc_id, doc_status))
                status_documents.append((status, docs_list))

            # Fair distribution: round-robin across statuses
            status_indices = [0] * len(
                status_documents
            )  # Track current index for each status
            current_status_idx = 0

            while total_documents < max_documents:
                # Check if we have any documents left to process
                has_remaining = False
                for status_idx, (status, docs_list) in enumerate(status_documents):
                    if status_indices[status_idx] < len(docs_list):
                        has_remaining = True
                        break

                if not has_remaining:
                    break

                # Try to get a document from the current status
                status, docs_list = status_documents[current_status_idx]
                current_index = status_indices[current_status_idx]

                if current_index < len(docs_list):
                    doc_id, doc_status = docs_list[current_index]

                    if status not in response.statuses:
                        response.statuses[status] = []

                    response.statuses[status].append(
                        DocStatusResponse(
                            id=doc_id,
                            content_summary=doc_status.content_summary,
                            content_length=doc_status.content_length,
                            status=doc_status.status,
                            created_at=format_datetime(doc_status.created_at),
                            updated_at=format_datetime(doc_status.updated_at),
                            track_id=doc_status.track_id,
                            chunks_count=doc_status.chunks_count,
                            error_msg=doc_status.error_msg,
                            metadata=doc_status.metadata,
                            file_path=normalize_file_path(doc_status.file_path),
                            org_id=doc_status.org_id or None,
                            token_usage=doc_status.token_usage,
                        )
                    )

                    status_indices[current_status_idx] += 1
                    total_documents += 1

                # Move to next status (round-robin)
                current_status_idx = (current_status_idx + 1) % len(status_documents)

            return response
        except Exception as e:
            logger.error(f"Error GET /documents: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    class DeleteDocByIdResponse(BaseModel):
        """Response model for single document deletion operation."""

        status: Literal["deletion_started", "busy", "not_allowed"] = Field(
            description="Status of the deletion operation"
        )
        message: str = Field(description="Message describing the operation result")
        doc_id: str = Field(description="The ID of the document to delete")
        job_id: str | None = Field(
            default=None, description="Job ID for checking the background result"
        )

    @router.delete(
        "/delete_document",
        response_model=DeleteDocByIdResponse,
        dependencies=[Depends(combined_auth)],
        summary="Delete a document and all its associated data by its ID.",
    )
    async def delete_document(
        delete_request: DeleteDocRequest,
        background_tasks: BackgroundTasks,
        http_request: Request,
    ) -> DeleteDocByIdResponse:
        """
        Delete documents and all their associated data by their IDs using background processing.

        Deletes specific documents and all their associated data, including their status,
        text chunks, vector embeddings, and any related graph data. When requested,
        cached LLM extraction responses are removed after graph deletion/rebuild completes.
        The deletion process runs in the background to avoid blocking the client connection.

        This operation is irreversible and will interact with the pipeline status.

        Args:
            delete_request (DeleteDocRequest): The request containing the document IDs and deletion options.
            background_tasks: FastAPI BackgroundTasks for async processing

        Returns:
            DeleteDocByIdResponse: The result of the deletion operation.
                - status="deletion_started": The document deletion has been initiated in the background.
                - status="busy": The pipeline is busy with another operation.

        Raises:
            HTTPException:
              - 500: If an unexpected internal error occurs during initialization.
        """
        doc_ids = delete_request.doc_ids

        org_id = request_org_id(http_request)
        if org_id is not None:
            # Every id must be this organization's. The whole batch is refused
            # rather than silently trimmed, so the caller cannot mistake it for
            # a full delete.
            records = await asyncio.gather(
                *(rag.doc_status.get_by_id(doc_id) for doc_id in doc_ids)
            )
            foreign = [
                doc_id
                for doc_id, record in zip(doc_ids, records)
                if record is not None and record_org(record) != org_id
            ]
            if foreign:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document not found: {', '.join(foreign)}",
                )

        try:
            from lightrag.kg.shared_storage import (
                get_namespace_data,
                get_namespace_lock,
            )

            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=rag.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=rag.workspace
            )
            deletion_jobs = await get_namespace_data(
                "deletion_jobs", workspace=rag.workspace
            )

            # Check if pipeline is busy with proper lock
            async with pipeline_status_lock:
                if pipeline_status.get("busy", False):
                    return DeleteDocByIdResponse(
                        status="busy",
                        message="Cannot delete documents while pipeline is busy",
                        doc_id=", ".join(doc_ids),
                    )
                if len(deletion_jobs) >= _MAX_DELETION_JOBS:
                    oldest = next(
                        (
                            key
                            for key, job in deletion_jobs.items()
                            if job["status"] != "running"
                        ),
                        None,
                    )
                    if oldest is None:
                        return DeleteDocByIdResponse(
                            status="busy",
                            message="Too many deletion jobs are waiting to run",
                            doc_id=", ".join(doc_ids),
                        )
                    del deletion_jobs[oldest]
                job_id = uuid4().hex
                deletion_jobs[job_id] = DeletionJobStatus(status="running").model_dump()

            # Add deletion task to background tasks
            background_tasks.add_task(
                background_delete_documents,
                rag,
                doc_manager,
                doc_ids,
                job_id,
                delete_request.delete_file,
                delete_request.delete_llm_cache,
            )

            return DeleteDocByIdResponse(
                status="deletion_started",
                message=f"Document deletion for {len(doc_ids)} documents has been initiated. Processing will continue in background.",
                doc_id=", ".join(doc_ids),
                job_id=job_id,
            )

        except Exception as e:
            error_msg = f"Error initiating document deletion for {delete_request.doc_ids}: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=error_msg)

    @router.get(
        "/deletion_jobs/{job_id}",
        response_model=DeletionJobStatus,
        dependencies=[Depends(combined_auth)],
        summary="Get the result of a background document deletion.",
    )
    async def get_deletion_job(job_id: str, response: Response) -> DeletionJobStatus:
        from lightrag.kg.shared_storage import get_namespace_data

        jobs = await get_namespace_data("deletion_jobs", workspace=rag.workspace)
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Deletion job is unavailable")
        response.headers["Cache-Control"] = "no-store"
        return DeletionJobStatus.model_validate(job)

    @router.patch(
        "/{doc_id}/metadata",
        response_model=UpdateDocumentMetadataResponse,
        dependencies=[Depends(combined_auth)],
        summary="Update a document's metadata (OpenSearch only).",
    )
    async def update_document_metadata(
        doc_id: str,
        body: UpdateDocumentMetadataRequest,
        background_tasks: BackgroundTasks,
        wait: bool = Query(
            False,
            description=(
                "Run the cascade inline and return per-stage counts instead of "
                "dispatching it to the background."
            ),
        ),
        x_org_id: str = Header(
            ...,
            alias="X-Org-Id",
            description="Organization ID for multi-tenancy (required)",
        ),
    ) -> UpdateDocumentMetadataResponse:
        """
        Partially update a document's ``metadata`` via shallow merge.

        Semantics:
          - Keys in the request body with non-null values are added or
            overwritten on the document's metadata.
          - Keys with ``null`` values are removed.
          - An empty patch is a no-op (status="no_change").

        The document's metadata is held in ``full_docs`` — that is the blob the
        ingestion pipeline copies onto every chunk, and from chunks onto
        entities and relations. It is therefore both the source this endpoint
        merges into and the record it writes back, so a later reprocess or KG
        rebuild reproduces the patched metadata rather than resurrecting the
        pre-patch values. (``doc_status.metadata`` is *not* usable here: the
        pipeline overwrites it with processing timestamps at every status
        transition.)

        ``full_docs`` is updated synchronously. The same merged metadata is then
        propagated to:
          - the chunks vector index (so chunk-level ``metadata_filter``
            queries reflect the update), and
          - the document's entities and relations — graph nodes/edges plus
            the entity/relation vector indices — so graph-mode queries
            (local/global/hybrid/mix) filter on the new metadata.

        The document's entities/relations are located via its chunk IDs
        (``source_ids`` references). The cascade is anchored on the document's
        ``resource_id``: the metadata entry belonging to this document is
        replaced in place, or appended if the record never carried one (e.g. an
        entity shared with other documents). Because the cascade writes the
        *complete merged* metadata rather than only the patched keys, a partial
        patch cannot strip ``knowledgebase_id`` (or any other key) off records.
        Other documents' entries are always preserved.

        Limitations:
          - Only supported when ``full_docs``, ``doc_status``, ``chunks_vdb``,
            ``chunk_entity_relation_graph``, ``entities_vdb`` and
            ``relationships_vdb`` are all backed by OpenSearch. Other backends
            return 501.
          - By default the cascade is asynchronous: for a brief window after the
            200, graph-mode queries may still observe the previous metadata.
            Pass ``wait=true`` to run it inline and receive per-stage counts.

        Args:
            doc_id: The document to update.
            body: ``{"metadata": <patch dict>}``.
            wait: Run the cascade inline and report per-stage counts.

        Returns:
            UpdateDocumentMetadataResponse:
              - status="update_started": metadata updated, cascade dispatched
                (or, with ``wait=true``, completed — see ``cascade``).
              - status="metadata_updated": metadata updated; the document has no
                chunks yet, so there was nothing to cascade to. Chunks built by
                a later processing run inherit the new metadata.
              - status="no_change": empty patch, no writes performed.
              - status="busy": target doc is mid-ingestion (PROCESSING /
                PREPROCESSED), no writes performed.

        Raises:
            HTTPException 404: Document not found, or org_id mismatch.
            HTTPException 409: No ``full_docs`` record, or its metadata carries
                no ``resource_id`` to anchor the cascade on (a document ingested
                before ``resource_id`` was supplied). Nothing is written — the
                request cannot be honoured, so it is not reported as success.
            HTTPException 422: The patch attempts to change or remove
                ``resource_id``, which is the cascade's identity key.
            HTTPException 501: Backend is not OpenSearch.
            HTTPException 500: Unexpected internal error.
        """
        from lightrag.kg.opensearch_impl import (
            OpenSearchDocStatusStorage,
            OpenSearchGraphStorage,
            OpenSearchKVStorage,
            OpenSearchVectorDBStorage,
        )

        # 1. Backend guard. The cascade reads full_docs and touches doc-status,
        #    chunks, the graph nodes/edges and the entity/relation vector
        #    indices, so all must be OpenSearch-backed.
        if (
            not isinstance(rag.full_docs, OpenSearchKVStorage)
            or not isinstance(rag.doc_status, OpenSearchDocStatusStorage)
            or not isinstance(rag.chunks_vdb, OpenSearchVectorDBStorage)
            or not isinstance(rag.chunk_entity_relation_graph, OpenSearchGraphStorage)
            or not isinstance(rag.entities_vdb, OpenSearchVectorDBStorage)
            or not isinstance(rag.relationships_vdb, OpenSearchVectorDBStorage)
        ):
            raise HTTPException(
                status_code=501,
                detail="Document metadata updates are only supported on OpenSearch storage.",
            )

        # 2. Empty-patch short-circuit. Still verify ownership so we don't
        #    leak doc existence cross-tenant.
        if not body.metadata:
            existing = await rag.doc_status.get_by_id(doc_id)
            if existing is None or existing.get("org_id", "") != x_org_id:
                raise HTTPException(status_code=404, detail="Document not found")
            return UpdateDocumentMetadataResponse(
                status="no_change",
                message="Empty patch; no changes applied.",
                doc_id=doc_id,
                metadata=await rag.full_docs.get_metadata(doc_id) or {},
            )

        try:
            # 3. Load + ownership check. doc_status owns org_id and lifecycle
            #    state; full_docs owns the metadata itself.
            existing = await rag.doc_status.get_by_id(doc_id)
            if existing is None or existing.get("org_id", "") != x_org_id:
                raise HTTPException(status_code=404, detail="Document not found")

            # 4. Pipeline race guard (target-doc only)
            current_status = existing.get("status")
            if current_status in (DocStatus.PROCESSING, DocStatus.PREPROCESSED):
                return UpdateDocumentMetadataResponse(
                    status="busy",
                    message=(
                        "Document is currently being processed by the "
                        "ingestion pipeline. Retry once it leaves "
                        "PROCESSING/PREPROCESSED state."
                    ),
                    doc_id=doc_id,
                    metadata=await rag.full_docs.get_metadata(doc_id) or {},
                )

            # 5. Snapshot old metadata BEFORE mutating. full_docs is the source
            #    of truth: it is what chunks (and via chunks, entities and
            #    relations) are built from.
            old_metadata = await rag.full_docs.get_metadata(doc_id)
            if old_metadata is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"No full_docs record for {doc_id}; its content is "
                        f"missing, so its metadata cannot be updated."
                    ),
                )

            # 6. Resolve the cascade anchor from the PRE-patch metadata — that
            #    is the resource_id the existing chunk/entity/relation entries
            #    carry. Without it the cascade cannot locate this document's
            #    entry, so refuse rather than report a success that isn't one.
            resource_id = old_metadata.get("resource_id")
            if not resource_id:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Document {doc_id} has no resource_id in its metadata, "
                        f"so a metadata change cannot be anchored onto its "
                        f"chunks/entities/relations. Re-ingest the document with "
                        f"a resource_id before patching it."
                    ),
                )
            if "resource_id" in body.metadata and body.metadata["resource_id"] != resource_id:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "resource_id is the cascade's identity key and cannot be "
                        "changed or removed by a metadata patch."
                    ),
                )

            # 7. Compute new metadata
            new_metadata = _shallow_merge_metadata(old_metadata, body.metadata)

            # 8. Persist to full_docs synchronously (authoritative), then mirror
            #    onto doc-status so document listings show the tenant metadata
            #    alongside the pipeline's own bookkeeping keys. The mirror is
            #    informational only — nothing reads it back, and the next status
            #    transition overwrites it.
            if not await rag.full_docs.set_metadata(doc_id, new_metadata):
                raise HTTPException(
                    status_code=409,
                    detail=f"Failed to write metadata for {doc_id} to full_docs.",
                )

            #    upsert() takes a {doc_id: data} dict. Strip the synthetic _id
            #    field that get_by_id attaches. Rebuild the mirror from the
            #    pipeline's own keys plus the new metadata rather than merging
            #    over the previous mirror, so a key this patch deletes does not
            #    linger there.
            updated_record = {k: v for k, v in existing.items() if k != "_id"}
            doc_status_metadata = {
                k: v
                for k, v in (existing.get("metadata") or {}).items()
                if k in _DOC_STATUS_ONLY_METADATA_KEYS
            }
            doc_status_metadata.update(new_metadata)
            updated_record["metadata"] = doc_status_metadata
            updated_record["updated_at"] = datetime.now(timezone.utc).isoformat()
            await rag.doc_status.upsert({doc_id: updated_record})

            # 9. Cascade to chunks + graph/entity/relation. The entry written to
            #    records is the COMPLETE merged metadata, not just the patched
            #    keys — the painless script replaces a matched entry wholesale,
            #    so sending a partial dict would strip the rest of the keys
            #    (knowledgebase_id included) off every record.
            chunk_ids = list(existing.get("chunks_list") or [])
            cascade_entry = _clean_cascade_entry(new_metadata, x_org_id)

            if not chunk_ids:
                return UpdateDocumentMetadataResponse(
                    status="metadata_updated",
                    message=(
                        "Metadata updated. Document has no chunks yet, so there "
                        "was nothing to cascade to; chunks built by a later "
                        "processing run inherit the new metadata."
                    ),
                    doc_id=doc_id,
                    metadata=new_metadata,
                )

            if wait:
                chunk_counts = await cascade_metadata_to_chunks(
                    rag, doc_id, x_org_id, chunk_ids, resource_id, cascade_entry
                )
                graph_counts = await cascade_metadata_to_graph(
                    rag, doc_id, x_org_id, chunk_ids, resource_id, cascade_entry
                )
                return UpdateDocumentMetadataResponse(
                    status="update_started",
                    message=(
                        f"Metadata updated and cascaded to {len(chunk_ids)} chunks "
                        f"and to the document's entities/relations."
                    ),
                    doc_id=doc_id,
                    metadata=new_metadata,
                    cascade={**chunk_counts, **graph_counts},
                )

            background_tasks.add_task(
                cascade_metadata_to_chunks,
                rag,
                doc_id,
                x_org_id,
                chunk_ids,
                resource_id,
                cascade_entry,
            )
            background_tasks.add_task(
                cascade_metadata_to_graph,
                rag,
                doc_id,
                x_org_id,
                chunk_ids,
                resource_id,
                cascade_entry,
            )

            return UpdateDocumentMetadataResponse(
                status="update_started",
                message=(
                    f"Metadata updated. Cascade to {len(chunk_ids)} chunks and to "
                    f"the document's entities/relations scheduled in background."
                ),
                doc_id=doc_id,
                metadata=new_metadata,
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(
                f"Error PATCH /documents/{doc_id}/metadata: {e}"
            )
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    class CheckDeletionStatusResponse(BaseModel):
        """Response model for checking document deletion status."""

        doc_id: str = Field(description="The document ID that was checked")
        deleted: bool = Field(
            description="True if the document no longer exists (deletion complete), False if it still exists"
        )

    @router.get(
        "/deletion_status/{doc_id}",
        response_model=CheckDeletionStatusResponse,
        dependencies=[Depends(combined_auth)],
        summary="Check whether a document has been deleted.",
    )
    async def check_deletion_status(
        doc_id: str, http_request: Request
    ) -> CheckDeletionStatusResponse:
        """
        Check whether a document has been deleted by looking up its status.

        Returns deleted=True if the document no longer exists in the doc status
        storage (i.e., deletion is complete), and deleted=False if it still exists.

        Args:
            doc_id: The unique identifier of the document to check.

        Returns:
            CheckDeletionStatusResponse: Whether the document has been deleted.

        Raises:
            HTTPException: 503 if the document status cannot be checked.
        """
        token = strict_storage_errors.set(True)
        try:
            existing_doc = await rag.doc_status.get_by_id(doc_id)
            org_id = request_org_id(http_request)
            if org_id is not None and record_org(existing_doc) != org_id:
                # Another organization's document reads as absent, so this is
                # not a way to probe which document ids exist.
                existing_doc = None
            return CheckDeletionStatusResponse(
                doc_id=doc_id,
                deleted=existing_doc is None,
            )
        except Exception as e:
            logger.error(f"Error checking deletion status for {doc_id}: {str(e)}")
            raise HTTPException(
                status_code=503, detail="Document storage is unavailable"
            ) from e
        finally:
            strict_storage_errors.reset(token)

    @router.post(
        "/clear_cache",
        response_model=ClearCacheResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def clear_cache(request: ClearCacheRequest, http_request: Request):
        """
        Clear all cache data from the LLM response cache storage.

        This endpoint clears all cached LLM responses regardless of mode.
        The request body is accepted for API compatibility but is ignored.

        Args:
            request (ClearCacheRequest): The request body (ignored for compatibility).

        Returns:
            ClearCacheResponse: A response object containing the status and message.

        Raises:
            HTTPException: If an error occurs during cache clearing (500).
        """
        refuse_org_scoped(http_request, "Clearing the LLM cache")
        try:
            # Call the aclear_cache method (no modes parameter)
            await rag.aclear_cache()

            # Prepare success message
            message = "Successfully cleared all cache"

            return ClearCacheResponse(status="success", message=message)
        except Exception as e:
            logger.error(f"Error clearing cache: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.delete(
        "/delete_entity",
        response_model=DeletionResult,
        dependencies=[Depends(combined_auth)],
    )
    async def delete_entity(request: DeleteEntityRequest, http_request: Request):
        """
        Delete an entity and all its relationships from the knowledge graph.

        Args:
            request (DeleteEntityRequest): The request body containing the entity name.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.

        Raises:
            HTTPException: If the entity is not found (404) or an error occurs (500).
        """
        org_id = request_org_id(http_request)
        if org_id is not None:
            node = await rag.chunk_entity_relation_graph.get_node(request.entity_name)
            if not belongs_to_org(node, org_id):
                raise HTTPException(
                    status_code=404,
                    detail=f"Entity '{request.entity_name}' not found.",
                )
            if not exclusively_org(node, org_id):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Entity '{request.entity_name}' is also drawn from other "
                        "organizations' documents, so it cannot be deleted for one "
                        "organization. Delete the source documents instead."
                    ),
                )
        try:
            result = await rag.adelete_by_entity(entity_name=request.entity_name)
            if result.status == "not_found":
                raise HTTPException(status_code=404, detail=result.message)
            if result.status == "fail":
                raise HTTPException(status_code=500, detail=result.message)
            # Set doc_id to empty string since this is an entity operation, not document
            result.doc_id = ""
            return result
        except HTTPException:
            raise
        except Exception as e:
            error_msg = f"Error deleting entity '{request.entity_name}': {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=error_msg)

    @router.delete(
        "/delete_relation",
        response_model=DeletionResult,
        dependencies=[Depends(combined_auth)],
    )
    async def delete_relation(request: DeleteRelationRequest, http_request: Request):
        """
        Delete a relationship between two entities from the knowledge graph.

        Args:
            request (DeleteRelationRequest): The request body containing the source and target entity names.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.

        Raises:
            HTTPException: If the relation is not found (404) or an error occurs (500).
        """
        org_id = request_org_id(http_request)
        if org_id is not None:
            edge = await rag.chunk_entity_relation_graph.get_edge(
                request.source_entity, request.target_entity
            )
            label = f"'{request.source_entity}' -> '{request.target_entity}'"
            if not belongs_to_org(edge, org_id):
                raise HTTPException(
                    status_code=404, detail=f"Relation {label} not found."
                )
            if not exclusively_org(edge, org_id):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Relation {label} is also drawn from other organizations' "
                        "documents, so it cannot be deleted for one organization."
                    ),
                )
        try:
            result = await rag.adelete_by_relation(
                source_entity=request.source_entity,
                target_entity=request.target_entity,
            )
            if result.status == "not_found":
                raise HTTPException(status_code=404, detail=result.message)
            if result.status == "fail":
                raise HTTPException(status_code=500, detail=result.message)
            # Set doc_id to empty string since this is a relation operation, not document
            result.doc_id = ""
            return result
        except HTTPException:
            raise
        except Exception as e:
            error_msg = f"Error deleting relation from '{request.source_entity}' to '{request.target_entity}': {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=error_msg)

    @router.get(
        "/track_status/{track_id}",
        response_model=TrackStatusResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def get_track_status(
        track_id: str, http_request: Request
    ) -> TrackStatusResponse:
        """
        Get the processing status of documents by tracking ID.

        This endpoint retrieves all documents associated with a specific tracking ID,
        allowing users to monitor the processing progress of their uploaded files or inserted texts.

        Args:
            track_id (str): The tracking ID returned from upload, text, or texts endpoints

        Returns:
            TrackStatusResponse: A response object containing:
                - track_id: The tracking ID
                - documents: List of documents associated with this track_id
                - total_count: Total number of documents for this track_id

        Raises:
            HTTPException: If track_id is invalid (400) or an error occurs (500).
        """
        try:
            # Validate track_id
            if not track_id or not track_id.strip():
                raise HTTPException(status_code=400, detail="Track ID cannot be empty")

            track_id = track_id.strip()

            # Get documents by track_id
            docs_by_track_id = await rag.aget_docs_by_track_id(track_id)
            org_id = request_org_id(http_request)
            if org_id is not None:
                # Another organization's track reads as an unknown one.
                docs_by_track_id = {
                    doc_id: doc_status
                    for doc_id, doc_status in docs_by_track_id.items()
                    if record_org(doc_status) == org_id
                }

            # Convert to response format
            documents = []
            status_summary = {}

            for doc_id, doc_status in docs_by_track_id.items():
                documents.append(
                    DocStatusResponse(
                        id=doc_id,
                        content_summary=doc_status.content_summary,
                        content_length=doc_status.content_length,
                        status=doc_status.status,
                        created_at=format_datetime(doc_status.created_at),
                        updated_at=format_datetime(doc_status.updated_at),
                        track_id=doc_status.track_id,
                        chunks_count=doc_status.chunks_count,
                        error_msg=doc_status.error_msg,
                        metadata=doc_status.metadata,
                        file_path=normalize_file_path(doc_status.file_path),
                        org_id=doc_status.org_id or None,
                        token_usage=doc_status.token_usage,
                    )
                )

                # Build status summary
                # Handle both DocStatus enum and string cases for robust deserialization
                status_key = str(doc_status.status)
                status_summary[status_key] = status_summary.get(status_key, 0) + 1

            return TrackStatusResponse(
                track_id=track_id,
                documents=documents,
                total_count=len(documents),
                status_summary=status_summary,
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error getting track status for {track_id}: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/paginated",
        response_model=PaginatedDocsResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def get_documents_paginated(
        request: DocumentsRequest,
        http_request: Request,
    ) -> PaginatedDocsResponse:
        """
        Get documents with pagination support.

        This endpoint retrieves documents with pagination, filtering, and sorting capabilities.
        It provides better performance for large document collections by loading only the
        requested page of data.

        Args:
            request (DocumentsRequest): The request body containing pagination parameters

        When ``file_path_filter`` is supplied, it is applied as a case-insensitive
        substring match on the document file path. Both the returned page and
        ``status_counts`` reflect the filter, so the tallies stay consistent with
        the listing.

        Returns:
            PaginatedDocsResponse: A response object containing:
                - documents: List of documents for the current page
                - pagination: Pagination information (page, total_count, etc.)
                - status_counts: Count of documents by status, restricted to
                  documents matching file_path_filter when one is supplied

        A request naming an organization (``X-Org-Id``, or the org a Scogo
        token was verified for) sees only that organization's documents, in
        both the page and ``status_counts``. Without one, every document.

        Raises:
            HTTPException: If an error occurs while retrieving documents (500).
        """
        org_id = request_org_id(http_request)
        trace_id = uuid4().hex[:8]
        request_start = time.perf_counter()
        status_filter_value = (
            request.status_filter.value if request.status_filter is not None else None
        )

        performance_timing_log(
            "[documents/paginated][%s] Request start workspace=%s status_filter=%s page=%s page_size=%s sort_field=%s sort_direction=%s file_path_filter=%s",
            trace_id,
            rag.workspace,
            status_filter_value,
            request.page,
            request.page_size,
            request.sort_field,
            request.sort_direction,
            request.file_path_filter,
        )

        try:

            async def _timed_call(operation_name: str, operation):
                operation_start = time.perf_counter()
                performance_timing_log(
                    "[documents/paginated][%s] %s started",
                    trace_id,
                    operation_name,
                )
                try:
                    result = await operation
                except Exception:
                    elapsed = time.perf_counter() - operation_start
                    performance_timing_log(
                        "[documents/paginated][%s] %s failed after %.4fs",
                        trace_id,
                        operation_name,
                        elapsed,
                    )
                    raise

                elapsed = time.perf_counter() - operation_start
                performance_timing_log(
                    "[documents/paginated][%s] %s completed in %.4fs",
                    trace_id,
                    operation_name,
                    elapsed,
                )
                return result

            query_task_create_start = time.perf_counter()
            docs_task = asyncio.create_task(
                _timed_call(
                    "get_docs_paginated",
                    rag.doc_status.get_docs_paginated(
                        status_filter=request.status_filter,
                        page=request.page,
                        page_size=request.page_size,
                        sort_field=request.sort_field,
                        sort_direction=request.sort_direction,
                        file_path_filter=request.file_path_filter,
                        **({"org_id": org_id} if org_id is not None else {}),
                    ),
                )
            )
            status_counts_task = asyncio.create_task(
                _timed_call(
                    "get_all_status_counts",
                    # Same filter as the listing, so status tab counts describe
                    # the matching documents rather than the whole corpus.
                    rag.doc_status.get_all_status_counts(
                        file_path_filter=request.file_path_filter,
                        **({"org_id": org_id} if org_id is not None else {}),
                    ),
                )
            )
            query_task_create_elapsed = time.perf_counter() - query_task_create_start
            performance_timing_log(
                "[documents/paginated][%s] Query tasks created in %.4fs",
                trace_id,
                query_task_create_elapsed,
            )

            query_await_start = time.perf_counter()
            (documents_with_ids, total_count), status_counts = await asyncio.gather(
                docs_task, status_counts_task
            )
            query_await_elapsed = time.perf_counter() - query_await_start
            performance_timing_log(
                "[documents/paginated][%s] Query tasks awaited in %.4fs",
                trace_id,
                query_await_elapsed,
            )

            # Join tenant metadata from full_docs for this page's documents.
            # access_level cannot be read off the doc-status record: ingestion
            # never writes it there, and every status transition overwrites
            # doc_status.metadata with its own processing timestamps. full_docs
            # is the authoritative store, so it is queried here — projected down
            # to the metadata field so a page render does not pull document
            # content off the server.
            doc_ids = [doc_id for doc_id, _ in documents_with_ids]
            metadata_by_id: dict[str, dict[str, Any]] = {}
            if doc_ids:
                metadata_fetch_start = time.perf_counter()
                try:
                    metadata_by_id = await rag.full_docs.get_metadata_batch(doc_ids)
                except Exception as e:
                    # A metadata lookup failure must not take down the whole
                    # document listing; the column degrades to empty for this page.
                    logger.warning(
                        f"[documents/paginated][{trace_id}] access_level lookup "
                        f"failed for {len(doc_ids)} documents: {e}"
                    )
                performance_timing_log(
                    "[documents/paginated][%s] Metadata joined in %.4fs",
                    trace_id,
                    time.perf_counter() - metadata_fetch_start,
                )

            # Convert documents to response format
            response_assembly_start = time.perf_counter()
            doc_responses = []
            for doc_id, doc in documents_with_ids:
                doc_responses.append(
                    DocStatusResponse(
                        id=doc_id,
                        content_summary=doc.content_summary,
                        content_length=doc.content_length,
                        status=doc.status,
                        created_at=format_datetime(doc.created_at),
                        updated_at=format_datetime(doc.updated_at),
                        track_id=doc.track_id,
                        chunks_count=doc.chunks_count,
                        error_msg=doc.error_msg,
                        metadata=doc.metadata,
                        file_path=normalize_file_path(doc.file_path),
                        org_id=doc.org_id or None,
                        access_level=_extract_access_level(metadata_by_id.get(doc_id)),
                        resource_id=_extract_resource_id(metadata_by_id.get(doc_id)),
                        token_usage=doc.token_usage,
                    )
                )

            # Calculate pagination info
            total_pages = (total_count + request.page_size - 1) // request.page_size
            has_next = request.page < total_pages
            has_prev = request.page > 1

            pagination = PaginationInfo(
                page=request.page,
                page_size=request.page_size,
                total_count=total_count,
                total_pages=total_pages,
                has_next=has_next,
                has_prev=has_prev,
            )
            response = PaginatedDocsResponse(
                documents=doc_responses,
                pagination=pagination,
                status_counts=status_counts,
            )
            response_assembly_elapsed = time.perf_counter() - response_assembly_start
            total_elapsed = time.perf_counter() - request_start

            performance_timing_log(
                "[documents/paginated][%s] Response assembled in %.4fs",
                trace_id,
                response_assembly_elapsed,
            )
            performance_timing_log(
                "[documents/paginated][%s] Request completed in %.4fs returned_rows=%s total_count=%s status_count_keys=%s",
                trace_id,
                total_elapsed,
                len(doc_responses),
                total_count,
                sorted(status_counts.keys()),
            )

            return response

        except Exception as e:
            total_elapsed = time.perf_counter() - request_start
            performance_timing_log(
                "[documents/paginated][%s] Request failed after %.4fs",
                trace_id,
                total_elapsed,
            )
            logger.error(f"Error getting paginated documents: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.get(
        "/status_counts",
        response_model=StatusCountsResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def get_document_status_counts(
        http_request: Request,
    ) -> StatusCountsResponse:
        """
        Get counts of documents by status.

        This endpoint retrieves the count of documents in each processing status
        (PENDING, PROCESSING, PROCESSED, FAILED) for all documents in the system.

        Returns:
            StatusCountsResponse: A response object containing status counts

        Raises:
            HTTPException: If an error occurs while retrieving status counts (500).
        """
        try:
            org_id = request_org_id(http_request)
            status_counts = await rag.doc_status.get_all_status_counts(
                **({"org_id": org_id} if org_id is not None else {})
            )
            return StatusCountsResponse(status_counts=status_counts)

        except Exception as e:
            logger.error(f"Error getting document status counts: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.get(
        "/{doc_id}",
        response_model=DocStatusResponse,
        dependencies=[Depends(combined_auth)],
        summary="Get details of a single document by ID.",
    )
    async def get_document_by_id(
        doc_id: str,
        x_org_id: str = Header(
            ...,
            alias="X-Org-Id",
            description="Organization ID for multi-tenancy (required)",
        ),
    ) -> DocStatusResponse:
        """
        Retrieve the full status record for a single document.

        Returns the same fields exposed by ``GET /documents`` and
        ``POST /documents/paginated``, scoped to the caller's organization.

        Args:
            doc_id: The document ID to look up.

        Returns:
            DocStatusResponse: Document status, metadata, and ingestion info.

        Raises:
            HTTPException 404: Document not found, or it belongs to a
                different organization.
            HTTPException 500: Unexpected internal error.
        """
        try:
            existing = await rag.doc_status.get_by_id(doc_id)
            if existing is None or existing.get("org_id", "") != x_org_id:
                raise HTTPException(status_code=404, detail="Document not found")

            return DocStatusResponse(
                id=doc_id,
                content_summary=existing.get("content_summary", ""),
                content_length=existing.get("content_length", 0),
                status=existing.get("status"),
                created_at=format_datetime(existing.get("created_at")),
                updated_at=format_datetime(existing.get("updated_at")),
                track_id=existing.get("track_id"),
                chunks_count=existing.get("chunks_count"),
                error_msg=existing.get("error_msg"),
                metadata=existing.get("metadata"),
                file_path=normalize_file_path(existing.get("file_path")),
                org_id=existing.get("org_id") or None,
                token_usage=existing.get("token_usage"),
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error GET /documents/{doc_id}: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/reprocess_failed",
        response_model=ReprocessResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def reprocess_failed_documents(
        background_tasks: BackgroundTasks, http_request: Request
    ):
        """
        Reprocess failed and pending documents.

        This endpoint triggers the document processing pipeline which automatically
        picks up and reprocesses documents in the following statuses:
        - FAILED: Documents that failed during previous processing attempts
        - PENDING: Documents waiting to be processed
        - PROCESSING: Documents with abnormally terminated processing (e.g., server crashes)

        This is useful for recovering from server crashes, network errors, LLM service
        outages, or other temporary failures that caused document processing to fail.

        The processing happens in the background and can be monitored by checking the
        pipeline status. The reprocessed documents retain their original track_id from
        initial upload, so use their original track_id to monitor progress.

        Returns:
            ReprocessResponse: Response with status and message.
                track_id is always empty string because reprocessed documents retain
                their original track_id from initial upload.

        Raises:
            HTTPException: If an error occurs while initiating reprocessing (500).
        """
        refuse_org_scoped(http_request, "Reprocessing failed documents")
        try:
            # Start the reprocessing in the background
            # Note: Reprocessed documents retain their original track_id from initial upload
            background_tasks.add_task(rag.apipeline_process_enqueue_documents)
            logger.info("Reprocessing of failed documents initiated")

            return ReprocessResponse(
                status="reprocessing_started",
                message="Reprocessing of failed documents has been initiated in background. Documents retain their original track_id.",
            )

        except Exception as e:
            logger.error(f"Error initiating reprocessing of failed documents: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/cancel_pipeline",
        response_model=CancelPipelineResponse,
        dependencies=[Depends(combined_auth)],
    )
    async def cancel_pipeline(http_request: Request):
        """
        Request cancellation of the currently running pipeline.

        This endpoint sets a cancellation flag in the pipeline status. The pipeline will:
        1. Check this flag at key processing points
        2. Stop processing new documents
        3. Cancel all running document processing tasks
        4. Mark all PROCESSING documents as FAILED with reason "User cancelled"

        The cancellation is graceful and ensures data consistency. Documents that have
        completed processing will remain in PROCESSED status.

        Returns:
            CancelPipelineResponse: Response with status and message
                - status="cancellation_requested": Cancellation flag has been set
                - status="not_busy": Pipeline is not currently running

        Raises:
            HTTPException: If an error occurs while setting cancellation flag (500).
        """
        refuse_org_scoped(http_request, "Cancelling the pipeline")
        try:
            from lightrag.kg.shared_storage import (
                get_namespace_data,
                get_namespace_lock,
            )

            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=rag.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=rag.workspace
            )

            async with pipeline_status_lock:
                if not pipeline_status.get("busy", False):
                    return CancelPipelineResponse(
                        status="not_busy",
                        message="Pipeline is not currently running. No cancellation needed.",
                    )

                # Set cancellation flag
                pipeline_status["cancellation_requested"] = True
                cancel_msg = "Pipeline cancellation requested by user"
                logger.info(cancel_msg)
                pipeline_status["latest_message"] = cancel_msg
                pipeline_status["history_messages"].append(cancel_msg)

            return CancelPipelineResponse(
                status="cancellation_requested",
                message="Pipeline cancellation has been requested. Documents will be marked as FAILED.",
            )

        except Exception as e:
            logger.error(f"Error requesting pipeline cancellation: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    return router
