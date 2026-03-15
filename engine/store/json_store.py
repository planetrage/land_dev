"""
json_store.py

Filesystem-backed JSON storage for Content OS.

This module provides a minimal persistence layer. It stores JSON objects
as files on disk and retrieves them by ID or by field value.

Design principles:
    - Dumb storage. The store does not understand schemas, validate
      content, or enforce business rules. It reads and writes JSON.
    - One file per object. Each object is stored as {kind}/{id}.json.
      The id field inside the object determines the filename.
    - Atomic writes. Files are written to a temp location first, then
      renamed. This prevents corruption from crashes mid-write.
    - No caching. Every read goes to disk. Caching is the caller's job.
    - No indexing. Queries scan all files. This is fine for small
      datasets. Scale requires a different solution.
    - Explicit errors. Missing files, bad JSON, and missing fields
      raise clear exceptions with context.

Directory structure:
    {base_path}/
    ├── content_items/
    │   ├── {uuid}.json
    │   └── ...
    ├── briefs/
    │   ├── {uuid}.json
    │   └── ...
    ├── drafts/
    │   ├── {uuid}.json
    │   └── ...
    └── qa_results/
        ├── {uuid}.json
        └── ...
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

# -----------------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------------


class JsonStoreError(Exception):
    """Base exception for all store errors."""

    pass


class ObjectNotFoundError(JsonStoreError):
    """Raised when a requested object does not exist."""

    def __init__(self, kind: str, object_id: str) -> None:
        self.kind = kind
        self.object_id = object_id
        super().__init__(f"{kind}/{object_id}.json not found")


class InvalidObjectError(JsonStoreError):
    """Raised when an object is invalid for storage."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class StorageError(JsonStoreError):
    """Raised when a filesystem operation fails."""

    def __init__(self, operation: str, path: str, cause: Exception) -> None:
        self.operation = operation
        self.path = path
        self.cause = cause
        super().__init__(f"Failed to {operation} {path}: {cause}")


# -----------------------------------------------------------------------------
# Valid Kinds
# -----------------------------------------------------------------------------


VALID_KINDS = frozenset({
    "content_items",
    "briefs",
    "drafts",
    "qa_results",
    "publish_results",
    "export_results",
    "seo_audits",
    "audit_deltas",
    "automation_audits",
})


# -----------------------------------------------------------------------------
# JsonStore
# -----------------------------------------------------------------------------


class JsonStore:
    """
    Filesystem-backed JSON object store.

    Stores JSON objects as individual files organized by kind (type).
    Each object must have an "id" field which becomes the filename.

    Usage:
        store = JsonStore("/path/to/data")

        # Save an object
        store.save("content_items", {"id": "abc-123", "title": "My Post", ...})

        # Load by ID
        obj = store.load("content_items", "abc-123")

        # List all objects of a kind
        all_items = store.list_all("content_items")

        # Filter by field value
        ideas = store.list_by_field("content_items", "state", "idea")
    """

    def __init__(self, base_path: str | Path) -> None:
        """
        Initialize the store.

        Args:
            base_path: Root directory for all stored objects.
                       Directories are created if they don't exist.
        """
        self._base_path = Path(base_path)
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create kind directories if they don't exist."""
        for kind in VALID_KINDS:
            kind_path = self._base_path / kind
            kind_path.mkdir(parents=True, exist_ok=True)

    def _validate_kind(self, kind: str) -> None:
        """Raise if kind is not valid."""
        if kind not in VALID_KINDS:
            raise InvalidObjectError(
                f"Invalid kind '{kind}'. Must be one of: {', '.join(sorted(VALID_KINDS))}"
            )

    def _get_path(self, kind: str, object_id: str) -> Path:
        """Get the file path for an object."""
        return self._base_path / kind / f"{object_id}.json"

    def _get_kind_path(self, kind: str) -> Path:
        """Get the directory path for a kind."""
        return self._base_path / kind

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def save(self, kind: str, obj: dict) -> None:
        """
        Save an object to the store.

        The object must have an "id" field. The file is written atomically
        (write to temp, then rename) to prevent corruption.

        Args:
            kind: Object type ("content_items", "briefs", "drafts", "qa_results")
            obj: The object to save. Must have an "id" field.

        Raises:
            InvalidObjectError: If kind is invalid or object has no id.
            StorageError: If the write fails.
        """
        self._validate_kind(kind)

        if not isinstance(obj, dict):
            raise InvalidObjectError("Object must be a dict")

        object_id = obj.get("id")
        if not object_id:
            raise InvalidObjectError("Object must have an 'id' field")

        if not isinstance(object_id, str):
            raise InvalidObjectError("Object 'id' must be a string")

        file_path = self._get_path(kind, object_id)
        kind_path = self._get_kind_path(kind)

        try:
            # Serialize to JSON
            json_content = json.dumps(obj, indent=2, ensure_ascii=False)

            # Write to temp file in the same directory (for atomic rename)
            fd, temp_path = tempfile.mkstemp(
                suffix=".json.tmp",
                dir=kind_path,
            )

            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(json_content)
                    f.write("\n")  # Trailing newline
                    f.flush()
                    os.fsync(f.fileno())  # Ensure written to disk

                # Atomic rename
                os.replace(temp_path, file_path)

            except Exception:
                # Clean up temp file on failure
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
                raise

        except JsonStoreError:
            raise
        except Exception as e:
            raise StorageError("save", str(file_path), e) from e

    def load(self, kind: str, object_id: str) -> dict:
        """
        Load an object from the store.

        Args:
            kind: Object type ("content_items", "briefs", "drafts", "qa_results")
            object_id: The object's ID.

        Returns:
            The object as a dict.

        Raises:
            InvalidObjectError: If kind is invalid.
            ObjectNotFoundError: If the object doesn't exist.
            StorageError: If the read fails.
        """
        self._validate_kind(kind)

        if not object_id or not isinstance(object_id, str):
            raise InvalidObjectError("object_id must be a non-empty string")

        file_path = self._get_path(kind, object_id)

        if not file_path.exists():
            raise ObjectNotFoundError(kind, object_id)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)

        except json.JSONDecodeError as e:
            raise StorageError("parse", str(file_path), e) from e
        except Exception as e:
            raise StorageError("load", str(file_path), e) from e

    def list_all(self, kind: str) -> list[dict]:
        """
        List all objects of a kind.

        Args:
            kind: Object type ("content_items", "briefs", "drafts", "qa_results")

        Returns:
            List of all objects. Order is not guaranteed.
            Returns empty list if no objects exist.

        Raises:
            InvalidObjectError: If kind is invalid.
            StorageError: If reading fails.
        """
        self._validate_kind(kind)

        kind_path = self._get_kind_path(kind)
        objects = []

        try:
            for file_path in kind_path.glob("*.json"):
                # Skip temp files
                if file_path.suffix == ".tmp":
                    continue

                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        obj = json.load(f)
                        objects.append(obj)
                except (json.JSONDecodeError, IOError):
                    # Skip malformed files rather than failing the whole list
                    continue

        except Exception as e:
            raise StorageError("list", str(kind_path), e) from e

        return objects

    def list_by_field(self, kind: str, field: str, value: Any) -> list[dict]:
        """
        List objects where a field equals a value.

        This performs a full scan — there is no indexing.
        Suitable for small datasets only.

        Args:
            kind: Object type ("content_items", "briefs", "drafts", "qa_results")
            field: Field name to filter on.
            value: Value to match (exact equality).

        Returns:
            List of matching objects. Order is not guaranteed.
            Returns empty list if no matches.

        Raises:
            InvalidObjectError: If kind is invalid.
            StorageError: If reading fails.
        """
        all_objects = self.list_all(kind)

        return [
            obj for obj in all_objects
            if obj.get(field) == value
        ]


# -----------------------------------------------------------------------------
# Exported symbols
# -----------------------------------------------------------------------------

__all__ = [
    "JsonStore",
    "JsonStoreError",
    "ObjectNotFoundError",
    "InvalidObjectError",
    "StorageError",
    "VALID_KINDS",
]
