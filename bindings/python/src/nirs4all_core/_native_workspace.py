"""One-shot access to a local Core project, independent of SDK snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._workflow import _invoke


def native_workspace(
    path: str | Path,
    operation: str,
    *,
    read_only: bool = False,
    cli: str | Path | None = None,
    methods_library_path: str | Path | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Run a native workspace operation and return the revision and result.

    Supply the local Methods library only for explicit native prediction.
    The append operation takes the path to a native multimodal export.
    """
    if "name" in fields:
        raise ValueError("The operation name is reserved")
    return _invoke(
        cli,
        "workspace",
        {
            "schema": "nirs4all.native-workspace.v1",
            "read_only": read_only,
            "operation": {"name": operation, **fields},
        },
        workspace=path,
        methods_library=methods_library_path,
    )
