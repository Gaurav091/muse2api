"""Local workspace inspection and file-bridge helpers.

``workspace_helper`` is the public facade used by the CLI and by
``muse2api.core`` workspace grounding; the ``_workspace_*`` modules hold
its implementation.
"""

from .workspace_helper import (
    build_context_for_paths,
    extract_code_block,
    extract_file_edits,
    find_local_paths,
    get_default_workspace,
    get_git_context,
    save_code_to_file,
)

__all__ = [
    "build_context_for_paths",
    "extract_code_block",
    "extract_file_edits",
    "find_local_paths",
    "get_default_workspace",
    "get_git_context",
    "save_code_to_file",
]
