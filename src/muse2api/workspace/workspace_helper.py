"""Local workspace inspector and file bridge facade for muse_cli."""

from ._workspace_context import build_context_for_paths, find_local_paths
from ._workspace_edits import extract_code_block, extract_file_edits, save_code_to_file
from ._workspace_index import get_default_workspace
from ._workspace_sisters import get_git_context

__all__ = [
    "build_context_for_paths",
    "extract_code_block",
    "extract_file_edits",
    "find_local_paths",
    "get_default_workspace",
    "get_git_context",
    "save_code_to_file",
]
