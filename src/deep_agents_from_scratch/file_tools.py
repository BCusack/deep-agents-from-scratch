"""Virtual file system tools for agent state management.

This module provides tools for managing a virtual filesystem stored in agent state,
enabling context offloading and information persistence across agent interactions.
"""

from typing import Annotated, Any

import yaml
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from deep_agents_from_scratch.prompts import (
    LS_DESCRIPTION,
    READ_FILE_DESCRIPTION,
    WRITE_FILE_DESCRIPTION,
)
from deep_agents_from_scratch.state import DeepAgentState

LS_SUMMARY_MAX_CHARS = 200


def split_frontmatter(content: str) -> tuple[dict[str, Any] | None, str, str]:
    """Split a YAML frontmatter block off the top of a file.

    Frontmatter is a block delimited by '---' lines at the very start of the file.

    Args:
        content: Full file content

    Returns:
        (parsed header or None, raw header text, body). If the file has no
        frontmatter, or the block is not a valid YAML mapping, the header is None
        and the body is the full content.
    """
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, "", content
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            raw = "\n".join(lines[1:i])
            try:
                parsed = yaml.safe_load(raw)
            except yaml.YAMLError:
                return None, "", content
            if not isinstance(parsed, dict):
                return None, "", content
            return parsed, raw, "\n".join(lines[i + 1 :])
    return None, "", content


def _ls_entry(path: str, content: str) -> str:
    """Format one ls() line: the path plus a one-line digest of its frontmatter."""
    header, _, _ = split_frontmatter(content)
    if not header:
        return path
    parts = []
    for key, value in header.items():
        text = " ".join(str(value).split())
        if len(text) > LS_SUMMARY_MAX_CHARS:
            text = text[:LS_SUMMARY_MAX_CHARS] + "..."
        parts.append(f"{key}: {text}")
    return f"{path} | " + " | ".join(parts)


@tool(description=LS_DESCRIPTION)
def ls(state: Annotated[DeepAgentState, InjectedState]) -> list[str]:
    """List all files in the virtual filesystem, with frontmatter summaries."""
    return [_ls_entry(path, content) for path, content in state.get("files", {}).items()]


@tool(description=READ_FILE_DESCRIPTION, parse_docstring=True)
def read_file(
    file_path: str,
    state: Annotated[DeepAgentState, InjectedState],
    offset: int = 0,
    limit: int = 2000,
    header_only: bool = False,
) -> str:
    """Read file content from virtual filesystem with optional offset and limit.

    Args:
        file_path: Path to the file to read
        state: Agent state containing virtual filesystem (injected in tool node)
        offset: Line number to start reading from (default: 0)
        limit: Maximum number of lines to read (default: 2000)
        header_only: Return only the file's YAML frontmatter (default: False)

    Returns:
        Formatted file content with line numbers, or error message if file not found
    """
    files = state.get("files", {})
    if file_path not in files:
        return f"Error: File '{file_path}' not found"

    content = files[file_path]
    if not content:
        return "System reminder: File exists but has empty contents"

    if header_only:
        header, raw, _ = split_frontmatter(content)
        if header is None:
            return f"System reminder: '{file_path}' has no YAML frontmatter; read it without header_only"
        return raw

    lines = content.splitlines()
    start_idx = offset
    end_idx = min(start_idx + limit, len(lines))

    if start_idx >= len(lines):
        return f"Error: Line offset {offset} exceeds file length ({len(lines)} lines)"

    result_lines = []
    for i in range(start_idx, end_idx):
        line_content = lines[i][:2000]  # Truncate long lines
        result_lines.append(f"{i + 1:6d}\t{line_content}")

    return "\n".join(result_lines)


@tool(description=WRITE_FILE_DESCRIPTION, parse_docstring=True)
def write_file(
    file_path: str,
    content: str,
    state: Annotated[DeepAgentState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Write content to a file in the virtual filesystem.

    Args:
        file_path: Path where the file should be created/updated
        content: Content to write to the file
        state: Agent state containing virtual filesystem (injected in tool node)
        tool_call_id: Tool call identifier for message response (injected in tool node)

    Returns:
        Command to update agent state with new file content
    """
    files = state.get("files", {})
    files[file_path] = content
    return Command(
        update={
            "files": files,
            "messages": [
                ToolMessage(f"Updated file {file_path}", tool_call_id=tool_call_id)
            ],
        }
    )
