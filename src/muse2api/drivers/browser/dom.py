"""DOM selectors and in-page scripts for the muse.ai web client.

All knowledge about the page structure lives here. When muse.ai ships a UI
change, this is normally the only file that needs updating. Scripts return
JSON-serialisable values and never throw (errors are reported in the payload).

The implementation is split to respect the 250-line module cap:
``_dom_constants`` (selectors/hints), ``_dom_chat_scripts`` (conversation
state), ``_dom_input_scripts`` (composer) and ``_dom_quota_scripts``
(settings/quota). Everything is re-exported here so callers keep using
``dom.<name>``.
"""

from __future__ import annotations

from ._dom_chat_scripts import (
    CHAT_STATE,
    DENY_APPROVALS,
    FRESH_THREAD,
    LAST_BUBBLE_MEDIA,
    PAGE_STATE,
    SOFT_NEW_THREAD,
    STATE_DRAIN,
)
from ._dom_constants import (
    _CENTER,
    _VISIBLE,
    AGENT_BUBBLE,
    APPROVAL_CARD,
    ATTACHMENT,
    BUBBLE_READ_LIMIT,
    FILE_INPUT,
    INPUT,
    LOGIN_HINTS,
    QUOTA_HINTS,
    SETTINGS_DOCK,
    SETTINGS_LABELS,
    STALL_HINTS,
    STOP_BUTTON,
    q,
)
from ._dom_input_scripts import (
    CLICK_SEND,
    INPUT_EMPTY,
    attach_file,
    fetch_as_base64,
    fill_input,
)
from ._dom_quota import parse_usage_text
from ._dom_quota_scripts import QUOTA_DIALOG_TEXT, QUOTA_MENU_ITEM, QUOTA_SETTINGS_ENTRY

__all__ = [
    "AGENT_BUBBLE",
    "APPROVAL_CARD",
    "ATTACHMENT",
    "BUBBLE_READ_LIMIT",
    "CHAT_STATE",
    "CLICK_SEND",
    "DENY_APPROVALS",
    "FILE_INPUT",
    "FRESH_THREAD",
    "INPUT",
    "INPUT_EMPTY",
    "LAST_BUBBLE_MEDIA",
    "LOGIN_HINTS",
    "PAGE_STATE",
    "QUOTA_DIALOG_TEXT",
    "QUOTA_HINTS",
    "QUOTA_MENU_ITEM",
    "QUOTA_SETTINGS_ENTRY",
    "SETTINGS_DOCK",
    "SETTINGS_LABELS",
    "SOFT_NEW_THREAD",
    "STALL_HINTS",
    "STATE_DRAIN",
    "STOP_BUTTON",
    "_CENTER",
    "_VISIBLE",
    "attach_file",
    "fetch_as_base64",
    "fill_input",
    "parse_usage_text",
    "q",
]
