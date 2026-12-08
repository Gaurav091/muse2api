"""In-page scripts for reading the account quota from the Settings dialog."""

from __future__ import annotations

import json

from ._dom_constants import _CENTER, _VISIBLE, SETTINGS_DOCK, SETTINGS_LABELS, q

# The quota lives in the dock's Settings menu -> Settings -> General -> Usage:
#   Usage / Free plan / Weekly limit resets on Sep 30 / 1% used /
#   Additional tokens / Never expires / 0% used (2B tokens left) / Language
# Labels are matched in English, simplified and traditional Chinese.
QUOTA_SETTINGS_ENTRY = f"""(() => {{
  {_VISIBLE}
  const labels = {json.dumps(list(SETTINGS_LABELS), ensure_ascii=False)};
  const b = [...document.querySelectorAll({q(SETTINGS_DOCK)})].find(visible)
    || [...document.querySelectorAll('button,[role=button]')].find(e =>
         visible(e) && labels.includes((e.getAttribute('aria-label') || '').trim()));
  {_CENTER}
}})()"""

# Centre of the "Settings" item in the menu that entry opens, or null. Items can
# carry a shortcut suffix (e.g. "設定Ctrl+,"), so a child with the exact label counts.
QUOTA_MENU_ITEM = f"""(() => {{
  {_VISIBLE}
  const labels = {json.dumps(list(SETTINGS_LABELS), ensure_ascii=False)};
  const exact = e => labels.includes((e.textContent || '').trim());
  const b = [...document.querySelectorAll('[role=menuitem]')].find(e =>
      visible(e) && (exact(e) || [...e.querySelectorAll('span,div')].some(exact)))
    || [...document.querySelectorAll('[role=menu] button,[role=menu] span,[role=menu] div')]
         .find(e => visible(e) && exact(e));
  {_CENTER}
}})()"""

# Text of the visible settings dialog ('' when none is open).
QUOTA_DIALOG_TEXT = """(() => {
  const d = [...document.querySelectorAll('[role=dialog],[aria-modal=true]')]
    .find(e => e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden');
  return d ? (d.innerText || '') : '';
})()"""
