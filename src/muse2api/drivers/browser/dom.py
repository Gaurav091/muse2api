"""DOM selectors and in-page scripts for the muse.ai web client.

All knowledge about the page structure lives here. When muse.ai ships a UI
change, this is normally the only file that needs updating. Scripts return
JSON-serialisable values and never throw (errors are reported in the payload).
"""

from __future__ import annotations

import json

from ._dom_quota import parse_usage_text

INPUT = "textarea"
AGENT_BUBBLE = 'div[class*="hatch-agent-bubble-bg"]'
# How many tail bubbles CHAT_STATE reads per poll. innerText forces layout per
# bubble; the stream loop only consumes the new ones (usually one or two).
BUBBLE_READ_LIMIT = 6
ATTACHMENT = '[data-testid^="hatch-chat-attachment-presentation-"]'
STOP_BUTTON = 'button[aria-label*="Stop" i]'
# The agent asks before acting on the user's behalf (e.g. uploading the result to
# muse.ai/files as a public link). Nobody answers it here, so it would block for minutes.
APPROVAL_CARD = '[data-testid="hatch-inline-approval-card"]'
FILE_INPUT = 'input[type="file"]'

LOGIN_HINTS = ("log in", "sign in", "create an account", "use another account")
QUOTA_HINTS = ("out of credits", "usage limit", "limit reached", "token limit")
STALL_HINTS = ("Still sending", "Connecting...")


def q(value: str) -> str:
    """JSON-quote a Python string for safe interpolation into JS."""
    return json.dumps(value)


PAGE_STATE = f"""(() => {{
  const body = document.body ? document.body.innerText : '';
  const hydration = document.querySelector('[data-hatch-shell-hydration-state]');
  return {{
    ready: document.readyState === 'complete' && !!document.querySelector({q(INPUT)})
           && (!hydration || hydration.getAttribute('data-hatch-shell-hydration-state') === 'hydrated')
           && !body.includes('Connecting...'),
    hasInput: !!document.querySelector({q(INPUT)}),
    path: location.pathname,
    head: body.slice(0, 800),
  }};
}})()"""

# Open a blank thread through the page's own Next.js router. A full Page.navigate
# reloads the app, and the first reply on a reloaded page waits for the workspace
# connection to be re-established. Returns false when the router is not available.
SOFT_NEW_THREAD = """(() => {
  const router = window.next && window.next.router;
  if (!location.hostname.endsWith('muse.ai') || !router || typeof router.push !== 'function') return false;
  router.push('/thread/new');
  return true;
})()"""

# The soft navigation has landed: a ready, empty /thread/new page.
FRESH_THREAD = f"""(() => {{
  const page = {PAGE_STATE};
  return page.ready && page.path === '/thread/new'
         && document.querySelectorAll({q(AGENT_BUBBLE)}).length === 0;
}})()"""

# Snapshot of the conversation used to detect new output after sending.
CHAT_STATE = f"""(() => {{
  // Scrollers are found ONCE per page and cached on window: the full-DOM
  // getComputedStyle walk this used to run on every 150ms poll was the
  // dominant fixed cost of the stream loop (hundreds of style recalcs per
  // poll on a heavy muse.ai page). Re-found only when the scroll heights
  // stop matching the cached list (SPA navigation), and only scrolled when
  // the content actually grew.
  let scrollers = window.__muse_scrollers;
  if (!scrollers) {{
    scrollers = [...document.querySelectorAll('*')].filter(e => {{
      const s = getComputedStyle(e);
      return (s.overflowY === 'auto' || s.overflowY === 'scroll') && e.scrollHeight > e.clientHeight + 50;
    }});
    window.__muse_scrollers = scrollers;
    window.__muse_scroller_heights = scrollers.map(e => e.scrollHeight);
  }}
  let grew = false;
  for (let i = 0; i < scrollers.length; i++) {{
    const e = scrollers[i];
    if (!e.isConnected) {{ window.__muse_scrollers = null; scrollers = []; break; }}
    const sh = e.scrollHeight;
    if (sh !== window.__muse_scroller_heights[i]) {{ grew = true; window.__muse_scroller_heights[i] = sh; }}
  }}
  if (grew) {{ for (const e of scrollers) {{ e.scrollTop = e.scrollHeight; }} }}
  const bubbles = [...document.querySelectorAll({q(AGENT_BUBBLE)})];
  // Read only the tail bubbles: innerText forces layout per bubble and the
  // stream loop only ever consumes the new ones. The full count still goes
  // out so Python can compute the offset.
  const readFrom = Math.max(0, bubbles.length - {BUBBLE_READ_LIMIT});
  const bubbleTexts = bubbles.slice(readFrom).map(b => (b.innerText || '').trim());
  const last = bubbleTexts.length ? bubbleTexts[bubbleTexts.length - 1] : '';
  const generating = !!document.querySelector({q(STOP_BUTTON)});
  const atts = [...document.querySelectorAll({q(ATTACHMENT)})].map(a => {{
    const v = a.querySelector('video'), i = a.querySelector('img');
    const m = v || i;
    return {{
      tid: a.getAttribute('data-testid') || '',
      kind: v ? 'video' : (i ? 'image' : 'unknown'),
      src: m ? (m.currentSrc || m.src || '') : '',
      w: m ? (m.videoWidth || m.naturalWidth || 0) : 0,
      h: m ? (m.videoHeight || m.naturalHeight || 0) : 0,
    }};
  }});
  // body.innerText is one of the most expensive reads on the page; the quota
  // hint only matters once generation stopped, so skip it mid-stream.
  const tail = generating ? '' : (document.body ? document.body.innerText.slice(-600) : '');
  return {{ agentCount: bubbles.length, lastText: last, bubbleTexts,
            generating,
            approval: !!document.querySelector({q(APPROVAL_CARD)}),
            attachments: atts, tail }};
}})()"""


# Click "Deny" on every pending approval card; the agent then carries on without
# the action (and the result stays private instead of becoming a public link).
DENY_APPROVALS = f"""(() => {{
  const denied = [];
  for (const card of document.querySelectorAll({q(APPROVAL_CARD)})) {{
    const btn = [...card.querySelectorAll('button,[role=button]')]
      .find(b => /^(deny|decline|reject|don.t allow)$/i.test((b.innerText || '').trim()));
    if (btn && !btn.disabled) {{
      btn.click();
      denied.push(card.getAttribute('aria-label') || 'approval request');
    }}
  }}
  return denied;
}})()"""


# Media links that the assistant delivered as a text bubble / anchor / <video>
# element rather than as an inline attachment presentation. Scans the last agent
# bubble for every candidate URL (anchor hrefs, media element srcs incl. blob:,
# and bare URLs in the text) and returns the bubble HTML for diagnostics.
LAST_BUBBLE_MEDIA = f"""(() => {{
  const bubbles = [...document.querySelectorAll({q(AGENT_BUBBLE)})];
  const b = bubbles.length ? bubbles[bubbles.length - 1] : null;
  if (!b) return {{ links: [], html: '' }};
  const urls = [];
  const push = (u) => {{ if (u && !urls.includes(u)) urls.push(u); }};
  b.querySelectorAll('video, source').forEach(m => push(m.currentSrc || m.src || ''));
  b.querySelectorAll('a[href]').forEach(a => push(a.href || ''));
  b.querySelectorAll('img').forEach(m => push(m.currentSrc || m.src || ''));
  const text = b.innerText || '';
  const re = /https?:\\/\\/[^\\s)<>"']+/g;
  let mm; while ((mm = re.exec(text))) push(mm[0]);
  return {{ links: urls, html: (b.outerHTML || '').slice(0, 2000) }};
}})()"""


def fill_input(text: str) -> str:
    """Set the textarea value through the native setter so React picks it up."""
    return f"""(() => {{
  const ta = document.querySelector({q(INPUT)});
  if (!ta) return {{ ok: false, err: 'no-input' }};
  ta.focus();
  const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
  setter.call(ta, {q(text)});
  ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
  return {{ ok: true, len: ta.value.length }};
}})()"""


CLICK_SEND = """(() => {
  const btn = [...document.querySelectorAll('button,[role=button]')]
    .filter(b => b.offsetParent !== null)
    .find(b => /send|发送|發送|submit/i.test((b.getAttribute('aria-label') || '') + ' ' + (b.getAttribute('data-testid') || '')));
  if (!btn) return 'missing';
  if (btn.disabled) return 'disabled';
  btn.click();
  return 'clicked';
})()"""

INPUT_EMPTY = f"!(document.querySelector({q(INPUT)}) || {{value: ''}}).value"


def attach_file(b64: str, mime: str, filename: str) -> str:
    return f"""(() => {{
  try {{
    const input = document.querySelector({q(FILE_INPUT)});
    if (!input) return {{ ok: false, err: 'no-file-input' }};
    const bin = atob({q(b64)});
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], {q(filename)}, {{ type: {q(mime)} }}));
    input.files = dt.files;
    input.dispatchEvent(new Event('change', {{ bubbles: true }}));
    return {{ ok: true }};
  }} catch (e) {{ return {{ ok: false, err: String(e) }}; }}
}})()"""


def fetch_as_base64(url: str) -> str:
    """Fetch a (possibly blob:) URL inside the page context and return base64 bytes."""
    return f"""(async () => {{
  try {{
    const r = await fetch({q(url)});
    const b = await r.blob();
    const buf = new Uint8Array(await b.arrayBuffer());
    let s = '';
    for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
    return {{ ok: true, mime: b.type || '', b64: btoa(s) }};
  }} catch (e) {{ return {{ ok: false, err: String(e) }}; }}
}})()"""


# ---------------------------------------------------------------- quota
# The quota lives in the dock's Settings menu -> Settings -> General -> Usage:
#   Usage / Free plan / Weekly limit resets on Sep 30 / 1% used /
#   Additional tokens / Never expires / 0% used (2B tokens left) / Language
# Labels are matched in English, simplified and traditional Chinese.
SETTINGS_LABELS = ("Settings", "設定", "设置")
SETTINGS_DOCK = '[data-testid="hatch-dock-more"]'

_VISIBLE = ("const visible = e => e.getClientRects().length > 0"
            " && getComputedStyle(e).visibility !== 'hidden';")
_CENTER = ("if (!b) return null; const r = b.getBoundingClientRect();"
           " return {x: Math.round(r.x + r.width / 2), y: Math.round(r.y + r.height / 2)};")

# Centre of the dock's Settings ("more") button, or null.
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




__all__ = [
    "AGENT_BUBBLE",
    "ATTACHMENT",
    "BUBBLE_READ_LIMIT",
    "CHAT_STATE",
    "STATE_DRAIN",
    "parse_usage_text",
]


# Event-driven replacement for the CHAT_STATE poll: a MutationObserver computes
# the same payload in-page on every DOM mutation (batched to >=20ms apart) and
# queues it; the Python side drains the queue with one cheap evaluate per poll
# instead of re-walking the DOM. Returns the LATEST queued snapshot (the delta
# math in Python tolerates skipped intermediates), or null when nothing changed.
# The watcher installs itself on first call and survives thread switches;
# a page reload clears it and the next call reinstalls.
STATE_DRAIN = f"""(() => {{
  const q = window.__muse_queue || (window.__muse_queue = []);
  if (!window.__muse_watching) {{
    window.__muse_watching = true;
    let last_compute = 0;
    const compute = () => {{
      const now = (typeof Date !== 'undefined') ? Date.now() : 0;
      if (now && now - last_compute < 12) return;
      last_compute = now;
      let scrollers = window.__muse_scrollers;
      if (!scrollers) {{
        scrollers = [...document.querySelectorAll('*')].filter(e => {{
          const s = getComputedStyle(e);
          return (s.overflowY === 'auto' || s.overflowY === 'scroll') && e.scrollHeight > e.clientHeight + 50;
        }});
        window.__muse_scrollers = scrollers;
        window.__muse_scroller_heights = scrollers.map(e => e.scrollHeight);
      }}
      let grew = false;
      for (let i = 0; i < scrollers.length; i++) {{
        const e = scrollers[i];
        if (!e.isConnected) {{ window.__muse_scrollers = null; grew = true; break; }}
        const sh = e.scrollHeight;
        if (sh !== window.__muse_scroller_heights[i]) {{ grew = true; window.__muse_scroller_heights[i] = sh; }}
      }}
      if (grew) {{ for (const e of scrollers) {{ e.scrollTop = e.scrollHeight; }} }}
      const bubbles = [...document.querySelectorAll({q(AGENT_BUBBLE)})];
      const readFrom = Math.max(0, bubbles.length - {BUBBLE_READ_LIMIT});
      const bubbleTexts = bubbles.slice(readFrom).map(b => (b.innerText || '').trim());
      const last = bubbleTexts.length ? bubbleTexts[bubbleTexts.length - 1] : '';
      const generating = !!document.querySelector({q(STOP_BUTTON)});
      const atts = [...document.querySelectorAll({q(ATTACHMENT)})].map(a => {{
        const v = a.querySelector('video'), i = a.querySelector('img');
        const m = v || i;
        return {{
          tid: a.getAttribute('data-testid') || '',
          kind: v ? 'video' : (i ? 'image' : 'unknown'),
          src: m ? (m.currentSrc || m.src || '') : '',
          w: m ? (m.videoWidth || m.naturalWidth || 0) : 0,
          h: m ? (m.videoHeight || m.naturalHeight || 0) : 0,
        }};
      }});
      const tail = generating ? '' : (document.body ? document.body.innerText.slice(-600) : '');
      window.__muse_queue.push({{ agentCount: bubbles.length, lastText: last, bubbleTexts,
            generating,
            approval: !!document.querySelector({q(APPROVAL_CARD)}),
            attachments: atts, tail }});
      if (window.__muse_queue.length > 8) window.__muse_queue.shift();
    }};
    const obs = new MutationObserver(compute);
    obs.observe(document.body, {{ childList: true, subtree: true, characterData: true }});
    compute();
    const fresh = q.splice(0, q.length);
    return fresh.length ? fresh[fresh.length - 1] : null;
  }}
  const drained = q.splice(0, q.length);
  return drained.length ? drained[drained.length - 1] : null;
}})()"""
