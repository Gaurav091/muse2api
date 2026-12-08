"""In-page scripts that read the muse.ai conversation state."""

from __future__ import annotations

from ._dom_constants import (
    AGENT_BUBBLE,
    APPROVAL_CARD,
    ATTACHMENT,
    BUBBLE_READ_LIMIT,
    INPUT,
    STOP_BUTTON,
    q,
)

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
  // innerHTML is converted back to markdown in Python: innerText is the
  // rendered text and loses headings, list markers, code fences and tables.
  const bubbleHtmls = bubbles.slice(readFrom).map(b => b.innerHTML || '');
  const last = bubbleTexts.length ? bubbleTexts[bubbleTexts.length - 1] : '';
  const lastHtml = bubbles.length ? (bubbles[bubbles.length - 1].innerHTML || '') : '';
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
            bubbleHtmls, lastHtml, generating,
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
      const bubbleHtmls = bubbles.slice(readFrom).map(b => b.innerHTML || '');
      const last = bubbleTexts.length ? bubbleTexts[bubbleTexts.length - 1] : '';
      const lastHtml = bubbles.length ? (bubbles[bubbles.length - 1].innerHTML || '') : '';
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
            bubbleHtmls, lastHtml, generating,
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
