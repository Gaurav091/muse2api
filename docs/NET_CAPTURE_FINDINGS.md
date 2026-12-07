# Network capture findings — the HTTP-driver question (2026-12-07)

Captured live from the repo's authenticated browser during a verified
end-to-end request (`MUSE2API_NET_CAPTURE=1`, then disarmed).

## What muse.ai's chat actually does over the wire

A single streaming chat completion produced exactly these requests:

- `GET https://muse.ai/thread/new?_rsc=...` — React Server Component
  navigation for a new thread
- `GET https://muse.ai/thread/<uuid>?_rsc=...` — the RSC flight payload
- `POST https://muse.ai/api/auth/check` — session validation
- `POST https://muse.ai/api/falco` — Meta telemetry (perf markers, web
  errors); noisy, never the chat itself

**There is no chat-send XHR.** muse.ai is a Next.js RSC application: the
message is submitted as a Server Action (a POST carrying a per-build
`Next-Action` id against the thread URL) and the reply streams back inside
the `text/x-component` flight payload — React's Devalue serialization, with
the text embedded in escaped flight chunks, not a JSON SSE stream.

## Verdict: the browser driver stays

Reasons, in order of weight:

1. **Per-deploy protocol.** Server Action IDs and the flight format are
   build artifacts; every muse.ai deploy can change them. An HTTP driver
   would break silently on their release cadence and needs continuous
   reverse-engineering.
2. **The win is ~25ms.** With the MutationObserver drain, the browser
   path's fixed overhead is one 25ms poll plus a trivial evaluate. The
   model's generation time dominates by orders of magnitude.
3. **Auth fragility.** The browser path already carries the real session
   (cookies, tokens); an HTTP driver must replay the full cookie/CSRF
   surface, including whatever `/api/auth/check` gates.

If muse.ai ever ships a documented streaming chat endpoint, this document
is the place to re-open the decision.

## Performance state after the 2026-12-07 pass

- Event-driven state stream (MutationObserver + queue drain), 25ms poll,
  12ms in-page batch, 2-stable-poll settle, cached scrollers, capped
  bubble reads, `body.innerText` gated on `not generating`.
- `MUSE2API_WARM_THREADS=2` matching `ACCOUNT_MAX_CONCURRENCY=2`.
- Verified end-to-end after the delegate fix: non-streaming
  (`"PONG"`) and streaming (SSE chunks + `[DONE]`) both complete.