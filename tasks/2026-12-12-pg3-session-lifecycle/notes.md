# Notes

## G1 investigation (2026-12-12)

### Transport cancellation (pinned ureq 3.1.4, gev-ai request path)

Facts, from the ureq 3.1.4 sources in the local registry and
`ai/src/client.rs` (`run_request`):

- ureq exposes **no cancellation handle** for an in-flight call:
  no cancel token, no abortable body reader in its public API.
  Its `Timeouts` are phase deadlines (connect 10 s, global 600 s
  as configured by gev-ai); `recv_body` is a whole-body duration
  deadline, not a per-read inactivity timeout — setting it short
  would terminate legitimate long generations, which R1 forbids,
  and no per-read timeout exists to set.
- gev-ai's worker (`run_request`) sends the request on a worker
  thread, then reads the SSE body line by line
  (`BufReader::lines()` over `resp.into_body().into_reader()`),
  checking the shared cancel flag before and after each line
  read, and on `tx.send` failure. While the provider streams,
  cancellation latency is one line arrival. While the provider is
  **silent** (before headers during `send`, or between chunks),
  the worker is blocked inside a socket read bounded only by the
  600 s global timeout. `Session::cancel` is prompt host-side,
  but daemon execution release (`wait_for_worker` → permit drop)
  waits for the worker, so today's cancel-to-release bound in
  daemon mode is up to 600 s against a silent provider.
- The non-2xx path (`read_to_string`) and `list_models` share the
  blocking shape but are not the session streaming path; the fix
  targets the streaming read.

Selected mechanism (G4): a **line pump** inside the request
worker. A pump thread owns the body reader and forwards each line
(or the terminal read error / EOF) over a channel; the worker
waits with a short receive timeout, checking the cancel flag
between waits. On cancel the worker returns the cancelled
outcome immediately and drops the channel; the pump thread then
exits on its next failed send, or remains blocked in the read
until the provider sends, closes, or the existing 600 s global
timeout fires — it owns only the response body, holds no session
state, and is never joined. Execution release (worker return →
session free → daemon permit drop) is thereby bounded by the
poll cadence plus scheduling, independent of provider silence.
Rejected alternatives: a body receive timeout (kills legitimate
slow responses — explicitly excluded by R1); replacing the
transport (out of scope, new dependencies); closing the socket
from another thread (ureq exposes no socket handle).

### Identity wiring (starting facts for G2)

Session-id minting points today:

- `AiLogger::create` (ai/src/ailog.rs) mints its own id
  (`new_session_id()`), names the log directory with it, and
  stamps it on every log event. Hosts get it only via
  `logger.session_id()`.
- The daemon's `EventSequence` (cli/src/daemon.rs) mints a
  **different** id per connection; runtime events carry that one.
- gev-ai `Session` has **no identity of its own**: it receives a
  logger via `attach_logger` and uses the logger's id
  implicitly. Turn numbering exists in the session's log
  bookkeeping (`log_turn_seq`, incremented per send; log records
  carry the turn number), but no turn identity reaches runtime
  events.

Consumers: CLI `attach_cli_logger` and the editor's
`ai_log_ensure` both create the logger through the shared
`bootstrap_logger` (PG1) and attach it to the session; the
daemon's driver attaches the same way inside `drive`. The
unification point is therefore: Session owns the id (minted at
construction; a host that must speak before the session exists —
the daemon, whose refusal events precede driver construction —
mints the connection id and hands it to the session, which
adopts it), logger creation takes the session's id, daemon
events take the executing session's id, and the turn identity
(session id + the session's turn sequence) rides the daemon
event envelope and the log's turn records.

## G6 (E1/R2) cancellation architecture investigation (2026-12-13)

Method: source inspection of the pinned stacks plus controlled
prototypes (`~/workspace/pg3-cancel-proto/`, one binary:
behavior stub + four mechanism clients; raw results in
`results.json` there). The stub logs provider-side socket
closure with timestamps; clients self-sample /proc threads,
fds, and RSS after a settle window. Phases: cancel before
send (flag preset), before headers (provider delays headers
5 s), during silent streaming (one chunk then silence), after
partial output (two chunks then silence), after [DONE] with
the connection held open, plus a slow legitimate stream
(chunks 1.2 s apart) and 8× repeated silent cancellations in
one process. "Worker return" is when the request worker
thread finishes; "transport closure" is when the provider
observes the socket close.

### Measured results (cancel point → outcome)

- **Current pump (production PG3 shape).** Worker returns at
  the cancel point in every phase (~2–10 ms), but the
  transport is abandoned, exactly as E1 found: preset cancel
  still sends (1 provider request); in silent/partial phases
  the provider socket stayed open until the client *process
  exited* (stub CLOSE at 4,307 ms vs cancel at ~1,204 ms);
  after [DONE] with a held-open connection the pump thread
  and fd linger (+1 thread, +1 fd, close only at exit);
  a completed slow stream likewise leaves the pump blocked
  in the next read (stub STILL-OPEN). Repeated ×8: **+8
  threads, +8 fds, +3.6 MB RSS, 8 provider sockets open
  simultaneously**, all closing only at process exit
  (t = 14,143 ms). Through a CONNECT proxy the abandoned
  tunnel likewise stayed open until process exit.
- **Direct blocking ureq (pre-PG3 shape).** No abandonment —
  the worker owns the response and drops it — but no
  responsiveness either: before-headers cancel noticed only
  when headers arrived (worker return 5,011 ms); silent and
  partial phases the worker never returned within the 6 s
  observation window (bound is the 600 s global timeout);
  the repeated-cancellation protocol could not complete
  (each cycle blocks). Source inspection agrees: ureq
  3.1.4's public API exposes no socket handle, no shutdown,
  no cancel token; phase timeouts are deadlines, not
  cancellation. **Transport-level cancellation is not
  available on the pinned ureq stack.**
- **Asynchronous transport (prototype: tokio current-thread
  runtime on the existing worker thread; reqwest 0.12,
  rustls, redirect policy none; the request future is raced
  against the cancel flag and dropped on cancel).** Genuine
  termination at every phase: preset cancel → **0 provider
  requests** (pre-dispatch check); before-headers → worker
  return at cancel +~10 ms, client fd/thread counts back to
  baseline at settle (the stub detected the closure at its
  first post-cancel write); silent streaming → worker
  return at cancel +~10 ms and **provider-observed socket
  close ~1 ms after the cancel point** (stub CLOSE 1,201 ms,
  cancel ≈1,200 ms); after partial output the same;
  [DONE] with held-open connection → the response drop at
  [DONE] closed the connection in the same millisecond the
  answer completed; slow stream completed fully (3 chunks,
  3.6 s); repeated ×8 → **8/8 sockets closed at their
  cancels, Δthreads 0, Δfds 0**, RSS +~2.1 MB one-off
  (runtime/stack resident, flat across repeats). Through a
  proxy the tunnel closed at the cancel point (proxy log:
  tunnel ended 1,281 ms, cancel ≈1,280 ms).
- **Isolated request execution (prototype: parent spawns
  the same binary as a request child running blocking ureq;
  cancel = kill + reap).** Genuine termination by
  construction (the kernel closes the child's sockets):
  spawn 1–2 ms, kill+reap under the 1 ms reporting
  granularity, provider-observed closure at the child's
  death in every phase, parent Δthreads/Δfds 0 across all
  scenarios including ×8; slow stream completed; preset
  cancel → 0 requests (parent checks before spawning).

### Preservation analysis (for the async candidate)

- **Proxy:** reqwest reads the same env variables by
  default (HTTP_PROXY/HTTPS_PROXY/ALL_PROXY/NO_PROXY) and
  honors NO_PROXY. One wire-visible difference, measured:
  for a plain-http target through a proxy, ureq opens a
  CONNECT tunnel while reqwest forwards in absolute form.
  For https targets both CONNECT. Plain-http providers are
  in practice local and NO_PROXY-bypassed; the difference
  is recorded, not hidden.
- **TLS:** rustls in both stacks (reqwest `rustls-tls`,
  webpki roots). The abort drops the TLS session with the
  socket. reqwest must be pinned `http1_only()`: its
  default ALPN would negotiate HTTP/2 with some providers,
  changing the wire protocol ureq never spoke.
- **Credential-origin protections:** redirect policy maps
  directly — `Policy::none()` for stored auth (production
  rule), limited (10) otherwise; the Authorization header
  is set explicitly per request by gev-ai in both worlds.
- **Request equivalence:** the body is the same
  `request_body_bytes` output; provider-visible header
  deltas are the transport's own (reqwest sends no default
  User-Agent where ureq sends `ureq/3.1.4` — pinnable
  explicitly if wanted).
- **Slow responses:** no timeouts are introduced; the
  stream is awaited indefinitely (the pre-existing 600 s
  global cap is a separate, pre-existing property — E1's
  wording note applies to any comment claiming otherwise).
- **Logging:** the worker still produces the request
  outcome in-process, so `request_end` claiming, payloads,
  and ordering are unchanged in shape. The process
  candidate instead has to ship outcome facts back over a
  pipe for the parent's logger — a new fidelity surface.
- **Costs:** async adds tokio + reqwest (+hyper) to
  gev-ai, the library every host links (~+2 MB resident in
  the prototype, longer builds); a current-thread runtime
  per request worker keeps the session architecture
  unchanged. The process candidate adds no dependencies
  and keeps the wire stack byte-identical (same ureq code
  in the child), at the cost of a per-request process
  protocol: spawn per request, the credential crossing to
  the child (stdin pipe only, never argv/env), child-crash
  mapping, self-spawn during updates (the locked-exe class
  on Windows), and a worker mode in every host binary
  (gev, gev-editor, the daemon).

### Bounded abandonment (fallback, weaker guarantees stated)

The pump plus every mitigation in E1's direction (b)
(pre-send check, bounded channel, [DONE]/error termination,
counting, a cap with admission backpressure, tracking,
abandonment logging) still does **not** terminate the
transport: the socket, thread, and provider operation live
until the provider acts or the 600 s global timeout fires,
and execution release under it can only mean "consumer
execution plus at most N tracked abandoned transports".
It does not meet R2's requirement of genuine local
transport termination before execution release and is
retained only as the documented fallback.

### Recommendation

Adopt the **asynchronous transport** for the request path
(reqwest + tokio current-thread runtime scoped to the
existing worker thread, `http1_only()`, redirect mapping
above, pre-dispatch cancel check): it is the only
in-process mechanism measured to terminate the transport
at every phase, it preserves the session/worker/logging
architecture and request equivalence, and its proxy delta
is confined to plain-http proxying. Isolated execution is
the credible alternative if the dependency cost is
rejected: termination is equally genuine, but the
request-worker process protocol is a larger architectural
change than the transport swap.

### Explicit execution-release event — design (for G7)

- A new daemon protocol event, `Released`, in the existing
  envelope (it therefore carries the connection's
  `session_id` and `turn_id`). Protocol version bumps
  3 → 4 (vocabulary change; stale combinations refuse
  cleanly under the established rule).
- Defined order on **every** path: turn events → `Finished`
  (consumer completion: the turn's terminal state has been
  delivered) → `Released` (execution release) → connection
  close (session closure, observed as EOF after `Released`
  — now distinguishable from daemon death, which shows no
  `Released`). Refusal paths emit Failed → Finished →
  Released (nothing was held; release is signalled so
  consumers have one invariant order).
- `Released` is written only after, in order: the request
  worker has terminated, the transport has terminated
  (with the recommended mechanism the worker's return
  implies the socket is closed), the session log is
  finalized (`session_end` written, via driver drop), and
  the execution permit is dropped. It is never inferred
  from admission; a black-box test observes it directly
  from the frame stream, including after cancellation,
  without consuming admission.
- The daemon module doc gains this lifecycle as protocol
  text (B2: named in a code comment is not documented in
  the protocol), replacing the `serve_client` comment as
  the normative statement.
- Embedded mode has no wire; the correspondence is
  documented (TurnEnded consumed = completion; drive's
  worker-wait return = release; logger drop = closure)
  and needs no change.
