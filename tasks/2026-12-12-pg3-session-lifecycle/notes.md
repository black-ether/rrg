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
