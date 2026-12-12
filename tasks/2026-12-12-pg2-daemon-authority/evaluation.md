# E1 — 2026-12-12

**Verdict** `not-yet`

Evaluated implementation `328d709` on `cli-daemon-g1` (handoff
`ddd8214`, base `b56e680`). The execution contracts that PG2 set out
to establish mostly verify clean: sole daemon authority, provider
request equivalence across all three context policies with a
structured document and NEED retrieval, explicit selection and
refusals with zero provider requests, and daemon-owned proxy
routing. Three blocking findings remain, all in the new contract
surface: the protocol schema changed without a version bump and a
stale client is silently misinterpreted; the accepted host
system-prompt request field was not implemented; and there is no
dispatch-time freshness recheck between daemon resolution and
dispatch. The full test matrix was not repeated; checks are targeted
black-box probes (Linux, debug builds of `328d709` and the pre-PG2
`1fafbdf`, deterministic local provider and CONNECT-proxy fixtures)
plus code inspection.

## Blocking findings

### 1. Protocol schema changed, VERSION stayed 1 — stale client silently misinterpreted

`Request` lost `expected_config`, `expected_proxy`, and
`initial_message` and gained `assembly`, but `VERSION` is still 1
in both the `Admission::Ready` frame and the request, and serde
ignores unknown fields while a missing `Option<Assembly>`
deserializes as `None`. A long-running daemon is exactly where
stale combinations occur — it survives the binary upgrade that
replaces the client, and an older client in another shell can meet
a newer daemon. Reproduced with the actual binaries:

- **Pre-PG2 client → PG2 daemon**, `--backend daemon --file doc.rs`:
  exit 0, answer printed, `asking …` printed twice (the old client's
  own line plus the daemon's diagnostic), and the provider received
  the **bare question** — the document context the old client had
  assembled into `initial_message` was silently dropped because the
  new daemon ignores that field and sees `assembly: None`. This is
  a silent wrong answer, not a refusal.
- **PG2 client → pre-PG2 daemon**: fails closed with zero provider
  requests, but only by accident of missing required fields, and
  the user sees `session ended before completion (failed to fill
  whole buffer)` rather than an incompatibility refusal.

The interpretation's assumption that client and daemon "ship as the
same gev binary" does not cover a daemon already running from
before the upgrade, which is the normal stale case. Fix direction:
bump `VERSION` (the admission check already refuses mismatches
cleanly in both directions once the numbers differ), consider
`deny_unknown_fields` on `Request` as defense in depth, and pin
both stale directions with regression tests asserting a clean
incompatibility refusal and zero provider requests.

### 2. Host system prompt field not implemented — accepted scope unmet

The accepted assessment's PG2 scope states "The request carries the
host system prompt as a field" (§9; §4: "a request field is required
before any non-CLI host can use the daemon"), and this task's
interpretation and step S2 repeat it: the client sends "selection
names, question, host system prompt, target, document, and
acquisition outputs". The implementation does not: `Request` has no
system-prompt field, `request_from_turn` sends none, and
`serve_client` still hard-uses `CLI_SYSTEM_PROMPT` in
`Driver::new`. The close-out does not disclose the omission.

There is no behavior difference today — the CLI is the only host
and its prompt is the blank constant, so embedded and daemon
provider bodies match (verified below). But the accepted scope is
unmet, and the omission is precisely what keeps the daemon
CLI-only. Since finding 1 already requires a schema/version
change, the field belongs in the same corrective group: client
sends the host prompt, daemon passes `request.system_prompt` to
`Driver::new`, with a regression test that a non-empty host prompt
reaches the provider's system message.

### 3. No dispatch-time freshness recheck in the daemon

Removing client agreement checks was authorized and is done
correctly. Dispatch-time freshness — R1: "Preserve dispatch-time
freshness"; assessment PG2 done-when: "dispatch-time freshness and
the block/no-substitution rules stand" — has no explicit
implementation. `serve_client` resolves once at request start
(checked aistate load, `resolve_selection`, selection block,
keyless-only), then writes the `asking …` diagnostic, assembles
the first message, spawns the control thread, constructs the
driver, attaches the logger inside `drive`, and only then
dispatches to the provider. Nothing re-reads `ai.toml`/`state.toml`
or re-checks `freshness_change` in that window. A configuration
change landing after daemon resolution — provider, endpoint, auth,
model, or a newly blocked selection — is silently dispatched under
the stale resolution, with the `asking …` line already reporting
the old identity.

Embedded mode, by contrast, re-resolves and compares security
fields in `verify_fresh_before_dispatch` immediately before
`run_turn`. The daemon should mirror that structure: re-resolve
immediately before `driver.drive`, compare with
`freshness_change` (plus block/keyless re-checks), and refuse with
zero provider requests on change. The residual race after that
recheck is the same class embedded mode already accepts; the
current resolve-to-dispatch window, spanning a client write,
assembly, and logger attach with no recheck at all, is not.

## Verified findings

### Sole configuration and context-policy authority

The client daemon path resolves no provider configuration: it
checks `ai.toml` exists, reads only the configured log directory
from the providers file, and sends selection names, question,
target, document snapshot, and acquisition outputs (name, language,
header, rendered view and outline text). No resolved config, no
fingerprints, no pre-assembled message cross IPC; both fingerprint
functions are deleted. The daemon resolves at request time and
reports the resolved identity in its first event; refusals carry
no `asking …` line.

Probed: daemon started under provider `Old`/`model-old`/view
policy, config then edited to `New`/`model-new`/full policy before
the ask — the daemon adopted the current config, reported
`asking New (model-new)…`, sent `model-new`, and its provider body
was byte-identical to embedded execution under the edited config.
That silent adoption is the authorized contract change, working as
specified.

### Provider request equivalence, structured document, NEED

Embedded vs warm-daemon provider bodies are byte-identical for
each of view/folded/full, using a structured `--file doc.rs`
(real `rrg` sibling, sections present) with a `NEED: section`
retrieval round in every policy: two requests per mode, identical
bodies, fetched section content present in the follow-up. The
daemon chooses the builder under its resolved policy from the
shipped acquisition outputs; `whole_target` mirroring holds for
the full policy. The new unit test
`daemon_assembly_matches_client_assembly_for_every_policy` and the
7 daemon integration tests in `cli_pipes` also pass on the
implementation revision.

### Explicit selection and refusals, zero provider requests

- `--provider Beta --model override-x` against a two-provider
  config: daemon reports `asking Beta (override-x)…` and the
  provider body carries `override-x`. Selection names are honored
  server-side; no silent substitution.
- Unknown provider (`--provider Nope`): exit 1, daemon wording
  names the missing provider, **0** provider requests.
- Blocked provider (invalid auth definition, explicit selection):
  exit 1, `the selected provider 'Broken' is blocked: …`, **0**
  requests, no fallback to a standing provider.
- Keyless-only (explicit selection of an `auth = "env"` provider):
  exit 1 with the keyless-only refusal from the daemon, **0**
  requests. The stored-auth variant is covered by the existing
  integration test, which passes.

### Daemon-owned proxy routing

All against controlled fixtures, with proxy variables scrubbed
from the client unless stated:

- Daemon `HTTP_PROXY` set, client none, non-local provider host:
  the daemon tunnels via `CONNECT provider.test:<port>` through
  its own proxy and the answer returns — the exact setup PG2
  authorized changing from refusal to execution.
- Client proxy then changed to a dead port against the same
  running daemon: still tunnels through the daemon's proxy;
  frontend changes do not affect it.
- Daemon dead-port proxy with `NO_PROXY=127.0.0.1`, local
  provider: reached directly, bypass honored from the daemon's
  environment.
- Client dead `HTTP_PROXY`/`ALL_PROXY`, daemon none: succeeds
  direct. Mismatched frontend environments no longer refuse in
  either direction.

Minor documentation gap: the runtime-owned network rule is stated
in `MAP.md` and the `daemon.rs` module doc, but not in any
user-facing surface (`--help` still only lists `--serve-ai`).
Step S3 asked for user-facing documentation where the daemon is
described; worth adding with the corrective group, not blocking
on its own.

## Remaining limitations

- Windows/macOS behavior rests on CI; all probes ran on Linux.
  Named-pipe stale-combination behavior was not exercised — the
  version check is transport-independent code, but the silent-drop
  reproduction is Unix-socket only.
- The freshness window was established by code inspection, not by
  racing a config edit into it; no deterministic black-box trigger
  exists without pausing the daemon between resolve and dispatch.
- The log directory is still read client-side from `ai.toml` and
  shipped as a `LogSetting`; provider configuration and context
  policy authority are the daemon's, log-directory resolution is
  not. This matches PG1 behavior and the recorded interpretation,
  and is noted only to bound the sole-authority claim.
- Refusal wording for blocked/unknown selections is now the
  daemon's shorter server-side text, as the close-out discloses;
  classes, exit codes, and zero-request guarantees are unchanged.

## Verification

- CI run 48966091511 verified directly: 12/12 jobs succeeded
  (test, installer, lifecycle on Windows, Ubuntu, macOS 15, macOS
  15 Intel) at exact head `328d709b1cd226227fd9d51961ec7f52914f88f4`.
  [GitHub Actions run](https://github.com/black-ether/gev/actions/runs/48966091511)
- Production code was not modified and PG3 was not begun. User
  acceptance and any merge remain Jo's decision.

# E2 — 2026-12-12

**Verdict** `not-yet`

Targeted re-evaluation of corrective group G3 (implementation
`eaad461`, handoff `a3b33fb`), covering only the E1 delta. E1's
verified findings carry forward unchanged: sole authority,
equivalence across all three context policies with structured
document and NEED retrieval, explicit selection and zero-request
refusals, daemon-owned proxy routing. Two of the three E1
blockers are fully resolved and verified with the actual binaries;
the freshness recheck exists but is placed where it cannot do its
job, and CI is red on a diagnosed test-helper bug. No production
code was modified and PG3 was not begun.

## Resolved: protocol version (E1 finding 1)

`VERSION` is 2, `Request` denies unknown fields, and
`serve_client` checks the raw frame's version before deserializing,
refusing with a clean `Failed` event. Re-ran the actual binary
combinations in both directions (pre-PG2 `1fafbdf` and PG2
`328d709` clients/daemons against the G3 binary, structured
`--file doc.rs` ask each time):

- PG2 client → G3 daemon: exit 1,
  `gev: AI daemon: incompatible AI daemon protocol version`,
  **0** provider requests. The silent document drop is gone.
- Pre-PG2 client → G3 daemon: same clean refusal, **0** requests.
- G3 client → PG2 daemon: same clean refusal at admission,
  **0** requests. The ugly EOF error is gone.
- G3 client → pre-PG2 daemon: same clean refusal, **0** requests.

The new unit test (version-1 shape and unknown-field shape both
fail deserialization) and the two protocol-level integration tests
pass locally. One of those integration tests is the CI failure
diagnosed below; the production behavior it targets is verified
correct by the binary probes above.

## Resolved: host system prompt field (E1 finding 2)

`Request` carries a required `system_prompt`; the client sends its
host prompt (`CLI_SYSTEM_PROMPT` from `ask_with_prompt`), and
`serve_client` passes `&request.system_prompt` to `Driver::new` —
the daemon hardcode is gone. Verified end to end with a raw
version-2 frame carrying a non-default prompt
(`HOST PROMPT PIN — be terse`): the provider request's system
message is exactly that string, role `system`, one request, no
refusal events. A normal G3 client ask sends the blank CLI prompt
and the system message is empty, as before. The close-out now
also corrects the G1 record that implied the field had been sent.

## Not yet: freshness recheck placement (E1 finding 3)

`recheck_fresh` is the right check — daemon-side re-resolution
through the same checked load/selection/block/keyless path,
compared with `freshness_change`, refusing with the shared
wording and nothing sent; its unit test (resolve, change model on
disk, named refusal; unchanged passes) executes green. But it
runs **immediately after the initial resolution**, before the
`asking …` diagnostic write, message assembly, target/control
setup, `Driver::new`, and — inside `drive` — logger attachment
and `Session::send`. That leaves essentially the whole
resolve-to-dispatch window E1 identified still unprotected: a
configuration change landing during assembly (arbitrarily large
documents), a diagnostic write stalled by a slow client (5 s write
timeout), or logger filesystem work is still silently dispatched
under the stale resolution. A recheck adjacent to the resolution
it rechecks only catches changes in the microseconds between the
two loads; it does not satisfy the dispatch-time freshness
contract, and it is not where E1's fix direction put it
("re-resolve immediately before `driver.drive`").

Move the recheck to immediately before `driver.drive` — after
assembly, control-thread setup, and driver construction, keeping
the diagnostic after it so a refusal still carries no `asking …`
line. The residual window after that point (logger attach inside
`drive`, send setup) is the same class embedded mode accepts
after `verify_fresh_before_dispatch`, and is in fact narrower
than embedded's verify-to-send path. A pre-send hook inside
`drive`, after logger attachment, would be closer still but
changes the shared driver for marginal gain and would refuse
after `session_start` is logged; immediately-before-`drive` is
the proportionate placement. Minor, same area: the
`recheck_fresh` comment claims system-prompt and context-policy
changes are caught; `freshness_change` compares neither (matching
embedded semantics, which is fine) — the comment should not
overclaim.

## CI failure diagnosed: test-helper endpoint derivation

Run 48975729404 at exact head `eaad461`: 11/12 jobs green; sole
failure `test (ubuntu-latest)` (job 150636632333),
`daemon_client_refuses_a_version_1_daemon_cleanly` panicking with
`could not connect (No such file or directory)` instead of the
incompatibility refusal. The suspected cause is **confirmed**:

- Production `endpoint()` in `cli/src/daemon/unix.rs` selects
  `XDG_RUNTIME_DIR` when it is absolute, a private (0700, owned)
  directory, and the socket path fits — regardless of whether the
  socket exists yet.
- The test helper `daemon_socket_path` selects the XDG candidate
  only `if candidate.exists()`, otherwise falls back to `/tmp`.
- In this test no daemon is running yet, so the socket does not
  exist: the helper returns the `/tmp` path and binds the fake
  version-1 listener there, while the production client — on
  GitHub's Ubuntu runners, where `XDG_RUNTIME_DIR` is a valid
  private directory — connects under XDG and finds nothing.
- The other two new tests start a real daemon first, so the
  socket exists, the helper finds it, and they pass on CI.

Reproduced locally exactly: the test passes with
`XDG_RUNTIME_DIR` unset and fails with the identical
socket-not-found panic when `XDG_RUNTIME_DIR` points at a private
0700 directory; the other two tests pass under the same XDG
setting. This is a test-helper bug, not a production defect — the
binary probes above verify the refusal behavior itself. Fix:
make `daemon_socket_path` replicate production selection
(absolute + private-dir + length checks) instead of
existence-based selection. Required checks must pass before
acceptance, so this needs fixing in the same corrective pass even
though the production code is correct.

## Help text

Verified: `--help` now reads
`gev --serve-ai  serve daemon asks (the daemon resolves config itself, uses its own proxy env; restart it to pick up new settings)`.
That states the runtime-owned contract where a user will see it;
E1's minor documentation gap is closed.

## Remaining limitations

Unchanged from E1 where still applicable: Windows/macOS rest on
CI (the stale-combination binary probes are Unix-socket; the
admission version check is transport-independent), and
log-directory resolution remains client-side. The freshness
window is again established by code-order inspection; the unit
seam proves the recheck logic, and placement is the open point,
not the comparison itself.

# E3 — 2026-12-12

**Verdict** `accept`

Final targeted re-evaluation of corrective group G4
(implementation `ff05590`, handoff `2e119b0`), strictly limited to
E2's two remaining findings. All previously verified E1/E2
findings carry forward: sole configuration/context-policy
authority, provider-request equivalence across all three policies
with structured document and NEED retrieval, explicit selection
and zero-request refusals, daemon-owned proxy routing, protocol
version 2 stale-combination refusals in both directions,
transported host system prompt, and the corrected help text.
Broader equivalence testing was not repeated and no acceptance
criteria were expanded.

## Freshness recheck placement, refusal, slot and thread cleanup

`recheck_fresh` now runs inside the execution scope, after
message assembly, control-thread setup, and `Driver::new`,
immediately before `driver.drive`; the `asking …` diagnostic is
written only after it succeeds. That is the placement E2
specified. The comparison comment now states exactly the fields
`freshness_change` compares (selection block, provider, endpoint,
auth, credential reference, model) with no overclaim.

Refusal behavior verified black-box, not only by the unit seam:
with a 28 MiB assembly payload widening the assembly window, a
model edit (`model-a` → `model-b`) raced in after daemon
resolution produced exactly
`Failed("the model for 'Fixture' changed from model-a to model-b since the daemon resolved the configuration for this ask; nothing was sent")`
followed by `Finished`, no `asking …` diagnostic, and **zero**
provider requests. An immediate follow-up ask through the normal
client was then served normally under `model-b` (exit 0, answer,
one provider request) — the execution slot was released and the
daemon remained healthy. By inspection the refused path also
cleans up correctly in the error cases: `wait_for_worker` (no
worker was started), driver and permit dropped, `done` set so the
scoped control thread exits its 100 ms read loop and is joined at
scope end; a failed `Failed`/`Finished` write still reaches the
same permit drop and `done` store. The existing unit test
`daemon_freshness_recheck_catches_changes_after_resolution`
passes on the implementation revision.

The residual window after the recheck (logger attachment inside
`drive`, send setup) remains the same class embedded mode accepts
after `verify_fresh_before_dispatch`, as recorded in E2.

## Socket-path test helper under both XDG conditions

`daemon_socket_path` now replicates production `endpoint()`
selection exactly: `XDG_RUNTIME_DIR` when absolute, a private
directory (owned, mode 0700), and the socket path fits; `/tmp`
otherwise — never socket existence. The three protocol tests
(`daemon_client_refuses_a_version_1_daemon_cleanly`,
`daemon_refuses_a_version_1_request_frame_cleanly`,
`daemon_executes_the_request_system_prompt`) pass 3/3 locally
with `XDG_RUNTIME_DIR` unset and 3/3 with it set to a valid
private 0700 directory — the condition that failed in E2's CI
run and reproduced the failure locally before the fix.

## CI

Run 48985960939 verified directly: **12/12 jobs succeeded**
(test, installer, lifecycle on Windows, Ubuntu, macOS 15, macOS
15 Intel) at exact head
`ff055902d6e76a8491760734d69f5f012ddaa48f`, conclusion success.
[GitHub Actions run](https://github.com/black-ether/gev/actions/runs/48985960939)

Production code was not modified and PG3 was not begun. User
acceptance and any merge remain Jo's decision; status is left
`awaiting-evaluation` for that call.
