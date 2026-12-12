---
id: pg3-session-lifecycle
status: active
base: ad768dc
revision: 2
requests: [R1, R2]
evaluation: not-yet
related: [shared-harness-runtime, pg1-harness-consolidation, pg2-daemon-authority]
---

# PG3: Session lifecycle and identity

Make the harness's session lifecycle one coherent, observable
model, per the accepted shared-harness-runtime assessment (§5.3,
§7 PG3) and R1: one session identity across runtime events and
logs with a distinct turn identity; consumer completion, execution
release, and session closure explicitly observable and distinct;
responsive cancellation with a short, documented, experimentally
verified execution-release bound; and correct logging termination
(session_end last, exactly once) in every host.

Done when:
- The executing session's identity is the same value in the
  daemon's runtime events and in the session log (and the editor
  follows the same rule: its log carries its session's identity);
  a turn identity distinct from the session identity is carried
  across the turn's runtime events and log records.
- Consumer completion, execution release, and session closure are
  separately observable points in the daemon lifecycle (and named
  as such), not inferred from transport EOF.
- Cancellation releases execution within a short bound that is
  documented and experimentally verified against a controlled
  fixture, including against a provider that goes silent
  mid-stream; no receive timeout is introduced that can terminate
  a legitimate slow response (a slow-stream fixture completes).
- Every host's session log ends with session_end, last and
  exactly once (CLI embedded, daemon, editor).
- The close-out references, for each criterion, its
  implementation location and verification evidence, checked
  against the actual code.
- PG1/PG2 contracts and embedded behavior are preserved (fixture
  harness equivalence; protocol version unchanged unless a wire
  change forces a bump, which the criteria above do not require:
  the daemon event envelope already carries session identity, and
  turn identity rides the existing envelope).

Out of scope: persistent conversations, detached execution,
gevh integration, editor driver migration, PG4+ work.

## Plan

- [x] G1: Investigation record — transport cancellation behavior and identity wiring | evidence: notes.md (ureq 3.1.4 sources; ai/src/client.rs request path)
  - [x] S1: Establish from the pinned ureq 3.1.4 source and the gev-ai request path how cancellation propagates today, what blocks, and which mechanisms can bound execution release without a response-killing receive timeout; record the selected mechanism and rejected alternatives in notes.md.
  - [x] S2: Map every session-id minting point and consumer (logger creation, daemon event envelope, editor attach) and the current turn numbering, as the identity group's starting facts.
- [x] G2: Unified session identity and turn identity | tests: gev-ai 297 lib + integration green, daemon identity integration test, editor identity test (local)
  - [x] S1: gev-ai Session owns its identity (minted at construction; the daemon host supplies the connection's id so pre-driver events and the session share one value); expose id and current turn identity.
  - [x] S2: Logger creation takes the session's identity (shared bootstrap and editor attach), so the log directory, session_start, and every event carry the session's id; daemon events take the executing session's id and the turn identity.
  - [x] S3: Pin identity unification with tests (daemon event session_id == log session_id; turn identity distinct and consistent across a turn's events and log records; editor attach follows the same rule).
- [x] G3: Lifecycle observability and logging termination | tests: identity test closure assertions, editor termination test, PG1 CLI evidence carried (local)
  - [x] S1: Name and pin the daemon lifecycle points — consumer completion (Finished written after the turn's terminal state is delivered), execution release (permit released after the request worker has left), session closure (connection served to its end) — with tests observing each distinctly, including after cancellation.
  - [x] S2: Audit logging termination in all three hosts; the editor gains an explicit, exactly-once session_end at session close; tests assert session_end is last and exactly once per log.
- [x] G4: Responsive cancellation with a verified release bound | tests: worker bound 30 ms and daemon release 52 ms measured locally against silent-provider fixtures; slow-stream completion (local)
  - [x] S1: Implement the mechanism selected in G1 so a cancelled request's worker returns promptly even when the provider is silent mid-stream, without any new receive timeout on the response body.
  - [x] S2: Measure the cancel-to-execution-release bound against controlled fixtures (silent provider; slow-but-legitimate stream completes) and document the bound and its mechanism in code and the task record.
- [x] G5: Verification and close-out | tests: gev-ai 320 pass, gev-cli 150 pass + 2 ignored (bin) and all integration targets green (cli_pipes 30), gev-editor 602 pass (lib), fixture harness equivalent in all modes (local)
  - [x] S1: Full local verification (per-suite TMPDIR discipline), fixture harness equivalence in all modes, per-criterion evidence table in the close-out checked against the code.
  - [x] S2: Close out at awaiting-evaluation, push, submit CI without waiting.
- [x] G6 (E1/R2): Cancellation architecture investigation and corrective plan — no production changes | evidence: prototypes and results in ~/workspace/pg3-cancel-proto/ (drive.py, results.json); findings in notes.md
  - [x] S1: Correct the G5 close-out record (test counts per platform and target, harness baseline revision/sample count and comparison scope) and account for the outstanding lock-message discrepancy, as dated corrections.
  - [x] S2: Prototype and measure the candidate mechanisms — transport-level cancellation on the pinned ureq stack, an asynchronous transport with explicit cancellation, isolated request execution, bounded abandonment as fallback — across the five cancellation phases, measuring socket closure, worker termination, threads, descriptors, memory, latency, and repeated-cancellation behavior.
  - [x] S3: Design the explicit execution-release protocol event (session + turn identity; completion / release / closure distinct and ordered; no admission inference).
  - [x] S4: Present the investigation, measured evidence, recommended mechanism, and the corrective plan (G7, unimplemented) for Jojo's review; stop.
- [ ] G7 (E1): Corrective implementation — NOT STARTED, awaiting Jojo's review of G6
  - [ ] S1: Replace the request transport per the reviewed mechanism (async candidate: reqwest + tokio current-thread runtime on the existing worker thread, http1_only, redirect mapping, pre-dispatch cancel check, response dropped on cancel/[DONE]/error); remove the detached pump; preserve request equivalence, proxy/TLS behavior (recording the plain-http proxy delta), and logging behavior.
  - [ ] S2: Add the Released protocol event (protocol version 4), the defined Finished → Released → EOF order on every path, the lifecycle as daemon protocol text, and client handling that can observe release without consuming admission.
  - [ ] S3: Regression pins from E1: repeated-cancellation accumulation returns threads/fds/sockets to baseline; preset cancel sends zero provider requests; cancel-before-headers terminates the transport; [DONE]-held-open closes; slow-stream completion; proxy fixtures.
  - [ ] S4: Align the second-daemon lock message (the outstanding §9 item accounted in the G6 corrections).
  - [ ] S5: Correct the G4 comment overclaims (the 600 s global timeout vs "indefinitely"); full verification, fixture harness, close out at awaiting-evaluation.

## Notes

- G1 investigation (2026-12-12, detail in notes.md): the pinned
  ureq 3.1.4 exposes no cancellation handle for an in-flight call;
  gev-ai's worker checks the cancel flag between SSE line reads,
  but a silent provider leaves it blocked in a read bounded only
  by the 600 s global timeout — today's cancel-to-release bound
  in daemon mode. Selected mechanism: a detached line-pump thread
  inside the request worker, so the worker waits on line arrival
  or cancellation with a short poll and returns promptly on
  cancel; the pump thread is bounded by the existing global
  timeout and holds no session state. No receive timeout is added.
- PG2 closed and archived before this task opened (E3 accept;
  `tasks/archive/2026-12-12-pg2-daemon-authority/`).
- Close-out — per-criterion evidence (checked against the code
  at submission):
  - **Unified session identity.** Implementation: `Session`
    owns `id` (ai/src/session.rs: minted in `Session::new`,
    adopted via `Session::with_id`); `AiLogger::create_with_id`
    and the shared `bootstrap_logger(base, session_id, …)`
    (ai/src/ailog.rs), called with `session.id()` by the CLI
    (`attach_cli_logger`) and the editor (`ai_log_ensure`);
    the daemon mints the connection id in `serve_client`,
    `Driver::new_with_id` adopts it, and `EventSequence`
    stamps it on every event (cli/src/daemon.rs). Evidence:
    `daemon_events_and_log_share_one_session_identity`
    (cli/tests/cli_pipes.rs) — every frame's session_id equals
    the log directory's suffix and every log record's
    session_id; the editor test
    `ai_logging_carries_the_session_identity_and_ends_once`
    (tui/src/app/tests.rs) — same rule for the panel session.
  - **Distinct turn identity.** Implementation: the session's
    unconditional `turn_seq` (incremented at every committed
    send, logged or not), `Session::turn_id()` =
    `<session>/<n>`; daemon events carry `turn_id`
    (`SessionEvent.turn_id`); log turn records carry the same
    number (`turn_id` field in ailog turn records, payload
    names t<n>-… unchanged). The daemon protocol version
    bumped 2 → 3 for the envelope addition, per the G3 rule
    that a schema change bumps the version; stale
    combinations still refuse cleanly (the version-1 tests
    updated to expect admission version 3). Evidence: the
    identity test asserts every frame's turn_id is
    `<session>/1`, distinct from the session id, and the
    log's turn_start numbers turn 1;
    `daemon_event_ids_are_unique_across_sessions_and_ordered_within_each`
    pins turn identity at the unit level.
  - **Consumer completion / execution release / session
    closure, distinctly observable.** Implementation: the
    three points are named in `serve_client`
    (cli/src/daemon.rs) — completion is the Finished frame
    (on the interrupted path it is written before release,
    deliberately, so the consumer learns the outcome
    promptly); release is `wait_for_worker` + driver drop
    + permit drop; closure is `serve_client` returning
    (stream drop). Evidence: the identity test observes
    completion (Finished frame) and closure (EOF read
    after Finished) separately; release is observed by
    the admission probe in
    `daemon_releases_execution_promptly_after_client_disconnect_mid_silence`
    (Busy → Ready) and by the follow-up ask served in
    `daemon_refuses_concurrent_asks_and_cancels_on_client_exit`.
  - **Responsive cancellation, documented bound.**
    Implementation: `pump_request` / `PumpEvent` /
    `PUMP_POLL` (ai/src/client.rs) — a detached pump
    thread owns the blocking send and line reads; the
    worker polls at 25 ms and returns the cancelled
    outcome promptly; no receive timeout added (the
    slow-stream path waits indefinitely, as before).
    Documented bound: **2 seconds** from cancellation
    taking effect to execution release (stated at
    `PUMP_POLL`). Measured locally: cancel-to-worker-
    return **30 ms** (`cancel_releases_the_worker_while_the_provider_is_silent`,
    ai/tests/ai_client.rs, asserted < 2 s);
    client-disconnect-to-daemon-release **52 ms**
    (cli_pipes release test, asserted < 5 s for CI
    headroom). No-timeout evidence:
    `daemon_slow_stream_completes` — chunks 1.2 s apart
    complete normally through the daemon.
  - **Logging termination.** Implementation: `AiLogger`
    session_end is exactly-once guarded and written on
    drop (ai/src/ailog.rs); hosts end the session by
    ending the logger's ownership (CLI run end, daemon
    driver drop, editor model drop). Evidence: the
    daemon identity test and the editor identity test
    both assert session_end is the last record and
    occurs exactly once (and that none appears while
    the editor session is open); the CLI embedded case
    is PG1-proven and re-verified by the fixture
    harness's identical log event sequences.
  - **PG1/PG2 preservation.** Fixture harness: provider
    fingerprints and log event sequences byte-identical
    to the pre-PG2 binary in embedded, cold-daemon, and
    warm-daemon modes. Embedded behavior otherwise
    unchanged except the two intended deltas: its logs
    now carry the session's own id by construction
    (same value the logger minted before — the CLI
    session is the logger's only consumer), and its
    cancellation is prompt under provider silence
    (the pump), where it previously waited for the
    next chunk.
  - **Contract change recorded:** the pre-PG3
    concurrency test expected the execution slot to
    stay busy until the *provider* finished its
    response after a cancellation. PG3's release
    criterion supersedes that expectation: release
    follows the worker, which now returns within the
    bound regardless of the provider. The test
    (`daemon_refuses_concurrent_asks_and_cancels_on_client_exit`)
    was updated to assert admission-without-completion
    before the provider resumes, and completion after;
    its log assertions (turn_end cancelled, session_end
    last, request_end cancelled) are unchanged.
  - Commits are grouped by area (identity in gev-ai +
    hosts; lifecycle/cancellation in the daemon, the
    request path, and the test suites) because the
    groups share files; each commit names its groups.

- Corrections to the G5 close-out (2026-12-13, per E1 and R2;
  the G5 text above stands as written and is corrected here):
  - **Test counts.** The editor figure is a lib-only count:
    gev-editor totals **627** (602 lib + 25 integration); PG3
    added one lib test over PG2's 626. gev-ai **320** is the
    Ubuntu total (297 lib + 23 integration; macOS 318,
    Windows 317 by cfg). gev-cli bin is 150 pass + 2 ignored
    on Linux (Windows 149 + 2); `cli_pipes` is 30 on Unix,
    25 on Windows. CI run 48995006629 was 12/12 at `fd946d8`.
  - **Harness baseline.** The equivalence comparison ran
    against the PG1-era outputs (`pg1-before-*.json`,
    recorded before PG2, samples 2), not an unnamed
    "pre-PG2 binary" in the abstract; the comparison covers
    provider request-body hashes and sorted log event-kind
    sequences only — not stdout/stderr beyond the harness's
    own assertions, identities, payloads, refusals, or
    cancellation. The evaluator's independent re-run
    (pre-PG3 `ff05590` vs `fd946d8`, samples 1) found the
    same equivalence within that scope.
  - **Lock-message discrepancy — accounted.** The accepted
    assessment's §9 PG3 done-when included aligning the
    daemon refusal/lock messages noted in the
    shared-harness-runtime G1 evaluation. The `asking …`
    ordering half was fixed in PG2. The other half — the
    second-daemon lock error surfacing
    `acquire_open_lock_guard`'s "another gev process is
    updating this file" text — was omitted from this task's
    plan and done-when (an implementer scoping miss), left
    untouched by PG3, and not disclosed in the close-out.
    It is carried explicitly into the corrective plan
    (G7) below.
  - Also noted from E1: the close-out was committed before
    the final CLI identity fix (`fd946d8`) it describes;
    the evaluated tree is correct, the record order was
    not. And two wording overclaims in G4 code comments
    ("waited on indefinitely" — the 600 s global timeout
    still terminates longer generations) are listed for
    correction in G7.

## Not verified

- Remote CI for the PG3 revision — run 48995006629 for
  head fd946d8 — was queued at submission and not waited
  on (per R1).
- Windows/macOS behavior of the pump and the identity
  wiring: local verification is Linux-only; CI covers the
  other platforms.
- The editor's production exit path was verified through
  the model-drop test seam (the same drop chain `main`
  returns through), not by driving the real binary to
  quit.
