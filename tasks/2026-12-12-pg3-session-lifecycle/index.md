---
id: pg3-session-lifecycle
status: active
base: ad768dc
revision: 1
requests: [R1]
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

- [ ] G1: Investigation record — transport cancellation behavior and identity wiring
  - [ ] S1: Establish from the pinned ureq 3.1.4 source and the gev-ai request path how cancellation propagates today, what blocks, and which mechanisms can bound execution release without a response-killing receive timeout; record the selected mechanism and rejected alternatives in notes.md.
  - [ ] S2: Map every session-id minting point and consumer (logger creation, daemon event envelope, editor attach) and the current turn numbering, as the identity group's starting facts.
- [ ] G2: Unified session identity and turn identity
  - [ ] S1: gev-ai Session owns its identity (minted at construction; the daemon host supplies the connection's id so pre-driver events and the session share one value); expose id and current turn identity.
  - [ ] S2: Logger creation takes the session's identity (shared bootstrap and editor attach), so the log directory, session_start, and every event carry the session's id; daemon events take the executing session's id and the turn identity.
  - [ ] S3: Pin identity unification with tests (daemon event session_id == log session_id; turn identity distinct and consistent across a turn's events and log records; editor attach follows the same rule).
- [ ] G3: Lifecycle observability and logging termination
  - [ ] S1: Name and pin the daemon lifecycle points — consumer completion (Finished written after the turn's terminal state is delivered), execution release (permit released after the request worker has left), session closure (connection served to its end) — with tests observing each distinctly, including after cancellation.
  - [ ] S2: Audit logging termination in all three hosts; the editor gains an explicit, exactly-once session_end at session close; tests assert session_end is last and exactly once per log.
- [ ] G4: Responsive cancellation with a verified release bound
  - [ ] S1: Implement the mechanism selected in G1 so a cancelled request's worker returns promptly even when the provider is silent mid-stream, without any new receive timeout on the response body.
  - [ ] S2: Measure the cancel-to-execution-release bound against controlled fixtures (silent provider; slow-but-legitimate stream completes) and document the bound and its mechanism in code and the task record.
- [ ] G5: Verification and close-out
  - [ ] S1: Full local verification (per-suite TMPDIR discipline), fixture harness equivalence in all modes, per-criterion evidence table in the close-out checked against the code.
  - [ ] S2: Close out at awaiting-evaluation, push, submit CI without waiting.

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
