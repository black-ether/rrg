# Requests

## R1 — Jojo, 2026-12-12

> PG2 is accepted. Close and archive it through Flowork, preserving all three evaluation rounds.
>
> Proceed to PG3 according to the accepted shared-harness-runtime assessment.
>
> Focus on:
> - Unified session identity across runtime events and logs, with a distinct turn ID.
> - Explicitly observable consumer completion, execution release and session closure.
> - Responsive cancellation with a short, documented and experimentally verified execution-release bound.
> - Correct logging termination, with session_end emitted last and exactly once.
>
> Investigate the pinned HTTP transport's cancellation behavior before selecting an implementation. Do not introduce a receive timeout that inadvertently terminates legitimate slow model responses.
>
> For each completed acceptance criterion, reference its implementation location and verification evidence in the close-out. Verify these against the actual code before submission.
>
> Preserve PG1/PG2 contracts and embedded behavior. Do not begin persistent conversations, detached execution or gevh integration.
>
> Run local verification, submit remote CI without waiting, and stop at awaiting-evaluation.

## R2 — Jojo, 2026-12-13

> PG3 is not accepted. Hana's B1 and B2 findings are confirmed as architectural contract violations.
>
> Decision: gev requires genuine local transport termination before execution release. Prompt consumer cancellation alone is insufficient. Remote provider computation termination is not guaranteed and must not be claimed.
>
> Do not retain the current unbounded detached-pump mechanism.
>
> First, conduct a focused cancellation architecture investigation within the existing PG3 task.
>
> Compare:
> - Transport-level cancellation using the existing pinned ureq stack.
> - An asynchronous HTTP transport with explicit cancellation.
> - Isolated request execution if necessary.
> - Bounded abandonment only as a fallback, with its weaker guarantees clearly identified.
>
> Use controlled prototypes where source inspection is insufficient. Evaluate cancellation before send, before headers, during silent streaming, after partial output, and after DONE with a held-open connection.
>
> Measure actual socket closure, worker termination, thread and descriptor counts, memory, cancellation latency, and repeated cancellation behavior.
>
> Preserve slow legitimate responses, proxy handling, TLS, credential-origin protections, request equivalence and existing logging behavior.
>
> New dependencies may be proposed with justification. Do not change production transport until the investigation is reviewed.
>
> Also design an explicit execution-release protocol event associated with session and turn identity. Distinguish consumer completion, execution release and session closure. Do not use Busy-to-Ready admission inference as the release signal.
>
> Retain the independently verified PG3 identity work.
>
> Correct the close-out's test counts and baseline references, and account for the outstanding lock-message discrepancy.
>
> Stop after presenting the investigation, measured evidence, recommended mechanism and corrective plan. No production implementation and no PG4.
