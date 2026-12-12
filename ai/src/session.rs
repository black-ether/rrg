//! The AI conversation session (A5b, A5c): the
//! engine-owned half of the ask lifecycle — the
//! resolved provider configuration snapshot, the
//! conversation history (the wire record), the
//! in-flight request and its stream accumulation,
//! the NEED loop (detection, fetch rounds, the
//! fetch-cap redispatch), the soft-cap gate, and the
//! research-logging state group. The host (today: the
//! viewer's ask panel) owns everything rendered, typed
//! or clicked, and everything host-shaped: it resolves
//! the configuration and hands it in (`set_config`),
//! creates the research logger and attaches it
//! (`attach_logger`), assembles each send's message
//! list with its own context gatherers, and — since
//! A5c — drives the conversation by calling `poll`
//! with its current document and applying the returned
//! [`Outcome`]s to its transcript.
//!
//! This is relocation, not redesign: `send`,
//! `dispatch`, `poll` and their finish/fetch halves
//! are the panel's `ai_send` / `ai_dispatch` /
//! `poll_ai_events` / `ai_finish_done` / `ai_do_fetch`
//! bodies with the state references re-homed and the
//! presentation effects returned as outcomes instead
//! of performed. A5d completes the move: `cancel`
//! (the panel's `ai_cancel` engine half — the log
//! claim built from the stream accumulators, the
//! turn's cancelled close, the request stop, the
//! history rules) and `reset` (the conversation
//! clear) are session-owned too, and the host's
//! session surface is the permanent interface below
//! plus a `#[cfg(test)]` seam. The host keeps only
//! the presentation effects of a cancel (entry
//! marking, the "cancelled" notice), driven by the
//! returned [`CancelReport`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use super::ailog::{AiLogger, RequestEnd, RequestTrace, ResponseData, TargetInfo};
use super::client::{
    parse_need, request_body_bytes, resolve_key_live, spawn_request_traced, AiConfig, AiEvent,
    AuthMethod, ChatMessage, CredentialStore, KeyResolution, Need, Usage,
};
use super::context::{est_messages_tokens, system_content};
use super::retrieval::{fetch, HostDocument};

/// The whole-request soft cap, in estimated tokens: a
/// first Enter over the cap only warns; a second sends.
pub const SOFT_CAP_TOKENS: usize = 8_000;

/// Fetch rounds allowed per user question before the
/// model is told to answer with what it has.
pub const MAX_FETCH_ROUNDS: usize = 4;

/// Why a send refused, as `SendOutcome::Refused`
/// reports it: the host renders the notice (the texts
/// are host-side, as they always were).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// No configuration resolved. The current host
    /// guards this before calling `send`, so the arm
    /// is defensive only.
    NoConfig,
    /// The config expects a key its environment
    /// variable does not provide.
    NoKey,
    /// The config's `stored` method names a
    /// credential the store does not hold (A6d).
    CredentialAbsent,
    /// The credential store could not be reached
    /// (A6d: in this stage no store exists at all,
    /// so every `stored` send refuses here — never
    /// keyless, never by another method).
    StoreUnavailable,
    /// The credential store refused access (A6d).
    StoreDenied,
    /// The user cancelled the credential store's
    /// authentication prompt (A6d).
    StoreCancelled,
    /// The credential store's data is not
    /// trustworthy (A6e-E4): the integrity class,
    /// distinct from the store being unavailable.
    StoreIntegrity,
    /// The stored credential's bound origin does
    /// not match the provider's current endpoint
    /// origin (A6e-E4, D8): the credential exists
    /// and is withheld — it is never transmitted
    /// to a re-pointed endpoint.
    OriginMismatch,
    /// The provider's endpoint is a remote HTTP
    /// origin (A6e-E4): a stored credential is
    /// released only to HTTPS (loopback HTTP
    /// excepted), never silently, never keyless.
    InsecureDestination,
    /// The active provider has no model chosen.
    NoModel,
    /// The explicitly selected provider was rejected
    /// for an invalid authentication definition (A6d
    /// follow-up): the resolved config carries a
    /// `SelectionBlock`, and no request may be
    /// transmitted — to any endpoint — until the
    /// definition is repaired or another provider is
    /// explicitly selected. Enforced here, in the
    /// engine, so every host resolving through it
    /// gets the block, not only the editor's panel.
    SelectedProviderRejected,
}

/// Map a non-key resolution outcome to the send
/// refusal it is (the A6d classes, extended by
/// E4's stored outcomes). `Key` and `NoKey` never
/// reach here — the callers match them first;
/// anything else unexpected is the plain
/// missing-key refusal, as before.
fn refusal_for(outcome: &KeyResolution) -> Refusal {
    match outcome {
        KeyResolution::CredentialAbsent => Refusal::CredentialAbsent,
        KeyResolution::StoreUnavailable => Refusal::StoreUnavailable,
        KeyResolution::StoreDenied => Refusal::StoreDenied,
        KeyResolution::StoreCancelled => Refusal::StoreCancelled,
        KeyResolution::StoreIntegrity => Refusal::StoreIntegrity,
        KeyResolution::OriginMismatch => Refusal::OriginMismatch,
        KeyResolution::InsecureDestination => Refusal::InsecureDestination,
        _ => Refusal::NoKey,
    }
}

/// The mid-turn wording for a redispatch refusal
/// (A6e-E4): a fetch-round or cap redispatch whose
/// resolution refused ends the turn as an error
/// carrying this text. (Send-time refusals are
/// worded by the host from the `Refusal` class; a
/// mid-turn refusal has only the notice channel.)
fn mid_turn_refusal_text(refusal: Refusal) -> String {
    match refusal {
        Refusal::CredentialAbsent => {
            "the stored credential is no longer in the store".to_string()
        }
        Refusal::StoreUnavailable => "the credential store became unavailable".to_string(),
        Refusal::StoreDenied => "the credential store refused access".to_string(),
        Refusal::StoreCancelled => "credential access was cancelled".to_string(),
        Refusal::StoreIntegrity => {
            "the credential store's data is not trustworthy".to_string()
        }
        Refusal::OriginMismatch => {
            "the provider's endpoint no longer matches the stored credential's bound origin"
                .to_string()
        }
        Refusal::InsecureDestination => {
            "the provider's endpoint is not HTTPS; a stored credential is never sent over plain HTTP"
                .to_string()
        }
        _ => "the provider's key could not be resolved".to_string(),
    }
}

/// How a `Session::send` ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendOutcome {
    /// The send committed: the log turn started, the
    /// user message entered history, and the first
    /// request is in flight.
    Dispatched,
    /// The first Enter over the soft cap: nothing was
    /// sent; the warning is armed (`cap_warned`) and a
    /// second send goes through.
    CapWarning {
        /// The pending messages' estimated tokens.
        est_tokens: usize,
    },
    /// The send refused before anything was recorded.
    Refused(Refusal),
}

/// What became of one completed reply, as
/// [`Outcome::AnswerCompleted`] reports it. The
/// distinction is the NEED protocol's hygiene: only
/// `Final` is a committed answer a host may present
/// as one; a NEED reply is protocol output, never
/// answer material — even the cap-triggering one,
/// which is committed to the history as the
/// assistant's request but is not the turn's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AnswerDisposition {
    /// A committed final answer: it closes the turn
    /// and stands as the reply.
    Final,
    /// No answer text arrived: nothing is committed;
    /// the host shows its empty-answer notice (the
    /// `Notice` outcome that follows).
    Empty,
    /// A NEED reply that triggered a fetch: its
    /// transcript entry is discarded (the reply was a
    /// request, not an answer) and a
    /// [`Outcome::Fetched`] follows. The reply itself
    /// stays in the history — it is the request the
    /// fetched chunk answers.
    DiscardedNeed,
    /// The cap-triggering NEED reply: the fetch rounds
    /// are spent, so the reply is retained — committed
    /// to the history and kept in the transcript — and
    /// the must-answer redispatch follows inside the
    /// same `poll`. The turn is not over.
    RetainedNeed,
}

/// One presentation effect of a `Session::poll`
/// drain, in stream order: the host applies them
/// verbatim to its transcript and makes no lifecycle
/// decision of its own — NEED detection, the fetch
/// decision, the cap and every history and logging
/// mutation have already happened inside the session.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    /// Provisional output: a chunk of the in-flight
    /// request's reasoning, appended to the thinking
    /// entry. Not history, not an answer.
    ReasoningDelta(String),
    /// Provisional output: a chunk of the in-flight
    /// request's answer text, appended to the answer
    /// entry. Becomes an answer only if the request
    /// completes with a committing disposition.
    AnswerDelta(String),
    /// The in-flight request completed. Self-contained:
    /// the usage travels with the outcome (there is no
    /// side channel), and `disposition` says what the
    /// reply was (see [`AnswerDisposition`]). The host
    /// collapses the thinking entry; for
    /// `DiscardedNeed` it removes the answer entry,
    /// for every other disposition it attaches `usage`
    /// to it.
    AnswerCompleted {
        /// The request's provider usage, when reported.
        usage: Option<Usage>,
        /// What became of the reply.
        disposition: AnswerDisposition,
    },
    /// A NEED fetch ran against the host's document:
    /// the host pushes its "fetching …" notice (the
    /// label and line count are all it needs) and
    /// sticks its transcript to the bottom. The
    /// follow-up request is already dispatched.
    Fetched {
        /// The fetched chunk's label, e.g.
        /// `lines 500–560`.
        label: String,
        /// How many source lines the chunk carries
        /// (0 = nothing found).
        line_count: usize,
    },
    /// A panel-level fact, rendered as a notice: a
    /// request error (`error — …`) or the empty-answer
    /// notice. The host collapses the thinking entry,
    /// pushes the notice and clears its in-flight
    /// entry indices — the old error arm's effects.
    Notice(String),
    /// The worker vanished without a `Done` (a
    /// panic): the host collapses the thinking entry
    /// and pushes its "request ended unexpectedly"
    /// notice. Unlike `Notice`, the host's in-flight
    /// entry indices are left as they are — the old
    /// disconnect branch's exact shape, preserved.
    Disconnected,
    /// The turn closed (its research-log `turn_end`
    /// is already written). Informational: the host
    /// has nothing to apply.
    TurnEnded,
}

/// The shared outcome-disposition reducer (PG1 of the
/// shared-harness-runtime assessment): the one place
/// that decides what a turn's streamed outcomes amount
/// to — the answer text accumulates as *pending*, a
/// `Final` completion commits it as the turn's answer,
/// every other completion drops it, and `Notice`
/// outcomes collect in order. Everything else
/// (reasoning, fetches, disconnect, turn end) changes
/// nothing here.
///
/// Hosts keep their own presentation — the editor's
/// transcript entries, the CLI's printing — and take
/// these decisions from the sink instead of re-deriving
/// them from `AnswerDisposition` on their own: the CLI
/// driver reads `committed`/`notices` at turn end, and
/// the editor takes a `Final` turn's proposal text from
/// `committed`, so both frontends agree on what the
/// answer was.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct AnswerSink {
    pending: String,
    committed: Option<String>,
    notices: Vec<String>,
}

impl AnswerSink {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one outcome, in stream order.
    pub fn apply(&mut self, outcome: &Outcome) {
        match outcome {
            Outcome::AnswerDelta(text) => self.pending.push_str(text),
            Outcome::AnswerCompleted { disposition, .. } => {
                if *disposition == AnswerDisposition::Final {
                    self.committed = Some(std::mem::take(&mut self.pending));
                } else {
                    self.pending.clear();
                }
            }
            Outcome::Notice(text) => self.notices.push(text.clone()),
            _ => {}
        }
    }

    /// The in-flight answer text, not yet committed or
    /// dropped.
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// The turn's committed answer, once a `Final`
    /// completion has landed.
    pub fn committed(&self) -> Option<&str> {
        self.committed.as_deref()
    }

    /// Every notice, in the order the outcomes arrived.
    pub fn notices(&self) -> &[String] {
        &self.notices
    }
}

/// How a poll drain ended for the request it was
/// draining (session-internal flow; the successor of
/// the panel's old `AiFlow`).
enum PollEnd {
    /// Still streaming: the receiver goes back.
    Streaming,
    /// The turn finished (answer, error, empty reply
    /// or disconnect): the log turn closes.
    Finished,
    /// A follow-up request was dispatched inside the
    /// drain (a fetch round or the cap redispatch):
    /// the turn continues on the new receiver.
    Redispatched,
}

/// What a host needs to know after a
/// [`Session::cancel`]: the session has already
/// claimed the request's log end, closed the turn,
/// stopped the request and applied the history
/// rules; what remains host-side is presentation.
pub struct CancelReport {
    /// The cancelled request had produced answer
    /// text: the partial stands (the host marks its
    /// answer entry cancelled). With no answer text,
    /// the pending question has left the history and
    /// the host shows its "cancelled" notice instead.
    /// This is the old answer-entry distinction,
    /// observed from the accumulator side: the
    /// transport never emits an empty delta, so an
    /// answer entry exists host-side exactly when
    /// this is true.
    pub answer_had_text: bool,
}

/// One AI conversation's engine-owned state. Exactly
/// one authoritative copy of each field lives here;
/// the host keeps no shadow of any of them.
pub struct Session {
    /// The session identity (PG3): minted at
    /// construction — or supplied by a host that must
    /// speak for the session before it exists (the
    /// daemon, whose refusal events precede driver
    /// construction) via `Session::with_id`. This one
    /// value is the identity in the session log (the
    /// logger is created with it) and in runtime
    /// events; hosts keep no second id for the session.
    id: String,
    /// Turns committed in this session, logged or not:
    /// the sequence the turn identity numbers. The log
    /// turn uses the same number when a logger is
    /// attached, so a turn's identity is one value
    /// across its runtime events and its log records.
    turn_seq: u64,
    /// The committed turn currently in flight, if any:
    /// what `turn_id` reports, independent of logging.
    active_turn: Option<u64>,
    /// The resolved provider configuration snapshot,
    /// handed in by the host at open / provider switch
    /// (the panel's `ai_apply_provider` moments).
    config: Option<AiConfig>,
    /// The API history (user/assistant messages; the
    /// system message is rebuilt per send). The first
    /// user message carries the context block.
    history: Vec<ChatMessage>,
    /// The in-flight request's event receiver and
    /// cancel flag, while one runs.
    rx: Option<Receiver<AiEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// The in-flight request's accumulated reasoning
    /// and answer text (A5c): while a request runs,
    /// its stream text lives here — the finish logic
    /// and the NEED check read the accumulators, never
    /// the host's rendered transcript. Both reset at
    /// every dispatch, so no reasoning, answer text or
    /// (with the per-request usage arriving separately
    /// on `Done`) usage fact from one request can leak
    /// into the next, across fetch rounds and the cap
    /// redispatch alike.
    cur_reasoning: String,
    cur_answer: String,
    /// NEED fetch rounds spent on the current question.
    fetch_rounds: usize,
    /// The model has used its fetches and been told to
    /// answer with what it has: the next completed reply
    /// is final even if it contains a NEED line.
    must_answer: bool,
    /// The current input already drew the over-cap
    /// warning; a second send goes through. Any input
    /// edit clears it (the host calls
    /// `note_input_edited`).
    cap_warned: bool,
    /// The installed credential store (A6e-E4):
    /// the backend the persisted storage policy
    /// selects, built by the host
    /// (`gevcard::installed_store`) and attached
    /// here, so `stored` resolution goes through
    /// the engine's live path (`resolve_key_live`)
    /// identically for every host. `None` — the
    /// default — is the pre-E4 world: `stored`
    /// resolves `StoreUnavailable`.
    store: Option<Arc<dyn CredentialStore>>,
    /// Research logging (opt-in; see `super::ailog`):
    /// the session logger, created by the host at the
    /// first panel open that finds a log directory
    /// configured, and attached here. `None` — the
    /// default — changes nothing at all.
    log: Option<Arc<AiLogger>>,
    /// A host-supplied system prompt replacing the
    /// engine's document-protocol core
    /// (`context::system_content`) on the wire
    /// (A8b follow-up): a host that does not speak
    /// the viewer's NEED protocol — the lightweight
    /// CLI, whose prompt is its own and empty for
    /// now — sets this; `None` — the default, and
    /// the editor's permanent state — dispatches
    /// build the system message from the config
    /// exactly as before, byte-identically.
    system_prompt: Option<String>,
    /// The active turn's log id, while a turn runs,
    /// and the per-turn id sequence.
    log_turn: Option<u64>,
    log_turn_seq: u64,
    /// Request / retrieval counters within the
    /// active turn.
    log_req_seq: u64,
    log_ret_seq: u64,
    /// The in-flight request's dispatch instant, and
    /// when its first streamed event reached the
    /// host — the timings a cancellation claim reports
    /// (the worker's own are exact; a cancellation
    /// usually pre-empts them).
    log_req_started: Option<Instant>,
    log_first_event: Option<Instant>,
    /// The active turn saw a request error / hit the
    /// fetch cap: `turn_end` outcome inputs.
    log_turn_error: bool,
    log_turn_cap: bool,
}

impl Default for Session {
    fn default() -> Session {
        Session::new()
    }
}

impl Session {
    pub fn new() -> Session {
        Session::with_id(crate::ailog::new_session_id())
    }

    /// A session with a host-supplied identity: the
    /// daemon mints the connection's id before the
    /// executing session exists (its refusal events
    /// precede driver construction) and hands it here,
    /// so the events already sent and the session that
    /// runs share one identity.
    pub fn with_id(id: String) -> Session {
        Session {
            id,
            turn_seq: 0,
            active_turn: None,
            config: None,
            history: Vec::new(),
            rx: None,
            cancel: None,
            worker: None,
            cur_reasoning: String::new(),
            cur_answer: String::new(),
            fetch_rounds: 0,
            must_answer: false,
            cap_warned: false,
            store: None,
            log: None,
            system_prompt: None,
            log_turn: None,
            log_turn_seq: 0,
            log_req_seq: 0,
            log_ret_seq: 0,
            log_req_started: None,
            log_first_event: None,
            log_turn_error: false,
            log_turn_cap: false,
        }
    }

    /// The session identity: the value the session log
    /// and the runtime events carry for this session.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The active turn's identity — session id and turn
    /// sequence as one value (`<session>/<n>`) — while
    /// a turn is committed; `None` between turns.
    pub fn turn_id(&self) -> Option<String> {
        self.active_turn.map(|n| format!("{}/{n}", self.id))
    }

    /// The identity the next committed turn will carry:
    /// for a host speaking immediately before dispatch
    /// (the daemon's per-connection events).
    pub fn next_turn_id(&self) -> String {
        format!("{}/{}", self.id, self.turn_seq + 1)
    }

    /// Hand in the host's resolved configuration
    /// snapshot. Taken at exactly the moments the
    /// panel assigned its config field: panel open and
    /// every provider / model switch.
    pub fn set_config(&mut self, cfg: AiConfig) {
        self.config = Some(cfg);
    }

    /// The resolved configuration snapshot, when one
    /// has been handed in.
    pub fn config(&self) -> Option<&AiConfig> {
        self.config.as_ref()
    }

    /// Attach the host-created research logger (the
    /// host resolves the directory, gathers the
    /// secrets for scrubbing, and records
    /// `session_start` before handing it over; every
    /// later log call is made from in here or by the
    /// request worker).
    pub fn attach_logger(&mut self, log: Arc<AiLogger>) {
        self.log = Some(log);
    }

    /// Substitute the host's own system content for
    /// the engine's document-protocol core on every
    /// dispatch (see the `system_prompt` field). The
    /// content is used verbatim — an empty string is
    /// a legitimate prompt (the CLI's, for now).
    /// Hosts that never call this — the editor,
    /// permanently — dispatch with
    /// `context::system_content` exactly as before;
    /// that builder itself is untouched.
    pub fn set_system_prompt(&mut self, content: String) {
        self.system_prompt = Some(content);
    }

    /// Attach the installed credential store
    /// (A6e-E4): the backend the persisted storage
    /// policy selects, built by the host through
    /// `gevcard::installed_store`. From here,
    /// `stored` providers resolve live through it
    /// (see `resolve_request_key`).
    pub fn attach_store(&mut self, store: Arc<dyn CredentialStore>) {
        self.store = Some(store);
    }

    /// The installed credential store, when one is
    /// attached. The host reads it for its own
    /// engine-path resolutions (the model-list
    /// fetch resolves a bare provider through the
    /// same store).
    pub fn credential_store(&self) -> Option<&Arc<dyn CredentialStore>> {
        self.store.as_ref()
    }

    /// Resolve the config's key for one request —
    /// the session's one resolution entry (A6e-E4):
    /// through the installed store when one is
    /// attached (the live path: envelope read,
    /// origin binding, the HTTPS rule), the
    /// store-less A6d outcome otherwise. Called
    /// exactly once per request — by `send` for
    /// the first request of a turn, by `dispatch`
    /// for each NEED/cap redispatch — and the
    /// value it returns is the value dispatched
    /// and the value registered with the logger's
    /// redaction set.
    fn resolve_request_key(&self, cfg: &AiConfig) -> KeyResolution {
        resolve_key_live(cfg, self.store.as_deref())
    }

    /// The attached research logger, when logging is
    /// on. The host reads it for the logger's session
    /// directory (its open announcement) and its
    /// existence check.
    pub fn logger(&self) -> Option<&Arc<AiLogger>> {
        self.log.as_ref()
    }

    /// A request is streaming in.
    pub fn streaming(&self) -> bool {
        self.rx.is_some()
    }

    /// The conversation history (the wire record),
    /// read-only: the host's message assembly and
    /// preview build on it; only session methods
    /// mutate it.
    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    /// No turn has been recorded yet.
    pub fn history_is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// The over-cap warning is armed for the current
    /// input (the host's preview line reads it).
    pub fn cap_warned(&self) -> bool {
        self.cap_warned
    }

    /// The host edited the follow-up input: the
    /// over-cap warning no longer applies to it.
    pub fn note_input_edited(&mut self) {
        self.cap_warned = false;
    }

    /// Send a question. `messages` is the host's
    /// assembled pending list (system + history + the
    /// new user message — the context block on the
    /// first turn, the bare question afterwards); its
    /// last message is what enters history. `target`
    /// is the ask target as the research log records
    /// it. Performs, in the panel's original order:
    /// refusal checks → soft-cap gate → log turn start
    /// → history push → loop-counter reset → dispatch.
    pub fn send(
        &mut self,
        question: &str,
        messages: Vec<ChatMessage>,
        target: &TargetInfo,
    ) -> SendOutcome {
        let Some(cfg) = self.config.clone() else {
            return SendOutcome::Refused(Refusal::NoConfig);
        };
        // The selection block is checked before
        // everything else: a blocked config has no
        // endpoint, no key and no model by
        // construction, and none of those absences is
        // the story — the story is that the send is
        // refused, full stop, so the user's request
        // can never reach a substitute endpoint.
        if cfg.selection_block.is_some() {
            return SendOutcome::Refused(Refusal::SelectedProviderRejected);
        }
        // The panel opens even when the active provider
        // is unusable; sending is where that refuses.
        // The refusal names the resolution class
        // (A6d, extended by E4): a missing env
        // credential is not a store failure, and a
        // stored provider whose store cannot produce
        // its credential refuses as the store outcome
        // it is — never as a keyless send. This is
        // the first request's one resolution
        // (A6e-E4): the value resolved here is the
        // value the dispatch below sends, and it is
        // registered with the logger's redaction set
        // now, before the turn's first record.
        let mut dispatch_key: Option<String> = None;
        if cfg.wants_key() {
            match self.resolve_request_key(&cfg) {
                KeyResolution::Key(value) => {
                    if let Some(log) = &self.log {
                        log.add_secret(Some(&value));
                    }
                    dispatch_key = Some(value);
                }
                outcome => return SendOutcome::Refused(refusal_for(&outcome)),
            }
        }
        if cfg.model.trim().is_empty() {
            return SendOutcome::Refused(Refusal::NoModel);
        }
        let est = est_messages_tokens(&messages);
        if est > SOFT_CAP_TOKENS && !self.cap_warned {
            self.cap_warned = true;
            return SendOutcome::CapWarning { est_tokens: est };
        }
        self.cap_warned = false;
        // The send is committed: the turn starts here,
        // before the first request goes out. The turn
        // sequence advances whether or not a logger is
        // attached — the turn identity exists in both
        // worlds, and the log turn takes the same
        // number when one is.
        self.turn_seq += 1;
        self.active_turn = Some(self.turn_seq);
        if let Some(log) = &self.log {
            self.log_turn_seq = self.turn_seq;
            let tid = self.log_turn_seq;
            self.log_turn = Some(tid);
            self.log_req_seq = 0;
            self.log_ret_seq = 0;
            self.log_turn_error = false;
            self.log_turn_cap = false;
            log.turn_start(tid, question, target);
        }
        if let Some(last) = messages.into_iter().last() {
            self.history.push(last);
        }
        self.fetch_rounds = 0;
        self.must_answer = false;
        self.dispatch_with(dispatch_key);
        SendOutcome::Dispatched
    }

    /// Redispatch within a turn (a NEED fetch round
    /// or the cap's must-answer retry): resolves the
    /// request's key once, exactly as `send` does for
    /// the first request, registers it with the
    /// logger, and dispatches with that value. A
    /// stored provider whose resolution refuses
    /// returns the refusal — the caller ends the
    /// turn with it — rather than sending keyless;
    /// for `env`/`none` the pre-E4 behavior is
    /// unchanged (a resolution miss dispatches
    /// without a key). Session-internal since A5c:
    /// `send` and `poll`'s fetch/cap redispatches
    /// are the only callers of the dispatch pair.
    fn dispatch(&mut self) -> Result<(), Refusal> {
        let Some(cfg) = self.config.clone() else {
            return Ok(());
        };
        let key = match self.resolve_request_key(&cfg) {
            KeyResolution::Key(value) => {
                if let Some(log) = &self.log {
                    log.add_secret(Some(&value));
                }
                Some(value)
            }
            KeyResolution::NoKey => None,
            outcome if cfg.auth == AuthMethod::Stored => {
                return Err(refusal_for(&outcome));
            }
            _ => None,
        };
        self.dispatch_with(key);
        Ok(())
    }

    /// Dispatch the request for the current history
    /// on a worker thread (see `super::client::
    /// spawn_request_traced`), with the key the
    /// caller resolved for this request (A6e-E4:
    /// resolution happens exactly once per request,
    /// in `send` or `dispatch` — never again in
    /// here).
    fn dispatch_with(&mut self, key: Option<String>) {
        let Some(cfg) = self.config.clone() else {
            return;
        };
        let system = match &self.system_prompt {
            Some(content) => content.clone(),
            None => system_content(&cfg),
        };
        let mut messages = vec![ChatMessage::system(system)];
        messages.extend(self.history.iter().cloned());
        // The body is built once, here: the research
        // logger records these exact bytes and the
        // worker sends them verbatim, so the record
        // and the wire cannot drift apart.
        let body = request_body_bytes(&cfg, &messages);
        let trace = match (self.log.clone(), self.log_turn) {
            (Some(log), Some(tid)) => {
                self.log_req_seq += 1;
                let rid = self.log_req_seq;
                log.add_secret(key.as_deref());
                log.request_start(tid, rid, &body, &cfg.provider_name, &cfg.model, &cfg.base_url);
                Some(RequestTrace {
                    logger: log,
                    turn_id: tid,
                    request_id: rid,
                })
            }
            _ => None,
        };
        self.log_req_started = Some(Instant::now());
        self.log_first_event = None;
        // A new request starts with clean accumulation:
        // nothing of the previous request's reasoning
        // or answer text carries over its boundary.
        self.cur_reasoning.clear();
        self.cur_answer.clear();
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.worker = Some(spawn_request_traced(cfg, key, body, tx, cancel.clone(), trace));
        self.rx = Some(rx);
        self.cancel = Some(cancel);
    }

    /// Reset the conversation: drop its engine-owned
    /// contents — history, any in-flight request, the
    /// loop counters and the cap warning — without a
    /// word. An open log turn closes as cancelled; the
    /// in-flight request's own end is claimed by its
    /// worker when it notices the cancellation (or
    /// lands late against the finalized turn — the
    /// logger's `turn_amend` path, unchanged). The
    /// host calls this from its conversation clear
    /// path and from its reload reset, and drops its
    /// own display state alongside. The configuration
    /// snapshot, the logger and the log id sequences
    /// survive: they belong to the gev session, not
    /// the conversation (and turn ids must never be
    /// reused while the logger remembers them).
    pub fn reset(&mut self) {
        self.close_turn_cancelled();
        if let Some(c) = &self.cancel {
            c.store(true, Ordering::Relaxed);
        }
        self.rx = None;
        self.cancel = None;
        self.history.clear();
        self.cur_reasoning.clear();
        self.cur_answer.clear();
        self.fetch_rounds = 0;
        self.must_answer = false;
        self.cap_warned = false;
    }

    /// Close the active log turn as `cancelled`, when
    /// one is open (used by `cancel` and `reset`).
    /// Session-internal since A5d.
    fn close_turn_cancelled(&mut self) {
        self.active_turn = None;
        if let (Some(log), Some(tid)) = (self.log.clone(), self.log_turn.take()) {
            log.turn_end(tid, "cancelled");
        }
    }

    /// Cancel the in-flight request: the panel's old
    /// `ai_cancel` engine half, in its original order.
    /// The research log's `request_end` is claimed
    /// from here, with the partial response taken from
    /// the stream accumulators (the worker, still
    /// blocked on the stream, would otherwise claim it
    /// later and less completely; the logger's claim
    /// set makes this exactly-once either way), and
    /// the turn closes as cancelled. The request is
    /// then stopped — its flag set, its receiver
    /// dropped, so nothing it sends afterwards can
    /// reach a later request or conversation — and
    /// the history rules apply: a partial answer is
    /// kept as the assistant's message; with no answer
    /// text, the pending user message leaves history
    /// instead, so the wire record stays well-formed.
    /// The request's accumulation is consumed by the
    /// claim and the history push, and cleared.
    pub fn cancel(&mut self) -> CancelReport {
        if let (Some(log), Some(tid)) = (self.log.clone(), self.log_turn) {
            let duration_ms = self
                .log_req_started
                .map(|t| t.elapsed().as_millis() as u64)
                .unwrap_or(0);
            let ttft_ms = self
                .log_req_started
                .zip(self.log_first_event)
                .map(|(a, b)| b.duration_since(a).as_millis() as u64);
            log.request_end(RequestEnd {
                turn_id: tid,
                request_id: self.log_req_seq,
                outcome: "cancelled",
                status: None,
                duration_ms,
                time_to_first_token_ms: ttft_ms,
                usage: None,
                error: None,
                response: Some(ResponseData {
                    content: self.cur_answer.clone(),
                    reasoning: self.cur_reasoning.clone(),
                    need_line: None,
                    partial: true,
                }),
            });
        }
        self.close_turn_cancelled();
        if let Some(c) = &self.cancel {
            c.store(true, Ordering::Relaxed);
        }
        self.rx = None;
        self.cancel = None;
        let answer_had_text = !self.cur_answer.is_empty();
        if answer_had_text {
            let text = std::mem::take(&mut self.cur_answer);
            self.history.push(ChatMessage::assistant(text));
        } else if matches!(self.history.last(), Some(m) if m.role == "user") {
            self.history.pop();
        }
        self.cur_reasoning.clear();
        CancelReport { answer_had_text }
    }

    /// Wait for the most recent request worker after a turn ends or is
    /// cancelled. A resident one-shot host can hold its execution slot
    /// until the HTTP worker and any late log writes have finished.
    pub fn wait_for_request_worker(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }

    // ---- The drain (A5c) ------------------------------
    // `poll` and its finish/fetch halves are the
    // panel's old `poll_ai_events` / `ai_on_event` /
    // `ai_finish_done` / `ai_do_fetch` with the state
    // references re-homed: every decision is made
    // here, and only presentation effects cross back
    // to the host, as `Outcome`s.

    /// Drain the in-flight request once (non-blocking):
    /// consume every event the worker has delivered so
    /// far, run the finish logic on a completion —
    /// including a NEED fetch against `doc` and the
    /// cap-exhaustion redispatch, both performed inside
    /// this call — and return the presentation outcomes
    /// in the order they occurred. One call resolves at
    /// most one request: a redispatched follow-up's
    /// events are drained by the next call, exactly as
    /// the host's old drain returned after dispatching.
    /// With no request in flight this returns empty.
    /// The host drives the cadence (it calls `poll`
    /// from its event loop); the session has no loop,
    /// timer or thread of its own.
    pub fn poll(&mut self, doc: &dyn HostDocument) -> Vec<Outcome> {
        let mut outcomes = Vec::new();
        let Some(rx) = self.rx.take() else {
            return outcomes;
        };
        let mut end = PollEnd::Streaming;
        loop {
            match rx.try_recv() {
                Ok(AiEvent::Reasoning(s)) => {
                    self.note_first_event();
                    self.cur_reasoning.push_str(&s);
                    outcomes.push(Outcome::ReasoningDelta(s));
                }
                Ok(AiEvent::Token(s)) => {
                    self.note_first_event();
                    self.cur_answer.push_str(&s);
                    outcomes.push(Outcome::AnswerDelta(s));
                }
                Ok(AiEvent::Error(msg)) => {
                    self.log_turn_error = true;
                    outcomes.push(Outcome::Notice(format!("error — {msg}")));
                    end = PollEnd::Finished;
                    break;
                }
                Ok(AiEvent::Done { usage }) => {
                    end = self.finish_done(usage, doc, &mut outcomes);
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    // The worker vanished without a Done
                    // (a panic): surface it, never hang.
                    self.log_turn_error = true;
                    outcomes.push(Outcome::Disconnected);
                    end = PollEnd::Finished;
                    break;
                }
            }
        }
        match end {
            PollEnd::Streaming => self.rx = Some(rx),
            PollEnd::Finished => {
                self.cancel = None;
                self.finish_turn_log();
                outcomes.push(Outcome::TurnEnded);
            }
            // A follow-up request was dispatched during
            // the drain; its receiver is already in
            // place and the taken one is spent.
            PollEnd::Redispatched => {}
        }
        outcomes
    }

    /// Note the in-flight request's first streamed
    /// event (the cancellation claim's TTFT input).
    fn note_first_event(&mut self) {
        if self.log_first_event.is_none() {
            self.log_first_event = Some(Instant::now());
        }
    }

    /// Close out the active log turn (a request flow
    /// reached its end): the outcome is the turn's
    /// error when one was seen, else `cap_stopped`
    /// when the fetch cap forced the final answer,
    /// else `answered`.
    fn finish_turn_log(&mut self) {
        self.active_turn = None;
        let (Some(log), Some(tid)) = (self.log.clone(), self.log_turn.take()) else {
            return;
        };
        let outcome = if self.log_turn_error {
            "error"
        } else if self.log_turn_cap {
            "cap_stopped"
        } else {
            "answered"
        };
        self.log_turn_error = false;
        self.log_turn_cap = false;
        log.turn_end(tid, outcome);
    }

    /// A completed reply: record it in history and run
    /// the NEED check — a reply containing a NEED line
    /// is a fetch request, not a final answer (unless
    /// the model has been told to answer with what it
    /// has). The reply's text is the answer accumulator
    /// (taken, so the next request starts clean); the
    /// usage travels with the completion outcome.
    fn finish_done(
        &mut self,
        usage: Option<Usage>,
        doc: &dyn HostDocument,
        outcomes: &mut Vec<Outcome>,
    ) -> PollEnd {
        let text = std::mem::take(&mut self.cur_answer);
        self.cur_reasoning.clear();
        if text.is_empty() {
            outcomes.push(Outcome::AnswerCompleted {
                usage,
                disposition: AnswerDisposition::Empty,
            });
            outcomes.push(Outcome::Notice(
                "the model returned an empty answer".to_string(),
            ));
            return PollEnd::Finished;
        }
        self.history.push(ChatMessage::assistant(text.clone()));
        if !self.must_answer {
            if let Some(need) = parse_need(&text) {
                if self.fetch_rounds < MAX_FETCH_ROUNDS {
                    // The reply was a request, not an
                    // answer: its entry is discarded and
                    // the fetch runs (see `do_fetch`).
                    let raw = text
                        .lines()
                        .find(|l| l.trim_start().starts_with("NEED:"))
                        .map(|l| l.trim().to_string());
                    outcomes.push(Outcome::AnswerCompleted {
                        usage,
                        disposition: AnswerDisposition::DiscardedNeed,
                    });
                    return self.do_fetch(need, raw, doc, outcomes);
                }
                self.must_answer = true;
                self.log_turn_cap = true;
                self.history.push(ChatMessage::user(
                    "You have used all your fetches for this question. \
                     Answer with what you have, and say what you could not verify."
                        .to_string(),
                ));
                outcomes.push(Outcome::AnswerCompleted {
                    usage,
                    disposition: AnswerDisposition::RetainedNeed,
                });
                return match self.dispatch() {
                    Ok(()) => PollEnd::Redispatched,
                    Err(r) => {
                        self.log_turn_error = true;
                        outcomes.push(Outcome::Notice(format!(
                            "error — {}",
                            mid_turn_refusal_text(r)
                        )));
                        PollEnd::Finished
                    }
                };
            }
        }
        self.must_answer = false;
        outcomes.push(Outcome::AnswerCompleted {
            usage,
            disposition: AnswerDisposition::Final,
        });
        PollEnd::Finished
    }

    /// Run one NEED fetch against the host's document
    /// and dispatch the follow-up request with the
    /// chunk in history.
    fn do_fetch(
        &mut self,
        need: Need,
        raw_line: Option<String>,
        doc: &dyn HostDocument,
        outcomes: &mut Vec<Outcome>,
    ) -> PollEnd {
        self.fetch_rounds += 1;
        let fetch_started = Instant::now();
        let fetched = fetch(doc, &need);
        // The retrieval is a research-log event: the
        // request that triggered it is the request
        // just finished (the current per-turn count).
        // Counted only when a logger and an open turn
        // exist — otherwise nothing is recorded, as
        // before.
        if let (Some(log), Some(tid)) = (self.log.clone(), self.log_turn) {
            self.log_ret_seq += 1;
            let (kind, argument) = match &need {
                Need::Lines(a, b) => ("lines", format!("{a}-{b}")),
                Need::Section(p) => ("section", p.clone()),
                Need::Find(t) => ("find", t.clone()),
            };
            log.retrieval(
                tid,
                self.log_ret_seq,
                self.log_req_seq,
                kind,
                &argument,
                raw_line.as_deref(),
                &fetched.content,
                fetched.line_count,
                fetch_started.elapsed().as_millis() as u64,
            );
        }
        outcomes.push(Outcome::Fetched {
            label: fetched.label,
            line_count: fetched.line_count,
        });
        self.history.push(ChatMessage::user(fetched.content));
        match self.dispatch() {
            Ok(()) => PollEnd::Redispatched,
            Err(r) => {
                self.log_turn_error = true;
                outcomes.push(Outcome::Notice(format!(
                    "error — {}",
                    mid_turn_refusal_text(r)
                )));
                PollEnd::Finished
            }
        }
    }

    // ---- Test seam ----------------------------------
    // Not part of the host interface: the suite
    // stages mid-conversation states (a bare channel
    // for a streaming or vanished worker, a seeded
    // history) that the production paths reach only
    // through a live dispatch.

    /// Install an in-flight request's channel pair
    /// without dispatching (test seam: the suite
    /// simulates a streaming or vanished worker with a
    /// bare channel). Since A7c the seam also compiles
    /// under gev-ai's `test-support` feature — the
    /// gevcard pattern — because gev's panel suite,
    /// now across the crate boundary, stages its
    /// disconnect pins through it; a release build
    /// (neither cfg) never sees it.
    #[cfg(any(test, feature = "test-support"))]
    pub fn install_request(&mut self, rx: Receiver<AiEvent>, cancel: Arc<AtomicBool>) {
        self.rx = Some(rx);
        self.cancel = Some(cancel);
    }

    /// Seed the history with one message without a
    /// send (test seam: the drain-level disconnect
    /// pin stages the conversation a bare channel
    /// then acts on). Compiled under the same
    /// `test-support` gate as `install_request` (A7c).
    #[cfg(any(test, feature = "test-support"))]
    pub fn seed_history(&mut self, message: ChatMessage) {
        self.history.push(message);
    }
}

#[cfg(test)]
mod sink_tests {
    use super::{AnswerDisposition, AnswerSink, Outcome};

    fn completed(disposition: AnswerDisposition) -> Outcome {
        Outcome::AnswerCompleted {
            usage: None,
            disposition,
        }
    }

    #[test]
    fn final_completion_commits_the_accumulated_text() {
        let mut sink = AnswerSink::new();
        sink.apply(&Outcome::AnswerDelta("par".to_string()));
        sink.apply(&Outcome::ReasoningDelta("ignored".to_string()));
        sink.apply(&Outcome::AnswerDelta("tial".to_string()));
        assert_eq!(sink.pending(), "partial");
        assert_eq!(sink.committed(), None);
        sink.apply(&completed(AnswerDisposition::Final));
        assert_eq!(sink.committed(), Some("partial"));
        assert_eq!(sink.pending(), "");
    }

    #[test]
    fn non_final_completions_drop_the_pending_text() {
        for disposition in [
            AnswerDisposition::Empty,
            AnswerDisposition::DiscardedNeed,
            AnswerDisposition::RetainedNeed,
        ] {
            let mut sink = AnswerSink::new();
            sink.apply(&Outcome::AnswerDelta("need: lines 1-2".to_string()));
            sink.apply(&completed(disposition));
            assert_eq!(sink.committed(), None, "{disposition:?} commits nothing");
            assert_eq!(sink.pending(), "", "{disposition:?} clears the buffer");
            // The turn continues (a fetch or the cap
            // redispatch): fresh deltas accumulate and a
            // later Final commits only those.
            sink.apply(&Outcome::AnswerDelta("answer".to_string()));
            sink.apply(&completed(AnswerDisposition::Final));
            assert_eq!(sink.committed(), Some("answer"));
        }
    }

    #[test]
    fn notices_collect_in_order_and_other_outcomes_change_nothing() {
        let mut sink = AnswerSink::new();
        sink.apply(&Outcome::Notice("first".to_string()));
        sink.apply(&Outcome::Fetched {
            label: "lines 1–2".to_string(),
            line_count: 2,
        });
        sink.apply(&Outcome::Disconnected);
        sink.apply(&Outcome::Notice("second".to_string()));
        sink.apply(&Outcome::TurnEnded);
        assert_eq!(sink.notices(), ["first", "second"]);
        assert_eq!(sink.committed(), None);
        assert_eq!(sink.pending(), "");
    }
}
