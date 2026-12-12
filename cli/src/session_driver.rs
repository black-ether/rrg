//! The CLI's one-shot session policy, shared by both execution modes.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use gev_ai::ailog::TargetInfo;
use gev_ai::client::{AiConfig, ChatMessage};
use gev_ai::retrieval::HostDocument;
use gev_ai::session::{AnswerSink, Outcome, SendOutcome, Session};
use serde::{Deserialize, Serialize};

use crate::Store;

pub(crate) const TURN_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Serialize, Deserialize)]
pub(crate) enum LogSetting {
    Off,
    MissingDirectory,
    Directory { path: PathBuf, label: String },
}

impl LogSetting {
    pub(crate) fn resolve(enabled: bool, configured: Option<&str>) -> std::io::Result<Self> {
        if !enabled {
            return Ok(Self::Off);
        }
        let Some(path) = gev_ai::ailog::resolve_log_dir(configured) else {
            return Ok(Self::MissingDirectory);
        };
        let label = path.display().to_string();
        Ok(Self::Directory {
            path: std::path::absolute(path)?,
            label,
        })
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) enum Event {
    Diagnostic(String),
    Dispatched,
    Engine(Outcome),
    Failed(String),
    Cancelled,
    TimedOut,
    Finished,
}

/// Session ownership is independent of the event consumer and the transport.
pub(crate) struct Driver {
    session: Session,
}

impl Driver {
    pub(crate) fn new(cfg: AiConfig, store: Option<Store>, system_prompt: &str) -> Self {
        Self::with_session(Session::new(), cfg, store, system_prompt)
    }

    /// A driver whose session carries a host-supplied
    /// identity (PG3): the daemon mints the connection's
    /// id before the session exists, so the events sent
    /// before this driver was constructed and the
    /// session that now runs share one identity.
    pub(crate) fn new_with_id(
        cfg: AiConfig,
        store: Option<Store>,
        system_prompt: &str,
        session_id: String,
    ) -> Self {
        Self::with_session(Session::with_id(session_id), cfg, store, system_prompt)
    }

    fn with_session(
        mut session: Session,
        cfg: AiConfig,
        store: Option<Store>,
        system_prompt: &str,
    ) -> Self {
        session.set_config(cfg);
        session.set_system_prompt(system_prompt.to_string());
        if let Some(store) = store {
            session.attach_store(store);
        }
        Self { session }
    }

    /// The executing session's identity.
    pub(crate) fn session_id(&self) -> &str {
        self.session.id()
    }

    /// The executing session's active turn identity, or
    /// the identity its next turn will carry before one
    /// is committed.
    pub(crate) fn turn_id(&self) -> String {
        self.session
            .turn_id()
            .unwrap_or_else(|| self.session.next_turn_id())
    }

    pub(crate) fn drive(
        &mut self,
        question: &str,
        first_message: String,
        target: &TargetInfo,
        doc: &dyn HostDocument,
        logging: &LogSetting,
        mut cancelled: impl FnMut() -> bool,
        mut emit: impl FnMut(Event) -> bool,
    ) {
        if cancelled() {
            return;
        }
        if let Some(note) = crate::attach_cli_logger(&mut self.session, logging) {
            if !emit(Event::Diagnostic(note)) {
                return;
            }
        }
        let messages = vec![ChatMessage::user(first_message)];
        let mut outcome = self.session.send(question, messages.clone(), target);
        if let SendOutcome::CapWarning { est_tokens } = outcome {
            if !emit(Event::Diagnostic(format!(
                "gev: the request is estimated at {est_tokens} tokens, over the soft cap — sending"
            ))) || cancelled()
            {
                return;
            }
            outcome = self.session.send(question, messages, target);
        }
        match outcome {
            SendOutcome::Dispatched => {}
            SendOutcome::Refused(refusal) => {
                emit(Event::Failed(crate::refusal_text(refusal)));
                return;
            }
            SendOutcome::CapWarning { .. } => {
                emit(Event::Failed(
                    "the request is over the soft cap and was not sent".into(),
                ));
                return;
            }
        }
        if !emit(Event::Dispatched) {
            self.session.cancel();
            return;
        }

        let deadline = Instant::now() + TURN_TIMEOUT;
        loop {
            if cancelled() {
                self.session.cancel();
                emit(Event::Cancelled);
                return;
            }
            let mut ended = false;
            for outcome in self.session.poll(doc) {
                ended |= matches!(outcome, Outcome::TurnEnded);
                if !emit(Event::Engine(outcome)) {
                    self.session.cancel();
                    return;
                }
            }
            if ended {
                return;
            }
            if Instant::now() >= deadline {
                emit(Event::TimedOut);
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub(crate) fn wait_for_worker(&mut self) {
        self.session.wait_for_request_worker();
    }

    pub(crate) fn cancel(&mut self) {
        self.session.cancel();
    }
}

/// Only a final answer reaches stdout, even when NEED replies arrived first.
/// The disposition decisions — what accumulates, what a
/// completion commits or drops, which notices collect —
/// are gev-ai's shared `AnswerSink` (PG1); this type
/// keeps only the CLI's printing and failure tracking.
#[derive(Default)]
pub(crate) struct Output {
    sink: AnswerSink,
    failed: bool,
}

impl Output {
    pub(crate) fn apply(&mut self, event: Event) {
        match event {
            Event::Engine(outcome) => self.sink.apply(&outcome),
            Event::Diagnostic(text) => eprintln!("{text}"),
            Event::Failed(text) => {
                eprintln!("gev: {text}");
                self.failed = true;
            }
            Event::Cancelled => {
                eprintln!("gev: cancelled");
                self.failed = true;
            }
            Event::TimedOut => {
                eprintln!("gev: the provider did not answer in time");
                self.failed = true;
            }
            _ => {}
        }
    }

    pub(crate) fn finish(self) -> Result<String, i32> {
        if self.failed {
            return Err(1);
        }
        if let Some(answer) = self.sink.committed() {
            return Ok(answer.to_string());
        }
        for notice in self.sink.notices() {
            eprintln!("gev: {notice}");
        }
        if self.sink.notices().is_empty() {
            eprintln!("gev: the turn ended without an answer");
        }
        Err(1)
    }
}
