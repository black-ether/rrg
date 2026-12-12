//! Local transport for the experimental one-shot CLI backend.
//!
//! The daemon is the executing runtime and the sole configuration
//! authority for daemon-mode asks (PG2): the client sends selection
//! names, the question, and the document acquisition outputs, and the
//! daemon resolves the current configuration at dispatch, assembles
//! the first message under its resolved context policy, and executes.
//! Network configuration likewise belongs to the executing runtime:
//! the daemon's own process environment drives its HTTP transport's
//! proxy handling, and no proxy state is compared across the IPC
//! boundary. Changing proxy variables in a frontend shell therefore
//! does not affect an already-running daemon — restart it to pick up
//! new network settings.

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[path = "daemon/unix.rs"]
mod local;
#[cfg(windows)]
#[path = "daemon/windows.rs"]
mod local;

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use gev_ai::ailog::{new_session_id, sha256_hex, TargetInfo};
use gev_ai::client::{AiConfig, AiProviders, AuthMethod};
use gev_ai::retrieval::{HostDocument, SectionEntry};
use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::session_driver::{Driver, Event, LogSetting, Output, TURN_TIMEOUT};
use crate::{Selection, Turn};

/// Protocol version 2 (PG2 + G3/E1): version 1 requests carried
/// client-resolved fields (expected_config, expected_proxy,
/// initial_message); version 2 carries selection names, the host
/// system prompt, and acquisition outputs instead. The bump matters
/// because a daemon outlives the binary that started it — stale
/// client/daemon combinations meet at the admission check and at
/// the request version pre-check, and refuse cleanly in both
/// directions instead of silently misinterpreting each other.
/// Protocol version: 2 was PG2's daemon-authority
/// schema; 3 adds the turn identity to the daemon's
/// event envelope (PG3) — a version-2 client could not
/// deserialize the new envelope, so the bump keeps
/// stale combinations refusing cleanly at admission and
/// at the request-frame check, per the G3 rule that a
/// schema change bumps the version.
const VERSION: u16 = 3;
const MAX_FRAME: usize = 64 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const BUSY: &str = "the AI daemon is busy with another session";
pub(crate) const KEYLESS_ONLY: &str = "the AI daemon supports only providers with auth = \"none\"";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Embedded,
    Daemon,
}

#[derive(Serialize, Deserialize)]
enum Admission {
    Ready { version: u16 },
    Busy,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    version: u16,
    selection: Selection,
    system_prompt: String,
    question: String,
    ranges: Vec<(usize, usize)>,
    breadcrumb: String,
    document: Document,
    assembly: Option<Assembly>,
    logging: LogSetting,
}

/// The document acquisition outputs the executing runtime needs to
/// assemble the first message under its own resolved context policy:
/// the document's identity fields and the two rendered texts the
/// client derived from its snapshot (folded view and outline). The
/// policy choice itself — which builder, which combination — happens
/// in the daemon; no pre-assembled message crosses IPC.
#[derive(Serialize, Deserialize)]
struct Assembly {
    name: String,
    lang: String,
    header: String,
    view_text: String,
    outline_text: String,
}

#[derive(Default, Serialize, Deserialize)]
struct Document {
    lines: Vec<String>,
    sections: Vec<SectionEntry>,
}

impl HostDocument for Document {
    fn source_lines(&self) -> &[String] {
        &self.lines
    }

    fn section_entries(&self) -> Vec<SectionEntry> {
        self.sections.clone()
    }

    fn find_match_lines(&self, term: &str) -> Vec<usize> {
        crate::find_snapshot_lines(&self.lines, term)
    }
}

#[derive(Serialize, Deserialize)]
struct SessionEvent {
    session_id: String,
    turn_id: String,
    sequence: u64,
    event: Event,
}

/// The executing session supplies the event identities,
/// independently of IPC framing: the sequence is created
/// with the connection's session id and the pending
/// turn's identity, and the driver — whose session
/// adopted the same id — confirms the turn identity
/// once it exists. Every event on the connection
/// carries the one session identity and the turn
/// identity of the turn it belongs to (PG3).
struct EventSequence {
    session_id: String,
    turn_id: String,
    next: u64,
}

impl EventSequence {
    fn new(session_id: String) -> Self {
        Self {
            turn_id: format!("{session_id}/1"),
            session_id,
            next: 1,
        }
    }

    fn write(&mut self, stream: &mut impl Write, event: Event) -> io::Result<()> {
        write_frame(
            stream,
            &SessionEvent {
                session_id: self.session_id.clone(),
                turn_id: self.turn_id.clone(),
                sequence: self.next,
                event,
            },
        )?;
        self.next += 1;
        Ok(())
    }
}

fn write_frame(stream: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    let bytes = serde_json::to_vec(value)?;
    if bytes.len() > MAX_FRAME {
        return Err(invalid("AI daemon message exceeds the 64 MiB frame limit"));
    }
    stream.write_all(&(bytes.len() as u32).to_be_bytes())?;
    stream.write_all(&bytes)
}

fn read_frame<T: DeserializeOwned>(stream: &mut impl Read) -> io::Result<T> {
    let bytes = read_frame_bytes(stream)?;
    serde_json::from_slice(&bytes).map_err(io::Error::from)
}

fn read_frame_bytes(stream: &mut impl Read) -> io::Result<Vec<u8>> {
    let mut header = [0; 4];
    stream.read_exact(&mut header)?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME {
        return Err(invalid("invalid AI daemon frame length"));
    }
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

pub(crate) fn report_error(error: io::Error) -> i32 {
    eprintln!("gev: AI daemon: {error}");
    1
}

fn config_root(path: &Path) -> io::Result<PathBuf> {
    path.parent()
        .ok_or_else(|| invalid("no AI configuration root"))?
        .canonicalize()
}

fn endpoint_key(root: &Path) -> String {
    sha256_hex(root.as_os_str().as_encoded_bytes())[..24].to_string()
}

pub(crate) fn ask(
    turn: &Turn,
    selection: &Selection,
    system_prompt: &str,
    ai_path: &Path,
    log: bool,
    log_dir: Option<&str>,
) -> Result<String, i32> {
    ask_over_ipc(turn, selection, system_prompt, ai_path, log, log_dir).map_err(report_error)?
}

fn ask_over_ipc(
    turn: &Turn,
    selection: &Selection,
    system_prompt: &str,
    ai_path: &Path,
    log: bool,
    log_dir: Option<&str>,
) -> io::Result<Result<String, i32>> {
    let mut stream = local::connect(&endpoint_key(&config_root(ai_path)?)).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "could not connect ({error}). Start `gev --serve-ai` under the same config root"
            ),
        )
    })?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    match read_frame(&mut stream)? {
        Admission::Ready { version: VERSION } => {}
        Admission::Ready { .. } => return Err(invalid("incompatible AI daemon protocol version")),
        Admission::Busy => return Err(io::Error::new(io::ErrorKind::WouldBlock, BUSY)),
    }
    let logging = LogSetting::resolve(log, log_dir).unwrap_or_else(|error| {
        eprintln!("gev: --log: {error} — asking without logging");
        LogSetting::Off
    });
    let request = request_from_turn(turn, selection, system_prompt, logging);
    write_frame(&mut stream, &request)?;
    stream.set_read_timeout(Some(TURN_TIMEOUT + IO_TIMEOUT))?;
    let mut output = Output::default();
    let mut session_id = String::new();
    for sequence in 1.. {
        let frame: SessionEvent = match read_frame(&mut stream) {
            Ok(frame) => frame,
            Err(error) => {
                // EOF from this process also stops the server-side turn.
                return Err(io::Error::new(
                    error.kind(),
                    format!("session ended before completion ({error})"),
                ));
            }
        };
        if sequence == 1 {
            session_id.clone_from(&frame.session_id);
        }
        if frame.sequence != sequence || session_id.is_empty() || frame.session_id != session_id {
            return Err(invalid("AI daemon session event identity changed"));
        }
        if matches!(frame.event, Event::Finished) {
            return Ok(output.finish());
        }
        output.apply(frame.event);
    }
    unreachable!("event sequences are unbounded within a one-shot turn")
}

/// Build the daemon request from the client's turn: selection names,
/// the host system prompt, question, target, the document snapshot,
/// and the acquisition outputs for runtime assembly. No resolved
/// configuration, no fingerprints, and no pre-assembled message are
/// included.
fn request_from_turn(
    turn: &Turn,
    selection: &Selection,
    system_prompt: &str,
    logging: LogSetting,
) -> Request {
    Request {
        version: VERSION,
        selection: Selection {
            provider: selection.provider.clone(),
            model: selection.model.clone(),
        },
        system_prompt: system_prompt.to_string(),
        question: turn.question.clone(),
        ranges: turn.target.ranges.clone(),
        breadcrumb: turn.target.breadcrumb.clone(),
        document: turn
            .doc
            .as_ref()
            .map_or_else(Document::default, |doc| Document {
                lines: doc.lines.clone(),
                sections: doc.sections.clone(),
            }),
        assembly: turn.doc.as_ref().map(|doc| Assembly {
            name: doc.name.clone(),
            lang: doc.lang.clone(),
            header: doc.header.clone(),
            view_text: doc.view_text(),
            outline_text: crate::render_outline_text(&doc.tree),
        }),
        logging,
    }
}

pub(crate) fn serve() -> io::Result<()> {
    let path = gev_ai::paths::config_file_path_with(&crate::env_get, "ai.toml")
        .ok_or_else(|| invalid("no AI configuration root"))?;
    let root = config_root(&path)?;
    let mut listener = local::Listener::bind(&endpoint_key(&root))?;
    let root = Arc::new(root);
    let busy = Arc::new(AtomicBool::new(false));
    println!("gev: AI daemon ready");
    io::stdout().flush()?;
    loop {
        let mut stream = listener.accept()?;
        if busy.swap(true, Ordering::AcqRel) {
            stream.set_write_timeout(Some(IO_TIMEOUT))?;
            let _ = write_frame(&mut stream, &Admission::Busy);
            continue;
        }
        let permit = Permit(Arc::clone(&busy));
        let root = Arc::clone(&root);
        std::thread::spawn(move || {
            let _ = serve_client(stream, &root, permit);
        });
    }
}

struct Permit(Arc<AtomicBool>);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn resolve(root: &Path, request: &Request) -> Result<AiConfig, String> {
    if request.version != VERSION {
        return Err("incompatible AI daemon protocol version".into());
    }
    if request.document.sections.iter().any(|section| {
        section.start_line == 0
            || section.start_line > section.end_line
            || section.end_line > request.document.lines.len()
    }) {
        return Err("the AI daemon was given invalid document section ranges".into());
    }
    let ai = root.join("ai.toml");
    if !ai.is_file() {
        return Err("the daemon needs an existing keyless provider configuration".into());
    }
    let slice =
        gev_ai::aistate::load_from_path_checked(&root.join("state.toml")).map_err(|error| {
            format!("AI state could not be read reliably ({error}); nothing was sent")
        })?;
    let cfg = crate::resolve_selection(&AiProviders::load_from(&ai), &slice, &request.selection)?;
    if let Some(block) = &cfg.selection_block {
        return Err(format!(
            "the selected provider '{}' is blocked: {}",
            block.provider_name, block.reason
        ));
    }
    if cfg.auth != AuthMethod::None {
        return Err(KEYLESS_ONLY.into());
    }
    Ok(cfg)
}

/// Assemble the first user message from the request's acquisition
/// outputs under the daemon-resolved context policy — the same
/// gev-ai builders, in the same combinations, as the client's own
/// `SnapshotDoc::context_message`, so the provider request bytes are
/// identical whichever runtime executes. A document-free ask sends
/// the bare question.
fn assemble_first_message(request: &Request, cfg: &AiConfig) -> String {
    use gev_ai::client::ContextPolicy;
    let Some(assembly) = &request.assembly else {
        return request.question.clone();
    };
    match cfg.context_policy {
        ContextPolicy::View => gev_ai::context::view_context_message(
            &assembly.name,
            &assembly.lang,
            &assembly.view_text,
            &request.question,
        ),
        ContextPolicy::Folded => gev_ai::context::folded_context_message(
            &assembly.name,
            &assembly.lang,
            &assembly.view_text,
            &format!(
                "{} (the whole file, {} lines) — reference only: \
                 no source is attached",
                assembly.header,
                request.document.lines.len()
            ),
            &[],
            &request.question,
        ),
        ContextPolicy::Full => gev_ai::context::context_message(
            &assembly.name,
            &assembly.lang,
            &assembly.outline_text,
            &whole_target(assembly, &request.document.lines),
            &request.question,
        ),
    }
}

/// The document itself as the context target, mirroring the client's
/// `SnapshotDoc::whole_target` from the shipped lines and name.
fn whole_target(assembly: &Assembly, lines: &[String]) -> gev_ai::context::Target {
    let source = lines.join("\n");
    let end = lines.len().max(1);
    gev_ai::context::Target {
        title: assembly.name.clone(),
        breadcrumb: assembly.name.clone(),
        start_line: 1,
        end_line: end,
        source: source.clone(),
        gap: false,
        selection: false,
        blocks: vec![gev_ai::context::TargetBlock {
            start_line: 1,
            end_line: end,
            source,
        }],
        container: None,
    }
}

/// The dispatch-time freshness recheck (G3/E1, placed per E2):
/// re-resolve the request's selection from a fresh checked load
/// immediately before the driver dispatches and compare with the
/// initial resolution using gev-ai's freshness semantics — the
/// daemon-side mirror of embedded mode's
/// verify_fresh_before_dispatch. The comparison covers exactly the
/// fields `freshness_change` compares: the selection block, the
/// provider name, the endpoint, the auth method, the credential
/// reference (credential id or key env var), and the model. A
/// change in one of those landing between resolution and dispatch
/// refuses here, before anything is sent. This restores no client
/// agreement: both resolutions are the daemon's own, from its own
/// current files.
fn recheck_fresh(root: &Path, request: &Request, resolved: &AiConfig) -> Result<(), String> {
    let fresh = resolve(root, request)?;
    if let Some(change) = gev_ai::client::freshness_change(resolved, &fresh) {
        return Err(format!(
            "{} since the daemon resolved the configuration for this ask; nothing was sent",
            crate::freshness_change_text(change, resolved, &fresh)
        ));
    }
    Ok(())
}

fn serve_client(mut stream: local::Stream, root: &Path, permit: Permit) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    write_frame(&mut stream, &Admission::Ready { version: VERSION })?;
    // The connection's session identity is minted here,
    // before the executing session exists — refusal
    // events precede driver construction — and the
    // driver adopts it below, so every event and the
    // session log name the same session (PG3).
    let session_id = new_session_id();
    let mut events = EventSequence::new(session_id);
    // The version is checked on the raw frame before deserializing,
    // so a stale client's request is refused cleanly (a Failed
    // event), never silently misread: serde would otherwise ignore
    // the old fields and default the new optional ones.
    let raw = read_frame_bytes(&mut stream)?;
    let value: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|error| invalid(&format!("invalid AI daemon request ({error})")))?;
    if value.get("version").and_then(serde_json::Value::as_u64) != Some(u64::from(VERSION)) {
        events.write(
            &mut stream,
            Event::Failed("incompatible AI daemon protocol version".into()),
        )?;
        drop(permit);
        return events.write(&mut stream, Event::Finished);
    }
    let request: Request = match serde_json::from_value(value) {
        Ok(request) => request,
        Err(error) => {
            events.write(
                &mut stream,
                Event::Failed(format!("invalid AI daemon request ({error})")),
            )?;
            drop(permit);
            return events.write(&mut stream, Event::Finished);
        }
    };
    let cfg = match resolve(root, &request) {
        Ok(cfg) => cfg,
        Err(reason) => {
            events.write(&mut stream, Event::Failed(reason))?;
            drop(permit);
            return events.write(&mut stream, Event::Finished);
        }
    };
    let initial_message = assemble_first_message(&request, &cfg);
    let target = TargetInfo {
        kind: "document",
        ranges: request.ranges.clone(),
        breadcrumb: request.breadcrumb.clone(),
    };
    let cancel = AtomicBool::new(false);
    let done = AtomicBool::new(false);
    #[allow(unused_mut)] // Windows stores the read timeout on this handle wrapper.
    let mut controls = stream.try_clone()?;
    controls.set_read_timeout(Some(Duration::from_millis(100)))?;

    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut byte = [0];
            while !done.load(Ordering::Acquire) {
                match controls.read(&mut byte) {
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::TimedOut
                                | io::ErrorKind::WouldBlock
                                | io::ErrorKind::Interrupted
                        ) => {}
                    _ => {
                        // v1 accepts a cancel byte. EOF also cancels the turn.
                        cancel.store(true, Ordering::Release);
                        return;
                    }
                }
            }
        });
        let resolved = cfg.clone();
        let mut driver = Driver::new_with_id(cfg, None, &request.system_prompt, events.session_id.clone());
        // The executing session adopted the connection's
        // identity; its turn identity is the one the
        // pre-driver events already carried.
        events.turn_id = driver.turn_id();
        let mut send_error = None;
        let mut interrupted = false;
        let mut timed_out = false;
        let mut refused = false;
        // Dispatch-time freshness (E2 placement): the recheck runs
        // here — after assembly, control-thread setup, and driver
        // construction, immediately before drive — and the asking
        // diagnostic is reported only after it succeeds, so a
        // refusal carries no `asking …` line and the names are the
        // verified resolution's own.
        match recheck_fresh(root, &request, &resolved) {
            Ok(()) => {
                send_error = events
                    .write(
                        &mut stream,
                        Event::Diagnostic(format!(
                            "gev: asking {} ({})…",
                            resolved.provider_name, resolved.model
                        )),
                    )
                    .err();
            }
            Err(reason) => {
                refused = true;
                send_error = events.write(&mut stream, Event::Failed(reason)).err();
            }
        }
        if !refused && send_error.is_none() {
            driver.drive(
                &request.question,
                initial_message,
                &target,
                &request.document,
                &request.logging,
                || cancel.load(Ordering::Acquire),
                |event| {
                    timed_out |= matches!(&event, Event::TimedOut);
                    interrupted |= matches!(&event, Event::Cancelled | Event::TimedOut);
                    send_error = events.write(&mut stream, event).err();
                    send_error.is_none()
                },
            );
            if timed_out {
                driver.cancel();
            }
        }
        // The client can receive cancellation promptly.
        // The execution slot is kept until the request
        // worker leaves — which, since PG3's pump, is
        // within the documented release bound after
        // cancellation even when the provider has not
        // finished responding: release no longer waits
        // for the provider, only for the worker.
        if (interrupted || refused) && send_error.is_none() {
            send_error = events.write(&mut stream, Event::Finished).err();
        }
        // The daemon lifecycle's three distinct points
        // (PG3): consumer completion — the Finished
        // event (written below on the normal path, or
        // above on the interrupted/refused path, where
        // it deliberately precedes release so the
        // consumer learns the outcome promptly); every
        // terminal event has then been delivered and the
        // consumer's turn is complete — a protocol
        // signal, not transport EOF. Execution release —
        // the request worker has left (wait_for_worker),
        // the driver and its session are dropped (which
        // terminates the session log: session_end, last
        // and exactly once), and the permit drop frees
        // the execution slot for the next connection.
        // Session closure — this function returning: the
        // stream is dropped and the connection ends,
        // which the consumer observes as EOF after
        // Finished. None of the three is inferred from
        // another: completion is the Finished frame,
        // release is the permit, closure is the
        // connection's end.
        driver.wait_for_worker();
        drop(driver);
        drop(permit);
        let result = match send_error {
            Some(error) => Err(error),
            None if interrupted || refused => Ok(()),
            None => events.write(&mut stream, Event::Finished),
        };
        done.store(true, Ordering::Release);
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn daemon_event_ids_are_unique_across_sessions_and_ordered_within_each() {
        let mut bytes = Vec::new();
        let mut first = EventSequence::new(new_session_id());
        first.write(&mut bytes, Event::Dispatched).unwrap();
        first.write(&mut bytes, Event::Finished).unwrap();
        let mut second = EventSequence::new(new_session_id());
        second.write(&mut bytes, Event::Dispatched).unwrap();
        let mut events = Cursor::new(bytes);
        let start: SessionEvent = read_frame(&mut events).unwrap();
        let end: SessionEvent = read_frame(&mut events).unwrap();
        let next: SessionEvent = read_frame(&mut events).unwrap();
        assert_eq!((start.sequence, end.sequence, next.sequence), (1, 2, 1));
        assert_eq!(start.session_id, end.session_id);
        assert_ne!(start.session_id, next.session_id);
        // The turn identity is distinct from the session
        // identity and shared by the turn's events.
        assert_eq!(start.turn_id, format!("{}/1", start.session_id));
        assert_eq!(start.turn_id, end.turn_id);
        assert_ne!(start.turn_id, next.turn_id);
        assert!(matches!(end.event, Event::Finished));
    }

    #[test]
    fn daemon_assembly_matches_client_assembly_for_every_policy() {
        // The runtime-assembled first message must equal the client's
        // own assembly byte for byte, under every context policy —
        // for a piped document (no structure) and for the bare ask.
        use gev_ai::client::ContextPolicy;
        let doc = crate::SnapshotDoc::from_piped("fn alpha() {\n    alpha_body_marker\n}\n");
        let turn = Turn::with_doc("explain alpha", doc);
        let request = request_from_turn(&turn, &Selection::NONE, "host prompt", LogSetting::Off);
        for policy in [
            ContextPolicy::View,
            ContextPolicy::Folded,
            ContextPolicy::Full,
        ] {
            let mut cfg = AiConfig::default();
            cfg.context_policy = policy;
            assert_eq!(
                assemble_first_message(&request, &cfg),
                turn.first_message(policy),
                "policy {policy:?}"
            );
        }
        let bare = Turn::bare("ordinary question");
        let request = request_from_turn(&bare, &Selection::NONE, "host prompt", LogSetting::Off);
        let cfg = AiConfig::default();
        assert_eq!(assemble_first_message(&request, &cfg), "ordinary question");
    }

    #[test]
    fn daemon_request_rejects_the_version_1_shape() {
        // A version-1 request (client-resolved fields, no
        // system_prompt, no assembly) must not deserialize into the
        // version-2 Request: unknown fields are denied, so a stale
        // shape fails loudly instead of being silently misread.
        let v1 = serde_json::json!({
            "version": 1,
            "selection": {"provider": null, "model": null},
            "expected_config": "abc",
            "expected_proxy": "def",
            "question": "q",
            "initial_message": "assembled elsewhere",
            "ranges": [],
            "breadcrumb": "",
            "document": {"lines": [], "sections": []},
            "logging": "Off",
        });
        assert!(serde_json::from_value::<Request>(v1).is_err());
        // An unknown field on an otherwise current shape is denied too.
        let mut v2 = serde_json::to_value(
            request_from_turn(&Turn::bare("q"), &Selection::NONE, "", LogSetting::Off),
        )
        .unwrap();
        v2.as_object_mut().unwrap().insert("surprise".into(), 1.into());
        assert!(serde_json::from_value::<Request>(v2).is_err());
    }

    #[test]
    fn daemon_request_carries_the_host_system_prompt() {
        let request = request_from_turn(
            &Turn::bare("q"),
            &Selection::NONE,
            "HOST PROMPT PIN",
            LogSetting::Off,
        );
        assert_eq!(request.system_prompt, "HOST PROMPT PIN");
        assert_eq!(request.version, VERSION);
    }

    #[test]
    fn daemon_freshness_recheck_catches_changes_after_resolution() {
        // Deterministic seam for the resolve→dispatch window: resolve
        // against a temp config root, change the configuration on
        // disk, and the recheck must refuse; unchanged, it must pass.
        let root = std::env::temp_dir().join(format!(
            "gev-daemon-fresh-{}-{}",
            std::process::id(),
            new_session_id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let write = |model: &str| {
            std::fs::write(
                root.join("ai.toml"),
                format!(
                    "[[providers]]\nname = \"Fixture\"\nbase_url = \"http://127.0.0.1:1/v1\"\nmodel = \"{model}\"\nauth = \"none\"\n"
                ),
            )
            .unwrap();
        };
        write("model-a");
        let request = request_from_turn(
            &Turn::bare("q"),
            &Selection::NONE,
            "",
            LogSetting::Off,
        );
        let resolved = resolve(&root, &request).expect("initial resolution");
        assert!(recheck_fresh(&root, &request, &resolved).is_ok());
        write("model-b");
        let error = recheck_fresh(&root, &request, &resolved)
            .expect_err("a model change between resolution and dispatch refuses");
        assert!(error.contains("model-b"), "the change is named: {error}");
        assert!(error.contains("nothing was sent"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn daemon_rejects_invalid_sizes_before_reading_the_message() {
        for size in [0, MAX_FRAME as u32 + 1] {
            let error = read_frame::<Request>(&mut Cursor::new(size.to_be_bytes()))
                .err()
                .unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        }
    }
}
