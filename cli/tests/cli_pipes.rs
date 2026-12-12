//! A8f — binary-level tests for pipes and document
//! context in the lightweight `gev`: stdin as the
//! question, stdin as document context, `--file`
//! document context with structural retrieval via
//! the rrg companion (the A8F contract), and the
//! invocation-local `--provider`/`--model`
//! overrides. The real binary (or a layout copy of
//! it, where a companion must be planted beside
//! it) runs against a temp config home and a local
//! stub provider.
//!
//! The stub follows the standing blocking-socket
//! discipline (docs/archive/checkpoints/A7B-WINDOWS-FAILURE-RECORD.md): a
//! BLOCKING listener and blocking reads, and a
//! connection that dies before a complete request
//! is read is COUNTED, never silently swallowed.
//! The fake rrg is a small rustc-compiled program
//! in the A8c stand-in style: it records its argv
//! and the content hash of the file it was handed,
//! derives its sections from the bytes it actually
//! read, and can mutate the live file, fail, or
//! emit garbage, as the test directs.

use gev_ai::client::{AuthMethod, CredentialEnvelope, Provider};
use gev_ai::gevcard::{PlaintextConsent, SetupOutcome};
use gev_ai::manage::{AddDefinition, SelectionHalf};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

// ---- Stub server (blocking discipline) -----------

fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Stub {
    base_url: String,
    addr: std::net::SocketAddr,
    heads: Arc<Mutex<Vec<String>>>,
    bodies: Arc<Mutex<Vec<String>>>,
    dropped: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

fn json_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

fn sse_reply(text: &str) -> String {
    let body = format!(
        "data: {{\"choices\": [{{\"delta\": {{\"content\": \"{}\"}}}}]}}\n\ndata: {{\"choices\": [], \"usage\": {{\"prompt_tokens\": 42, \"completion_tokens\": 6}}}}\n\ndata: [DONE]\n\n",
        json_escape(text)
    );
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn serve_connection(
    stream: &mut std::net::TcpStream,
    chat_response: &str,
    seen_heads: &Mutex<Vec<String>>,
    seen_bodies: &Mutex<Vec<String>>,
    send: impl FnOnce(&mut std::net::TcpStream, &str) -> bool,
) -> bool {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut body_at = None;
    while body_at.is_none() {
        match stream.read(&mut chunk) {
            Ok(0) => return false,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find(&buf, b"\r\n\r\n") {
                    body_at = Some(pos + 4);
                }
            }
            Err(_) => return false,
        }
    }
    let body_at = body_at.unwrap();
    let head = String::from_utf8_lossy(&buf[..body_at]).to_string();
    let len: usize = head
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0);
    while buf.len() < body_at + len {
        match stream.read(&mut chunk) {
            Ok(0) => return false,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return false,
        }
    }
    lock_unpoisoned(seen_heads).push(head);
    lock_unpoisoned(seen_bodies)
        .push(String::from_utf8_lossy(&buf[body_at..body_at + len]).into_owned());
    send(stream, chat_response)
}

/// A stub that answers each request with the next
/// scripted reply (the last one repeats): a NEED
/// round is scripted by putting the NEED line
/// first and the final answer second.
fn start_scripted_stub(replies: &[&str]) -> Stub {
    start_scripted_stub_with(replies, |_, stream, response| {
        stream.write_all(response.as_bytes()).is_ok() && stream.flush().is_ok()
    })
}

fn start_scripted_stub_with(
    replies: &[&str],
    mut send: impl FnMut(usize, &mut std::net::TcpStream, &str) -> bool + Send + 'static,
) -> Stub {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let heads = Arc::new(Mutex::new(Vec::new()));
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let dropped = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let seen_heads = heads.clone();
    let seen_bodies = bodies.clone();
    let dropped_count = dropped.clone();
    let stop_flag = stop.clone();
    let responses: Vec<String> = replies.iter().map(|r| sse_reply(r)).collect();
    let handle = std::thread::spawn(move || {
        let mut served = 0usize;
        while !stop_flag.load(Ordering::SeqCst) {
            let (mut stream, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(_) => break,
            };
            if stop_flag.load(Ordering::SeqCst) {
                break;
            }
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let response = &responses[served.min(responses.len() - 1)];
            if !serve_connection(&mut stream, response, &seen_heads, &seen_bodies, |stream, response| {
                send(served, stream, response)
            }) {
                dropped_count.fetch_add(1, Ordering::SeqCst);
            }
            served += 1;
        }
    });
    Stub {
        base_url: format!("http://{addr}/v1"),
        addr,
        heads,
        bodies,
        dropped,
        stop,
        handle: Some(handle),
    }
}

impl Stub {
    fn heads(&self) -> Vec<String> {
        lock_unpoisoned(&self.heads).clone()
    }

    fn bodies(&self) -> Vec<String> {
        lock_unpoisoned(&self.bodies).clone()
    }

    fn dropped(&self) -> usize {
        self.dropped.load(Ordering::SeqCst)
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// ---- Temp config home ----------------------------

struct TempHome {
    root: PathBuf,
    home: PathBuf,
}

impl TempHome {
    fn new(tag: &str) -> TempHome {
        let home = Self::new_without_credentials(tag);
        gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(home.ai().parent().unwrap())
            .unwrap();
        home
    }

    fn new_without_credentials(tag: &str) -> TempHome {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gev-a8f-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let home = root.join("home");
        let cfg = home.join(".config").join("gev");
        std::fs::create_dir_all(&cfg).unwrap();
        TempHome { root, home }
    }

    fn ai(&self) -> PathBuf {
        self.home.join(".config").join("gev").join("ai.toml")
    }

    fn state(&self) -> PathBuf {
        self.home.join(".config").join("gev").join("state.toml")
    }

    fn write_file_policy(&self) {
        std::fs::write(self.ai(), "[gevcard]\nstorage = \"file\"\n").unwrap();
    }

    /// The persisted configuration bytes (ai.toml
    /// + state.toml): the statelessness pins
    /// compare them across an ask.
    fn config_bytes(&self) -> Vec<u8> {
        let mut out = std::fs::read(self.ai()).unwrap_or_default();
        out.push(0);
        out.extend(std::fs::read(self.state()).unwrap_or_default());
        out
    }

    /// Set a top-level ai.toml key (the context
    /// policy): inserted BEFORE the first table
    /// header, where top-level keys live.
    fn set_top_level(&self, line: &str) {
        let text = std::fs::read_to_string(self.ai()).unwrap();
        std::fs::write(self.ai(), format!("{line}\n{text}")).unwrap();
    }

    fn base_command(&self, exe: &Path) -> Command {
        let mut cmd = Command::new(exe);
        cmd.env("HOME", &self.home).env("USERPROFILE", &self.home);
        for var in [
            "ALL_PROXY",
            "all_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "HTTP_PROXY",
            "http_proxy",
            "NO_PROXY",
            "no_proxy",
        ] {
            cmd.env_remove(var);
        }
        cmd
    }

    /// Run the real `gev` binary (stdin: null)
    /// with this temp home.
    fn run(&self, args: &[&str]) -> Output {
        let workdir = self.root.join("work");
        std::fs::create_dir_all(&workdir).unwrap();
        let mut cmd = self.base_command(Path::new(env!("CARGO_BIN_EXE_gev")));
        cmd.args(args).current_dir(&workdir);
        cmd.output().expect("the gev binary runs")
    }

    /// Run the real `gev` binary with piped stdin:
    /// the bytes are written, the pipe is closed,
    /// and the process runs to its end.
    fn run_stdin(
        &self,
        args: &[&str],
        stdin_bytes: &[u8],
        extra_env: &[(&str, &Path)],
    ) -> Output {
        let workdir = self.root.join("work");
        std::fs::create_dir_all(&workdir).unwrap();
        let mut cmd = self.base_command(Path::new(env!("CARGO_BIN_EXE_gev")));
        cmd.args(args).current_dir(&workdir);
        for (name, value) in extra_env {
            cmd.env(name, value);
        }
        spawn_with_stdin(&mut cmd, stdin_bytes)
    }

    /// Run a layout copy of `gev` (for companion
    /// placement) with this temp home, an explicit
    /// PATH, extra environment, and piped stdin.
    fn run_layout(
        &self,
        layout: &Layout,
        args: &[&str],
        path_dir: &Path,
        extra_env: &[(&str, &str)],
        stdin_bytes: &[u8],
    ) -> Output {
        let workdir = self.root.join("work");
        std::fs::create_dir_all(&workdir).unwrap();
        let mut cmd = self.base_command(&layout.gev());
        cmd.args(args)
            .current_dir(&workdir)
            .env("PATH", path_dir);
        for var in ["FAKE_RRG_MODE", "FAKE_RRG_RECORD", "FAKE_RRG_MUTATE_LIVE", "FAKE_RRG_MUTATE_TO"] {
            cmd.env_remove(var);
        }
        for (name, value) in extra_env {
            cmd.env(name, value);
        }
        spawn_with_stdin(&mut cmd, stdin_bytes)
    }

    fn store_credential(&self, id: &str, base_url: &str) {
        let envelope = CredentialEnvelope::new(base_url.to_string(), SECRET).unwrap();
        let outcome = gev_ai::manage::setup_credential(
            &self.ai(),
            PlaintextConsent::Approved,
            id,
            &envelope,
        )
        .expect("the setup wrapper runs");
        assert!(
            matches!(outcome, SetupOutcome::Complete { .. }),
            "the credential stores: {outcome:?}"
        );
    }
}

impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn spawn_with_stdin(cmd: &mut Command, stdin_bytes: &[u8]) -> Output {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("the gev binary spawns");
    child
        .stdin
        .take()
        .expect("the child's stdin is piped")
        .write_all(stdin_bytes)
        .expect("the pipe accepts the fixture bytes");
    child.wait_with_output().expect("the gev binary finishes")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

const SECRET: &str = "<redacted>";
const REPLY: &str = "Alpha answers from the CLI.";

/// A home whose one Stored provider points at the
/// stub, credential stored under the file backend.
fn stored_home(tag: &str, stub: &Stub) -> TempHome {
    let home = TempHome::new(tag);
    home.write_file_policy();
    let (ai, state) = (home.ai(), home.state());
    let id = gev_ai::manage::generate_credential_id(&ai, &state, "Cli Alpha");
    let provider = Provider {
        name: "Cli Alpha".to_string(),
        base_url: stub.base_url.clone(),
        model: "stub/alpha-1".to_string(),
        api_key_env: String::new(),
        auth: AuthMethod::Stored,
        credential: id.clone(),
    };
    let outcome = gev_ai::manage::add_provider(&ai, &state, &provider);
    assert!(matches!(
        outcome.definition,
        AddDefinition::Appended { .. } | AddDefinition::StoredInState { .. }
    ));
    assert!(matches!(outcome.selection, SelectionHalf::Landed { .. }));
    home.store_credential(&id, &stub.base_url);
    home
}

// ---- The layout (companion placement) ------------

fn exe_name(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

struct Layout {
    root: PathBuf,
    bin: PathBuf,
    path_dir: PathBuf,
    empty_dir: PathBuf,
}

impl Layout {
    fn new(tag: &str) -> Layout {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gev-a8f-layout-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let bin = root.join("bin");
        let path_dir = root.join("on-path");
        let empty_dir = root.join("empty");
        for dir in [&bin, &path_dir, &empty_dir] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::copy(env!("CARGO_BIN_EXE_gev"), bin.join(exe_name("gev")))
            .expect("the gev binary copies into the layout");
        Layout {
            root,
            bin,
            path_dir,
            empty_dir,
        }
    }

    fn gev(&self) -> PathBuf {
        self.bin.join(exe_name("gev"))
    }

    /// Plant the fake rrg beside the gev copy.
    fn plant_rrg_sibling(&self) {
        std::fs::copy(fake_rrg_master(), self.bin.join(exe_name("rrg"))).unwrap();
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

// ---- The fake rrg companion ----------------------

const FAKE_RRG_SOURCE: &str = r#"
use std::io::Write;

fn fnv1a(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let full = format!("{hash:016x}");
    full[..6].to_string()
}

fn esc(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

struct Sec {
    title: String,
    start: usize,
    end: usize,
    children: Vec<Sec>,
}

fn render(sec: &Sec) -> String {
    let mut kids = String::new();
    for (i, child) in sec.children.iter().enumerate() {
        if i > 0 {
            kids.push(',');
        }
        kids.push_str(&render(child));
    }
    format!(
        "{{\"description\":\"{}\",\"kind\":\"function\",\"start_line\":{},\"end_line\":{},\"children\":[{}]}}",
        esc(&sec.title),
        sec.start,
        sec.end,
        kids
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = std::env::var("FAKE_RRG_MODE").unwrap_or_else(|_| "outline".to_string());
    if mode == "fail" {
        eprintln!("fake rrg: boom");
        std::process::exit(3);
    }
    // The mutation interposition: rewrite the LIVE
    // file before reading anything, so a gev that
    // (wrongly) handed rrg the live path would
    // outline the mutated bytes.
    if let (Ok(live), Ok(to)) = (
        std::env::var("FAKE_RRG_MUTATE_LIVE"),
        std::env::var("FAKE_RRG_MUTATE_TO"),
    ) {
        let _ = std::fs::write(&live, to);
    }
    let path = args.last().cloned().unwrap_or_default();
    let bytes = std::fs::read(&path).unwrap_or_default();
    if let Ok(record) = std::env::var("FAKE_RRG_RECORD") {
        let mut text = format!("argc={}\n", args.len());
        for a in &args {
            text.push_str(a);
            text.push('\n');
        }
        text.push_str(&format!("hash={}\n", fnv1a(&bytes)));
        let _ = std::fs::write(&record, text);
    }
    if mode == "garbage" {
        println!("this is not json");
        return;
    }
    let content = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
    let lines: Vec<&str> = content.lines().collect();
    // Sections from `fn ` lines, nested by
    // indentation; a section ends just before the
    // next fn of its own or a shallower indent, or
    // at the last line.
    let mut fns: Vec<(usize, String, usize)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("fn ") {
            fns.push((line.len() - trimmed.len(), trimmed.to_string(), i + 1));
        }
    }
    fn build(
        fns: &[(usize, String, usize)],
        from: usize,
        indent: usize,
        total: usize,
    ) -> (Vec<Sec>, usize) {
        let mut out: Vec<Sec> = Vec::new();
        let mut i = from;
        while i < fns.len() {
            let (ind, title, start) = &fns[i];
            if *ind < indent {
                break;
            }
            let mut end = total;
            for (ind2, _, start2) in &fns[i + 1..] {
                if *ind2 <= *ind {
                    end = start2 - 1;
                    break;
                }
            }
            let (children, consumed) = build(fns, i + 1, ind + 1, total);
            out.push(Sec {
                title: title.clone(),
                start: *start,
                end,
                children,
            });
            i = consumed;
        }
        (out, i)
    }
    let (sections, _) = build(&fns, 0, 0, lines.len());
    let mut secs = String::new();
    for (i, sec) in sections.iter().enumerate() {
        if i > 0 {
            secs.push(',');
        }
        secs.push_str(&render(sec));
    }
    let _ = writeln!(
        std::io::stdout(),
        "{{\"path\":\"{}\",\"hash\":\"{}\",\"lang\":\"rust\",\"total_lines\":{},\"sections\":[{}]}}",
        esc(&path),
        fnv1a(&bytes),
        lines.len(),
        secs
    );
}
"#;

fn fake_rrg_master() -> &'static Path {
    static MASTER: OnceLock<PathBuf> = OnceLock::new();
    MASTER.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!(
            "gev-a8f-fake-rrg-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("fake_rrg.rs");
        std::fs::write(&source, FAKE_RRG_SOURCE).unwrap();
        let out = dir.join(exe_name("fake-rrg"));
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let status = Command::new(rustc)
            .args(["--edition", "2021", "-O"])
            .arg(&source)
            .arg("-o")
            .arg(&out)
            .status()
            .expect("rustc runs to build the fake rrg");
        assert!(status.success(), "the fake rrg compiles");
        out
    })
}

/// FNV-1a (rrg's `fnv1a_hex` shape), for asserting
/// what the fake rrg reported about the bytes it
/// was handed.
fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let full = format!("{hash:016x}");
    full[..6].to_string()
}

const ALPHA_DOC: &str = "fn alpha() {\n    alpha_body_marker();\n    fn beta() {\n        beta_body_marker();\n    }\n}\n";
const OMEGA_DOC: &str = "fn omega() {\n    omega_body_marker();\n    fn psi() {\n        psi_body_marker();\n    }\n}\n";

// ---- Stdin modes ---------------------------------

#[test]
fn piped_text_with_no_argument_is_the_question() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("pipeq", &stub);
    let before = home.config_bytes();
    let output = home.run_stdin(&[], b"What is piped alpha?", &[]);
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"), "stdout is exactly the answer");
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1, "one request reached the stub");
    assert!(
        bodies[0].contains("What is piped alpha?"),
        "the piped text is the question on the wire: {}",
        bodies[0]
    );
    assert_eq!(home.config_bytes(), before, "asking changed no persisted state");
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn empty_and_whitespace_pipes_with_no_argument_are_usage_errors() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("pipeempty", &stub);
    for pipe in [&b""[..], b"  \n \t ".as_slice()] {
        let output = home.run_stdin(&[], pipe, &[]);
        assert_eq!(output.status.code(), Some(2), "an empty pipe is a usage error");
        assert_eq!(stdout(&output), "", "nothing reaches stdout");
    }
    assert!(stub.heads().is_empty(), "no request was made for either input");
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn piped_text_with_an_argument_is_document_context() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("pipectx", &stub);
    let before = home.config_bytes();
    let output = home.run_stdin(
        &["summarise this"],
        b"line one about kappa\nline two about lambda\n",
        &[],
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    // The engine's document framing (contract C9/C10):
    // the default View policy — the document as a
    // view of root lines, no target, the argument as
    // the question.
    assert!(
        bodies[0].contains("File: piped input (text)"),
        "the document is framed as a document: {}",
        bodies[0]
    );
    assert!(bodies[0].contains("    1  line one about kappa"));
    assert!(bodies[0].contains("    2  line two about lambda"));
    assert!(bodies[0].contains("Question: summarise this"));
    assert!(!bodies[0].contains("Target:"), "the View policy has no target");
    assert_eq!(home.config_bytes(), before, "asking changed no persisted state");
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn a_document_ask_writes_no_log_files_without_the_log_flag() {
    // The stateless contract for document modes
    // (Jojo's bar 4): even with a log directory
    // configured, a document ask without --log
    // creates no log artifacts.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("pipenolog", &stub);
    let logs = home.root.join("logs");
    let output = home.run_stdin(
        &["summarise this"],
        b"some piped document\n",
        &[("GEV_AI_LOG_DIR", &logs)],
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    assert!(!logs.exists(), "no log directory was created");
    assert_eq!(stub.dropped(), 0);
}

// ---- --file and the rrg contract -----------------

#[test]
fn file_context_serves_outline_and_need_from_the_snapshot() {
    // The same-bytes pin (contract C4, Jojo's bar
    // 2): the fake rrg rewrites the LIVE file with
    // different content BEFORE reading whatever it
    // was handed. If gev handed rrg the live path,
    // the outline would describe the mutated bytes;
    // gev hands it the snapshot temp file, so the
    // outline — and the NEED fetch after it — serve
    // the captured bytes.
    let stub = start_scripted_stub(&["NEED: section fn alpha() {", "Alpha serves from the snapshot."]);
    let home = stored_home("snap", &stub);
    let layout = Layout::new("snap");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let record = layout.root.join("rrg-record.txt");
    let before = home.config_bytes();
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what does alpha do"],
        &layout.path_dir,
        &[
            ("FAKE_RRG_RECORD", record.to_str().unwrap()),
            ("FAKE_RRG_MUTATE_LIVE", doc.to_str().unwrap()),
            ("FAKE_RRG_MUTATE_TO", OMEGA_DOC),
        ],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), "Alpha serves from the snapshot.\n");
    // The fake really did mutate the live file.
    assert_eq!(std::fs::read_to_string(&doc).unwrap(), OMEGA_DOC);
    // rrg was invoked per the contract: argv
    // [--json, -d, 32, <snapshot temp path>], and
    // the bytes it read hash to the ORIGINAL
    // document's hash.
    let record_text = std::fs::read_to_string(&record).unwrap();
    let lines: Vec<&str> = record_text.lines().collect();
    assert_eq!(lines[0], "argc=4");
    assert_eq!(lines[1..4], ["--json", "-d", "32"]);
    let snapshot_path = lines[4];
    assert_ne!(snapshot_path, doc.to_str().unwrap(), "rrg never sees the live path");
    assert!(snapshot_path.ends_with(".rs"), "the snapshot keeps the extension: {snapshot_path}");
    assert_eq!(lines[5], format!("hash={}", fnv1a_hex(ALPHA_DOC.as_bytes())));
    assert!(
        !Path::new(snapshot_path).exists(),
        "the snapshot temp file is cleaned up after the invocation"
    );
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 2, "the NEED round made a second request");
    // First request, default View policy: the
    // top-level header of the ORIGINAL outline, no
    // mutated title, and NO section body (bar 1:
    // the whole file does not ride along).
    assert!(bodies[0].contains("1-6  fn alpha() {"), "the snapshot outline: {}", bodies[0]);
    assert!(!bodies[0].contains("omega"), "no mutated content in the outline");
    assert!(
        !bodies[0].contains("alpha_body_marker"),
        "the View policy attaches no source: {}",
        bodies[0]
    );
    // Second request: the NEED fetch, served from
    // the snapshot — original body, framed as a
    // fetch, no mutated text.
    assert!(
        bodies[1].contains("[gev fetched: section"),
        "the fetch framing: {}",
        bodies[1]
    );
    assert!(bodies[1].contains("alpha_body_marker"), "the snapshot body was served: {}", bodies[1]);
    assert!(!bodies[1].contains("omega"), "the mutated file never leaked into the turn");
    assert_eq!(home.config_bytes(), before, "asking changed no persisted state");
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn the_full_policy_attaches_the_outline_and_the_source() {
    // Bar 1's other side: under context_policy =
    // "full" — and only there — the policy's own
    // assembly sends the complete outline plus the
    // target's (the document's) source.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("fullpol", &stub);
    home.set_top_level("context_policy = \"full\"");
    let layout = Layout::new("fullpol");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what does beta do"],
        &layout.path_dir,
        &[],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    assert!(bodies[0].contains("Outline:"), "the Full outline rides: {}", bodies[0]);
    assert!(
        bodies[0].contains("      3-6  fn beta() {"),
        "nested sections are in the Full outline: {}",
        bodies[0]
    );
    assert!(
        bodies[0].contains("beta_body_marker"),
        "the target's source is attached under Full: {}",
        bodies[0]
    );
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn the_folded_policy_references_the_document_without_source() {
    // Under "folded": the view plus the document as
    // a reference only — its source is NOT attached.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("foldpol", &stub);
    home.set_top_level("context_policy = \"folded\"");
    let layout = Layout::new("foldpol");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what does alpha do"],
        &layout.path_dir,
        &[],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0].contains("reference only: no source is attached"),
        "the folded reference wording: {}",
        bodies[0]
    );
    assert!(bodies[0].contains("1-6  fn alpha() {"));
    assert!(
        !bodies[0].contains("alpha_body_marker"),
        "no source is attached under Folded: {}",
        bodies[0]
    );
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn rrg_absent_degrades_with_the_not_found_note() {
    // Failure class 1 (contract C7): no companion
    // anywhere — the ask still answers, the note
    // names the class, stdout stays clean.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("rrgabsent", &stub);
    let layout = Layout::new("rrgabsent");
    let doc = layout.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what does alpha do"],
        &layout.empty_dir,
        &[],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"), "stdout is exactly the answer");
    assert!(
        stderr(&output).contains("rrg was not found beside gev or on PATH"),
        "the not-found note: {}",
        stderr(&output)
    );
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0].contains("    1  fn alpha() {"),
        "the plain document still rides as root lines: {}",
        bodies[0]
    );
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn rrg_execution_failure_degrades_with_its_own_note() {
    // Failure class 2: the companion exists but
    // exits non-zero — a distinctly-worded
    // degradation, never the not-found wording.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("rrgfail", &stub);
    let layout = Layout::new("rrgfail");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what does alpha do"],
        &layout.path_dir,
        &[("FAKE_RRG_MODE", "fail")],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    let err = stderr(&output);
    assert!(
        err.contains("rrg could not produce an outline"),
        "the execution-failure note: {err}"
    );
    assert!(!err.contains("was not found"), "the classes never share wording: {err}");
    assert_eq!(stub.bodies().len(), 1, "the plain-document ask still went out");
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn rrg_malformed_output_degrades_with_its_own_note() {
    // Failure class 3: exit 0 with unparseable
    // output — never treated as a good outline.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("rrggarbage", &stub);
    let layout = Layout::new("rrggarbage");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what does alpha do"],
        &layout.path_dir,
        &[("FAKE_RRG_MODE", "garbage")],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    let err = stderr(&output);
    assert!(
        err.contains("rrg's outline") && err.contains("could not be understood"),
        "the malformed-output note: {err}"
    );
    assert!(!err.contains("was not found"), "the classes never share wording: {err}");
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0].contains("    1  fn alpha() {"),
        "the turn degraded to the plain document: {}",
        bodies[0]
    );
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn a_non_source_file_never_invokes_rrg() {
    // Contract C6: a .txt document is plain from
    // the start — the planted companion is never
    // invoked and no note is printed.
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("txtdoc", &stub);
    let layout = Layout::new("txtdoc");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("notes.txt");
    std::fs::write(&doc, "plain notes about kappa\n").unwrap();
    let record = layout.root.join("rrg-record.txt");
    let output = home.run_layout(
        &layout,
        &["--file", doc.to_str().unwrap(), "what is this about"],
        &layout.path_dir,
        &[("FAKE_RRG_RECORD", record.to_str().unwrap())],
        b"",
    );
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    assert!(!record.exists(), "rrg was never invoked for a non-source file");
    assert!(!stderr(&output).contains("rrg"), "no rrg note for a plain document");
    let bodies = stub.bodies();
    assert!(bodies[0].contains("plain notes about kappa"));
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn file_and_piped_stdin_together_are_refused() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("bothrefuse", &stub);
    let doc = home.root.join("doc.rs");
    std::fs::write(&doc, ALPHA_DOC).unwrap();
    let doc = doc.to_str().unwrap();
    for args in [
        vec!["--file", doc, "what does alpha do"],
        vec!["--file", doc],
    ] {
        let output = home.run_stdin(&args, b"piped content here", &[]);
        assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
        assert!(
            stderr(&output).contains("--file"),
            "the refusal names the ambiguity: {}",
            stderr(&output)
        );
        assert_eq!(stdout(&output), "");
    }
    assert!(stub.heads().is_empty(), "no request was made for either shape");
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn a_missing_file_is_a_named_failure() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("nofile", &stub);
    let missing = home.root.join("nope.rs");
    let output = home.run_stdin(
        &["--file", missing.to_str().unwrap(), "what does it do"],
        b"",
        &[],
    );
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("could not be read"),
        "the failure is named: {}",
        stderr(&output)
    );
    assert_eq!(stdout(&output), "");
    assert!(stub.heads().is_empty(), "nothing was sent");
    assert_eq!(stub.dropped(), 0);
}

// ---- Invocation-local overrides ------------------

fn two_provider_home(tag: &str, stub: &Stub) -> TempHome {
    let home = TempHome::new(tag);
    home.write_file_policy();
    let (ai, state) = (home.ai(), home.state());
    for (name, model) in [("Alpha", "stub/alpha-1"), ("Beta", "stub/beta-1")] {
        let p = Provider {
            name: name.to_string(),
            base_url: stub.base_url.clone(),
            model: model.to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        };
        let outcome = gev_ai::manage::add_provider(&ai, &state, &p);
        assert!(matches!(
            outcome.definition,
            AddDefinition::Appended { .. } | AddDefinition::StoredInState { .. }
        ));
    }
    let outcome = gev_ai::manage::select_provider(&ai, &state, "Alpha");
    assert!(matches!(outcome, gev_ai::manage::SelectOutcome::Landed { .. }));
    home
}

fn daemon_fixture(tag: &str, stub: &Stub, auth: &str) -> TempHome {
    let home = TempHome::new_without_credentials(tag);
    std::fs::write(home.ai(), format!(
        "[[providers]]\nname = \"Fixture\"\nbase_url = \"{}\"\nmodel = \"fixture\"\n{auth}\n",
        stub.base_url,
    )).unwrap();
    home
}

struct DaemonChild(Child);

impl DaemonChild {
    fn start(home: &TempHome, exe: &Path) -> Self {
        Self::start_with_env(home, exe, &[])
    }

    fn start_with_env(home: &TempHome, exe: &Path, vars: &[(&str, &str)]) -> Self {
        let mut cmd = home.base_command(exe);
        for (name, value) in vars {
            cmd.env(name, value);
        }
        let mut child = Self(cmd.arg("--serve-ai").stdin(Stdio::null())
            .stdout(Stdio::piped()).spawn().unwrap());
        let mut line = String::new();
        BufReader::new(child.0.stdout.take().unwrap()).read_line(&mut line).unwrap();
        assert_eq!(line.trim_end(), "gev: AI daemon ready");
        child
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn logged_events(root: &Path) -> Vec<Vec<serde_json::Value>> {
    std::fs::read_dir(root).unwrap().map(|dir| {
        let path = dir.unwrap().path().join("events.jsonl");
        std::fs::read_to_string(path).unwrap().lines()
            .map(|line| serde_json::from_str(line).unwrap()).collect()
    }).collect()
}

#[test]
fn daemon_reuses_gev_with_identical_snapshot_requests_and_logs() {
    let need = "NEED: section fn alpha() {";
    let stub = start_scripted_stub(&[need, REPLY, need, REPLY, REPLY]);
    let home = daemon_fixture("daemon-equivalence", &stub, "auth = \"none\"");
    let layout = Layout::new("daemon-equivalence");
    layout.plant_rrg_sibling();
    let doc = layout.root.join("doc.rs");
    let embedded = ["--log", "--file", doc.to_str().unwrap(), "explain alpha"];
    let remote = ["--backend", "daemon"].into_iter().chain(embedded).collect::<Vec<_>>();
    let logs = home.root.join("work").join("relative-logs");
    let vars = [
        ("GEV_AI_LOG_DIR", "relative-logs"),
        ("FAKE_RRG_MUTATE_LIVE", doc.to_str().unwrap()),
        ("FAKE_RRG_MUTATE_TO", OMEGA_DOC),
    ];
    let before = home.config_bytes();
    let mut daemon = DaemonChild::start(&home, &layout.gev());
    for args in [embedded.as_slice(), remote.as_slice()] {
        std::fs::write(&doc, ALPHA_DOC).unwrap();
        let output = home.run_layout(&layout, args, &layout.path_dir, &vars, b"");
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert_eq!(stdout(&output), format!("{REPLY}\n"));
        assert_eq!(std::fs::read_to_string(&doc).unwrap(), OMEGA_DOC);
    }
    let bare = home.run(&["--backend", "daemon", "ordinary question"]);
    assert_eq!(bare.status.code(), Some(0), "{}", stderr(&bare));
    assert!(daemon.0.try_wait().unwrap().is_none());
    let bodies = stub.bodies();
    assert_eq!(&bodies[0..2], &bodies[2..4]);
    assert!(bodies[3].contains("alpha_body_marker") && !bodies[3].contains("omega"));
    assert!(!bodies[4].contains("alpha_body_marker") && !bodies[4].contains("explain alpha"));
    assert_eq!(stub.dropped(), 0);
    assert_eq!(home.config_bytes(), before);

    let mut logs = logged_events(&logs);
    assert_eq!(logs.len(), 2, "the unlogged ask creates no session log");
    assert_ne!(logs[0][0]["session_id"], logs[1][0]["session_id"]);
    for events in &mut logs {
        assert_eq!(events.last().unwrap()["kind"], "session_end");
        for event in events {
            for key in ["session_id", "ts", "duration_ms", "time_to_first_token_ms"] {
                event.as_object_mut().unwrap().remove(key);
            }
        }
    }
    assert_eq!(logs[0], logs[1]);
}

#[test]
fn daemon_rejects_authentication_before_any_provider_request() {
    let stub = start_scripted_stub(&[REPLY]);
    for auth in ["auth = \"stored\"\ncredential = \"fixture\"", "auth = \"env\"\napi_key_env = \"GEV_FIXTURE_KEY\""] {
        let home = daemon_fixture("daemon-auth", &stub, auth);
        // The refusal is the daemon's own (PG2: it is the sole
        // configuration authority), so a daemon must be running.
        let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
        let output = home.run(&["--backend", "daemon", "--provider", "Fixture", "question"]);
        assert_eq!(output.status.code(), Some(1));
        assert!(stderr(&output).contains("supports only providers with auth"), "{}", stderr(&output));
    }
    assert!(stub.bodies().is_empty());
}

#[test]
fn daemon_assembles_each_context_policy_like_embedded() {
    // PG2: the daemon assembles the first message under its own
    // resolved context policy; the provider request bytes must match
    // embedded execution's for every policy.
    for policy in ["view", "folded", "full"] {
        let stub = start_scripted_stub(&[REPLY]);
        let home = daemon_fixture("daemon-policy", &stub, "auth = \"none\"");
        home.set_top_level(&format!("context_policy = \"{policy}\""));
        let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
        let doc = b"fn alpha() {\n    alpha_body_marker\n}\n";
        let embedded = home.run_stdin(&["explain alpha"], doc, &[]);
        assert_eq!(embedded.status.code(), Some(0), "{policy}: {}", stderr(&embedded));
        let remote = home.run_stdin(&["--backend", "daemon", "explain alpha"], doc, &[]);
        assert_eq!(remote.status.code(), Some(0), "{policy}: {}", stderr(&remote));
        assert_eq!(stdout(&remote), format!("{REPLY}\n"));
        let bodies = stub.bodies();
        assert_eq!(bodies.len(), 2, "{policy}: one request per mode");
        assert_eq!(bodies[0], bodies[1], "{policy}: daemon assembly == embedded");
        assert_eq!(stub.dropped(), 0);
    }
}

/// A one-shot HTTP proxy fixture (blocking discipline). ureq 3
/// tunnels through HTTP proxies with CONNECT (even for http://
/// targets), so the fixture answers CONNECT with 200, records the
/// CONNECT head, and then relays raw bytes between the client and
/// the real stub until both sides close.
struct StubProxy {
    url: String,
    heads: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

fn start_stub_proxy(target: std::net::SocketAddr) -> StubProxy {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let heads = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let seen = heads.clone();
    let stop_flag = stop.clone();
    let handle = std::thread::spawn(move || {
        while !stop_flag.load(Ordering::SeqCst) {
            let (mut stream, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(_) => break,
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            // Read the CONNECT head (headers only, no body).
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut head_end = None;
            while head_end.is_none() {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = find(&buf, b"\r\n\r\n") {
                            head_end = Some(pos + 4);
                        }
                    }
                    Err(_) => break,
                }
            }
            let Some(head_end) = head_end else { continue };
            let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
            if !head.starts_with("CONNECT ") {
                continue;
            }
            lock_unpoisoned(&seen).push(head);
            let Ok(mut upstream) = std::net::TcpStream::connect(target) else {
                continue;
            };
            upstream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            if stream
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .is_err()
            {
                continue;
            }
            // Any bytes already read past the head belong to the
            // tunnel; forward them, then relay both ways.
            if buf.len() > head_end {
                let _ = upstream.write_all(&buf[head_end..]);
            }
            let Ok(mut client_read) = stream.try_clone() else {
                continue;
            };
            let Ok(mut upstream_read) = upstream.try_clone() else {
                continue;
            };
            let pump = std::thread::spawn(move || {
                let mut byte = [0u8; 8192];
                loop {
                    match client_read.read(&mut byte) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if upstream.write_all(&byte[..n]).is_err() {
                                break;
                            }
                        }
                    }
                }
                let _ = upstream.shutdown(std::net::Shutdown::Write);
            });
            let mut byte = [0u8; 8192];
            loop {
                match upstream_read.read(&mut byte) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if stream.write_all(&byte[..n]).is_err() {
                            break;
                        }
                    }
                }
            }
            let _ = stream.shutdown(std::net::Shutdown::Write);
            let _ = pump.join();
        }
    });
    StubProxy {
        url: format!("http://{addr}"),
        heads,
        stop,
        handle: Some(handle),
    }
}

impl Drop for StubProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(self.url.trim_start_matches("http://"));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn daemon_executes_through_its_own_proxy_environment() {
    // PG2 contract: network configuration belongs to the executing
    // runtime. The client process has no proxy variables at all (the
    // harness strips them); the daemon has HTTP_PROXY pointing at the
    // fixture proxy and a provider on a non-local host. Before PG2
    // this exact setup was refused as a proxy mismatch; now the
    // daemon's environment governs and the request traverses it.
    let stub = start_scripted_stub(&[REPLY]);
    let proxy = start_stub_proxy(stub.addr);
    let home = TempHome::new_without_credentials("daemon-proxy");
    std::fs::write(
        home.ai(),
        format!(
            "[[providers]]\nname = \"Fixture\"\nbase_url = \"http://provider.test:{}/v1\"\nmodel = \"fixture\"\nauth = \"none\"\n",
            stub.addr.port(),
        ),
    )
    .unwrap();
    let _daemon = DaemonChild::start_with_env(
        &home,
        Path::new(env!("CARGO_BIN_EXE_gev")),
        &[
            ("HTTP_PROXY", proxy.url.as_str()),
            ("http_proxy", proxy.url.as_str()),
            ("NO_PROXY", "127.0.0.1"),
            ("no_proxy", "127.0.0.1"),
        ],
    );
    let output = home.run(&["--backend", "daemon", "ordinary question"]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    let heads = lock_unpoisoned(&proxy.heads).clone();
    assert_eq!(heads.len(), 1, "exactly one tunnel was opened through the proxy");
    assert!(
        heads[0].starts_with("CONNECT provider.test:"),
        "CONNECT for the provider's authority: {}",
        heads[0]
    );
    assert_eq!(stub.bodies().len(), 1, "the proxy forwarded to the stub");
    assert_eq!(stub.dropped(), 0);
}

/// PG3 identity unification, end to end over the raw
/// protocol: every event frame of a daemon ask carries
/// one session identity and the turn identity
/// `<session>/1`, and the session log the daemon wrote
/// for the same ask carries the same session identity —
/// its directory is named with it, every record is
/// stamped with it, its turn record numbers the same
/// turn — and ends with session_end, last and exactly
/// once.
#[cfg(unix)]
#[test]
fn daemon_events_and_log_share_one_session_identity() {
    use std::io::Read as _;
    let stub = start_scripted_stub(&[REPLY]);
    let home = daemon_fixture("daemon-identity", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
    let log_dir = home.root.join("identity-logs");
    let mut stream = std::os::unix::net::UnixStream::connect(daemon_socket_path(&home)).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    let read_value = |stream: &mut std::os::unix::net::UnixStream| -> serde_json::Value {
        let mut header = [0u8; 4];
        stream.read_exact(&mut header).unwrap();
        let len = u32::from_be_bytes(header) as usize;
        let mut bytes = vec![0u8; len];
        stream.read_exact(&mut bytes).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    };
    let admission = read_value(&mut stream);
    assert_eq!(admission["Ready"]["version"], 3, "admission: {admission}");
    let request = serde_json::json!({
        "version": 3,
        "selection": {"provider": null, "model": null},
        "system_prompt": "",
        "question": "what does this do?",
        "ranges": [],
        "breadcrumb": "",
        "document": {"lines": ["fn alpha() {", "}"], "sections": []},
        "assembly": null,
        "logging": {"Directory": {"path": log_dir, "label": "identity-logs"}},
    });
    let bytes = serde_json::to_vec(&request).unwrap();
    stream
        .write_all(&(bytes.len() as u32).to_be_bytes())
        .unwrap();
    stream.write_all(&bytes).unwrap();
    let mut frames = Vec::new();
    loop {
        let frame = read_value(&mut stream);
        let done = frame["event"] == "Finished";
        frames.push(frame);
        if done {
            break;
        }
    }
    // Session closure is observable on the transport
    // itself: after Finished, the daemon ends the
    // connection (a read returns EOF), distinct from
    // the completion signal the Finished frame carries.
    let mut byte = [0u8; 1];
    assert_eq!(
        stream.read(&mut byte).unwrap(),
        0,
        "the connection closes after Finished"
    );
    let session_id = frames[0]["session_id"].as_str().unwrap().to_string();
    assert!(!session_id.is_empty());
    for frame in &frames {
        assert_eq!(frame["session_id"], session_id, "one session identity: {frame}");
        assert_eq!(
            frame["turn_id"],
            format!("{session_id}/1"),
            "one turn identity, distinct from the session identity: {frame}"
        );
    }
    // The daemon's session log for this ask: one session
    // directory, named with the same identity.
    let sessions: Vec<_> = std::fs::read_dir(&log_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(sessions.len(), 1, "one logged session: {sessions:?}");
    assert!(
        sessions[0].to_string_lossy().ends_with(&session_id),
        "log directory named with the session identity: {:?}",
        sessions[0]
    );
    let events = std::fs::read_to_string(sessions[0].join("events.jsonl")).unwrap();
    let records: Vec<serde_json::Value> = events
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for record in &records {
        assert_eq!(record["session_id"], session_id, "log record identity: {record}");
    }
    let turn_start = records
        .iter()
        .find(|r| r["kind"] == "turn_start")
        .expect("the turn is logged");
    assert_eq!(turn_start["turn_id"], 1, "the log numbers the same turn");
    let kinds: Vec<&str> = records.iter().map(|r| r["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds.first(), Some(&"session_start"));
    assert_eq!(kinds.last(), Some(&"session_end"), "session_end is last: {kinds:?}");
    assert_eq!(
        kinds.iter().filter(|k| **k == "session_end").count(),
        1,
        "session_end exactly once: {kinds:?}"
    );
}

/// PG3 execution-release bound, daemon level: a
/// provider that sends one chunk and goes silent
/// mid-stream, and a client that disconnects (the
/// daemon's cancel signal). The daemon must release
/// the execution slot — observable as a fresh
/// connection being admitted Ready instead of Busy —
/// within the documented bound (2 s; asserted at 5 s
/// for CI headroom), not at the transport's 600 s
/// global timeout as before the pump.
#[cfg(unix)]
#[test]
fn daemon_releases_execution_promptly_after_client_disconnect_mid_silence() {
    use std::io::Read as _;
    let release = Arc::new(AtomicBool::new(false));
    let stall = release.clone();
    let stub = start_scripted_stub_with(&[REPLY], move |_, stream, _| {
        // Headers and one chunk, then silence until
        // the test releases the socket.
        if stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            )
            .is_err()
            || stream.flush().is_err()
        {
            return false;
        }
        let stalled = std::time::Instant::now();
        while !stall.load(Ordering::SeqCst) && stalled.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        true
    });
    let home = daemon_fixture("daemon-release-bound", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
    // A client ask that will stall mid-stream.
    let mut client = home
        .base_command(Path::new(env!("CARGO_BIN_EXE_gev")))
        .args(["--backend", "daemon", "what is this?"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while stub.bodies().is_empty() {
        assert!(std::time::Instant::now() < deadline, "the ask reaches the provider");
        std::thread::sleep(Duration::from_millis(25));
    }
    // The chunk is consumed; the provider is silent now.
    std::thread::sleep(Duration::from_millis(300));
    let cancelled_at = std::time::Instant::now();
    client.kill().unwrap();
    let _ = client.wait();
    // Poll admission: Busy while the slot is held,
    // Ready once execution is released.
    let socket = daemon_socket_path(&home);
    let released_in = loop {
        let mut probe = std::os::unix::net::UnixStream::connect(&socket).unwrap();
        probe
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut header = [0u8; 4];
        probe.read_exact(&mut header).unwrap();
        let len = u32::from_be_bytes(header) as usize;
        let mut bytes = vec![0u8; len];
        probe.read_exact(&mut bytes).unwrap();
        let frame: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        if frame.get("Ready").is_some() {
            break cancelled_at.elapsed();
        }
        assert!(
            cancelled_at.elapsed() < Duration::from_secs(5),
            "execution must be released within the bound after the client disconnects"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    println!("client-disconnect-to-execution-release: {released_in:?}");
    release.store(true, Ordering::SeqCst);
}

/// PG3's other side: no receive timeout may terminate
/// a legitimate slow response. A provider that streams
/// its answer in chunks seconds apart completes
/// normally through the daemon.
#[test]
fn daemon_slow_stream_completes() {
    let stub = start_scripted_stub_with(&["Slow answer."], |_, stream, response| {
        // Split the scripted response at its SSE event
        // boundaries and drip it, seconds apart.
        let split = response.find("\r\n\r\n").unwrap() + 4;
        if stream.write_all(response[..split].as_bytes()).is_err() {
            return false;
        }
        let body = &response[split..];
        for chunk in body.split_inclusive("\n\n") {
            std::thread::sleep(Duration::from_millis(1200));
            if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                return false;
            }
        }
        true
    });
    let home = daemon_fixture("daemon-slow-stream", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
    let output = home.run(&["--backend", "daemon", "what is this?"]);
    assert!(output.status.success(), "slow ask succeeds: {}", stderr(&output));
    assert_eq!(stdout(&output), "Slow answer.\n");
    assert_eq!(stub.bodies().len(), 1);
}

#[test]
fn daemon_bypasses_proxy_for_local_provider_per_its_own_no_proxy() {
    // The daemon's NO_PROXY governs: a local provider is reached
    // directly even though the daemon's proxy points at a dead port
    // (any proxied attempt would fail), and the client's environment
    // (no proxy variables) is irrelevant either way.
    let stub = start_scripted_stub(&[REPLY]);
    let home = daemon_fixture("daemon-proxy-local", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start_with_env(
        &home,
        Path::new(env!("CARGO_BIN_EXE_gev")),
        &[
            ("HTTP_PROXY", "http://127.0.0.1:1"),
            ("http_proxy", "http://127.0.0.1:1"),
            ("NO_PROXY", "127.0.0.1"),
            ("no_proxy", "127.0.0.1"),
        ],
    );
    let output = home.run(&["--backend", "daemon", "ordinary question"]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    assert_eq!(stub.bodies().len(), 1, "the request went direct to the stub");
    assert_eq!(stub.dropped(), 0);
}

/// The daemon endpoint path for a fixture home, replicating the
/// production endpoint derivation exactly (config-root key, then
/// runtime-directory selection: XDG_RUNTIME_DIR when it is absolute,
/// a private directory — owned by the user, mode 0700 — and the
/// socket path fits; /tmp otherwise). Selection follows the
/// production rule, never socket existence: a client computes this
/// path before any daemon has created the socket.
#[cfg(unix)]
fn daemon_socket_path(home: &TempHome) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    let root = home.ai().parent().unwrap().canonicalize().unwrap();
    let key = &gev_ai::ailog::sha256_hex(root.as_os_str().as_bytes())[..24];
    let uid = unsafe { libc::geteuid() };
    let subdir = format!("gev-ai-{uid}");
    let socket = format!("{key}.sock");
    let private_dir = |path: &Path| {
        std::fs::symlink_metadata(path).is_ok_and(|meta| {
            meta.is_dir() && meta.uid() == uid && meta.mode() & 0o777 == 0o700
        })
    };
    let root = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|path| {
            path.is_absolute()
                && private_dir(path)
                && path.join(&subdir).join(&socket).as_os_str().len() < 104
        })
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    root.join(subdir).join(socket)
}

#[cfg(unix)]
fn write_json_frame(stream: &mut std::os::unix::net::UnixStream, value: &serde_json::Value) {
    use std::io::Write;
    let bytes = serde_json::to_vec(value).unwrap();
    stream
        .write_all(&(bytes.len() as u32).to_be_bytes())
        .unwrap();
    stream.write_all(&bytes).unwrap();
}

#[cfg(unix)]
fn read_json_frame(stream: &mut std::os::unix::net::UnixStream) -> serde_json::Value {
    use std::io::Read;
    let mut header = [0u8; 4];
    stream.read_exact(&mut header).unwrap();
    let len = u32::from_be_bytes(header) as usize;
    let mut bytes = vec![0u8; len];
    stream.read_exact(&mut bytes).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[cfg(unix)]
fn read_events_until_finished(
    stream: &mut std::os::unix::net::UnixStream,
) -> Vec<serde_json::Value> {
    let mut events = Vec::new();
    loop {
        let frame = read_json_frame(stream);
        let event = frame["event"].clone();
        let finished = event == serde_json::json!("Finished");
        events.push(event);
        if finished {
            return events;
        }
    }
}

#[cfg(unix)]
#[test]
fn daemon_refuses_a_version_1_request_frame_cleanly() {
    // G3/E1: a stale (version-1) client meeting a current daemon is
    // refused with a clean incompatibility failure — never silently
    // misread — and no provider request is made.
    let stub = start_scripted_stub(&[REPLY]);
    let home = daemon_fixture("daemon-stale-client", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
    let mut stream = std::os::unix::net::UnixStream::connect(daemon_socket_path(&home)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let admission = read_json_frame(&mut stream);
    assert_eq!(admission, serde_json::json!({"Ready": {"version": 3}}));
    write_json_frame(
        &mut stream,
        &serde_json::json!({
            "version": 1,
            "selection": {"provider": null, "model": null},
            "expected_config": "abc",
            "expected_proxy": "def",
            "question": "explain alpha",
            "initial_message": "the old client assembled this",
            "ranges": [],
            "breadcrumb": "",
            "document": {"lines": [], "sections": []},
            "logging": "Off",
        }),
    );
    let events = read_events_until_finished(&mut stream);
    assert!(
        events.iter().any(|e| {
            e["Failed"]
                .as_str()
                .is_some_and(|text| text.contains("incompatible AI daemon protocol version"))
        }),
        "a clean incompatibility refusal: {events:?}"
    );
    assert!(stub.bodies().is_empty(), "zero provider requests");
    assert_eq!(stub.dropped(), 0);
}

#[cfg(unix)]
#[test]
fn daemon_client_refuses_a_version_1_daemon_cleanly() {
    // G3/E1, the other direction: a current client meeting a stale
    // (version-1) daemon refuses at admission, cleanly, with zero
    // provider requests.
    let stub = start_scripted_stub(&[REPLY]);
    let home = daemon_fixture("daemon-stale-daemon", &stub, "auth = \"none\"");
    let path = daemon_socket_path(&home);
    // The runtime directory must be private (mode 0700), exactly as
    // the daemon itself creates it — a looser mode would make every
    // endpoint in it refuse as unsafe.
    {
        use std::os::unix::fs::DirBuilderExt;
        let dir = path.parent().unwrap();
        // Create with the private mode from the start (no window
        // where the directory exists with looser permissions), and
        // tolerate the daemon's own creation racing this test.
        match std::fs::DirBuilder::new().mode(0o700).create(dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => panic!("runtime dir: {error}"),
        }
    }
    let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
    let fake = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        write_json_frame(&mut stream, &serde_json::json!({"Ready": {"version": 1}}));
        // Keep the socket open briefly; the client must refuse on
        // the admission version alone.
        std::thread::sleep(Duration::from_millis(200));
    });
    let output = home.run(&["--backend", "daemon", "ordinary question"]);
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("incompatible AI daemon protocol version"),
        "a clean incompatibility refusal: {}",
        stderr(&output)
    );
    assert!(stub.bodies().is_empty(), "zero provider requests");
    let _ = fake.join();
    let _ = std::fs::remove_file(&path);
}

#[cfg(unix)]
#[test]
fn daemon_executes_the_request_system_prompt() {
    // G3/E1: the host system prompt is a request field; a non-default
    // prompt reaches the provider's system message through the
    // daemon's driver.
    let stub = start_scripted_stub(&[REPLY]);
    let home = daemon_fixture("daemon-prompt", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
    let mut stream = std::os::unix::net::UnixStream::connect(daemon_socket_path(&home)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let _admission = read_json_frame(&mut stream);
    write_json_frame(
        &mut stream,
        &serde_json::json!({
            "version": 3,
            "selection": {"provider": null, "model": null},
            "system_prompt": "HOST PROMPT PIN",
            "question": "ordinary question",
            "ranges": [],
            "breadcrumb": "",
            "document": {"lines": [], "sections": []},
            "assembly": null,
            "logging": "Off",
        }),
    );
    let events = read_events_until_finished(&mut stream);
    assert!(
        !events.iter().any(|e| e.get("Failed").is_some()),
        "no refusal: {events:?}"
    );
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0].contains("HOST PROMPT PIN"),
        "the host prompt reached the provider request: {}",
        bodies[0]
    );
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn daemon_preserves_find_matching_and_the_need_cap() {
    let find = "NEED: find needle";
    let line = "NEED: lines 1-1";
    let scripted = [find, line, line, line, line, REPLY];
    let replies = scripted.into_iter().chain(scripted).collect::<Vec<_>>();
    let stub = start_scripted_stub(&replies);
    let home = daemon_fixture("daemon-need-cap", &stub, "auth = \"none\"");
    let _daemon = DaemonChild::start(&home, Path::new(env!("CARGO_BIN_EXE_gev")));
    let input = b"needle needle\nNEEDLE\nlast row\n";
    for args in [
        ["question"].as_slice(),
        ["--backend", "daemon", "question"].as_slice(),
    ] {
        let output = home.run_stdin(args, input, &[]);
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert_eq!(stdout(&output), format!("{REPLY}\n"));
    }
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 12);
    assert_eq!(&bodies[..6], &bodies[6..]);
    let second: serde_json::Value = serde_json::from_str(&bodies[1]).unwrap();
    let fetched = second["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap();
    assert_eq!(fetched.lines().skip(1).collect::<Vec<_>>(), ["1: needle needle"]);
    assert!(bodies[5].contains("You have used all your fetches"));
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn daemon_refuses_concurrent_asks_and_cancels_on_client_exit() {
    let (partial_tx, partial_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    let stub = start_scripted_stub_with(&["partial answer", REPLY], move |index, stream, reply| {
        if index != 0 {
            return stream.write_all(reply.as_bytes()).is_ok();
        }
        let (partial, rest) = reply.split_once("\n\ndata: {\"choices\": []").unwrap();
        stream.write_all(partial.as_bytes()).unwrap();
        stream.write_all(b"\n\n").unwrap();
        partial_tx.send(()).unwrap();
        resume_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let _ = stream.write_all(b"data: {\"choices\": []");
        let _ = stream.write_all(rest.as_bytes());
        true
    });
    let home = daemon_fixture("daemon-cancel", &stub, "auth = \"none\"");
    let exe = Path::new(env!("CARGO_BIN_EXE_gev"));
    let _daemon = DaemonChild::start(&home, exe);
    let logs = home.root.join("cancel-logs");
    let mut active = DaemonChild(home.base_command(exe)
        .args(["--backend", "daemon", "--log", "first question"])
        .env("GEV_AI_LOG_DIR", &logs).stdin(Stdio::null()).stdout(Stdio::null())
        .stderr(Stdio::null()).spawn().unwrap());
    partial_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let busy = home.run(&["--backend", "daemon", "second question"]);
    assert_eq!(busy.status.code(), Some(1));
    assert!(stderr(&busy).contains("busy"), "{}", stderr(&busy));
    active.0.kill().unwrap();
    active.0.wait().unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(4);
    loop {
        if logged_events(&logs).iter().flatten().any(|event| {
            event["kind"] == "turn_end" && event["outcome"] == "cancelled"
        }) {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "turn never cancelled");
        std::thread::sleep(Duration::from_millis(20));
    }
    // PG3 contract: execution release follows the
    // worker, not the provider. The cancelled worker
    // returns within the release bound even though the
    // provider has not finished its response (resume
    // is still unsent), so a follow-up ask is admitted
    // — not refused busy — and waits on the provider;
    // it completes once the stub is resumed and serves
    // it. (Before PG3 the slot stayed busy until the
    // provider finished.)
    assert_eq!(stub.bodies().len(), 1);
    let mut next = home.base_command(exe)
        .args(["--backend", "daemon", "second question"])
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    std::thread::sleep(Duration::from_millis(750));
    assert!(
        next.try_wait().unwrap().is_none(),
        "the follow-up ask is admitted and waiting on the provider, not refused busy"
    );
    resume_tx.send(()).unwrap();
    let next = next.wait_with_output().unwrap();
    assert!(next.status.success(), "follow-up ask succeeds: {}", stderr(&next));
    assert_eq!(stdout(&next), format!("{REPLY}\n"));
    assert_eq!(stub.bodies().len(), 2);
    let events = logged_events(&logs).pop().unwrap();
    assert_eq!(events.last().unwrap()["kind"], "session_end");
    assert_eq!(events.iter().find(|event| event["kind"] == "request_end").unwrap()["outcome"], "cancelled");
}

#[test]
fn provider_and_model_overrides_are_invocation_local() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = two_provider_home("override", &stub);
    let before = home.config_bytes();
    let output = home.run(&["--provider", "Beta", "--model", "stub/custom-9", "a one-off question"]);
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    assert_eq!(stdout(&output), format!("{REPLY}\n"));
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0].contains("\"model\":\"stub/custom-9\""),
        "the stub saw the overridden model: {}",
        bodies[0]
    );
    assert_eq!(
        home.config_bytes(),
        before,
        "the override wrote no state: ai.toml/state.toml bytes are unchanged"
    );
    // A follow-up plain ask uses the standing
    // selection again — the override did not stick.
    let output = home.run(&["a standing question"]);
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    let bodies = stub.bodies();
    assert_eq!(bodies.len(), 2);
    assert!(
        bodies[1].contains("\"model\":\"stub/alpha-1\""),
        "the standing provider/model answered the next ask: {}",
        bodies[1]
    );
    assert_eq!(home.config_bytes(), before);
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn an_override_naming_a_blocked_provider_refuses() {
    // Bar 5: an override never lifts a removal
    // block and never falls back to the standing
    // provider — it refuses, with zero requests.
    let stub = start_scripted_stub(&[REPLY]);
    let home = TempHome::new("ovrblocked");
    let (ai, state) = (home.ai(), home.state());
    for name in ["Keeper", "Gone"] {
        let p = Provider {
            name: name.to_string(),
            base_url: stub.base_url.clone(),
            model: "stub/m".to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        };
        let outcome = gev_ai::manage::add_provider(&ai, &state, &p);
        assert!(matches!(
            outcome.definition,
            AddDefinition::Appended { .. } | AddDefinition::StoredInState { .. }
        ));
    }
    let outcome = gev_ai::manage::select_provider(&ai, &state, "Gone");
    assert!(matches!(outcome, gev_ai::manage::SelectOutcome::Landed { .. }));
    let outcome = gev_ai::manage::remove_provider(&ai, &state, "Gone", None);
    assert!(outcome.selection_blocked, "the removal records its block");

    let output = home.run(&["--provider", "Gone", "a question"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("blocked"),
        "stderr names the block: {}",
        stderr(&output)
    );
    assert!(
        stub.heads().is_empty(),
        "nothing was sent — no fallback to Keeper either"
    );
    assert_eq!(stub.dropped(), 0);
}

#[test]
fn an_override_naming_an_unknown_provider_refuses() {
    let stub = start_scripted_stub(&[REPLY]);
    let home = stored_home("ovrunknown", &stub);
    let output = home.run(&["--provider", "Nope", "a question"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("no provider named 'Nope'"),
        "stderr names the failure: {}",
        stderr(&output)
    );
    assert_eq!(stdout(&output), "");
    assert!(stub.heads().is_empty(), "nothing was sent");
    assert_eq!(stub.dropped(), 0);
}

// ---- Piped content is never a prompt answer ------

#[test]
fn piped_content_is_never_a_prompt_answer() {
    // Bar 8 / contract C10: the provider's stored
    // credential is ABSENT, so a terminal
    // invocation would be prompted for the key.
    // With stdin piped, the pipe's bytes — which
    // look exactly like a key — must NOT be
    // consumed as the answer: the invocation
    // refuses in the credential-absent class,
    // sends nothing, and stores nothing.
    let stub = start_scripted_stub(&[REPLY]);
    let home = TempHome::new("pipenoanswer");
    home.write_file_policy();
    let (ai, state) = (home.ai(), home.state());
    let id = gev_ai::manage::generate_credential_id(&ai, &state, "Cli Alpha");
    let provider = Provider {
        name: "Cli Alpha".to_string(),
        base_url: stub.base_url.clone(),
        model: "stub/alpha-1".to_string(),
        api_key_env: String::new(),
        auth: AuthMethod::Stored,
        credential: id,
    };
    let outcome = gev_ai::manage::add_provider(&ai, &state, &provider);
    assert!(matches!(
        outcome.definition,
        AddDefinition::Appended { .. } | AddDefinition::StoredInState { .. }
    ));
    // No setup_credential: the store holds nothing.
    let before = home.config_bytes();
    let output = home.run_stdin(&[], b"sk-piped-secret-12345", &[]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("stored credential is not in the credential store"),
        "the refusal is the credential-absent class: {}",
        stderr(&output)
    );
    assert!(stub.heads().is_empty(), "nothing was sent");
    // The piped secret was stored nowhere: no file
    // under the config home contains it, and the
    // persisted configuration is byte-identical.
    let cfg_dir = home.home.join(".config").join("gev");
    for entry in std::fs::read_dir(&cfg_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            let text = String::from_utf8_lossy(&std::fs::read(&path).unwrap()).into_owned();
            assert!(
                !text.contains("sk-piped-secret-12345"),
                "the pipe was not consumed as a credential: {}",
                path.display()
            );
        }
    }
    assert_eq!(home.config_bytes(), before);
    assert_eq!(stub.dropped(), 0);
}
