//! `gev` — the lightweight AI executable (A8a.1).
//!
//! The primary user-facing command: ask a question
//! from the shell, answered by the shared gev-ai
//! engine over the same provider configuration,
//! state and credential store the editor
//! (gev-editor) uses. This binary links gev-ai and
//! nothing else — no editor, no rrg library, no
//! tree-sitter, no ratatui/crossterm/syntect — so
//! there is no editor machinery here to initialise;
//! the boundary is the manifest, not discipline.
//!
//! A8a.1 scope (A8 plan R4, as corrected by Jojo
//! during this checkpoint — the `ask` verb is
//! REMOVED from the design): the one direct AI
//! invocation form, `gev "question"` (shape-checked
//! per R3.2 — the path-like guard has no override;
//! Jojo removed the `--` delimiter mechanism
//! entirely), plus `--help`, `--version`.
//! Document-free questions only.
//!
//! A8b follow-up (Jojo's directives): the ask is
//! unlogged by default — research logging is a
//! dedicated flag, `--log`, which attaches the
//! engine logger exactly as the editor does (same
//! directory resolution, same record machinery);
//! without it no logger exists and no log file is
//! ever created. And the CLI speaks with its OWN
//! system prompt — empty for now — never the
//! editor's document-protocol core: the session is
//! handed the CLI's prompt through gev-ai's
//! host-prompt substitution, and the editor's
//! `system_content` is neither used nor changed.
//!
//! A8b adds first-run authentication and setup:
//! from a clean configuration home (or a configured
//! provider whose credential is missing), the ask
//! runs the provider-driven setup dialogue FIRST —
//! the editor's A6g semantics in terminal form, over
//! the same gev-ai management and gevcard surfaces,
//! with no duplicated logic — and then answers the
//! original question in the same invocation. Setup
//! needs a terminal: with stdin/stderr not a TTY it
//! refuses by name and sends nothing.
//!
//! A8j binds `gev open` and `gev new` to the registered editor.
//! They share the native argv launcher used by `gev ext run`. The editor
//! manifest supplies each argv prefix and the child owns the terminal.
//!
//! A8e adds the configuration surface as
//! `gev model` — Jojo's simplification of the
//! plan's full `gev config` design: everything
//! under it is provider/model configuration, so
//! one word names it. Five forms (status, list,
//! use, add, rm, key — see the model section
//! below), all presentation over the same gev-ai
//! management operations the editor drives.
//! `gev config` is REMOVED entirely (no alias):
//! the route is a usage error pointing here.
//! Pipes and `--file` are A8f — those routes are
//! usage errors here that name their checkpoint,
//! never silent stubs.
//!
//! A8e follow-up (Jojo's hands-on corrections):
//! bare `gev model` on a real terminal opens an
//! interactive provider picker (the verbs stay
//! as the scriptable forms); the add flow asks
//! name → endpoint → key → model and NEVER asks
//! an auth type — a CLI-added provider is Stored
//! auth, the A6g ordinary default; and the
//! masked key entry renders one mask glyph per
//! character with a live cursor, bracketed paste
//! handled, so typed and pasted keys are visible
//! as they land (the value itself never is).
//!
//! A8f adds pipes and document context: piped
//! stdin is the question when no question
//! argument is given, and the document beside an
//! argument question; `--file <path>` makes a
//! file the document; `--provider`/`--model`
//! select for one invocation only (no state
//! writes). A document turn rides the shared
//! Session machinery over a SNAPSHOT of the
//! document — the bytes gev read at invocation
//! start, identified by their content hash —
//! and NEED fetches serve from that snapshot,
//! never from a re-read. Structure for a source
//! file comes from the `rrg` companion
//! SUBPROCESS (sibling-first discovery, one
//! `--json` invocation, hash-verified against
//! the snapshot — the contract is written down
//! in docs/archive/checkpoints/A8F-RECOVERY.md before the code); gev
//! never links rrg. Without rrg the turn degrades
//! to the plain document, announced on stderr.
//!
//! A8h adds command generation: `gev -c
//! "instruction"` prints ONE shell command for
//! the instruction and never executes it — there
//! is no code path from the generated text to a
//! shell; the text is printed, full stop. It has
//! its own CLI-owned system prompt (the command
//! prompt, naming the target shell dialect) and
//! rides the ask path wholesale — resolution, the
//! A8d freshness gate, invocation-local
//! overrides, the `--log` opt-in. The shell is
//! chosen by `--shell <name>` when given, else
//! detected from environment evidence (never
//! from the OS alone): on Windows the
//! `PSModulePath` footprints distinguish
//! PowerShell 7 from Windows PowerShell 5.1, with
//! `COMSPEC` → cmd behind them; on Unix the
//! `$SHELL` basename. No document context and no
//! pipes for `-c` in v1 — a content-bearing pipe
//! beside `-c` is a usage error. On a real
//! terminal the cleaned command is also copied
//! to the clipboard — on Windows through the
//! Win32 clipboard API, which reports real
//! success or failure; elsewhere through an
//! OSC 52 sequence on stderr, so stdout stays
//! the bare command even then. Off a terminal
//! (a pipe, a redirect, captured output) no
//! copy is attempted at all.
//!
//! Output contract: stdout carries ONLY the
//! committed Final answer (buffered — no streamed
//! deltas, no NEED protocol text); progress,
//! notices and errors go to stderr. Exit codes:
//! 0 success, 1 runtime failure (refusals, network),
//! 2 usage error, 130 interrupted.

mod daemon;
mod extensions;
mod session_driver;
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
mod update;

use std::ffi::OsString;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
#[cfg(any(windows, test))]
use std::time::Duration;

use gev_ai::client::{AiConfig, AiProviders, ModelInfo};
use gev_ai::retrieval::HostDocument;
use gev_ai::session::{Refusal, Session};
use session_driver::LogSetting;

const VERSION: &str = env!("CARGO_PKG_VERSION");

const HELP: &str = "\
gev — ask a question, answered by your configured AI provider

USAGE:
    gev \"question\"             ask
    … | gev \"question\"         piped text is the document (no question: the question)
    gev -c \"instruction\"       print a shell command for it
    gev -c \"…\" --shell <name>  in that shell's dialect
    gev --log \"question\"       ask, with research logging
    gev --file <path> \"…\"      ask about a file
    gev --provider <name> \"…\"  ask via one provider, this once
    gev --model <id> \"…\"       ask with one model, this once
    gev --serve-ai               serve daemon asks (the daemon resolves config itself, uses its own proxy env; restart it to pick up new settings)
    gev open <path>            open in the editor
    gev new <path>             create and edit a new file
    gev model                  provider and model settings
    gev ext                    extensions (see gev ext --help)
    gev --help | gev --version  show help or version
    gev --update | --rollback  install a verified release or restore the previous version

EXIT CODES: 0 success · 1 failure · 2 usage error · 130 interrupted
";

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    if args.first().is_none_or(|arg| arg != "--recover") {
        if let Err(error) = update::transaction::startup() {
            eprintln!("gev: {error}");
            std::process::exit(1);
        }
    }
    std::process::exit(run_invocation(&args, collect_piped_stdin));
}

// Called only after the AI route and its arguments have been validated.
fn collect_piped_stdin() -> Result<Option<String>, i32> {
    use std::io::IsTerminal;
    if std::io::stdin().is_terminal() {
        return Ok(None);
    }
    let mut buf = String::new();
    match std::io::Read::read_to_string(&mut std::io::stdin().lock(), &mut buf) {
        Ok(_) => Ok(Some(buf)),
        Err(e) => {
            eprintln!("gev: stdin could not be read: {e}");
            Err(1)
        }
    }
}

#[cfg(test)]
fn run(args: &[String]) -> i32 {
    run_with_stdin(args, None)
}

#[cfg(test)]
fn run_with_stdin(args: &[String], piped: Option<&str>) -> i32 {
    let args: Vec<_> = args.iter().map(OsString::from).collect();
    run_invocation(&args, || Ok(piped.map(str::to_owned)))
}

fn run_invocation(
    args: &[OsString],
    read_stdin: impl FnOnce() -> Result<Option<String>, i32>,
) -> i32 {
    let first = args.first().and_then(|arg| arg.to_str());
    match first {
        Some("--help" | "-h") if args.len() == 1 => {
            print!("{HELP}");
            return 0;
        }
        Some("--version") if args.len() == 1 => {
            println!("gev {VERSION}");
            return 0;
        }
        Some("--serve-ai") => {
            if args.len() != 1 {
                eprintln!("Usage: gev --serve-ai");
                return 2;
            }
            return daemon::serve().map_or_else(daemon::report_error, |()| 0);
        }
        Some(action @ ("--update" | "--rollback")) => {
            if args.len() != 1 {
                eprintln!("Usage: gev {action}");
                return 2;
            }
            #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
            return update::run(action == "--rollback");
            #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
            {
                eprintln!("gev: no update packages for this platform");
                return 1;
            }
        }
        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        Some("--recover") => {
            if args.len() != 1 {
                eprintln!("Usage: gev --recover");
                return 2;
            }
            return update::transaction::recover();
        }
        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        Some("--managed-install") => return update::transaction::install_command(&args[1..]),
        Some(command @ ("open" | "new")) => {
            return extensions::run_registered("gev-editor", command, &args[1..]);
        }
        Some("model") => return model(&text_args(&args[1..])),
        Some("config") => {
            eprintln!(
                "gev: `gev config` is not a command — provider and model \
                 settings live under `gev model` (see `gev model --help`)"
            );
            return 2;
        }
        Some("ext") => return extensions::run(&args[1..]),
        _ => {}
    }
    if let Some(alias) = first {
        if let Some(code) = extensions::run_alias(alias, &args[1..]) {
            return code;
        }
    }
    ai_route(&text_args(args), read_stdin)
}

fn text_args(args: &[OsString]) -> Vec<String> {
    args.iter().map(|arg| arg.to_string_lossy().into_owned()).collect()
}

// ---- The ask route's grammar (A8f) ---------------
//
// The ask flags lead the question: `--log` (no
// value), `--file <path>`, `--provider <name>`,
// `--model <id>`, in any order, each at most
// meaningful once (a repeat's last value wins).
// The first non-flag token starts the question;
// every remaining token joins it, and a `--` token
// among them is a usage error — flags never appear
// inside a question. Parsing is pure (no I/O), so
// the whole grammar is unit-pinnable; the route
// then applies the path-like guard to the question
// tokens exactly as the pre-A8f grammar did, and
// resolves piped stdin.

struct AskArgs {
    log: bool,
    file: Option<String>,
    provider: Option<String>,
    model: Option<String>,
    /// The question tokens, when any were given.
    /// `None` — flags only, or no arguments at
    /// all — leaves the question to piped stdin.
    question_tokens: Option<Vec<String>>,
}

#[derive(Debug)]
enum AskParseError {
    /// A leading `--` token that is not an ask
    /// flag (this is also where a bare `--` lands:
    /// the delimiter mechanism does not exist).
    UnknownFlag(String),
    /// A value flag with no value after it (or
    /// another flag where its value belongs).
    MissingValue(&'static str),
    /// A `--` token after the question started.
    FlagInQuestion(String),
    /// A `--shell` value that is not a supported
    /// shell name (A8h).
    UnknownShell(String),
    /// A token in the `-c` form that is neither
    /// the instruction nor a flag (A8h).
    ExtraArgument(String),
    /// A flag that belongs to the ask form used
    /// with `-c` (A8h): `--file`.
    NotWithCommand(&'static str),
}

impl AskParseError {
    fn render(&self) -> String {
        match self {
            AskParseError::UnknownFlag(flag) => {
                format!("gev: unknown flag {flag} (see `gev --help`)\n")
            }
            AskParseError::MissingValue(flag) => {
                format!("gev: {flag} needs a value (see `gev --help`)\n")
            }
            AskParseError::FlagInQuestion(flag) => format!(
                "gev: flags must lead the question — {flag} comes after \
                 it started (see `gev --help`)\n"
            ),
            AskParseError::UnknownShell(name) => format!(
                "gev: unknown shell '{name}' — supported shells: \
                 {SUPPORTED_SHELLS} (see `gev --help`)\n"
            ),
            AskParseError::ExtraArgument(token) => format!(
                "gev: unexpected argument {token} — `gev -c` takes \
                 exactly one instruction (see `gev --help`)\n"
            ),
            AskParseError::NotWithCommand(flag) => format!(
                "gev: {flag} does not apply to `gev -c` (see `gev --help`)\n"
            ),
        }
    }
}

fn parse_ask_args(args: &[String]) -> Result<AskArgs, AskParseError> {
    let mut parsed = AskArgs {
        log: false,
        file: None,
        provider: None,
        model: None,
        question_tokens: None,
    };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--log" => {
                parsed.log = true;
                i += 1;
            }
            "--file" | "--provider" | "--model" => {
                // The error names the flag as a
                // literal, not the borrowed token.
                let flag: &'static str = match arg {
                    "--file" => "--file",
                    "--provider" => "--provider",
                    _ => "--model",
                };
                let value = match args.get(i + 1) {
                    Some(value) if !value.starts_with("--") => value.clone(),
                    _ => return Err(AskParseError::MissingValue(flag)),
                };
                match arg {
                    "--file" => parsed.file = Some(value),
                    "--provider" => parsed.provider = Some(value),
                    _ => parsed.model = Some(value),
                }
                i += 2;
            }
            _ if arg.starts_with("--") => {
                return Err(AskParseError::UnknownFlag(arg.to_string()));
            }
            _ => break,
        }
    }
    let rest = &args[i..];
    if !rest.is_empty() {
        if let Some(flag) = rest.iter().find(|a| a.starts_with("--")) {
            return Err(AskParseError::FlagInQuestion(flag.clone()));
        }
        parsed.question_tokens = Some(rest.to_vec());
    }
    Ok(parsed)
}

// ---- Command generation (A8h) -------------------
//
// `gev -c "instruction"` prints ONE shell command
// for the instruction. Generation only: the text
// is printed, never executed — this module has no
// path from a model's reply to a shell. The form
// rides the ask path (resolution, the A8d
// freshness gate, invocation-local overrides,
// credential rules, the `--log` opt-in) with its
// own CLI-owned system prompt naming the target
// shell dialect.
//
// Grammar: `-c` is found while the leading ask
// flags are still being scanned (`--log`,
// `--provider`, `--model`, `--shell` may precede
// it); `-c` takes exactly one instruction token;
// after it, only flags may follow (`--shell`
// commonly rides there: `gev -c "…" --shell
// pwsh`). A `-c` appearing after a question token
// is just question text — the ask route owns it.

/// The supported `--shell` names, spelled as the
/// usage error lists them.
const SUPPORTED_SHELLS: &str = "powershell, pwsh, cmd, bash, sh, zsh, fish";

/// A shell dialect the command prompt can target.
/// Windows PowerShell 5.1 and PowerShell 7 are
/// distinct dialects (Jojo's shell ruling): their
/// syntax genuinely differs (`&&` chaining parses
/// in 7 and not in 5.1), so neither detection nor
/// `--shell` may blur them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShellDialect {
    PowerShell51,
    PowerShell7,
    Cmd,
    Bash,
    Sh,
    Zsh,
    Fish,
}

impl ShellDialect {
    /// The dialect's name as the generation
    /// prompt and the progress line speak it.
    /// Family-level, never an invented minor
    /// version: the exact version is not
    /// env-reliable, so the prompt names the
    /// dialect that decides the syntax.
    fn prompt_name(self) -> &'static str {
        match self {
            ShellDialect::PowerShell51 => "Windows PowerShell 5.1",
            ShellDialect::PowerShell7 => "PowerShell 7",
            ShellDialect::Cmd => "cmd",
            ShellDialect::Bash => "bash",
            ShellDialect::Sh => "sh",
            ShellDialect::Zsh => "zsh",
            ShellDialect::Fish => "fish",
        }
    }

    /// The family whose broadly-compatible syntax
    /// the prompt asks for when the dialect rests
    /// on the fallback rather than evidence.
    fn family_name(self) -> &'static str {
        match self {
            ShellDialect::PowerShell51 | ShellDialect::PowerShell7 => "PowerShell",
            ShellDialect::Cmd => "cmd",
            ShellDialect::Bash => "bash",
            ShellDialect::Sh => "POSIX sh",
            ShellDialect::Zsh => "zsh",
            ShellDialect::Fish => "fish",
        }
    }
}

/// How the invocation's shell was chosen: an
/// explicit `--shell` always wins; a recognised
/// immediate parent process names it next; then
/// detection reads environment evidence; the
/// fallback is the platform family with no
/// evidence behind it, and is named as a
/// fallback wherever the choice is shown. Each
/// basis is distinguishable wherever the choice
/// is reported (the progress line), so a wrong
/// answer is always visible as what it is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShellBasis {
    Explicit,
    Parent,
    Detected,
    Fallback,
}

/// Parse a `--shell` name. `powershell` is the
/// 5.1 dialect and `pwsh` is the 7 dialect —
/// the distinction is the ruling's whole point.
fn parse_shell_dialect(name: &str) -> Option<ShellDialect> {
    match name {
        "powershell" => Some(ShellDialect::PowerShell51),
        "pwsh" => Some(ShellDialect::PowerShell7),
        "cmd" => Some(ShellDialect::Cmd),
        "bash" => Some(ShellDialect::Bash),
        "sh" => Some(ShellDialect::Sh),
        "zsh" => Some(ShellDialect::Zsh),
        "fish" => Some(ShellDialect::Fish),
        _ => None,
    }
}

/// Detect the shell from environment evidence —
/// env inspection only: no process-tree walking,
/// no spawning a shell to ask it. The shell is
/// never inferred from the OS alone; `windows`
/// only decides WHICH evidence to read.
///
/// Windows: `PSModulePath` is set by the
/// PowerShell host that launched this process,
/// and its entries carry the dialect's footprint
/// — a `PowerShell\7` component or the per-user
/// `PowerShell\Modules` layout is pwsh 7; a
/// `WindowsPowerShell` component is 5.1. (The
/// per-user check keys on `\powershell\modules`
/// with its leading separator: the 5.1 path's
/// `WindowsPowerShell\Modules` contains the
/// substring `powershell\modules` but never
/// `\powershell\modules`.) Neither footprint →
/// `COMSPEC` names cmd. No evidence at all → the
/// family fallback (Windows PowerShell 5.1),
/// reported as a fallback.
///
/// Unix: the `$SHELL` basename, for the named
/// shells; anything else (or nothing) → the sh
/// fallback, reported as a fallback.
fn detect_shell(
    get: &dyn Fn(&str) -> Option<String>,
    windows: bool,
) -> (ShellDialect, ShellBasis) {
    if windows {
        if let Some(modules) = get("PSModulePath") {
            let entries: Vec<String> = modules
                .split(';')
                .map(|e| e.to_lowercase().replace('/', "\\"))
                .collect();
            if entries
                .iter()
                .any(|e| e.contains("powershell\\7") || e.contains("\\powershell\\modules"))
            {
                return (ShellDialect::PowerShell7, ShellBasis::Detected);
            }
            if entries.iter().any(|e| e.contains("windowspowershell")) {
                return (ShellDialect::PowerShell51, ShellBasis::Detected);
            }
        }
        if get("COMSPEC").is_some() {
            return (ShellDialect::Cmd, ShellBasis::Detected);
        }
        (ShellDialect::PowerShell51, ShellBasis::Fallback)
    } else {
        if let Some(shell) = get("SHELL") {
            let base = shell.rsplit('/').next().unwrap_or("");
            let dialect = match base {
                "bash" => Some(ShellDialect::Bash),
                "zsh" => Some(ShellDialect::Zsh),
                "fish" => Some(ShellDialect::Fish),
                "sh" => Some(ShellDialect::Sh),
                _ => None,
            };
            if let Some(dialect) = dialect {
                return (dialect, ShellBasis::Detected);
            }
        }
        (ShellDialect::Sh, ShellBasis::Fallback)
    }
}

/// An environment read for detection, in the
/// shape `detect_shell` consumes.
fn env_string(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Map an executable file name to the shell
/// dialect it names, for the parent-process
/// layer. The name is normalised — any directory
/// part dropped, lowercased, one `.exe` suffix
/// stripped — and matched against the recognised
/// shells. Anything else (terminal hosts, IDEs,
/// other tools, init) is unrecognised: None, and
/// the layer stays silent.
fn shell_dialect_for_parent_name(name: &str) -> Option<ShellDialect> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let lowered = base.to_lowercase();
    let base = lowered.strip_suffix(".exe").unwrap_or(&lowered);
    match base {
        "pwsh" => Some(ShellDialect::PowerShell7),
        "powershell" => Some(ShellDialect::PowerShell51),
        "bash" => Some(ShellDialect::Bash),
        "cmd" => Some(ShellDialect::Cmd),
        "zsh" => Some(ShellDialect::Zsh),
        "fish" => Some(ShellDialect::Fish),
        // Debian's /bin/sh resolves to the dash
        // binary, so the exe name is dash, not sh.
        "sh" | "dash" => Some(ShellDialect::Sh),
        _ => None,
    }
}

/// Map a parent chain — the immediate parent's
/// exe name first, then its parent's — to the
/// shell dialect the chain names. The immediate
/// parent decides, with ONE exception: a cmd
/// parent may only be the host of a `.cmd`
/// launcher (the managed installs' `gev-dev.cmd`
/// is one), in which case the shell that invoked
/// the launcher is the next process up, and a
/// recognised shell there wins over cmd. A cmd
/// parent whose own parent is unrecognised (an
/// interactive cmd under Explorer or a terminal)
/// or another cmd stays cmd — the walk is one
/// step, for cmd only, and never continues past
/// the step it took.
fn shell_dialect_for_parent_chain(names: &[String]) -> Option<ShellDialect> {
    let first = shell_dialect_for_parent_name(names.first()?)?;
    if first != ShellDialect::Cmd {
        return Some(first);
    }
    match names.get(1) {
        Some(name) => shell_dialect_for_parent_name(name).or(Some(ShellDialect::Cmd)),
        None => Some(ShellDialect::Cmd),
    }
}

/// The shell named by the parent process, when
/// that parent is a recognised shell. Layer 2
/// of the `-c` shell precedence (Jojo's
/// approval, 2026-12-08): explicit `--shell`,
/// then the parent, then env detection, then
/// the platform fallback. The parent is
/// inspected, not walked — with the single
/// cmd-host exception in
/// `shell_dialect_for_parent_chain` (Jojo's
/// approval, 2026-12-11, for the launcher-shim
/// finding): a cmd parent steps once to its own
/// parent, because the managed installs launch
/// gev through a `.cmd` shim that interposes
/// cmd.exe between the user's shell and gev.
/// Every failure (parent gone, snapshot or read
/// failure, no permission, unrecognised name) is
/// None and the env layer decides instead;
/// detection can never make `-c` fail.
fn parent_shell() -> Option<ShellDialect> {
    shell_dialect_for_parent_chain(&parent_exe_names())
}

/// The parent chain's executable file names —
/// the immediate parent first, then its parent —
/// as many as can be determined (0–2 entries).
///
/// Windows: ONE ToolHelp snapshot — every
/// entry's pid, parent pid and name from the
/// same point-in-time view, so no second lookup
/// can race a reused pid; no handle to any
/// process is opened (a protected process's
/// name is still readable from the snapshot).
/// Linux: std-only /proc. Everywhere else —
/// macOS included, by Jojo's ruling (env
/// detection only there until a native route is
/// verified): an empty chain.
#[cfg(windows)]
fn parent_exe_names() -> Vec<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };

    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot.is_null() || snapshot == INVALID_HANDLE_VALUE {
            return Vec::new();
        }
        let result = (|| {
            let me = std::process::id();
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut procs: Vec<(u32, u32, String)> = Vec::new();
            if Process32FirstW(snapshot, &mut entry) != 0 {
                loop {
                    procs.push((
                        entry.th32ProcessID,
                        entry.th32ParentProcessID,
                        wide_exe_name(&entry.szExeFile),
                    ));
                    if Process32NextW(snapshot, &mut entry) == 0 {
                        break;
                    }
                }
            }
            // Resolved AFTER the pass, not matched
            // on the fly: an entry normally
            // precedes its children in the
            // snapshot (it was created first), so
            // the chain is followed once every pid
            // is known. A process that has already
            // exited is simply absent and ends the
            // chain there.
            let mut chain = Vec::new();
            let mut at = procs.iter().find(|(pid, _, _)| *pid == me);
            for _ in 0..2 {
                let Some((_, parent_pid, _)) = at else {
                    break;
                };
                let Some(parent) = procs.iter().find(|(pid, _, _)| pid == parent_pid) else {
                    break;
                };
                chain.push(parent.2.clone());
                at = Some(parent);
            }
            chain
        })();
        CloseHandle(snapshot);
        result
    }
}

/// `szExeFile` is a fixed [u16; 260] buffer,
/// NUL-terminated.
#[cfg(windows)]
fn wide_exe_name(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

/// A process's parent pid from its /proc stat.
/// The comm field is parenthesised and may
/// contain spaces or parens, so the fields
/// after the LAST ')' are the safe parse:
/// state, then ppid.
#[cfg(target_os = "linux")]
fn proc_parent_pid(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after = stat.rsplit(')').next()?;
    let mut fields = after.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

#[cfg(target_os = "linux")]
fn parent_exe_names() -> Vec<String> {
    // read_link fails when a process is gone or
    // not ours to inspect — either ends the
    // chain there (fall through), by design.
    let mut chain = Vec::new();
    let mut at = std::process::id();
    for _ in 0..2 {
        let Some(ppid) = proc_parent_pid(at) else {
            break;
        };
        let Ok(target) = std::fs::read_link(format!("/proc/{ppid}/exe")) else {
            break;
        };
        let Some(name) = target.file_name() else {
            break;
        };
        chain.push(name.to_string_lossy().into_owned());
        at = ppid;
    }
    chain
}

#[cfg(not(any(windows, target_os = "linux")))]
fn parent_exe_names() -> Vec<String> {
    Vec::new()
}

/// The `-c` shell precedence, composed over its
/// evidence sources (Jojo's approval,
/// 2026-12-08): an explicit `--shell` always
/// wins; a recognised immediate parent names the
/// shell next — the process that actually
/// launched gev, which environment inheritance
/// can misdescribe in BOTH nesting directions
/// (pwsh→bash inherits the pwsh footprint;
/// bash→pwsh inherits $SHELL); env detection
/// follows; the platform fallback is
/// `detect_shell`'s own last resort.
fn resolve_command_shell(
    explicit: Option<ShellDialect>,
    parent: Option<ShellDialect>,
    get: &dyn Fn(&str) -> Option<String>,
    windows: bool,
) -> (ShellDialect, ShellBasis) {
    if let Some(dialect) = explicit {
        return (dialect, ShellBasis::Explicit);
    }
    if let Some(dialect) = parent {
        return (dialect, ShellBasis::Parent);
    }
    detect_shell(get, windows)
}

/// The CLI's command-generation system prompt —
/// its own constant, separate from the blank ask
/// prompt and from the editor's prompts. It names
/// the target dialect; on the fallback basis it
/// additionally asks for the family's
/// broadly-compatible syntax, since no exact
/// dialect was established.
fn command_system_prompt(dialect: ShellDialect, basis: ShellBasis) -> String {
    let name = dialect.prompt_name();
    let mut prompt = format!(
        "You are a shell command generator. The user's shell is {name}. \
         Reply with exactly one command, in {name} syntax, that does what \
         the instruction asks. Output the command and nothing else: no \
         Markdown code fences, no explanation, no comments, nothing \
         before or after the command."
    );
    if basis == ShellBasis::Fallback {
        prompt.push_str(&format!(
            " The exact shell could not be determined, so use broadly \
             compatible {} syntax and avoid version-specific features.",
            dialect.family_name()
        ));
    }
    prompt
}

/// The tag names whose blocks count as the
/// model's reasoning, not its command (follow-up
/// 4, adopted from aichat's cleaner via Hana's
/// A8h reference): the two spellings reasoning
/// models emit inline, matched case-insensitively.
const THINK_TAG_NAMES: [&str; 2] = ["think", "thinking"];

/// If a think opening tag starts at byte `i` of
/// `bytes` — `<name`, a name from
/// THINK_TAG_NAMES (ASCII case-insensitive),
/// followed by `>`, whitespace, `/` or the end of
/// the input — return the tag name's length.
/// Byte scanning is safe here: the tag syntax is
/// pure ASCII, and no byte of a multi-byte UTF-8
/// character can equal one of those ASCII bytes.
fn think_open_tag_at(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) != Some(&b'<') || bytes.get(i + 1) == Some(&b'/') {
        return None;
    }
    let rest = &bytes[i + 1..];
    for name in THINK_TAG_NAMES {
        let name = name.as_bytes();
        if rest.len() >= name.len() && rest[..name.len()].eq_ignore_ascii_case(name) {
            match rest.get(name.len()) {
                None => return Some(name.len()),
                Some(&b) if b == b'>' || b == b'/' || b.is_ascii_whitespace() => {
                    return Some(name.len());
                }
                _ => {}
            }
        }
    }
    None
}

/// Find the end of the first think closing tag at
/// or after byte `from` — `</name`, optional
/// whitespace, then `>` — returning the index
/// just past that `>`. Either recognised name
/// closes a block: reasoning ends at the first
/// close tag, whatever spelling opened it.
fn think_close_tag_end(bytes: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 1 < bytes.len() {
        if bytes[i] == b'<' && bytes[i + 1] == b'/' {
            let rest = &bytes[i + 2..];
            for name in THINK_TAG_NAMES {
                let name = name.as_bytes();
                if rest.len() >= name.len() && rest[..name.len()].eq_ignore_ascii_case(name) {
                    let mut j = i + 2 + name.len();
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if bytes.get(j) == Some(&b'>') {
                        return Some(j + 1);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Remove every think block from the reply
/// (follow-up 4): a paired block goes whole,
/// fences and all; a tag that never closes takes
/// the rest of the reply with it — a reply that
/// opens a think block and never leaves it is all
/// reasoning and no command. A self-closing tag
/// (`<think/>`) has no block and only the tag
/// goes. Hand-rolled scanning, no regex: the rule
/// stays small, deterministic and auditable, in
/// the codebase's style. Deliberately naive in
/// one recorded way (the A8h cleaner is defensive,
/// not a parser): a command whose literal text
/// contains a think tag loses everything from
/// that tag on, exactly as a fenced command block
/// inside reasoning is lost with the block.
fn strip_think_blocks(answer: &str) -> String {
    let bytes = answer.as_bytes();
    let mut out = String::with_capacity(answer.len());
    let mut segment = 0;
    let mut i = 0;
    while i < bytes.len() {
        if think_open_tag_at(bytes, i).is_some() {
            // The opening tag runs to its `>`; no
            // `>` at all means the tag itself is
            // the tail of the reply.
            let Some(gt) = bytes[i..].iter().position(|&b| b == b'>') else {
                out.push_str(&answer[segment..i]);
                return out;
            };
            let tag_end = i + gt + 1;
            out.push_str(&answer[segment..i]);
            if bytes[tag_end - 2] == b'/' {
                // Self-closing: nothing follows it
                // that belongs to a block.
                segment = tag_end;
                i = tag_end;
                continue;
            }
            match think_close_tag_end(bytes, tag_end) {
                Some(end) => {
                    segment = end;
                    i = end;
                }
                None => return out,
            }
        } else {
            i += 1;
        }
    }
    out.push_str(&answer[segment..]);
    out
}

/// The model's reply, made printable as the
/// command, in the pinned order (follow-up 4):
/// think blocks stripped first (see
/// `strip_think_blocks`), the result trimmed,
/// ONE surrounding Markdown fence stripped when
/// the model disobeyed the prompt and wrapped
/// its answer anyway (defensive; the fence's
/// language-tag line goes with it), and a final
/// trim. Anything else is verbatim. The result
/// may be EMPTY — an empty reply, or one that
/// was only reasoning, only whitespace or only a
/// fence — and the caller treats that as a
/// generation failure, never as a command.
fn clean_command_output(answer: &str) -> String {
    let stripped = strip_think_blocks(answer);
    let text = stripped.trim();
    if text.len() >= 6 && text.starts_with("```") && text.ends_with("```") {
        let inner = &text[3..text.len() - 3];
        let inner = match inner.find('\n') {
            Some(idx) => &inner[idx + 1..],
            None => inner,
        };
        return inner.trim().to_string();
    }
    text.to_string()
}

// ---- Clipboard copy for `-c` (A8h follow-ups 2+3) -
//
// After a successful `-c`, the cleaned command is
// ALSO copied to the clipboard, so the user can
// paste it at their prompt instead of re-typing or
// mouse-copying it. The mechanism is the platform's
// own, behind the prompt seam, and the seam reports
// whether the copy succeeded:
//
// - Windows (follow-up 3): the Win32 clipboard API
//   directly (`windows_set_clipboard_text` below).
//   Follow-up 2 shipped OSC 52 everywhere, and
//   Jojo's hands-on found its structural limit on
//   Windows: mintty (Git Bash) gates remote
//   clipboard writes behind its own setting
//   (default off), so the sequence was emitted, the
//   note claimed the copy, and the clipboard never
//   changed — OSC 52 is fire-and-forget and cannot
//   tell. The API call either sets the clipboard
//   or says it didn't, so on Windows the success
//   note is printed only when the copy landed.
// - Everywhere else (follow-up 2, unchanged): an
//   OSC 52 sequence on stderr — the mechanism the
//   editor uses for its panel and edit-selection
//   copies (tui/src/clipboard.rs), framed byte for
//   byte the same. There the seam's success means
//   the sequence was emitted, nothing more; a
//   terminal that ignores OSC 52 (or gates it
//   behind a setting) simply keeps the
//   pre-follow-up behaviour, with the command
//   still on stdout.
//
// The success semantics therefore differ by
// platform — confirmed on Windows, emitted
// elsewhere — stated plainly rather than papered
// over. The encoder below is a small duplicate of
// the editor's, deliberately: gev-cli does not
// depend on the editor crate (the lightweight
// boundary), and gev-ai hosts no such helper. It
// compiles only where OSC 52 is the mechanism.

#[cfg(not(windows))]
const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode bytes as standard base64, including
/// padding — the editor's encoder, mirrored.
#[cfg(not(windows))]
fn base64_encode(bytes: &[u8]) -> String {
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        encoded.push(BASE64_ALPHABET[(triple >> 18) as usize & 0x3f] as char);
        encoded.push(BASE64_ALPHABET[(triple >> 12) as usize & 0x3f] as char);
        encoded.push(if chunk.len() > 1 {
            BASE64_ALPHABET[(triple >> 6) as usize & 0x3f] as char
        } else {
            '='
        });
        encoded.push(if chunk.len() > 2 {
            BASE64_ALPHABET[triple as usize & 0x3f] as char
        } else {
            '='
        });
    }
    encoded
}

/// Build the OSC 52 clipboard sequence for `text`.
#[cfg(not(windows))]
fn osc52_sequence(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64_encode(text.as_bytes()))
}

/// The platform's clipboard copy, behind one
/// function (the parent-detection shape: cfg
/// variants, one contract). Returns whether the
/// copy succeeded — on Windows, that the API set
/// the clipboard; elsewhere, that the OSC 52
/// sequence was written to stderr, emission being
/// the only success that mechanism can report.
#[cfg(windows)]
fn platform_clipboard_copy(text: &str) -> bool {
    windows_set_clipboard_text(text)
}

/// The platform's clipboard copy: the OSC 52
/// sequence on stderr, never on stdout, so stdout
/// stays exactly the command even on a terminal.
#[cfg(not(windows))]
fn platform_clipboard_copy(text: &str) -> bool {
    let sequence = osc52_sequence(text);
    std::io::stderr().write_all(sequence.as_bytes()).is_ok()
        && std::io::stderr().flush().is_ok()
}

/// Set the Windows clipboard's text through the
/// Win32 clipboard API, per its contract: open,
/// empty, hand over ONE moveable global block
/// holding the text as UTF-16 with its
/// terminating NUL under CF_UNICODETEXT, close on
/// every path. A successful SetClipboardData
/// transfers the block's ownership to the system
/// (it must NOT be freed here); a failed one
/// leaves the block ours to free. OpenClipboard
/// fails while another process holds the
/// clipboard open, so the open carries a small
/// bounded retry — 5 attempts, 50 ms apart, is
/// the whole policy.
#[cfg(windows)]
fn windows_set_clipboard_text(text: &str) -> bool {
    use windows_sys::Win32::Foundation::GlobalFree;
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
    };
    use windows_sys::Win32::System::Memory::{
        GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
    };

    // CF_UNICODETEXT (13): UTF-16, NUL-terminated.
    // (windows-sys types the named constant under
    // Ole as a u16 format id, while SetClipboardData
    // takes the plain u32 — the value is named here
    // rather than pulling the Ole surface for it.)
    const CF_UNICODETEXT: u32 = 13;
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = units.len() * std::mem::size_of::<u16>();

    unsafe {
        let mut opened = false;
        for attempt in 0..5 {
            if OpenClipboard(std::ptr::null_mut()) != 0 {
                opened = true;
                break;
            }
            if attempt < 4 {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        if !opened {
            return false;
        }
        let result = (|| {
            if EmptyClipboard() == 0 {
                return false;
            }
            let block = GlobalAlloc(GMEM_MOVEABLE, byte_len);
            if block.is_null() {
                return false;
            }
            let locked = GlobalLock(block);
            if locked.is_null() {
                GlobalFree(block);
                return false;
            }
            std::ptr::copy_nonoverlapping(units.as_ptr(), locked as *mut u16, units.len());
            GlobalUnlock(block);
            if SetClipboardData(CF_UNICODETEXT, block).is_null() {
                GlobalFree(block);
                return false;
            }
            true
        })();
        CloseClipboard();
        result
    }
}

/// Copy the generated command to the clipboard,
/// through the prompt seam, and report the
/// outcome honestly: the success note appears
/// only when the seam reports the copy landed;
/// on failure a distinct note says so, and the
/// run still exits 0 — the command itself is
/// already on stdout and the copy is an adjunct.
/// Only over the real terminal: a pipe, a file
/// redirect or captured output attempts nothing,
/// notes nothing, and stdout stays exactly the
/// command. `-c` only: no other flow calls this.
fn copy_command_to_clipboard(prompt: &mut dyn Prompt, text: &str) {
    if !prompt.is_terminal() {
        return;
    }
    if prompt.copy_to_clipboard(text) {
        prompt.note("gev: copied to clipboard");
    } else {
        prompt.note("gev: could not copy to clipboard — the command is printed above");
    }
}

/// The `-c` form, fully parsed: the instruction,
/// the shell name as given (validated during the
/// parse), and the ask flags it composes with.
struct CommandArgs {
    log: bool,
    shell: Option<ShellDialect>,
    selection: Selection,
    instruction: String,
}

/// Find and parse the `-c` form. `None` — no
/// `-c` stands in the leading-flag region — is
/// the ask route's signal to proceed as an ask;
/// `Some` carries the command form's parse, or
/// the usage error it failed with.
fn parse_command_args(args: &[String]) -> Option<Result<CommandArgs, AskParseError>> {
    let mut log = false;
    let mut has_file = false;
    let mut shell: Option<String> = None;
    let mut selection = Selection::default();
    // A question token or unknown flag ends the leading -c scan. Scan
    // past --file to reject a later -c before falling back to the ask parser.
    let mut i = 0;
    loop {
        let arg = args.get(i)?.as_str();
        match arg {
            "-c" => {
                if has_file {
                    return Some(Err(AskParseError::NotWithCommand("--file")));
                }
                break;
            }
            "--file" => {
                match args.get(i + 1).map(String::as_str) {
                    Some("-c") => return Some(Err(AskParseError::NotWithCommand("--file"))),
                    Some(value) if !value.starts_with("--") => {}
                    _ => return None,
                }
                has_file = true;
                i += 2;
            }
            "--log" => {
                log = true;
                i += 1;
            }
            "--provider" | "--model" | "--shell" => {
                let flag: &'static str = match arg {
                    "--provider" => "--provider",
                    "--model" => "--model",
                    _ => "--shell",
                };
                let value = match args.get(i + 1) {
                    Some(value) if !value.starts_with("--") => value.clone(),
                    _ => return Some(Err(AskParseError::MissingValue(flag))),
                };
                match arg {
                    "--provider" => selection.provider = Some(value),
                    "--model" => selection.model = Some(value),
                    _ => shell = Some(value),
                }
                i += 2;
            }
            _ => return None,
        }
    }
    // Phase 2: the instruction is the one token
    // after `-c`.
    let instruction = match args.get(i + 1) {
        Some(value) if !value.starts_with("--") => value.clone(),
        _ => return Some(Err(AskParseError::MissingValue("-c"))),
    };
    // Phase 3: only flags may follow the
    // instruction.
    let mut j = i + 2;
    while j < args.len() {
        let arg = args[j].as_str();
        match arg {
            "--log" => {
                log = true;
                j += 1;
            }
            "--provider" | "--model" | "--shell" => {
                let flag: &'static str = match arg {
                    "--provider" => "--provider",
                    "--model" => "--model",
                    _ => "--shell",
                };
                let value = match args.get(j + 1) {
                    Some(value) if !value.starts_with("--") => value.clone(),
                    _ => return Some(Err(AskParseError::MissingValue(flag))),
                };
                match arg {
                    "--provider" => selection.provider = Some(value),
                    "--model" => selection.model = Some(value),
                    _ => shell = Some(value),
                }
                j += 2;
            }
            "--file" => return Some(Err(AskParseError::NotWithCommand("--file"))),
            _ if arg.starts_with("--") => {
                return Some(Err(AskParseError::UnknownFlag(arg.to_string())));
            }
            _ => return Some(Err(AskParseError::ExtraArgument(arg.to_string()))),
        }
    }
    // The shell name is validated here, in the
    // parse, so an unknown name is a usage error
    // before any configuration is loaded.
    let shell = match shell {
        Some(name) => match parse_shell_dialect(&name) {
            Some(dialect) => Some(dialect),
            None => return Some(Err(AskParseError::UnknownShell(name))),
        },
        None => None,
    };
    Some(Ok(CommandArgs {
        log,
        shell,
        selection,
        instruction,
    }))
}

/// The command route: resolve the shell by the
/// precedence (explicit `--shell` over the
/// immediate parent over env detection over the
/// platform fallback), refuse a piped document
/// (v1 has no document context for `-c`), and run
/// the generation. Piped stdin is refused only
/// when it carries content — a whitespace-only
/// pipe is no input at all, the ask route's own
/// rule. The parent is only inspected when no
/// explicit shell was given: its answer could
/// not matter then.
fn command_route(parsed: CommandArgs, piped: Option<&str>) -> i32 {
    if piped.filter(|text| !text.trim().is_empty()).is_some() {
        eprintln!(
            "gev: piped stdin does not apply to `gev -c` — the \
             instruction is its argument (see `gev --help`)"
        );
        return 2;
    }
    let (dialect, basis) = resolve_command_shell(
        parsed.shell,
        if parsed.shell.is_none() {
            parent_shell()
        } else {
            None
        },
        &env_string,
        cfg!(windows),
    );
    command(&CommandSpec {
        instruction: parsed.instruction,
        selection: parsed.selection,
        log: parsed.log,
        dialect,
        basis,
    })
}

/// One command generation, fully specified: the
/// instruction, the invocation-local selection,
/// the log flag, and the resolved shell with its
/// basis.
struct CommandSpec {
    instruction: String,
    selection: Selection,
    log: bool,
    dialect: ShellDialect,
    basis: ShellBasis,
}

fn command(spec: &CommandSpec) -> i32 {
    let mut prompt = TerminalPrompt::new();
    command_with_prompt(spec, &mut prompt)
}

/// `command` over a given prompt seam — the
/// shape the in-process flow tests drive. The
/// ask's own spine, unchanged: configuration
/// resolution in `prepare`, the A8d freshness
/// gate at the dispatch boundary, then the turn
/// — a bare turn (no document) whose reply is
/// cleaned and printed. The generated text goes
/// to stdout (and, over a real terminal, to the
/// clipboard by the platform's mechanism — the
/// A8h follow-up-2/3 copy); nothing in this path
/// executes it.
fn command_with_prompt(spec: &CommandSpec, prompt: &mut dyn Prompt) -> i32 {
    let Some(ai_path) = gev_ai::paths::config_file_path_with(&env_get, "ai.toml") else {
        eprintln!(
            "gev: no configuration directory could be resolved (no home \
             directory), so no provider configuration can be loaded"
        );
        return 1;
    };
    let state_path: Option<PathBuf> =
        gev_ai::paths::config_file_path_with(&env_get, "state.toml");
    let (cfg, store, log_dir_cfg) =
        match prepare(prompt, &ai_path, state_path.as_deref(), &spec.selection) {
            Ok(triple) => triple,
            Err(code) => return code,
        };
    match dispatch_command_after_prepare(
        &Turn::bare(&spec.instruction),
        &cfg,
        store,
        log_dir_cfg.as_deref(),
        spec.log,
        &ai_path,
        state_path.as_deref(),
        &spec.selection,
        spec.dialect,
        spec.basis,
    ) {
        Ok(answer) => emit_command(&answer, prompt),
        Err(code) => code,
    }
}

/// The `-c` run's last step: the committed reply,
/// cleaned, becomes the printed command — or the
/// run fails. A reply that cleans down to NOTHING
/// (empty, whitespace only, fence only, or think
/// blocks only) is a named generation failure
/// (follow-up 4, aichat's rule via Hana's
/// reference): the note names it, the exit code is
/// 1, stdout stays empty and no clipboard copy is
/// attempted — where the pre-follow-up code
/// printed a bare newline, copied the empty string
/// and exited 0 as if a command had been
/// generated. A real command prints to stdout,
/// then copies over a real terminal (see
/// copy_command_to_clipboard), and exits 0.
fn emit_command(answer: &str, prompt: &mut dyn Prompt) -> i32 {
    let text = clean_command_output(answer);
    if text.is_empty() {
        prompt.note("gev: the model returned no command");
        return 1;
    }
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    let _ = lock.write_all(text.as_bytes());
    let _ = lock.write_all(b"\n");
    let _ = lock.flush();
    drop(lock);
    // The clipboard copy rides AFTER the stdout
    // write, and only over a real terminal (see
    // copy_command_to_clipboard).
    copy_command_to_clipboard(prompt, &text);
    0
}

/// The command form's dispatch boundary: the
/// same A8d pre-dispatch freshness check as the
/// ask's, then the turn under the command prompt
/// and its own progress line (the shell and its
/// basis, named on stderr — the dialect the user
/// is about to read is never a surprise).
fn dispatch_command_after_prepare(
    turn: &Turn,
    cfg: &AiConfig,
    store: Option<Store>,
    log_dir_cfg: Option<&str>,
    log: bool,
    ai_path: &Path,
    state_path: Option<&Path>,
    sel: &Selection,
    dialect: ShellDialect,
    basis: ShellBasis,
) -> Result<String, i32> {
    verify_fresh_before_dispatch(ai_path, state_path, cfg, sel)?;
    let announce = match basis {
        ShellBasis::Fallback => {
            format!("gev: generating command ({}, fallback)…", dialect.prompt_name())
        }
        ShellBasis::Parent => format!(
            "gev: generating command ({}, from parent shell)…",
            dialect.prompt_name()
        ),
        _ => format!("gev: generating command ({})…", dialect.prompt_name()),
    };
    run_turn(
        turn,
        cfg,
        store,
        log_dir_cfg,
        log,
        &announce,
        &command_system_prompt(dialect, basis),
    )
}

/// The ask route: parse, guard, resolve stdin,
/// and run the ask. Stdin's two roles (A8f,
/// plan §3): with no question argument, piped
/// text IS the question; beside an argument
/// question, piped text is the turn's document.
/// Whitespace-only piped text is no input at all.
/// `--file` and a content-bearing pipe are two
/// document sources for one turn — refused as
/// ambiguous, a usage error, before anything is
/// read or sent. Read piped text only after validating the argv grammar.
fn ai_route(
    args: &[String],
    read_stdin: impl FnOnce() -> Result<Option<String>, i32>,
) -> i32 {
    let (backend, args) = match args {
        [flag, value, rest @ ..] if flag == "--backend" => match value.as_str() {
            "embedded" => (daemon::Backend::Embedded, rest),
            "daemon" => (daemon::Backend::Daemon, rest),
            _ => {
                eprintln!("gev: --backend expects embedded or daemon");
                return 2;
            }
        },
        [flag] if flag == "--backend" => {
            eprintln!("gev: --backend expects embedded or daemon");
            return 2;
        }
        _ => (daemon::Backend::Embedded, args),
    };
    if let Some(command) = parse_command_args(args) {
        if backend == daemon::Backend::Daemon {
            eprintln!("gev: --backend daemon does not apply to `gev -c`");
            return 2;
        }
        return match command {
            Ok(parsed) => match read_stdin() {
                Ok(piped) => command_route(parsed, piped.as_deref()),
                Err(code) => code,
            },
            Err(err) => {
                eprint!("{}", err.render());
                2
            }
        };
    }
    let parsed = match parse_ask_args(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprint!("{}", err.render());
            return 2;
        }
    };
    if let Some(tokens) = &parsed.question_tokens {
        if let Some(input) = path_like_input(tokens) {
            eprintln!(
                "gev: {input} looks like a file path — open it with \
                 `gev open <path>`"
            );
            return 2;
        }
    }
    let piped = match read_stdin() {
        Ok(piped) => piped,
        Err(code) => return code,
    };
    let piped = piped.as_deref();
    let piped_text = piped.filter(|text| !text.trim().is_empty());
    if parsed.file.is_some() && piped_text.is_some() {
        eprintln!(
            "gev: --file and piped stdin cannot both supply the document \
             — use one or the other (see `gev --help`)"
        );
        return 2;
    }
    let (question, stdin_context) = match (&parsed.question_tokens, &piped_text) {
        (Some(tokens), _) => (tokens.join(" "), piped_text.map(|t| t.to_string())),
        (None, Some(text)) => (text.trim().to_string(), None),
        (None, None) => {
            eprint!("{HELP}");
            return 2;
        }
    };
    ask(&AskSpec {
        question,
        stdin_context,
        file: parsed.file,
        selection: Selection {
            provider: parsed.provider,
            model: parsed.model,
        },
        log: parsed.log,
        backend,
    })
}

// ---- The path-like rejection (R3.2) --------------
//
// Local and pure: no config load, no network. A
// mistyped path must never become a paid API
// request, and there is no implicit editor routing
// for it to fall into instead.

/// File extensions the outline support recognises,
/// kept as a small local list in this package
/// (Jojo's A8a.1 note: gev does NOT take an rrg
/// dependency to share this list).
const KNOWN_EXTENSIONS: &[&str] = &[
    "rs", "go", "py", "js", "mjs", "cjs", "ts", "tsx", "jsx", "c", "h", "cc", "cpp", "cxx",
    "hpp", "java", "rb", "php", "swift", "kt", "kts", "scala", "sh", "bash", "zsh", "ps1",
    "html", "htm", "css", "scss", "less", "md", "markdown", "toml", "json", "yaml", "yml",
    "xml", "lua", "pl", "r", "sql", "hs", "ml", "ex", "exs", "erl", "clj", "dart", "vue",
    "svelte", "zig", "cs", "fs", "fsx", "vb", "bat", "cmd",
];

fn token_is_path_like(token: &str) -> bool {
    if token.contains('/') || token.contains('\\') {
        return true;
    }
    if let Some(ext) = Path::new(token)
        .extension()
        .and_then(|e| e.to_str())
    {
        if KNOWN_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) {
            return true;
        }
    }
    Path::new(token).exists()
}

/// The input to name in the rejection message,
/// when the implicit-ask tokens are path-like:
/// a single path-like token, or the two-path-token
/// shape (first AND second tokens path-like).
fn path_like_input(tokens: &[String]) -> Option<String> {
    match tokens.len() {
        0 => None,
        1 => {
            if token_is_path_like(&tokens[0]) {
                Some(tokens[0].clone())
            } else {
                None
            }
        }
        _ => {
            if token_is_path_like(&tokens[0]) && token_is_path_like(&tokens[1]) {
                Some(format!("{} {}", tokens[0], tokens[1]))
            } else {
                None
            }
        }
    }
}

// ---- Optional rrg discovery ----------------------

fn rrg_file_name() -> String {
    format!("rrg{}", std::env::consts::EXE_SUFFIX)
}

fn locate_rrg_from(exe_dir: Option<&Path>, path_var: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let name = rrg_file_name();
    exe_dir
        .into_iter()
        .map(Path::to_owned)
        .chain(path_var.into_iter().flat_map(std::env::split_paths))
        .map(|dir| dir.join(&name))
        .find(|candidate| candidate.is_file())
}

fn locate_rrg() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    locate_rrg_from(
        exe.as_deref().and_then(Path::parent),
        std::env::var_os("PATH").as_deref(),
    )
}

// ---- The model surface (A8e) ---------------------
//
// `gev model` — provider and model settings, the
// CLI's whole configuration surface. Jojo's
// simplification of the A8 plan's §5.2 `gev
// config`: everything under that word was
// provider/model configuration, so one word names
// it, and the surface is exactly five forms —
// status (bare), list, use, add, rm, key. The
// fuller design's edit/test/credential verbs were
// dropped deliberately: rm + add covers edit, and
// discovery at add time plus the first real
// question covers test.
//
// Presentation only, by the programme's standing
// rule: every read resolves through the ONE
// assembly (AiProviders::load_from +
// merged_with_state / resolve_for_use over the
// checked slice), and every write goes through
// the shared manage/state transactions the editor
// drives — add_provider, select_provider,
// remove_provider, setup_credential (via the A8b
// flow's store_key_with_consent) and the
// SetAiModel state op. Nothing here edits ai.toml
// or state.toml directly, so the other host's
// state fields and removal blocks are preserved
// by construction. No secret value is ever
// printed: status and list show credential
// REFERENCES and resolution classes, never keys.

const MODEL_HELP: &str = "\
gev model — provider and model settings

USAGE:
    gev model                   open the provider picker (terminal)
                                or show the current provider (piped)
    gev model list              list providers and their models
    gev model use <name> [model]
                                switch to a provider (and set its model)
    gev model add               add a provider, interactively
    gev model rm <name>         remove a provider
    gev model key <name>        set a provider's stored key
";

fn model(args: &[String]) -> i32 {
    let mut prompt = TerminalPrompt::new();
    let paths = gev_ai::paths::config_file_path_with(&env_get, "ai.toml").map(|ai| {
        let state = gev_ai::paths::config_file_path_with(&env_get, "state.toml");
        (ai, state)
    });
    model_command(
        args,
        &mut prompt,
        paths.as_ref().map(|(ai, state)| (ai.as_path(), state.as_deref())),
    )
}

/// The `gev model` route: shape first — help and
/// usage errors are decided without consulting any
/// path, so a malformed invocation is a usage error
/// in every environment — then the verb over the
/// resolved configuration paths. Split from `model`
/// so the verbs are testable in-process over staged
/// homes, through the same Prompt seam as the setup
/// flow.
fn model_command(
    args: &[String],
    prompt: &mut dyn Prompt,
    paths: Option<(&Path, Option<&Path>)>,
) -> i32 {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        print!("{MODEL_HELP}");
        return 0;
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Verb {
        Status,
        List,
        Use,
        Add,
        Rm,
        Key,
    }
    let verb = match args.first().map(String::as_str) {
        None => Verb::Status,
        Some("list") if args.len() == 1 => Verb::List,
        Some("use") if (2..=3).contains(&args.len()) => Verb::Use,
        Some("add") if args.len() == 1 => Verb::Add,
        Some("rm") if args.len() == 2 => Verb::Rm,
        Some("key") if args.len() == 2 => Verb::Key,
        _ => {
            eprint!("{MODEL_HELP}");
            return 2;
        }
    };
    // A name or model value is never a flag: a
    // `--` token in the argument positions is a
    // malformed invocation, not a provider name.
    if args.iter().skip(1).any(|a| a.starts_with("--")) {
        eprint!("{MODEL_HELP}");
        return 2;
    }
    let Some((ai_path, state_path)) = paths else {
        eprintln!(
            "gev: no configuration directory could be resolved (no home \
             directory), so no provider configuration can be loaded"
        );
        return 1;
    };
    match verb {
        // Bare `gev model`: the interactive picker
        // over a real terminal (A8e follow-up);
        // the plain status report everywhere else
        // (pipes, scripts, tests).
        Verb::Status => {
            if prompt.is_terminal() && ai_path.exists() {
                model_picker(prompt, ai_path, state_path)
            } else {
                model_status(prompt, ai_path, state_path)
            }
        }
        Verb::List => model_list(prompt, ai_path, state_path),
        Verb::Use => model_use(
            prompt,
            ai_path,
            state_path,
            &args[1],
            args.get(2).map(String::as_str),
        ),
        Verb::Add => model_add(prompt, ai_path, state_path),
        Verb::Rm => model_rm(prompt, ai_path, state_path, &args[1]),
        Verb::Key => model_key(prompt, ai_path, state_path, &args[1]),
    }
}

/// The checked fresh slice read for the model
/// verbs — the A7f.2 S3 discipline this host
/// already applies in `prepare`: an absent file is
/// the empty slice (the truth); anything
/// unreadable or unparseable fails closed with the
/// refusal announced. A verb that reports or
/// changes security-relevant state never works
/// over a slice it could not actually read.
fn checked_slice(
    prompt: &mut dyn Prompt,
    state_path: Option<&Path>,
) -> Result<gev_ai::aistate::AiSlice, i32> {
    match state_path {
        Some(path) => match gev_ai::aistate::load_from_path_checked(path) {
            Ok(slice) => Ok(slice),
            Err(reason) => {
                prompt.note(&format!(
                    "gev: the AI state file at {} could not be read reliably \
                     ({reason}); fix or remove the file, or open gev-editor.",
                    path.display()
                ));
                Err(1)
            }
        },
        None => Ok(gev_ai::aistate::AiSlice::default()),
    }
}

fn no_config_note(prompt: &mut dyn Prompt, ai_path: &Path) {
    prompt.note(&format!(
        "gev: no provider is configured yet (no ai.toml at {}). Add one \
         with `gev model add`, or ask a question in a terminal and gev \
         will walk you through first-run setup.",
        ai_path.display()
    ));
}

/// `gev model` — the current provider, model and
/// authentication state, resolved through the one
/// assembly. (The endpoint is deliberately NOT
/// printed: Jojo's amendment 2 — the URL is messy
/// in a status report; name, model and auth state
/// are the report.) Read-only: the report is data
/// and goes to stdout; a blocked selection reports
/// as blocked and exits 1 (the configuration
/// cannot send as it stands).
fn model_status(prompt: &mut dyn Prompt, ai_path: &Path, state_path: Option<&Path>) -> i32 {
    if !ai_path.exists() {
        no_config_note(prompt, ai_path);
        return 1;
    }
    let slice = match checked_slice(prompt, state_path) {
        Ok(slice) => slice,
        Err(code) => return code,
    };
    let providers = AiProviders::load_from(ai_path);
    let cfg = providers.resolve_for_use(&slice);
    if let Some(block) = &cfg.selection_block {
        println!("provider: {} (blocked)", block.provider_name);
        println!("reason:   {}", block.reason);
        prompt.note(
            "gev: repair the provider, or select another with `gev model use <name>`.",
        );
        return 1;
    }
    println!("provider: {}", cfg.provider_name);
    println!(
        "model:    {}",
        if cfg.model.trim().is_empty() {
            "(no model chosen)"
        } else {
            &cfg.model
        }
    );
    // The authentication state, in the resolver's
    // own classes. Only a stored provider consults
    // the store; env and none resolve from the
    // definition and the environment alone.
    let store = if cfg.auth == gev_ai::client::AuthMethod::Stored {
        match install_store(ai_path) {
            Ok(store) => store,
            Err(e) => {
                println!("auth:     stored (credential {})", cfg.credential);
                prompt.note(&format!(
                    "gev: the credential store policy could not be loaded: {e}"
                ));
                return 1;
            }
        }
    } else {
        None
    };
    let resolution = gev_ai::client::resolve_key_live(&cfg, store_ref(store.as_ref()));
    use gev_ai::client::KeyResolution;
    let auth_state = match cfg.auth {
        gev_ai::client::AuthMethod::Stored => format!(
            "stored (credential {}) — {}",
            cfg.credential,
            key_resolution_text(resolution)
        ),
        gev_ai::client::AuthMethod::Env => match resolution {
            KeyResolution::Key(_) => format!("env — {} is set", cfg.api_key_env),
            KeyResolution::Missing => {
                format!("env — {} is not set", cfg.api_key_env)
            }
            _ => "env — no key is sent".to_string(),
        },
        gev_ai::client::AuthMethod::None => "none — no key is sent".to_string(),
    };
    println!("auth:     {auth_state}");
    0
}

/// `gev model list` — every provider in the
/// effective set (file definitions plus the
/// state's fallback definitions, through the one
/// assembly) with its effective model and auth
/// method; the current provider is marked `*`.
/// Read-only, stdout. Entries the parser rejected
/// are shown as `!` lines in the parser's own
/// wording — a rejected provider never silently
/// vanishes from the report.
fn model_list(prompt: &mut dyn Prompt, ai_path: &Path, state_path: Option<&Path>) -> i32 {
    if !ai_path.exists() {
        no_config_note(prompt, ai_path);
        return 1;
    }
    let slice = match checked_slice(prompt, state_path) {
        Ok(slice) => slice,
        Err(code) => return code,
    };
    let file = AiProviders::load_from(ai_path);
    let merged = file.merged_with_state(&slice);
    let cfg = file.resolve_for_use(&slice);
    let current: Option<&str> = if cfg.selection_block.is_some() {
        None
    } else {
        Some(cfg.provider_name.as_str())
    };
    println!("providers:");
    for p in &merged.list {
        let marker = if Some(p.name.as_str()) == current { "*" } else { " " };
        let model = slice
            .model_for(&p.name)
            .filter(|m| !m.trim().is_empty())
            .unwrap_or(p.model.as_str());
        let model = if model.trim().is_empty() {
            "(no model chosen)"
        } else {
            model
        };
        println!(
            "  {marker} {} — model {model} — auth {}",
            p.name,
            p.auth.as_str()
        );
    }
    if let Some(block) = &cfg.selection_block {
        println!(
            "  ! {} is the selected provider but is blocked: {}",
            block.provider_name, block.reason
        );
    }
    for err in &file.auth_errors {
        println!("  ! {err}");
    }
    0
}

/// `gev model use <name> [model]` — make a
/// provider current through the management
/// layer's explicit selection (the A6 semantics:
/// the pick moves, and a removal block recorded
/// against THAT name lifts in the same
/// transaction — name-scoped, exactly as
/// `select_provider` defines it). The optional
/// model rides the shared state transaction as a
/// SetAiModel op — the same op the ask's model
/// step persists its pick through (a model
/// selection is not a provider selection, and the
/// management layer keeps the two apart by
/// design).
fn model_use(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
    name: &str,
    model: Option<&str>,
) -> i32 {
    if !ai_path.exists() {
        no_config_note(prompt, ai_path);
        return 1;
    }
    let Some(state_path) = state_path else {
        prompt.note(
            "gev: no state file location could be resolved, so the selection \
             cannot be saved.",
        );
        return 1;
    };
    let slice = match checked_slice(prompt, Some(state_path)) {
        Ok(slice) => slice,
        Err(code) => return code,
    };
    let merged = AiProviders::load_from(ai_path).merged_with_state(&slice);
    if !merged.list.iter().any(|p| p.name == name) {
        prompt.note(&format!(
            "gev: no provider named '{name}' — see `gev model list`."
        ));
        return 1;
    }
    use gev_ai::manage::SelectOutcome;
    match gev_ai::manage::select_provider(ai_path, state_path, name) {
        SelectOutcome::Landed { lifted_block, .. } => {
            if lifted_block {
                prompt.note(&format!(
                    "gev: '{name}' is now the current provider — and the \
                     removal block recorded against it is lifted by this \
                     explicit selection."
                ));
            } else {
                prompt.note(&format!("gev: '{name}' is now the current provider."));
            }
        }
        SelectOutcome::Pending { .. } => {
            prompt.note(
                "gev: the selection could not be written just now — another \
                 gev process is writing the state file. Nothing was \
                 changed; run it again.",
            );
            return 1;
        }
        SelectOutcome::Failed(failure) => {
            prompt.note(&format!("gev: the selection could not be saved: {failure}"));
            return 1;
        }
    }
    if let Some(model) = model {
        let ops = [gev_ai::aistate::AiStateOp::SetAiModel {
            provider: name.to_string(),
            model: model.to_string(),
        }];
        if let Err(e) = gev_ai::aistate::transact_state(
            state_path,
            &gev_ai::persist::TransactOpts::default(),
            &ops,
        ) {
            prompt.note(&format!(
                "gev: '{name}' is selected, but the model choice could not \
                 be saved: {e}"
            ));
            return 1;
        }
        prompt.note(&format!("gev: model {model} remembered for {name}."));
    }
    0
}

/// `gev model rm <name>` — remove a provider
/// through the management layer's removal, with
/// the A6 disclosure reported whole: what stands
/// under the name now, whether a block was
/// recorded, and the credential's fate (a removal
/// NEVER deletes a credential — it reports it
/// still-referenced or orphaned, and the orphan
/// stays stored until an explicit deletion).
fn model_rm(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
    name: &str,
) -> i32 {
    if !ai_path.exists() {
        no_config_note(prompt, ai_path);
        return 1;
    }
    let Some(state_path) = state_path else {
        prompt.note(
            "gev: no state file location could be resolved, so the removal \
             cannot be recorded.",
        );
        return 1;
    };
    // The definition as it stands, captured before
    // the removal: the credential-fate report names
    // the reference, which the removal outcome
    // itself does not carry.
    let slice = gev_ai::aistate::load_from_path(state_path);
    let merged = AiProviders::load_from(ai_path).merged_with_state(&slice);
    let Some(provider) = merged.list.iter().find(|p| p.name == name) else {
        prompt.note(&format!(
            "gev: no provider named '{name}' — nothing was removed. See \
             `gev model list`."
        ));
        return 1;
    };
    let credential = provider.credential.clone();
    let outcome = gev_ai::manage::remove_provider(ai_path, state_path, name, None);
    use gev_ai::manage::{CredentialFate, EffectiveAftermath, RemoveDefinition};
    match outcome.definition {
        RemoveDefinition::Removed { home, .. } => {
            prompt.note(&format!(
                "gev: provider '{name}' removed (its definition lived in {home})."
            ));
        }
        RemoveDefinition::AlreadyApplied => {
            prompt.note(&format!(
                "gev: provider '{name}' is already absent — nothing was removed."
            ));
            return 1;
        }
        RemoveDefinition::NotFound { present_in } => {
            let where_ = present_in
                .map(|h| format!(" — it is defined in {h}"))
                .unwrap_or_default();
            prompt.note(&format!("gev: provider '{name}' was not removed{where_}."));
            return 1;
        }
        RemoveDefinition::Unmanaged { reason, .. } => {
            prompt.note(&format!(
                "gev: provider '{name}' could not be removed automatically: \
                 {reason} It still exists — edit ai.toml by hand to remove it."
            ));
            return 1;
        }
        RemoveDefinition::Failed(failure) => {
            prompt.note(&format!("gev: the removal failed: {failure}"));
            return 1;
        }
    }
    if let Some(backup) = &outcome.state_backup {
        prompt.note(&format!(
            "gev: the state file was malformed and was backed up to {} \
             before the removal proceeded.",
            backup.display()
        ));
    }
    if outcome.pick_cleared {
        prompt.note(
            "gev: it was the current provider; the selection was cleared with it.",
        );
    }
    if let Some(aftermath) = &outcome.aftermath {
        match aftermath {
            EffectiveAftermath::NoEffectiveChange => {}
            EffectiveAftermath::NameVacated => {
                prompt.note(&format!(
                    "gev: no other definition stands under the name '{name}' now."
                ));
            }
            EffectiveAftermath::Promoted { base_url, .. } => {
                prompt.note(&format!(
                    "gev: a different definition now stands under '{name}' \
                     ({base_url}) — that is where sends to that name would go."
                ));
            }
            EffectiveAftermath::DefaultRestored => {
                prompt.note(
                    "gev: the provider set is empty now — the built-in \
                     default (OpenRouter) stands in, as on a fresh install.",
                );
            }
        }
    }
    if outcome.selection_blocked {
        prompt.note(&format!(
            "gev: a block was recorded against '{name}': sends under that \
             name refuse until a provider is explicitly selected (`gev \
             model use <name>`)."
        ));
    }
    match &outcome.credential {
        CredentialFate::NotApplicable => {}
        CredentialFate::StillReferenced { by } => {
            prompt.note(&format!(
                "gev: the credential {credential} is still referenced by {} \
                 — it was NOT deleted.",
                by.join(", ")
            ));
        }
        CredentialFate::Orphaned => {
            prompt.note(&format!(
                "gev: the credential {credential} is no longer referenced \
                 by any provider. It remains stored — a removal never \
                 deletes a credential; delete it explicitly in gev-editor \
                 if you want it gone."
            ));
        }
    }
    0
}

/// `gev model key <name>` — set or replace a
/// stored provider's key: the masked prompt and
/// the management layer's setup wrapper, under
/// the established consent rules (the A8b flow's
/// `store_key_with_consent`, shared verbatim).
/// An env or keyless provider has no stored key
/// to set and is refused in plain terms — gev
/// never converts a provider's auth method on
/// its own.
fn model_key(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
    name: &str,
) -> i32 {
    if !prompt.interactive() {
        prompt.note(&format!(
            "gev: setting a key needs a terminal — the key is typed with \
             input hidden. Run `gev model key {name}` in a terminal. \
             Nothing was stored."
        ));
        return 1;
    }
    if !ai_path.exists() {
        no_config_note(prompt, ai_path);
        return 1;
    }
    let slice = match checked_slice(prompt, state_path) {
        Ok(slice) => slice,
        Err(code) => return code,
    };
    let merged = AiProviders::load_from(ai_path).merged_with_state(&slice);
    let Some(provider) = merged.list.iter().find(|p| p.name == name) else {
        prompt.note(&format!(
            "gev: no provider named '{name}' — see `gev model list`."
        ));
        return 1;
    };
    let provider = provider.clone();
    match provider.auth {
        gev_ai::client::AuthMethod::Stored => {}
        gev_ai::client::AuthMethod::Env => {
            prompt.note(&format!(
                "gev: '{name}' reads its key from the environment variable \
                 {} — there is no stored key to set. Set that variable in \
                 your shell instead.",
                provider.api_key_env
            ));
            return 1;
        }
        gev_ai::client::AuthMethod::None => {
            prompt.note(&format!(
                "gev: '{name}' sends no key — there is no stored key to set."
            ));
            return 1;
        }
    }
    let cfg = gev_ai::client::config_for(
        &provider,
        None,
        "",
        gev_ai::client::ContextPolicy::default(),
    );
    prompt.note(&format!(
        "gev: enter the new API key for '{name}' ({}). It is stored under \
         the credential {}, replacing any key already there.",
        provider.base_url, provider.credential
    ));
    let Some(key) = prompt.secret("API key (input hidden): ") else {
        prompt.note("gev: no key entered — nothing was stored.");
        return 1;
    };
    if key.is_empty() {
        prompt.note("gev: no key entered — nothing was stored.");
        return 1;
    }
    match store_key_with_consent(prompt, ai_path, &cfg, &key) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

/// `gev model add` — add a provider interactively.
/// The flow is the A8b first-run custom flow's
/// components, invoked on demand: name → endpoint
/// → the masked key prompt → discovery and the
/// model pick — with the definition saved through
/// the management layer's add (which also selects
/// the new provider, the editor's add semantics).
/// There is NO auth-type question (A8e follow-up,
/// Jojo's amendment: the CLI never asks auth
/// type): a provider added here is Stored auth —
/// the A6g ordinary default — with a generated
/// credential id, and the key lands through
/// `store_key_with_consent`, inside which the
/// gevcard policy and plaintext-consent rules
/// apply exactly as before. Env and keyless
/// providers remain creatable in gev-editor and
/// via ai.toml. Needs a terminal; without one it
/// refuses before anything is written.
fn model_add(prompt: &mut dyn Prompt, ai_path: &Path, state_path: Option<&Path>) -> i32 {
    if !prompt.interactive() {
        prompt.note(
            "gev: adding a provider needs a terminal — run `gev model \
             add` in a terminal. Nothing was created.",
        );
        return 1;
    }
    let Some(state_path) = state_path else {
        prompt.note(
            "gev: no state file location could be resolved, so the \
             provider cannot be saved.",
        );
        return 1;
    };
    let Some(name) = prompt
        .line("Provider name: ")
        .map(|s| s.trim().to_string())
    else {
        prompt.note("gev: setup cancelled — nothing was created.");
        return 1;
    };
    if name.is_empty() {
        prompt.note("gev: a provider name is required — nothing was created.");
        return 1;
    }
    // The Ollama profile (Jojo, 2026-12-11):
    // naming the profile takes the keyless path
    // below — the URL is the only question, no key
    // is ever asked. The name canonicalises so the
    // profile is one provider however it was typed.
    let ollama = name.eq_ignore_ascii_case("Ollama");
    let name = if ollama {
        "Ollama".to_string()
    } else {
        name
    };
    // A duplicate name is refused up front, in
    // plain terms; the management layer's own
    // duplicate refusal stands behind this as the
    // backstop for a race.
    let slice = gev_ai::aistate::load_from_path(state_path);
    let merged = AiProviders::load_from(ai_path).merged_with_state(&slice);
    if merged.list.iter().any(|p| p.name == name) {
        prompt.note(&format!(
            "gev: a provider named '{name}' already exists — remove it \
             first (`gev model rm {name}`) or pick another name. Nothing \
             was created."
        ));
        return 1;
    }
    let url_prompt = if ollama {
        format!(
            "Base URL (press Enter for {}): ",
            gev_ai::client::OLLAMA_BASE_URL
        )
    } else {
        "Base URL (e.g. https://example.com/v1): ".to_string()
    };
    let Some(base_url) = prompt
        .line(&url_prompt)
        .map(|s| s.trim().trim_end_matches('/').to_string())
    else {
        prompt.note("gev: setup cancelled — nothing was created.");
        return 1;
    };
    // For the profile, an empty answer takes the
    // local default — the URL is prefilled, not
    // required. Any other provider must name one.
    let base_url = if base_url.is_empty() && ollama {
        gev_ai::client::OLLAMA_BASE_URL.to_string()
    } else if base_url.is_empty() {
        prompt.note("gev: a base URL is required — nothing was created.");
        return 1;
    } else {
        base_url
    };
    // The key is asked BEFORE anything is created
    // (A8e follow-up): it is the flow's only
    // credential question, and cancelling it
    // cancels the whole add with nothing written.
    // The Ollama profile skips it entirely — there
    // is no key to ask for.
    let key = if ollama {
        String::new()
    } else {
        let Some(key) = prompt.secret("API key (input hidden): ") else {
            prompt.note("gev: setup cancelled — nothing was created.");
            return 1;
        };
        key
    };
    // The template lands first when there is no
    // configuration yet (the default provider and
    // the [gevcard] policy home) — the first-run
    // flow's shape, so an add on a clean home
    // leaves the same starting configuration the
    // ask's first run would.
    if !ai_path.exists() {
        gev_ai::client::ensure_template_at(ai_path);
    }
    let provider = if ollama {
        let mut provider = gev_ai::client::Provider::default_ollama();
        provider.base_url = base_url;
        provider
    } else {
        let credential = gev_ai::manage::generate_credential_id(ai_path, state_path, &name);
        gev_ai::client::Provider {
            name: name.clone(),
            base_url,
            model: String::new(),
            api_key_env: String::new(),
            auth: gev_ai::client::AuthMethod::Stored,
            credential,
        }
    };
    let outcome = gev_ai::manage::add_provider(ai_path, state_path, &provider);
    use gev_ai::manage::{AddDefinition, SelectionHalf};
    match &outcome.definition {
        AddDefinition::Appended { .. }
        | AddDefinition::StoredInState { .. }
        | AddDefinition::AlreadyCommitted => {}
        AddDefinition::Rejected(failure) => {
            prompt.note(&format!(
                "gev: the provider was not added: {failure:?} — nothing was created."
            ));
            return 1;
        }
        AddDefinition::Failed(failure) => {
            prompt.note(&format!(
                "gev: the provider could not be added: {failure} — nothing was created."
            ));
            return 1;
        }
    }
    if !matches!(outcome.selection, SelectionHalf::Landed { .. }) {
        prompt.note(
            "gev: the provider was added but could not be selected; select \
             it with `gev model use`, then ask again.",
        );
        return 1;
    }
    prompt.note(&format!("gev: provider {name} added and selected."));
    if ollama {
        // The profile has no key step. The model
        // step still runs — discovery against the
        // local server is how its model is picked.
        let mut cfg = gev_ai::client::config_for(
            &provider,
            None,
            "",
            gev_ai::client::ContextPolicy::default(),
        );
        if let Err(code) = ensure_model(prompt, Some(state_path), &mut cfg, None) {
            return code;
        }
        prompt.note(&format!(
            "gev: provider {name} is ready — ask with `gev \"question\"`."
        ));
        return 0;
    }
    // The key step: the key asked above lands
    // through the consent wrapper (the gevcard
    // policy decides the backend; plaintext needs
    // the terminal's explicit consent inside that
    // call). An empty key leaves the provider
    // configured but unauthenticated — the ask
    // route's provider-driven prompt will ask
    // again when the provider is used.
    if key.is_empty() {
        prompt.note(
            "gev: no key entered — the provider stays configured but \
             unauthenticated.",
        );
        return 1;
    }
    let cfg = gev_ai::client::config_for(
        &provider,
        None,
        "",
        gev_ai::client::ContextPolicy::default(),
    );
    if let Err(code) = store_key_with_consent(prompt, ai_path, &cfg, &key) {
        return code;
    }
    // Re-install the store: the setup may have
    // persisted the backend pointer the first
    // install read before it existed (the ask
    // route's own discipline in `prepare`).
    let store = match install_store(ai_path) {
        Ok(store) => store,
        Err(e) => {
            prompt.note(&format!(
                "gev: the credential store policy could not be loaded: {e}"
            ));
            return 1;
        }
    };
    // The model step: discovery first, manual
    // entry as the fallback — the same step the
    // ask runs for a model-less provider.
    let mut cfg = gev_ai::client::config_for(
        &provider,
        None,
        "",
        gev_ai::client::ContextPolicy::default(),
    );
    if let Err(code) = ensure_model(prompt, Some(state_path), &mut cfg, store.as_ref()) {
        return code;
    }
    prompt.note(&format!(
        "gev: provider {name} is ready — ask with `gev \"question\"`."
    ));
    0
}

// ---- The `gev model` picker (A8e follow-up) -----
//
// Jojo's hands-on verdict on the verb surface:
// "the command after model is invisible, users
// won't know what to type." So bare `gev model`
// on a real terminal opens this picker — the
// editor's provider-list idea in its simplest
// terminal form (one screen, arrow keys, single-
// letter actions), rendered thinly over crossterm
// (already this package's dependency for masked
// entry; no ratatui, nothing new). The verbs stay
// as the scriptable forms; the picker is the
// human front door over the SAME operations
// (model_use / model_rm / model_key / model_add
// run, suspended out of raw mode, when an action
// needs the line dialogue — their notes and the
// removal disclosure print normally and stay in
// scrollback).
//
// The picker itself is a pure state machine:
// rows + a key in, effects out. Discovery, the
// management transactions and the terminal are
// the runner's business, so every behaviour is
// unit-tested in-process without a PTY.
// Navigation CLAMPS at both ends (no wrap) — the
// stated rule the tests pin.

/// One provider as the picker shows it — the same
/// assembly `model_list` prints (effective set
/// through `merged_with_state`, effective model,
/// the current provider marked, a blocked
/// selection shown distinctly).
struct ProviderRow {
    name: String,
    model: String,
    auth: gev_ai::client::AuthMethod,
    current: bool,
    blocked: bool,
}

/// The rows for the picker, over the checked
/// slice (the model verbs' fail-closed
/// discipline). The second element is the note
/// for a selection block whose name no longer
/// stands in the list at all (the vacated-name
/// shape): it has no row to mark, so it is
/// reported as a message instead.
fn provider_rows(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
) -> Result<(Vec<ProviderRow>, Option<String>), i32> {
    let slice = checked_slice(prompt, state_path)?;
    let file = AiProviders::load_from(ai_path);
    let merged = file.merged_with_state(&slice);
    let cfg = file.resolve_for_use(&slice);
    let current: Option<&str> = if cfg.selection_block.is_some() {
        None
    } else {
        Some(cfg.provider_name.as_str())
    };
    let mut blocked_note = None;
    if let Some(block) = &cfg.selection_block {
        if !merged.list.iter().any(|p| p.name == block.provider_name) {
            blocked_note = Some(format!(
                "{} is the selected provider but is blocked: {}",
                block.provider_name, block.reason
            ));
        }
    }
    let rows = merged
        .list
        .iter()
        .map(|p| {
            let model = slice
                .model_for(&p.name)
                .filter(|m| !m.trim().is_empty())
                .unwrap_or(p.model.as_str());
            ProviderRow {
                name: p.name.clone(),
                model: if model.trim().is_empty() {
                    "(no model chosen)".to_string()
                } else {
                    model.to_string()
                },
                auth: p.auth,
                current: Some(p.name.as_str()) == current,
                blocked: cfg
                    .selection_block
                    .as_ref()
                    .map(|b| b.provider_name == p.name)
                    .unwrap_or(false),
            }
        })
        .collect();
    Ok((rows, blocked_note))
}

/// Discovery for one provider, the `ensure_model`
/// step's fetch in isolation: resolve the key
/// live, list the models under the stored-auth
/// redirect discipline when the provider is
/// Stored, plain otherwise.
fn discover_models(
    ai_path: &Path,
    state_path: Option<&Path>,
    name: &str,
) -> Result<Vec<ModelInfo>, String> {
    let slice = match state_path {
        Some(path) => gev_ai::aistate::load_from_path(path),
        None => gev_ai::aistate::AiSlice::default(),
    };
    let merged = AiProviders::load_from(ai_path).merged_with_state(&slice);
    let Some(provider) = merged.list.iter().find(|p| p.name == name) else {
        return Err(format!("no provider named '{name}'"));
    };
    let cfg = gev_ai::client::config_for(
        provider,
        None,
        "",
        gev_ai::client::ContextPolicy::default(),
    );
    let store = install_store(ai_path)?;
    let key = gev_ai::client::resolve_key_live(&cfg, store_ref(store.as_ref())).into_key();
    if cfg.auth == gev_ai::client::AuthMethod::Stored {
        gev_ai::client::list_models_stored(&cfg.base_url, key.as_deref())
    } else {
        gev_ai::client::list_models(&cfg.base_url, key.as_deref())
    }
}

/// A key for the picker, in the state machine's
/// own terms (translated from crossterm by the
/// runner, driven directly under test).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickerKey {
    Up,
    Down,
    Enter,
    Esc,
    Backspace,
    Char(char),
    CtrlC,
}

/// A side effect the runner performs on the
/// state machine's behalf.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PickerEffect {
    Quit,
    Discover(String),
    SelectProvider { name: String, model: String },
    RemoveProvider(String),
    ReplaceKey(String),
    AddProvider,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PickerMode {
    Browse,
    Filter,
    ConfirmRemove(String),
    PickModel {
        name: String,
        models: Vec<ModelInfo>,
        /// Index into the VISIBLE (filtered) models.
        selected: usize,
        filter: String,
    },
}

/// The models a PickModel filter admits, as
/// indices into the full list: the same
/// case-insensitive substring rule as the
/// provider page's filter, matched over model
/// IDS only — the capability annotation is
/// display text, not filter input.
fn visible_model_indices(models: &[ModelInfo], filter: &str) -> Vec<usize> {
    let needle = filter.to_lowercase();
    models
        .iter()
        .enumerate()
        .filter(|(_, m)| needle.is_empty() || m.id.to_lowercase().contains(&needle))
        .map(|(i, _)| i)
        .collect()
}

/// The model page's navigation rule, the
/// provider page's clamp: the selection is an
/// index into the visible list and clamps into
/// its range after any change to the filter.
fn clamp_model_selection(selected: usize, visible_count: usize) -> usize {
    if visible_count == 0 {
        0
    } else {
        selected.min(visible_count - 1)
    }
}

struct ModelPicker {
    rows: Vec<ProviderRow>,
    /// Index into the VISIBLE (filtered) rows.
    selected: usize,
    filter: String,
    mode: PickerMode,
    message: Option<String>,
}

impl ModelPicker {
    fn new(rows: Vec<ProviderRow>) -> ModelPicker {
        let mut picker = ModelPicker {
            rows,
            selected: 0,
            filter: String::new(),
            mode: PickerMode::Browse,
            message: None,
        };
        // Start on the current provider — the row
        // the user most likely came for.
        let visible = picker.visible_indices();
        if let Some(pos) = visible
            .iter()
            .position(|&i| picker.rows[i].current)
        {
            picker.selected = pos;
        }
        picker
    }

    /// The rows the filter admits, as indices into
    /// `rows`: a case-insensitive substring match
    /// over name and model. The endpoint is NOT
    /// filter input (amendment 2): it is no longer
    /// displayed on the row, and nothing may match
    /// on invisible text.
    fn visible_indices(&self) -> Vec<usize> {
        let needle = self.filter.to_lowercase();
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, row)| {
                needle.is_empty()
                    || row.name.to_lowercase().contains(&needle)
                    || row.model.to_lowercase().contains(&needle)
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// The navigation rule: the selection CLAMPS
    /// into the visible range (no wrap at either
    /// end), after any change to the list or the
    /// filter.
    fn clamp_selection(&mut self) {
        let count = self.visible_indices().len();
        self.selected = if count == 0 {
            0
        } else {
            self.selected.min(count - 1)
        };
    }

    fn highlighted(&self) -> Option<&ProviderRow> {
        self.visible_indices()
            .get(self.selected)
            .map(|&i| &self.rows[i])
    }

    /// Replace the rows after a mutation the
    /// runner performed; back to Browse, the
    /// filter kept, the selection clamped.
    fn set_rows(&mut self, rows: Vec<ProviderRow>) {
        self.rows = rows;
        self.mode = PickerMode::Browse;
        self.clamp_selection();
    }

    fn on_key(&mut self, key: PickerKey) -> Vec<PickerEffect> {
        if key == PickerKey::CtrlC {
            return vec![PickerEffect::Quit];
        }
        match self.mode.clone() {
            PickerMode::Browse => self.browse_key(key),
            PickerMode::Filter => self.filter_key(key),
            PickerMode::ConfirmRemove(name) => self.confirm_key(key, &name),
            PickerMode::PickModel {
                name,
                models,
                selected,
                filter,
            } => self.pick_model_key(key, &name, &models, selected, &filter),
        }
    }

    fn browse_key(&mut self, key: PickerKey) -> Vec<PickerEffect> {
        match key {
            PickerKey::Up | PickerKey::Char('k') => {
                self.selected = self.selected.saturating_sub(1);
                Vec::new()
            }
            PickerKey::Down | PickerKey::Char('j') => {
                let count = self.visible_indices().len();
                if count > 0 {
                    self.selected = (self.selected + 1).min(count - 1);
                }
                Vec::new()
            }
            PickerKey::Enter => match self.highlighted() {
                Some(row) => vec![PickerEffect::Discover(row.name.clone())],
                None => Vec::new(),
            },
            PickerKey::Esc | PickerKey::Char('q') => vec![PickerEffect::Quit],
            PickerKey::Char('/') => {
                self.mode = PickerMode::Filter;
                Vec::new()
            }
            PickerKey::Char('d') => {
                if let Some(row) = self.highlighted() {
                    let name = row.name.clone();
                    self.mode = PickerMode::ConfirmRemove(name);
                }
                Vec::new()
            }
            PickerKey::Char('r') => match self.highlighted() {
                Some(row) => vec![PickerEffect::ReplaceKey(row.name.clone())],
                None => Vec::new(),
            },
            PickerKey::Char('a') => vec![PickerEffect::AddProvider],
            _ => Vec::new(),
        }
    }

    /// Filter mode: letters TYPE (the action keys
    /// are inert as actions), Backspace edits,
    /// Enter/Esc leave the mode keeping the
    /// filter. Navigation still works.
    fn filter_key(&mut self, key: PickerKey) -> Vec<PickerEffect> {
        match key {
            PickerKey::Char(c) => {
                self.filter.push(c);
                self.clamp_selection();
            }
            PickerKey::Backspace => {
                self.filter.pop();
                self.clamp_selection();
            }
            PickerKey::Up => {
                self.selected = self.selected.saturating_sub(1);
            }
            PickerKey::Down => {
                let count = self.visible_indices().len();
                if count > 0 {
                    self.selected = (self.selected + 1).min(count - 1);
                }
            }
            PickerKey::Enter | PickerKey::Esc => {
                self.mode = PickerMode::Browse;
            }
            _ => {}
        }
        Vec::new()
    }

    fn confirm_key(&mut self, key: PickerKey, name: &str) -> Vec<PickerEffect> {
        match key {
            PickerKey::Char('y') => {
                self.mode = PickerMode::Browse;
                vec![PickerEffect::RemoveProvider(name.to_string())]
            }
            PickerKey::Char('n') | PickerKey::Esc => {
                self.mode = PickerMode::Browse;
                self.message =
                    Some("gev: removal cancelled — nothing was removed.".to_string());
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn pick_model_key(
        &mut self,
        key: PickerKey,
        name: &str,
        models: &[ModelInfo],
        selected: usize,
        filter: &str,
    ) -> Vec<PickerEffect> {
        // The model page has no letter-key
        // actions, so printable characters TYPE
        // into a filter directly — no `/` mode
        // switch (j and k are letters here, as in
        // the provider page's filter mode); ↑/↓
        // move over the NARROWED list. There is
        // no manual-entry row: discovery lists
        // everything there is to pick.
        let visible = visible_model_indices(models, filter);
        let set = |picker: &mut ModelPicker, selected: usize, filter: &str| {
            picker.mode = PickerMode::PickModel {
                name: name.to_string(),
                models: models.to_vec(),
                selected,
                filter: filter.to_string(),
            };
        };
        match key {
            PickerKey::Up => {
                set(self, selected.saturating_sub(1), filter);
                Vec::new()
            }
            PickerKey::Down => {
                set(
                    self,
                    clamp_model_selection(selected + 1, visible.len()),
                    filter,
                );
                Vec::new()
            }
            PickerKey::Char(c) => {
                let mut next = filter.to_string();
                next.push(c);
                let count = visible_model_indices(models, &next).len();
                set(self, clamp_model_selection(selected, count), &next);
                Vec::new()
            }
            PickerKey::Backspace => {
                let mut next = filter.to_string();
                next.pop();
                let count = visible_model_indices(models, &next).len();
                set(self, clamp_model_selection(selected, count), &next);
                Vec::new()
            }
            PickerKey::Enter => match visible.get(selected) {
                Some(&i) => {
                    self.mode = PickerMode::Browse;
                    vec![PickerEffect::SelectProvider {
                        name: name.to_string(),
                        model: models[i].id.clone(),
                    }]
                }
                None => Vec::new(),
            },
            PickerKey::Esc => {
                if filter.is_empty() {
                    self.mode = PickerMode::Browse;
                } else {
                    // Esc clears the filter first;
                    // a second Esc (the filter now
                    // empty) backs out to the
                    // provider list.
                    set(self, clamp_model_selection(selected, models.len()), "");
                }
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// The runner's discovery result, fed back:
    /// models open the model list; an EMPTY list
    /// is reported in the message line exactly
    /// like a failure and returns to the provider
    /// list with nothing changed (the picker has
    /// no manual-entry fallback — that lives in
    /// the add/first-run flows only).
    fn on_models(
        &mut self,
        name: &str,
        result: Result<Vec<ModelInfo>, String>,
    ) -> Vec<PickerEffect> {
        match result {
            Ok(models) if !models.is_empty() => {
                self.mode = PickerMode::PickModel {
                    name: name.to_string(),
                    models,
                    selected: 0,
                    filter: String::new(),
                };
                self.message = None;
                Vec::new()
            }
            Ok(_) => {
                self.mode = PickerMode::Browse;
                self.message = Some(format!(
                    "gev: discovery returned no models for {name} — nothing was changed."
                ));
                Vec::new()
            }
            Err(e) => {
                self.mode = PickerMode::Browse;
                self.message = Some(format!(
                    "gev: model discovery for {name} failed ({e}) — nothing was changed."
                ));
                Vec::new()
            }
        }
    }

    /// The whole screen, as lines (the runner
    /// clears and reprints them each frame).
    fn view_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        match &self.mode {
            PickerMode::PickModel {
                name,
                models,
                selected,
                filter,
            } => {
                lines.push(format!("gev model — models for {name}"));
                lines.push(String::new());
                let visible = visible_model_indices(models, filter);
                if visible.is_empty() {
                    lines.push("  (no models match the filter)".to_string());
                }
                for (pos, &i) in visible.iter().enumerate() {
                    let cursor = if pos == *selected { ">" } else { " " };
                    // The capability annotation rides
                    // the row when the provider reported
                    // capabilities; a model with none
                    // renders exactly as before — no
                    // placeholder, no "unknown".
                    let mut line = format!("{cursor} {}", models[i].id);
                    if let Some(ann) = models[i].capability_annotation() {
                        line.push_str(&format!(" · {ann}"));
                    }
                    lines.push(line);
                }
                if !filter.is_empty() {
                    lines.push(String::new());
                    lines.push(format!(
                        "filter: {filter} ({} of {})",
                        visible.len(),
                        models.len()
                    ));
                }
                lines.push(String::new());
                lines.push(
                    "type to filter · ↑/↓ move · Enter select · Esc clear, then back"
                        .to_string(),
                );
            }
            mode => {
                lines.push("gev model — providers".to_string());
                lines.push(String::new());
                let visible = self.visible_indices();
                if visible.is_empty() {
                    if self.filter.is_empty() {
                        lines.push("  (no providers — press a to add one)".to_string());
                    } else {
                        lines.push("  (no providers match the filter)".to_string());
                    }
                }
                for (pos, &i) in visible.iter().enumerate() {
                    let row = &self.rows[i];
                    let cursor = if pos == self.selected { ">" } else { " " };
                    let mark = if row.blocked {
                        "!"
                    } else if row.current {
                        "*"
                    } else {
                        " "
                    };
                    lines.push(format!(
                        "{cursor} {mark} {} — model {} — auth {}",
                        row.name, row.model, row.auth.as_str()
                    ));
                }
                if !self.filter.is_empty() || matches!(mode, PickerMode::Filter) {
                    lines.push(String::new());
                    let typing = if matches!(mode, PickerMode::Filter) {
                        " (typing — Enter/Esc when done)"
                    } else {
                        ""
                    };
                    lines.push(format!("filter: {}{typing}", self.filter));
                }
                if let Some(message) = &self.message {
                    lines.push(String::new());
                    lines.push(message.clone());
                }
                lines.push(String::new());
                match mode {
                    PickerMode::ConfirmRemove(name) => {
                        lines.push(format!(
                            "remove {name}? press y to confirm, n or Esc to cancel"
                        ))
                    }
                    PickerMode::Filter => {
                        lines.push(
                            "type to filter · Backspace deletes · Enter/Esc done"
                                .to_string(),
                        )
                    }
                    _ => lines.push(
                        "↑/↓ move · Enter models · d remove · r replace key · a add · / filter · q quit"
                            .to_string(),
                    ),
                }
            }
        }
        lines
    }
}

/// Run a verb with the terminal restored to its
/// line mode, then re-arm raw mode for the
/// picker: the verb's notes (and the removal
/// disclosure) print as ordinary stderr lines and
/// stay in scrollback after the picker redraws.
fn picker_suspend<T>(f: impl FnOnce() -> T) -> T {
    let _ = crossterm::terminal::disable_raw_mode();
    let out = f();
    let _ = crossterm::terminal::enable_raw_mode();
    out
}

fn picker_render(picker: &ModelPicker) {
    use crossterm::terminal::{Clear, ClearType};
    let _ = crossterm::execute!(
        std::io::stderr(),
        Clear(ClearType::All),
        crossterm::cursor::MoveTo(0, 0)
    );
    let mut err = std::io::stderr();
    let _ = err.write_all(picker.view_lines().join("\r\n").as_bytes());
    let _ = err.flush();
}

/// Reload the rows after a mutation and put them
/// in the picker (a failed reload keeps the old
/// rows — the verbs' own reports already told the
/// user what happened).
fn picker_refresh(
    picker: &mut ModelPicker,
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
) {
    if let Ok((rows, note)) = provider_rows(prompt, ai_path, state_path) {
        picker.set_rows(rows);
        if let Some(note) = note {
            picker.message = Some(format!("gev: {note}"));
        }
    }
}

/// Translate one crossterm event into the state
/// machine's key terms; `None` means "not a key
/// the picker takes" (or the read ended).
fn picker_read_key() -> Option<PickerKey> {
    use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
    loop {
        match event::read() {
            Ok(Event::Key(key)) => {
                if key.kind == KeyEventKind::Release {
                    continue;
                }
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.code == KeyCode::Char('c')
                {
                    return Some(PickerKey::CtrlC);
                }
                return match key.code {
                    KeyCode::Up => Some(PickerKey::Up),
                    KeyCode::Down => Some(PickerKey::Down),
                    KeyCode::Enter => Some(PickerKey::Enter),
                    KeyCode::Esc => Some(PickerKey::Esc),
                    KeyCode::Backspace => Some(PickerKey::Backspace),
                    KeyCode::Char(c)
                        if !key.modifiers.contains(KeyModifiers::CONTROL)
                            && !key.modifiers.contains(KeyModifiers::ALT) =>
                    {
                        Some(PickerKey::Char(c))
                    }
                    _ => None,
                };
            }
            Ok(_) => continue,
            Err(_) => return None,
        }
    }
}

/// The picker's runner: render → read → effects,
/// performing each effect (discovery over the
/// network; the mutation verbs suspended into the
/// line dialogue) and feeding results back into
/// the state machine.
fn picker_loop(
    picker: &mut ModelPicker,
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
) -> i32 {
    let mut queue: std::collections::VecDeque<PickerEffect> =
        std::collections::VecDeque::new();
    loop {
        if let Some(effect) = queue.pop_front() {
            match effect {
                PickerEffect::Quit => return 0,
                PickerEffect::Discover(name) => {
                    picker.message =
                        Some(format!("gev: fetching the model list for {name}…"));
                    picker_render(picker);
                    let result = discover_models(ai_path, state_path, &name);
                    queue.extend(picker.on_models(&name, result));
                }
                PickerEffect::SelectProvider { name, model } => {
                    let code = picker_suspend(|| {
                        let mut tp = TerminalPrompt::new();
                        model_use(&mut tp, ai_path, state_path, &name, Some(&model))
                    });
                    picker_refresh(picker, prompt, ai_path, state_path);
                    picker.message = Some(if code == 0 {
                        format!("gev: {name} is now the current provider — model {model}.")
                    } else {
                        "gev: the selection could not be saved — the details were shown above."
                            .to_string()
                    });
                }
                PickerEffect::RemoveProvider(name) => {
                    let code = picker_suspend(|| {
                        let mut tp = TerminalPrompt::new();
                        model_rm(&mut tp, ai_path, state_path, &name)
                    });
                    picker_refresh(picker, prompt, ai_path, state_path);
                    picker.message = Some(if code == 0 {
                        format!(
                            "gev: {name} removed — the disclosure above says what stands under the name now and the credential's fate."
                        )
                    } else {
                        "gev: the removal did not complete — the details were shown above."
                            .to_string()
                    });
                }
                PickerEffect::ReplaceKey(name) => {
                    let code = picker_suspend(|| {
                        let mut tp = TerminalPrompt::new();
                        model_key(&mut tp, ai_path, state_path, &name)
                    });
                    picker.message = Some(if code == 0 {
                        format!("gev: the key for {name} was updated.")
                    } else {
                        "gev: the key was not changed — the details were shown above."
                            .to_string()
                    });
                }
                PickerEffect::AddProvider => {
                    let code = picker_suspend(|| {
                        let mut tp = TerminalPrompt::new();
                        model_add(&mut tp, ai_path, state_path)
                    });
                    picker_refresh(picker, prompt, ai_path, state_path);
                    picker.message = Some(if code == 0 {
                        "gev: the provider was added.".to_string()
                    } else {
                        "gev: the add did not complete — the details were shown above."
                            .to_string()
                    });
                }
            }
            continue;
        }
        picker_render(picker);
        match picker_read_key() {
            Some(key) => queue.extend(picker.on_key(key)),
            None => continue,
        }
    }
}

/// Bare `gev model` over a real terminal: the
/// picker. The rows build over the checked slice
/// first (fail closed, like every model verb); if
/// raw mode cannot be armed the plain status
/// report stands in.
fn model_picker(prompt: &mut dyn Prompt, ai_path: &Path, state_path: Option<&Path>) -> i32 {
    let (rows, blocked_note) = match provider_rows(prompt, ai_path, state_path) {
        Ok(rows) => rows,
        Err(code) => return code,
    };
    let mut picker = ModelPicker::new(rows);
    if let Some(note) = blocked_note {
        picker.message = Some(format!("gev: {note}"));
    }
    if crossterm::terminal::enable_raw_mode().is_err() {
        return model_status(prompt, ai_path, state_path);
    }
    let code = picker_loop(&mut picker, prompt, ai_path, state_path);
    let _ = crossterm::terminal::disable_raw_mode();
    eprintln!();
    code
}

// ---- The ask host --------------------------------
//
// The A6h second-host scenario with a real main:
// fresh checked slice load → the one snapshot
// assembly (merged_with_state / resolve_for_use)
// → the provider-driven credential classes → a
// Session over an empty document, driven to the
// end of the turn, rendering only the committed
// Final answer.

struct EmptyDoc;

impl HostDocument for EmptyDoc {
    fn source_lines(&self) -> &[String] {
        &[]
    }

    fn section_entries(&self) -> Vec<gev_ai::retrieval::SectionEntry> {
        Vec::new()
    }

    fn find_match_lines(&self, _term: &str) -> Vec<usize> {
        Vec::new()
    }
}

// ---- Document snapshots (A8f) --------------------
//
// A document turn serves ONE snapshot: the bytes
// gev read at invocation start. Its identity is
// its CONTENT HASH — FNV-1a over the raw bytes,
// the same function rrg reports in its JSON
// outline — never mtime+length. Structure for a
// source file comes from the rrg SUBPROCESS under
// the contract written in docs/archive/checkpoints/A8F-RECOVERY.md (C1–C8):
// one `rrg --json -d 32 <path>` invocation whose
// reported hash and total lines must equal the
// snapshot's before its sections are trusted; a
// mismatch is the malformed class and degrades to
// the plain document (no retry, no refusal).
// After that check the original path is never read again —
// every NEED fetch (lines, section, find) is
// served from the snapshot in-process, so a file
// changing on disk mid-turn cannot leak into the
// turn. gev links no part of rrg for any of this.

/// FNV-1a 64-bit over `data`, first 6 hex chars of
/// the 16-digit form — rrg's `fnv1a_hex`, mirrored
/// (gev cannot link rrg to share it; the algorithm
/// is the contract's identity function, C3/C4, and
/// the mirror is pinned against values the real
/// rrg binary produced).
fn fnv1a_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")[..6].to_string()
}

/// Normalize file text into lines — rrg's
/// `normalize_lines`, mirrored for the same reason
/// as the hash: strip a leading BOM, unify CRLF
/// and lone CR to LF, split (a trailing newline
/// creates no phantom line; empty text is no
/// lines). Section line ranges from rrg and the
/// snapshot's lines must be one coordinate system,
/// so the rule must be rrg's, not a near miss.
fn normalize_lines(text: &str) -> Vec<String> {
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    let owned;
    let unified: &str = if stripped.contains('\r') {
        owned = stripped.replace("\r\n", "\n").replace('\r', "\n");
        &owned
    } else {
        stripped
    };
    unified.lines().map(|l| l.to_string()).collect()
}

/// One document snapshot: the turn's whole world.
/// `lines` is the content every fetch serves;
/// `tree` is the (possibly empty) rrg structure
/// over those lines, from which the context
/// products (outline, folded view) are rendered;
/// `sections` is the flat entry list NEED section
/// fetches resolve against. (The snapshot's
/// content hash lives in `SnapshotParts` at build
/// time, where the contract check consumes it.)
struct SnapshotDoc {
    /// Display name for the context message's
    /// `File:` line (the `--file` path as given,
    /// or `piped input`).
    name: String,
    /// The view's header row and the folded
    /// policy's file reference: the file's base
    /// name, or `piped input`.
    header: String,
    /// Language id for the context message and its
    /// fences (rrg's `lang` when structure was
    /// used; the file extension, or `text`, when
    /// not).
    lang: String,
    tree: Vec<RrgSection>,
    lines: Vec<String>,
    sections: Vec<gev_ai::retrieval::SectionEntry>,
}

impl SnapshotDoc {
    /// The stdin document: the piped bytes are the
    /// snapshot. No path, no extension, no
    /// structure (contract C5).
    fn from_piped(text: &str) -> SnapshotDoc {
        SnapshotDoc {
            name: "piped input".to_string(),
            header: "piped input".to_string(),
            lang: "text".to_string(),
            tree: Vec::new(),
            lines: normalize_lines(text),
            sections: Vec::new(),
        }
    }

    /// The whole document as a context target:
    /// the CLI's only target (no cursor exists in
    /// CLI form, so no section target is
    /// fabricated; the NEED loop is how a section
    /// gets asked for).
    fn whole_target(&self) -> gev_ai::context::Target {
        let source = self.lines.join("\n");
        let end = self.lines.len().max(1);
        gev_ai::context::Target {
            title: self.name.clone(),
            breadcrumb: self.name.clone(),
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

    /// The folded view of the snapshot, in the
    /// editor's `ai_view_text` shape for a fresh
    /// session (contract C9): the header row, then
    /// in source order the root lines (lines no
    /// top-level section covers, rendered
    /// `    {n}  {text}`) interleaved with the
    /// TOP-LEVEL section headers
    /// (`    {start}-{end}  {title}`). Nothing is
    /// expanded — the CLI has no expansion state,
    /// mirroring an editor session whose expansion
    /// set is empty — so no section body and no
    /// nested header appears; NEED is how deeper
    /// content is reached.
    fn view_text(&self) -> String {
        let mut covered = vec![false; self.lines.len() + 2];
        for s in &self.tree {
            for n in s.start_line..=s.end_line {
                if let Some(slot) = covered.get_mut(n) {
                    *slot = true;
                }
            }
        }
        let mut events: Vec<(usize, String)> = Vec::new();
        for (i, line) in self.lines.iter().enumerate() {
            let n = i + 1;
            if !covered[n] {
                events.push((n, format!("    {n}  {line}")));
            }
        }
        for s in &self.tree {
            events.push((
                s.start_line,
                format!(
                    "    {}-{}  {}",
                    s.start_line,
                    s.end_line,
                    rrg_section_title(s)
                ),
            ));
        }
        events.sort_by_key(|(n, _)| *n);
        let mut out = self.header.clone();
        out.push('\n');
        for (_, text) in events {
            out.push_str(&text);
            out.push('\n');
        }
        out
    }

    /// The first user message of a document turn,
    /// assembled by gev-ai's shared builders under
    /// the configured context policy — the same
    /// assembly the editor's document turns use
    /// (contract C9): View sends the folded view
    /// alone; Folded adds the document as a
    /// reference only, in the editor's file-target
    /// wording, with nothing attached; Full sends
    /// the complete outline plus the target's
    /// source, the CLI's target being the document
    /// itself. The document reaches the model only
    /// inside this framing (contract C10).
    fn context_message(
        &self,
        policy: gev_ai::client::ContextPolicy,
        question: &str,
    ) -> String {
        use gev_ai::client::ContextPolicy;
        match policy {
            ContextPolicy::View => gev_ai::context::view_context_message(
                &self.name,
                &self.lang,
                &self.view_text(),
                question,
            ),
            ContextPolicy::Folded => gev_ai::context::folded_context_message(
                &self.name,
                &self.lang,
                &self.view_text(),
                &format!(
                    "{} (the whole file, {} lines) — reference only: \
                     no source is attached",
                    self.header,
                    self.lines.len()
                ),
                &[],
                question,
            ),
            ContextPolicy::Full => gev_ai::context::context_message(
                &self.name,
                &self.lang,
                &render_outline_text(&self.tree),
                &self.whole_target(),
                question,
            ),
        }
    }
}

impl HostDocument for SnapshotDoc {
    fn source_lines(&self) -> &[String] {
        &self.lines
    }

    fn section_entries(&self) -> Vec<gev_ai::retrieval::SectionEntry> {
        self.sections.clone()
    }

    /// Find over the snapshot: the 0-based index of
    /// every match of `term`, one entry per
    /// occurrence (a line matching three times
    /// appears three times) — the trait's spelling,
    /// served from the snapshot's lines, never from
    /// a subprocess re-read (contract C5).
    fn find_match_lines(&self, term: &str) -> Vec<usize> {
        find_snapshot_lines(&self.lines, term)
    }
}

fn find_snapshot_lines(lines: &[String], term: &str) -> Vec<usize> {
    if term.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        out.extend(std::iter::repeat_n(index, line.matches(term).count()));
    }
    out
}

/// One section of rrg's JSON outline, as gev reads
/// it (contract C3): the fields gev needs, nothing
/// else.
struct RrgSection {
    description: String,
    kind: String,
    start_line: usize,
    end_line: usize,
    children: Vec<RrgSection>,
}

/// rrg's JSON outline for one file (contract C3).
struct RrgOutline {
    hash: String,
    lang: String,
    total_lines: usize,
    sections: Vec<RrgSection>,
}

fn parse_rrg_section(value: &serde_json::Value) -> Option<RrgSection> {
    let children = value
        .get("children")?
        .as_array()?
        .iter()
        .map(parse_rrg_section)
        .collect::<Option<Vec<_>>>()?;
    Some(RrgSection {
        description: value.get("description")?.as_str()?.to_string(),
        kind: value.get("kind")?.as_str()?.to_string(),
        start_line: value.get("start_line")?.as_u64()? as usize,
        end_line: value.get("end_line")?.as_u64()? as usize,
        children,
    })
}

/// Parse the one JSON object rrg prints for a
/// single file. Any missing needed field is a
/// contract miss — `None`, which the caller treats
/// as no-structure (contract C7), never a guess.
fn parse_rrg_outline(stdout: &[u8]) -> Option<RrgOutline> {
    let text = std::str::from_utf8(stdout).ok()?;
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    let sections = value
        .get("sections")?
        .as_array()?
        .iter()
        .map(parse_rrg_section)
        .collect::<Option<Vec<_>>>()?;
    Some(RrgOutline {
        hash: value.get("hash")?.as_str()?.to_string(),
        lang: value.get("lang")?.as_str()?.to_string(),
        total_lines: value.get("total_lines")?.as_u64()? as usize,
        sections,
    })
}

/// The outcome of the contract's one invocation,
/// split into the failure classes of contract C7:
/// the outline itself, an execution failure (rrg
/// could not be spawned or exited non-zero), or
/// malformed output (exit 0, but the payload does
/// not parse as the contract shape).
enum RrgOutcome {
    Outline(RrgOutline),
    ExecFailed,
    Malformed,
}

/// The contract's one invocation (C2):
/// `rrg --json -d 32 <snapshot-path>`, argv array,
/// stdin null, stdout captured. The path is the
/// snapshot temp file (C4), never the user's live
/// file.
fn run_rrg_outline(rrg: &Path, snapshot_path: &Path) -> RrgOutcome {
    let Ok(rrg) = std::path::absolute(rrg) else {
        return RrgOutcome::ExecFailed;
    };
    let output = match Command::new(rrg)
        .args(["--json", "-d", "32"])
        .arg(snapshot_path)
        .stdin(Stdio::null())
        .output()
    {
        Ok(output) => output,
        Err(_) => return RrgOutcome::ExecFailed,
    };
    if !output.status.success() {
        return RrgOutcome::ExecFailed;
    }
    match parse_rrg_outline(&output.stdout) {
        Some(outline) => RrgOutcome::Outline(outline),
        None => RrgOutcome::Malformed,
    }
}

/// A section's display title: its description,
/// falling back to its kind when the description
/// is empty — the editor's `section_title` rule,
/// so gev's outline text and breadcrumbs spell
/// sections the way the editor does.
fn rrg_section_title(section: &RrgSection) -> String {
    let d = section.description.trim();
    if d.is_empty() {
        section.kind.trim().to_string()
    } else {
        d.to_string()
    }
}

/// The folded outline text, in the editor's
/// `outline_context` format: one line per section,
/// four spaces, two more per depth, then
/// `{start}-{end}  {title}`. No `>>>` marker — the
/// CLI's target is the whole document.
fn render_outline_text(sections: &[RrgSection]) -> String {
    fn walk(out: &mut String, sections: &[RrgSection], depth: usize) {
        for s in sections {
            out.push_str("    ");
            for _ in 0..depth {
                out.push_str("  ");
            }
            out.push_str(&format!(
                "{}-{}  {}\n",
                s.start_line,
                s.end_line,
                rrg_section_title(s)
            ));
            walk(out, &s.children, depth + 1);
        }
    }
    let mut out = String::new();
    walk(&mut out, sections, 0);
    out
}

/// The flat section entries for NEED section
/// fetches: breadcrumb paths (titles joined with
/// ` > `, no file name — the retrieval protocol's
/// spelling) with line ranges, in tree order.
fn flatten_section_entries(
    sections: &[RrgSection],
) -> Vec<gev_ai::retrieval::SectionEntry> {
    fn walk(
        out: &mut Vec<gev_ai::retrieval::SectionEntry>,
        sections: &[RrgSection],
        crumbs: &mut Vec<String>,
    ) {
        for s in sections {
            crumbs.push(rrg_section_title(s));
            out.push(gev_ai::retrieval::SectionEntry {
                path: crumbs.join(" > "),
                start_line: s.start_line,
                end_line: s.end_line,
            });
            walk(out, &s.children, crumbs);
            crumbs.pop();
        }
    }
    let mut out = Vec::new();
    walk(&mut out, sections, &mut Vec::new());
    out
}

/// The verified parts of one snapshot read: the
/// normalized lines every fetch serves, and the
/// content hash that identifies them.
struct SnapshotParts {
    lines: Vec<String>,
    hash: String,
}

/// Read a `--file` document's bytes into snapshot
/// parts, applying the text rules: NUL bytes or
/// invalid UTF-8 mean this is not a text document
/// a question can be asked about — a named
/// failure, exit 1, before any resolution or
/// network use.
fn snapshot_parts(path_str: &str, bytes: &[u8]) -> Result<SnapshotParts, i32> {
    if bytes.contains(&0) {
        eprintln!(
            "gev: the file {path_str} looks like a binary file (it contains \
             NUL bytes) — nothing was sent."
        );
        return Err(1);
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        eprintln!(
            "gev: the file {path_str} is not a text file (not valid \
             UTF-8) — nothing was sent."
        );
        return Err(1);
    };
    Ok(SnapshotParts {
        lines: normalize_lines(text),
        hash: fnv1a_hex(bytes),
    })
}

fn read_file_bytes(path_str: &str) -> Result<Vec<u8>, i32> {
    match std::fs::read(Path::new(path_str)) {
        Ok(bytes) => Ok(bytes),
        Err(e) => {
            eprintln!(
                "gev: the file {path_str} could not be read: {e} — nothing \
                 was sent."
            );
            Err(1)
        }
    }
}

/// The base name a document's view header and
/// folded reference use (the editor's file-name
/// rule); the name itself when it has no file
/// component.
fn base_name(name: &str) -> String {
    Path::new(name)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.to_string())
}

/// A plain document over snapshot parts: the whole
/// text, no structure, the extension (or `text`)
/// as the language.
fn plain_doc(name: &str, lang: &str, parts: &SnapshotParts) -> SnapshotDoc {
    SnapshotDoc {
        name: name.to_string(),
        header: base_name(name),
        lang: lang.to_string(),
        tree: Vec::new(),
        lines: parts.lines.clone(),
        sections: Vec::new(),
    }
}

/// A structural document: rrg's snapshot-verified
/// outline over the snapshot's lines.
fn structural_doc(name: &str, parts: &SnapshotParts, outline: RrgOutline) -> SnapshotDoc {
    let sections = flatten_section_entries(&outline.sections);
    SnapshotDoc {
        name: name.to_string(),
        header: base_name(name),
        lang: outline.lang.clone(),
        tree: outline.sections,
        lines: parts.lines.clone(),
        sections,
    }
}

/// The invocation-private snapshot file rrg is
/// invoked on (contract C4): the captured bytes
/// under a unique temp name carrying the source
/// extension (so rrg's language detection sees
/// the same name shape as the live file's),
/// deleted on drop — every exit path cleans up.
struct SnapshotTemp(PathBuf);

impl Drop for SnapshotTemp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_snapshot_temp(bytes: &[u8], ext: Option<&str>) -> Option<SnapshotTemp> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut name = format!("gev-snapshot-{}-{nanos}", std::process::id());
    if let Some(ext) = ext {
        name.push('.');
        name.push_str(ext);
    }
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, bytes).ok()?;
    Some(SnapshotTemp(path))
}

/// Build the `--file` document (contract C4–C7):
/// capture the snapshot bytes with ONE read, and
/// for a source file (extension in the
/// outline-supported set) run rrg against the
/// captured bytes via the snapshot temp file.
/// rrg's reported hash/total_lines must match the
/// snapshot's — proof it read what it was handed.
/// The three rrg failure classes each degrade to
/// the plain document with their own stderr note
/// (C7); the only hard failures are an unreadable
/// or non-text file, before any of this.
fn build_file_document(path_str: &str) -> Result<SnapshotDoc, i32> {
    let path = Path::new(path_str);
    let bytes = read_file_bytes(path_str)?;
    let parts = snapshot_parts(path_str, &bytes)?;
    let ext_raw = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_string());
    let ext = ext_raw.as_deref().map(|e| e.to_ascii_lowercase());
    let lang = ext.clone().unwrap_or_else(|| "text".to_string());
    let is_source = ext
        .as_deref()
        .is_some_and(|e| KNOWN_EXTENSIONS.contains(&e));
    if !is_source {
        return Ok(plain_doc(path_str, &lang, &parts));
    }
    let Some(rrg) = locate_rrg() else {
        eprintln!(
            "gev: note: rrg was not found beside gev or on PATH, so \
             structural retrieval is unavailable for {path_str}; asking \
             with the document alone."
        );
        return Ok(plain_doc(path_str, &lang, &parts));
    };
    let Some(temp) = write_snapshot_temp(&bytes, ext_raw.as_deref()) else {
        eprintln!(
            "gev: note: rrg could not produce an outline for {path_str} \
             (it failed to run or exited with an error), so structural \
             retrieval is unavailable; asking with the document alone."
        );
        return Ok(plain_doc(path_str, &lang, &parts));
    };
    match run_rrg_outline(&rrg, &temp.0) {
        RrgOutcome::Outline(outline)
            if outline.hash == parts.hash
                && outline.total_lines == parts.lines.len() =>
        {
            Ok(structural_doc(path_str, &parts, outline))
        }
        RrgOutcome::Outline(_) | RrgOutcome::Malformed => {
            eprintln!(
                "gev: note: rrg's outline for {path_str} could not be \
                 understood, so structural retrieval is unavailable; \
                 asking with the document alone."
            );
            Ok(plain_doc(path_str, &lang, &parts))
        }
        RrgOutcome::ExecFailed => {
            eprintln!(
                "gev: note: rrg could not produce an outline for \
                 {path_str} (it failed to run or exited with an error), \
                 so structural retrieval is unavailable; asking with the \
                 document alone."
            );
            Ok(plain_doc(path_str, &lang, &parts))
        }
    }
}

fn env_get(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name)
}

/// The checked fresh read of the AI slice is
/// gev-ai's own public loader (A8b):
/// `aistate::load_from_path_checked` — the one
/// definition of "read reliably" (absent = the
/// empty slice is the truth; UTF-8 + parseable
/// TOML = its tolerant slice; anything else is
/// unreliable), shared with the editor's reconcile
/// discipline (A7f.2 S3). The A8a.1 local mirror of
/// that discipline is retired in its favour: it
/// could not reach the document-level TOML-validity
/// class through the public surface, and now it
/// does not have to.

fn refusal_text(refusal: Refusal) -> String {
    match refusal {
        Refusal::NoConfig => "no provider configuration resolved".to_string(),
        Refusal::NoKey => {
            "the selected provider's API key is not available (its environment \
             variable is not set)"
                .to_string()
        }
        Refusal::CredentialAbsent => {
            "the selected provider's stored credential is not in the credential \
             store — run gev in a terminal to be prompted for it, or add it in \
             gev-editor"
                .to_string()
        }
        Refusal::StoreUnavailable => {
            "the credential store is unavailable, so the stored credential \
             cannot be read"
                .to_string()
        }
        Refusal::StoreDenied => "the credential store refused access".to_string(),
        Refusal::StoreCancelled => "credential access was cancelled".to_string(),
        Refusal::StoreIntegrity => {
            "the credential store's data is not trustworthy".to_string()
        }
        Refusal::OriginMismatch => {
            "the provider's endpoint no longer matches the stored credential's \
             bound origin — the credential was withheld and nothing was sent"
                .to_string()
        }
        Refusal::InsecureDestination => {
            "the provider's endpoint is not HTTPS; a stored credential is never \
             sent over plain HTTP"
                .to_string()
        }
        Refusal::NoModel => {
            "the selected provider has no model chosen — pick one in gev-editor"
                .to_string()
        }
        Refusal::SelectedProviderRejected => {
            "the selected provider is blocked and will not be sent to".to_string()
        }
    }
}

// ---- Terminal prompting (A8b) --------------------
//
// The setup dialogue's presentation seam. The real
// terminal implementation writes prompts to stderr
// (stdout stays the answer channel) and reads from
// stdin; crossterm serves the raw-mode surfaces —
// the secret prompt (plan B3: std has no echo
// control on either platform) and, since the A8e
// follow-up, the `gev model` picker's key loop.
// Tests drive the same seam with a scripted
// prompt, so the whole flow is testable without a
// real TTY and no mocking framework is involved.

trait Prompt {
    /// Whether prompts can run at all: an
    /// interactive terminal is attached. When this
    /// is false the flow must refuse, never read.
    fn interactive(&self) -> bool;
    /// Whether this prompt is the REAL terminal
    /// (the interactive `gev model` picker drives
    /// crossterm raw mode directly and opens only
    /// over it — a scripted seam, however
    /// interactive it claims to be, gets the plain
    /// status report instead).
    fn is_terminal(&self) -> bool {
        false
    }
    /// A progress/explanation line (stderr in the
    /// real terminal; recorded under test).
    fn note(&mut self, text: &str);
    /// Copy `text` to the system clipboard by the
    /// platform's mechanism (the Win32 clipboard
    /// API on Windows, an OSC 52 sequence on
    /// stderr elsewhere) and report whether the
    /// copy succeeded. Only the real terminal
    /// attempts anything; scripted seams record
    /// the attempt and script its outcome. The
    /// default attempts nothing and reports
    /// failure, so a seam that does not model a
    /// terminal can never claim a copy.
    fn copy_to_clipboard(&mut self, _text: &str) -> bool {
        false
    }
    /// A visible one-line answer; `None` when the
    /// user cancels (Esc/Ctrl-C) or input ends.
    fn line(&mut self, label: &str) -> Option<String>;
    /// A masked one-line answer (the API key);
    /// `None` on cancel/end. The value is never
    /// echoed, logged or placed in argv.
    fn secret(&mut self, label: &str) -> Option<String>;
    /// An explicit yes/no: only an entered `y`
    /// (any case) is yes — the consent discipline
    /// (an accidental or empty answer is no).
    fn confirm(&mut self, label: &str) -> bool;
}

struct TerminalPrompt {
    interactive: bool,
}

impl TerminalPrompt {
    fn new() -> TerminalPrompt {
        use std::io::IsTerminal;
        TerminalPrompt {
            interactive: std::io::stdin().is_terminal() && std::io::stderr().is_terminal(),
        }
    }

    fn read_line(&self, label: &str) -> Option<String> {
        eprint!("{label}");
        let _ = std::io::stderr().flush();
        let mut buf = String::new();
        match std::io::stdin().lock().read_line(&mut buf) {
            Ok(0) => None,
            Ok(_) => Some(buf.trim_end_matches(['\n', '\r']).to_string()),
            Err(_) => None,
        }
    }
}

impl Prompt for TerminalPrompt {
    fn interactive(&self) -> bool {
        self.interactive
    }

    fn is_terminal(&self) -> bool {
        self.interactive
    }

    fn note(&mut self, text: &str) {
        eprintln!("{text}");
    }

    fn copy_to_clipboard(&mut self, text: &str) -> bool {
        platform_clipboard_copy(text)
    }

    fn line(&mut self, label: &str) -> Option<String> {
        if !self.interactive {
            return None;
        }
        self.read_line(label)
    }

    fn secret(&mut self, label: &str) -> Option<String> {
        if !self.interactive {
            return None;
        }
        eprint!("{label}");
        let _ = std::io::stderr().flush();
        if crossterm::terminal::enable_raw_mode().is_err() {
            return None;
        }
        // Bracketed paste lets the terminal deliver
        // a paste as ONE event (handled in the entry
        // loop); the cursor is explicitly shown —
        // the entry's feedback is the mask glyphs
        // plus a live cursor at the entry position.
        let _ = crossterm::execute!(
            std::io::stderr(),
            crossterm::event::EnableBracketedPaste,
            crossterm::cursor::Show
        );
        let result = read_secret_key(label.chars().count());
        let _ = crossterm::execute!(
            std::io::stderr(),
            crossterm::event::DisableBracketedPaste
        );
        let _ = crossterm::terminal::disable_raw_mode();
        eprintln!();
        result
    }

    fn confirm(&mut self, label: &str) -> bool {
        if !self.interactive {
            return false;
        }
        match self.read_line(label) {
            Some(text) => text.trim().eq_ignore_ascii_case("y"),
            None => false,
        }
    }
}

/// One input event for the masked entry, in the
/// component's own terms (translated from
/// crossterm events by `read_secret_key`, driven
/// directly under test).
enum SecretEvent {
    Char(char),
    /// A bracketed paste: the whole pasted string
    /// in one event.
    Paste(String),
    Backspace,
    Enter,
    Cancel,
}

/// What one fed event did to the entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SecretStep {
    Pending,
    Done,
    Cancelled,
}

/// The masked key entry's state (A8e follow-up,
/// Jojo's hands-on report): the value accumulates
/// here and is NEVER rendered — what is rendered
/// is one mask glyph per character, so typing and
/// pasting produce visible feedback (the mask
/// grows, the cursor sits after the last glyph)
/// while the key itself stays off the screen.
/// Control characters cannot enter the value:
/// a credential cannot hold them (the store path
/// refuses them), and a paste's line breaks must
/// not smuggle extra lines into the entry.
struct SecretEntry {
    value: String,
}

impl SecretEntry {
    fn new() -> SecretEntry {
        SecretEntry { value: String::new() }
    }

    fn feed(&mut self, event: SecretEvent) -> SecretStep {
        match event {
            SecretEvent::Char(c) => {
                if !c.is_control() {
                    self.value.push(c);
                }
                SecretStep::Pending
            }
            SecretEvent::Paste(text) => {
                for c in text.chars() {
                    if !c.is_control() {
                        self.value.push(c);
                    }
                }
                SecretStep::Pending
            }
            SecretEvent::Backspace => {
                self.value.pop();
                SecretStep::Pending
            }
            SecretEvent::Enter => SecretStep::Done,
            SecretEvent::Cancel => SecretStep::Cancelled,
        }
    }

    /// The rendered form: one mask glyph per
    /// character in the value, and nothing else —
    /// the value never appears in it.
    fn mask(&self) -> String {
        "•".repeat(self.value.chars().count())
    }

    fn take(self) -> String {
        self.value
    }
}

/// Draw the entry at its position (just past the
/// caller's label): the mask glyphs, the rest of
/// the line cleared (a backspace leaves no stale
/// glyph), and the cursor shown — printing the
/// mask leaves the cursor immediately after the
/// last glyph, at the entry position.
fn draw_secret_entry(entry: &SecretEntry, label_columns: usize) {
    use crossterm::terminal::{Clear, ClearType};
    let _ = crossterm::execute!(
        std::io::stderr(),
        crossterm::cursor::MoveToColumn(label_columns as u16),
        crossterm::style::Print(entry.mask()),
        Clear(ClearType::UntilNewLine),
        crossterm::cursor::Show
    );
}

/// Read one masked line under raw mode, rendering
/// the entry's mask as it grows. The root cause
/// this replaces (A8e follow-up record): the old
/// loop matched only `Event::Key` and echoed
/// NOTHING — no mask, no cursor movement — so
/// typed input was invisible, and a paste the
/// terminal delivered as a single `Event::Paste`
/// (or a burst the user could not see landing)
/// looked exactly like a dead prompt, "not even a
/// blink cursor". Bracketed paste is now enabled
/// by the caller and `Event::Paste` feeds the
/// entry whole; a paste that arrives as ordinary
/// key events still registers char by char.
fn read_secret_key(label_columns: usize) -> Option<String> {
    use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
    let mut entry = SecretEntry::new();
    draw_secret_entry(&entry, label_columns);
    loop {
        let event = match event::read() {
            Ok(Event::Key(key)) => {
                if key.kind == KeyEventKind::Release {
                    continue;
                }
                match key.code {
                    KeyCode::Enter => SecretEvent::Enter,
                    KeyCode::Esc => SecretEvent::Cancel,
                    KeyCode::Backspace => SecretEvent::Backspace,
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        SecretEvent::Cancel
                    }
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        SecretEvent::Char(c)
                    }
                    _ => continue,
                }
            }
            Ok(Event::Paste(text)) => SecretEvent::Paste(text),
            Ok(_) => continue,
            Err(_) => return None,
        };
        match entry.feed(event) {
            SecretStep::Pending => draw_secret_entry(&entry, label_columns),
            SecretStep::Done => return Some(entry.take()),
            SecretStep::Cancelled => return None,
        }
    }
}

// ---- The setup flow (A8b) -------------------------
//
// The editor's A6g setup semantics in terminal
// form, over the SAME gev-ai operations the panel
// drives (manage::setup_credential / add_provider /
// select paths, gevcard's consent contract, the
// shared state transaction for the model pick).
// Nothing about authentication or provider
// management is re-implemented here: this layer
// asks the questions and reports the outcomes.

type Store = std::sync::Arc<dyn gev_ai::client::CredentialStore>;

fn store_ref(store: Option<&Store>) -> Option<&dyn gev_ai::client::CredentialStore> {
    store.map(|s| &**s)
}

fn key_resolution_text(resolution: gev_ai::client::KeyResolution) -> String {
    use gev_ai::client::KeyResolution;
    match resolution {
        KeyResolution::Key(_) => "a key resolved".to_string(),
        KeyResolution::NoKey => "the provider needs no key".to_string(),
        KeyResolution::Missing => {
            "the provider's API key environment variable is not set".to_string()
        }
        KeyResolution::CredentialAbsent => refusal_text(Refusal::CredentialAbsent),
        KeyResolution::StoreUnavailable => refusal_text(Refusal::StoreUnavailable),
        KeyResolution::StoreDenied => refusal_text(Refusal::StoreDenied),
        KeyResolution::StoreCancelled => refusal_text(Refusal::StoreCancelled),
        KeyResolution::StoreIntegrity => refusal_text(Refusal::StoreIntegrity),
        KeyResolution::OriginMismatch => refusal_text(Refusal::OriginMismatch),
        KeyResolution::InsecureDestination => {
            refusal_text(Refusal::InsecureDestination)
        }
    }
}

fn install_store(ai_path: &Path) -> Result<Option<Store>, String> {
    gev_ai::gevcard::installed_store(ai_path).map_err(|e| e.to_string())
}

/// Store `key` for `cfg`'s provider through the
/// management layer's setup wrapper — the CLI form
/// of the editor's shared `ai_store_key` step:
/// envelope construction under the endpoint-origin
/// binding, consent threading (Withheld first; only
/// the terminal consent question's own `y` retries
/// Approved), and the outcome classes reported as
/// themselves. `Ok(())` means a store landed
/// (complete, or partial-with-the-pointer-warning
/// announced); `Err(exit)` means the flow refuses
/// with that exit code and nothing further happens.
fn store_key_with_consent(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    cfg: &AiConfig,
    key: &str,
) -> Result<(), i32> {
    use gev_ai::gevcard::{PlaintextConsent, SetupOutcome, SetupRefusal};
    if key.chars().any(|c| c.is_control()) {
        prompt.note(
            "gev: the key contains characters a credential cannot hold — nothing was stored.",
        );
        return Err(1);
    }
    let Some(origin) = gev_ai::client::endpoint_origin(&cfg.base_url) else {
        prompt.note(&format!(
            "gev: {}'s endpoint has no usable origin — the key cannot be bound to it, so nothing was stored.",
            cfg.provider_name
        ));
        return Err(1);
    };
    let envelope = match gev_ai::client::CredentialEnvelope::new(origin.canonical(), key.to_string())
    {
        Ok(envelope) => envelope,
        Err(e) => {
            prompt.note(&format!("gev: the key cannot be stored: {e}"));
            return Err(1);
        }
    };
    let mut consent = PlaintextConsent::Withheld;
    loop {
        match gev_ai::manage::setup_credential(ai_path, consent, &cfg.credential, &envelope) {
            Ok(SetupOutcome::Complete { report, .. }) => {
                let backend = match report.backend {
                    gev_ai::gevcard::StorageBackend::Keyring => "the keyring",
                    gev_ai::gevcard::StorageBackend::File => {
                        "the plaintext file backend (gevcard.toml)"
                    }
                };
                prompt.note(&format!(
                    "gev: key stored (credential {}, in {}).",
                    cfg.credential, backend
                ));
                return Ok(());
            }
            Ok(SetupOutcome::Partial {
                report,
                pointer_failure,
            }) => {
                let backend = match report.backend {
                    gev_ai::gevcard::StorageBackend::Keyring => "the keyring",
                    gev_ai::gevcard::StorageBackend::File => {
                        "the plaintext file backend (gevcard.toml)"
                    }
                };
                prompt.note(&format!(
                    "gev: the key was stored in {backend}, but the storage pointer could not be saved: {pointer_failure} — the credential may not be found until the [gevcard] policy in ai.toml is repaired."
                ));
                return Ok(());
            }
            Ok(SetupOutcome::Refused(SetupRefusal::PlaintextNotApproved)) => {
                // The one refusal that is a question,
                // not an answer: ask it, in the
                // terminal, with the plaintext fact
                // stated before the answer.
                prompt.note(
                    "gev: the credential would be stored in a PLAINTEXT file \
                     (gevcard.toml, beside ai.toml), protected only by your \
                     account's file permissions — no OS keyring storage \
                     applies for this configuration.",
                );
                if prompt.confirm("Store the key in the plaintext file? [y/N] ") {
                    consent = PlaintextConsent::Approved;
                    continue;
                }
                prompt.note(
                    "gev: consent declined — nothing was stored. The provider \
                     stays configured but unauthenticated; run gev in a \
                     terminal and approve, or add the key in gev-editor.",
                );
                return Err(1);
            }
            Ok(SetupOutcome::Refused(refusal)) => {
                prompt.note(&format!("gev: the credential was not stored: {refusal}"));
                return Err(1);
            }
            Err(failure) => {
                prompt.note(&format!(
                    "gev: the credential could not be saved: {failure}"
                ));
                return Err(1);
            }
        }
    }
}

/// The provider-driven key prompt (A6g's rule, CLI
/// form): a Stored provider whose credential is
/// ABSENT prompts; the stored key then resolves or
/// the flow refuses with the resolution's own
/// class. Callers have already established the
/// terminal is interactive.
fn prompt_for_key(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    cfg: &AiConfig,
) -> Result<(), i32> {
    prompt.note(&format!(
        "gev: {} needs an API key before it can answer.",
        cfg.provider_name
    ));
    let Some(key) = prompt.secret("API key (input hidden): ") else {
        prompt.note(
            "gev: no key entered — the provider stays configured but unauthenticated.",
        );
        return Err(1);
    };
    if key.is_empty() {
        prompt.note(
            "gev: no key entered — the provider stays configured but unauthenticated.",
        );
        return Err(1);
    }
    store_key_with_consent(prompt, ai_path, cfg, &key)
}

/// First-run provider creation (no `ai.toml` yet):
/// the default OpenRouter template, the Ollama
/// profile (keyless, URL-first), or a Custom
/// provider with a user-supplied endpoint, added
/// and selected through the management layer.
/// Returns `Some(exit)` when the flow must stop.
fn first_run(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
) -> Option<i32> {
    prompt.note("gev: no provider is configured yet — let's set one up.");
    let Some(choice) = prompt.line(
        "Provider — press Enter for OpenRouter (the default), type 'ollama' for a local Ollama, or 'custom' for your own endpoint: ",
    ) else {
        prompt.note("gev: setup cancelled — nothing was created.");
        return Some(1);
    };
    let choice = choice.trim().to_string();
    if choice.is_empty() {
        gev_ai::client::ensure_template_at(ai_path);
        prompt.note(&format!(
            "gev: created the default AI configuration ({} — provider: OpenRouter, stored key).",
            ai_path.display()
        ));
        return None;
    }
    if choice.eq_ignore_ascii_case("ollama") {
        // The Ollama profile (Jojo, 2026-12-11):
        // no key exists, so the URL is the only
        // question — Enter takes the local default.
        let Some(raw) = prompt.line(&format!(
            "Ollama base URL (press Enter for {}): ",
            gev_ai::client::OLLAMA_BASE_URL
        )) else {
            prompt.note("gev: setup cancelled — nothing was created.");
            return Some(1);
        };
        let trimmed = raw.trim().trim_end_matches('/');
        let mut provider = gev_ai::client::Provider::default_ollama();
        if !trimmed.is_empty() {
            provider.base_url = trimmed.to_string();
        }
        let Some(state_path) = state_path else {
            prompt.note(
                "gev: no state file location could be resolved, so the provider cannot be saved.",
            );
            return Some(1);
        };
        gev_ai::client::ensure_template_at(ai_path);
        return add_first_run_provider(prompt, ai_path, state_path, &provider);
    }
    if !choice.eq_ignore_ascii_case("custom") {
        prompt.note(
            "gev: answer 'ollama', 'custom', or press Enter for the default provider — nothing was created.",
        );
        return Some(1);
    }
    let Some(name) = prompt
        .line("Provider name: ")
        .map(|s| s.trim().to_string())
    else {
        prompt.note("gev: setup cancelled — nothing was created.");
        return Some(1);
    };
    if name.is_empty() {
        prompt.note("gev: a provider name is required — nothing was created.");
        return Some(1);
    }
    let Some(base_url) = prompt
        .line("Base URL (e.g. https://example.com/v1): ")
        .map(|s| s.trim().trim_end_matches('/').to_string())
    else {
        prompt.note("gev: setup cancelled — nothing was created.");
        return Some(1);
    };
    if base_url.is_empty() {
        prompt.note("gev: a base URL is required — nothing was created.");
        return Some(1);
    }
    let Some(state_path) = state_path else {
        prompt.note(
            "gev: no state file location could be resolved, so the provider cannot be saved.",
        );
        return Some(1);
    };
    // The template lands first (the default
    // provider and the [gevcard] policy home), then
    // the custom provider joins it through the
    // management layer and is selected by the add
    // itself — the editor's add semantics exactly.
    gev_ai::client::ensure_template_at(ai_path);
    let credential = gev_ai::manage::generate_credential_id(ai_path, state_path, &name);
    let provider = gev_ai::client::Provider {
        name: name.clone(),
        base_url,
        model: String::new(),
        api_key_env: String::new(),
        auth: gev_ai::client::AuthMethod::Stored,
        credential,
    };
    add_first_run_provider(prompt, ai_path, state_path, &provider)
}

/// Add a first-run provider through the management
/// layer and report the outcome in the first-run
/// flow's terms: the add itself selects the
/// provider (the editor's add semantics exactly).
/// Returns `Some(exit)` when the flow must stop.
fn add_first_run_provider(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: &Path,
    provider: &gev_ai::client::Provider,
) -> Option<i32> {
    let outcome = gev_ai::manage::add_provider(ai_path, state_path, provider);
    use gev_ai::manage::{AddDefinition, SelectionHalf};
    match &outcome.definition {
        AddDefinition::Appended { .. }
        | AddDefinition::StoredInState { .. }
        | AddDefinition::AlreadyCommitted => {}
        AddDefinition::Rejected(failure) => {
            prompt.note(&format!(
                "gev: the provider was not added: {failure:?} — nothing was created."
            ));
            return Some(1);
        }
        AddDefinition::Failed(failure) => {
            prompt.note(&format!(
                "gev: the provider could not be added: {failure} — nothing was created."
            ));
            return Some(1);
        }
    }
    if !matches!(outcome.selection, SelectionHalf::Landed { .. }) {
        prompt.note(
            "gev: the provider was added but could not be selected; select it in gev-editor, then ask again.",
        );
        return Some(1);
    }
    prompt.note(&format!("gev: provider {} added and selected.", provider.name));
    None
}

/// The model step: a resolved provider with no
/// model yet gets one before the question proceeds
/// — automatic discovery first (the A6g rule), an
/// interactive pick from what discovery returns,
/// and manual entry as the fallback when discovery
/// fails or returns nothing. The pick persists
/// through the shared AI state transaction, so the
/// editor sees the same remembered model.
fn ensure_model(
    prompt: &mut dyn Prompt,
    state_path: Option<&Path>,
    cfg: &mut AiConfig,
    store: Option<&Store>,
) -> Result<(), i32> {
    let key = gev_ai::client::resolve_key_live(cfg, store_ref(store)).into_key();
    prompt.note(&format!(
        "gev: provider {} has no model yet — fetching its model list…",
        cfg.provider_name
    ));
    let discovered = if cfg.auth == gev_ai::client::AuthMethod::Stored {
        gev_ai::client::list_models_stored(&cfg.base_url, key.as_deref())
    } else {
        gev_ai::client::list_models(&cfg.base_url, key.as_deref())
    };
    let model = match discovered {
        Ok(models) if !models.is_empty() => {
            if !prompt.interactive() {
                prompt.note(&format!(
                    "gev: {} — pick one in gev-editor, or run gev in a terminal to choose.",
                    refusal_text(Refusal::NoModel)
                ));
                return Err(1);
            }
            for (i, m) in models.iter().enumerate() {
                prompt.note(&format!("  {}  {}", i + 1, m.id));
            }
            let pick = prompt.line(&format!(
                "pick a model [1-{}, or Enter to skip]: ",
                models.len()
            ));
            match pick {
                Some(text) if !text.trim().is_empty() => {
                    match text.trim().parse::<usize>() {
                        Ok(n) if (1..=models.len()).contains(&n) => {
                            models[n - 1].id.clone()
                        }
                        _ => {
                            prompt.note(
                                "gev: that is not one of the listed models — no model was chosen.",
                            );
                            return Err(1);
                        }
                    }
                }
                _ => {
                    prompt.note(&format!(
                        "gev: {} — pick one in gev-editor, then ask again.",
                        refusal_text(Refusal::NoModel)
                    ));
                    return Err(1);
                }
            }
        }
        Ok(_) => {
            prompt.note("gev: model discovery returned no models — type a model name instead.");
            match manual_model(prompt, cfg) {
                Some(model) => model,
                None => return Err(1),
            }
        }
        Err(e) => {
            prompt.note(&format!(
                "gev: model discovery failed ({e}) — type a model name instead."
            ));
            match manual_model(prompt, cfg) {
                Some(model) => model,
                None => return Err(1),
            }
        }
    };
    let Some(state_path) = state_path else {
        prompt.note(
            "gev: no state file location could be resolved, so the model choice cannot be saved.",
        );
        return Err(1);
    };
    let ops = [gev_ai::aistate::AiStateOp::SetAiModel {
        provider: cfg.provider_name.clone(),
        model: model.clone(),
    }];
    if let Err(e) = gev_ai::aistate::transact_state(
        state_path,
        &gev_ai::persist::TransactOpts::default(),
        &ops,
    ) {
        prompt.note(&format!("gev: the model choice could not be saved: {e}"));
        return Err(1);
    }
    prompt.note(&format!(
        "gev: model {model} remembered for {}.",
        cfg.provider_name
    ));
    cfg.model = model;
    Ok(())
}

fn manual_model(prompt: &mut dyn Prompt, cfg: &AiConfig) -> Option<String> {
    if !prompt.interactive() {
        prompt.note(&format!(
            "gev: {} — pick one in gev-editor, or run gev in a terminal to enter one.",
            refusal_text(Refusal::NoModel)
        ));
        return None;
    }
    let entered = prompt.line("type a model name: ")?;
    let entered = entered.trim().to_string();
    if entered.is_empty() {
        prompt.note(&format!(
            "gev: {} — no model name was entered.",
            refusal_text(Refusal::NoModel)
        ));
        return None;
    }
    let _ = cfg;
    Some(entered)
}

/// Everything before the turn: configuration,
/// first-run setup when needed, the checked slice
/// load, resolution, the provider-driven key gate
/// and the model step. On success the resolved
/// config and the installed store are ready for
/// the session; on failure the exit code is
/// returned and every refusal has been announced.
/// Invocation-local selection (A8f): the
/// `--provider` / `--model` flags. They steer THIS
/// invocation's resolution and nothing else — no
/// state is written for them (the state file's
/// bytes are unchanged by an override ask, pinned
/// at binary level), and they ride the existing
/// resolution, so the block semantics are the
/// engine's, not a parallel path.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Selection {
    provider: Option<String>,
    model: Option<String>,
}

impl Selection {
    /// The no-override selection (the test flows'
    /// spelling of the standing selection).
    #[cfg(test)]
    const NONE: Selection = Selection {
        provider: None,
        model: None,
    };

    fn active(&self) -> bool {
        self.provider.is_some() || self.model.is_some()
    }
}

/// Resolve the invocation's config: with no
/// provider override, the established
/// `resolve_for_use` over the checked slice (a
/// `--model` override then replaces the resolved
/// model for this invocation). With a provider
/// override, the merged set resolves with the
/// named provider as the explicit selection —
/// `AiProviders::resolve`'s own walk, so a name
/// under a removal block or an auth rejection
/// resolves to the blocked stand-in and refuses
/// in `prepare` exactly as a blocked selection
/// does; the override never lifts a block and
/// never falls through to a substitute. A name
/// that is none of those — not listed, not
/// blocked, not rejected — is an unknown provider:
/// an error, not a fallthrough.
fn resolve_selection(
    providers: &AiProviders,
    slice: &gev_ai::aistate::AiSlice,
    sel: &Selection,
) -> Result<AiConfig, String> {
    let Some(name) = &sel.provider else {
        let mut cfg = providers.resolve_for_use(slice);
        if let Some(model) = &sel.model {
            cfg.model = model.clone();
        }
        return Ok(cfg);
    };
    let merged = providers.merged_with_state(slice);
    let known = merged.provider_named(name).is_some()
        || merged
            .selection_blocks
            .iter()
            .any(|b| &b.provider_name == name)
        || merged.auth_rejections.iter().any(|r| &r.name == name);
    if !known {
        return Err(format!(
            "no provider named '{name}' is configured — see `gev model \
             list`. Nothing was sent."
        ));
    }
    let model_override = sel.model.as_deref().or_else(|| slice.model_for(name));
    Ok(merged.resolve(Some(name), model_override))
}

fn prepare(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
    sel: &Selection,
) -> Result<(AiConfig, Option<Store>, Option<String>), i32> {
    prepare_for_backend(prompt, ai_path, state_path, sel)
}

/// Embedded preparation: the invoking process resolves the
/// configuration it will itself execute under. Daemon-mode asks do
/// not come through here at all — the daemon is the executing
/// runtime and resolves for itself (PG2); the client prepares
/// nothing for it beyond the document and the log setting.
fn prepare_for_backend(
    prompt: &mut dyn Prompt,
    ai_path: &Path,
    state_path: Option<&Path>,
    sel: &Selection,
) -> Result<(AiConfig, Option<Store>, Option<String>), i32> {
    if !ai_path.exists() {
        if !prompt.interactive() {
            eprintln!(
                "gev: no provider is configured yet (no ai.toml at {}). \
                 First-run setup needs a terminal — run gev in a terminal \
                 once, or configure a provider in gev-editor.",
                ai_path.display()
            );
            return Err(1);
        }
        if let Some(code) = first_run(prompt, ai_path, state_path) {
            return Err(code);
        }
    }
    let slice = match state_path {
        Some(path) => match gev_ai::aistate::load_from_path_checked(path) {
            Ok(slice) => slice,
            Err(reason) => {
                eprintln!(
                    "gev: the AI state file at {} could not be read reliably \
                     ({reason}); refusing to ask over stale security state. \
                     Fix or remove the file, or open gev-editor.",
                    path.display()
                );
                return Err(1);
            }
        },
        None => gev_ai::aistate::AiSlice::default(),
    };

    let providers = AiProviders::load_from(ai_path);
    // The configured research-log directory rides
    // along for the --log path: the merge inside
    // resolve_for_use clones the file's set, so the
    // value here is the resolved set's own.
    let log_dir_cfg = providers.log_dir.clone();
    let mut cfg: AiConfig = match resolve_selection(&providers, &slice, sel) {
        Ok(cfg) => cfg,
        Err(message) => {
            eprintln!("gev: {message}");
            return Err(1);
        }
    };

    if let Some(block) = &cfg.selection_block {
        eprintln!(
            "gev: the selected provider '{}' is blocked: {}. Nothing was \
             sent. Repair the provider or select another in gev-editor.",
            block.provider_name, block.reason
        );
        return Err(1);
    }
    // The installed credential store, when the
    // persisted gevcard policy selects one. A
    // policy that cannot be loaded is a named
    // failure, never a silent keyless send.
    let mut store = match install_store(ai_path) {
        Ok(store) => store,
        Err(e) => {
            eprintln!("gev: the credential store policy could not be loaded: {e}");
            return Err(1);
        }
    };

    // The provider-driven key gate: only a genuinely
    // ABSENT stored credential prompts (the A6g
    // rule). Every other resolution class reports
    // as itself and never re-prompts.
    let resolution =
        gev_ai::client::resolve_key_live(&cfg, store_ref(store.as_ref()));
    use gev_ai::client::KeyResolution;
    // Absence, in the editor's exact sense (A6g
    // follow-up 2): the store holds no such
    // credential (CredentialAbsent), OR no backend
    // has been chosen yet — `installed_store` is
    // Ok(None) under `storage = "auto"` with no
    // persisted pointer, resolution reports
    // StoreUnavailable, and nothing has ever been
    // stored, so the truthful class is absence and
    // the provider-driven prompt applies. A
    // StoreUnavailable WITH a store installed (or
    // an uninstallable policy) keeps its own class
    // and never prompts.
    let absent = resolution == KeyResolution::CredentialAbsent
        || (resolution == KeyResolution::StoreUnavailable
            && cfg.auth == gev_ai::client::AuthMethod::Stored
            && store.is_none());
    match resolution {
        KeyResolution::Key(_) | KeyResolution::NoKey => {}
        _ if absent => {
            if !prompt.interactive() {
                eprintln!(
                    "gev: {}. Setup needs a terminal — run gev in a \
                     terminal once to be prompted for the key, or add it \
                     in gev-editor. Nothing was sent.",
                    refusal_text(Refusal::CredentialAbsent)
                );
                return Err(1);
            }
            prompt_for_key(prompt, ai_path, &cfg)?;
            // Re-resolve against a freshly installed
            // store: the setup may have persisted the
            // backend pointer the first install read
            // before it existed.
            store = match install_store(ai_path) {
                Ok(store) => store,
                Err(e) => {
                    eprintln!(
                        "gev: the credential store policy could not be loaded: {e}"
                    );
                    return Err(1);
                }
            };
            let again =
                gev_ai::client::resolve_key_live(&cfg, store_ref(store.as_ref()));
            match again {
                KeyResolution::Key(_) | KeyResolution::NoKey => {}
                other => {
                    eprintln!("gev: {}", key_resolution_text(other));
                    return Err(1);
                }
            }
        }
        KeyResolution::Missing => {
            eprintln!(
                "gev: {} Set {} in your shell, or switch {} to a stored key \
                 in gev-editor (open the provider's edit form and cycle Auth \
                 to stored) — gev never converts an env provider on its own.",
                refusal_text(Refusal::NoKey),
                cfg.api_key_env,
                cfg.provider_name
            );
            return Err(1);
        }
        other => {
            eprintln!("gev: {}", key_resolution_text(other));
            return Err(1);
        }
    }

    if cfg.model.trim().is_empty() {
        if sel.active() {
            // An invocation override cannot save a model pick.
            eprintln!("gev: {}", refusal_text(Refusal::NoModel));
            return Err(1);
        }
        ensure_model(prompt, state_path, &mut cfg, store.as_ref())?;
    }

    Ok((cfg, store, log_dir_cfg))
}

/// The plain-words name of a freshness change
/// (A8d), for the pre-dispatch refusal: what
/// changed, in the terms the user can act on.
fn freshness_change_text(
    change: gev_ai::client::FreshnessChange,
    installed: &AiConfig,
    fresh: &AiConfig,
) -> String {
    use gev_ai::client::FreshnessChange;
    match change {
        FreshnessChange::ProviderBlocked => format!(
            "the selected provider '{}' was removed or is now blocked",
            installed.provider_name
        ),
        FreshnessChange::ProviderChanged => format!(
            "the selected provider changed from '{}' to '{}'",
            installed.provider_name, fresh.provider_name
        ),
        FreshnessChange::EndpointChanged => format!(
            "the endpoint for '{}' changed from {} to {}",
            installed.provider_name, installed.base_url, fresh.base_url
        ),
        FreshnessChange::AuthChanged => format!(
            "the authentication method for '{}' changed",
            installed.provider_name
        ),
        FreshnessChange::CredentialChanged => format!(
            "the credential reference for '{}' changed",
            installed.provider_name
        ),
        FreshnessChange::ModelChanged => format!(
            "the model for '{}' changed from {} to {}",
            installed.provider_name, installed.model, fresh.model
        ),
    }
}

/// A8d (W2): the CLI's pre-dispatch freshness
/// check. `prepare` resolved `installed` at the
/// start of this invocation — but the interactive
/// setup it may have run (key entry, model
/// discovery and pick) can take minutes, and
/// another process can change the configuration
/// in that gap. Immediately before the turn is
/// dispatched, this re-resolves from FRESH state
/// (the checked slice load — fail closed on an
/// unreliable read — a fresh `ai.toml` load, the
/// one snapshot assembly through
/// `resolve_for_use`) and compares the six
/// security fields (`freshness_change`). Any
/// difference refuses before dispatch: nothing is
/// transmitted, the fresh values are never
/// silently adopted for this turn, and the
/// recovery is explicit — re-run, since each
/// invocation resolves fresh anyway.
fn verify_fresh_before_dispatch(
    ai_path: &Path,
    state_path: Option<&Path>,
    installed: &AiConfig,
    sel: &Selection,
) -> Result<(), i32> {
    let slice = match state_path {
        Some(path) => match gev_ai::aistate::load_from_path_checked(path) {
            Ok(slice) => slice,
            Err(reason) => {
                eprintln!(
                    "gev: the AI state file at {} could not be read reliably \
                     ({reason}); refusing to ask over stale security state. \
                     Fix or remove the file, or open gev-editor. Nothing \
                     was sent.",
                    path.display()
                );
                return Err(1);
            }
        },
        None => gev_ai::aistate::AiSlice::default(),
    };
    // The fresh resolution re-applies the
    // invocation's own selection (A8f): the gate
    // compares like with like, so an override is
    // not itself flagged as a change — but an
    // override target that has vanished or been
    // blocked since `prepare` refuses here, as
    // any freshness change does.
    let fresh = match resolve_selection(&AiProviders::load_from(ai_path), &slice, sel) {
        Ok(cfg) => cfg,
        Err(_) => {
            let name = sel.provider.as_deref().unwrap_or_default();
            eprintln!(
                "gev: the provider '{name}' selected for this invocation \
                 is no longer configured — nothing was sent. Run gev \
                 again to ask under the current configuration."
            );
            return Err(1);
        }
    };
    if let Some(change) = gev_ai::client::freshness_change(installed, &fresh) {
        eprintln!(
            "gev: {} since this invocation resolved its configuration — \
             nothing was sent. Run gev again to ask under the current \
             configuration.",
            freshness_change_text(change, installed, &fresh)
        );
        return Err(1);
    }
    Ok(())
}

/// The dispatch boundary after `prepare`: the
/// A8d pre-dispatch freshness check, then the
/// turn itself. Split out so the test flow drives
/// exactly the ask route's post-prepare path.
fn dispatch_after_prepare(
    turn: &Turn,
    cfg: &AiConfig,
    store: Option<Store>,
    log_dir_cfg: Option<&str>,
    log: bool,
    ai_path: &Path,
    state_path: Option<&Path>,
    sel: &Selection,
) -> Result<String, i32> {
    verify_fresh_before_dispatch(ai_path, state_path, cfg, sel)?;
    let announce = format!("gev: asking {} ({})…", cfg.provider_name, cfg.model);
    run_turn(turn, cfg, store, log_dir_cfg, log, &announce, CLI_SYSTEM_PROMPT)
}

/// One ask, fully specified (A8f): the question,
/// its optional document sources (a `--file`
/// path, or piped stdin as context — the route
/// has already refused the two together), the
/// invocation-local selection, and the log flag.
struct AskSpec {
    question: String,
    stdin_context: Option<String>,
    file: Option<String>,
    selection: Selection,
    log: bool,
    backend: daemon::Backend,
}

fn ask(spec: &AskSpec) -> i32 {
    let mut prompt = TerminalPrompt::new();
    ask_with_prompt(spec, &mut prompt)
}

fn ask_with_prompt(spec: &AskSpec, prompt: &mut dyn Prompt) -> i32 {
    let Some(ai_path) = gev_ai::paths::config_file_path_with(&env_get, "ai.toml") else {
        eprintln!(
            "gev: no configuration directory could be resolved (no home \
             directory), so no provider configuration can be loaded"
        );
        return 1;
    };
    let state_path: Option<PathBuf> =
        gev_ai::paths::config_file_path_with(&env_get, "state.toml");
    // The document is built before any provider
    // work: a file that cannot be read refuses
    // the invocation before resolution, setup or
    // network use.
    let turn = match build_turn(spec) {
        Ok(turn) => turn,
        Err(code) => return code,
    };
    let result = if spec.backend == daemon::Backend::Daemon {
        // Daemon mode: the client resolves nothing. The daemon is
        // the executing runtime and the sole configuration
        // authority — it resolves at dispatch under the selection
        // names alone (PG2). The client contributes the document,
        // the question, and the log setting; the configured log
        // directory is read from the providers file for that alone,
        // without resolving a provider.
        if !ai_path.exists() {
            eprintln!("gev: the daemon needs an existing keyless provider configuration");
            return 1;
        }
        let log_dir_cfg = AiProviders::load_from(&ai_path).log_dir;
        daemon::ask(
            &turn,
            &spec.selection,
            CLI_SYSTEM_PROMPT,
            &ai_path,
            spec.log,
            log_dir_cfg.as_deref(),
        )
    } else {
        let (cfg, store, log_dir_cfg) = match prepare_for_backend(
            prompt,
            &ai_path,
            state_path.as_deref(),
            &spec.selection,
        ) {
            Ok(triple) => triple,
            Err(code) => return code,
        };
        dispatch_after_prepare(
            &turn,
            &cfg,
            store,
            log_dir_cfg.as_deref(),
            spec.log,
            &ai_path,
            state_path.as_deref(),
            &spec.selection,
        )
    };
    match result {
        Ok(answer) => {
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            let _ = lock.write_all(answer.as_bytes());
            if !answer.ends_with('\n') {
                let _ = lock.write_all(b"\n");
            }
            let _ = lock.flush();
            0
        }
        Err(code) => code,
    }
}

/// Assemble the turn from the ask's document
/// source: `--file` builds the file's snapshot
/// document; piped stdin becomes the piped-input
/// document; neither is a bare question over the
/// empty document.
fn build_turn(spec: &AskSpec) -> Result<Turn, i32> {
    if let Some(file) = &spec.file {
        let doc = build_file_document(file)?;
        return Ok(Turn::with_doc(&spec.question, doc));
    }
    if let Some(text) = &spec.stdin_context {
        let doc = SnapshotDoc::from_piped(text);
        return Ok(Turn::with_doc(&spec.question, doc));
    }
    Ok(Turn::bare(&spec.question))
}

/// One turn's payload: the question (the log's
/// and the send's own record), the target
/// descriptor the logger records, and the
/// document NEED fetches serve from (`None` —
/// the empty document — for a document-free ask).
/// The first user message is computed at send
/// time from the resolved configuration's
/// context policy (contract C9): the bare
/// question, or the document's policy assembly.
struct Turn {
    question: String,
    target: gev_ai::ailog::TargetInfo,
    doc: Option<SnapshotDoc>,
}

impl Turn {
    fn bare(question: &str) -> Turn {
        Turn {
            question: question.to_string(),
            target: gev_ai::ailog::TargetInfo {
                kind: "document",
                ranges: Vec::new(),
                breadcrumb: String::new(),
            },
            doc: None,
        }
    }

    fn with_doc(question: &str, doc: SnapshotDoc) -> Turn {
        let target = gev_ai::ailog::TargetInfo {
            kind: "document",
            ranges: if doc.lines.is_empty() {
                Vec::new()
            } else {
                vec![(1, doc.lines.len())]
            },
            breadcrumb: doc.name.clone(),
        };
        Turn {
            question: question.to_string(),
            target,
            doc: Some(doc),
        }
    }

    /// The first user message under the resolved
    /// context policy.
    fn first_message(&self, policy: gev_ai::client::ContextPolicy) -> String {
        match &self.doc {
            Some(doc) => doc.context_message(policy, &self.question),
            None => self.question.clone(),
        }
    }
}

/// The CLI's own system prompt: its content, owned
/// here, never the editor's document-protocol core
/// (`gev_ai::context::system_content` — neither
/// called nor changed by this package). Empty for
/// now, by Jojo's directive: a document-free
/// question needs no system instructions, and a
/// blank prompt is the honest starting point. The
/// session is handed it through gev-ai's
/// host-prompt substitution
/// (`Session::set_system_prompt`), so it — not the
/// editor's core — is what reaches the wire.
const CLI_SYSTEM_PROMPT: &str = "";

/// Attach the existing research logger in the process executing the turn.
fn attach_cli_logger(session: &mut Session, logging: &LogSetting) -> Option<String> {
    let (dir, label) = match logging {
        LogSetting::Off => return None,
        LogSetting::MissingDirectory => return Some(
            "gev: --log: no log directory is configured (set log_dir in ai.toml or GEV_AI_LOG_DIR) — asking without logging".into()
        ),
        LogSetting::Directory { path, label } => (path, label),
    };
    // The bootstrap itself — create, scrub-secret
    // registration, the session_start record — is the
    // shared gev-ai helper (PG1); this host keeps only
    // its LogSetting resolution and its failure wording.
    // The key resolution lives inside the closure: it
    // runs only after the logger has been created, so
    // an uncreatable log directory causes no credential
    // access at all (E1).
    let Some(logger) = gev_ai::ailog::bootstrap_logger(dir, session.id(), || {
        let cfg = session.config().expect("the driver installs a config");
        let key = gev_ai::client::resolve_key_live(
            cfg,
            session.credential_store().map(|store| &**store),
        )
        .into_key();
        let record = gev_ai::ailog::session_start_record(
            cfg,
            VERSION,
            key.is_some(),
            label,
            serde_json::json!({"host": "gev-cli"}),
        );
        (vec![key], record)
    }) else {
        return Some(format!("gev: --log: the log directory {label} could not be created — asking without logging"));
    };
    session.attach_logger(logger);
    None
}

fn run_turn(
    turn: &Turn,
    cfg: &AiConfig,
    store: Option<Store>,
    log_dir_cfg: Option<&str>,
    log: bool,
    announce: &str,
    system_prompt: &str,
) -> Result<String, i32> {
    eprintln!("{announce}");
    let logging = LogSetting::resolve(log, log_dir_cfg).unwrap_or_else(|error| {
        eprintln!("gev: --log: {error} — asking without logging");
        LogSetting::Off
    });
    let doc: &dyn HostDocument = match &turn.doc {
        Some(doc) => doc,
        None => &EmptyDoc,
    };
    let mut driver = session_driver::Driver::new(cfg.clone(), store, system_prompt);
    let mut output = session_driver::Output::default();
    driver.drive(
        &turn.question,
        turn.first_message(cfg.context_policy),
        &turn.target,
        doc,
        &logging,
        || false,
        |event| {
            output.apply(event);
            true
        },
    );
    output.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    /// A credential store that counts its reads and
    /// hands out one fixed secret (E1 regression seam).
    /// The counter is shared with the test through an
    /// `Arc`, since the session holds the store behind
    /// the trait object.
    struct CountingStore {
        reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl CountingStore {
        fn counted(&self) {
            self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl gev_ai::client::CredentialStore for CountingStore {
        fn resolve_credential(
            &self,
            _credential: &str,
        ) -> Result<String, gev_ai::client::StoreError> {
            self.counted();
            Ok("sk-cli-test-secret".to_string())
        }

        fn get_credential(
            &self,
            _credential: &str,
        ) -> Result<gev_ai::client::CredentialEnvelope, gev_ai::client::CredentialError> {
            self.counted();
            gev_ai::client::CredentialEnvelope::new(
                "https://example.test",
                "sk-cli-test-secret",
            )
        }
    }

    fn stored_session(store: Store) -> Session {
        let mut session = Session::new();
        let mut cfg = AiConfig {
            provider_name: "stored-prov".to_string(),
            base_url: "https://example.test/v1".to_string(),
            auth: gev_ai::client::AuthMethod::Stored,
            credential: "cred-1".to_string(),
            system_prompt_extra: "the key is sk-cli-test-secret".to_string(),
            ..Default::default()
        };
        cfg.model = "m1".to_string();
        session.set_config(cfg);
        session.attach_store(store);
        session
    }

    #[test]
    fn logger_creation_failure_resolves_no_credentials() {
        let reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let store: Store = std::sync::Arc::new(CountingStore {
            reads: reads.clone(),
        });
        let mut session = stored_session(store);
        // Uncreatable: a regular file as the log path's parent.
        let blocker = std::env::temp_dir().join(format!(
            "gev-cli-log-blocker-{}",
            std::process::id()
        ));
        std::fs::write(&blocker, b"not a directory").unwrap();
        let logging = LogSetting::Directory {
            path: blocker.join("logs"),
            label: "blocked".to_string(),
        };
        let note = attach_cli_logger(&mut session, &logging);
        assert!(
            note.as_deref().is_some_and(|n| n.contains("could not be created")),
            "{note:?}"
        );
        assert!(session.logger().is_none());
        assert_eq!(
            reads.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "creation failure must not resolve credentials (E1)"
        );
        let _ = std::fs::remove_file(&blocker);
    }

    #[test]
    fn logger_creation_success_resolves_once_and_redacts() {
        let reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let store: Store = std::sync::Arc::new(CountingStore {
            reads: reads.clone(),
        });
        let mut session = stored_session(store);
        let base = std::env::temp_dir().join(format!(
            "gev-cli-log-ok-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let logging = LogSetting::Directory {
            path: base.clone(),
            label: base.display().to_string(),
        };
        let note = attach_cli_logger(&mut session, &logging);
        assert_eq!(note, None);
        assert_eq!(
            reads.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "exactly one resolution for the logger"
        );
        let logger = session.logger().expect("logger attached");
        let events = std::fs::read_to_string(logger.session_dir().join("events.jsonl"))
            .expect("events.jsonl written");
        assert!(events.contains("\"session_start\""), "got: {events}");
        assert!(!events.contains("sk-cli-test-secret"), "secret leaked: {events}");
        assert!(events.contains("[redacted]"), "redaction marked: {events}");
        let _ = std::fs::remove_dir_all(&base);
    }



    #[test]
    fn a_bare_word_is_a_question() {
        assert_eq!(path_like_input(&tokens(&["hello"])), None);
    }

    #[test]
    fn a_single_token_with_a_separator_is_path_like() {
        assert_eq!(
            path_like_input(&tokens(&["src/main.rs"])),
            Some("src/main.rs".to_string())
        );
        assert_eq!(
            path_like_input(&tokens(&["src\\main.rs"])),
            Some("src\\main.rs".to_string())
        );
    }

    #[test]
    fn a_single_token_with_a_known_extension_is_path_like() {
        assert_eq!(
            path_like_input(&tokens(&["notes.md"])),
            Some("notes.md".to_string())
        );
        assert_eq!(
            path_like_input(&tokens(&["main.rs"])),
            Some("main.rs".to_string())
        );
    }

    #[test]
    fn a_single_token_naming_an_existing_file_is_path_like() {
        // Cargo.toml exists in the package root the
        // test runs beside; its extension is also
        // known, so use a directory instead: the
        // package's src dir exists and has no
        // extension.
        assert!(token_is_path_like("src"));
    }

    #[test]
    fn two_path_tokens_are_path_like_but_a_sentence_is_not() {
        assert_eq!(
            path_like_input(&tokens(&["src/a.rs", "src/b.rs"])),
            Some("src/a.rs src/b.rs".to_string())
        );
        assert_eq!(path_like_input(&tokens(&["what", "is", "this"])), None);
        // First token path-like, second not: a
        // question that happens to start with a
        // filename.
        assert_eq!(path_like_input(&tokens(&["main.rs", "explained"])), None);
    }

    #[test]
    fn the_delimiter_is_not_special() {
        // Jojo's decision (A8b correction): the `--`
        // delimiter mechanism is REMOVED — there is
        // no bypass for the path-like guard. A `--`
        // first token falls under the ordinary
        // unknown-flag handling: a usage error,
        // whether alone or followed by anything.
        assert_eq!(run(&tokens(&["--"])), 2);
        assert_eq!(run(&tokens(&["--", "main.rs"])), 2);
        assert_eq!(run(&tokens(&["--", "what", "is", "this"])), 2);
    }

    #[test]
    fn the_log_flag_needs_a_question_and_keeps_the_guard() {
        // --log alone is a usage error; --log in
        // front of a path-like token meets the same
        // guard as the plain ask (exit 2, before any
        // config load — these run in-process with no
        // home staged, so reaching the ask would
        // change the code); a second flag after
        // --log is a usage error too.
        assert_eq!(run(&tokens(&["--log"])), 2);
        assert_eq!(run(&tokens(&["--log", "main.rs"])), 2);
        assert_eq!(run(&tokens(&["--log", "--bogus", "hello"])), 2);
        // And --log is not recognised anywhere but
        // the lead.
        assert_eq!(run(&tokens(&["hello", "--log"])), 2);
    }

    // ---- A8f ask grammar -------------------------
    //
    // parse_ask_args is pure, so the flag grammar
    // is pinned here without a process; the stdin
    // roles and the document turns are pinned at
    // binary level in tests/cli_pipes.rs.

    #[test]
    fn ask_flags_lead_and_the_question_follows() {
        let parsed = parse_ask_args(&tokens(&["--file", "src/main.rs", "what", "does", "it", "do"])).unwrap();
        assert_eq!(parsed.file.as_deref(), Some("src/main.rs"));
        assert_eq!(
            parsed.question_tokens.as_deref(),
            Some(&["what".to_string(), "does".to_string(), "it".to_string(), "do".to_string()][..])
        );
        assert!(!parsed.log && parsed.provider.is_none() && parsed.model.is_none());

        // Flags in any leading order, combined.
        let parsed = parse_ask_args(&tokens(&[
            "--provider", "Beta", "--log", "--model", "stub/beta-9", "hello",
        ]))
        .unwrap();
        assert!(parsed.log);
        assert_eq!(parsed.provider.as_deref(), Some("Beta"));
        assert_eq!(parsed.model.as_deref(), Some("stub/beta-9"));
        assert_eq!(
            parsed.question_tokens.as_deref(),
            Some(&["hello".to_string()][..])
        );

        // Flags alone: no question tokens — the
        // question is stdin's to supply (or a usage
        // error when the pipe has nothing).
        let parsed = parse_ask_args(&tokens(&["--provider", "Beta"])).unwrap();
        assert_eq!(parsed.question_tokens, None);
        let parsed = parse_ask_args(&tokens(&[])).unwrap();
        assert_eq!(parsed.question_tokens, None);
        assert!(!parsed.log && parsed.file.is_none());
    }

    #[test]
    fn ask_flag_shapes_are_usage_errors() {
        // A value flag with nothing after it, or
        // another flag where its value belongs.
        assert!(matches!(
            parse_ask_args(&tokens(&["--file"])),
            Err(AskParseError::MissingValue("--file"))
        ));
        assert!(matches!(
            parse_ask_args(&tokens(&["--provider", "--log", "hello"])),
            Err(AskParseError::MissingValue("--provider"))
        ));
        // An unknown leading flag — including the
        // removed `--` delimiter, through the same
        // arm.
        assert!(matches!(
            parse_ask_args(&tokens(&["--bogus", "hello"])),
            Err(AskParseError::UnknownFlag(_))
        ));
        // A flag after the question started.
        assert!(matches!(
            parse_ask_args(&tokens(&["hello", "--file", "x.rs"])),
            Err(AskParseError::FlagInQuestion(_))
        ));
        // And through run(): decided at parse, before
        // stdin or any config load.
        assert_eq!(run(&tokens(&["--file"])), 2);
        assert_eq!(run(&tokens(&["--provider"])), 2);
        assert_eq!(run(&tokens(&["hello", "--model", "x"])), 2);
    }

    // ---- A8h command generation ------------------
    //
    // The `-c` grammar, the shell evidence table,
    // the command prompt, and the output cleaning —
    // all pure, all pinned here. The flow through
    // prepare + the freshness gate + the stub is
    // pinned with the flow tests below; the binary
    // level is cli/tests/cli_command.rs.

    #[test]
    fn command_form_parses_in_its_flag_region() {
        // The plain form.
        let parsed = parse_command_args(&tokens(&["-c", "list files"]))
            .expect("the -c form is present")
            .expect("it parses");
        assert_eq!(parsed.instruction, "list files");
        assert_eq!(parsed.shell, None);
        assert!(!parsed.log);
        // --shell rides after the instruction (the
        // checklist's shape), and before -c alike.
        let parsed = parse_command_args(&tokens(&["-c", "list files", "--shell", "pwsh"]))
            .expect("present")
            .expect("parses");
        assert_eq!(parsed.shell, Some(ShellDialect::PowerShell7));
        let parsed = parse_command_args(&tokens(&["--shell", "bash", "-c", "list files"]))
            .expect("present")
            .expect("parses");
        assert_eq!(parsed.shell, Some(ShellDialect::Bash));
        // The ask flags compose: --log and the
        // invocation-local overrides, on both sides.
        let parsed = parse_command_args(&tokens(&[
            "--log",
            "--provider",
            "Beta",
            "-c",
            "list files",
            "--model",
            "m-1",
        ]))
        .expect("present")
        .expect("parses");
        assert!(parsed.log);
        assert_eq!(parsed.selection.provider.as_deref(), Some("Beta"));
        assert_eq!(parsed.selection.model.as_deref(), Some("m-1"));
        // No `-c` in the flag region — a question
        // that merely mentions it, and a plain ask —
        // are the ask route's, untouched.
        assert!(parse_command_args(&tokens(&["what", "does", "-c", "do"])).is_none());
        assert!(parse_command_args(&tokens(&["--log", "a question"])).is_none());
        assert!(parse_command_args(&tokens(&[])).is_none());
    }

    #[test]
    fn command_form_shapes_are_usage_errors() {
        // No instruction after -c.
        assert!(matches!(
            parse_command_args(&tokens(&["-c"])),
            Some(Err(AskParseError::MissingValue("-c")))
        ));
        // An unknown shell name, decided in the
        // parse — the error lists the supported set.
        assert!(matches!(
            parse_command_args(&tokens(&["-c", "anything", "--shell", "tcsh"])),
            Some(Err(AskParseError::UnknownShell(_)))
        ));
        let rendered = match parse_command_args(&tokens(&["-c", "anything", "--shell", "tcsh"])) {
            Some(Err(err)) => err.render(),
            _ => panic!("the unknown shell is a usage error"),
        };
        assert!(rendered.contains("powershell, pwsh, cmd, bash, sh, zsh, fish"), "{rendered}");
        // A second bare token is not a second
        // instruction.
        assert!(matches!(
            parse_command_args(&tokens(&["-c", "one", "two"])),
            Some(Err(AskParseError::ExtraArgument(_)))
        ));
        // --file belongs to the ask form.
        assert!(matches!(
            parse_command_args(&tokens(&["-c", "one", "--file", "x.rs"])),
            Some(Err(AskParseError::NotWithCommand("--file")))
        ));
        // Through run(): all decided at parse, exit
        // 2, before any config load or request.
        assert_eq!(run(&tokens(&["-c"])), 2);
        assert_eq!(run(&tokens(&["-c", "anything", "--shell", "tcsh"])), 2);
        assert_eq!(run(&tokens(&["-c", "one", "two"])), 2);
    }

    #[test]
    fn command_form_refuses_a_piped_document() {
        // v1 has no document context for -c: a
        // content-bearing pipe beside it is a usage
        // error, decided in the route before any
        // configuration is read. (The whitespace-only
        // pipe — no input at all, by the ask route's
        // rule — proceeds into the command path, so
        // it is pinned at binary level in
        // cli/tests/cli_command.rs, where the child
        // process owns a temp home.)
        assert_eq!(
            run_with_stdin(&tokens(&["-c", "summarize"]), Some("git log output")),
            2
        );
    }

    #[test]
    fn shell_names_distinguish_the_powershell_dialects() {
        // Jojo's ruling: `powershell` is the 5.1
        // dialect, `pwsh` is the 7 dialect — in
        // explicit selection as in detection.
        assert_eq!(parse_shell_dialect("powershell"), Some(ShellDialect::PowerShell51));
        assert_eq!(parse_shell_dialect("pwsh"), Some(ShellDialect::PowerShell7));
        assert_eq!(parse_shell_dialect("cmd"), Some(ShellDialect::Cmd));
        assert_eq!(parse_shell_dialect("bash"), Some(ShellDialect::Bash));
        assert_eq!(parse_shell_dialect("sh"), Some(ShellDialect::Sh));
        assert_eq!(parse_shell_dialect("zsh"), Some(ShellDialect::Zsh));
        assert_eq!(parse_shell_dialect("fish"), Some(ShellDialect::Fish));
        assert_eq!(parse_shell_dialect("tcsh"), None);
        assert_eq!(ShellDialect::PowerShell51.prompt_name(), "Windows PowerShell 5.1");
        assert_eq!(ShellDialect::PowerShell7.prompt_name(), "PowerShell 7");
    }

    #[test]
    fn shell_detection_reads_the_env_evidence() {
        use std::collections::HashMap;
        let detect = |pairs: &[(&str, &str)], windows: bool| {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            detect_shell(&|name| map.get(name).cloned(), windows)
        };
        // pwsh 7's footprint: the versioned module
        // path, and the per-user PowerShell\Modules
        // layout.
        assert_eq!(
            detect(
                &[("PSModulePath", "C:\\Program Files\\PowerShell\\7\\Modules")],
                true
            ),
            (ShellDialect::PowerShell7, ShellBasis::Detected)
        );
        assert_eq!(
            detect(
                &[("PSModulePath", "C:\\Users\\u\\Documents\\PowerShell\\Modules;C:\\Program Files\\PowerShell\\7\\Modules")],
                true
            ),
            (ShellDialect::PowerShell7, ShellBasis::Detected)
        );
        // 5.1's footprint: WindowsPowerShell paths —
        // including its per-user Modules path, whose
        // `powershell\modules` substring must NOT
        // trip the pwsh check (no leading separator
        // before `powershell` there).
        assert_eq!(
            detect(
                &[("PSModulePath", "C:\\Users\\u\\Documents\\WindowsPowerShell\\Modules;C:\\Program Files\\WindowsPowerShell\\Modules")],
                true
            ),
            (ShellDialect::PowerShell51, ShellBasis::Detected)
        );
        // No PowerShell footprint: COMSPEC names cmd.
        assert_eq!(
            detect(&[("COMSPEC", "C:\\Windows\\system32\\cmd.exe")], true),
            (ShellDialect::Cmd, ShellBasis::Detected)
        );
        // No evidence at all on Windows: the family
        // fallback, named as one.
        assert_eq!(detect(&[], true), (ShellDialect::PowerShell51, ShellBasis::Fallback));
        // Unix: the $SHELL basename for the named
        // shells; an unnamed shell or none at all
        // falls back to sh.
        assert_eq!(
            detect(&[("SHELL", "/bin/bash")], false),
            (ShellDialect::Bash, ShellBasis::Detected)
        );
        assert_eq!(
            detect(&[("SHELL", "/usr/local/bin/zsh")], false),
            (ShellDialect::Zsh, ShellBasis::Detected)
        );
        assert_eq!(
            detect(&[("SHELL", "/usr/bin/fish")], false),
            (ShellDialect::Fish, ShellBasis::Detected)
        );
        assert_eq!(
            detect(&[("SHELL", "/bin/tcsh")], false),
            (ShellDialect::Sh, ShellBasis::Fallback)
        );
        assert_eq!(detect(&[], false), (ShellDialect::Sh, ShellBasis::Fallback));
    }

    #[test]
    fn parent_exe_names_map_to_dialects() {
        // The parent layer's recognition set, over
        // exe names as the platforms report them
        // (szExeFile on Windows; the /proc/<ppid>/exe
        // basename on Linux).
        assert_eq!(
            shell_dialect_for_parent_name("pwsh.exe"),
            Some(ShellDialect::PowerShell7)
        );
        assert_eq!(
            shell_dialect_for_parent_name("powershell.exe"),
            Some(ShellDialect::PowerShell51)
        );
        assert_eq!(
            shell_dialect_for_parent_name("bash.exe"),
            Some(ShellDialect::Bash)
        );
        assert_eq!(
            shell_dialect_for_parent_name("bash"),
            Some(ShellDialect::Bash)
        );
        assert_eq!(
            shell_dialect_for_parent_name("cmd.exe"),
            Some(ShellDialect::Cmd)
        );
        assert_eq!(
            shell_dialect_for_parent_name("zsh"),
            Some(ShellDialect::Zsh)
        );
        assert_eq!(
            shell_dialect_for_parent_name("fish"),
            Some(ShellDialect::Fish)
        );
        assert_eq!(
            shell_dialect_for_parent_name("sh"),
            Some(ShellDialect::Sh)
        );
        // Debian's /bin/sh IS dash: the exe name is
        // the binary's own, not the link's.
        assert_eq!(
            shell_dialect_for_parent_name("dash"),
            Some(ShellDialect::Sh)
        );
        // Case does not matter: the snapshot
        // reports the on-disk casing.
        assert_eq!(
            shell_dialect_for_parent_name("PWSH.EXE"),
            Some(ShellDialect::PowerShell7)
        );
        assert_eq!(
            shell_dialect_for_parent_name("PowerShell.exe"),
            Some(ShellDialect::PowerShell51)
        );
        // A path, if one ever arrives, reduces to
        // its file name.
        assert_eq!(
            shell_dialect_for_parent_name("C:\\Program Files\\PowerShell\\7\\pwsh.exe"),
            Some(ShellDialect::PowerShell7)
        );
        assert_eq!(
            shell_dialect_for_parent_name("/usr/bin/bash"),
            Some(ShellDialect::Bash)
        );
        // Unrecognised parents stay silent:
        // terminal hosts, IDEs, other tools, init.
        for name in [
            "WindowsTerminal.exe",
            "explorer.exe",
            "python3.12",
            "systemd",
            "tmux",
            "Code.exe",
            "",
        ] {
            assert_eq!(shell_dialect_for_parent_name(name), None, "{name}");
        }
    }

    #[test]
    fn a_cmd_parent_steps_once_to_the_shell_that_launched_it() {
        let chain = |names: &[&str]| {
            let owned: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            shell_dialect_for_parent_chain(&owned)
        };
        // A recognised immediate parent decides,
        // chain or no chain.
        assert_eq!(chain(&["pwsh.exe"]), Some(ShellDialect::PowerShell7));
        assert_eq!(
            chain(&["pwsh.exe", "explorer.exe"]),
            Some(ShellDialect::PowerShell7)
        );
        assert_eq!(chain(&["bash", "systemd"]), Some(ShellDialect::Bash));
        // The launcher-shim case (A9.4 finding #1):
        // pwsh ran gev-dev.cmd, cmd.exe hosts it
        // and is gev's immediate parent — the step
        // up reaches the shell that actually
        // launched gev.
        assert_eq!(
            chain(&["cmd.exe", "pwsh.exe"]),
            Some(ShellDialect::PowerShell7)
        );
        assert_eq!(
            chain(&["cmd.exe", "powershell.exe"]),
            Some(ShellDialect::PowerShell51)
        );
        assert_eq!(chain(&["cmd.exe", "bash.exe"]), Some(ShellDialect::Bash));
        // An interactive cmd keeps cmd: its own
        // parent is the terminal or Explorer, not
        // a shell — and cmd under cmd stays cmd.
        assert_eq!(chain(&["cmd.exe", "explorer.exe"]), Some(ShellDialect::Cmd));
        assert_eq!(
            chain(&["cmd.exe", "WindowsTerminal.exe"]),
            Some(ShellDialect::Cmd)
        );
        assert_eq!(chain(&["cmd.exe", "cmd.exe"]), Some(ShellDialect::Cmd));
        assert_eq!(chain(&["cmd.exe"]), Some(ShellDialect::Cmd));
        // No parent, or an unrecognised one, stays
        // silent for the env layer to decide.
        assert_eq!(chain(&[]), None);
        assert_eq!(chain(&["WindowsTerminal.exe", "pwsh.exe"]), None);
    }

    #[test]
    fn the_parent_shell_beats_contradictory_env_evidence() {
        use std::collections::HashMap;
        let resolve = |explicit: Option<ShellDialect>,
                       parent: Option<ShellDialect>,
                       pairs: &[(&str, &str)],
                       windows: bool| {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            resolve_command_shell(explicit, parent, &|name| map.get(name).cloned(), windows)
        };
        // pwsh→bash→gev: the environment still
        // carries the pwsh footprint (inherited
        // from the outer shell), the immediate
        // parent is bash — the parent wins.
        assert_eq!(
            resolve(
                None,
                Some(ShellDialect::Bash),
                &[("PSModulePath", "C:\\Program Files\\PowerShell\\7\\Modules")],
                true
            ),
            (ShellDialect::Bash, ShellBasis::Parent)
        );
        // bash→pwsh→gev: the environment says bash
        // ($SHELL, inherited), the immediate
        // parent is pwsh — the parent wins the
        // other way.
        assert_eq!(
            resolve(
                None,
                Some(ShellDialect::PowerShell7),
                &[("SHELL", "/bin/bash")],
                false
            ),
            (ShellDialect::PowerShell7, ShellBasis::Parent)
        );
        // An explicit --shell beats the parent too.
        assert_eq!(
            resolve(Some(ShellDialect::Cmd), Some(ShellDialect::Bash), &[], true),
            (ShellDialect::Cmd, ShellBasis::Explicit)
        );
        // No recognised parent: env detection
        // decides, exactly as before the layer
        // existed.
        assert_eq!(
            resolve(None, None, &[("SHELL", "/bin/zsh")], false),
            (ShellDialect::Zsh, ShellBasis::Detected)
        );
        assert_eq!(
            resolve(None, None, &[], true),
            (ShellDialect::PowerShell51, ShellBasis::Fallback)
        );
    }

    #[test]
    fn the_command_prompt_names_the_dialect() {
        let prompt = command_system_prompt(ShellDialect::PowerShell7, ShellBasis::Explicit);
        assert!(prompt.contains("PowerShell 7"), "{prompt}");
        assert!(prompt.contains("exactly one command"), "{prompt}");
        assert!(prompt.contains("no Markdown code fences"), "{prompt}");
        // The prompt is the CLI's own — never the
        // editor's document-protocol text, and never
        // an invented minor version.
        assert!(!prompt.contains("code-outline viewer"), "{prompt}");
        let prompt51 = command_system_prompt(ShellDialect::PowerShell51, ShellBasis::Detected);
        assert!(prompt51.contains("Windows PowerShell 5.1"), "{prompt51}");
        // On the fallback basis the prompt asks for
        // the family's broadly-compatible syntax.
        let fallback = command_system_prompt(ShellDialect::Sh, ShellBasis::Fallback);
        assert!(fallback.contains("broadly compatible POSIX sh syntax"), "{fallback}");
        let fallback_ps = command_system_prompt(ShellDialect::PowerShell51, ShellBasis::Fallback);
        assert!(fallback_ps.contains("broadly compatible PowerShell syntax"), "{fallback_ps}");
    }

    #[test]
    fn the_parent_basis_prompt_carries_no_fallback_hedge() {
        // A parent-named shell is established, not
        // guessed: the prompt names the dialect and
        // does NOT ask for broadly-compatible
        // syntax — that hedge belongs to the
        // fallback basis alone.
        let prompt = command_system_prompt(ShellDialect::Bash, ShellBasis::Parent);
        assert!(prompt.contains("The user's shell is bash."), "{prompt}");
        assert!(!prompt.contains("broadly compatible"), "{prompt}");
    }

    #[test]
    fn command_output_cleaning_strips_one_fence() {
        // Unfenced: verbatim but for the trim.
        assert_eq!(clean_command_output("git status"), "git status");
        assert_eq!(clean_command_output("  git status \n"), "git status");
        // One surrounding fence goes, with or
        // without a language tag.
        assert_eq!(clean_command_output("```\ngit status\n```"), "git status");
        assert_eq!(
            clean_command_output("```powershell\nGet-ChildItem -Recurse\n```"),
            "Get-ChildItem -Recurse"
        );
        assert_eq!(clean_command_output("```git status```"), "git status");
        // A multi-line command survives whole.
        assert_eq!(
            clean_command_output("```bash\nls -la\nwc -l\n```"),
            "ls -la\nwc -l"
        );
        // Text that merely contains backticks is
        // not a fence and stays verbatim.
        assert_eq!(
            clean_command_output("echo `date`"),
            "echo `date`"
        );
    }

    #[test]
    fn command_output_cleaning_strips_think_blocks() {
        // Follow-up 4 (aichat's cleaner, via Hana's
        // reference; Jojo's adoption): reasoning the
        // model leaked into the reply as a think
        // block is not part of the command. The
        // pinned order is think-strip → trim →
        // fence-strip → trim.
        // A paired block before the command goes
        // whole; the command survives.
        assert_eq!(
            clean_command_output("<think>The user wants recent commits.</think>\ngit status"),
            "git status"
        );
        // Multiline blocks, the `<thinking>`
        // spelling, and case-insensitivity.
        assert_eq!(
            clean_command_output("<thinking>\nfirst line\nsecond line\n</thinking>\nls -la"),
            "ls -la"
        );
        assert_eq!(
            clean_command_output("<THINK>loud reasoning</THINK>  git status"),
            "git status"
        );
        // A fence INSIDE the block goes with it —
        // it is never mistaken for the command's
        // own fence.
        assert_eq!(
            clean_command_output("<think>maybe:\n```\nfoo\n```\n</think>\ngit status"),
            "git status"
        );
        // The block goes first, so a fenced command
        // after it still loses its fence to the
        // fence step.
        assert_eq!(
            clean_command_output("<think>plan</think>\n```bash\ngit status\n```"),
            "git status"
        );
        // An unclosed tag takes the rest of the
        // reply: text before it survives, and a
        // reply that opens a block and never
        // leaves it cleans to nothing.
        assert_eq!(
            clean_command_output("git status\n<think>trailing reasoning"),
            "git status"
        );
        assert_eq!(clean_command_output("<think>reasoning that never ends"), "");
        // Replies with no command in them clean to
        // empty — the caller fails those as a
        // no-command generation (the seam pin
        // below), never prints or copies them.
        assert_eq!(clean_command_output("<think>only reasoning</think>"), "");
        assert_eq!(clean_command_output(""), "");
        assert_eq!(clean_command_output("  \n\t "), "");
        assert_eq!(clean_command_output("```\n```"), "");
        // A tag name that merely starts alike is
        // not a think tag, and a stray close tag
        // opens nothing.
        assert_eq!(
            clean_command_output("echo <thinkingfoo>"),
            "echo <thinkingfoo>"
        );
        assert_eq!(clean_command_output("echo </think>"), "echo </think>");
    }

    #[test]
    fn command_with_no_command_fails_without_touching_the_clipboard() {
        // Follow-up 4's failure pin, over the
        // scripted seam on a terminal: a think-only
        // reply (and, the same shape, a
        // whitespace-only one) fails as a named
        // generation failure — exit 1, the
        // no-command note, and NO clipboard attempt
        // of either kind (no copy recorded, no copy
        // note). Stdout is empty by construction:
        // emit_command returns before the write.
        let mut prompt = ScriptedPrompt::new().with_terminal();
        let code = emit_command("<think>only reasoning, no command</think>", &mut prompt);
        assert_eq!(code, 1);
        assert!(
            prompt.copies.is_empty(),
            "no clipboard attempt for a failed generation: {:?}",
            prompt.copies
        );
        assert!(
            prompt.notes_text().contains("gev: the model returned no command"),
            "the failure is named: {}",
            prompt.notes_text()
        );
        assert!(
            !prompt.notes_text().contains("copied to clipboard")
                && !prompt.notes_text().contains("could not copy"),
            "no copy note of either kind: {}",
            prompt.notes_text()
        );
        let mut prompt = ScriptedPrompt::new().with_terminal();
        let code = emit_command("  \n ", &mut prompt);
        assert_eq!(code, 1);
        assert!(prompt.copies.is_empty());
        assert!(
            prompt.notes_text().contains("gev: the model returned no command"),
            "the failure is named: {}",
            prompt.notes_text()
        );
    }

    // Non-Windows only since follow-up 3: OSC 52
    // is the clipboard mechanism there alone —
    // Windows sets the clipboard through the API
    // and compiles no sequence at all.
    #[cfg(not(windows))]
    #[test]
    fn osc52_sequence_matches_the_editor_framing() {
        // The editor's own vectors (its clipboard
        // tests): the CLI's encoder must produce
        // the identical bytes — one framing across
        // the product.
        assert_eq!(osc52_sequence("fn"), "\x1b]52;c;Zm4=\x07");
        assert_eq!(osc52_sequence(""), "\x1b]52;c;\x07");
        // Base64 padding, exercised both ways: a
        // 20-byte command pads with one '=', a
        // 22-byte command with '=='.
        assert_eq!(
            osc52_sequence("git log --oneline -5"),
            "\x1b]52;c;Z2l0IGxvZyAtLW9uZWxpbmUgLTU=\x07"
        );
        assert_eq!(
            osc52_sequence("Get-ChildItem -Recurse"),
            "\x1b]52;c;R2V0LUNoaWxkSXRlbSAtUmVjdXJzZQ==\x07"
        );
        // Non-ASCII text rides as its UTF-8 bytes.
        assert_eq!(
            osc52_sequence("echo héllo"),
            "\x1b]52;c;ZWNobyBow6lsbG8=\x07"
        );
    }

    #[test]
    fn command_clipboard_copy_is_attempted_iff_terminal() {
        // The seam pin for the -c clipboard copy,
        // adapted for follow-up 3 (the seam now
        // performs the copy and reports its
        // outcome, where follow-up 2 recorded the
        // emitted sequence): over a terminal seam
        // the copy is attempted with exactly the
        // text handed in — which the caller has
        // already cleaned — and the success note
        // accompanies a successful copy.
        let mut prompt = ScriptedPrompt::new().with_terminal();
        copy_command_to_clipboard(&mut prompt, "git log --oneline -5");
        assert_eq!(prompt.copies, vec!["git log --oneline -5".to_string()]);
        assert!(
            prompt.notes_text().contains("gev: copied to clipboard"),
            "the success note accompanies a successful copy: {}",
            prompt.notes_text()
        );
        // Off a terminal (a pipe, a redirect,
        // captured output): no attempt, no note —
        // the run is exactly today's.
        let mut prompt = ScriptedPrompt::new();
        copy_command_to_clipboard(&mut prompt, "git log --oneline -5");
        assert!(prompt.copies.is_empty(), "no copy attempt off a terminal");
        assert!(
            prompt.notes.is_empty(),
            "no clipboard note off a terminal: {}",
            prompt.notes_text()
        );
    }

    #[test]
    fn command_clipboard_copy_never_claims_a_failed_copy() {
        // Follow-up 3's honesty pin (Jojo's ruling:
        // the note claims `copied` only when the
        // copy actually succeeded — the mintty run
        // claimed it over an unchanged clipboard):
        // the scripted seam reports the copy failed.
        // The attempt was still made, but the note
        // is the distinct failure wording and the
        // success claim never appears.
        let mut prompt = ScriptedPrompt::new().with_terminal().with_copy_failure();
        copy_command_to_clipboard(&mut prompt, "git log --oneline -5");
        assert_eq!(prompt.copies, vec!["git log --oneline -5".to_string()]);
        assert!(
            prompt.notes_text().contains("could not copy to clipboard"),
            "the failure is reported in plain words: {}",
            prompt.notes_text()
        );
        assert!(
            !prompt.notes_text().contains("gev: copied to clipboard"),
            "a failed copy is never claimed as copied: {}",
            prompt.notes_text()
        );
    }

    // ---- A8f snapshot identity -------------------

    #[test]
    fn fnv1a_hex_matches_rrgs_reported_values() {
        // Values the REAL rrg binary reported in
        // its JSON outline for these exact bytes
        // (captured at contract time): the mirror
        // must reproduce rrg's identity function,
        // or the hash certification in
        // build_file_document can never agree.
        assert_eq!(fnv1a_hex(b""), "cbf29c");
        assert_eq!(fnv1a_hex(b"hello world"), "779a65");
    }

    #[test]
    fn normalize_lines_mirrors_rrgs_rule() {
        assert_eq!(normalize_lines(""), Vec::<String>::new());
        assert_eq!(normalize_lines("a\n"), vec!["a"]);
        assert_eq!(normalize_lines("a\n\n"), vec!["a", ""]);
        assert_eq!(normalize_lines("a\r\nb\rc"), vec!["a", "b", "c"]);
        assert_eq!(normalize_lines("\u{feff}fn main() {}"), vec!["fn main() {}"]);
    }

    /// Captured verbatim from the real rrg binary
    /// (`rrg --json -d 4 nested.rs`, rrg 0.1.0)
    /// for a 13-line file with a struct and an
    /// impl: the parser pin stands on rrg's actual
    /// output shape, not a hand-written likeness.
    const RRG_NESTED_JSON: &str = r#"{"depth_requested":4,"depth_used":4,"hash":"1c8875","lang":"rust","path":"nested.rs","sections":[{"children":[{"children":[],"comment":null,"description":"count: u32,","end_byte":27,"end_line":2,"hidden_descendants":0,"kind":"field","start_byte":17,"start_line":2,"synthetic":false}],"comment":null,"description":"struct App {","end_byte":30,"end_line":3,"hidden_descendants":0,"kind":"struct","start_byte":0,"start_line":1,"synthetic":false},{"children":[{"children":[],"comment":null,"description":"fn new() -> App {","end_byte":95,"end_line":8,"hidden_descendants":0,"kind":"fn","members":[{"kind":"struct_expression","line":7,"text":"App { count: 0 }"}],"start_byte":47,"start_line":6,"synthetic":false},{"children":[],"comment":null,"description":"fn bump(&mut self) {","end_byte":152,"end_line":12,"hidden_descendants":0,"kind":"fn","start_byte":101,"start_line":10,"synthetic":false}],"comment":null,"description":"impl App {","end_byte":154,"end_line":13,"hidden_descendants":0,"kind":"impl","start_byte":32,"start_line":5,"synthetic":false}],"stats":{"error_region_line_share":0.0,"error_region_lines":0,"max_section_len":9,"median_section_len":3.0,"merges":0,"non_blank_lines":11,"parse_time_ms":0.648742,"sections_by_depth":[2,3],"splits":0,"synthetic_gap_line_share":0.0,"synthetic_gap_lines":0,"tier":"treesitter","total_lines":13,"total_sections":5},"tier":"treesitter","total_lines":13}"#;

    #[test]
    fn the_rrg_json_shape_parses_into_outline_and_entries() {
        let outline = parse_rrg_outline(RRG_NESTED_JSON.as_bytes())
            .expect("rrg's real output parses under the contract");
        assert_eq!(outline.hash, "1c8875");
        assert_eq!(outline.lang, "rust");
        assert_eq!(outline.total_lines, 13);
        // The folded outline, in the editor's
        // outline_context format.
        assert_eq!(
            render_outline_text(&outline.sections),
            "    1-3  struct App {\n      2-2  count: u32,\n    5-13  impl App {\n      6-8  fn new() -> App {\n      10-12  fn bump(&mut self) {\n"
        );
        // The NEED section entries: breadcrumb
        // paths in tree order.
        let entries = flatten_section_entries(&outline.sections);
        let paths: Vec<(&str, usize, usize)> = entries
            .iter()
            .map(|e| (e.path.as_str(), e.start_line, e.end_line))
            .collect();
        assert_eq!(
            paths,
            [
                ("struct App {", 1, 3),
                ("struct App { > count: u32,", 2, 2),
                ("impl App {", 5, 13),
                ("impl App { > fn new() -> App {", 6, 8),
                ("impl App { > fn bump(&mut self) {", 10, 12),
            ]
        );
        // A shape missing a needed field is a
        // contract miss, not a partial parse.
        assert!(parse_rrg_outline(b"{}").is_none());
        assert!(parse_rrg_outline(b"not json").is_none());
        assert!(parse_rrg_outline(b"").is_none());
    }

    #[test]
    fn a_snapshot_doc_serves_lines_sections_and_find() {
        // The engine's own fetch over the snapshot:
        // what a NEED round receives, byte for byte
        // in shape, without the file being re-read.
        let doc = SnapshotDoc {
            name: "sample.rs".to_string(),
            header: "sample.rs".to_string(),
            lang: "rust".to_string(),
            tree: Vec::new(),
            lines: normalize_lines(
                "fn alpha() {\n    needle(); needle();\n}\n\nfn beta() {\n    needle();\n}\n",
            ),
            sections: vec![
                gev_ai::retrieval::SectionEntry {
                    path: "fn alpha() {".to_string(),
                    start_line: 1,
                    end_line: 3,
                },
                gev_ai::retrieval::SectionEntry {
                    path: "fn beta() {".to_string(),
                    start_line: 5,
                    end_line: 7,
                },
            ],
        };
        use gev_ai::client::Need;
        let fetched = gev_ai::retrieval::fetch(&doc, &Need::Section("fn beta() {".to_string()));
        assert!(fetched.content.contains("[gev fetched: section \"fn beta() {\" (lines 5–7)]"));
        assert!(fetched.content.contains("5: fn beta() {"));
        let fetched = gev_ai::retrieval::fetch(&doc, &Need::Lines(2, 2));
        assert!(fetched.content.contains("2:     needle(); needle();"));
        // Find: one entry per occurrence — line 2
        // matches twice, line 6 once.
        assert_eq!(doc.find_match_lines("needle"), vec![1, 1, 5]);
        let fetched = gev_ai::retrieval::fetch(&doc, &Need::Find("needle".to_string()));
        assert!(fetched.line_count > 0, "the find fetch found the matches: {}", fetched.content);
        // The context message under Full: the
        // shared builder's shape, whole document
        // as the target.
        let message = doc.context_message(
            gev_ai::client::ContextPolicy::Full,
            "what does beta do?",
        );
        assert!(message.contains("File: sample.rs (rust)"));
        assert!(message.contains("Target: sample.rs (lines 1-7)"));
        assert!(message.contains("fn beta() {"));
        assert!(message.ends_with("Question: what does beta do?"));
        // Under View (the default): no target at
        // all — the folded view (here every line is
        // a root line) and the question.
        let message = doc.context_message(
            gev_ai::client::ContextPolicy::View,
            "what does beta do?",
        );
        assert!(message.contains("View:\nsample.rs\n    1  fn alpha() {"));
        assert!(!message.contains("Target:"));
    }

    #[test]
    fn the_folded_view_shows_top_level_headers_and_root_lines_only() {
        // Contract C9: the CLI's folded view is the
        // fresh-session view — header, root lines,
        // TOP-LEVEL headers; nested sections and
        // section bodies stay behind NEED.
        let outline = parse_rrg_outline(RRG_NESTED_JSON.as_bytes())
            .expect("rrg's real output parses under the contract");
        let doc = SnapshotDoc {
            name: "nested.rs".to_string(),
            header: "nested.rs".to_string(),
            lang: "rust".to_string(),
            sections: flatten_section_entries(&outline.sections),
            tree: outline.sections,
            lines: normalize_lines(
                "struct App {\n    count: u32,\n}\n\nimpl App {\n    fn new() -> App {\n        App { count: 0 }\n    }\n\n    fn bump(&mut self) {\n        self.count += 1;\n    }\n}\n",
            ),
        };
        assert_eq!(
            doc.view_text(),
            "nested.rs\n    1-3  struct App {\n    4  \n    5-13  impl App {\n"
        );
        // Folded: the view plus the document as a
        // reference only — no source attached, so
        // no section body text rides along.
        let message = doc.context_message(
            gev_ai::client::ContextPolicy::Folded,
            "how does bump work?",
        );
        assert!(message.contains(
            "Target: nested.rs (the whole file, 13 lines) — reference \
             only: no source is attached"
        ));
        assert!(!message.contains("self.count += 1;"));
        // Full: the complete outline (nested
        // headers included) plus the target source.
        let message = doc.context_message(
            gev_ai::client::ContextPolicy::Full,
            "how does bump work?",
        );
        assert!(message.contains("      10-12  fn bump(&mut self) {"));
        assert!(message.contains("        self.count += 1;"));
    }

    // ---- A8f invocation-local selection ----------

    const TWO_PROVIDERS: &str = "\
[[providers]]
name = \"Alpha\"
base_url = \"http://127.0.0.1:9101/v1\"
model = \"stub/alpha-1\"
auth = \"none\"

[[providers]]
name = \"Beta\"
base_url = \"http://127.0.0.1:9102/v1\"
model = \"stub/beta-1\"
auth = \"none\"
";

    #[test]
    fn resolve_selection_applies_overrides_for_one_invocation() {
        let providers = AiProviders::from_toml_str(TWO_PROVIDERS);
        let slice = gev_ai::aistate::AiSlice::default();
        // No override: the standing resolution.
        let cfg = resolve_selection(&providers, &slice, &Selection::NONE).unwrap();
        assert_eq!(cfg.provider_name, "Alpha");
        assert_eq!(cfg.model, "stub/alpha-1");
        // --provider only: Beta under its own model.
        let sel = Selection {
            provider: Some("Beta".to_string()),
            model: None,
        };
        let cfg = resolve_selection(&providers, &slice, &sel).unwrap();
        assert_eq!(cfg.provider_name, "Beta");
        assert_eq!(cfg.model, "stub/beta-1");
        // --provider + --model.
        let sel = Selection {
            provider: Some("Beta".to_string()),
            model: Some("stub/beta-9".to_string()),
        };
        let cfg = resolve_selection(&providers, &slice, &sel).unwrap();
        assert_eq!(cfg.model, "stub/beta-9");
        // --model only: the standing provider, the
        // one-off model.
        let sel = Selection {
            provider: None,
            model: Some("stub/alpha-9".to_string()),
        };
        let cfg = resolve_selection(&providers, &slice, &sel).unwrap();
        assert_eq!(cfg.provider_name, "Alpha");
        assert_eq!(cfg.model, "stub/alpha-9");
        // A remembered per-provider model in state
        // still applies under --provider when no
        // --model is given (resolve_for_use's rule,
        // one step over).
        let slice = gev_ai::aistate::AiSlice {
            models: vec![("Beta".to_string(), "stub/beta-7".to_string())],
            ..Default::default()
        };
        let sel = Selection {
            provider: Some("Beta".to_string()),
            model: None,
        };
        let cfg = resolve_selection(&providers, &slice, &sel).unwrap();
        assert_eq!(cfg.model, "stub/beta-7");
    }

    #[test]
    fn resolve_selection_refuses_unknown_and_blocked_names() {
        let providers = AiProviders::from_toml_str(TWO_PROVIDERS);
        let slice = gev_ai::aistate::AiSlice::default();
        let sel = Selection {
            provider: Some("NeverExisted".to_string()),
            model: None,
        };
        let err = resolve_selection(&providers, &slice, &sel)
            .expect_err("an unknown provider is an error, not a fallthrough");
        assert!(err.contains("NeverExisted"), "the error names it: {err}");
        // A name under a removal block resolves to
        // the blocked stand-in — the override does
        // not lift the block and does not substitute
        // another provider.
        let slice = gev_ai::aistate::AiSlice {
            blocked: vec![gev_ai::aistate::BlockedSelection {
                name: "Beta".to_string(),
                reason: "removed".to_string(),
            }],
            ..Default::default()
        };
        let sel = Selection {
            provider: Some("Beta".to_string()),
            model: None,
        };
        let cfg = resolve_selection(&providers, &slice, &sel)
            .expect("a blocked name still resolves — to the stand-in");
        assert!(
            cfg.selection_block.is_some(),
            "the blocked stand-in, not Beta itself and not a substitute"
        );
        assert_eq!(cfg.provider_name, "Beta");
    }

    #[test]
    fn there_is_no_ask_verb() {
        // `ask` as a first token is not a verb: it
        // is simply the first word of a question,
        // so it falls to the implicit route (here,
        // a two-token question whose first token is
        // not path-like is a question, not a route).
        assert_eq!(path_like_input(&tokens(&["ask", "me"])), None);
    }

    #[test]
    fn config_is_gone_and_model_shapes_route_as_usage_errors() {
        // `open`/`new` left this pin at A8c: they
        // delegate to a real companion process now,
        // so their routing is covered at binary
        // level (tests/cli_delegate.rs), not by an
        // in-process exit code.
        //
        // `config` was REMOVED at A8e (Jojo's
        // simplification — no alias): it stays a
        // usage error, now because the word is not
        // a command, with stderr pointing at
        // `gev model`. The `model` shapes below are
        // decided before any path is consulted, so
        // they are safe to pin in-process with no
        // home staged: help is 0; an unknown verb,
        // the deliberately dropped `edit`/`test`
        // verbs, and malformed arities are 2.
        assert_eq!(run(&tokens(&["config"])), 2);
        assert_eq!(run(&tokens(&["config", "list"])), 2);
        assert_eq!(run(&tokens(&["--bogus"])), 2);
        assert_eq!(run(&tokens(&[])), 2);
        assert_eq!(run(&tokens(&["model", "--help"])), 0);
        assert_eq!(run(&tokens(&["model", "bogus"])), 2);
        assert_eq!(run(&tokens(&["model", "edit", "X"])), 2);
        assert_eq!(run(&tokens(&["model", "test"])), 2);
        assert_eq!(run(&tokens(&["model", "use"])), 2);
        assert_eq!(run(&tokens(&["model", "rm"])), 2);
        assert_eq!(run(&tokens(&["model", "key"])), 2);
        assert_eq!(run(&tokens(&["model", "list", "extra"])), 2);
        assert_eq!(run(&tokens(&["model", "add", "extra"])), 2);
        assert_eq!(run(&tokens(&["model", "use", "--help"])), 2);
    }

    // ---- Optional rrg discovery ------------------

    fn scratch_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gev-rrg-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn plant_rrg(dir: &Path) -> PathBuf {
        let path = dir.join(rrg_file_name());
        std::fs::write(&path, b"fake companion").unwrap();
        path
    }

    #[test]
    fn a_sibling_rrg_beats_path() {
        let sibling_dir = scratch_dir("sibling");
        let path_dir = scratch_dir("pathdir");
        let sibling = plant_rrg(&sibling_dir);
        plant_rrg(&path_dir);
        let path_var = std::ffi::OsString::from(path_dir.as_os_str());
        assert_eq!(
            locate_rrg_from(Some(&sibling_dir), Some(&path_var)),
            Some(sibling),
            "the rrg binary beside gev wins over PATH"
        );
        let _ = std::fs::remove_dir_all(&sibling_dir);
        let _ = std::fs::remove_dir_all(&path_dir);
    }

    #[test]
    fn rrg_uses_path_when_there_is_no_sibling() {
        let sibling_dir = scratch_dir("nosibling");
        let path_dir = scratch_dir("pathonly");
        let on_path = plant_rrg(&path_dir);
        let path_var = std::ffi::OsString::from(path_dir.as_os_str());
        assert_eq!(
            locate_rrg_from(Some(&sibling_dir), Some(&path_var)),
            Some(on_path.clone())
        );
        // And with no exe dir at all, PATH still serves.
        assert_eq!(locate_rrg_from(None, Some(&path_var)), Some(on_path));
        let _ = std::fs::remove_dir_all(&sibling_dir);
        let _ = std::fs::remove_dir_all(&path_dir);
    }

    #[test]
    fn rrg_can_be_absent() {
        let path_dir = scratch_dir("absent-path");
        let path_var = std::ffi::OsString::from(path_dir.as_os_str());
        assert_eq!(locate_rrg_from(None, Some(&path_var)), None);
        let _ = std::fs::remove_dir_all(&path_dir);
    }

    #[test]
    fn help_and_version_are_zero() {
        assert_eq!(run(&tokens(&["--help"])), 0);
        assert_eq!(run(&tokens(&["--version"])), 0);
    }

    #[test]
    fn help_is_terse_and_does_not_advertise_the_delimiter() {
        // Jojo's correction (A8b): --help is a terse
        // usage block — command lines with short
        // labels, no explanatory paragraphs, and no
        // `gev -- "question"` line. (The `--`
        // delimiter mechanism itself was removed
        // entirely by Jojo's later A8b decision;
        // the guard has no override.)
        assert!(HELP.contains("gev \"question\""));
        assert!(HELP.contains("gev -c \"instruction\""), "the -c form is listed since A8h: {HELP}");
        assert!(HELP.contains("--shell <name>"), "the shell flag is listed since A8h: {HELP}");
        assert!(HELP.contains("gev --log \"question\""), "the one flag is listed: {HELP}");
        assert!(HELP.contains("gev --file <path>"), "file is listed since A8f: {HELP}");
        assert!(HELP.contains("gev --provider <name>"), "provider is listed since A8f: {HELP}");
        assert!(HELP.contains("gev --model <id>"), "model flag is listed since A8f: {HELP}");
        assert!(HELP.contains("gev open <path>"), "open is listed since A8c: {HELP}");
        assert!(HELP.contains("gev new <path>"), "new is listed since A8c: {HELP}");
        assert!(HELP.contains("gev --update"), "the update command is listed: {HELP}");
        assert!(HELP.contains("gev model"), "model is listed since A8e: {HELP}");
        assert!(
            HELP.contains("gev ext"),
            "extensions are listed since A8j, with their own help: {HELP}"
        );
        assert!(
            HELP.contains("… | gev \"question\""),
            "the stdin behaviour is listed since A8g: {HELP}"
        );
        assert!(!HELP.contains("gev config"), "config is not advertised since A8e: {HELP}");
        assert!(!HELP.contains("gev -- "), "the delimiter line is not advertised: {HELP}");
        assert!(!HELP.contains("bypass"), "no per-form descriptions: {HELP}");
        assert!(
            HELP.lines().count() <= 20,
            "the help stays a conventional usage block: {HELP}"
        );
    }
    // ---- A8b setup-flow tests ---------------------
    //
    // The flow driven end-to-end in-process: a
    // scripted Prompt (the same seam the terminal
    // implementation uses), a temp config home, and
    // a local stub provider under the standing
    // BLOCKING-socket discipline (blocking listener,
    // blocking reads, dropped connections counted —
    // docs/archive/checkpoints/A7B-WINDOWS-FAILURE-RECORD.md). No real TTY,
    // no real network, no mocking framework.

    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    const FLOW_SECRET: &str = "<redacted>";
    const FLOW_REPLY: &str = "Alpha answers from the setup flow.";

    #[derive(Default)]
    struct ScriptedPrompt {
        interactive: bool,
        /// Models the real terminal for the seams
        /// that gate on it (the model picker, the
        /// `-c` clipboard copy): `is_terminal`
        /// reports this flag.
        terminal: bool,
        lines: VecDeque<Option<String>>,
        secrets: VecDeque<Option<String>>,
        confirms: VecDeque<bool>,
        file_store_on_key_entry: Option<PathBuf>,
        notes: Vec<String>,
        /// The texts the clipboard seam was asked
        /// to copy, verbatim — the clipboard pins
        /// read the attempts from this record.
        copies: Vec<String>,
        /// What the scripted clipboard copy
        /// reports: success, unless a test scripts
        /// the failure (`with_copy_failure`).
        copy_result: bool,
        /// Every prompt call, in order, as
        /// `line:<label>` / `secret:<label>` /
        /// `confirm:<label>` — the A8e follow-up's
        /// order pins read the flow's shape from
        /// this record (which question came first,
        /// and which questions were never asked).
        calls: Vec<String>,
    }

    impl ScriptedPrompt {
        fn new() -> ScriptedPrompt {
            ScriptedPrompt {
                interactive: true,
                copy_result: true,
                ..Default::default()
            }
        }
        fn with_line(mut self, line: &str) -> ScriptedPrompt {
            self.lines.push_back(Some(line.to_string()));
            self
        }
        fn with_secret(mut self, secret: &str) -> ScriptedPrompt {
            self.secrets.push_back(Some(secret.to_string()));
            self
        }
        fn with_confirm(mut self, yes: bool) -> ScriptedPrompt {
            self.confirms.push_back(yes);
            self
        }
        fn with_file_store_on_key_entry(mut self, ai_path: PathBuf) -> ScriptedPrompt {
            self.file_store_on_key_entry = Some(ai_path);
            self
        }
        fn with_terminal(mut self) -> ScriptedPrompt {
            self.terminal = true;
            self
        }
        fn with_copy_failure(mut self) -> ScriptedPrompt {
            self.copy_result = false;
            self
        }
        fn notes_text(&self) -> String {
            self.notes.join("\n")
        }
    }

    impl Prompt for ScriptedPrompt {
        fn interactive(&self) -> bool {
            self.interactive
        }
        fn is_terminal(&self) -> bool {
            self.terminal
        }
        fn note(&mut self, text: &str) {
            self.notes.push(text.to_string());
        }
        fn copy_to_clipboard(&mut self, text: &str) -> bool {
            self.copies.push(text.to_string());
            self.copy_result
        }
        fn line(&mut self, label: &str) -> Option<String> {
            self.calls.push(format!("line:{label}"));
            self.lines.pop_front().flatten()
        }
        fn secret(&mut self, label: &str) -> Option<String> {
            self.calls.push(format!("secret:{label}"));
            if let Some(path) = self.file_store_on_key_entry.take() {
                // First-run creates the config before it prompts for the key.
                // Use the fixture's own store to avoid the account-wide keyring.
                let text = std::fs::read_to_string(&path).unwrap();
                let auto = "\nstorage = \"auto\"\n";
                assert!(text.contains(auto), "first-run wrote the default storage policy");
                std::fs::write(path, text.replacen(auto, "\nstorage = \"file\"\n", 1)).unwrap();
            }
            self.secrets.pop_front().flatten()
        }
        fn confirm(&mut self, label: &str) -> bool {
            self.calls.push(format!("confirm:{label}"));
            self.confirms.pop_front().unwrap_or(false)
        }
    }

    struct FlowHome {
        root: PathBuf,
    }

    impl FlowHome {
        fn new(tag: &str) -> FlowHome {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "gev-a8b-{tag}-{}-{nanos}",
                std::process::id()
            ));
            let cfg = root.join(".config").join("gev");
            std::fs::create_dir_all(&cfg).unwrap();
            gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(&cfg)
                .unwrap();
            FlowHome { root }
        }
        fn ai(&self) -> PathBuf {
            self.root.join(".config").join("gev").join("ai.toml")
        }
        fn state(&self) -> PathBuf {
            self.root.join(".config").join("gev").join("state.toml")
        }
        fn gevcard(&self) -> PathBuf {
            self.root.join(".config").join("gev").join("gevcard.toml")
        }
    }

    impl Drop for FlowHome {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    struct FlowStub {
        base_url: String,
        addr: std::net::SocketAddr,
        heads: Arc<Mutex<Vec<String>>>,
        bodies: Arc<Mutex<Vec<String>>>,
        dropped: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    fn flow_json_escape(text: &str) -> String {
        text.replace('\\', "\\\\").replace('"', "\\\"")
    }

    fn flow_find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    fn flow_serve(
        stream: &mut std::net::TcpStream,
        models_ok: bool,
        heads: &Mutex<Vec<String>>,
        bodies: &Mutex<Vec<String>>,
    ) -> bool {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut body_at = None;
        while body_at.is_none() {
            match stream.read(&mut chunk) {
                Ok(0) => return false,
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = flow_find(&buf, b"\r\n\r\n") {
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
        heads.lock().unwrap_or_else(|e| e.into_inner()).push(head.clone());
        bodies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(String::from_utf8_lossy(&buf[body_at..body_at + len]).into_owned());
        let response = if head.contains(" /models") || head.contains("/models ") {
            if models_ok {
                let body = "{\"data\":[{\"id\":\"stub/alpha-1\"},{\"id\":\"stub/beta-2\"}]}";
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                let body = "{\"error\":\"no models here\"}";
                format!(
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            }
        } else {
            let body = format!(
                "data: {{\"choices\": [{{\"delta\": {{\"content\": \"{}\"}}}}]}}\n\n",
                flow_json_escape(FLOW_REPLY)
            ) + "data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 42, \"completion_tokens\": 6}}\n\ndata: [DONE]\n\n";
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        };
        stream.write_all(response.as_bytes()).is_ok() && stream.flush().is_ok()
    }

    fn start_flow_stub(models_ok: bool) -> FlowStub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let heads = Arc::new(Mutex::new(Vec::new()));
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let dropped = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (h, b, d, s) = (heads.clone(), bodies.clone(), dropped.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                let (mut stream, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                if s.load(Ordering::SeqCst) {
                    break;
                }
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                if !flow_serve(&mut stream, models_ok, &h, &b) {
                    d.fetch_add(1, Ordering::SeqCst);
                }
            }
        });
        FlowStub {
            base_url: format!("http://{addr}/v1"),
            addr,
            heads,
            bodies,
            dropped,
            stop,
            handle: Some(handle),
        }
    }

    impl FlowStub {
        fn heads(&self) -> Vec<String> {
            self.heads.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
        fn chat_heads(&self) -> Vec<String> {
            self.heads()
                .into_iter()
                .filter(|h| h.contains("/chat/completions"))
                .collect()
        }
        /// The request bodies, verbatim, in
        /// arrival order (the A8h flow tests read
        /// the system message off the wire here).
        fn bodies(&self) -> Vec<String> {
            self.bodies.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
        fn dropped(&self) -> usize {
            self.dropped.load(Ordering::SeqCst)
        }
    }

    impl Drop for FlowStub {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = std::net::TcpStream::connect(self.addr);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// Drive prepare + the turn exactly as the ask
    /// route does, returning the exit code and the
    /// committed answer (stdout's content, captured
    /// instead of printed).
    fn flow_ask(
        prompt: &mut ScriptedPrompt,
        home: &FlowHome,
        question: &str,
    ) -> (i32, Option<String>) {
        match prepare(prompt, &home.ai(), Some(&home.state()), &Selection::NONE) {
            Ok((cfg, store, log_dir_cfg)) => match dispatch_after_prepare(
                &Turn::bare(question),
                &cfg,
                store,
                log_dir_cfg.as_deref(),
                false,
                &home.ai(),
                Some(&home.state()),
                &Selection::NONE,
            ) {
                Ok(answer) => (0, Some(answer)),
                Err(code) => (code, None),
            },
            Err(code) => (code, None),
        }
    }

    /// A home with one Stored provider at the stub,
    /// staged through the management layer (the
    /// editor's own operations), with the given
    /// [gevcard] policy line and NO credential yet.
    fn flow_provider_home(tag: &str, stub: &FlowStub, policy: &str) -> (FlowHome, String) {
        let home = FlowHome::new(tag);
        std::fs::write(home.ai(), format!("[gevcard]\nstorage = \"{policy}\"\n")).unwrap();
        let (ai, state) = (home.ai(), home.state());
        let id = gev_ai::manage::generate_credential_id(&ai, &state, "Flow Alpha");
        let provider = gev_ai::client::Provider {
            name: "Flow Alpha".to_string(),
            base_url: stub.base_url.clone(),
            model: "stub/alpha-1".to_string(),
            api_key_env: String::new(),
            auth: gev_ai::client::AuthMethod::Stored,
            credential: id.clone(),
        };
        let outcome = gev_ai::manage::add_provider(&ai, &state, &provider);
        assert!(matches!(
            outcome.definition,
            gev_ai::manage::AddDefinition::Appended { .. }
                | gev_ai::manage::AddDefinition::StoredInState { .. }
        ));
        (home, id)
    }

    #[test]
    fn a8b_first_run_custom_provider_completes_and_answers() {
        let stub = start_flow_stub(true);
        let home = FlowHome::new("firstrun-custom");
        // Choose Custom, enter the stub endpoint and key, approve fixture
        // file storage, then pick the discovered model.
        let mut prompt = ScriptedPrompt::new()
            .with_line("custom")
            .with_line("Stub Custom")
            .with_line(&stub.base_url)
            .with_file_store_on_key_entry(home.ai())
            .with_secret(FLOW_SECRET)
            .with_confirm(true)
            .with_line("2");
        let (code, answer) = flow_ask(&mut prompt, &home, "What does the stub do?");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        // The provider landed in ai.toml, selected,
        // with a generated credential id…
        let providers = AiProviders::load_from(&home.ai());
        assert!(providers.list.iter().any(|p| p.name == "Stub Custom"));
        // …the model pick persisted through the
        // shared state transaction…
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.model_for("Stub Custom"), Some("stub/beta-2"));
        // …discovery and the chat both carried the
        // stored key…
        let heads = stub.heads();
        assert!(heads.iter().any(|h| h.contains("/models")), "discovery ran: {heads:?}");
        let chat = stub.chat_heads();
        assert_eq!(chat.len(), 1);
        assert!(
            chat[0].to_ascii_lowercase().contains(&format!("bearer {FLOW_SECRET}")),
            "the chat carried the stored key"
        );
        assert_eq!(stub.dropped(), 0);
        // …and the key itself never appears in the
        // dialogue's notes.
        assert!(!prompt.notes_text().contains(FLOW_SECRET));
    }

    #[test]
    fn a8b_first_run_ollama_provider_completes_and_answers_keylessly() {
        // The Ollama profile at first run (Jojo,
        // 2026-12-11): 'ollama' → the URL is the
        // only question (here the stub's endpoint
        // stands in for a typed one) → discovery
        // pick → the ask answers. No key is asked
        // at any point — none is queued in the
        // script, so a key question would cancel
        // the flow — and no Authorization header
        // reaches the server.
        let stub = start_flow_stub(true);
        let home = FlowHome::new("firstrun-ollama");
        let mut prompt = ScriptedPrompt::new()
            .with_line("ollama")
            .with_line(&stub.base_url)
            .with_line("2");
        let (code, answer) = flow_ask(&mut prompt, &home, "What does the stub do?");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        // The provider landed in ai.toml, selected,
        // keyless by definition…
        let providers = AiProviders::load_from(&home.ai());
        let added = providers
            .list
            .iter()
            .find(|p| p.name == "Ollama")
            .expect("the Ollama provider was added");
        assert_eq!(added.base_url, stub.base_url);
        assert_eq!(added.auth, gev_ai::client::AuthMethod::None);
        assert!(added.credential.is_empty());
        assert!(added.api_key_env.is_empty());
        // …the discovery pick persisted…
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.model_for("Ollama"), Some("stub/beta-2"));
        // …and the chat went out with NO key.
        let chat = stub.chat_heads();
        assert_eq!(chat.len(), 1);
        assert!(
            !chat[0].to_ascii_lowercase().contains("authorization"),
            "a keyless provider sends no Authorization header: {}",
            chat[0]
        );
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8b_first_run_default_provider_prepares_without_network() {
        // The default path creates the template and
        // stores the key; prepare() must reach a
        // ready config whose credential resolves
        // through gev-ai's own surface (the editor's
        // resolution) — the send itself would go to
        // the real OpenRouter endpoint, so the test
        // stops at prepare, by design.
        let home = FlowHome::new("firstrun-default");
        let mut prompt = ScriptedPrompt::new()
            .with_line("")
            .with_secret(FLOW_SECRET)
            .with_confirm(true);
        let (cfg, store, _log_dir_cfg) = prepare(&mut prompt, &home.ai(), Some(&home.state()), &Selection::NONE)
            .expect("the default first run prepares");
        assert_eq!(cfg.provider_name, "OpenRouter");
        assert_eq!(cfg.credential, "openrouter-main");
        assert!(home.ai().exists(), "the template was created");
        let resolution =
            gev_ai::client::resolve_key_live(&cfg, store_ref(store.as_ref()));
        assert!(
            matches!(resolution, gev_ai::client::KeyResolution::Key(_)),
            "the stored key resolves through the engine surface: {resolution:?}"
        );
    }

    #[test]
    fn a8b_consent_withheld_stores_nothing() {
        let stub = start_flow_stub(true);
        let (home, _id) = flow_provider_home("consent-no", &stub, "file");
        let mut prompt = ScriptedPrompt::new()
            .with_secret(FLOW_SECRET)
            .with_confirm(false);
        let (code, answer) = flow_ask(&mut prompt, &home, "hello?");
        assert_eq!(code, 1);
        assert_eq!(answer, None);
        assert!(
            prompt.notes_text().contains("consent declined"),
            "the refusal is the consent class: {}",
            prompt.notes_text()
        );
        assert!(!home.gevcard().exists(), "nothing was stored anywhere");
        assert!(stub.heads().is_empty(), "no request was made");
    }

    #[test]
    fn a8b_consent_approved_stores_and_answers() {
        let stub = start_flow_stub(true);
        let (home, id) = flow_provider_home("consent-yes", &stub, "file");
        let mut prompt = ScriptedPrompt::new()
            .with_secret(FLOW_SECRET)
            .with_confirm(true);
        let (code, answer) = flow_ask(&mut prompt, &home, "hello?");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        let stored = std::fs::read_to_string(home.gevcard()).unwrap();
        assert!(stored.contains(&id), "the credential landed under its id");
        let chat = stub.chat_heads();
        assert_eq!(chat.len(), 1);
        assert!(chat[0].to_ascii_lowercase().contains(&format!("bearer {FLOW_SECRET}")));
    }

    #[test]
    fn a8b_discovery_failure_falls_back_to_manual_model_entry() {
        let stub = start_flow_stub(false);
        let home = FlowHome::new("manual-model");
        let mut prompt = ScriptedPrompt::new()
            .with_line("custom")
            .with_line("Stub Manual")
            .with_line(&stub.base_url)
            .with_file_store_on_key_entry(home.ai())
            .with_secret(FLOW_SECRET)
            .with_confirm(true)
            .with_line("stub/manual-1");
        let (code, answer) = flow_ask(&mut prompt, &home, "hello?");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        assert!(
            prompt.notes_text().contains("model discovery failed"),
            "the failure was announced before the fallback: {}",
            prompt.notes_text()
        );
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.model_for("Stub Manual"), Some("stub/manual-1"));
    }

    #[test]
    fn a8b_missing_credential_prompts_on_a_later_run() {
        let stub = start_flow_stub(true);
        let (home, _id) = flow_provider_home("later-run", &stub, "auto");
        let mut prompt = ScriptedPrompt::new()
            .with_secret(FLOW_SECRET)
            .with_confirm(true);
        let (code, answer) = flow_ask(&mut prompt, &home, "hello again?");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        assert!(
            prompt.notes_text().contains("needs an API key"),
            "the prompt was provider-driven: {}",
            prompt.notes_text()
        );
        // And a second run needs no prompt at all:
        // the credential now resolves on its own.
        let mut quiet = ScriptedPrompt::new();
        let (code, answer) = flow_ask(&mut quiet, &home, "and again?");
        assert_eq!(code, 0, "notes: {}", quiet.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
    }

    #[test]
    fn a8b_non_interactive_setup_is_refused_without_requests() {
        // Clean home, no terminal: first-run cannot
        // run, nothing is created, nothing is sent.
        let home = FlowHome::new("nontty-clean");
        let mut prompt = ScriptedPrompt::default();
        prompt.interactive = false;
        let result = prepare(&mut prompt, &home.ai(), Some(&home.state()), &Selection::NONE);
        assert!(result.is_err(), "setup refuses without a terminal");
        assert!(!home.ai().exists(), "no template was created");

        // Configured provider, missing credential,
        // no terminal: the prompt cannot run either.
        let stub = start_flow_stub(true);
        let (home, _id) = flow_provider_home("nontty-absent", &stub, "auto");
        let mut prompt = ScriptedPrompt::default();
        prompt.interactive = false;
        let (code, answer) = flow_ask(&mut prompt, &home, "hello?");
        assert_eq!(code, 1);
        assert_eq!(answer, None);
        assert!(stub.heads().is_empty(), "zero requests without a terminal");
    }

    #[test]
    fn a8b_cli_setup_is_usable_by_the_editor_surface() {
        // Interoperability, CLI → editor direction:
        // a provider + credential set up through the
        // CLI flow in a temp home is then resolved
        // and ANSWERED through the editor-side
        // surface (the A6h host shape: fresh checked
        // load → resolve_for_use → Session) with no
        // translation and no further setup.
        let stub = start_flow_stub(true);
        let home = FlowHome::new("interop-out");
        let mut prompt = ScriptedPrompt::new()
            .with_line("custom")
            .with_line("Stub Interop")
            .with_line(&stub.base_url)
            .with_file_store_on_key_entry(home.ai())
            .with_secret(FLOW_SECRET)
            .with_confirm(true)
            .with_line("1");
        let (code, _) = flow_ask(&mut prompt, &home, "first question");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());

        let slice = gev_ai::aistate::load_from_path_checked(&home.state()).unwrap();
        let providers = AiProviders::load_from(&home.ai());
        let cfg = providers.resolve_for_use(&slice);
        assert_eq!(cfg.provider_name, "Stub Interop");
        let store = gev_ai::gevcard::installed_store(&home.ai())
            .unwrap()
            .expect("a store is installed for the CLI-stored credential");
        let (code, answer) = match run_turn(
            &Turn::bare("second question"),
            &cfg,
            Some(store),
            None,
            false,
            "gev: asking (test)",
            CLI_SYSTEM_PROMPT,
        ) {
            Ok(answer) => (0, Some(answer)),
            Err(code) => (code, None),
        };
        assert_eq!(code, 0);
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        assert_eq!(stub.chat_heads().len(), 2, "both hosts sent through the one store");
    }

    // ---- A8d (W2) pre-dispatch freshness --------
    //
    // The other-process shape, CLI form: `prepare`
    // resolves the configuration, then the files
    // change (process B), then the pre-dispatch
    // check must refuse with ZERO requests reaching
    // the stub. Each case names its expected class
    // through the engine's own comparison over a
    // fresh resolution, and asserts the gate's
    // refusal separately.

    use gev_ai::client::FreshnessChange;

    const A8D_BETA: &str = "\n[[providers]]\nname = \"Flow Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\nmodel = \"stub/beta-1\"\napi_key_env = \"\"\n";

    fn a8d_alpha_entry(stub: &FlowStub, fields: &str) -> String {
        format!(
            "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{}\"\nmodel = \"stub/alpha-1\"\napi_key_env = \"\"\n{fields}",
            stub.base_url
        )
    }

    /// A home defining Alpha at the stub (plus
    /// `extra` ai.toml text), the state pick naming
    /// Alpha. Alpha needs no key and has a model,
    /// so `prepare` itself makes no requests.
    fn a8d_home(tag: &str, stub: &FlowStub, extra: &str) -> FlowHome {
        let home = FlowHome::new(tag);
        std::fs::write(home.ai(), format!("{}{extra}", a8d_alpha_entry(stub, ""))).unwrap();
        std::fs::write(home.state(), "ai_provider = \"Flow Alpha\"\n").unwrap();
        home
    }

    fn a8d_prepare(home: &FlowHome) -> AiConfig {
        let mut prompt = ScriptedPrompt::new();
        let (cfg, _store, _log) = prepare(&mut prompt, &home.ai(), Some(&home.state()), &Selection::NONE)
            .expect("the staged home prepares");
        assert_eq!(cfg.provider_name, "Flow Alpha");
        cfg
    }

    /// The fresh resolution, through the engine
    /// surface, so a test can name the class the
    /// gate must find.
    fn a8d_fresh(home: &FlowHome) -> AiConfig {
        let slice = gev_ai::aistate::load_from_path_checked(&home.state()).unwrap();
        AiProviders::load_from(&home.ai()).resolve_for_use(&slice)
    }

    fn a8d_assert_refused(home: &FlowHome, cfg: &AiConfig, class: FreshnessChange) {
        assert_eq!(
            gev_ai::client::freshness_change(cfg, &a8d_fresh(home)),
            Some(class),
            "the fresh resolution differs on the expected field"
        );
        assert!(
            verify_fresh_before_dispatch(&home.ai(), Some(&home.state()), cfg, &Selection::NONE).is_err(),
            "the pre-dispatch check refuses"
        );
    }

    #[test]
    fn a8d_predispatch_refuses_a_provider_removed_and_blocked_after_prepare() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-removed", &stub, A8D_BETA);
        let cfg = a8d_prepare(&home);
        // Process B removes the selected provider:
        // the definition leaves ai.toml and the
        // removal block is recorded in state (the
        // aftermath the management layer leaves).
        std::fs::write(
            home.ai(),
            "[[providers]]\nname = \"Flow Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\nmodel = \"stub/beta-1\"\napi_key_env = \"\"\n",
        )
        .unwrap();
        std::fs::write(
            home.state(),
            "ai_provider = \"Flow Alpha\"\n\n[[ai_blocked]]\nname = \"Flow Alpha\"\nreason = \"provider \\\"Flow Alpha\\\" was removed\"\n",
        )
        .unwrap();
        a8d_assert_refused(&home, &cfg, FreshnessChange::ProviderBlocked);
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_refuses_an_endpoint_path_change_after_prepare() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-endpoint", &stub, "");
        let cfg = a8d_prepare(&home);
        // Same origin, different PATH: the
        // comparison is over the full endpoint, not
        // the origin alone.
        let moved = stub.base_url.trim_end_matches("/v1").to_string() + "/v2";
        std::fs::write(
            home.ai(),
            format!(
                "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{moved}\"\nmodel = \"stub/alpha-1\"\napi_key_env = \"\"\n"
            ),
        )
        .unwrap();
        a8d_assert_refused(&home, &cfg, FreshnessChange::EndpointChanged);
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_refuses_an_auth_method_change_after_prepare() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-auth", &stub, "");
        let cfg = a8d_prepare(&home);
        std::fs::write(
            home.ai(),
            format!(
                "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{}\"\nmodel = \"stub/alpha-1\"\nauth = \"env\"\napi_key_env = \"FLOW_ALPHA_KEY\"\n",
                stub.base_url
            ),
        )
        .unwrap();
        a8d_assert_refused(&home, &cfg, FreshnessChange::AuthChanged);
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_refuses_a_credential_reference_change_after_prepare() {
        let stub = start_flow_stub(true);
        // Alpha's auth is pinned to "none", so the
        // env reference can change without the
        // method changing with it.
        let home = FlowHome::new("w2-credential");
        std::fs::write(home.ai(), a8d_alpha_entry(&stub, "auth = \"none\"\n")).unwrap();
        std::fs::write(home.state(), "ai_provider = \"Flow Alpha\"\n").unwrap();
        let cfg = a8d_prepare(&home);
        std::fs::write(
            home.ai(),
            format!(
                "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{}\"\nmodel = \"stub/alpha-1\"\nauth = \"none\"\napi_key_env = \"FLOW_ALPHA_KEY\"\n",
                stub.base_url
            ),
        )
        .unwrap();
        a8d_assert_refused(&home, &cfg, FreshnessChange::CredentialChanged);
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_refuses_a_model_change_after_prepare() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-model", &stub, "");
        let cfg = a8d_prepare(&home);
        std::fs::write(
            home.ai(),
            format!(
                "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{}\"\nmodel = \"stub/alpha-9\"\napi_key_env = \"\"\n",
                stub.base_url
            ),
        )
        .unwrap();
        a8d_assert_refused(&home, &cfg, FreshnessChange::ModelChanged);
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_refuses_a_selection_change_after_prepare() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-selection", &stub, A8D_BETA);
        let cfg = a8d_prepare(&home);
        // Process B selects the other provider.
        std::fs::write(home.state(), "ai_provider = \"Flow Beta\"\n").unwrap();
        a8d_assert_refused(&home, &cfg, FreshnessChange::ProviderChanged);
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_ignores_an_unrelated_providers_change() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-unrelated", &stub, A8D_BETA);
        let mut prompt = ScriptedPrompt::new();
        let (cfg, store, log_dir_cfg) =
            prepare(&mut prompt, &home.ai(), Some(&home.state()), &Selection::NONE).expect("prepare");
        // Process B changes only Beta's model: the
        // comparison is field-scoped to the selected
        // provider's resolution, not a whole-file
        // hash — the turn proceeds and sends.
        std::fs::write(
            home.ai(),
            format!(
                "{}\n[[providers]]\nname = \"Flow Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\nmodel = \"stub/beta-2\"\napi_key_env = \"\"\n",
                a8d_alpha_entry(&stub, "")
            ),
        )
        .unwrap();
        assert_eq!(
            gev_ai::client::freshness_change(&cfg, &a8d_fresh(&home)),
            None,
            "an unrelated provider's change is not a freshness change"
        );
        let answer = dispatch_after_prepare(
            &Turn::bare("hello?"),
            &cfg,
            store,
            log_dir_cfg.as_deref(),
            false,
            &home.ai(),
            Some(&home.state()),
            &Selection::NONE,
        )
        .expect("the turn dispatches under the unchanged resolution");
        assert_eq!(answer, FLOW_REPLY);
        assert_eq!(stub.chat_heads().len(), 1, "the send went out normally");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8d_predispatch_fails_closed_on_an_unreadable_state_file() {
        let stub = start_flow_stub(true);
        let home = a8d_home("w2-unreadable", &stub, "");
        let cfg = a8d_prepare(&home);
        std::fs::write(home.state(), "not [valid toml").unwrap();
        assert!(
            verify_fresh_before_dispatch(&home.ai(), Some(&home.state()), &cfg, &Selection::NONE).is_err(),
            "an unreliable fresh read refuses, never sends on stale state"
        );
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    /// A prompt that rewrites the provider's
    /// endpoint WHILE the key entry is running —
    /// another process acting during the lengthy
    /// interactive setup, which is exactly the gap
    /// the CLI's pre-dispatch check exists for.
    struct SaboteurPrompt {
        inner: ScriptedPrompt,
        ai_path: PathBuf,
        from: String,
        to: String,
        fired: bool,
    }

    impl Prompt for SaboteurPrompt {
        fn interactive(&self) -> bool {
            true
        }
        fn is_terminal(&self) -> bool {
            self.inner.is_terminal()
        }
        fn note(&mut self, text: &str) {
            self.inner.note(text);
        }
        fn copy_to_clipboard(&mut self, text: &str) -> bool {
            self.inner.copy_to_clipboard(text)
        }
        fn line(&mut self, label: &str) -> Option<String> {
            self.inner.line(label)
        }
        fn secret(&mut self, label: &str) -> Option<String> {
            if !self.fired {
                self.fired = true;
                let text = std::fs::read_to_string(&self.ai_path).unwrap();
                assert!(text.contains(&self.from), "the staged endpoint is present");
                std::fs::write(&self.ai_path, text.replace(&self.from, &self.to)).unwrap();
            }
            self.inner.secret(label)
        }
        fn confirm(&mut self, label: &str) -> bool {
            self.inner.confirm(label)
        }
    }

    #[test]
    fn a8d_predispatch_refuses_a_change_made_during_interactive_setup() {
        let stub = start_flow_stub(true);
        let (home, _id) = flow_provider_home("w2-setup-gap", &stub, "file");
        let moved = stub.base_url.trim_end_matches("/v1").to_string() + "/v2";
        let mut prompt = SaboteurPrompt {
            inner: ScriptedPrompt::new()
                .with_secret(FLOW_SECRET)
                .with_confirm(true),
            ai_path: home.ai(),
            from: stub.base_url.clone(),
            to: moved,
            fired: false,
        };
        // prepare resolves Alpha at /v1, then the
        // key entry runs — and during it, the
        // endpoint moves to /v2.
        let (cfg, store, log_dir_cfg) =
            prepare(&mut prompt, &home.ai(), Some(&home.state()), &Selection::NONE).expect("setup completes");
        assert!(prompt.fired, "the saboteur acted during setup");
        assert_eq!(cfg.base_url, stub.base_url, "the resolution predates the change");
        assert_eq!(
            gev_ai::client::freshness_change(&cfg, &a8d_fresh(&home)),
            Some(FreshnessChange::EndpointChanged)
        );
        let result = dispatch_after_prepare(
            &Turn::bare("hello?"),
            &cfg,
            store,
            log_dir_cfg.as_deref(),
            false,
            &home.ai(),
            Some(&home.state()),
            &Selection::NONE,
        );
        assert!(result.is_err(), "the pre-dispatch check refuses the turn");
        assert!(
            stub.chat_heads().is_empty(),
            "zero chat requests reached the stub: {:?}",
            stub.heads()
        );
        assert_eq!(stub.dropped(), 0);
    }

    // ---- A8h command generation (flow) -----------
    //
    // The `-c` spine in-process: prepare + the
    // command dispatch (freshness gate, then the
    // turn under the command prompt), over the
    // flow stub. The dialect is read off the wire
    // from the recorded request bodies; stdout
    // itself (cleaning, the trailing newline, the
    // never-executes pin) is binary-level in
    // cli/tests/cli_command.rs.

    /// Drive prepare + the command dispatch
    /// exactly as the `-c` route does, returning
    /// the exit code and the raw committed answer.
    fn flow_command(
        prompt: &mut ScriptedPrompt,
        home: &FlowHome,
        instruction: &str,
        sel: &Selection,
        dialect: ShellDialect,
        basis: ShellBasis,
    ) -> (i32, Option<String>) {
        match prepare(prompt, &home.ai(), Some(&home.state()), sel) {
            Ok((cfg, store, log_dir_cfg)) => match dispatch_command_after_prepare(
                &Turn::bare(instruction),
                &cfg,
                store,
                log_dir_cfg.as_deref(),
                false,
                &home.ai(),
                Some(&home.state()),
                sel,
                dialect,
                basis,
            ) {
                Ok(answer) => (0, Some(answer)),
                Err(code) => (code, None),
            },
            Err(code) => (code, None),
        }
    }

    #[test]
    fn a8h_command_flow_sends_the_dialect_prompt() {
        let stub = start_flow_stub(true);
        let home = a8d_home("cmd-dialects", &stub, "");
        let mut prompt = ScriptedPrompt::new();
        // Explicit pwsh: the system message names
        // PowerShell 7 — and not the 5.1 dialect.
        let (code, answer) = flow_command(
            &mut prompt,
            &home,
            "list files",
            &Selection::NONE,
            ShellDialect::PowerShell7,
            ShellBasis::Explicit,
        );
        assert_eq!(code, 0);
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        let bodies = stub.bodies();
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0].contains("The user's shell is PowerShell 7."),
            "the system message names the pwsh dialect: {}",
            bodies[0]
        );
        assert!(
            !bodies[0].contains("Windows PowerShell 5.1"),
            "the 5.1 dialect is not named: {}",
            bodies[0]
        );
        assert!(
            bodies[0].contains("list files"),
            "the instruction rides as the user message: {}",
            bodies[0]
        );
        // Explicit powershell: the 5.1 dialect, same
        // home, a second request.
        let (code, _) = flow_command(
            &mut prompt,
            &home,
            "list files",
            &Selection::NONE,
            ShellDialect::PowerShell51,
            ShellBasis::Explicit,
        );
        assert_eq!(code, 0);
        let bodies = stub.bodies();
        assert_eq!(bodies.len(), 2);
        assert!(
            bodies[1].contains("The user's shell is Windows PowerShell 5.1."),
            "the system message names the 5.1 dialect: {}",
            bodies[1]
        );
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8h_command_dispatch_refuses_a_freshness_change_with_zero_requests() {
        let stub = start_flow_stub(true);
        let home = a8d_home("cmd-fresh", &stub, "");
        let mut prompt = ScriptedPrompt::new();
        let (cfg, store, log_dir_cfg) =
            prepare(&mut prompt, &home.ai(), Some(&home.state()), &Selection::NONE)
                .expect("the staged home prepares");
        // Process B moves the endpoint after
        // prepare: the -c dispatch hits the same
        // A8d gate as the ask's and refuses.
        let moved = stub.base_url.trim_end_matches("/v1").to_string() + "/v2";
        std::fs::write(
            home.ai(),
            format!(
                "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{moved}\"\nmodel = \"stub/alpha-1\"\napi_key_env = \"\"\n"
            ),
        )
        .unwrap();
        let result = dispatch_command_after_prepare(
            &Turn::bare("list files"),
            &cfg,
            store,
            log_dir_cfg.as_deref(),
            false,
            &home.ai(),
            Some(&home.state()),
            &Selection::NONE,
            ShellDialect::Bash,
            ShellBasis::Explicit,
        );
        assert!(result.is_err(), "the freshness gate refuses the -c dispatch");
        assert!(stub.heads().is_empty(), "zero requests reached the stub");
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8h_command_overrides_compose_and_write_no_state() {
        let stub = start_flow_stub(true);
        let home = FlowHome::new("cmd-override");
        // Two providers, both at the stub; Alpha is
        // the standing pick, Beta the override.
        std::fs::write(
            home.ai(),
            format!(
                "[[providers]]\nname = \"Flow Alpha\"\nbase_url = \"{}\"\nmodel = \"stub/alpha-1\"\napi_key_env = \"\"\n\n[[providers]]\nname = \"Flow Beta\"\nbase_url = \"{}\"\nmodel = \"stub/beta-2\"\napi_key_env = \"\"\n",
                stub.base_url, stub.base_url
            ),
        )
        .unwrap();
        std::fs::write(home.state(), "ai_provider = \"Flow Alpha\"\n").unwrap();
        let state_before = std::fs::read(home.state()).unwrap();
        let ai_before = std::fs::read(home.ai()).unwrap();
        let sel = Selection {
            provider: Some("Flow Beta".to_string()),
            model: Some("stub/beta-9".to_string()),
        };
        let mut prompt = ScriptedPrompt::new();
        let (code, answer) = flow_command(
            &mut prompt,
            &home,
            "list files",
            &sel,
            ShellDialect::Bash,
            ShellBasis::Explicit,
        );
        assert_eq!(code, 0, "the override command generation sends");
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        let bodies = stub.bodies();
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0].contains("stub/beta-9"),
            "the invocation-local model is on the wire: {}",
            bodies[0]
        );
        assert!(
            bodies[0].contains("The user's shell is bash."),
            "the dialect is on the wire: {}",
            bodies[0]
        );
        assert_eq!(
            std::fs::read(home.state()).unwrap(),
            state_before,
            "an override -c writes no state"
        );
        assert_eq!(
            std::fs::read(home.ai()).unwrap(),
            ai_before,
            "an override -c writes no configuration"
        );
        assert_eq!(stub.dropped(), 0);
    }

    // ---- A8e model verbs -------------------------
    //
    // The verbs driven in-process over staged
    // homes, through the Prompt seam: add's full
    // flow, key rotation, use (including the
    // removal-block lift), rm's credential-fate
    // report, and the read-only verbs' exit codes
    // (their stdout content is pinned at binary
    // level in tests/cli_model.rs — stdout is not
    // captured in-process).

    const ROTATED_SECRET: &str = "<redacted>";

    /// Drive one `gev model` invocation in-process
    /// over a staged home.
    fn model_run(prompt: &mut ScriptedPrompt, home: &FlowHome, args: &[&str]) -> i32 {
        let tokens: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        model_command(&tokens, prompt, Some((&home.ai(), Some(&home.state()))))
    }

    /// A fresh home whose [gevcard] policy is the
    /// file backend (so consent is scriptable and
    /// no OS keyring is involved).
    fn stage_home(tag: &str) -> FlowHome {
        let home = FlowHome::new(tag);
        std::fs::write(home.ai(), "[gevcard]\nstorage = \"file\"\n").unwrap();
        home
    }

    /// Stage one Stored provider through the
    /// management layer (the editor's own
    /// operations), optionally with a key already
    /// stored under the given credential id.
    fn stage_provider(
        home: &FlowHome,
        stub: &FlowStub,
        name: &str,
        credential: &str,
        key: Option<&str>,
    ) {
        let provider = gev_ai::client::Provider {
            name: name.to_string(),
            base_url: stub.base_url.clone(),
            model: "stub/alpha-1".to_string(),
            api_key_env: String::new(),
            auth: gev_ai::client::AuthMethod::Stored,
            credential: credential.to_string(),
        };
        let outcome = gev_ai::manage::add_provider(&home.ai(), &home.state(), &provider);
        assert!(
            matches!(
                outcome.definition,
                gev_ai::manage::AddDefinition::Appended { .. }
                    | gev_ai::manage::AddDefinition::StoredInState { .. }
            ),
            "staging {name} landed: {:?}",
            outcome.definition
        );
        if let Some(key) = key {
            let origin = gev_ai::client::endpoint_origin(&stub.base_url)
                .unwrap()
                .canonical();
            let envelope =
                gev_ai::client::CredentialEnvelope::new(origin, key.to_string()).unwrap();
            let outcome = gev_ai::manage::setup_credential(
                &home.ai(),
                gev_ai::gevcard::PlaintextConsent::Approved,
                credential,
                &envelope,
            )
            .expect("the setup wrapper runs");
            assert!(matches!(
                outcome,
                gev_ai::gevcard::SetupOutcome::Complete { .. }
            ));
        }
    }

    /// The key a stored provider's config resolves
    /// to, through the engine's own live resolution
    /// over a freshly installed store.
    fn resolved_key(home: &FlowHome, name: &str) -> Option<String> {
        let slice = gev_ai::aistate::load_from_path(&home.state());
        let providers = AiProviders::load_from(&home.ai());
        let merged = providers.merged_with_state(&slice);
        let provider = merged
            .list
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("{name} is staged"));
        let cfg = gev_ai::client::config_for(
            provider,
            None,
            "",
            gev_ai::client::ContextPolicy::default(),
        );
        let store = gev_ai::gevcard::installed_store(&home.ai())
            .unwrap()
            .expect("a store is installed");
        gev_ai::client::resolve_key_live(&cfg, Some(&*store)).into_key()
    }

    #[test]
    fn a8e_model_add_stored_provider_completes_and_answers() {
        // The full add flow (name → endpoint →
        // masked key → consent → discovery pick;
        // Stored is the only auth the CLI add
        // creates — the A8e follow-up removed the
        // auth-type question), then the added
        // provider is usable by an ask and visible
        // to the editor-side resolution — the
        // minimal set's interoperability, CLI →
        // ask/editor direction.
        let stub = start_flow_stub(true);
        let home = FlowHome::new("model-add");
        let mut prompt = ScriptedPrompt::new()
            .with_line("Stub Added")
            .with_line(&stub.base_url)
            .with_secret(FLOW_SECRET)
            .with_confirm(true)
            .with_line("1");
        let code = model_run(&mut prompt, &home, &["add"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        // The definition landed, selected, with a
        // generated credential id…
        let providers = AiProviders::load_from(&home.ai());
        let added = providers
            .list
            .iter()
            .find(|p| p.name == "Stub Added")
            .expect("the provider was added");
        assert_eq!(added.auth, gev_ai::client::AuthMethod::Stored);
        assert!(!added.credential.is_empty());
        // …the discovery pick persisted as the
        // model override through the shared state
        // transaction…
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.provider.as_deref(), Some("Stub Added"));
        assert_eq!(slice.model_for("Stub Added"), Some("stub/alpha-1"));
        // …the key resolves through the engine's
        // own surface (the editor's resolution)…
        assert_eq!(
            resolved_key(&home, "Stub Added").as_deref(),
            Some(FLOW_SECRET)
        );
        // …and an ask over the same home answers,
        // carrying the stored key.
        let mut ask_prompt = ScriptedPrompt::new();
        let (code, answer) = flow_ask(&mut ask_prompt, &home, "What does the stub do?");
        assert_eq!(code, 0, "notes: {}", ask_prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        let chat = stub.chat_heads();
        assert_eq!(chat.len(), 1);
        assert!(
            chat[0]
                .to_ascii_lowercase()
                .contains(&format!("bearer {FLOW_SECRET}")),
            "the ask carried the key stored by model add"
        );
        assert_eq!(stub.dropped(), 0);
        // The key never appears in the dialogue.
        assert!(!prompt.notes_text().contains(FLOW_SECRET));
    }

    #[test]
    fn ollama_model_add_takes_the_default_url_and_never_asks_a_key() {
        // `gev model add` naming the profile (Jojo,
        // 2026-12-11): the name canonicalises, an
        // empty URL answer takes the local default,
        // and NO key is asked — none is queued in
        // the script, so a key question would
        // cancel the add. Discovery against the
        // (absent) local server fails, so the model
        // step lands on manual entry.
        let home = FlowHome::new("model-add-ollama");
        let mut prompt = ScriptedPrompt::new()
            .with_line("ollama")
            .with_line("")
            .with_line("llama3.2");
        let code = model_run(&mut prompt, &home, &["add"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let providers = AiProviders::load_from(&home.ai());
        let added = providers
            .list
            .iter()
            .find(|p| p.name == "Ollama")
            .expect("the provider was added under the canonical name");
        assert_eq!(added.base_url, gev_ai::client::OLLAMA_BASE_URL);
        assert_eq!(added.auth, gev_ai::client::AuthMethod::None);
        assert!(added.credential.is_empty());
        assert!(added.api_key_env.is_empty());
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.provider.as_deref(), Some("Ollama"));
        assert_eq!(slice.model_for("Ollama"), Some("llama3.2"));
    }

    #[test]
    fn a8e_model_add_refuses_without_a_terminal_and_creates_nothing() {
        let home = FlowHome::new("model-add-nontty");
        let mut prompt = ScriptedPrompt::new();
        prompt.interactive = false;
        let code = model_run(&mut prompt, &home, &["add"]);
        assert_eq!(code, 1);
        assert!(
            prompt.notes_text().contains("needs a terminal"),
            "the refusal names the terminal requirement: {}",
            prompt.notes_text()
        );
        assert!(
            !home.ai().exists(),
            "no configuration was created by a non-interactive add"
        );
    }

    #[test]
    fn a8e_model_key_replaces_the_stored_key() {
        let stub = start_flow_stub(true);
        let home = stage_home("model-key");
        stage_provider(&home, &stub, "Flow Alpha", "flow-alpha-main", Some(FLOW_SECRET));
        assert_eq!(
            resolved_key(&home, "Flow Alpha").as_deref(),
            Some(FLOW_SECRET)
        );
        let mut prompt = ScriptedPrompt::new().with_secret(ROTATED_SECRET);
        let code = model_run(&mut prompt, &home, &["key", "Flow Alpha"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(
            resolved_key(&home, "Flow Alpha").as_deref(),
            Some(ROTATED_SECRET),
            "the stored key was replaced under the same credential"
        );
        // And the next ask carries the rotated key.
        let mut ask_prompt = ScriptedPrompt::new();
        let (code, answer) = flow_ask(&mut ask_prompt, &home, "What does alpha do?");
        assert_eq!(code, 0);
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        let chat = stub.chat_heads();
        assert_eq!(chat.len(), 1);
        assert!(
            chat[0]
                .to_ascii_lowercase()
                .contains(&format!("bearer {ROTATED_SECRET}")),
            "the ask carried the rotated key"
        );
        assert!(!prompt.notes_text().contains(ROTATED_SECRET));
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8e_model_key_refuses_env_providers_and_non_terminals() {
        let stub = start_flow_stub(true);
        let home = stage_home("model-key-refusals");
        // An env provider: no stored key exists to
        // set, and gev never converts the auth
        // method on its own.
        let env_provider = gev_ai::client::Provider {
            name: "Env Alpha".to_string(),
            base_url: stub.base_url.clone(),
            model: "stub/alpha-1".to_string(),
            api_key_env: "FLOW_ENV_KEY".to_string(),
            auth: gev_ai::client::AuthMethod::Env,
            credential: String::new(),
        };
        let outcome = gev_ai::manage::add_provider(&home.ai(), &home.state(), &env_provider);
        assert!(matches!(
            outcome.definition,
            gev_ai::manage::AddDefinition::Appended { .. }
        ));
        let mut prompt = ScriptedPrompt::new().with_secret(ROTATED_SECRET);
        let code = model_run(&mut prompt, &home, &["key", "Env Alpha"]);
        assert_eq!(code, 1);
        assert!(
            prompt.notes_text().contains("FLOW_ENV_KEY"),
            "the refusal names the variable: {}",
            prompt.notes_text()
        );
        // A stored provider without a terminal: the
        // refusal lands before any prompt, and the
        // store is untouched.
        stage_provider(&home, &stub, "Flow Alpha", "flow-alpha-main", Some(FLOW_SECRET));
        let mut prompt = ScriptedPrompt::new();
        prompt.interactive = false;
        let code = model_run(&mut prompt, &home, &["key", "Flow Alpha"]);
        assert_eq!(code, 1);
        assert!(prompt.notes_text().contains("needs a terminal"));
        assert_eq!(
            resolved_key(&home, "Flow Alpha").as_deref(),
            Some(FLOW_SECRET),
            "the stored key is unchanged"
        );
        // An unknown provider is refused by name.
        let mut prompt = ScriptedPrompt::new().with_secret(ROTATED_SECRET);
        let code = model_run(&mut prompt, &home, &["key", "No Such"]);
        assert_eq!(code, 1);
        assert!(prompt.notes_text().contains("no provider named 'No Such'"));
    }

    #[test]
    fn a8e_model_use_switches_provider_and_sets_model() {
        let stub = start_flow_stub(true);
        let home = stage_home("model-use");
        stage_provider(&home, &stub, "Flow Alpha", "flow-alpha-main", None);
        stage_provider(&home, &stub, "Flow Beta", "flow-beta-main", None);
        // The adds selected each in turn; the pick
        // stands at Beta. `use` moves it, and the
        // model form remembers the model in the
        // same invocation.
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["use", "Flow Alpha"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.provider.as_deref(), Some("Flow Alpha"));

        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["use", "Flow Beta", "stub/beta-2"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.provider.as_deref(), Some("Flow Beta"));
        assert_eq!(slice.model_for("Flow Beta"), Some("stub/beta-2"));
        // Resolution sees the remembered model.
        let cfg = AiProviders::load_from(&home.ai()).resolve_for_use(&slice);
        assert_eq!(cfg.provider_name, "Flow Beta");
        assert_eq!(cfg.model, "stub/beta-2");

        // An unknown provider is refused by name
        // and the pick does not move.
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["use", "No Such"]);
        assert_eq!(code, 1);
        assert!(prompt.notes_text().contains("no provider named 'No Such'"));
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert_eq!(slice.provider.as_deref(), Some("Flow Beta"));
    }

    /// Stage the A6f-3 promotion scenario: a file
    /// definition selected as current, shadowed by
    /// a state fallback of the same name; removing
    /// the file definition promotes the twin and
    /// records the block. Returns the twin's
    /// endpoint for the post-lift assertion.
    fn stage_blocked_twin(home: &FlowHome, file_url: &str, twin_url: &str) {
        let file_provider = gev_ai::client::Provider {
            name: "Twin".to_string(),
            base_url: file_url.to_string(),
            model: "stub/alpha-1".to_string(),
            api_key_env: String::new(),
            auth: gev_ai::client::AuthMethod::Stored,
            credential: "twin-file-main".to_string(),
        };
        let outcome = gev_ai::manage::add_provider(&home.ai(), &home.state(), &file_provider);
        assert!(matches!(
            outcome.definition,
            gev_ai::manage::AddDefinition::Appended { .. }
        ));
        let twin = gev_ai::aistate::AddedProvider {
            name: "Twin".to_string(),
            base_url: twin_url.to_string(),
            model: "stub/alpha-1".to_string(),
            api_key_env: String::new(),
            auth: gev_ai::client::AuthMethod::Stored,
            credential: "twin-state-main".to_string(),
            unknown: Vec::new(),
        };
        let ops = [gev_ai::aistate::AiStateOp::SetAiProviders(vec![twin])];
        gev_ai::aistate::transact_state(
            &home.state(),
            &gev_ai::persist::TransactOpts::default(),
            &ops,
        )
        .expect("the fallback twin is staged");
        let outcome = gev_ai::manage::remove_provider(
            &home.ai(),
            &home.state(),
            "Twin",
            Some(gev_ai::manage::Home::AiToml),
        );
        assert!(
            matches!(
                outcome.definition,
                gev_ai::manage::RemoveDefinition::Removed { .. }
            ),
            "the file definition was removed: {:?}",
            outcome.definition
        );
        assert!(
            outcome.selection_blocked,
            "the promotion recorded the block (the scenario under test)"
        );
    }

    #[test]
    fn a8e_model_use_lifts_a_removal_block() {
        let stub = start_flow_stub(true);
        let twin_stub = start_flow_stub(true);
        let home = stage_home("model-use-lift");
        stage_blocked_twin(&home, &stub.base_url, &twin_stub.base_url);
        // The block stands on the name: a
        // resolution FOR "Twin" is the blocked
        // stand-in — the promoted twin must not be
        // sent to under the old selection (the
        // A6f-3 shape; the removal cleared the
        // pick, so the fallthrough itself resolves
        // elsewhere and is not the assertion here).
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert!(
            slice.blocked.iter().any(|b| b.name == "Twin"),
            "the staged removal recorded the block"
        );
        let merged = AiProviders::load_from(&home.ai()).merged_with_state(&slice);
        let cfg = merged.resolve(Some("Twin"), None);
        assert!(
            cfg.selection_block.is_some(),
            "a resolution for the blocked name is the blocked stand-in"
        );
        // The explicit selection lifts the block —
        // the A6 lift, through the CLI verb.
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["use", "Twin"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert!(
            prompt.notes_text().contains("block"),
            "the lift is announced: {}",
            prompt.notes_text()
        );
        let slice = gev_ai::aistate::load_from_path(&home.state());
        assert!(slice.blocked.is_empty(), "the block record is gone");
        let cfg = AiProviders::load_from(&home.ai()).resolve_for_use(&slice);
        assert!(cfg.selection_block.is_none());
        assert_eq!(cfg.provider_name, "Twin");
        assert_eq!(
            cfg.base_url, twin_stub.base_url,
            "the lifted selection resolves to the promoted twin, knowingly"
        );
    }

    #[test]
    fn a8e_model_rm_reports_an_orphaned_credential_without_deleting_it() {
        let stub = start_flow_stub(true);
        let home = stage_home("model-rm-orphan");
        stage_provider(&home, &stub, "Flow Alpha", "flow-alpha-main", Some(FLOW_SECRET));
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["rm", "Flow Alpha"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let notes = prompt.notes_text();
        assert!(notes.contains("removed"), "the removal is reported: {notes}");
        assert!(
            notes.contains("flow-alpha-main")
                && notes.contains("no longer referenced")
                && notes.contains("remains stored"),
            "the fate report names the orphaned credential and its survival: {notes}"
        );
        // The definition is gone…
        let providers = AiProviders::load_from(&home.ai());
        assert!(!providers.list.iter().any(|p| p.name == "Flow Alpha"));
        // …and the credential is still in the store:
        // a removal never deletes one.
        let store = gev_ai::gevcard::installed_store(&home.ai())
            .unwrap()
            .expect("a store is installed");
        assert!(
            store.get_credential("flow-alpha-main").is_ok(),
            "the orphaned credential remains stored"
        );
    }

    #[test]
    fn a8e_model_rm_reports_a_still_referenced_credential() {
        let stub = start_flow_stub(true);
        let home = stage_home("model-rm-shared");
        // Two providers sharing one credential id:
        // removing one must report the credential
        // still referenced by the other — and NOT
        // deleted.
        stage_provider(&home, &stub, "Flow Alpha", "shared-main", Some(FLOW_SECRET));
        stage_provider(&home, &stub, "Flow Beta", "shared-main", None);
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["rm", "Flow Alpha"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let notes = prompt.notes_text();
        assert!(
            notes.contains("shared-main")
                && notes.contains("still referenced by Flow Beta")
                && notes.contains("NOT deleted"),
            "the fate report names the surviving reference: {notes}"
        );
        // Beta still resolves the shared key.
        assert_eq!(
            resolved_key(&home, "Flow Beta").as_deref(),
            Some(FLOW_SECRET)
        );
        // Removing an absent provider is a named
        // refusal, not a silent success.
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["rm", "Flow Alpha"]);
        assert_eq!(code, 1);
        assert!(prompt.notes_text().contains("no provider named 'Flow Alpha'"));
    }

    #[test]
    fn a8e_model_status_and_list_exit_codes() {
        // No configuration at all: both read-only
        // verbs refuse with the no-config note.
        let home = FlowHome::new("model-status-empty");
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(model_run(&mut prompt, &home, &[]), 1);
        assert!(prompt.notes_text().contains("no provider is configured yet"));
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(model_run(&mut prompt, &home, &["list"]), 1);
        // A staged home: both report successfully
        // (content is pinned at binary level).
        let stub = start_flow_stub(true);
        let home = stage_home("model-status-ok");
        stage_provider(&home, &stub, "Flow Alpha", "flow-alpha-main", Some(FLOW_SECRET));
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(model_run(&mut prompt, &home, &[]), 0);
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(model_run(&mut prompt, &home, &["list"]), 0);
    }

    #[test]
    fn a8e_model_status_reports_a_blocked_selection() {
        // The A6g vacated-name shape: the ai.toml
        // selector selects "Gone"; removing it
        // vacates the name, clears the selector and
        // records the block — so the fallthrough
        // resolution status reads IS the blocked
        // stand-in, and status reports it (exit 1)
        // while list still reports (exit 0). An
        // explicit selection of the survivor then
        // resolves normally again.
        let home = FlowHome::new("model-status-blocked");
        std::fs::write(
            home.ai(),
            "provider = \"Gone\"\n\n[[providers]]\nname = \"Gone\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"GONE_KEY\"\nmodel = \"m1\"\n\n[[providers]]\nname = \"Stays\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"STAYS_KEY\"\nmodel = \"m2\"\n",
        )
        .unwrap();
        let outcome = gev_ai::manage::remove_provider(&home.ai(), &home.state(), "Gone", None);
        assert!(
            outcome.selection_blocked,
            "the staged removal recorded the block"
        );
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(model_run(&mut prompt, &home, &[]), 1, "status reports the block");
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(model_run(&mut prompt, &home, &["list"]), 0, "list still reports");
        let mut prompt = ScriptedPrompt::new();
        let code = model_run(&mut prompt, &home, &["use", "Stays"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let mut prompt = ScriptedPrompt::new();
        assert_eq!(
            model_run(&mut prompt, &home, &[]),
            0,
            "an explicit selection resolves past the fallthrough block"
        );
    }

    // ---- A8e follow-up: masked-entry component ---
    //
    // The entry state driven directly: typed and
    // pasted input count visibly (the mask grows),
    // the rendered form is glyphs only, and the
    // assembled value is exactly what was fed.

    #[test]
    fn secret_entry_counts_typed_characters_and_backspace() {
        let mut entry = SecretEntry::new();
        for c in "sk-live".chars() {
            assert_eq!(entry.feed(SecretEvent::Char(c)), SecretStep::Pending);
        }
        assert_eq!(entry.mask(), "•".repeat(7));
        assert_eq!(entry.feed(SecretEvent::Backspace), SecretStep::Pending);
        assert_eq!(entry.mask(), "•".repeat(6));
        assert_eq!(entry.feed(SecretEvent::Enter), SecretStep::Done);
        assert_eq!(entry.take(), "sk-liv");
    }

    #[test]
    fn secret_entry_counts_a_paste_as_one_event_and_drops_control_characters() {
        let mut entry = SecretEntry::new();
        // One paste event carrying the whole key —
        // the mask grows by the pasted length at
        // once (the feedback Jojo's report said
        // was missing entirely).
        assert_eq!(
            entry.feed(SecretEvent::Paste("sk-pasted-123".to_string())),
            SecretStep::Pending
        );
        assert_eq!(entry.mask(), "•".repeat(13));
        // A paste's line breaks and tabs are
        // control characters: they cannot enter a
        // credential and do not count.
        assert_eq!(
            entry.feed(SecretEvent::Paste("ab\ncd\t".to_string())),
            SecretStep::Pending
        );
        assert_eq!(entry.mask(), "•".repeat(17));
        assert_eq!(entry.feed(SecretEvent::Enter), SecretStep::Done);
        assert_eq!(entry.take(), "sk-pasted-123abcd");
    }

    #[test]
    fn secret_entry_mask_is_glyphs_only_and_cancel_discards() {
        let mut entry = SecretEntry::new();
        entry.feed(SecretEvent::Paste(FLOW_SECRET.to_string()));
        let mask = entry.mask();
        assert_eq!(mask.chars().count(), FLOW_SECRET.chars().count());
        assert!(
            mask.chars().all(|c| c == '•'),
            "the rendered form is mask glyphs only: {mask}"
        );
        assert!(!mask.contains(FLOW_SECRET), "the value is never rendered");
        assert_eq!(entry.feed(SecretEvent::Cancel), SecretStep::Cancelled);
    }

    // ---- A8e follow-up: the picker state machine -
    //
    // Rows + keys in, effects out — no terminal,
    // no PTY. The navigation rule is CLAMP at both
    // ends (no wrap).

    fn picker_row(name: &str, model: &str, current: bool) -> ProviderRow {
        ProviderRow {
            name: name.to_string(),
            model: model.to_string(),
            auth: gev_ai::client::AuthMethod::Stored,
            current,
            blocked: false,
        }
    }

    fn three_row_picker() -> ModelPicker {
        ModelPicker::new(vec![
            picker_row("Alpha", "alpha-1", true),
            picker_row("Beta", "beta-1", false),
            picker_row("Gamma", "gamma-1", false),
        ])
    }

    /// A discovered model whose provider reported
    /// no capabilities — the bare OpenAI shape.
    fn bare_model(id: &str) -> ModelInfo {
        ModelInfo {
            id: id.to_string(),
            context_length: None,
            vision: None,
            tools: None,
            free: false,
        }
    }

    #[test]
    fn picker_navigation_clamps_at_both_ends_and_starts_on_the_current_provider() {
        let mut picker = three_row_picker();
        assert_eq!(picker.selected, 0, "Alpha is current and first");
        assert!(picker.on_key(PickerKey::Up).is_empty());
        assert_eq!(picker.selected, 0, "Up at the top clamps, never wraps");
        picker.on_key(PickerKey::Down);
        picker.on_key(PickerKey::Char('j'));
        assert_eq!(picker.selected, 2);
        picker.on_key(PickerKey::Down);
        assert_eq!(picker.selected, 2, "Down at the bottom clamps, never wraps");
        picker.on_key(PickerKey::Char('k'));
        assert_eq!(picker.selected, 1);
        assert_eq!(picker.highlighted().map(|r| r.name.as_str()), Some("Beta"));
    }

    #[test]
    fn picker_filter_narrows_and_letters_type_instead_of_triggering_actions() {
        let mut picker = three_row_picker();
        assert!(picker.on_key(PickerKey::Char('/')).is_empty());
        assert_eq!(picker.mode, PickerMode::Filter);
        // 'd' would remove in Browse; in Filter it
        // is a letter of the filter.
        assert!(picker.on_key(PickerKey::Char('d')).is_empty());
        assert_eq!(picker.filter, "d");
        assert!(
            picker.visible_indices().is_empty(),
            "'d' the letter matches no row — and removed nothing"
        );
        picker.on_key(PickerKey::Backspace);
        assert_eq!(picker.filter, "");
        for c in "amm".chars() {
            picker.on_key(PickerKey::Char(c));
        }
        assert_eq!(picker.visible_indices().len(), 1, "only Gamma matches");
        assert_eq!(picker.highlighted().map(|r| r.name.as_str()), Some("Gamma"));
        // Enter leaves filter mode KEEPING the
        // filter; the narrowed list stays.
        assert!(picker.on_key(PickerKey::Enter).is_empty());
        assert_eq!(picker.mode, PickerMode::Browse);
        assert_eq!(picker.filter, "amm");
        assert_eq!(picker.visible_indices().len(), 1);
        // Esc in Browse (not filter) quits.
        assert_eq!(picker.on_key(PickerKey::Esc), vec![PickerEffect::Quit]);
    }

    #[test]
    fn picker_provider_rows_do_not_show_the_endpoint() {
        // Amendment 2: name, model and auth state
        // are the row; the endpoint URL is gone.
        let picker = three_row_picker();
        let lines = picker.view_lines().join("\n");
        assert!(
            lines.contains("Alpha — model alpha-1 — auth stored"),
            "the row keeps name, model and auth: {lines}"
        );
        assert!(
            !lines.contains("http") && !lines.contains("example"),
            "no endpoint text anywhere on the provider page: {lines}"
        );
    }

    #[test]
    fn picker_filter_matching_is_case_insensitive_over_name_and_model() {
        // Re-based under amendment 2 (was
        // `..._over_name_endpoint_and_model`): the
        // endpoint left the provider row, so it
        // left the filter too — nothing matches on
        // invisible text.
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Char('/'));
        for c in "BETA-1".chars() {
            picker.on_key(PickerKey::Char(c));
        }
        assert_eq!(
            picker.highlighted().map(|r| r.name.as_str()),
            Some("Beta"),
            "the model string matched, case-insensitively"
        );
        // Esc leaves filter mode keeping the
        // filter (it does NOT quit from here).
        assert!(picker.on_key(PickerKey::Esc).is_empty());
        assert_eq!(picker.mode, PickerMode::Browse);
        assert_eq!(picker.filter, "BETA-1");
        // Endpoint text matches NOTHING now: every
        // staged row's endpoint contained
        // "example" (http://<name>.example/v1), and
        // no name or model does.
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Char('/'));
        for c in "EXAMPLE".chars() {
            picker.on_key(PickerKey::Char(c));
        }
        assert_eq!(
            picker.visible_indices().len(),
            0,
            "endpoint text is not filter input"
        );
        assert!(picker.highlighted().is_none());
    }

    #[test]
    fn picker_remove_asks_for_confirmation_before_any_removal_effect() {
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Down);
        let effects = picker.on_key(PickerKey::Char('d'));
        assert!(effects.is_empty(), "d alone removes nothing: {effects:?}");
        assert_eq!(
            picker.mode,
            PickerMode::ConfirmRemove("Beta".to_string())
        );
        // n backs out, still no effect.
        assert!(picker.on_key(PickerKey::Char('n')).is_empty());
        assert_eq!(picker.mode, PickerMode::Browse);
        // d then y is the only path to the effect.
        picker.on_key(PickerKey::Char('d'));
        assert_eq!(
            picker.on_key(PickerKey::Char('y')),
            vec![PickerEffect::RemoveProvider("Beta".to_string())]
        );
        assert_eq!(picker.mode, PickerMode::Browse);
    }

    #[test]
    fn picker_enter_discovers_and_a_pick_selects_provider_and_model() {
        let mut picker = three_row_picker();
        assert_eq!(
            picker.on_key(PickerKey::Enter),
            vec![PickerEffect::Discover("Alpha".to_string())]
        );
        let effects = picker.on_models(
            "Alpha",
            Ok(vec![bare_model("alpha-1"), bare_model("alpha-2")]),
        );
        assert!(effects.is_empty());
        assert_eq!(
            picker.mode,
            PickerMode::PickModel {
                name: "Alpha".to_string(),
                models: vec![bare_model("alpha-1"), bare_model("alpha-2")],
                selected: 0,
                filter: String::new(),
            }
        );
        picker.on_key(PickerKey::Down);
        assert_eq!(
            picker.on_key(PickerKey::Enter),
            vec![PickerEffect::SelectProvider {
                name: "Alpha".to_string(),
                model: "alpha-2".to_string(),
            }]
        );
        assert_eq!(picker.mode, PickerMode::Browse);
    }

    #[test]
    fn picker_model_list_has_no_manual_row_and_esc_backs_out() {
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Enter);
        picker.on_models(
            "Alpha",
            Ok(vec![bare_model("alpha-1"), bare_model("alpha-2")]),
        );
        // No manual-entry row exists on the page:
        // the rendered lines name no such option,
        // and Down clamps on the LAST MODEL — one
        // more Down goes nowhere, and Enter there
        // picks that model (before this change it
        // landed on the manual row instead).
        let lines = picker.view_lines().join("\n");
        assert!(
            !lines.contains("type a model name"),
            "the manual row is gone from the model page: {lines}"
        );
        picker.on_key(PickerKey::Down);
        picker.on_key(PickerKey::Down);
        picker.on_key(PickerKey::Down);
        assert_eq!(
            picker.on_key(PickerKey::Enter),
            vec![PickerEffect::SelectProvider {
                name: "Alpha".to_string(),
                model: "alpha-2".to_string(),
            }]
        );
        // Esc from a fresh model list (filter
        // empty) changes nothing and returns to
        // Browse.
        picker.on_key(PickerKey::Enter);
        picker.on_models("Alpha", Ok(vec![bare_model("alpha-1")]));
        assert!(picker.on_key(PickerKey::Esc).is_empty());
        assert_eq!(picker.mode, PickerMode::Browse);
    }

    // ---- A8e follow-up 2: the model page's
    // type-to-filter ------------------------------
    //
    // Letters type directly on the model page
    // (no `/` mode); the highlight is an index
    // into the visible list and CLAMPS into its
    // range when the filter narrows past it.

    fn picker_on_alpha_models(models: Vec<&str>) -> ModelPicker {
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Enter);
        picker.on_models("Alpha", Ok(models.into_iter().map(bare_model).collect()));
        picker
    }

    fn picker_type(picker: &mut ModelPicker, text: &str) {
        for c in text.chars() {
            picker.on_key(PickerKey::Char(c));
        }
    }

    #[test]
    fn picker_model_page_typing_narrows_and_backspace_widens() {
        let mut picker = picker_on_alpha_models(vec![
            "gpt-oss-20b",
            "gpt-oss-120b",
            "llama-3.3-70b",
            "mixtral-8x7b",
        ]);
        // Case-insensitive substring over the ids.
        picker_type(&mut picker, "GPT-OSS-1");
        match &picker.mode {
            PickerMode::PickModel {
                models,
                selected,
                filter,
                ..
            } => {
                assert_eq!(filter, "GPT-OSS-1");
                assert_eq!(
                    visible_model_indices(models, filter),
                    vec![1],
                    "only gpt-oss-120b survives the filter"
                );
                assert_eq!(*selected, 0);
            }
            other => panic!("still on the model page: {other:?}"),
        }
        // The filter is rendered, with the count.
        let lines = picker.view_lines().join("\n");
        assert!(
            lines.contains("filter: GPT-OSS-1 (1 of 4)"),
            "the filter shows on the page: {lines}"
        );
        // Backspace widens the list again.
        picker.on_key(PickerKey::Backspace);
        picker.on_key(PickerKey::Backspace);
        match &picker.mode {
            PickerMode::PickModel {
                models, filter, ..
            } => {
                assert_eq!(filter, "GPT-OSS");
                assert_eq!(visible_model_indices(models, filter).len(), 2);
            }
            other => panic!("still on the model page: {other:?}"),
        }
    }

    #[test]
    fn picker_model_page_highlight_clamps_when_the_filter_narrows_past_it() {
        let mut picker = picker_on_alpha_models(vec![
            "alpha-1", "alpha-2", "beta-1", "beta-2", "beta-3",
        ]);
        // Highlight the last of five…
        for _ in 0..4 {
            picker.on_key(PickerKey::Down);
        }
        // …then narrow to the two alpha models:
        // the highlight clamps to the last
        // VISIBLE row instead of pointing past
        // the narrowed list.
        picker_type(&mut picker, "alpha");
        match &picker.mode {
            PickerMode::PickModel { selected, .. } => {
                assert_eq!(*selected, 1, "clamped into the narrowed range");
            }
            other => panic!("still on the model page: {other:?}"),
        }
        // Enter picks the narrowed highlight.
        assert_eq!(
            picker.on_key(PickerKey::Enter),
            vec![PickerEffect::SelectProvider {
                name: "Alpha".to_string(),
                model: "alpha-2".to_string(),
            }]
        );
    }

    #[test]
    fn picker_model_page_esc_clears_the_filter_before_backing_out() {
        let mut picker =
            picker_on_alpha_models(vec!["alpha-1", "alpha-2", "beta-1"]);
        picker_type(&mut picker, "beta");
        // First Esc: the filter clears, the page
        // stays open on the full list.
        assert!(picker.on_key(PickerKey::Esc).is_empty());
        match &picker.mode {
            PickerMode::PickModel {
                models,
                selected,
                filter,
                ..
            } => {
                assert_eq!(filter, "");
                assert_eq!(visible_model_indices(models, filter).len(), 3);
                assert_eq!(*selected, 0);
            }
            other => panic!("the first Esc stays on the model page: {other:?}"),
        }
        // Second Esc (filter now empty) backs
        // out to the provider list.
        assert!(picker.on_key(PickerKey::Esc).is_empty());
        assert_eq!(picker.mode, PickerMode::Browse);
    }

    #[test]
    fn picker_model_page_enter_on_an_empty_filter_match_picks_nothing() {
        let mut picker = picker_on_alpha_models(vec!["alpha-1", "alpha-2"]);
        picker_type(&mut picker, "zzz");
        assert!(
            picker.on_key(PickerKey::Enter).is_empty(),
            "no visible row, no pick"
        );
        match &picker.mode {
            PickerMode::PickModel { .. } => {}
            other => panic!("still on the model page: {other:?}"),
        }
        let lines = picker.view_lines().join("\n");
        assert!(
            lines.contains("no models match the filter"),
            "the empty match is rendered: {lines}"
        );
    }

    // ---- A8e follow-up 3: reported capabilities
    // on the model page ---------------------------
    //
    // The annotation is gev-ai's shared format —
    // the same string the editor's dropdown
    // renders. Display only: the filter keeps
    // matching ids, never annotation text.

    #[test]
    fn picker_model_page_renders_reported_capabilities_and_bare_rows_unchanged() {
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Enter);
        let mut full = bare_model("alpha-vision");
        full.context_length = Some(128_000);
        full.vision = Some(true);
        full.tools = Some(true);
        picker.on_models("Alpha", Ok(vec![full, bare_model("alpha-plain")]));
        let lines = picker.view_lines();
        assert!(
            lines
                .iter()
                .any(|l| l == "> alpha-vision · 128k ctx · vision · tools"),
            "the reported capabilities ride the row: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l == "  alpha-plain"),
            "a model with nothing reported renders exactly as before: {lines:?}"
        );
    }

    #[test]
    fn picker_model_filter_matches_ids_not_capability_text() {
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Enter);
        let mut capable = bare_model("alpha-1");
        capable.vision = Some(true);
        capable.tools = Some(true);
        picker.on_models("Alpha", Ok(vec![capable]));
        // "vision" is in the row's annotation but
        // not in its id: the filter must NOT match.
        picker_type(&mut picker, "vision");
        let lines = picker.view_lines().join("\n");
        assert!(
            lines.contains("no models match the filter"),
            "annotation text is not filter input: {lines}"
        );
    }

    #[test]
    fn picker_discovery_failure_reports_and_changes_nothing() {
        let mut picker = three_row_picker();
        picker.on_key(PickerKey::Enter);
        let effects = picker.on_models("Alpha", Err("connection refused".to_string()));
        assert!(effects.is_empty(), "a failure produces no effect: {effects:?}");
        assert_eq!(picker.mode, PickerMode::Browse);
        let message = picker.message.clone().unwrap_or_default();
        assert!(
            message.contains("discovery for Alpha failed") && message.contains("nothing was changed"),
            "the failure is reported distinctly: {message}"
        );
        // An empty discovery now reports exactly
        // like a failure (A8e follow-up 2): the
        // picker has no manual-entry fallback, so
        // nothing is effected and nothing changes.
        picker.on_key(PickerKey::Enter);
        assert!(picker.on_models("Alpha", Ok(Vec::new())).is_empty());
        assert_eq!(picker.mode, PickerMode::Browse);
        let message = picker.message.clone().unwrap_or_default();
        assert!(
            message.contains("discovery returned no models for Alpha")
                && message.contains("nothing was changed"),
            "the empty result is reported like the failure: {message}"
        );
    }

    #[test]
    fn picker_action_keys_emit_their_effects_and_quit_keys_quit() {
        let mut picker = three_row_picker();
        assert_eq!(
            picker.on_key(PickerKey::Char('r')),
            vec![PickerEffect::ReplaceKey("Alpha".to_string())]
        );
        assert_eq!(
            picker.on_key(PickerKey::Char('a')),
            vec![PickerEffect::AddProvider]
        );
        assert_eq!(picker.on_key(PickerKey::Char('q')), vec![PickerEffect::Quit]);
        assert_eq!(picker.on_key(PickerKey::CtrlC), vec![PickerEffect::Quit]);
    }

    // ---- A8e follow-up: the add flow's shape -----
    //
    // The recorded prompt sequence is the pin: a
    // key prompt is present, NO auth-type question
    // exists anywhere in it (Jojo's amendment —
    // the CLI never asks auth type), and the key
    // precedes the model pick.

    #[test]
    fn a8e_followup_add_asks_for_a_key_and_never_for_an_auth_type() {
        let stub = start_flow_stub(true);
        let home = FlowHome::new("model-add-order");
        let mut prompt = ScriptedPrompt::new()
            .with_line("Stub Added")
            .with_line(&stub.base_url)
            .with_secret(FLOW_SECRET)
            .with_confirm(true)
            .with_line("1");
        let code = model_run(&mut prompt, &home, &["add"]);
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        let calls = &prompt.calls;
        let secret_at = calls
            .iter()
            .position(|c| c.starts_with("secret"))
            .expect("the key was prompted");
        assert!(
            calls.iter().all(|c| !c.contains("Auth —")),
            "no auth-type question is asked anywhere in the flow: {calls:?}"
        );
        assert!(
            calls
                .iter()
                .all(|c| !c.contains("Environment variable name")),
            "no env question either — Stored is the only CLI add: {calls:?}"
        );
        let pick_at = calls
            .iter()
            .position(|c| c.starts_with("line:pick a model"))
            .expect("the discovery pick ran");
        assert!(secret_at < pick_at, "the key precedes the model pick: {calls:?}");
        // And the provider the flow created is
        // Stored, with a generated credential id.
        let providers = AiProviders::load_from(&home.ai());
        let added = providers
            .list
            .iter()
            .find(|p| p.name == "Stub Added")
            .expect("the provider was added");
        assert_eq!(added.auth, gev_ai::client::AuthMethod::Stored);
        assert!(!added.credential.is_empty());
        assert_eq!(stub.dropped(), 0);
    }

    #[test]
    fn a8e_followup_first_run_never_asks_an_auth_type_either() {
        // The A8b first-run custom flow shares the
        // CLI's rule (it never had an auth-type
        // question — the custom provider was
        // always Stored): the recorded sequence
        // pins that the amendment's removal leaves
        // first-run aligned, Stored-only.
        let stub = start_flow_stub(true);
        let home = FlowHome::new("firstrun-noauth");
        let mut prompt = ScriptedPrompt::new()
            .with_line("custom")
            .with_line("Stub Custom")
            .with_line(&stub.base_url)
            .with_file_store_on_key_entry(home.ai())
            .with_secret(FLOW_SECRET)
            .with_confirm(true)
            .with_line("2");
        let (code, answer) = flow_ask(&mut prompt, &home, "What does the stub do?");
        assert_eq!(code, 0, "notes: {}", prompt.notes_text());
        assert_eq!(answer.as_deref(), Some(FLOW_REPLY));
        assert!(
            prompt.calls.iter().any(|c| c.starts_with("secret")),
            "the key was prompted: {:?}",
            prompt.calls
        );
        assert!(
            prompt.calls.iter().all(|c| !c.contains("Auth —")),
            "no auth-type question in first-run either: {:?}",
            prompt.calls
        );
        let providers = AiProviders::load_from(&home.ai());
        let added = providers
            .list
            .iter()
            .find(|p| p.name == "Stub Custom")
            .expect("the provider was added");
        assert_eq!(added.auth, gev_ai::client::AuthMethod::Stored);
        assert_eq!(stub.dropped(), 0);
    }

}
