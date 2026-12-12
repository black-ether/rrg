//! Research logging for the AI ask panel
//! (GEV-Phase 1 — Observability): optional, persistent
//! records of AI sessions, for research use.
//!
//! Logging is OFF unless a log directory is configured
//! — `log_dir` in `ai.toml`, or the `GEV_AI_LOG_DIR`
//! environment variable (which wins). With it off,
//! nothing here is constructed and the panel behaves
//! exactly as before. With it on, each gev run gets a
//! session directory `<log_dir>/<YYYYMMDD-HHMMSS>-<id>/`
//! holding `events.jsonl` (one JSON object per event)
//! and `payloads/` (sidecar files: the exact request
//! bodies sent, the assembled responses, the fetched
//! chunks), referenced from the events by relative
//! path. The log is separate from the conversation:
//! the panel's history and transcript never read it.
//!
//! Hygiene: the API key never enters a record. Headers
//! are never recorded; the logger is handed the key
//! value only so it can scrub — every event line and
//! payload is scanned and any occurrence of a known
//! key is replaced with `[redacted]` before writing.
//! The replacement is marked, never silent: an event
//! whose own line was scrubbed carries a `redactions`
//! count, and an event whose payload sidecar was
//! altered carries `redacted: true`.
//!
//! A turn's records can also complete out of order:
//! when a conversation is cleared mid-stream, its
//! `turn_end` is written before the in-flight request
//! (or retrieval) lands. The late record is still
//! written in full, and a `turn_amend` event then
//! corrects the turn's stored totals — and the
//! session's — append-only, in place of nothing.
//!
//! Failure discipline: every write is best-effort. An
//! I/O error is counted (see `session_end`'s
//! `log_errors`) and swallowed; logging can never
//! fail a request, the panel, or the process.

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// -----------------------------------------------------
// Small std-only primitives: SHA-256 (for payload
// fingerprints) and UTC timestamps (no new deps).
// -----------------------------------------------------

/// SHA-256 of `data`, as lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Sha256 {
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }

    fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(data);
        h.finish()
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            let mut b = [0u8; 64];
            b.copy_from_slice(block);
            self.compress(&b);
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bit_len = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0]);
        }
        // The length append must not count toward the
        // message length: feed it through the buffer
        // machinery directly.
        let len_bytes = bit_len.to_be_bytes();
        for b in len_bytes {
            self.buf[self.buf_len] = b;
            self.buf_len += 1;
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            self.state[0],
            self.state[1],
            self.state[2],
            self.state[3],
            self.state[4],
            self.state[5],
            self.state[6],
            self.state[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Days since the Unix epoch → (year, month, day),
/// Howard Hinnant's civil-from-days algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// An RFC 3339 UTC timestamp with milliseconds:
/// `2026-12-05T13:45:06.123Z`.
pub fn rfc3339_utc(t: SystemTime) -> String {
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let secs = dur.as_secs();
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let tod = secs % 86_400;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        tod / 3600,
        (tod / 60) % 60,
        tod % 60,
        dur.subsec_millis()
    )
}

/// The session-directory stamp: `20261205-134506` (UTC).
fn dir_stamp(t: SystemTime) -> String {
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let secs = dur.as_secs();
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let tod = secs % 86_400;
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        tod / 3600,
        (tod / 60) % 60,
        tod % 60
    )
}

static SESSION_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A session id from std only: the current time, the
/// process id, and an atomic counter, mixed and
/// hex-encoded. Unique per logger in practice; it is
/// an identifier, not a security token.
pub fn new_session_id() -> String {
    let n = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mixed = nanos
        ^ (std::process::id() as u64).rotate_left(23)
        ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!("{mixed:016x}")
}

// -----------------------------------------------------
// Usage aggregation: the components the turn/session
// totals sum, pulled from a provider usage object
// wherever that provider puts them.
// -----------------------------------------------------

#[derive(Debug, Default, Clone)]
struct UsageSums {
    input: Option<u64>,
    output: Option<u64>,
    cache_read: Option<u64>,
    cache_write: Option<u64>,
    reasoning: Option<u64>,
    cost: Option<f64>,
}

fn u64_at(u: &serde_json::Value, paths: &[&str]) -> Option<u64> {
    paths.iter().find_map(|p| u.pointer(p).and_then(|v| v.as_u64()))
}

impl UsageSums {
    fn add(&mut self, u: &serde_json::Value) {
        fn acc(slot: &mut Option<u64>, v: Option<u64>) {
            if let Some(v) = v {
                *slot = Some(slot.unwrap_or(0) + v);
            }
        }
        acc(&mut self.input, u64_at(u, &["/prompt_tokens", "/input_tokens"]));
        acc(
            &mut self.output,
            u64_at(u, &["/completion_tokens", "/output_tokens"]),
        );
        acc(
            &mut self.cache_read,
            u64_at(
                u,
                &[
                    "/prompt_tokens_details/cached_tokens",
                    "/cache_read_input_tokens",
                    "/cached_tokens",
                ],
            ),
        );
        acc(
            &mut self.cache_write,
            u64_at(
                u,
                &[
                    "/cache_creation_input_tokens",
                    "/prompt_tokens_details/cache_creation_tokens",
                    "/cache_write_tokens",
                ],
            ),
        );
        acc(
            &mut self.reasoning,
            u64_at(
                u,
                &["/completion_tokens_details/reasoning_tokens", "/reasoning_tokens"],
            ),
        );
        if let Some(c) = u.get("cost").and_then(|c| c.as_f64()) {
            self.cost = Some(self.cost.unwrap_or(0.0) + c);
        }
    }

    fn absorb(&mut self, other: &UsageSums) {
        fn acc(slot: &mut Option<u64>, v: Option<u64>) {
            if let Some(v) = v {
                *slot = Some(slot.unwrap_or(0) + v);
            }
        }
        acc(&mut self.input, other.input);
        acc(&mut self.output, other.output);
        acc(&mut self.cache_read, other.cache_read);
        acc(&mut self.cache_write, other.cache_write);
        acc(&mut self.reasoning, other.reasoning);
        if let Some(c) = other.cost {
            self.cost = Some(self.cost.unwrap_or(0.0) + c);
        }
    }

    /// The sums as a JSON object; a component appears
    /// only when at least one usage object reported it.
    fn to_json(&self) -> serde_json::Value {
        let mut o = serde_json::Map::new();
        if let Some(v) = self.input {
            o.insert("input_tokens".into(), v.into());
        }
        if let Some(v) = self.output {
            o.insert("output_tokens".into(), v.into());
        }
        if let Some(v) = self.cache_read {
            o.insert("cache_read_tokens".into(), v.into());
        }
        if let Some(v) = self.cache_write {
            o.insert("cache_write_tokens".into(), v.into());
        }
        if let Some(v) = self.reasoning {
            o.insert("reasoning_tokens".into(), v.into());
        }
        if let Some(v) = self.cost {
            o.insert("cost".into(), serde_json::json!(v));
        }
        serde_json::Value::Object(o)
    }
}

#[derive(Default, Clone)]
struct TurnAgg {
    started: Option<Instant>,
    requests: u64,
    need_rounds: u64,
    fetched_lines: u64,
    fetched_bytes: u64,
    usage: UsageSums,
}

/// The outcome of a payload write: whether the
/// sidecar landed, and whether scrubbing changed its
/// bytes (so the event referencing it can carry
/// `redacted: true`).
struct PayloadWrite {
    written: bool,
    redacted: bool,
}

struct Inner {
    file: Option<std::fs::File>,
    secrets: Vec<String>,
    errors: u64,
    turns: HashMap<u64, TurnAgg>,
    /// A turn's aggregates after its `turn_end`, kept
    /// so a request or retrieval that lands late (its
    /// conversation was cleared mid-stream) can still
    /// correct them — via a `turn_amend` event — and
    /// the session totals.
    finalized: HashMap<u64, TurnAgg>,
    ended_requests: HashSet<(u64, u64)>,
    session_turns: u64,
    session_requests: u64,
    session_need_rounds: u64,
    session_usage: UsageSums,
    session_end_written: bool,
}

/// The ask target as `turn_start` records it.
#[derive(Debug, Clone)]
pub struct TargetInfo {
    /// `section`, `selection`, `gap`, or `document`
    /// (a `view`-policy ask with no target: no ranges,
    /// no breadcrumb).
    pub kind: &'static str,
    /// The target's merged 1-based inclusive ranges.
    pub ranges: Vec<(usize, usize)>,
    /// The full breadcrumb (`file › parent › section`).
    pub breadcrumb: String,
}

/// A completed request's assembled response, as the
/// response sidecar records it.
#[derive(Debug, Clone)]
pub struct ResponseData {
    /// The full answer text (for a non-2xx response,
    /// the provider's error body).
    pub content: String,
    /// The full reasoning text, when the provider
    /// streamed any.
    pub reasoning: String,
    /// The raw `NEED:` line, when the reply was one.
    pub need_line: Option<String>,
    /// The stream ended early (cancelled, or an error
    /// mid-stream): the text is what arrived.
    pub partial: bool,
}

/// Everything `request_end` records about one API
/// request. Written exactly once per request: the
/// first caller (the client worker, or the panel
/// claiming a cancellation) wins.
#[derive(Debug)]
pub struct RequestEnd {
    pub turn_id: u64,
    pub request_id: u64,
    /// `completed`, `error`, or `cancelled`.
    pub outcome: &'static str,
    /// The HTTP status, when a response arrived.
    pub status: Option<u16>,
    /// Send → stream end (or error), milliseconds.
    pub duration_ms: u64,
    /// Send → first streamed delta carrying reasoning
    /// or content, when one arrived.
    pub time_to_first_token_ms: Option<u64>,
    /// The provider's usage object, verbatim.
    pub usage: Option<serde_json::Value>,
    /// The user-facing error text, when failed.
    pub error: Option<String>,
    /// The assembled response (stored as a sidecar).
    pub response: Option<ResponseData>,
}

/// The handle the client worker carries: where to
/// record this request's end.
#[derive(Clone)]
pub struct RequestTrace {
    pub logger: Arc<AiLogger>,
    pub turn_id: u64,
    pub request_id: u64,
}

/// One session's logger. All methods are best-effort
/// and never fail the caller; see the module docs.
pub struct AiLogger {
    dir: PathBuf,
    session_id: String,
    inner: Mutex<Inner>,
}

impl AiLogger {
    /// Create the session directory under `base`
    /// (`<base>/<stamp>-<id>/` plus its `payloads/`)
    /// and open its `events.jsonl`. `None` when the
    /// directory or file cannot be created — logging
    /// then simply stays off.
    pub fn create(base: &Path) -> Option<Arc<AiLogger>> {
        Self::create_with_id(base, &new_session_id())
    }

    /// Create the session logger under the session's
    /// own identity (PG3): the directory name and every
    /// event carry `session_id` — the executing
    /// session's id — so the log and the runtime events
    /// name the same session with the same value.
    pub fn create_with_id(base: &Path, session_id: &str) -> Option<Arc<AiLogger>> {
        let session_id = session_id.to_string();
        let dir = base.join(format!("{}-{}", dir_stamp(SystemTime::now()), session_id));
        std::fs::create_dir_all(dir.join("payloads")).ok()?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("events.jsonl"))
            .ok()?;
        Some(Arc::new(AiLogger {
            dir,
            session_id,
            inner: Mutex::new(Inner {
                file: Some(file),
                secrets: Vec::new(),
                errors: 0,
                turns: HashMap::new(),
                finalized: HashMap::new(),
                ended_requests: HashSet::new(),
                session_turns: 0,
                session_requests: 0,
                session_need_rounds: 0,
                session_usage: UsageSums::default(),
                session_end_written: false,
            }),
        }))
    }

    /// The session directory (`<log_dir>/<stamp>-<id>`).
    pub fn session_dir(&self) -> &Path {
        &self.dir
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Hand the logger a credential value to scrub
    /// from everything it records. The value itself is
    /// kept only in memory, only for this.
    pub fn add_secret(&self, secret: Option<&str>) {
        let Some(secret) = secret.filter(|s| !s.is_empty()) else {
            return;
        };
        let mut inner = self.inner.lock().unwrap();
        if !inner.secrets.iter().any(|s| s == secret) {
            inner.secrets.push(secret.to_string());
        }
    }

    /// How many record writes have failed so far.
    pub fn log_errors(&self) -> u64 {
        self.inner.lock().unwrap().errors
    }

    // -- scrubbing ------------------------------------

    /// Scrub `text`, returning the cleaned string and
    /// how many secret occurrences were replaced — the
    /// count is what the `redactions` field on a
    /// written event reports, so a redaction is never
    /// silent.
    fn scrub_str(inner: &Inner, text: &str) -> (String, usize) {
        let mut out = text.to_string();
        let mut count = 0;
        for secret in &inner.secrets {
            let hits = out.matches(secret.as_str()).count();
            if hits > 0 {
                out = out.replace(secret.as_str(), "[redacted]");
                count += hits;
            }
        }
        (out, count)
    }

    /// Scrub `bytes`, returning the cleaned bytes and
    /// how many secret occurrences were replaced.
    fn scrub_bytes(inner: &Inner, bytes: &[u8]) -> (Vec<u8>, usize) {
        let mut out = bytes.to_vec();
        let mut count = 0;
        for secret in &inner.secrets {
            let (next, hits) = replace_all(&out, secret.as_bytes(), b"[redacted]");
            out = next;
            count += hits;
        }
        (out, count)
    }

    // -- writing (callers hold the lock) ---------------

    fn write_event(inner: &mut Inner, session_id: &str, kind: &str, fields: serde_json::Value) {
        let mut obj = serde_json::Map::new();
        obj.insert("ts".into(), rfc3339_utc(SystemTime::now()).into());
        obj.insert("session_id".into(), session_id.into());
        obj.insert("kind".into(), kind.into());
        if let serde_json::Value::Object(map) = fields {
            for (k, v) in map {
                obj.insert(k, v);
            }
        }
        let (line, redactions) =
            Self::scrub_str(inner, &serde_json::Value::Object(obj).to_string());
        // When the scrub changed the line, the event
        // says so: re-serialise the parsed object with
        // the replacement count added. With no
        // redactions the line goes out exactly as
        // scrubbed — byte-identical to before this
        // field existed.
        let line = if redactions > 0 {
            match serde_json::from_str::<serde_json::Value>(&line) {
                Ok(mut v) => {
                    v["redactions"] = redactions.into();
                    v.to_string()
                }
                Err(_) => line,
            }
        } else {
            line
        };
        let Some(file) = inner.file.as_mut() else {
            inner.errors += 1;
            return;
        };
        if writeln!(file, "{line}").and_then(|_| file.flush()).is_err() {
            inner.errors += 1;
        }
    }

    fn write_payload(inner: &mut Inner, dir: &Path, name: &str, bytes: &[u8]) -> PayloadWrite {
        let (scrubbed, redactions) = Self::scrub_bytes(inner, bytes);
        let redacted = redactions > 0;
        match std::fs::write(dir.join("payloads").join(name), &scrubbed) {
            Ok(()) => PayloadWrite {
                written: true,
                redacted,
            },
            Err(_) => {
                inner.errors += 1;
                PayloadWrite {
                    written: false,
                    redacted,
                }
            }
        }
    }

    /// The `turn_amend` fields: a finalized turn's
    /// corrected cumulative totals — the same aggregate
    /// shape `turn_end` carries — plus why the
    /// correction happened.
    fn amend_fields(turn_id: u64, reason: &str, agg: &TurnAgg) -> serde_json::Value {
        serde_json::json!({
            "turn_id": turn_id,
            "reason": reason,
            "requests": agg.requests,
            "need_rounds": agg.need_rounds,
            "usage": agg.usage.to_json(),
            "fetched_lines": agg.fetched_lines,
            "fetched_bytes": agg.fetched_bytes,
        })
    }

    // -- events ----------------------------------------

    /// Record the session's start: the gev version,
    /// the file under view, and the effective AI
    /// configuration (the caller assembles the fields;
    /// the key is never among them).
    pub fn session_start(&self, fields: serde_json::Value) {
        let mut inner = self.inner.lock().unwrap();
        Self::write_event(&mut inner, &self.session_id, "session_start", fields);
    }

    /// Record a user turn's start: the question
    /// verbatim and the target it was asked about.
    pub fn turn_start(&self, turn_id: u64, question: &str, target: &TargetInfo) {
        let mut inner = self.inner.lock().unwrap();
        inner.turns.insert(
            turn_id,
            TurnAgg {
                started: Some(Instant::now()),
                ..TurnAgg::default()
            },
        );
        let ranges: Vec<serde_json::Value> = target
            .ranges
            .iter()
            .map(|(a, b)| serde_json::json!([a, b]))
            .collect();
        Self::write_event(
            &mut inner,
            &self.session_id,
            "turn_start",
            serde_json::json!({
                "turn_id": turn_id,
                "question": question,
                "target": {
                    "kind": target.kind,
                    "ranges": ranges,
                    "breadcrumb": target.breadcrumb,
                },
            }),
        );
    }

    /// Record an API request's start: the complete
    /// outbound body goes to a payload sidecar (the
    /// exact bytes given here — the client sends these
    /// very bytes), fingerprinted in the event.
    pub fn request_start(
        &self,
        turn_id: u64,
        request_id: u64,
        body: &[u8],
        provider: &str,
        model: &str,
        base_url: &str,
    ) {
        let name = format!("t{turn_id}-r{request_id}-request.json");
        let sha = sha256_hex(body);
        let mut inner = self.inner.lock().unwrap();
        let written = Self::write_payload(&mut inner, &self.dir, &name, body);
        let mut fields = serde_json::json!({
            "turn_id": turn_id,
            "request_id": request_id,
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "payload": if written.written { serde_json::json!(format!("payloads/{name}")) } else { serde_json::Value::Null },
            "bytes": body.len(),
            "sha256": sha,
        });
        if written.written && written.redacted {
            fields["redacted"] = true.into();
        }
        Self::write_event(&mut inner, &self.session_id, "request_start", fields);
    }

    /// Record an API request's end (see `RequestEnd`).
    /// Exactly-once per (turn, request): a second call
    /// for the same request is a no-op and returns
    /// false — the client worker and the panel's
    /// cancellation path race to claim it.
    pub fn request_end(&self, end: RequestEnd) -> bool {
        let mut inner = self.inner.lock().unwrap();
        if !inner.ended_requests.insert((end.turn_id, end.request_id)) {
            return false;
        }
        let mut response_ref = serde_json::Value::Null;
        let mut response_redacted = false;
        if let Some(resp) = &end.response {
            let name = format!("t{}-r{}-response.json", end.turn_id, end.request_id);
            let body = serde_json::json!({
                "content": resp.content,
                "reasoning": resp.reasoning,
                "need": resp.need_line,
                "partial": resp.partial,
            })
            .to_string();
            let written = Self::write_payload(&mut inner, &self.dir, &name, body.as_bytes());
            if written.written {
                response_ref = format!("payloads/{name}").into();
                response_redacted = written.redacted;
            }
        }
        let mut amend = None;
        if let Some(agg) = inner.turns.get_mut(&end.turn_id) {
            agg.requests += 1;
            if let Some(u) = &end.usage {
                agg.usage.add(u);
            }
        } else if let Some(agg) = inner.finalized.get_mut(&end.turn_id) {
            // The turn already ended (its conversation
            // was cleared mid-stream): correct the
            // stored totals here, the session's below
            // (once this borrow ends), and append the
            // correction as a `turn_amend` after this
            // event.
            agg.requests += 1;
            if let Some(u) = &end.usage {
                agg.usage.add(u);
            }
            amend = Some(Self::amend_fields(end.turn_id, "late_request_end", agg));
        }
        if amend.is_some() {
            inner.session_requests += 1;
            if let Some(u) = &end.usage {
                inner.session_usage.add(u);
            }
        }
        let mut fields = serde_json::json!({
            "turn_id": end.turn_id,
            "request_id": end.request_id,
            "outcome": end.outcome,
            "status": end.status,
            "duration_ms": end.duration_ms,
            "time_to_first_token_ms": end.time_to_first_token_ms,
            "usage": end.usage.clone().unwrap_or(serde_json::Value::Null),
            "error": end.error,
            "response": response_ref,
        });
        if response_redacted {
            fields["redacted"] = true.into();
        }
        Self::write_event(&mut inner, &self.session_id, "request_end", fields);
        if let Some(fields) = amend {
            Self::write_event(&mut inner, &self.session_id, "turn_amend", fields);
        }
        true
    }

    /// Record one NEED retrieval: the request verbatim
    /// (kind + argument, plus the raw reply line when
    /// known) and the complete result text — exactly
    /// what was appended to the conversation — as a
    /// sidecar.
    #[allow(clippy::too_many_arguments)]
    pub fn retrieval(
        &self,
        turn_id: u64,
        retrieval_id: u64,
        request_id: u64,
        kind: &str,
        argument: &str,
        raw_line: Option<&str>,
        result_text: &str,
        lines: usize,
        duration_ms: u64,
    ) {
        let name = format!("t{turn_id}-ret{retrieval_id}-result.txt");
        let mut inner = self.inner.lock().unwrap();
        let written = Self::write_payload(&mut inner, &self.dir, &name, result_text.as_bytes());
        let mut amend = None;
        if let Some(agg) = inner.turns.get_mut(&turn_id) {
            agg.need_rounds += 1;
            agg.fetched_lines += lines as u64;
            agg.fetched_bytes += result_text.len() as u64;
        } else if let Some(agg) = inner.finalized.get_mut(&turn_id) {
            // Late, like a late `request_end`: correct
            // the stored totals here, the session's
            // below, and append a `turn_amend`.
            agg.need_rounds += 1;
            agg.fetched_lines += lines as u64;
            agg.fetched_bytes += result_text.len() as u64;
            amend = Some(Self::amend_fields(turn_id, "late_retrieval", agg));
        }
        if amend.is_some() {
            inner.session_need_rounds += 1;
        }
        let mut fields = serde_json::json!({
            "turn_id": turn_id,
            "retrieval_id": retrieval_id,
            "request_id": request_id,
            "need": {
                "kind": kind,
                "argument": argument,
                "raw": raw_line,
            },
            "payload": if written.written { serde_json::json!(format!("payloads/{name}")) } else { serde_json::Value::Null },
            "lines": lines,
            "bytes": result_text.len(),
            "duration_ms": duration_ms,
        });
        if written.written && written.redacted {
            fields["redacted"] = true.into();
        }
        Self::write_event(&mut inner, &self.session_id, "retrieval", fields);
        if let Some(fields) = amend {
            Self::write_event(&mut inner, &self.session_id, "turn_amend", fields);
        }
    }

    /// Record a user turn's end: the outcome and the
    /// turn's aggregates, summed from the request and
    /// retrieval records this logger has seen.
    pub fn turn_end(&self, turn_id: u64, outcome: &str) {
        let mut inner = self.inner.lock().unwrap();
        let agg = inner.turns.remove(&turn_id).unwrap_or_default();
        let duration_ms = agg
            .started
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0);
        inner.session_turns += 1;
        inner.session_requests += agg.requests;
        inner.session_need_rounds += agg.need_rounds;
        let usage = agg.usage.clone();
        inner.session_usage.absorb(&usage);
        // Keep the finalized totals: a request or
        // retrieval that lands after this point (its
        // conversation was cleared mid-stream) corrects
        // them — and the session's — through a
        // `turn_amend` event, never by rewriting this
        // one.
        inner.finalized.insert(turn_id, agg.clone());
        Self::write_event(
            &mut inner,
            &self.session_id,
            "turn_end",
            serde_json::json!({
                "turn_id": turn_id,
                "outcome": outcome,
                "requests": agg.requests,
                "need_rounds": agg.need_rounds,
                "usage": usage.to_json(),
                "duration_ms": duration_ms,
                "fetched_lines": agg.fetched_lines,
                "fetched_bytes": agg.fetched_bytes,
            }),
        );
    }

    /// Record the session's end (turn count and
    /// totals). Best-effort and once-only: also called
    /// from `Drop`, so an explicit call is optional.
    pub fn session_end(&self) {
        let mut inner = self.inner.lock().unwrap();
        if inner.session_end_written {
            return;
        }
        inner.session_end_written = true;
        let fields = serde_json::json!({
            "turns": inner.session_turns,
            "requests": inner.session_requests,
            "need_rounds": inner.session_need_rounds,
            "usage": inner.session_usage.to_json(),
            "log_errors": inner.errors,
        });
        Self::write_event(&mut inner, &self.session_id, "session_end", fields);
    }
}

impl Drop for AiLogger {
    fn drop(&mut self) {
        self.session_end();
    }
}

/// Replace every occurrence of `needle` in `hay` with
/// `repl` (byte-level; the payloads are text, but this
/// never has to care), returning the result and the
/// replacement count.
fn replace_all(hay: &[u8], needle: &[u8], repl: &[u8]) -> (Vec<u8>, usize) {
    if needle.is_empty() || hay.len() < needle.len() {
        return (hay.to_vec(), 0);
    }
    let mut out = Vec::with_capacity(hay.len());
    let mut count = 0;
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            out.extend_from_slice(repl);
            i += needle.len();
            count += 1;
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    out.extend_from_slice(&hay[i..]);
    (out, count)
}

/// The request parameters both hosts record on
/// `session_start`: the asks the request builder
/// actually sends. No top-level `usage` ask exists in
/// any request since the GROQ-USAGE-FIX gate retired,
/// so the record names only the standard asks.
pub fn standard_request_params() -> serde_json::Value {
    serde_json::json!({
        "stream": true,
        "stream_options": { "include_usage": true },
    })
}

/// Assemble the `session_start` record both hosts
/// write: the shared fields, in the hosts' shared
/// shape, with the host's own fields (`host` for the
/// CLI, `file` for the editor) merged in from `extra`.
/// The key itself is never a field; `key_present`
/// records only that one was resolved.
pub fn session_start_record(
    cfg: &crate::client::AiConfig,
    gev_version: &str,
    key_present: bool,
    log_dir: &str,
    extra: serde_json::Value,
) -> serde_json::Value {
    let mut fields = serde_json::json!({
        "gev_version": gev_version,
        "provider": cfg.provider_name,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "api_key_env": cfg.api_key_env,
        "auth": cfg.auth.as_str(),
        "key_present": key_present,
        "system_prompt_extra": cfg.system_prompt_extra,
        "system_prompt_extra_chars": cfg.system_prompt_extra.chars().count(),
        "context_policy": cfg.context_policy.as_str(),
        "request_params": standard_request_params(),
        "soft_cap_tokens": crate::session::SOFT_CAP_TOKENS,
        "max_fetch_rounds": crate::session::MAX_FETCH_ROUNDS,
        "log_dir": log_dir,
    });
    if let (Some(base), Some(extra)) = (fields.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            base.insert(key.clone(), value.clone());
        }
    }
    fields
}

/// The logger bootstrap both hosts run, in one place:
/// create the logger under `base`, then — only once
/// creation has succeeded — invoke `produce` to
/// resolve the secrets to scrub and the
/// `session_start` record, register the secrets, and
/// record the start. `None` when the logger cannot
/// be created — logging then stays off, as before,
/// and `produce` is never invoked: credential
/// resolution (which can read the credential store,
/// and on the keyring backend prompt) must not happen
/// for a logger that will never exist (E1). Hosts
/// keep their own directory resolution and their own
/// wording for that failure.
pub fn bootstrap_logger(
    base: &Path,
    session_id: &str,
    produce: impl FnOnce() -> (Vec<Option<String>>, serde_json::Value),
) -> Option<Arc<AiLogger>> {
    let logger = AiLogger::create_with_id(base, session_id)?;
    let (secrets, session_start) = produce();
    for secret in &secrets {
        logger.add_secret(secret.as_deref());
    }
    logger.session_start(session_start);
    Some(logger)
}

/// Resolve the configured log directory: the
/// `GEV_AI_LOG_DIR` environment variable (when set and
/// non-empty) beats the `ai.toml` `log_dir`. `None`
/// (the default) means logging is off.
pub fn resolve_log_dir(config_log_dir: Option<&str>) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("GEV_AI_LOG_DIR") {
        let v = v.trim();
        if !v.is_empty() {
            return Some(PathBuf::from(v));
        }
    }
    config_log_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_start_record_carries_the_shared_fields_and_merges_host_fields() {
        let cfg = crate::client::AiConfig {
            provider_name: "prov".to_string(),
            model: "m1".to_string(),
            system_prompt_extra: "extra".to_string(),
            ..Default::default()
        };
        let record = session_start_record(
            &cfg,
            "9.9",
            true,
            "/tmp/logs",
            serde_json::json!({"host": "gev-cli"}),
        );
        assert_eq!(record["gev_version"], "9.9");
        assert_eq!(record["provider"], "prov");
        assert_eq!(record["model"], "m1");
        assert_eq!(record["key_present"], true);
        assert_eq!(record["system_prompt_extra_chars"], 5);
        assert_eq!(record["log_dir"], "/tmp/logs");
        assert_eq!(record["host"], "gev-cli");
        assert_eq!(
            record["request_params"],
            serde_json::json!({"stream": true, "stream_options": {"include_usage": true}})
        );
        // The editor's extra field merges the same way.
        let record = session_start_record(
            &cfg,
            "9.9",
            false,
            "/tmp/logs",
            serde_json::json!({"file": {"path": "a.rs", "language": "Rust"}}),
        );
        assert_eq!(record["file"]["path"], "a.rs");
        assert_eq!(record["key_present"], false);
    }

    #[test]
    fn bootstrap_logger_writes_session_start_and_scrubs_secrets() {
        let base = std::env::temp_dir().join(format!(
            "gev-bootstrap-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let logger = bootstrap_logger(&base, "bootstrap-test-session", || {
            let record = session_start_record(
                &crate::client::AiConfig::default(),
                "9.9",
                true,
                "label",
                serde_json::json!({"note": "the key is sk-test-secret"}),
            );
            (vec![Some("sk-test-secret".to_string()), None], record)
        })
        .expect("logger is created under a writable temp dir");
        let events = std::fs::read_to_string(logger.session_dir().join("events.jsonl"))
            .expect("events.jsonl exists after session_start");
        assert!(events.contains("\"session_start\""), "got: {events}");
        assert!(
            events.contains("\"bootstrap-test-session\""),
            "the log carries the session's own identity: {events}"
        );
        assert!(
            logger
                .session_dir()
                .to_string_lossy()
                .ends_with("bootstrap-test-session"),
            "the session directory is named with the session identity"
        );
        assert!(!events.contains("sk-test-secret"), "secret leaked: {events}");
        assert!(events.contains("[redacted]"), "redaction marked: {events}");
        drop(logger);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn bootstrap_logger_never_invokes_produce_when_creation_fails() {
        // An uncreatable base: a regular file standing
        // where a parent directory would have to be.
        let file = std::env::temp_dir().join(format!(
            "gev-bootstrap-blocker-{}",
            std::process::id()
        ));
        std::fs::write(&file, b"not a directory").expect("blocker file written");
        let base = file.join("logs");
        let invoked = std::cell::Cell::new(false);
        let logger = bootstrap_logger(&base, "bootstrap-test-session", || {
            invoked.set(true);
            (Vec::new(), serde_json::json!({}))
        });
        assert!(logger.is_none(), "creation under a file must fail");
        assert!(
            !invoked.get(),
            "produce must not run when creation fails (E1: no credential resolution)"
        );
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // A multi-block message (56 bytes: padding
        // spills into a second block).
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // A long input, hashed incrementally the way
        // the one-shot path chunks it.
        let big = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&big),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn rfc3339_known_instants() {
        assert_eq!(
            rfc3339_utc(UNIX_EPOCH),
            "1970-01-01T00:00:00.000Z"
        );
        assert_eq!(
            rfc3339_utc(UNIX_EPOCH + Duration::from_millis(1_700_000_000_123)),
            "2023-11-14T22:13:20.123Z"
        );
        // A leap day.
        assert_eq!(
            rfc3339_utc(UNIX_EPOCH + Duration::from_secs(1_709_164_800)),
            "2024-02-29T00:00:00.000Z"
        );
    }

    #[test]
    fn resolve_log_dir_env_beats_config() {
        // No env manipulation here (process-global and
        // racy across tests): the config path is the
        // fallback whenever the env var is unset/empty,
        // which is the test environment's state unless
        // a caller set it. Only the pure cases are
        // pinned.
        assert_eq!(resolve_log_dir(None), None);
        assert_eq!(resolve_log_dir(Some("  ")), None);
        if std::env::var_os("GEV_AI_LOG_DIR").is_none() {
            assert_eq!(
                resolve_log_dir(Some("rel/dir")),
                Some(PathBuf::from("rel/dir"))
            );
        }
    }

    fn temp_logger(secret: Option<&str>) -> (Arc<AiLogger>, PathBuf) {
        let base = std::env::temp_dir().join(format!(
            "gev-ailog-test-{}-{}",
            std::process::id(),
            new_session_id()
        ));
        let logger = AiLogger::create(&base).expect("logger created");
        if let Some(s) = secret {
            logger.add_secret(Some(s));
        }
        let dir = logger.session_dir().to_path_buf();
        (logger, dir)
    }

    fn read_events(dir: &Path) -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        text.lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn events_and_payloads_are_written_and_scrubbed() {
        let secret = "sk-test-1234567890";
        let (logger, dir) = temp_logger(Some(secret));
        logger.session_start(serde_json::json!({"provider": "stub"}));
        let target = TargetInfo {
            kind: "section",
            ranges: vec![(1, 3)],
            breadcrumb: "x.rs › fn a".into(),
        };
        // The secret appears in the question and the
        // request body: it must reach neither file.
        logger.turn_start(1, &format!("what about {secret}?"), &target);
        let body = format!(r#"{{"model":"m","note":"{secret}"}}"#);
        logger.request_start(1, 1, body.as_bytes(), "stub", "m", "http://x/v1");
        let claimed = logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "completed",
            status: Some(200),
            duration_ms: 42,
            time_to_first_token_ms: Some(7),
            usage: Some(serde_json::json!({
                "prompt_tokens": 10, "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 6},
                "completion_tokens_details": {"reasoning_tokens": 2}
            })),
            error: None,
            response: Some(ResponseData {
                content: "the answer".into(),
                reasoning: "thought".into(),
                need_line: None,
                partial: false,
            }),
        });
        assert!(claimed, "the first claim wins");
        // A second claim for the same request is a
        // no-op (the cancel race's other side).
        let again = logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "cancelled",
            status: None,
            duration_ms: 1,
            time_to_first_token_ms: None,
            usage: None,
            error: None,
            response: None,
        });
        assert!(!again, "exactly one request_end per request");
        logger.turn_end(1, "answered");
        logger.session_end();

        let events = read_events(&dir);
        let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            ["session_start", "turn_start", "request_start", "request_end", "turn_end", "session_end"]
        );
        let end = &events[3];
        assert_eq!(end["outcome"], "completed");
        assert_eq!(end["usage"]["prompt_tokens_details"]["cached_tokens"], 6);
        assert_eq!(end["response"], "payloads/t1-r1-response.json");
        let turn = &events[4];
        assert_eq!(turn["requests"], 1);
        assert_eq!(turn["usage"]["input_tokens"], 10);
        assert_eq!(turn["usage"]["cache_read_tokens"], 6);
        assert_eq!(turn["usage"]["reasoning_tokens"], 2);
        // The sidecars: request bytes (scrubbed) and
        // the assembled response.
        let sidecar = std::fs::read_to_string(dir.join("payloads/t1-r1-request.json")).unwrap();
        assert!(sidecar.contains("[redacted]"), "body scrubbed: {sidecar}");
        let resp: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("payloads/t1-r1-response.json")).unwrap())
                .unwrap();
        assert_eq!(resp["content"], "the answer");
        assert_eq!(resp["partial"], false);
        // The secret is nowhere on disk.
        let all = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        assert!(!all.contains(secret), "events scrubbed");
        assert!(!sidecar.contains(secret), "payload scrubbed");
        assert_eq!(logger.log_errors(), 0);
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }

    #[test]
    fn cancelled_request_sequence_records_the_partial() {
        let (logger, dir) = temp_logger(None);
        let target = TargetInfo {
            kind: "gap",
            ranges: vec![(5, 9)],
            breadcrumb: "x.rs".into(),
        };
        logger.turn_start(1, "q?", &target);
        logger.request_start(1, 1, b"{}", "stub", "m", "http://x/v1");
        assert!(logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "cancelled",
            status: Some(200),
            duration_ms: 900,
            time_to_first_token_ms: Some(120),
            usage: None,
            error: None,
            response: Some(ResponseData {
                content: "half an ans".into(),
                reasoning: String::new(),
                need_line: None,
                partial: true,
            }),
        }));
        logger.turn_end(1, "cancelled");
        let events = read_events(&dir);
        let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["turn_start", "request_start", "request_end", "turn_end"]);
        assert_eq!(events[2]["outcome"], "cancelled");
        assert_eq!(events[3]["outcome"], "cancelled");
        let resp: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("payloads/t1-r1-response.json")).unwrap())
                .unwrap();
        assert_eq!(resp["partial"], true);
        assert_eq!(resp["content"], "half an ans");
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }

    #[test]
    fn redaction_is_explicitly_marked() {
        let secret = "sk-test-1234567890";
        let (logger, dir) = temp_logger(Some(secret));
        let target = TargetInfo {
            kind: "section",
            ranges: vec![(1, 3)],
            breadcrumb: "x.rs › fn a".into(),
        };
        // The secret in the question marks the
        // turn_start line itself.
        logger.turn_start(1, &format!("what about {secret}?"), &target);
        // The secret in the request body alters the
        // sidecar request_start references.
        let body = format!(r#"{{"model":"m","note":"{secret}"}}"#);
        logger.request_start(1, 1, body.as_bytes(), "stub", "m", "http://x/v1");
        // The secret in the response alters
        // request_end's sidecar; in a retrieval
        // result, the retrieval event's.
        assert!(logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "completed",
            status: Some(200),
            duration_ms: 42,
            time_to_first_token_ms: Some(7),
            usage: Some(serde_json::json!({"prompt_tokens": 10, "completion_tokens": 4})),
            error: None,
            response: Some(ResponseData {
                content: format!("the key is {secret}"),
                reasoning: String::new(),
                need_line: Some("NEED: lines 1-2".into()),
                partial: false,
            }),
        }));
        logger.retrieval(
            1,
            1,
            1,
            "lines",
            "1-2",
            Some("NEED: lines 1-2"),
            &format!("fetched {secret} text"),
            2,
            3,
        );
        logger.turn_end(1, "answered");
        logger.session_end();

        let events = read_events(&dir);
        let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "turn_start",
                "request_start",
                "request_end",
                "retrieval",
                "turn_end",
                "session_end"
            ]
        );
        // Still scrubbed inline — and now counted.
        assert_eq!(events[0]["question"], "what about [redacted]?");
        assert_eq!(events[0]["redactions"], 1, "the question's secret: {}", events[0]);
        assert_eq!(events[1]["redacted"], true, "body sidecar altered: {}", events[1]);
        assert_eq!(events[2]["redacted"], true, "response sidecar altered: {}", events[2]);
        assert_eq!(events[3]["redacted"], true, "retrieval sidecar altered: {}", events[3]);
        // The secret travelled in no event line of its
        // own here, so none of these three gained a
        // `redactions` count…
        for e in &events[1..4] {
            assert!(e.get("redactions").is_none(), "payload mark only: {e}");
        }
        // …and the events that carried no secret at
        // all gained no marker of either kind.
        for e in &events[4..] {
            assert!(e.get("redacted").is_none(), "unmarked: {e}");
            assert!(e.get("redactions").is_none(), "uncounted: {e}");
        }
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }

    #[test]
    fn no_secret_run_has_no_redaction_marks() {
        // A secret is registered but never appears:
        // every event must be exactly what the logger
        // wrote before marking existed — no `redacted`,
        // no `redactions`, anywhere.
        let (logger, dir) = temp_logger(Some("sk-never-appears"));
        let target = TargetInfo {
            kind: "section",
            ranges: vec![(1, 3)],
            breadcrumb: "x.rs › fn a".into(),
        };
        logger.session_start(serde_json::json!({"provider": "stub"}));
        logger.turn_start(1, "a clean question?", &target);
        logger.request_start(1, 1, br#"{"model":"m"}"#, "stub", "m", "http://x/v1");
        assert!(logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "completed",
            status: Some(200),
            duration_ms: 5,
            time_to_first_token_ms: Some(1),
            usage: Some(serde_json::json!({"prompt_tokens": 3, "completion_tokens": 2})),
            error: None,
            response: Some(ResponseData {
                content: "clean answer".into(),
                reasoning: String::new(),
                need_line: None,
                partial: false,
            }),
        }));
        logger.retrieval(1, 1, 1, "lines", "1-2", Some("NEED: lines 1-2"), "clean text", 1, 1);
        logger.turn_end(1, "answered");
        logger.session_end();
        let events = read_events(&dir);
        assert_eq!(events.len(), 7);
        for e in &events {
            assert!(e.get("redacted").is_none(), "no payload mark: {e}");
            assert!(e.get("redactions").is_none(), "no line count: {e}");
        }
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }

    #[test]
    fn late_request_end_amends_the_finalized_turn() {
        let (logger, dir) = temp_logger(None);
        let target = TargetInfo {
            kind: "section",
            ranges: vec![(1, 3)],
            breadcrumb: "x.rs › fn a".into(),
        };
        logger.turn_start(1, "q?", &target);
        logger.request_start(1, 1, b"{}", "stub", "m", "http://x/v1");
        assert!(logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "completed",
            status: Some(200),
            duration_ms: 10,
            time_to_first_token_ms: Some(2),
            usage: Some(serde_json::json!({"prompt_tokens": 10, "completion_tokens": 4})),
            error: None,
            response: None,
        }));
        // The conversation is cleared mid-stream: the
        // turn ends with only request 1 accounted.
        logger.turn_end(1, "cancelled");
        // The in-flight worker's end lands afterwards.
        logger.request_start(1, 2, b"{}", "stub", "m", "http://x/v1");
        assert!(logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 2,
            outcome: "cancelled",
            status: Some(200),
            duration_ms: 30,
            time_to_first_token_ms: Some(5),
            usage: Some(serde_json::json!({"prompt_tokens": 20, "completion_tokens": 6})),
            error: None,
            response: None,
        }));
        logger.session_end();

        let events = read_events(&dir);
        let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "turn_start",
                "request_start",
                "request_end",
                "turn_end",
                "request_start",
                "request_end",
                "turn_amend",
                "session_end"
            ]
        );
        // turn_end kept the totals as they stood when
        // it was written — append-only, not rewritten.
        assert_eq!(events[3]["requests"], 1);
        assert_eq!(events[3]["usage"]["input_tokens"], 10);
        // The amend carries the corrected cumulative
        // totals for the turn.
        let amend = &events[6];
        assert_eq!(amend["turn_id"], 1);
        assert_eq!(amend["reason"], "late_request_end");
        assert_eq!(amend["requests"], 2);
        assert_eq!(amend["need_rounds"], 0);
        assert_eq!(amend["usage"]["input_tokens"], 30);
        assert_eq!(amend["usage"]["output_tokens"], 10);
        // And the session totals include the late
        // request too.
        let end = &events[7];
        assert_eq!(end["requests"], 2);
        assert_eq!(end["usage"]["input_tokens"], 30);
        assert_eq!(end["usage"]["output_tokens"], 10);
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }

    #[test]
    fn late_retrieval_amends_the_finalized_turn() {
        let (logger, dir) = temp_logger(None);
        let target = TargetInfo {
            kind: "section",
            ranges: vec![(1, 3)],
            breadcrumb: "x.rs › fn a".into(),
        };
        logger.turn_start(1, "q?", &target);
        logger.request_start(1, 1, b"{}", "stub", "m", "http://x/v1");
        assert!(logger.request_end(RequestEnd {
            turn_id: 1,
            request_id: 1,
            outcome: "completed",
            status: Some(200),
            duration_ms: 10,
            time_to_first_token_ms: Some(2),
            usage: Some(serde_json::json!({"prompt_tokens": 10, "completion_tokens": 4})),
            error: None,
            response: Some(ResponseData {
                content: "NEED: lines 1-2".into(),
                reasoning: String::new(),
                need_line: Some("NEED: lines 1-2".into()),
                partial: false,
            }),
        }));
        logger.turn_end(1, "cancelled");
        // The fetch that was in flight when the
        // conversation was cleared lands late.
        logger.retrieval(
            1,
            1,
            1,
            "lines",
            "1-2",
            Some("NEED: lines 1-2"),
            "line one\nline two",
            2,
            4,
        );
        logger.session_end();

        let events = read_events(&dir);
        let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "turn_start",
                "request_start",
                "request_end",
                "turn_end",
                "retrieval",
                "turn_amend",
                "session_end"
            ]
        );
        assert_eq!(events[3]["need_rounds"], 0);
        let amend = &events[5];
        assert_eq!(amend["turn_id"], 1);
        assert_eq!(amend["reason"], "late_retrieval");
        assert_eq!(amend["requests"], 1);
        assert_eq!(amend["need_rounds"], 1);
        assert_eq!(amend["fetched_lines"], 2);
        assert_eq!(amend["fetched_bytes"], 17);
        let end = &events[6];
        assert_eq!(end["requests"], 1);
        assert_eq!(end["need_rounds"], 1);
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }
}
