//! The AI client against a local stub HTTP server
//! (std `TcpListener`, scripted responses — never a
//! live API): a full SSE answer with reasoning and
//! usage, a NEED reply parsing at the protocol level,
//! 401/429 surfacing as error events, and cancel.
//! The app-level NEED round-trip (fetch + resend) is
//! covered by the PTY smoke and the app unit tests;
//! here the wire behaviour is pinned directly.

use gev_ai::client as ai;
use gev_ai::client::{AiConfig, AiEvent, ChatMessage};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// The client resolves proxies from the environment
/// (ureq's default config) — correct in production,
/// but it makes these localhost stub tests depend on
/// the machine's ambient HTTP_PROXY / HTTPS_PROXY /
/// ALL_PROXY (and NO_PROXY) settings: with a proxy
/// configured, stub requests can be routed to it and
/// reset (seen on Windows as `os error 10054`).
/// Scrub the variables once per test process, before
/// the first stub request, so the tests are
/// independent of the ambient configuration.
/// Production proxy support is untouched.
fn scrub_proxy_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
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
            std::env::remove_var(var);
        }
    });
}

/// Lock a test mutex, recovering the guard when a
/// previous holder panicked: the recording mutex
/// guards only scaffolding, so a poisoned lock must
/// not turn one failure into a cascade of
/// PoisonErrors that hides the root cause.
fn lock_unpoisoned<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One scripted response per accepted connection.
struct Stub {
    base_url: String,
    requests: Arc<std::sync::Mutex<Vec<String>>>,
}

fn start_stub(script: Vec<String>) -> Stub {
    scrub_proxy_env();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = requests.clone();
    std::thread::spawn(move || {
        for response in script {
            let (mut stream, _) = listener
                .accept()
                .expect("stub: accepting a connection");
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read the request headers, then the body
            // per Content-Length.
            let mut body_at = None;
            while body_at.is_none() {
                let n = stream
                    .read(&mut chunk)
                    .expect("stub: reading the request head");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find(&buf, b"\r\n\r\n") {
                    body_at = Some(pos + 4);
                }
            }
            let Some(body_at) = body_at else { continue };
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
                let n = stream
                    .read(&mut chunk)
                    .expect("stub: reading the request body");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            lock_unpoisoned(&seen).push(head);
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });
    Stub {
        base_url: format!("http://{addr}/v1"),
        requests,
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn sse_response(events: &[&str]) -> String {
    let mut body = String::new();
    for e in events {
        body.push_str("data: ");
        body.push_str(e);
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

fn json_response(status: u16, body: &str) -> String {
    format!(
        "HTTP/1.1 {status} Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

fn cfg(base_url: &str) -> AiConfig {
    AiConfig {
        provider_name: "stub".to_string(),
        base_url: base_url.to_string(),
        model: "stub/model".to_string(),
        // An env var that is never set: keyless mode.
        api_key_env: "GEV_TEST_KEY_THAT_IS_UNSET".to_string(),
        auth: gev_ai::client::AuthMethod::Env,
        credential: String::new(),
        system_prompt_extra: String::new(),
        context_policy: gev_ai::client::ContextPolicy::Full,
        selection_block: None,
    }
}

/// Collect events until Done/Error or the deadline.
fn collect(rx: &mpsc::Receiver<AiEvent>, timeout: Duration) -> Vec<AiEvent> {
    let deadline = Instant::now() + timeout;
    let mut out = Vec::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        match rx.recv_timeout(left) {
            Ok(ev) => {
                let done = matches!(ev, AiEvent::Done { .. } | AiEvent::Error(_));
                out.push(ev);
                if done {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    out
}

fn run(cfg: &AiConfig) -> Vec<AiEvent> {
    let (tx, rx) = mpsc::channel();
    ai::spawn_request(
        cfg.clone(),
        None,
        vec![ChatMessage::user("Explain.".to_string())],
        tx,
        Arc::new(AtomicBool::new(false)),
    );
    collect(&rx, Duration::from_secs(15))
}

#[test]
fn full_sse_answer_with_reasoning_and_usage() {
    let stub = start_stub(vec![sse_response(&[
        r#"{"choices":[{"delta":{"reasoning":"think "}}]}"#,
        r#"{"choices":[{"delta":{"reasoning":"hard"}}]}"#,
        r#"{"choices":[{"delta":{"content":"Hello "}}]}"#,
        r#"{"choices":[{"delta":{"content":"world"}}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":9,"cost":0.0012}}"#,
    ])]);
    let events = run(&cfg(&stub.base_url));
    let mut reasoning = String::new();
    let mut answer = String::new();
    let mut usage = None;
    for ev in &events {
        match ev {
            AiEvent::Reasoning(s) => reasoning.push_str(s),
            AiEvent::Token(s) => answer.push_str(s),
            AiEvent::Done { usage: u } => usage = u.clone(),
            AiEvent::Error(m) => panic!("unexpected error event: {m}"),
        }
    }
    assert_eq!(reasoning, "think hard");
    assert_eq!(answer, "Hello world");
    let usage = usage.expect("usage on Done");
    assert_eq!(usage.prompt_tokens, Some(120));
    assert_eq!(usage.completion_tokens, Some(9));
    assert_eq!(usage.cost, Some(0.0012));
    // The request carried the streaming + usage asks.
    let requests = lock_unpoisoned(&stub.requests);
    assert_eq!(requests.len(), 1);
    assert!(requests[0].contains("POST /v1/chat/completions"));
}

#[test]
fn need_reply_is_a_request_not_an_answer() {
    // The client delivers the reply verbatim; the app
    // layer's parse_need decides it is a fetch request.
    // Pin both halves of that contract here.
    let stub = start_stub(vec![sse_response(&[
        r#"{"choices":[{"delta":{"content":"NEED: lines 40-60"}}]}"#,
    ])]);
    let events = run(&cfg(&stub.base_url));
    let mut answer = String::new();
    for ev in &events {
        if let AiEvent::Token(s) = ev {
            answer.push_str(s);
        }
    }
    assert_eq!(answer, "NEED: lines 40-60");
    assert_eq!(
        ai::parse_need(&answer),
        Some(ai::Need::Lines(40, 60)),
        "the app layer must read this reply as a fetch"
    );
}

#[test]
fn http_401_and_429_surface_as_errors() {
    let stub = start_stub(vec![json_response(
        401,
        r#"{"error":{"message":"Invalid API key"}}"#,
    )]);
    let events = run(&cfg(&stub.base_url));
    match events.last() {
        Some(AiEvent::Error(m)) => {
            assert!(m.contains("401"), "status in the message: {m}");
            assert!(m.contains("Invalid API key"), "provider text kept: {m}");
        }
        other => panic!("expected an error event, got {other:?}"),
    }

    let stub = start_stub(vec![json_response(
        429,
        r#"{"error":{"message":"Rate limit exceeded"}}"#,
    )]);
    let events = run(&cfg(&stub.base_url));
    match events.last() {
        Some(AiEvent::Error(m)) => {
            assert!(m.contains("429"), "status in the message: {m}");
            assert!(
                m.to_lowercase().contains("rate limit"),
                "free-tier hint present: {m}"
            );
        }
        other => panic!("expected an error event, got {other:?}"),
    }
}

#[test]
fn cancel_stops_the_stream_without_a_done() {
    // A slow drip: one token, a long pause, then the
    // rest. Cancelling after the first token must end
    // the worker silently — no Done, no Error.
    // (Own listener, not start_stub — so the proxy
    // scrub is called explicitly.)
    scrub_proxy_env();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = [0u8; 8192];
        let _ = stream.read(&mut buf);
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        stream.write_all(head.as_bytes()).unwrap();
        stream
            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n")
            .unwrap();
        stream.flush().unwrap();
        std::thread::sleep(Duration::from_secs(3));
        let _ = stream.write_all(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\ndata: [DONE]\n\n",
        );
        let _ = stream.flush();
    });
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    ai::spawn_request(
        cfg(&format!("http://{addr}/v1")),
        None,
        vec![ChatMessage::user("Explain.".to_string())],
        tx,
        cancel.clone(),
    );
    // First token arrives…
    let first = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(matches!(first, AiEvent::Token(_)), "got {first:?}");
    // …then cancel; nothing more may arrive (the
    // worker checks the flag between chunks and exits
    // silently when the next chunk lands).
    cancel.store(true, Ordering::Relaxed);
    let mut extra = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(ev) => extra.push(ev),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    assert!(
        extra.is_empty(),
        "no events after cancel (no Done, no Error), got {extra:?}"
    );
}

#[test]
fn models_fetch_parses_the_list_and_asks_for_the_right_path() {
    let body = r#"{"data": [
        {"id": "vendor/big", "context_length": 262144,
         "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {"id": "vendor/free-one:free", "context_length": 128000,
         "pricing": {"prompt": "0", "completion": "0"}}
    ]}"#;
    let stub = start_stub(vec![json_response(200, body)]);
    let (tx, rx) = mpsc::channel();
    ai::spawn_models(stub.base_url.clone(), None, tx);
    let models = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the fetch answers")
        .expect("the list parses");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "vendor/big");
    assert_eq!(models[0].context_length, Some(262144));
    assert!(!models[0].free);
    assert!(models[1].free, "the :free model is tagged");
    let requests = lock_unpoisoned(&stub.requests);
    assert_eq!(requests.len(), 1);
    assert!(
        requests[0].starts_with("GET /v1/models"),
        "the fetch hit the models endpoint: {}",
        requests[0].lines().next().unwrap_or_default()
    );
}

#[test]
fn models_fetch_surfaces_an_http_error() {
    let stub = start_stub(vec![json_response(
        401,
        r#"{"error": {"message": "bad key"}}"#,
    )]);
    let (tx, rx) = mpsc::channel();
    ai::spawn_models(stub.base_url.clone(), None, tx);
    let err = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the fetch answers")
        .expect_err("a 401 is an error");
    assert!(err.contains("HTTP 401"), "the error surfaces: {err}");
    assert!(err.contains("bad key"), "the provider's message rides along: {err}");
}

/// PG3 cancellation bound, worker level: a provider
/// that sends one chunk and then goes silent mid-stream
/// must not hold the request worker. Before the pump,
/// the worker blocked in the body read until the
/// transport's 600 s global timeout; now setting the
/// cancel flag returns it within the documented bound
/// (asserted here at 2 s; the mechanism's granularity
/// is a 25 ms poll).
#[test]
fn cancel_releases_the_worker_while_the_provider_is_silent() {
    scrub_proxy_env();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        // Read the request (headers + body), then send
        // headers and one chunk and go silent.
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut body_at = None;
        while body_at.is_none() {
            let n = stream.read(&mut chunk).unwrap();
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = find(&buf, b"\r\n\r\n") {
                body_at = Some(pos + 4);
            }
        }
        let head = String::from_utf8_lossy(&buf[..body_at.unwrap()]).to_string();
        let len: usize = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(0);
        while buf.len() < body_at.unwrap() + len {
            let n = stream.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            )
            .unwrap();
        stream.flush().unwrap();
        // Silent until the test releases the socket.
        let _ = release_rx.recv_timeout(Duration::from_secs(60));
    });
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let handle = ai::spawn_request_traced(
        cfg(&format!("http://{addr}/v1")),
        None,
        gev_ai::client::request_body_bytes(
            &cfg(&format!("http://{addr}/v1")),
            &[ChatMessage::user("Explain.".to_string())],
        ),
        tx,
        cancel.clone(),
        None,
    );
    // The first chunk arrives; the stream then stalls.
    let first = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the first chunk arrives");
    assert!(
        matches!(first, AiEvent::Token(ref t) if t == "partial"),
        "first event is the streamed token: {first:?}"
    );
    let cancelled_at = Instant::now();
    cancel.store(true, Ordering::Relaxed);
    while !handle.is_finished() {
        assert!(
            cancelled_at.elapsed() < Duration::from_secs(2),
            "the worker must return within the cancellation bound while the provider is silent"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let bound = cancelled_at.elapsed();
    println!("cancel-to-worker-return: {bound:?}");
    let _ = release_tx.send(());
    // No terminal event follows a cancellation.
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "a cancelled request sends no terminal event"
    );
}
