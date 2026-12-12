//! The AI engine's provider-configuration and
//! API-transport core: the `ai.toml` provider set
//! (parsing, resolution, the template, provider
//! appends), the API-key lookup, and the streaming
//! chat-completions client (OpenRouter first),
//! including the traced request path the research
//! logger (`super::ailog`) records.
//!
//! Design rules (see `docs/tui/AI.md` and
//! `~/workspace/rrg-ai-design.md`): AI is a guest in
//! the viewer. The key comes only from the source
//! the provider's auth method names (the environment
//! variable, or — once the gevcard store lands —
//! the credential store) — it is resolved at send
//! time and never stored in a config struct, logged,
//! or placed in a prompt. Requests run on a worker thread and report
//! over a channel; the caller never blocks on the
//! network. Nothing here modifies a source file:
//! the only writes are the config template and the
//! provider appends the user explicitly requests.
//!
//! This module sits behind the `ai_engine` boundary
//! and resolves no paths of its own: the host
//! resolves the `ai.toml` location (the viewer's
//! home chain) and hands the path in, so the editor
//! and any future standalone interface share the one
//! config file and this one loader.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Duration;


/// The default provider endpoint: OpenRouter (Jojo's
/// decision — its free tier is the on-ramp).
pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// The template's default model: a current OpenRouter
/// `:free` slug, verified against the live model list at
/// build time (see `docs/tui/AI.md`).
pub const DEFAULT_MODEL: &str = "google/gemma-4-31b-it:free";
/// The environment variable the default provider's
/// entry names for the `env` method. The shipped
/// default authenticates with a stored credential
/// (see [`Provider::default_openrouter`]); this
/// variable is NOT consulted unless the entry is
/// switched to `auth = "env"`.
pub const DEFAULT_KEY_ENV: &str = "OPENROUTER_API_KEY";
/// The credential identifier the default provider's
/// stored key lives under (A6g completion
/// follow-up 2): the same identifier the template's
/// authentication comments have always used as the
/// stored example.
pub const DEFAULT_CREDENTIAL: &str = "openrouter-main";
/// The Ollama profile's default endpoint: a local
/// Ollama server's OpenAI-compatible API (Jojo,
/// 2026-12-11). It is a DEFAULT, not a constant of
/// the profile — the setup flows present it as the
/// prefilled base URL, and the user's own value
/// (another port, another host) replaces it.
pub const OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";

/// Which initial context a conversation starts with
/// (the `context_policy` key in `ai.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextPolicy {
    /// The folded view the user is looking at, and
    /// nothing else: every row of the current folded
    /// document, no cursor target at all (no reference,
    /// no source — the question concerns the document
    /// as a whole), and a selection's lines attached
    /// only where the view does not already show them.
    View,
    /// The folded view plus the cursor target as a
    /// reference only (no source attached); a
    /// selection's lines attach as under `View`.
    Folded,
    /// The original assembly (the preserved baseline):
    /// the complete outline hierarchy plus the target's
    /// full source attached.
    Full,
}

impl ContextPolicy {
    /// Parse the `ai.toml` spelling. Anything that is
    /// not a recognised value falls back to `View` —
    /// silently, the way every other invalid `ai.toml`
    /// value falls back to its default.
    pub fn parse(value: &str) -> ContextPolicy {
        match value.trim().to_ascii_lowercase().as_str() {
            "folded" => ContextPolicy::Folded,
            "full" => ContextPolicy::Full,
            _ => ContextPolicy::View,
        }
    }

    /// The `ai.toml` / log spelling of the policy.
    pub fn as_str(&self) -> &'static str {
        match self {
            ContextPolicy::View => "view",
            ContextPolicy::Folded => "folded",
            ContextPolicy::Full => "full",
        }
    }
}

impl Default for ContextPolicy {
    fn default() -> Self {
        ContextPolicy::View
    }
}

/// How a provider authenticates (A6d; the plan's
/// D2/D3): exactly one method per provider, selected
/// by the `auth` field alone, and resolution consults
/// exactly that method's source — there is no
/// fallback chain across methods, in either
/// direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthMethod {
    /// The key is read at send time from the
    /// environment variable named by `api_key_env`.
    /// Nothing is stored by gev.
    Env,
    /// The key lives in the gevcard credential store
    /// under the stable credential identifier the
    /// provider's `credential` field names (D7).
    /// Resolved at send time from the store the
    /// persisted policy selects (A6e-E4) — with no
    /// store installed, a stored provider's sends
    /// refuse as unavailable rather than ever going
    /// out keyless.
    Stored,
    /// No key is sent (keyless endpoints: local
    /// servers, stubs).
    None,
}

impl AuthMethod {
    /// The `ai.toml` spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            AuthMethod::Env => "env",
            AuthMethod::Stored => "stored",
            AuthMethod::None => "none",
        }
    }

    /// Parse an explicit `auth` value: trimmed and
    /// case-insensitive, the way `ContextPolicy`
    /// parses. Anything else is unrecognized — the
    /// caller rejects it (an explicitly invalid
    /// value is a configuration error, never a
    /// silent derivation).
    fn parse(value: &str) -> Option<AuthMethod> {
        match value.trim().to_ascii_lowercase().as_str() {
            "env" => Some(AuthMethod::Env),
            "stored" => Some(AuthMethod::Stored),
            "none" => Some(AuthMethod::None),
            _ => None,
        }
    }

    /// The legacy derivation (D2's backward-
    /// compatibility rule): with `auth` absent, the
    /// method is exactly what today's semantics say
    /// — a non-empty `api_key_env` means the key
    /// comes from that variable; empty means no key
    /// is sent.
    pub fn derive(api_key_env: &str) -> AuthMethod {
        if api_key_env.is_empty() {
            AuthMethod::None
        } else {
            AuthMethod::Env
        }
    }
}

impl Default for AuthMethod {
    /// The derivation era's answer for a bare method
    /// value. NOT the built-in default provider's
    /// method: that is `Stored` (see
    /// [`Provider::default_openrouter`]).
    fn default() -> Self {
        AuthMethod::Env
    }
}

/// Interpret one provider entry's authentication
/// fields — the one implementation every parse
/// path uses (the `ai.toml` list, the v1 flat
/// shape, and the viewer's state-fallback entries,
/// whose parser calls this and drops an entry it
/// rejects, the state file's discipline for
/// unusable entries).
///
/// With `auth` absent (or blank, the file format's
/// usual absent-spelling for an optional string)
/// the method is the legacy derivation from
/// `api_key_env` and always succeeds. An explicit
/// value must be a recognized method, and `stored`
/// must name its credential (D7): a stored provider
/// without a reference is invalid, never silently
/// keyless. The `Err` is the rejection reason,
/// worded for the user; the caller records or
/// drops, but never derives around it.
pub fn interpret_auth(
    auth: Option<&str>,
    api_key_env: &str,
    credential: Option<&str>,
) -> Result<(AuthMethod, String), String> {
    let credential = credential.map(str::trim).unwrap_or_default().to_string();
    let Some(raw) = auth.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((AuthMethod::derive(api_key_env), credential));
    };
    let Some(method) = AuthMethod::parse(raw) else {
        return Err(format!(
            "unrecognized auth value {raw:?} — expected \"env\", \"stored\", or \"none\""
        ));
    };
    if method == AuthMethod::Stored && credential.is_empty() {
        return Err(
            "auth = \"stored\" requires a credential reference (credential = \"...\")".to_string(),
        );
    }
    Ok((method, credential))
}

/// One named provider: an OpenAI-shaped endpoint, the
/// environment variable holding its key, and its
/// default model. Providers come from `ai.toml`'s
/// `[[providers]]` list (or the v1 flat fields, which
/// synthesise one), plus any the user added from the
/// panel that live in `state.toml` instead.
#[derive(Debug, Clone, PartialEq)]
pub struct Provider {
    pub name: String,
    /// Provider endpoint base; requests go to
    /// `{base_url}/chat/completions`, the model list to
    /// `{base_url}/models`.
    pub base_url: String,
    /// The provider's default model slug. May be empty:
    /// no model chosen yet (the panel's switcher is how
    /// one gets picked).
    pub model: String,
    /// The environment variable holding the API key.
    /// Empty = no key is sent (keyless local providers).
    pub api_key_env: String,
    /// The authentication method (A6d): selected by
    /// the entry's `auth` field, or derived from
    /// `api_key_env` when the field is absent (the
    /// legacy rule, so every existing file keeps its
    /// exact meaning). Consulted by the resolver
    /// alone — never carries a key value.
    pub auth: AuthMethod,
    /// The stable credential identifier a `stored`
    /// provider references in the gevcard store
    /// (D7). A reference, never a key value; empty
    /// for the other methods (and invalid for
    /// `stored` — the parsers reject it).
    pub credential: String,
}

impl Provider {
    /// The built-in default: OpenRouter with its free
    /// starter model. It authenticates with a STORED
    /// credential (A6g completion follow-up 2): on a
    /// clean configuration the panel opens on this
    /// provider with its credential absent, and the
    /// provider-driven prompt asks for the key —
    /// nobody is told to set an environment variable
    /// to use the default provider. `api_key_env`
    /// keeps naming `OPENROUTER_API_KEY` for the
    /// `env` alternative (the template documents it);
    /// under `stored` the field is never consulted —
    /// resolution dispatches on `auth` alone.
    pub fn default_openrouter() -> Provider {
        Provider {
            name: "OpenRouter".to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key_env: DEFAULT_KEY_ENV.to_string(),
            auth: AuthMethod::Stored,
            credential: DEFAULT_CREDENTIAL.to_string(),
        }
    }

    /// The Ollama profile (Jojo, 2026-12-11): a
    /// keyless local provider. Ollama has no API
    /// key, so the profile's authentication is
    /// `none` — no credential, no key prompt, ever —
    /// and the base URL is the profile's primary
    /// input: [`OLLAMA_BASE_URL`] is the default the
    /// setup flows prefill, and the user's own
    /// endpoint replaces it. The model starts empty:
    /// a local server's models are whatever it has
    /// pulled, so discovery (or a manual pick) is
    /// how one is chosen.
    pub fn default_ollama() -> Provider {
        Provider {
            name: "Ollama".to_string(),
            base_url: OLLAMA_BASE_URL.to_string(),
            model: String::new(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        }
    }

    /// Whether this provider expects a key at all:
    /// the `env` and `stored` methods do; `none`
    /// is keyless by design (A6d — this replaces
    /// the `api_key_env`-emptiness test, which is
    /// now just the derivation's input).
    pub fn wants_key(&self) -> bool {
        matches!(self.auth, AuthMethod::Env | AuthMethod::Stored)
    }
}

/// The transmission block on a resolved config
/// (A6d follow-up): the explicitly selected provider
/// was rejected for an invalid authentication
/// definition, so no request may be transmitted —
/// not to another provider, and not to the built-in
/// default — until the definition is repaired (a
/// later load resolves the selection normally
/// again) or the user explicitly selects another
/// provider. The block is computed in
/// `AiProviders::resolve` and carried on the config
/// so EVERY host resolving through the engine
/// inherits it; `Session::send` refuses on it
/// before any other check.
///
/// The same shape carries the A6f-3 removal blocks
/// (see `AiProviders::selection_blocks`): the reason
/// there is the removal's own wording, and the lift
/// is the management layer clearing the record (an
/// explicit selection landing through a management
/// operation, or the name's definition being
/// re-asserted or removed) — resolution itself only
/// ever reads the set it is handed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionBlock {
    /// The explicitly selected provider's name.
    pub provider_name: String,
    /// Why its definition was rejected (the
    /// `interpret_auth` reason, verbatim).
    pub reason: String,
}

/// The resolved AI configuration: one provider with
/// its effective model (a per-provider `state.toml`
/// override beats the provider's own default), plus
/// the shared system-prompt layer.
#[derive(Debug, Clone, PartialEq)]
pub struct AiConfig {
    /// The active provider's display name.
    pub provider_name: String,
    /// Provider endpoint base; requests go to
    /// `{base_url}/chat/completions`.
    pub base_url: String,
    /// The model slug sent with every request.
    pub model: String,
    /// The environment variable holding the API key.
    /// Empty = no key is sent (keyless local providers).
    pub api_key_env: String,
    /// The active provider's authentication method
    /// (A6d), carried from its definition so the
    /// resolver dispatches on the method alone.
    pub auth: AuthMethod,
    /// The credential reference a `stored` provider
    /// names (D7) — an identifier, never a key
    /// value. Key values are never carried in this
    /// struct: resolution produces them at send
    /// time and they live only in the worker call
    /// and the logger's scrub set.
    pub credential: String,
    /// The user's system-prompt layer, inserted before
    /// the fixed protocol core (see `system_content`).
    pub system_prompt_extra: String,
    /// The initial-context policy (see `ContextPolicy`):
    /// resolved from `ai.toml`'s `context_policy` key.
    pub context_policy: ContextPolicy,
    /// Set when this config is the blocked stand-in
    /// for a rejected selected provider (see
    /// `SelectionBlock`): the endpoint fields are
    /// empty — the config names the rejected
    /// provider and can send nothing.
    pub selection_block: Option<SelectionBlock>,
}

impl Default for AiConfig {
    fn default() -> Self {
        AiConfig {
            provider_name: "OpenRouter".to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key_env: DEFAULT_KEY_ENV.to_string(),
            auth: AuthMethod::Stored,
            credential: DEFAULT_CREDENTIAL.to_string(),
            system_prompt_extra: String::new(),
            context_policy: ContextPolicy::default(),
            selection_block: None,
        }
    }
}

/// The `ai.toml` deserialisation shape: the v1 flat
/// fields (all optional), the optional `provider`
/// selector naming the default-active entry of the
/// `[[providers]]` list, and the list itself.
#[derive(Debug, Default, serde::Deserialize)]
struct AiFile {
    base_url: Option<String>,
    model: Option<String>,
    api_key_env: Option<String>,
    auth: Option<String>,
    credential: Option<String>,
    system_prompt_extra: Option<String>,
    context_policy: Option<String>,
    provider: Option<String>,
    providers: Option<Vec<ProviderFile>>,
    /// Opt-in research logging directory (see
    /// `super::ailog`); the `GEV_AI_LOG_DIR` env var
    /// beats it when both are set.
    log_dir: Option<String>,
}

/// One `[[providers]]` entry as written in `ai.toml`.
#[derive(Debug, serde::Deserialize)]
struct ProviderFile {
    name: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    api_key_env: Option<String>,
    auth: Option<String>,
    credential: Option<String>,
}

/// One provider entry the parser rejected for an
/// invalid explicit authentication shape (A6d), in
/// structured form: the entry's name and the
/// rejection's reason. `AiProviders::auth_errors`
/// carries the same rejections as user-worded
/// messages for display; this list is what
/// resolution consults — an explicitly selected
/// entry found here blocks the send instead of
/// silently yielding to a substitute (A6d
/// follow-up; see `AiProviders::resolve`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthRejection {
    /// The rejected entry's name.
    pub name: String,
    /// Why it was rejected (the `interpret_auth`
    /// reason, verbatim).
    pub reason: String,
}

/// The parsed provider set from one `ai.toml`: the
/// list (never empty — the built-in default stands in
/// when the file names none), the config-level
/// preferred provider name, and the shared
/// system-prompt layer.
#[derive(Debug, Clone, PartialEq)]
pub struct AiProviders {
    pub list: Vec<Provider>,
    pub preferred: Option<String>,
    pub system_prompt_extra: String,
    /// The `log_dir` from `ai.toml` (research logging,
    /// see `super::ailog`), when configured.
    pub log_dir: Option<String>,
    /// The initial-context policy from `ai.toml`'s
    /// `context_policy` key (see `ContextPolicy`);
    /// `Folded` when the key is absent or invalid.
    pub context_policy: ContextPolicy,
    /// Provider entries the parser REJECTED for an
    /// invalid explicit authentication shape (A6d:
    /// an unrecognized `auth` value, or `stored`
    /// without a credential reference), one
    /// user-worded message each. A rejected entry
    /// never enters the list — no method is derived
    /// around an explicit value — and the rejection
    /// is recorded here so the host can surface it
    /// (the panel shows these at open) instead of
    /// the provider silently vanishing.
    pub auth_errors: Vec<String>,
    /// The same rejections in structured form
    /// (name + reason), parallel to `auth_errors`:
    /// resolution matches explicit selections
    /// against these names to enforce the
    /// no-substitution block (A6d follow-up).
    pub auth_rejections: Vec<AuthRejection>,
    /// Selection blocks recorded by provider
    /// removals (A6f-3, carried requirement 4): a
    /// removal promoted a shadowed definition — or
    /// restored the built-in default — under a
    /// name that was the selected provider, and
    /// the management layer recorded a block so
    /// the name stays un-sendable until an
    /// explicit selection. The parser never
    /// produces these (they are not file facts);
    /// they enter a set through
    /// [`AiProviders::merged_with_state`], which
    /// threads them from the state snapshot as
    /// part of the one assembly (A7e) — the field
    /// stays public for the crate's own tests and
    /// for set inspection, but assigning it by
    /// hand is no longer any host's assembly path,
    /// and [`AiProviders::resolve`] enforces what
    /// it holds through the same blocked stand-in
    /// as an auth rejection.
    pub selection_blocks: Vec<SelectionBlock>,
}

impl Default for AiProviders {
    fn default() -> Self {
        AiProviders {
            list: vec![Provider::default_openrouter()],
            preferred: None,
            system_prompt_extra: String::new(),
            log_dir: None,
            context_policy: ContextPolicy::default(),
            auth_errors: Vec::new(),
            auth_rejections: Vec::new(),
            selection_blocks: Vec::new(),
        }
    }
}

/// Interpret one `[[providers]]` entry exactly as
/// the parser does: `None` when the entry is
/// unusable (no usable name or endpoint — silently
/// skipped everywhere), `Some(Err)` when its
/// explicit authentication shape is invalid (A6d:
/// rejected, never derived around), `Some(Ok)`
/// with the interpreted provider otherwise. The
/// one interpretation both the effective parse
/// ([`AiProviders::from_toml_str`], which dedups
/// over it) and the un-deduped definitions view
/// ([`AiProviders::all_definitions_from_toml_str`])
/// share, so the two can never disagree about what
/// an entry says.
fn interpret_provider_entry(entry: &ProviderFile) -> Option<Result<Provider, AuthRejection>> {
    let (name, base_url) = (
        entry.name.as_deref().map(str::trim).filter(|s| !s.is_empty())?,
        entry
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?,
    );
    let api_key_env = entry
        .api_key_env
        .as_deref()
        .map(str::trim)
        .unwrap_or_default()
        .to_string();
    let (auth, credential) = match interpret_auth(
        entry.auth.as_deref(),
        &api_key_env,
        entry.credential.as_deref(),
    ) {
        Ok(pair) => pair,
        Err(reason) => {
            return Some(Err(AuthRejection {
                name: name.to_string(),
                reason,
            }));
        }
    };
    Some(Ok(Provider {
        name: name.to_string(),
        base_url: base_url.trim_end_matches('/').to_string(),
        model: entry
            .model
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_string(),
        api_key_env,
        auth,
        credential,
    }))
}

impl AiProviders {
    /// Parse config text. The v1 flat fields, when any
    /// is present, synthesise the FIRST provider (named
    /// "OpenRouter" when its endpoint is OpenRouter's,
    /// else "default"), with per-field defaults exactly
    /// as the flat format always applied them; the
    /// `[[providers]]` entries follow. Entries without
    /// a usable name or endpoint are skipped, duplicate
    /// names keep the first, and an empty result falls
    /// back to the built-in default — so a malformed or
    /// partial file still yields a usable set. Entries
    /// with an explicitly invalid authentication shape
    /// are likewise skipped, but their rejection is
    /// recorded in `auth_errors` (see `interpret_auth`).
    pub fn from_toml_str(text: &str) -> AiProviders {
        let Ok(file) = toml::from_str::<AiFile>(text) else {
            return AiProviders::default();
        };
        let mut out = AiProviders {
            list: Vec::new(),
            preferred: file
                .provider
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            system_prompt_extra: file
                .system_prompt_extra
                .as_deref()
                .map(str::trim)
                .unwrap_or_default()
                .to_string(),
            log_dir: file
                .log_dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            context_policy: file
                .context_policy
                .as_deref()
                .map(ContextPolicy::parse)
                .unwrap_or_default(),
            auth_errors: Vec::new(),
            auth_rejections: Vec::new(),
            selection_blocks: Vec::new(),
        };
        // The v1 flat provider, synthesised from the
        // flat resolution (defaults per missing field).
        // The flat `auth`/`credential` fields shape
        // this provider when it is synthesised; on
        // their own (no endpoint fields at all) they
        // synthesise nothing.
        if file.base_url.is_some() || file.model.is_some() || file.api_key_env.is_some() {
            let mut flat = AiConfig::default();
            if let Some(v) = file.base_url.filter(|s| !s.trim().is_empty()) {
                flat.base_url = v.trim().trim_end_matches('/').to_string();
            }
            if let Some(v) = file.model.filter(|s| !s.trim().is_empty()) {
                flat.model = v.trim().to_string();
            }
            if let Some(v) = file.api_key_env {
                flat.api_key_env = v.trim().to_string();
            }
            let name = if flat.base_url.contains("openrouter.ai") {
                "OpenRouter"
            } else {
                "default"
            };
            match interpret_auth(
                file.auth.as_deref(),
                &flat.api_key_env,
                file.credential.as_deref(),
            ) {
                Ok((auth, credential)) => {
                    flat.auth = auth;
                    flat.credential = credential;
                    out.list.push(Provider {
                        name: name.to_string(),
                        base_url: flat.base_url,
                        model: flat.model,
                        api_key_env: flat.api_key_env,
                        auth: flat.auth,
                        credential: flat.credential,
                    });
                }
                Err(reason) => {
                    out.auth_errors.push(format!(
                        "provider \"{name}\": {reason} — the entry was ignored"
                    ));
                    out.auth_rejections.push(AuthRejection {
                        name: name.to_string(),
                        reason,
                    });
                }
            }
        }
        for entry in file.providers.unwrap_or_default() {
            let Some(interpreted) = interpret_provider_entry(&entry) else {
                continue;
            };
            match interpreted {
                Ok(provider) => {
                    // First wins: a later entry
                    // naming a listed provider is a
                    // shadowed definition — it never
                    // enters the effective list (it
                    // stays visible through
                    // `all_definitions_from_toml_str`).
                    if out.list.iter().any(|p| p.name == provider.name) {
                        continue;
                    }
                    out.list.push(provider);
                }
                Err(rejection) => {
                    // An explicitly invalid
                    // authentication shape rejects
                    // the entry (A6d): it never
                    // enters the list under a derived
                    // method, and the rejection is
                    // recorded for the host to
                    // surface. A shadowed entry's
                    // rejection is not recorded —
                    // the standing definition owns
                    // the name (the pre-extraction
                    // order: dedup before recording).
                    if out.list.iter().any(|p| p.name == rejection.name) {
                        continue;
                    }
                    out.auth_errors.push(format!(
                        "provider \"{}\": {} — the entry was ignored",
                        rejection.name, rejection.reason
                    ));
                    out.auth_rejections.push(rejection);
                }
            }
        }
        if out.list.is_empty() {
            out.list.push(Provider::default_openrouter());
        }
        out
    }

    /// Every usable `[[providers]]` definition in
    /// the text, in file order, WITHOUT the
    /// first-wins dedup [`AiProviders::from_toml_str`]
    /// applies: shadowed definitions (a later entry
    /// naming an already-listed provider) are
    /// included, interpreted by the same code, so a
    /// scan that must not miss a definition — the
    /// management layer's credential-reference scan
    /// before a deletion (A6g follow-up) — sees
    /// what a promotion would surface. Unusable
    /// entries and auth-rejected entries are
    /// excluded (a rejected entry can use nothing).
    /// The v1 flat provider is NOT part of this
    /// view: it is synthesised only by
    /// `from_toml_str`, whose list is where a scan
    /// finds it.
    pub fn all_definitions_from_toml_str(text: &str) -> Vec<Provider> {
        let Ok(file) = toml::from_str::<AiFile>(text) else {
            return Vec::new();
        };
        file.providers
            .unwrap_or_default()
            .iter()
            .filter_map(|entry| interpret_provider_entry(entry).and_then(|r| r.ok()))
            .collect()
    }

    /// Load the provider set from the `ai.toml` at
    /// `path`. The host resolves the location (the
    /// viewer's home chain — `ai_path` in the viewer
    /// module) and hands it in — the engine resolves no paths
    /// of its own, so the editor and any future
    /// standalone interface share the one config file
    /// and this one loader. A missing or unreadable
    /// file yields the defaults.
    pub fn load_from(path: &std::path::Path) -> AiProviders {
        match std::fs::read_to_string(path) {
            Ok(text) => AiProviders::from_toml_str(&text),
            Err(_) => AiProviders::default(),
        }
    }

    /// The provider with this exact name, when present.
    pub fn provider_named(&self, name: &str) -> Option<&Provider> {
        self.list.iter().find(|p| p.name == name)
    }

    /// Merge host-side fallback providers into this
    /// set: providers a host added that live outside
    /// `ai.toml` (the editor's state file) join AFTER
    /// the file's list, except any whose name exactly
    /// matches an entry already present — the file
    /// wins name clashes, and the check is exact
    /// (case-sensitive), the rule the panel's open
    /// applied by hand before the merge moved here
    /// (A6b). The set's shared layers (the selector,
    /// the system prompt, the log dir, the context
    /// policy) carry across untouched.
    ///
    /// Crate-private since A7e: this is the merge
    /// primitive the snapshot builder
    /// ([`AiProviders::merged_with_state`]) is
    /// implemented over, and the management layer's
    /// list-only effective-list assembly. It threads
    /// NO selection blocks — a set built with it
    /// alone is not the send-path assembly, and
    /// hosts outside this crate cannot reach it:
    /// the only way in is the snapshot builder,
    /// where block threading is not optional.
    pub(crate) fn merged_with_fallbacks(&self, fallbacks: &[Provider]) -> AiProviders {
        let mut merged = self.clone();
        for added in fallbacks {
            if merged.list.iter().any(|p| p.name == added.name) {
                continue;
            }
            merged.list.push(added.clone());
        }
        merged
    }

    /// Assemble the effective provider set from the
    /// complete AI-state snapshot (A7e): the file's
    /// set merged with the snapshot's fallback
    /// definitions, with the snapshot's removal
    /// blocks threaded in as this set's
    /// `selection_blocks`. This is the ONE assembly
    /// every host resolves a send through — before
    /// it, each host hand-wrote the fallback mapping,
    /// the merge and the block threading, and the
    /// block step was the one a host could silently
    /// omit (the promoted-twin protection depended
    /// on every caller remembering it). Taking the
    /// whole snapshot makes the blocks
    /// un-omittable: they are part of the input
    /// type, not a step in a recipe.
    ///
    /// The snapshot is the caller's to keep fresh:
    /// the builder reads the slice it is handed and
    /// nothing else (see the A7e freshness finding
    /// in docs/archive/checkpoints/A7E-RECOVERY.md — a host that holds a
    /// slice across another process's management
    /// writes holds those writes' blocks neither).
    pub fn merged_with_state(&self, slice: &crate::aistate::AiSlice) -> AiProviders {
        let fallbacks: Vec<Provider> = slice.providers.iter().map(Provider::from).collect();
        let mut merged = self.merged_with_fallbacks(&fallbacks);
        merged.selection_blocks = slice
            .blocked
            .iter()
            .map(SelectionBlock::from)
            .collect();
        merged
    }

    /// Resolve the effective config for use (A7e):
    /// the thin form over [`AiProviders::merged_with_state`]
    /// for hosts that need only the config. The
    /// selection is the snapshot's remembered pick
    /// (the config's own `provider` selector stands
    /// behind it, per `resolve`'s walk), and the
    /// model override is the snapshot's remembered
    /// override for that pick — the established
    /// host-shape semantics (A6h), canonised.
    ///
    /// A host that applies its own per-provider
    /// override at a second step instead (the
    /// editor's panel: `resolve(pick, None)` at
    /// re-resolve, then `config_for` with the
    /// displayed provider's override) uses the
    /// builder and `resolve` directly — that
    /// difference is deliberate and named, not a
    /// divergence this operation papers over.
    pub fn resolve_for_use(&self, slice: &crate::aistate::AiSlice) -> AiConfig {
        self.merged_with_state(slice).resolve(
            slice.provider.as_deref(),
            slice.provider.as_deref().and_then(|p| slice.model_for(p)),
        )
    }

    /// Resolve the effective config over THIS set.
    /// A host resolving against persisted state
    /// belongs on [`AiProviders::resolve_for_use`]
    /// (or the [`AiProviders::merged_with_state`]
    /// builder when it also needs the set): those
    /// are the paths where the state's fallback
    /// definitions and removal blocks are part of
    /// the input. Resolving a set assembled without
    /// them — a bare parse — resolves the file's
    /// facts alone, which is the documented
    /// config-only behaviour
    /// (`AiConfig::from_toml_str`), never a
    /// substitute for the state-aware path.
    ///
    /// The explicit
    /// selections are walked in resolution order —
    /// `active` (the state pick) first, then the
    /// config's `provider` selector — and the first
    /// one naming a listed provider selects it; with
    /// no explicit selection in the list, the first
    /// entry (or the built-in default) stands in.
    /// The model is the per-provider `model_override`
    /// when given, else the provider's own default.
    /// The assembly itself — override application
    /// included — is `config_for`, the one
    /// implementation every host resolves through.
    ///
    /// One stop in the walk is new (A6d follow-up):
    /// an explicit selection naming a provider the
    /// parser REJECTED for an invalid authentication
    /// definition does not fall through — not to the
    /// next selection, not to the first entry, not
    /// to the built-in default. Resolution returns
    /// the blocked stand-in (`blocked_config`)
    /// instead, so no host can transmit the user's
    /// request to an endpoint the user did not
    /// choose. A selection absent for any other
    /// reason (deleted, renamed, never existed) is
    /// not in the rejection set and falls through
    /// exactly as it always has.
    ///
    /// A6f-3 adds the removal blocks
    /// (`selection_blocks`) to the same walk, with
    /// the same stand-in: a selection naming a
    /// blocked name stops there — BEFORE the list
    /// lookup, because the definition now standing
    /// under that name (a promoted shadowed twin)
    /// is precisely what must not be sent to. The
    /// fallthrough is guarded too, for these
    /// blocks only: when no selection names a
    /// listed provider, resolution still stops if
    /// the stand-in it would use IS the blocked
    /// name (the promoted twin standing first), or
    /// — A6g step 1 generalizes this from the
    /// built-in default standing alone to ANY
    /// stand-in — a block names a provider no
    /// longer in the list: the removed selection's
    /// name, whose sends no other provider (a
    /// listed one, a state fallback, or the
    /// default) may silently inherit. A block only
    /// ever exists for a name that was the
    /// selection when it was removed, so an
    /// absent-named block in the fallthrough means
    /// the walk fell through past the removed
    /// selection. Auth rejections deliberately do
    /// NOT extend to the fallthrough — the A6d pin
    /// stands: with no explicit selection, a
    /// rejected provider's set resolves to the
    /// default exactly as before.
    pub fn resolve(
        &self,
        active: Option<&str>,
        model_override: Option<&str>,
    ) -> AiConfig {
        for name in [active, self.preferred.as_deref()].into_iter().flatten() {
            if let Some(block) = self
                .selection_blocks
                .iter()
                .find(|b| b.provider_name == name)
            {
                return blocked_config(block, &self.system_prompt_extra, self.context_policy);
            }
            if let Some(provider) = self.provider_named(name) {
                return config_for(
                    provider,
                    model_override,
                    &self.system_prompt_extra,
                    self.context_policy,
                );
            }
            if let Some(rejection) = self.auth_rejections.iter().find(|r| r.name == name) {
                return blocked_config(
                    &SelectionBlock {
                        provider_name: rejection.name.clone(),
                        reason: rejection.reason.clone(),
                    },
                    &self.system_prompt_extra,
                    self.context_policy,
                );
            }
        }
        let provider = self
            .list
            .first()
            .cloned()
            .unwrap_or_else(Provider::default_openrouter);
        if let Some(block) = self
            .selection_blocks
            .iter()
            .find(|b| b.provider_name == provider.name)
        {
            return blocked_config(block, &self.system_prompt_extra, self.context_policy);
        }
        if let Some(block) = self
            .selection_blocks
            .iter()
            .find(|b| self.provider_named(&b.provider_name).is_none())
        {
            return blocked_config(block, &self.system_prompt_extra, self.context_policy);
        }
        config_for(
            &provider,
            model_override,
            &self.system_prompt_extra,
            self.context_policy,
        )
    }
}

/// Assemble the effective config for one provider a
/// host has already selected from a set, under the
/// set's shared layers: the per-provider model
/// override — trimmed, with a blank override ignored
/// — beats the provider's own default model. This is
/// the assembly half of `AiProviders::resolve` (which
/// is by-name selection plus this), extracted so a
/// host holding its own working list (the editor's
/// panel) resolves through the same one
/// implementation instead of a hand-built twin (A6b).
pub fn config_for(
    provider: &Provider,
    model_override: Option<&str>,
    system_prompt_extra: &str,
    context_policy: ContextPolicy,
) -> AiConfig {
    let model = model_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| provider.model.clone());
    AiConfig {
        provider_name: provider.name.clone(),
        base_url: provider.base_url.clone(),
        model,
        api_key_env: provider.api_key_env.clone(),
        auth: provider.auth,
        credential: provider.credential.clone(),
        system_prompt_extra: system_prompt_extra.to_string(),
        context_policy,
        selection_block: None,
    }
}

/// The blocked stand-in config for a rejected
/// selected provider: it names the provider and
/// carries the `SelectionBlock`, with no endpoint,
/// no key source and no model — nothing about it
/// can be sent anywhere. This is the assembly
/// `AiProviders::resolve` returns for the blocked
/// case, shared with hosts that hold their own
/// working list (the editor's panel re-applies it
/// for as long as the blocked selection stands).
pub fn blocked_config(
    block: &SelectionBlock,
    system_prompt_extra: &str,
    context_policy: ContextPolicy,
) -> AiConfig {
    AiConfig {
        provider_name: block.provider_name.clone(),
        base_url: String::new(),
        model: String::new(),
        api_key_env: String::new(),
        auth: AuthMethod::None,
        credential: String::new(),
        system_prompt_extra: system_prompt_extra.to_string(),
        context_policy,
        selection_block: Some(block.clone()),
    }
}

/// One security-relevant way a freshly resolved
/// config can differ from the config a session was
/// installed with (A8d, the W2 freshness gate). The
/// classes are the refusal vocabulary both hosts
/// render: a gate that finds one of these refuses
/// the turn before dispatch — it never silently
/// substitutes the fresh values, and never sends
/// under the stale ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreshnessChange {
    /// A removal block now covers the selected
    /// provider (it was removed by another process,
    /// or its definition is now rejected): the fresh
    /// resolution is the blocked stand-in.
    ProviderBlocked,
    /// The fresh resolution names a different
    /// provider than the installed config (the
    /// selection moved, or the installed provider
    /// is gone and resolution fell through).
    ProviderChanged,
    /// The full endpoint — origin AND path — of the
    /// selected provider changed.
    EndpointChanged,
    /// The selected provider's authentication
    /// method changed.
    AuthChanged,
    /// The credential reference the selected
    /// provider resolves its key through changed:
    /// the stored credential identifier, or the
    /// environment variable an `env` provider names.
    CredentialChanged,
    /// The effective model changed.
    ModelChanged,
}

/// The W2 send-time freshness comparison (A8d):
/// `installed` (the config a session was resolved
/// with) against `fresh` (a resolution made from
/// freshly loaded state at turn start, through
/// [`AiProviders::merged_with_state`] /
/// [`AiProviders::resolve_for_use`]). Returns the
/// FIRST differing security-relevant field, or
/// `None` when the two agree on all six:
///
/// 1. removal blocks covering the selection,
/// 2. the selected provider's identity,
/// 3. the full endpoint (the whole `base_url`
///    string — origin and path, not origin alone),
/// 4. the authentication method,
/// 5. the credential reference (`credential`, and
///    `api_key_env` — the reference an `env`
///    provider's key is resolved through),
/// 6. the model.
///
/// The comparison is deliberately field-scoped,
/// NOT a whole-config equality: the shared layers
/// (`system_prompt_extra`, `context_policy`) are
/// not compared, and a change to any OTHER
/// provider cannot register here at all, because
/// both inputs are single-provider resolutions of
/// the same selection. A host that finds a change
/// refuses the turn; the fresh values are adopted,
/// if at all, by the host's ordinary re-resolution
/// for the NEXT turn — never adopted silently for
/// the turn that detected them.
pub fn freshness_change(installed: &AiConfig, fresh: &AiConfig) -> Option<FreshnessChange> {
    if fresh.selection_block != installed.selection_block {
        return Some(if fresh.selection_block.is_some() {
            FreshnessChange::ProviderBlocked
        } else {
            // The block the installed config carries
            // no longer stands in the fresh
            // resolution: the selection's security
            // posture changed under the session.
            FreshnessChange::ProviderChanged
        });
    }
    if fresh.provider_name != installed.provider_name {
        return Some(FreshnessChange::ProviderChanged);
    }
    if fresh.base_url != installed.base_url {
        return Some(FreshnessChange::EndpointChanged);
    }
    if fresh.auth != installed.auth {
        return Some(FreshnessChange::AuthChanged);
    }
    if fresh.credential != installed.credential || fresh.api_key_env != installed.api_key_env {
        return Some(FreshnessChange::CredentialChanged);
    }
    if fresh.model != installed.model {
        return Some(FreshnessChange::ModelChanged);
    }
    None
}

impl AiConfig {
    /// Parse config text into the single effective
    /// config (no state overrides): the provider
    /// resolution of `AiProviders::from_toml_str`. A
    /// malformed file yields the defaults wholesale, a
    /// partial file the defaults per missing field.
    pub fn from_toml_str(text: &str) -> AiConfig {
        AiProviders::from_toml_str(text).resolve(None, None)
    }

    /// The host the preview line names: the base URL
    /// without its scheme or path.
    pub fn host(&self) -> String {
        let rest = self
            .base_url
            .split_once("://")
            .map_or(self.base_url.as_str(), |(_, r)| r);
        rest.split('/').next().unwrap_or(rest).to_string()
    }

    /// Whether this config expects a key at all:
    /// the `env` and `stored` methods do (A6d).
    pub fn wants_key(&self) -> bool {
        matches!(self.auth, AuthMethod::Env | AuthMethod::Stored)
    }
}

/// Load the config from the `ai.toml` at `path` (the
/// host resolves the location; see
/// `AiProviders::load_from`). A missing or unreadable
/// file yields the defaults.
pub fn load_config_from(path: &std::path::Path) -> AiConfig {
    match std::fs::read_to_string(path) {
        Ok(text) => AiConfig::from_toml_str(&text),
        Err(_) => AiConfig::default(),
    }
}

/// Create the template `ai.toml` at `path` when none
/// exists there (best-effort, never overwrites — the
/// theme template's discipline). The host resolves
/// the location (see `AiProviders::load_from`); the
/// engine resolves no paths of its own. Creation
/// goes through the persistence mechanism's
/// `create_new_file` primitive (A6c-3): a write
/// that fails partway removes the partial file, so
/// a later start retries the creation instead of
/// treating a truncated template as the user's
/// file (A6c-1's hardening, observable from this
/// adoption; the hand-rolled `create_new` sequence
/// it replaces left the partial in place).
pub fn ensure_template_at(path: &std::path::Path) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = super::persist::create_new_file(path, AI_TEMPLATE.as_bytes());
}

/// The template written when no `ai.toml` exists: the
/// defaults spelled out, with the privacy facts stated
/// where the user will read them.
pub const AI_TEMPLATE: &str = r##"# gev AI — provider configuration for the `a` (ask) key.
#
# This file was created automatically because no ai.toml
# existed. It is read only when you press `a`. Deleting it
# recreates this template on the next run; editing it takes
# effect the next time you open the ask panel.
#
# PRIVACY, plainly: when you ask a question, gev sends
# your current folded view of the file (see
# context_policy below), any lines you explicitly
# selected that the view does not already show, your
# question, and the conversation so far to the active
# provider below —
# nothing else: no whole file beyond what the view
# shows, no other files, no config, and never your API
# key inside a prompt. Keys never sit in this file: a
# provider's key comes from gev's credential store
# (with auth = "stored", the default provider's
# method), or from the environment variable it names
# (with auth = "env") — see Authentication below.
#
# Providers: each [[providers]] entry names an endpoint,
# how it authenticates, and a default model. In the ask
# panel, Ctrl+P switches provider and model; the switcher
# can also add a provider, which gev APPENDS to this file
# as a new [[providers]] entry (it never rewrites what is
# already here). Your panel choices — the active provider
# and a per-provider model override — are remembered in
# state.toml and beat this file's model until you change
# them; delete those lines there to fall back to the
# defaults below.
#
# Authentication: each provider uses exactly one method,
# chosen by its optional `auth` field:
#   "stored": the key is held by gev's credential store
#     (gevcard) under the identifier the entry's
#     `credential` field names:
#       auth = "stored"
#       credential = "openrouter-main"
#     This is the default provider's method, and the
#     ordinary way to set a provider up: you never type
#     the identifier or edit it — when a stored provider
#     is selected and its credential is missing, the
#     panel asks for the key itself, masked, and stores
#     it bound to the provider's endpoint (see
#     Credential storage below).
#   "env": the key is read at send time from the
#     environment variable api_key_env names. Set it in
#     your shell; the key itself never goes in this
#     file. An alternative for people who already
#     manage keys in their shell — not the default
#     provider's method.
#   "none": no key is sent — right for keyless local
#     providers.
# With no `auth` field, the method is derived from
# api_key_env ("env" when it names a variable, "none"
# when it is empty), so files written before `auth`
# existed keep their meaning. An unrecognized
# `auth` value is an error: the entry is ignored and the
# panel says so — gev never guesses a method.
#
# Credential storage (gevcard): the keys of
# auth = "stored" providers live in gev's
# credential store — never in this file, which
# holds policy only. The [gevcard] table below
# says which store:
#   storage = "auto" (the default): the first
#     stored credential goes to your operating
#     system's credential store (Windows
#     Credential Manager, macOS Keychain, Linux
#     Secret Service). Once that choice is made
#     it is recorded in the table's `backend`
#     line, and gev never moves it silently
#     afterwards — if that store later becomes
#     unavailable, stored providers report the
#     store unavailable rather than falling back
#     to anything else.
#   storage = "keyring": always the operating
#     system's credential store.
#   storage = "file": the restricted plaintext
#     file gevcard.toml beside this one (owner-
#     only permissions on Unix, a restricted
#     ACL on Windows). Plaintext at rest is a
#     real weakening, so gev asks for explicit
#     approval before a key is first stored
#     there — and "auto" never lands there
#     without that approval.
# An unrecognized storage value is an error,
# never a silent choice.

[gevcard]
storage = "auto"

[[providers]]
# Shown in the panel's provider switcher.
name = "OpenRouter"
# The provider endpoint. OpenRouter is the default; any
# OpenAI-compatible endpoint works (OpenAI, DeepSeek, a
# local Ollama at http://localhost:11434/v1, ...).
base_url = "https://openrouter.ai/api/v1"
# How this provider authenticates: a stored key (see
# Authentication above). The panel asks for the key —
# masked — the first time this provider is selected
# with no credential stored, and keeps it in the
# credential store under the identifier below. You
# never need to type or manage that identifier.
auth = "stored"
credential = "openrouter-main"
# The environment variable an "env" provider would
# read its key from. Under auth = "stored" this field
# is NOT consulted — it is kept so switching this
# entry to auth = "env" has the variable ready (you
# would then set it in your shell, not here:
#   export OPENROUTER_API_KEY="sk-or-..."
# With no auth field at all, an empty value ("")
# would mean "send no key".)
api_key_env = "OPENROUTER_API_KEY"
# The model to ask. OpenRouter slugs look like
# "vendor/model"; ":free" variants are free-tier (with
# their own rate limits). This default was a current free
# model when gev shipped; if it has been retired, pick
# another from https://openrouter.ai/models, or press
# Ctrl+P in the panel and pick from the live list.
model = "google/gemma-4-31b-it:free"

# A keyless local provider looks like this (uncomment
# to use):
# [[providers]]
# name = "Ollama (local)"
# base_url = "http://localhost:11434/v1"
# api_key_env = ""
# model = "llama3.1"

# Optional: which provider is active when no panel choice
# has been remembered yet — a provider name from the list.
# provider = "OpenRouter"

# Optional: the context policy — what the first message
# of a conversation contains:
#   "view" (the default): your current folded view of
#     the file — every row as you see it folded — and
#     nothing else. The cursor plays no part: no target
#     is named and no source is attached, so the model
#     fetches what it needs through the fetch loop.
#     Lines you select are attached only where the view
#     does not already show them.
#   "folded": the view, plus the cursor's section named
#     as a reference only — its source is still NOT
#     attached.
#   "full": the original assembly, kept as a baseline —
#     the complete outline hierarchy plus the target
#     section's full source, attached up front.
# context_policy = "view"

# Optional extra system prompt: your style and domain
# instructions ("answer tersely", "explain for a Rust
# beginner", ...). It is inserted before gev's fixed
# protocol instructions, which always apply.
# system_prompt_extra = ""

# Optional research logging (off unless set): when a
# log directory is configured here — or via the
# GEV_AI_LOG_DIR environment variable, which wins —
# each run records its AI sessions (questions, request
# bodies, responses, usage, fetches) as JSONL plus
# payload files under <dir>/<session>/. API keys are
# never recorded. See docs/tui/AI.md, "Research
# logging".
# log_dir = ""
"##;

/// The outcome of trying to persist a panel-added
/// provider into `ai.toml` — the two-verdict
/// compatibility surface the A6a append matrix
/// pins. Callers that must tell a gate refusal
/// (ineligibility) from a persistence failure use
/// [`try_append_provider_to_config`] and its
/// [`AppendAttempt`] instead; this surface folds
/// both into `FellBack`, exactly as it always has.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AppendOutcome {
    /// The `[[providers]]` entry was appended to the
    /// file, existing content untouched.
    Appended,
    /// The append was not safe (or not possible); the
    /// caller keeps the provider in `state.toml`
    /// instead.
    FellBack,
}

/// Why the append gate did not produce a block:
/// the gate's two verdicts, carried back through
/// the persistence mechanism's refusal channel.
/// `pub(crate)` since A6f-2: the provider-
/// management layer composes its own gate
/// closure around this one (validation layered
/// over the unchanged verdicts), so the type
/// must be nameable outside this module.
/// Widened to `pub` in A7c, when the management
/// layer sat across the gev-ai crate boundary;
/// restored to `pub(crate)` in A7d, when the
/// management layer joined this crate and
/// crate visibility reaches it again. The type
/// itself is unchanged throughout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AppendGate {
    /// The file is not eligible for appending:
    /// absent, unparseable, or carrying a table
    /// header that would capture the new entry.
    /// The caller's fallback decision (store the
    /// provider in `state.toml`) applies to this
    /// verdict only.
    Ineligible,
    /// The file already carries an entry with
    /// exactly this provider's fields (the four
    /// original fields plus its authentication
    /// shape): a previous attempt committed it
    /// (its durability confirmation may have been
    /// the only thing that failed). The append is
    /// complete at the operation level — nothing
    /// is written again.
    AlreadyPresent,
}

/// A persistence failure of a provider append:
/// the append was eligible (or never got to be
/// judged) but the write itself failed. This is
/// a different fact from [`AppendAttempt::Ineligible`]
/// and is never folded into the fallback
/// decision — the caller surfaces it as the
/// failure it is. Mirrors the state layer's
/// `StateError` split (A6c-2).
#[derive(Debug)]
pub enum AppendFailure {
    /// The sidecar lock file could not be opened
    /// or created. Nothing was written.
    LockUnavailable(std::io::Error),
    /// Another process held the lock past the
    /// strict deadline. Nothing was written; the
    /// retryable failure class.
    LockContended,
    /// The file could not be re-read inside the
    /// lock (permissions, I/O). Nothing was
    /// written. Distinct from ineligibility: an
    /// unreadable file is a failure, an absent
    /// or unparseable one is a verdict.
    ReadFailed(std::io::Error),
    /// A failure before the atomic replace
    /// committed (temp write, rename). The file
    /// is untouched.
    PreCommit(std::io::Error),
}

impl std::fmt::Display for AppendFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AppendFailure::LockUnavailable(e) => {
                write!(f, "the ai.toml lock file could not be opened: {e}")
            }
            AppendFailure::LockContended => {
                write!(f, "another gev process is updating ai.toml")
            }
            AppendFailure::ReadFailed(e) => {
                write!(f, "ai.toml could not be read: {e}")
            }
            AppendFailure::PreCommit(e) => {
                write!(f, "the append failed before it was committed: {e}")
            }
        }
    }
}

impl std::error::Error for AppendFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AppendFailure::LockUnavailable(e)
            | AppendFailure::ReadFailed(e)
            | AppendFailure::PreCommit(e) => Some(e),
            AppendFailure::LockContended => None,
        }
    }
}

/// The detailed outcome of a provider append
/// attempt (A6c-3). The split that matters:
/// [`Ineligible`](AppendAttempt::Ineligible) is
/// the gate's verdict — the fallback decision
/// belongs to it — while
/// [`Failed`](AppendAttempt::Failed) is a
/// persistence failure, surfaced as a failure
/// and never silently converted into a fallback.
#[derive(Debug)]
pub enum AppendAttempt {
    /// The entry was committed after the original
    /// bytes. `durability_uncertain` marks the
    /// post-commit case (amendment 5): the
    /// replace committed — the entry **is** in
    /// the file — but the durability confirmation
    /// (the Unix directory fsync) failed, so the
    /// write counts as committed with its
    /// durability unconfirmed, never as
    /// uncommitted.
    Appended { durability_uncertain: bool },
    /// The entry was already in the file (see
    /// [`AppendGate::AlreadyPresent`]): a retry
    /// of an append whose commit landed resolves
    /// here instead of appending a duplicate or
    /// refusing at the gate.
    AlreadyCommitted,
    /// The gate refused: the file is not eligible
    /// for appending. Nothing was written.
    Ineligible,
    /// The write failed. Nothing was committed.
    Failed(AppendFailure),
}

/// Escape a string as a TOML basic string (the subset
/// the appended entry needs). Shared with the span
/// writer (A6f-3), which writes field lines under the
/// same discipline.
pub(super) fn toml_basic_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The block an append commits for `provider`:
/// one `[[providers]]` entry, in the form every
/// append has always written — the four original
/// fields in their order, with the A6d auth lines
/// present only where the legacy derivation would
/// lose them: an `auth` line appears when the
/// method differs from what `api_key_env` alone
/// derives (so an ordinary env or keyless entry
/// keeps its exact historical bytes), and a
/// `credential` line whenever a reference is
/// named. A `stored` entry therefore always
/// carries both lines.
fn provider_block(provider: &Provider) -> String {
    let mut block = format!(
        "\n[[providers]]\nname = {}\nbase_url = {}\napi_key_env = {}\n",
        toml_basic_string(&provider.name),
        toml_basic_string(&provider.base_url),
        toml_basic_string(&provider.api_key_env),
    );
    if provider.auth != AuthMethod::derive(&provider.api_key_env) {
        block.push_str(&format!(
            "auth = {}\n",
            toml_basic_string(provider.auth.as_str())
        ));
    }
    if !provider.credential.is_empty() {
        block.push_str(&format!(
            "credential = {}\n",
            toml_basic_string(&provider.credential)
        ));
    }
    block.push_str(&format!("model = {}\n", toml_basic_string(&provider.model)));
    block
}

/// Whether the parsed file already carries a
/// `[[providers]]` entry that is exactly
/// `provider` — all four original fields AND the
/// authentication shape (A6d's equivalence audit):
/// the entry's effective method (its `auth` field
/// when present, else the legacy derivation from
/// its `api_key_env`) and its credential reference
/// must also match, so an entry equal on the four
/// fields but differing in auth is NOT this
/// provider — it appends (and is shadowed by the
/// first, the A6a matrix's duplicate-name pin).
/// Only the exact entry makes a re-attempt
/// resolve as already committed. An entry whose
/// `auth` value is unrecognized has no effective
/// method and never matches.
fn provider_entry_present(value: &toml::Value, provider: &Provider) -> bool {
    fn field<'a>(entry: &'a toml::Value, key: &str) -> &'a str {
        entry.get(key).and_then(|v| v.as_str()).unwrap_or("")
    }
    fn effective_auth(entry: &toml::Value) -> Option<AuthMethod> {
        let raw = field(entry, "auth");
        if raw.is_empty() {
            Some(AuthMethod::derive(field(entry, "api_key_env")))
        } else {
            AuthMethod::parse(raw)
        }
    }
    let Some(entries) = value.get("providers").and_then(|v| v.as_array()) else {
        return false;
    };
    entries.iter().any(|entry| {
        field(entry, "name") == provider.name
            && field(entry, "base_url") == provider.base_url
            && field(entry, "api_key_env") == provider.api_key_env
            && field(entry, "model") == provider.model
            && effective_auth(entry) == Some(provider.auth)
            && field(entry, "credential") == provider.credential
    })
}

/// Whether a line (already start-trimmed) is
/// exactly the `[gevcard]` table header, with an
/// optional trailing comment: the one header the
/// A6e-E3 extension admits (see `append_gate`).
/// The spelling is exact — `[ gevcard ]` is the
/// same table to TOML but not to this matcher,
/// and the scan's discipline is to refuse what
/// it cannot classify (the safe direction; the
/// policy writer only ever writes the exact
/// spelling). A `#` cannot appear inside a
/// bare-key header, so cutting the line at its
/// first `#` cannot misjudge a header line.
/// Shared with the gevcard policy writer
/// (`super::gevcard::policy`), which locates the
/// table by the same spelling the gate admits.
pub(crate) fn is_gevcard_header_line(start_trimmed: &str) -> bool {
    let head = start_trimmed.split('#').next().unwrap_or("");
    head.trim_end() == "[gevcard]"
}

/// The append safety gate (the A6a group-4
/// matrix is its contract): the file must exist,
/// parse as TOML, and contain no table header
/// other than `[[providers]]` (a value written
/// under a trailing table header would silently
/// land in that table, not in the new entry; a
/// `[` at a line start inside a multi-line
/// string also trips this check, which simply
/// refuses — the safe direction).
///
/// **The A6e-E3 extension (narrow, and the only
/// one):** a `[gevcard]` header is also
/// admissible, but only in the file's leading
/// region — before the first `[[providers]]`
/// entry, the position the E3 template and the
/// gevcard policy writer both use. There it is a
/// sibling top-level table the appended block
/// cannot land inside (the block carries its own
/// `[[providers]]` header and lands at the end
/// of the file). A `[gevcard]` header after any
/// provider entry refuses exactly as before, as
/// do all other foreign tables, `[[gevcard]]`,
/// and every ambiguous shape; the gate gains no
/// other admissible header and is still not a
/// general TOML writer. The extension's cells
/// are pinned by the `a6e3_append_*` matrix.
///
/// One check sits ahead of the header scan: an
/// entry with exactly this provider's fields
/// already in the file makes the attempt
/// [`AppendGate::AlreadyPresent`], so a retry
/// after a committed-but-unconfirmed append
/// resolves as complete instead of duplicating
/// the entry.
///
/// A6f-2: the provider-management layer
/// (`crate::manage`) calls this gate unchanged
/// inside its own closure and layers its
/// management validation (duplicate names
/// against the effective provider list) over
/// the block this gate produces — the gate
/// itself gains no name check, and its
/// no-name-check behavior stays pinned by the
/// A6a matrix exactly as before. Widened to
/// `pub` in A7c for the same crate-boundary
/// reason as `AppendGate` above, and restored
/// to `pub(crate)` with it in A7d.
pub(crate) fn append_gate(
    provider: &Provider,
) -> impl FnOnce(Option<&str>) -> Result<String, AppendGate> + '_ {
    move |current| {
        let Some(text) = current else {
            return Err(AppendGate::Ineligible);
        };
        let Ok(value) = toml::from_str::<toml::Value>(text) else {
            return Err(AppendGate::Ineligible);
        };
        if provider_entry_present(&value, provider) {
            return Err(AppendGate::AlreadyPresent);
        }
        let mut providers_seen = false;
        for line in text.lines() {
            let t = line.trim_start();
            if !t.starts_with('[') {
                continue;
            }
            if t.starts_with("[[providers]]") {
                providers_seen = true;
                continue;
            }
            if !providers_seen && is_gevcard_header_line(t) {
                continue;
            }
            return Err(AppendGate::Ineligible);
        }
        Ok(provider_block(provider))
    }
}

/// Append a provider to `ai.toml` as a new
/// `[[providers]]` entry, with the full outcome
/// distinction (A6c-3): the gate's ineligibility
/// verdict, the already-committed resolution,
/// and typed persistence failures are three
/// different answers.
///
/// The write is the persistence mechanism's
/// atomic append-by-replacement (amendment 1):
/// the original bytes are re-read inside the
/// sidecar lock, the unchanged gate judges
/// *those* bytes, and the committed file is the
/// original bytes plus the block, replaced
/// atomically — every original byte preserved,
/// logically append-only, and never a general
/// TOML writer. An interrupted append leaves
/// the original bytes or the original plus the
/// whole block; the torn-file wedge the
/// physical append could leave is unreachable
/// through this path. Provider definitions are
/// the strict persistence class (amendment 3):
/// the lock wait is the 2-second management
/// deadline, and a failure is reported, never
/// absorbed.
pub fn try_append_provider_to_config(path: &std::path::Path, provider: &Provider) -> AppendAttempt {
    let opts = super::persist::TransactOpts::new(Duration::from_secs(2));
    let result = super::persist::append_locked(path, &opts, append_gate(provider));
    append_attempt_from_result(result)
}

/// The mapping from the persistence mechanism's
/// result to the append's detailed outcome — a
/// separate function so the mapping itself is
/// testable by fault injection (A6d): the
/// post-commit durability arm in particular
/// cannot be staged through a real directory-
/// fsync failure on demand, but it can be driven
/// here directly, which pins that a committed
/// append is reported as the commit it is.
fn append_attempt_from_result(
    result: Result<
        super::persist::AppendOutcome<AppendGate>,
        super::persist::PersistError<std::convert::Infallible>,
    >,
) -> AppendAttempt {
    use super::persist::{AppendOutcome as PersistAppendOutcome, PersistError};
    match result {
        Ok(PersistAppendOutcome::Appended) => AppendAttempt::Appended {
            durability_uncertain: false,
        },
        Ok(PersistAppendOutcome::Refused(AppendGate::Ineligible)) => AppendAttempt::Ineligible,
        Ok(PersistAppendOutcome::Refused(AppendGate::AlreadyPresent)) => {
            AppendAttempt::AlreadyCommitted
        }
        // The replace committed — the entry IS in
        // the file; only the durability
        // confirmation failed. Reported as the
        // commit it is (amendment 5), and any
        // retry resolves as AlreadyCommitted at
        // the gate rather than duplicating.
        Err(PersistError::PostCommitDurability(_)) => AppendAttempt::Appended {
            durability_uncertain: true,
        },
        // Non-UTF-8 contents are a property of
        // the file's contents, like unparseable
        // TOML: the gate's family, not an I/O
        // failure. (The physical append folded
        // this into FellBack through
        // `read_to_string` in the same way.)
        Err(PersistError::MalformedContent) => AppendAttempt::Ineligible,
        Err(PersistError::LockUnavailable(e)) => {
            AppendAttempt::Failed(AppendFailure::LockUnavailable(e))
        }
        Err(PersistError::LockContended) => AppendAttempt::Failed(AppendFailure::LockContended),
        Err(PersistError::ReadFailed(e)) => AppendAttempt::Failed(AppendFailure::ReadFailed(e)),
        Err(PersistError::PreCommit(e)) => AppendAttempt::Failed(AppendFailure::PreCommit(e)),
        Err(PersistError::Aborted(never)) => match never {},
    }
}

/// Append a provider to `ai.toml` — the
/// two-verdict compatibility surface over
/// [`try_append_provider_to_config`]: an append
/// that landed (including one already committed
/// by a previous attempt) is `Appended`; a gate
/// refusal and a persistence failure both fold
/// into `FellBack`, as they did when the
/// physical append could not tell them apart.
/// New callers use the detailed attempt.
pub fn append_provider_to_config(path: &std::path::Path, provider: &Provider) -> AppendOutcome {
    match try_append_provider_to_config(path, provider) {
        AppendAttempt::Appended { .. } | AppendAttempt::AlreadyCommitted => AppendOutcome::Appended,
        AppendAttempt::Ineligible | AppendAttempt::Failed(_) => AppendOutcome::FellBack,
    }
}

/// One entry of a provider's `GET /models` list, as the
/// panel's switcher shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    /// The model's context length, when the provider
    /// reports one (OpenRouter's `context_length`, or
    /// Groq's `context_window` — see [`parse_models`]).
    pub context_length: Option<u64>,
    /// Vision input, when the provider reports modality
    /// information (OpenRouter's
    /// `architecture.input_modalities`): `Some(true)`
    /// when `image` is among the inputs, `Some(false)`
    /// when modalities are reported without it, `None`
    /// when the provider reports nothing. Never
    /// inferred from the model id.
    pub vision: Option<bool>,
    /// Tool use, when the provider reports
    /// `supported_parameters` (OpenRouter):
    /// `Some(true)` when `tools` is listed,
    /// `Some(false)` when parameters are reported
    /// without it, `None` when unreported.
    pub tools: Option<bool>,
    /// Zero-priced, or a `:free` slug: shown with a
    /// FREE tag in the switcher.
    pub free: bool,
}

/// A context length as both hosts' model lists show
/// it: `262k ctx`, `1M ctx`, `128 ctx`. One shared
/// rule (it lived in the editor's switcher first) so
/// the CLI picker and the editor can never drift
/// into different formats: exact millions collapse
/// to `M`, anything at least a thousand collapses
/// to whole `k` (integer division — 262144 is
/// `262k ctx`), smaller values print raw.
pub fn format_context_length(n: u64) -> String {
    if n >= 1_000_000 && n % 1_000_000 == 0 {
        format!("{}M ctx", n / 1_000_000)
    } else if n >= 1_000 {
        format!("{}k ctx", n / 1_000)
    } else {
        format!("{n} ctx")
    }
}

impl ModelInfo {
    /// The capability annotation both hosts append to
    /// a model row — `128k ctx · vision · tools` —
    /// built from what the provider REPORTED, or
    /// `None` when nothing displayable was reported
    /// (the row then renders exactly as it did before
    /// capabilities existed). Only positive reports
    /// render: a `Some(false)` vision/tools is a known
    /// absence, shown by omitting the word, exactly
    /// like an unreported one.
    pub fn capability_annotation(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(ctx) = self.context_length {
            parts.push(format_context_length(ctx));
        }
        if self.vision == Some(true) {
            parts.push("vision".to_string());
        }
        if self.tools == Some(true) {
            parts.push("tools".to_string());
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" · "))
        }
    }
}

/// Parse an OpenAI-shaped `GET /models` response body.
/// Per-entry tolerant: entries without a usable id are
/// skipped; a body without a `data` array is an error.
/// Capability fields are read per-field tolerantly the
/// same way (see [`ModelInfo`]): the bare OpenAI shape
/// reports none of them, OpenRouter reports all three,
/// Groq reports context only — anything unrecognised
/// stays `None`, never guessed.
pub fn parse_models(body: &str) -> Result<Vec<ModelInfo>, String> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| format!("the model list was not valid JSON ({e})"))?;
    let data = value
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| "the model list had no data array".to_string())?;
    let mut out = Vec::new();
    for entry in data {
        let Some(id) = entry
            .get("id")
            .and_then(|i| i.as_str())
            .filter(|s| !s.trim().is_empty())
        else {
            continue;
        };
        let zero_priced = |key: &str| {
            entry
                .pointer(&format!("/pricing/{key}"))
                .and_then(|p| p.as_str())
                .and_then(|s| s.parse::<f64>().ok())
                .is_some_and(|v| v == 0.0)
        };
        // Capabilities, each read tolerantly: a field
        // of an unexpected shape yields None for THAT
        // field and never costs the model its row.
        // Context: the first USABLE number wins —
        // OpenRouter's `context_length`, then Groq's
        // `context_window`.
        let context_length = entry
            .get("context_length")
            .and_then(|c| c.as_u64())
            .or_else(|| entry.get("context_window").and_then(|c| c.as_u64()));
        // A reported list answers the question either
        // way (Some(true/false)); an absent or
        // misshapen one leaves it unreported (None).
        let listed = |pointer: &str, needle: &str| -> Option<bool> {
            entry
                .pointer(pointer)
                .and_then(|v| v.as_array())
                .map(|items| items.iter().any(|i| i.as_str() == Some(needle)))
        };
        out.push(ModelInfo {
            id: id.to_string(),
            context_length,
            vision: listed("/architecture/input_modalities", "image"),
            tools: listed("/supported_parameters", "tools"),
            free: id.ends_with(":free") || (zero_priced("prompt") && zero_priced("completion")),
        });
    }
    Ok(out)
}

/// Fetch a provider's model list on a worker thread
/// (`GET {base_url}/models`, OpenAI-shaped); the result
/// arrives on `tx`. The viewer never blocks on it.
pub fn spawn_models(
    base_url: String,
    key: Option<String>,
    tx: Sender<Result<Vec<ModelInfo>, String>>,
) {
    std::thread::spawn(move || {
        let _ = tx.send(list_models(&base_url, key.as_deref()));
    });
}

/// `spawn_models` for a stored-auth provider
/// (A6e-E4): the fetch runs under the stored-auth
/// transport discipline (redirects not followed —
/// see [`list_models_stored`]).
pub fn spawn_models_stored(
    base_url: String,
    key: Option<String>,
    tx: Sender<Result<Vec<ModelInfo>, String>>,
) {
    std::thread::spawn(move || {
        let _ = tx.send(list_models_stored(&base_url, key.as_deref()));
    });
}

/// Fetch a provider's model list, blocking
/// (`GET {base_url}/models`, OpenAI-shaped). The
/// blocking model-discovery entry point (A6b):
/// interactive hosts use `spawn_models` — this same
/// fetch on a worker thread — while a batch host
/// (the future standalone CLI) calls this directly.
pub fn list_models(base_url: &str, key: Option<&str>) -> Result<Vec<ModelInfo>, String> {
    list_models_impl(base_url, key, false)
}

/// Fetch a stored-auth provider's model list
/// (A6e-E4): the discovery path carries the
/// credential too, so it runs under the same
/// redirect discipline as chat completion —
/// redirects are not followed at all (see
/// `run_stream`'s note): a redirect response
/// surfaces as the error it is, and neither the
/// credential nor anything else reaches a second
/// origin.
pub fn list_models_stored(
    base_url: &str,
    key: Option<&str>,
) -> Result<Vec<ModelInfo>, String> {
    list_models_impl(base_url, key, true)
}

/// A model-discovery failure with its HTTP
/// status kept beside the user-worded message:
/// [`list_models`] surfaces only the message
/// (its established contract), while
/// [`test_connection`] needs the status to tell
/// an endpoint that does not implement `/models`
/// (404/405 — a capability fact, not a failure)
/// from one that answered with an error.
struct ModelsFetchError {
    status: Option<u16>,
    message: String,
}

fn list_models_impl(
    base_url: &str,
    key: Option<&str>,
    stored_auth: bool,
) -> Result<Vec<ModelInfo>, String> {
    list_models_status(base_url, key, stored_auth).map_err(|e| e.message)
}

fn list_models_status(
    base_url: &str,
    key: Option<&str>,
    stored_auth: bool,
) -> Result<Vec<ModelInfo>, ModelsFetchError> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(60)))
        .http_status_as_error(false)
        .max_redirects(if stored_auth { 0 } else { 10 })
        .build()
        .new_agent();
    let mut req = agent
        .get(&url)
        .header("HTTP-Referer", "https://github.com/black-ether/gev")
        .header("X-Title", "gev");
    if let Some(key) = key {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut resp = req.call().map_err(|e| ModelsFetchError {
        status: None,
        message: friendly_transport_error(&e),
    })?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(ModelsFetchError {
            status: Some(status),
            message: http_error_message(status, &text),
        });
    }
    parse_models(&text).map_err(|message| ModelsFetchError {
        status: Some(status),
        message,
    })
}

/// The models step of a connection test
/// ([`test_connection`]): discovery is reported
/// separately from chat because the two fail
/// independently — an endpoint may not implement
/// `/models` at all while answering chat fine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelsStep {
    /// `GET /models` answered 2xx with a parseable
    /// list; the count is how many models it
    /// named.
    Ok { count: usize },
    /// The endpoint answered 404 or 405: it does
    /// not implement model discovery. A capability
    /// fact, not a failure — chat may still work.
    Unsupported,
    /// Discovery was attempted and failed (any
    /// other HTTP status, a transport error, or
    /// an unparseable list); the message is the
    /// discovery fetch's own user-worded error.
    Failed(String),
}

/// The chat step of a connection test
/// ([`test_connection`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatStep {
    /// The provider names no model, so no chat
    /// request was attempted: there is nothing to
    /// send a completion to. No charge can have
    /// been incurred.
    NotRunNoModel,
    /// The minimal chat completion completed.
    Ok,
    /// The chat request was attempted and failed;
    /// the message is the request path's own
    /// user-worded error (which never contains
    /// the key).
    Failed(String),
}

/// The result of [`test_connection`]: the two
/// steps reported separately (D5), never folded
/// into one verdict — a host presents them as
/// they are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionReport {
    pub models: ModelsStep,
    pub chat: ChatStep,
    /// Whether the chat step ran. **The chat step
    /// sends a real (minimal) chat completion and
    /// can incur provider charges**; this field
    /// records after the fact what the operation's
    /// contract states before it: a host must
    /// disclose the possibly-billable step before
    /// invoking [`test_connection`], and can use
    /// this field to confirm whether it ran.
    pub chat_attempted: bool,
}

impl ConnectionReport {
    /// Whether the provider can actually be
    /// chatted with — the chat step is the usable
    /// signal (D5): a provider whose discovery
    /// fails but whose chat answers is usable,
    /// and one whose discovery works but whose
    /// chat fails is not.
    pub fn usable(&self) -> bool {
        matches!(self.chat, ChatStep::Ok)
    }

    /// Whether the usable verdict carries the
    /// discovery caveat: chat works, model
    /// discovery did not answer — the host notes
    /// that the model list could not be verified.
    pub fn discovery_caveat(&self) -> bool {
        self.usable() && !matches!(self.models, ModelsStep::Ok { .. })
    }
}

/// Test a provider definition end to end (A6f-2,
/// D5): two separately reported steps over the
/// engine's existing transport primitives — the
/// model-discovery fetch ([`list_models`]'s own
/// implementation) and one minimal chat
/// completion through the real request path
/// ([`spawn_request`] over [`build_request_body`]'s
/// body). It is an engine operation beside
/// `list_models`, deliberately **not** a Session
/// method: no conversation is created, nothing
/// is written to the research log, and no state
/// changes.
///
/// **Billing disclosure (part of this
/// operation's contract):** the chat step sends
/// a real one-message chat completion to the
/// provider's configured model and **can incur
/// provider charges** (a few tokens). A host
/// must disclose that before invoking this
/// operation; [`ConnectionReport::chat_attempted`]
/// records whether the step ran. The step runs
/// only when the provider names a model.
///
/// Key discipline (the E4 rules, preserved): the
/// caller resolves the key through the A6d/A6e
/// resolution path ([`resolve_provider_key_live`])
/// — which is where stored credentials are
/// origin-bound and non-HTTPS destinations
/// refused — and hands the resolved value in,
/// exactly as with [`list_models`]; this
/// operation resolves nothing itself. The key
/// travels only in the transports' `Authorization`
/// header: a stored-auth provider's requests run
/// under the stored-auth redirect discipline
/// (redirects not followed, on both steps), and
/// no step's outcome carries the key — the
/// report's strings are the transports' own
/// error wordings, which never contain it.
pub fn test_connection(provider: &Provider, key: Option<&str>) -> ConnectionReport {
    let stored_auth = provider.auth == AuthMethod::Stored;
    let models = match list_models_status(&provider.base_url, key, stored_auth) {
        Ok(models) => ModelsStep::Ok {
            count: models.len(),
        },
        Err(e) => match e.status {
            Some(404) | Some(405) => ModelsStep::Unsupported,
            _ => ModelsStep::Failed(e.message),
        },
    };
    let chat = if provider.model.trim().is_empty() {
        ChatStep::NotRunNoModel
    } else {
        test_chat_step(provider, key)
    };
    ConnectionReport {
        chat_attempted: !matches!(chat, ChatStep::NotRunNoModel),
        models,
        chat,
    }
}

/// The chat step: one minimal completion ("ping")
/// through the real request spawn, awaited on
/// this thread with a bounded wait. Token and
/// reasoning events are drained; the terminal
/// event decides. On timeout the request is
/// cancelled and reported failed — the worker's
/// own sends tolerate the dropped receiver, so
/// abandoning it is safe.
fn test_chat_step(provider: &Provider, key: Option<&str>) -> ChatStep {
    let cfg = config_for(provider, None, "", ContextPolicy::View);
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    spawn_request(
        cfg,
        key.map(str::to_string),
        vec![ChatMessage::user("ping".to_string())],
        tx,
        cancel.clone(),
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(75);
    loop {
        let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            return ChatStep::Failed(
                "the provider did not answer the test message within 75 seconds".to_string(),
            );
        };
        match rx.recv_timeout(remaining) {
            Ok(AiEvent::Done { .. }) => return ChatStep::Ok,
            Ok(AiEvent::Error(message)) => return ChatStep::Failed(message),
            Ok(AiEvent::Token(_)) | Ok(AiEvent::Reasoning(_)) => continue,
            Err(_) => {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                return ChatStep::Failed(
                    "the provider did not answer the test message within 75 seconds".to_string(),
                );
            }
        }
    }
}

/// Why a credential store could not produce a
/// credential (A6d): the D1 decision record's four
/// failure classes, distinct by construction — a
/// *missing* credential and a *broken store* are
/// different facts and surface differently, never
/// as one undifferentiated "no key".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    /// No credential exists under the reference.
    Absent,
    /// The store itself could not be reached (no
    /// backend installed, the service is down, the
    /// store file is unreadable).
    Unavailable,
    /// The store refused access (OS denial, a
    /// locked keyring the user would not unlock).
    Denied,
    /// The user cancelled the store's
    /// authentication prompt.
    Cancelled,
    /// The stored data is malformed, unparseable
    /// or untrustworthy (A6e-E4: the store
    /// boundary's integrity class, exposed at
    /// this resolver-facing shape at last — a
    /// corrupt store is never reported as a
    /// merely unavailable one).
    Integrity,
}

/// A secret value held by a credential store
/// (A6e-E1). The wrapper exists so the value's
/// formatting is controlled everywhere it can
/// appear: there is deliberately **no derived
/// `Debug`** — the hand-written impl prints a
/// redaction marker, never the value — and no
/// `Display`. The only ways to reach the value
/// are the explicit accessors, which exist for
/// the store backends and the resolver.
#[derive(Clone, PartialEq, Eq)]
pub struct CredentialSecret(String);

impl CredentialSecret {
    /// Wrap a secret value. An empty value is not
    /// a credential (the resolver already treats
    /// an empty store answer as absent), and
    /// control characters — newlines above all —
    /// have no place in a key; both are refused
    /// as store-integrity failures so a malformed
    /// value can never be stored or read back as
    /// if it were a credential.
    pub fn new(value: impl Into<String>) -> Result<CredentialSecret, CredentialError> {
        let value = value.into();
        if value.is_empty() || value.chars().any(|c| c.is_control()) {
            return Err(CredentialError::Integrity);
        }
        Ok(CredentialSecret(value))
    }

    /// The secret value, for the backend writing
    /// it or the resolver dispatching with it.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume the wrapper and return the value
    /// (the resolver's hand-off shape).
    pub fn into_string(self) -> String {
        self.0
    }
}

impl std::fmt::Debug for CredentialSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CredentialSecret([redacted])")
    }
}

/// One stored credential (A6e-E1): the secret
/// plus the endpoint origin it is bound to (the
/// endpoint-origin binding from the D1 record).
/// Both backends store this same logical record
/// — the file backend as a TOML entry, the
/// keyring backend (E2) as an opaque envelope
/// string — so the contract suite exercises one
/// shape. `Debug` is hand-written: the origin is
/// not a secret and prints; the secret never
/// does (it defers to [`CredentialSecret`]'s
/// redacted impl).
#[derive(Clone, PartialEq, Eq)]
pub struct CredentialEnvelope {
    origin: String,
    secret: CredentialSecret,
}

impl CredentialEnvelope {
    /// Build an envelope from its parts. The
    /// origin must be a non-empty, control-free
    /// string (at resolution it is parsed through
    /// the same origin parser as the provider's
    /// current endpoint — see `endpoint_origin` —
    /// and the two origins must be equal); the
    /// secret must satisfy
    /// [`CredentialSecret::new`]. Violations are
    /// store-integrity failures.
    pub fn new(
        origin: impl Into<String>,
        secret: impl Into<String>,
    ) -> Result<Self, CredentialError> {
        let origin = origin.into();
        if origin.is_empty() || origin.chars().any(|c| c.is_control()) {
            return Err(CredentialError::Integrity);
        }
        Ok(CredentialEnvelope {
            origin,
            secret: CredentialSecret::new(secret)?,
        })
    }

    /// The bound endpoint origin.
    pub fn origin(&self) -> &str {
        &self.origin
    }

    /// The secret value's wrapper.
    pub fn secret(&self) -> &CredentialSecret {
        &self.secret
    }
}

impl std::fmt::Debug for CredentialEnvelope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CredentialEnvelope")
            .field("origin", &self.origin)
            .field("secret", &self.secret)
            .finish()
    }
}

/// Why a credential-store operation failed
/// (A6e-E1): the D1 record's four failure
/// classes — carried over from [`StoreError`] —
/// plus the store-integrity class the E1 brief
/// names. An unparseable or untrustworthy stored
/// value is an **integrity** failure, never
/// [`Absent`](CredentialError::Absent): folding
/// it into absent would invite a later flow to
/// overwrite a credential the user still has.
/// No variant carries a secret value, a stored
/// file's contents, or any payload an error
/// message could leak.
///
/// [`Absent`](CredentialError::Absent)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialError {
    /// No credential exists under the identifier.
    Absent,
    /// The store itself could not be reached
    /// (no backend, service down, I/O failure).
    Unavailable,
    /// The store refused access (OS denial).
    Denied,
    /// The user cancelled the store's
    /// authentication prompt.
    Cancelled,
    /// The stored data — or a value offered to
    /// the store — is malformed, unparseable or
    /// untrustworthy (including a store path
    /// that fails the backend's safety checks).
    Integrity,
}

impl From<StoreError> for CredentialError {
    fn from(e: StoreError) -> Self {
        match e {
            StoreError::Absent => CredentialError::Absent,
            StoreError::Unavailable => CredentialError::Unavailable,
            StoreError::Denied => CredentialError::Denied,
            StoreError::Cancelled => CredentialError::Cancelled,
            StoreError::Integrity => CredentialError::Integrity,
        }
    }
}

impl std::fmt::Display for CredentialError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            CredentialError::Absent => "no credential exists under that identifier",
            CredentialError::Unavailable => "the credential store is unavailable",
            CredentialError::Denied => "the credential store refused access",
            CredentialError::Cancelled => "the credential store prompt was cancelled",
            CredentialError::Integrity => "the credential store's data is not trustworthy",
        };
        f.write_str(text)
    }
}

impl std::error::Error for CredentialError {}

/// The outcome of a store write (A6e-E1): the
/// A6c pre-commit / post-commit distinction at
/// the store boundary. A write either fails
/// (an `Err` — nothing was committed) or
/// commits; a commit whose read-back
/// verification or durability could not be
/// confirmed is its own outcome — never
/// reported as a clean success, never folded
/// back into a failure that claims nothing was
/// written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreWriteOutcome {
    /// The write committed and read back equal
    /// under the store's lock discipline.
    Committed,
    /// The write committed, but its verification
    /// or durability could not be confirmed.
    CommittedUnconfirmed,
}

/// The outcome of a store delete (A6e-E1).
/// Deletion is **logical** deletion: the entry
/// is removed from the store's records. No
/// backend claims physical secure erasure of
/// the underlying media.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreDeleteOutcome {
    /// The entry existed and was removed; its
    /// absence read back under the lock.
    Deleted,
    /// No entry existed under the identifier;
    /// nothing was written. (The defined
    /// delete-of-absent outcome the contract
    /// pins.)
    AlreadyAbsent,
    /// The entry was removed by a commit whose
    /// verification or durability could not be
    /// confirmed.
    DeletedUnconfirmed,
}

/// The gevcard credential-store seam (A6d): the
/// resolver asks a store for the secret named by a
/// stable credential identifier (D7) and gets back
/// the value or one of the four failure classes.
/// A6e-E1 extends the seam into the full store
/// contract — envelope get, verified put, delete
/// — as additional trait methods with unavailable
/// defaults, so the A6d resolver-facing shape is
/// unchanged and a read-only double still
/// satisfies the trait. The file backend
/// (`super::gevcard`) and the keyring backend
/// (E2) implement the full contract, and both
/// run the same contract suite. Since A6e-E4 a
/// host installs the backend the persisted
/// policy selects (`gevcard::installed_store`)
/// and the live resolution
/// ([`resolve_key_live`]) reads the envelope
/// through this contract — origin binding, the
/// HTTPS rule and the integrity class all ride
/// on `get_credential`. A `stored` provider with
/// no store installed still refuses as
/// [`StoreError::Unavailable`] rather than ever
/// sending keyless. The value a store returns
/// exists only in the resolution outcome: it is
/// handed to the worker call and the logger's
/// scrub set, never into a config struct or a
/// file (see `KeyResolution`).
pub trait CredentialStore: Send + Sync {
    /// Resolve the secret stored under the stable
    /// credential identifier `credential`.
    fn resolve_credential(&self, credential: &str) -> Result<String, StoreError>;

    /// Fetch the full stored record (bound
    /// origin + secret) under the identifier.
    /// The default is a store that cannot do
    /// this: [`CredentialError::Unavailable`].
    fn get_credential(&self, credential: &str) -> Result<CredentialEnvelope, CredentialError> {
        let _ = credential;
        Err(CredentialError::Unavailable)
    }

    /// Store (or replace) the record under the
    /// identifier, verified before success is
    /// reported (see [`StoreWriteOutcome`]). The
    /// default is a store that cannot do this:
    /// [`CredentialError::Unavailable`].
    fn put_credential(
        &self,
        credential: &str,
        envelope: &CredentialEnvelope,
    ) -> Result<StoreWriteOutcome, CredentialError> {
        let _ = (credential, envelope);
        Err(CredentialError::Unavailable)
    }

    /// Logically delete the record under the
    /// identifier (see [`StoreDeleteOutcome`]).
    /// The default is a store that cannot do
    /// this: [`CredentialError::Unavailable`].
    fn delete_credential(&self, credential: &str) -> Result<StoreDeleteOutcome, CredentialError> {
        let _ = credential;
        Err(CredentialError::Unavailable)
    }
}

/// The outcome of resolving one provider's key
/// (A6d): the resolver's dispatch on the auth
/// method (D3 — exactly one source is consulted,
/// never a chain). The classes keep the facts the
/// refusal surfaces and the setup notices must
/// distinguish: keyless-by-design is not a missing
/// credential, and a store failure is not an
/// absent credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyResolution {
    /// A key value was resolved. This variant is
    /// the only place a secret value exists in the
    /// resolution surface.
    Key(String),
    /// The method is `none`: no key is sent, by
    /// design.
    NoKey,
    /// The `env` method's variable is unset or
    /// empty: the credential the config expects is
    /// absent.
    Missing,
    /// The `stored` method's reference names no
    /// credential in the store (including a store
    /// that answered with an empty value).
    CredentialAbsent,
    /// The credential store could not be reached
    /// (no backend installed for the persisted
    /// policy, the service down, the store file
    /// unreadable).
    StoreUnavailable,
    /// The credential store refused access.
    StoreDenied,
    /// The user cancelled the store's
    /// authentication prompt.
    StoreCancelled,
    /// The stored data is malformed, unparseable
    /// or untrustworthy (A6e-E4): the store's
    /// integrity class, distinct at the resolver
    /// boundary at last — never folded into
    /// `StoreUnavailable` (the E1 interim fold,
    /// retired here).
    StoreIntegrity,
    /// The credential's bound origin (recorded
    /// in its envelope at storage time) does not
    /// match the provider's current endpoint
    /// origin (A6e-E4, D8): the credential is
    /// released only to the origin it was bound
    /// to, so a re-pointed endpoint — hand-edited
    /// or otherwise — cannot draw it. Distinct
    /// from absence: the credential exists, and
    /// is being withheld.
    OriginMismatch,
    /// The provider's endpoint is not an HTTPS
    /// origin and is not a loopback HTTP origin
    /// (A6e-E4): a stored credential is released
    /// only to HTTPS destinations, loopback HTTP
    /// (localhost / 127.0.0.0/8 / ::1) excepted.
    /// Never a silent send, never a downgrade to
    /// keyless.
    InsecureDestination,
}

impl KeyResolution {
    /// The resolved key value, when there is one.
    pub fn key(&self) -> Option<&str> {
        match self {
            KeyResolution::Key(value) => Some(value),
            _ => None,
        }
    }

    /// The resolved key value, owned.
    pub fn into_key(self) -> Option<String> {
        match self {
            KeyResolution::Key(value) => Some(value),
            _ => None,
        }
    }
}

/// The one dispatch (D3): consult exactly the
/// source the method names. `env` reads the named
/// variable at call time, as it always has; `none`
/// never consults anything; `stored` asks the
/// store for the referenced credential — and with
/// no store installed (this stage) reports the
/// store unavailable, so a stored provider's send
/// refuses explicitly instead of going out keyless
/// or borrowing the env variable its definition
/// happens to also carry.
fn resolve_method(
    auth: AuthMethod,
    api_key_env: &str,
    credential: &str,
    store: Option<&dyn CredentialStore>,
) -> KeyResolution {
    match auth {
        AuthMethod::None => KeyResolution::NoKey,
        AuthMethod::Env => match std::env::var(api_key_env) {
            Ok(value) => {
                let value = value.trim().to_string();
                if value.is_empty() {
                    KeyResolution::Missing
                } else {
                    KeyResolution::Key(value)
                }
            }
            Err(_) => KeyResolution::Missing,
        },
        AuthMethod::Stored => {
            let Some(store) = store else {
                return KeyResolution::StoreUnavailable;
            };
            match store.resolve_credential(credential) {
                Ok(value) => {
                    let value = value.trim().to_string();
                    if value.is_empty() {
                        KeyResolution::CredentialAbsent
                    } else {
                        KeyResolution::Key(value)
                    }
                }
                Err(StoreError::Absent) => KeyResolution::CredentialAbsent,
                Err(StoreError::Unavailable) => KeyResolution::StoreUnavailable,
                Err(StoreError::Denied) => KeyResolution::StoreDenied,
                Err(StoreError::Cancelled) => KeyResolution::StoreCancelled,
                Err(StoreError::Integrity) => KeyResolution::StoreIntegrity,
            }
        }
    }
}

/// Resolve a config's key against an optional
/// credential store (A6d): the full outcome, for
/// callers that must tell the classes apart. This
/// is the A6d read shape — the store is asked
/// through its resolver-facing read
/// (`resolve_credential`) and no destination
/// validation happens here. The live send path
/// (A6e-E4) uses [`resolve_key_live`], which adds
/// the envelope read, origin binding and the
/// HTTPS rule for `stored`.
pub fn resolve_key_with_store(
    cfg: &AiConfig,
    store: Option<&dyn CredentialStore>,
) -> KeyResolution {
    resolve_method(cfg.auth, &cfg.api_key_env, &cfg.credential, store)
}

/// Resolve a provider's key against an optional
/// credential store (A6d): `resolve_key_with_store`
/// for a bare provider (the model-list fetch
/// resolves the key before any config exists).
pub fn resolve_provider_key_with_store(
    provider: &Provider,
    store: Option<&dyn CredentialStore>,
) -> KeyResolution {
    resolve_method(
        provider.auth,
        &provider.api_key_env,
        &provider.credential,
        store,
    )
}

/// Resolve a config's key with no credential
/// store: the full outcome of
/// `resolve_key_with_store` with no store. A
/// host that has installed the store selected by
/// the persisted policy (A6e-E4) resolves through
/// [`resolve_key_live`] instead.
pub fn resolve_key_outcome(cfg: &AiConfig) -> KeyResolution {
    resolve_key_with_store(cfg, None)
}

/// Read the API key the config's method provides,
/// at send time. `None` whenever resolution yields
/// no key — the config wants none, the env variable
/// is unset/empty, or a `stored` credential cannot
/// be resolved (in this stage: no store exists).
/// Callers that must tell those apart use
/// `resolve_key_outcome`.
pub fn resolve_key(cfg: &AiConfig) -> Option<String> {
    resolve_key_outcome(cfg).into_key()
}

/// `resolve_key` for a bare provider (the model-list
/// fetch resolves the key before any config exists).
pub fn resolve_provider_key(provider: &Provider) -> Option<String> {
    resolve_provider_key_with_store(provider, None).into_key()
}

/// An endpoint origin (A6e-E4, D8): scheme + host
/// + effective port, the unit a stored credential
/// is bound to. Parsed from a provider `base_url`
/// (which may carry a path — the path is not part
/// of the origin) or from an envelope's recorded
/// origin, through this one parser, so storage
/// and resolution normalize identically: the
/// scheme and host are lowercased, an explicit
/// default port and an absent port are the same
/// origin, and IPv6 hosts compare unbracketed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndpointOrigin {
    /// `http` or `https` (lowercased).
    pub scheme: String,
    /// The host, lowercased; an IPv6 literal
    /// without its brackets.
    pub host: String,
    /// The effective port: the explicit port, or
    /// the scheme's default.
    pub port: u16,
}

impl EndpointOrigin {
    /// Whether the origin is a loopback service:
    /// `localhost`, any 127.0.0.0/8 address, or
    /// ::1 — the local-stub and local-model-server
    /// case the HTTPS rule excepts.
    pub fn is_loopback(&self) -> bool {
        if self.host == "::1" {
            return true;
        }
        if self.host == "localhost" || self.host == "localhost." {
            return true;
        }
        // 127.0.0.0/8: a dotted quad whose first
        // octet is 127.
        let mut parts = self.host.split('.');
        let first: Option<u8> = parts.next().and_then(|p| p.parse().ok());
        if first == Some(127) {
            let rest: Vec<Option<u8>> = parts.map(|p| p.parse().ok()).collect();
            return rest.len() == 3 && rest.iter().all(|o| o.is_some());
        }
        false
    }

    /// The canonical string form, the shape a
    /// setup flow records as an envelope's bound
    /// origin: `scheme://host:port`, the port
    /// always explicit, an IPv6 host bracketed.
    pub fn canonical(&self) -> String {
        if self.host.contains(':') {
            format!("{}://[{}]:{}", self.scheme, self.host, self.port)
        } else {
            format!("{}://{}:{}", self.scheme, self.host, self.port)
        }
    }
}

/// Parse an endpoint origin out of a URL (a
/// provider `base_url`, or an envelope's recorded
/// origin). `None` when the value has no
/// `scheme://authority` head, an empty host, or a
/// port that does not parse — a value whose
/// origin cannot be established can never be
/// proven to match a bound origin.
pub fn endpoint_origin(url: &str) -> Option<EndpointOrigin> {
    let (scheme, rest) = url.trim().split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .filter(|a| !a.is_empty())?;
    // Any userinfo is not part of the origin.
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
        let (host, tail) = v6.split_once(']')?;
        let port = match tail.strip_prefix(':') {
            Some(p) => Some(p.parse::<u16>().ok()?),
            None if tail.is_empty() => None,
            None => return None,
        };
        (host.to_ascii_lowercase(), port)
    } else if authority.contains(':') {
        // A non-bracketed authority with a colon
        // carries a port; a port that is not a
        // number is not an origin.
        let (host, p) = authority.rsplit_once(':')?;
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        (host.to_ascii_lowercase(), Some(p.parse::<u16>().ok()?))
    } else {
        (authority.to_ascii_lowercase(), None)
    };
    if host.is_empty() {
        return None;
    }
    let port = port.unwrap_or(if scheme == "https" { 443 } else { 80 });
    Some(EndpointOrigin {
        scheme,
        host,
        port,
    })
}

/// Validate a stored credential's destination
/// (A6e-E4): the HTTPS rule on the destination
/// itself, then origin binding against the
/// envelope's recorded origin. Runs once per
/// request, on the origin the request will
/// actually go to.
fn validate_stored_destination(
    base_url: &str,
    bound_origin: &str,
) -> Result<(), KeyResolution> {
    let Some(dest) = endpoint_origin(base_url) else {
        // The destination's origin cannot even be
        // established: binding cannot be proven,
        // which is a mismatch, not a pass.
        return Err(KeyResolution::OriginMismatch);
    };
    if dest.scheme != "https" && !dest.is_loopback() {
        return Err(KeyResolution::InsecureDestination);
    }
    let Some(bound) = endpoint_origin(bound_origin) else {
        return Err(KeyResolution::OriginMismatch);
    };
    if bound != dest {
        return Err(KeyResolution::OriginMismatch);
    }
    Ok(())
}

/// The live stored resolution (A6e-E4): read the
/// credential's envelope from the store exactly
/// once, validate its destination (origin
/// binding, then the HTTPS rule — see
/// `validate_stored_destination`), and release
/// the secret. The caller registers the returned
/// value with the logger's redaction set and
/// dispatches with that same value; nothing here
/// re-reads the store.
fn resolve_stored_live(
    credential: &str,
    base_url: &str,
    store: &dyn CredentialStore,
) -> KeyResolution {
    let envelope = match store.get_credential(credential) {
        Ok(envelope) => envelope,
        Err(CredentialError::Absent) => return KeyResolution::CredentialAbsent,
        Err(CredentialError::Unavailable) => return KeyResolution::StoreUnavailable,
        Err(CredentialError::Denied) => return KeyResolution::StoreDenied,
        Err(CredentialError::Cancelled) => return KeyResolution::StoreCancelled,
        Err(CredentialError::Integrity) => return KeyResolution::StoreIntegrity,
    };
    if let Err(outcome) = validate_stored_destination(base_url, envelope.origin()) {
        return outcome;
    }
    let value = envelope.secret().as_str().trim().to_string();
    if value.is_empty() {
        return KeyResolution::CredentialAbsent;
    }
    KeyResolution::Key(value)
}

/// Resolve a config's key through the installed
/// store (A6e-E4): the resolution the live send
/// path uses. `env` and `none` behave exactly as
/// the A6d dispatch (`resolve_key_with_store`);
/// `stored` goes through the envelope read with
/// destination validation
/// ([`resolve_stored_live`]) — and with no store
/// installed reports `StoreUnavailable`, never a
/// keyless send and never another method.
pub fn resolve_key_live(
    cfg: &AiConfig,
    store: Option<&dyn CredentialStore>,
) -> KeyResolution {
    match cfg.auth {
        AuthMethod::Stored => match store {
            Some(store) => resolve_stored_live(&cfg.credential, &cfg.base_url, store),
            None => KeyResolution::StoreUnavailable,
        },
        _ => resolve_method(cfg.auth, &cfg.api_key_env, &cfg.credential, store),
    }
}

/// [`resolve_key_live`] for a bare provider (the
/// model-list fetch resolves the key before any
/// config exists).
pub fn resolve_provider_key_live(
    provider: &Provider,
    store: Option<&dyn CredentialStore>,
) -> KeyResolution {
    match provider.auth {
        AuthMethod::Stored => match store {
            Some(store) => {
                resolve_stored_live(&provider.credential, &provider.base_url, store)
            }
            None => KeyResolution::StoreUnavailable,
        },
        _ => resolve_method(
            provider.auth,
            &provider.api_key_env,
            &provider.credential,
            store,
        ),
    }
}

/// One chat message in the API conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: &'static str,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: String) -> ChatMessage {
        ChatMessage {
            role: "system",
            content,
        }
    }
    pub fn user(content: String) -> ChatMessage {
        ChatMessage {
            role: "user",
            content,
        }
    }
    pub fn assistant(content: String) -> ChatMessage {
        ChatMessage {
            role: "assistant",
            content,
        }
    }
}

/// A fetch request parsed out of a completed assistant
/// reply (the NEED protocol).
#[derive(Debug, Clone, PartialEq)]
pub enum Need {
    Lines(usize, usize),
    Section(String),
    Find(String),
}

/// Parse the first `NEED:` line of a reply, if any. The
/// scan covers the whole reply; a reply containing a
/// NEED line is a request, not a final answer. Malformed
/// lines yield `None` (the reply is then shown as-is).
pub fn parse_need(reply: &str) -> Option<Need> {
    for line in reply.lines() {
        let Some(rest) = line.trim_start().strip_prefix("NEED:") else {
            continue;
        };
        let rest = rest.trim();
        if let Some(arg) = rest.strip_prefix("lines") {
            let arg = arg.trim().trim_matches('"');
            let (a, b) = match arg.split_once('-') {
                Some((a, b)) => (a.trim().parse().ok()?, b.trim().parse().ok()?),
                None => {
                    let a: usize = arg.parse().ok()?;
                    (a, a)
                }
            };
            if a == 0 || b == 0 {
                return None;
            }
            return Some(Need::Lines(a, b));
        }
        if let Some(arg) = rest.strip_prefix("section") {
            let name = unquote(arg);
            if !name.is_empty() {
                return Some(Need::Section(name));
            }
            return None;
        }
        if let Some(arg) = rest.strip_prefix("find") {
            let term = unquote(arg);
            if !term.is_empty() {
                return Some(Need::Find(term));
            }
            return None;
        }
        return None;
    }
    None
}

/// Strip one layer of surrounding double quotes (the
/// protocol's spelling), else take the text as-is.
fn unquote(arg: &str) -> String {
    let arg = arg.trim();
    if arg.len() >= 2 && arg.starts_with('"') && arg.ends_with('"') {
        arg[1..arg.len() - 1].to_string()
    } else {
        arg.to_string()
    }
}

/// Provider usage facts from a completed response.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cost: Option<f64>,
    /// The provider's usage object verbatim, as
    /// received (cache/reasoning token details and
    /// all); the research logger records and sums
    /// from this. `None` when the provider sent no
    /// usage (or in hand-built values, e.g. tests).
    pub raw: Option<serde_json::Value>,
}

impl Usage {
    /// The muted line under an answer: `· 1,234 in /
    /// 567 out · $0.0040`, with the parts that exist.
    pub fn line(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let (Some(i), Some(o)) = (self.prompt_tokens, self.completion_tokens) {
            parts.push(format!(
                "{} in / {} out",
                group_thousands(i),
                group_thousands(o)
            ));
        } else if let Some(t) = self.prompt_tokens.or(self.completion_tokens) {
            parts.push(format!("{} tokens", group_thousands(t)));
        }
        if let Some(c) = self.cost {
            parts.push(format!("${c:.4}"));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!("· {}", parts.join(" · "))
        }
    }
}

fn group_thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Events from the worker thread to the event loop.
#[derive(Debug, Clone, PartialEq)]
pub enum AiEvent {
    /// A chunk of the model's thinking.
    Reasoning(String),
    /// A chunk of the answer text.
    Token(String),
    /// The stream completed.
    Done { usage: Option<Usage> },
    /// The request failed; the string is user-facing and
    /// never contains the key or the Authorization header.
    Error(String),
}

/// The exact request body a chat request sends, as a
/// JSON value: the model, the messages, and gev's
/// fixed streaming ask. One builder for the wire and
/// the research logger, so both see the same request
/// (see `request_body_bytes`).
///
/// The body never carries OpenRouter's
/// usage-accounting extension
/// (`"usage": { "include": true }`): it is not a
/// standard OpenAI property and strict providers
/// reject the whole request over the unknown
/// top-level property (Groq: HTTP 400, "property
/// 'usage' is unsupported" — Hana's repro,
/// 2026-12-08). OpenRouter returns usage and cost
/// automatically without the ask — confirmed live
/// by Jojo on Windows, 2026-12-08 — so the field
/// is dropped for every provider. The standard
/// `stream_options.include_usage` ask is unrelated
/// and goes to every provider. See the GROQ-USAGE-FIX
/// record in docs/archive/checkpoints/A8E-RECOVERY.md.
pub fn build_request_body(cfg: &AiConfig, messages: &[ChatMessage]) -> serde_json::Value {
    let msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
        .collect();
    serde_json::json!({
        "model": cfg.model,
        "messages": msgs,
        "stream": true,
        "stream_options": { "include_usage": true },
    })
}

/// The request body's exact bytes. The client sends
/// these very bytes (never a re-serialisation), so a
/// recorded copy is byte-identical to the wire.
pub fn request_body_bytes(cfg: &AiConfig, messages: &[ChatMessage]) -> Vec<u8> {
    serde_json::to_vec(&build_request_body(cfg, messages)).unwrap_or_default()
}

/// Spawn the streaming request on a worker thread.
/// Events arrive on `tx`; setting `cancel` makes the
/// worker exit promptly — within the pump poll
/// granularity, even if the provider has gone silent
/// mid-stream (PG3) — and exit silently (the caller
/// owns the cancelled UI state).
pub fn spawn_request(
    cfg: AiConfig,
    key: Option<String>,
    messages: Vec<ChatMessage>,
    tx: Sender<AiEvent>,
    cancel: Arc<AtomicBool>,
) {
    let body = request_body_bytes(&cfg, &messages);
    spawn_request_traced(cfg, key, body, tx, cancel, None);
}

/// `spawn_request` with the body already built (see
/// `request_body_bytes`) and an optional research-log
/// trace: when present, the worker records the
/// request's end (timings, verbatim usage, the
/// assembled response) before its terminal event is
/// sent, so the log's order matches the panel's.
pub fn spawn_request_traced(
    cfg: AiConfig,
    key: Option<String>,
    body: Vec<u8>,
    tx: Sender<AiEvent>,
    cancel: Arc<AtomicBool>,
    trace: Option<super::ailog::RequestTrace>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        run_request(&cfg, key.as_deref(), &body, &tx, &cancel, trace);
    })
}

/// How one request ended, as the worker observed it:
/// the facts the terminal `AiEvent` is built from and
/// the research logger records.
struct ReqOutcome {
    /// The HTTP status, when a response arrived.
    status: Option<u16>,
    /// Send → stream end (or error).
    duration_ms: u64,
    /// Send → first delta carrying reasoning or
    /// content, when one arrived.
    ttft_ms: Option<u64>,
    usage: Option<Usage>,
    /// The assembled answer text — or, for a non-2xx
    /// response, the provider's error body.
    content: String,
    /// The assembled reasoning text.
    reasoning: String,
    /// The user-facing error, when the request failed.
    error: Option<String>,
    /// The user cancelled (or the receiver went
    /// away): no terminal event is sent.
    cancelled: bool,
    /// The stream ended early: `content`/`reasoning`
    /// are what arrived before the end.
    partial: bool,
}

impl ReqOutcome {
    fn failed(
        started: std::time::Instant,
        status: Option<u16>,
        error: String,
        content: String,
    ) -> ReqOutcome {
        ReqOutcome {
            status,
            duration_ms: started.elapsed().as_millis() as u64,
            ttft_ms: None,
            usage: None,
            content,
            reasoning: String::new(),
            error: Some(error),
            cancelled: false,
            partial: false,
        }
    }

    fn cancelled(started: std::time::Instant, partial: ReqPartial) -> ReqOutcome {
        ReqOutcome {
            status: partial.status,
            duration_ms: started.elapsed().as_millis() as u64,
            ttft_ms: partial.ttft_ms,
            usage: partial.usage,
            content: partial.content,
            reasoning: partial.reasoning,
            error: None,
            cancelled: true,
            partial: true,
        }
    }
}

/// The stream state a cancellation interrupts.
#[derive(Default)]
struct ReqPartial {
    status: Option<u16>,
    ttft_ms: Option<u64>,
    usage: Option<Usage>,
    content: String,
    reasoning: String,
}

fn run_request(
    cfg: &AiConfig,
    key: Option<&str>,
    body: &[u8],
    tx: &Sender<AiEvent>,
    cancel: &AtomicBool,
    trace: Option<super::ailog::RequestTrace>,
) {
    let outcome = run_stream(cfg, key, body, tx, cancel);
    if let Some(t) = trace {
        let need_line = if outcome.error.is_none() && parse_need(&outcome.content).is_some() {
            outcome
                .content
                .lines()
                .find(|l| l.trim_start().starts_with("NEED:"))
                .map(|l| l.trim().to_string())
        } else {
            None
        };
        t.logger.request_end(super::ailog::RequestEnd {
            turn_id: t.turn_id,
            request_id: t.request_id,
            outcome: if outcome.cancelled {
                "cancelled"
            } else if outcome.error.is_some() {
                "error"
            } else {
                "completed"
            },
            status: outcome.status,
            duration_ms: outcome.duration_ms,
            time_to_first_token_ms: outcome.ttft_ms,
            usage: outcome.usage.as_ref().and_then(|u| u.raw.clone()),
            error: outcome.error.clone(),
            response: Some(super::ailog::ResponseData {
                content: outcome.content.clone(),
                reasoning: outcome.reasoning.clone(),
                need_line,
                partial: outcome.partial,
            }),
        });
    }
    if outcome.cancelled {
        return;
    }
    match outcome.error {
        Some(e) => {
            let _ = tx.send(AiEvent::Error(e));
        }
        None => {
            let _ = tx.send(AiEvent::Done {
                usage: outcome.usage,
            });
        }
    }
}

/// One raw material the pump thread (below) hands the
/// request worker: the blocking transport calls happen
/// on the pump; the worker assembles the outcome.
enum PumpEvent {
    /// Response headers arrived with a 2xx status; body
    /// lines follow.
    Response(u16),
    /// One body line, or the read error that ended the
    /// stream.
    Line(std::io::Result<String>),
    /// The send itself failed: the user-facing
    /// transport message.
    SendFailed(String),
    /// A non-2xx response: status and body text.
    ErrorBody(u16, String),
}

/// How often the request worker re-checks the cancel
/// flag while waiting for the pump: the granularity of
/// the cancellation bound (PG3). The documented
/// execution-release bound after cancellation is
/// **2 seconds** — from the cancel taking effect to
/// the worker's return, and in daemon mode to the
/// execution slot's release — regardless of provider
/// silence. Measured locally against a silent-provider
/// fixture (PG3): ~30 ms cancel-to-worker-return,
/// ~52 ms client-disconnect-to-daemon-release; the
/// bound carries the margin for loaded CI runners.
const PUMP_POLL: Duration = Duration::from_millis(25);

/// The pump thread's blocking half (PG3): build the
/// agent, send the request, and forward the raw
/// materials — response status, then body lines — to
/// the request worker. Every blocking transport call
/// lives here, so the worker never blocks on the
/// provider. When the worker goes away (cancellation),
/// the next failed send ends the pump; a provider that
/// stays silent leaves it blocked in the read until
/// data, close, or the transport's global timeout.
fn pump_request(
    cfg: &AiConfig,
    key: Option<&str>,
    body: Vec<u8>,
    pump_tx: std::sync::mpsc::Sender<PumpEvent>,
) {
    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    // Redirect discipline (A6e-E4, characterized
    // against the pinned ureq 3.1.4): the default
    // agent follows redirects (max_redirects = 10)
    // and, while ureq's `RedirectAuthHeaders::Never`
    // default withholds the Authorization header
    // from a redirected call, the follow itself
    // still transmits the request to the new
    // origin — header stripping alone is not the
    // rule Jojo set. For stored-auth requests
    // redirects are therefore disabled outright:
    // a redirect response surfaces as the error it
    // is (http_status_as_error is off), and neither
    // the credential nor the request content ever
    // reaches a second origin. Other methods keep
    // the transport's default behavior, pinned by
    // the characterization tests.
    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(600)))
        .http_status_as_error(false)
        .max_redirects(if cfg.auth == AuthMethod::Stored {
            0
        } else {
            10
        })
        .build()
        .new_agent();
    let mut req = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .header("HTTP-Referer", "https://github.com/black-ether/gev")
        .header("X-Title", "gev");
    if let Some(key) = key {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut resp = match req.send(body.as_slice()) {
        Ok(r) => r,
        Err(e) => {
            let _ = pump_tx.send(PumpEvent::SendFailed(friendly_transport_error(&e)));
            return;
        }
    };
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        let _ = pump_tx.send(PumpEvent::ErrorBody(status, text));
        return;
    }
    if pump_tx.send(PumpEvent::Response(status)).is_err() {
        return;
    }
    let reader = resp.into_body().into_reader();
    let mut lines = BufReader::new(reader).lines();
    loop {
        match lines.next() {
            Some(result) => {
                if pump_tx.send(PumpEvent::Line(result)).is_err() {
                    return;
                }
            }
            None => return,
        }
    }
}

fn run_stream(
    cfg: &AiConfig,
    key: Option<&str>,
    body: &[u8],
    tx: &Sender<AiEvent>,
    cancel: &AtomicBool,
) -> ReqOutcome {
    let started = std::time::Instant::now();
    // The pump (PG3): the pinned ureq exposes no
    // cancellation handle for an in-flight call, and
    // its body reader blocks in a socket read — a
    // provider that goes silent mid-stream (or never
    // answers) would hold the worker until the 600 s
    // global timeout, and with it the session and, in
    // daemon mode, the execution slot. So the blocking
    // calls (send, then the line reads) run on a
    // detached pump thread that forwards raw materials;
    // this worker waits with a short poll, checking the
    // cancel flag between waits, and returns the
    // cancelled outcome promptly. The pump then exits
    // on its next failed send, or stays blocked in the
    // read until the provider sends, closes, or the
    // existing global timeout fires: it owns only the
    // response, holds no session state, and is never
    // joined. No receive timeout is introduced — a
    // slow-but-live stream is waited on indefinitely,
    // exactly as before.
    let (pump_tx, pump_rx) = std::sync::mpsc::channel::<PumpEvent>();
    {
        let cfg = cfg.clone();
        let key = key.map(str::to_string);
        let body = body.to_vec();
        std::thread::spawn(move || pump_request(&cfg, key.as_deref(), body, pump_tx));
    }
    // Wait for the response (or its failure), checking
    // for cancellation between waits.
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            return ReqOutcome::cancelled(started, ReqPartial::default());
        }
        match pump_rx.recv_timeout(PUMP_POLL) {
            Ok(PumpEvent::Response(status)) => break status,
            Ok(PumpEvent::SendFailed(message)) => {
                return ReqOutcome::failed(started, None, message, String::new());
            }
            Ok(PumpEvent::ErrorBody(status, text)) => {
                return ReqOutcome::failed(
                    started,
                    Some(status),
                    http_error_message(status, &text),
                    text,
                );
            }
            Ok(PumpEvent::Line(_)) => {
                return ReqOutcome::failed(
                    started,
                    None,
                    "stream broke: body data before response headers".into(),
                    String::new(),
                );
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return ReqOutcome::failed(
                    started,
                    None,
                    "stream broke: the request thread ended".into(),
                    String::new(),
                );
            }
        }
    };
    let mut partial = ReqPartial {
        status: Some(status),
        ttft_ms: None,
        usage: None,
        content: String::new(),
        reasoning: String::new(),
    };
    loop {
        if cancel.load(Ordering::Relaxed) {
            return ReqOutcome::cancelled(started, partial);
        }
        let line = match pump_rx.recv_timeout(PUMP_POLL) {
            Ok(PumpEvent::Line(Ok(l))) => l,
            Ok(PumpEvent::Line(Err(e))) => {
                let mut out = ReqOutcome::failed(
                    started,
                    Some(status),
                    format!("stream broke: {e}"),
                    std::mem::take(&mut partial.content),
                );
                out.reasoning = partial.reasoning;
                out.ttft_ms = partial.ttft_ms;
                out.usage = partial.usage;
                out.partial = true;
                return out;
            }
            Ok(_) => {
                // Response / SendFailed / ErrorBody
                // cannot arrive after the response: a
                // broken stream.
                let mut out = ReqOutcome::failed(
                    started,
                    Some(status),
                    "stream broke: unexpected response event".into(),
                    std::mem::take(&mut partial.content),
                );
                out.reasoning = partial.reasoning;
                out.ttft_ms = partial.ttft_ms;
                out.usage = partial.usage;
                out.partial = true;
                return out;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            // The pump ended without another line: end
            // of stream, as the exhausted line iterator
            // was before.
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        // …and again after the read: a chunk that
        // landed while the read was blocked must not be
        // delivered once the user has cancelled.
        if cancel.load(Ordering::Relaxed) {
            return ReqOutcome::cancelled(started, partial);
        }
        let Some(data) = line.strip_prefix("data:") else {
            continue; // SSE comments / keepalives (": OPENROUTER PROCESSING", ...)
        };
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        if data.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
            continue; // a malformed chunk must not kill the stream
        };
        if let Some(err) = v.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("provider error");
            let mut out = ReqOutcome::failed(
                started,
                Some(status),
                msg.to_string(),
                std::mem::take(&mut partial.content),
            );
            out.reasoning = partial.reasoning;
            out.ttft_ms = partial.ttft_ms;
            out.usage = partial.usage;
            out.partial = true;
            return out;
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            partial.usage = Some(Usage {
                prompt_tokens: u.get("prompt_tokens").and_then(|t| t.as_u64()),
                completion_tokens: u.get("completion_tokens").and_then(|t| t.as_u64()),
                cost: u.get("cost").and_then(|c| c.as_f64()),
                raw: Some(u.clone()),
            });
        }
        let Some(delta) = v
            .pointer("/choices/0/delta")
            .cloned()
            .filter(|d| !d.is_null())
        else {
            continue;
        };
        if let Some(r) = delta
            .get("reasoning")
            .or_else(|| delta.get("reasoning_content"))
            .and_then(|r| r.as_str())
            .filter(|s| !s.is_empty())
        {
            if partial.ttft_ms.is_none() {
                partial.ttft_ms = Some(started.elapsed().as_millis() as u64);
            }
            partial.reasoning.push_str(r);
            if tx.send(AiEvent::Reasoning(r.to_string())).is_err() {
                return ReqOutcome::cancelled(started, partial);
            }
        }
        if let Some(c) = delta
            .get("content")
            .and_then(|c| c.as_str())
            .filter(|s| !s.is_empty())
        {
            if partial.ttft_ms.is_none() {
                partial.ttft_ms = Some(started.elapsed().as_millis() as u64);
            }
            partial.content.push_str(c);
            if tx.send(AiEvent::Token(c.to_string())).is_err() {
                return ReqOutcome::cancelled(started, partial);
            }
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return ReqOutcome::cancelled(started, partial);
    }
    ReqOutcome {
        status: Some(status),
        duration_ms: started.elapsed().as_millis() as u64,
        ttft_ms: partial.ttft_ms,
        usage: partial.usage,
        content: partial.content,
        reasoning: partial.reasoning,
        error: None,
        cancelled: false,
        partial: false,
    }
}

/// The user-facing text for a non-2xx response: the
/// provider's own error message when the body carries
/// one, behind the status code. Never includes request
/// material.
fn http_error_message(status: u16, body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(msg) = v.pointer("/error/message").and_then(|m| m.as_str()) {
            return format!("HTTP {status}: {msg}");
        }
    }
    let hint = match status {
        401 => " — the API key was rejected; check the environment variable",
        429 => " — rate limited (free-tier models have their own limits); try again later",
        _ => "",
    };
    format!("HTTP {status}{hint}")
}

/// The user-facing text for a transport failure. ureq's
/// Display never includes headers, so the key cannot
/// leak through it.
fn friendly_transport_error(e: &ureq::Error) -> String {
    format!("request failed: {e}")
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_and_per_field_fallback() {
        let cfg = AiConfig::from_toml_str("");
        assert_eq!(cfg, AiConfig::default());
        let cfg = AiConfig::from_toml_str("model = \"x/y:free\"\n");
        assert_eq!(cfg.model, "x/y:free");
        assert_eq!(cfg.base_url, DEFAULT_BASE_URL);
        assert_eq!(cfg.api_key_env, DEFAULT_KEY_ENV);
        // Blank base_url/model fall back; blank key env is kept.
        let cfg = AiConfig::from_toml_str("base_url = \" \"\napi_key_env = \"\"\n");
        assert_eq!(cfg.base_url, DEFAULT_BASE_URL);
        assert_eq!(cfg.api_key_env, "");
        assert!(!cfg.wants_key());
        // Malformed TOML yields the defaults wholesale.
        let cfg = AiConfig::from_toml_str("this is = = not toml");
        assert_eq!(cfg, AiConfig::default());
        // Trailing slashes on the base URL are normalised away.
        let cfg = AiConfig::from_toml_str("base_url = \"http://localhost:11434/v1/\"\n");
        assert_eq!(cfg.base_url, "http://localhost:11434/v1");
        assert_eq!(cfg.host(), "localhost:11434");
        assert_eq!(AiConfig::default().host(), "openrouter.ai");
    }

    #[test]
    fn template_parses_to_the_defaults() {
        // The shipped template must resolve to exactly the
        // built-in defaults, like the theme template's pin.
        assert_eq!(AiConfig::from_toml_str(AI_TEMPLATE), AiConfig::default());
    }

    #[test]
    fn ollama_profile_is_keyless_with_the_local_default_endpoint() {
        // The Ollama profile (Jojo, 2026-12-11): no
        // key exists to ask for — auth is `none`, no
        // env var, no credential reference — and the
        // endpoint is the local default the setup
        // flows prefill.
        let p = Provider::default_ollama();
        assert_eq!(p.name, "Ollama");
        assert_eq!(p.base_url, OLLAMA_BASE_URL);
        assert_eq!(p.base_url, "http://localhost:11434/v1");
        assert_eq!(p.auth, AuthMethod::None);
        assert!(!p.wants_key());
        assert!(p.api_key_env.is_empty());
        assert!(p.credential.is_empty());
        assert!(p.model.is_empty());
    }

    #[test]
    fn template_default_provider_is_stored_with_its_credential() {
        // A6g completion follow-up 2, pin (c): the
        // shipped template's OpenRouter entry — and
        // the built-in default it parses to — is a
        // Stored provider referencing
        // `openrouter-main`, so a clean
        // configuration's first run lands on the
        // automatic masked key prompt, not on an
        // instruction to set OPENROUTER_API_KEY.
        let p = AiProviders::from_toml_str(AI_TEMPLATE);
        assert_eq!(p.list.len(), 1);
        let d = &p.list[0];
        assert_eq!(d, &Provider::default_openrouter());
        assert_eq!(d.auth, AuthMethod::Stored);
        assert_eq!(d.credential, DEFAULT_CREDENTIAL);
        assert_eq!(d.credential, "openrouter-main");
        let cfg = AiConfig::from_toml_str(AI_TEMPLATE);
        assert_eq!(cfg.auth, AuthMethod::Stored);
        assert_eq!(cfg.credential, DEFAULT_CREDENTIAL);
        // The entry still NAMES the env variable
        // (the documented env alternative), but the
        // stored method never consults it: with the
        // variable set and no store installed,
        // resolution is the store class, not the
        // variable's value.
        let _var = VarRestore::capture(DEFAULT_KEY_ENV);
        std::env::set_var(DEFAULT_KEY_ENV, "sk-must-not-be-read");
        assert_eq!(
            resolve_key_outcome(&cfg),
            KeyResolution::StoreUnavailable
        );
        assert_eq!(resolve_key(&cfg), None);
        std::env::remove_var(DEFAULT_KEY_ENV);
    }

    #[test]
    fn context_policy_parses_with_view_as_default() {
        assert_eq!(ContextPolicy::parse("full"), ContextPolicy::Full);
        assert_eq!(ContextPolicy::parse(" Full "), ContextPolicy::Full);
        assert_eq!(ContextPolicy::parse("folded"), ContextPolicy::Folded);
        assert_eq!(ContextPolicy::parse("view"), ContextPolicy::View);
        assert_eq!(ContextPolicy::parse(" View "), ContextPolicy::View);
        // Unrecognised values fall back to the default,
        // silently — the way other invalid ai.toml
        // values fall back.
        assert_eq!(ContextPolicy::parse("banana"), ContextPolicy::View);
        assert_eq!(ContextPolicy::parse(""), ContextPolicy::View);
        assert_eq!(ContextPolicy::default(), ContextPolicy::View);
        // Absent key → view; the key resolves through
        // the provider set into the effective config.
        assert_eq!(
            AiConfig::from_toml_str("").context_policy,
            ContextPolicy::View
        );
        assert_eq!(
            AiConfig::from_toml_str("context_policy = \"full\"\n").context_policy,
            ContextPolicy::Full
        );
        assert_eq!(
            AiConfig::from_toml_str("context_policy = \"folded\"\n").context_policy,
            ContextPolicy::Folded
        );
        assert_eq!(
            AiConfig::from_toml_str("context_policy = \"sideways\"\n").context_policy,
            ContextPolicy::View
        );
        let p = AiProviders::from_toml_str("context_policy = \"full\"\n");
        assert_eq!(p.resolve(None, None).context_policy, ContextPolicy::Full);
    }

    #[test]
    fn need_parsing_all_three_forms() {
        assert_eq!(
            parse_need("Let me check.\nNEED: lines 500-560\n"),
            Some(Need::Lines(500, 560))
        );
        assert_eq!(parse_need("NEED: lines 42"), Some(Need::Lines(42, 42)));
        assert_eq!(
            parse_need("NEED: section \"impl App > handle_key\""),
            Some(Need::Section("impl App > handle_key".into()))
        );
        assert_eq!(
            parse_need("NEED: find \"retry\""),
            Some(Need::Find("retry".into()))
        );
        // Unquoted arguments are accepted too.
        assert_eq!(
            parse_need("NEED: section impl App > handle_key"),
            Some(Need::Section("impl App > handle_key".into()))
        );
    }

    #[test]
    fn need_parsing_rejects_malformed() {
        assert_eq!(parse_need("NEED: lines x-y"), None);
        assert_eq!(parse_need("NEED: lines 0-5"), None);
        assert_eq!(parse_need("NEED: section \"\""), None);
        assert_eq!(parse_need("NEED: find \"\""), None);
        assert_eq!(parse_need("NEED: something else"), None);
        assert_eq!(parse_need("The answer is 42."), None);
        assert_eq!(parse_need(""), None);
    }

    #[test]
    fn v1_flat_fields_synthesise_a_single_provider() {
        // The Phase-1 shape: only flat fields. An
        // OpenRouter endpoint names the provider
        // "OpenRouter"; anything else is "default".
        let p = AiProviders::from_toml_str(
            "base_url = \"https://openrouter.ai/api/v1\"\nmodel = \"m/1\"\napi_key_env = \"K\"\n",
        );
        assert_eq!(p.list.len(), 1);
        assert_eq!(p.list[0].name, "OpenRouter");
        assert_eq!(p.list[0].model, "m/1");
        assert_eq!(p.list[0].api_key_env, "K");
        let p = AiProviders::from_toml_str(
            "base_url = \"http://localhost:11434/v1\"\napi_key_env = \"\"\n",
        );
        assert_eq!(p.list.len(), 1);
        assert_eq!(p.list[0].name, "default");
        assert_eq!(p.list[0].model, DEFAULT_MODEL, "flat defaults still fill");
        // No provider fields at all: the built-in
        // default stands in.
        let p = AiProviders::from_toml_str("system_prompt_extra = \"be terse\"\n");
        assert_eq!(p.list, vec![Provider::default_openrouter()]);
        assert_eq!(p.system_prompt_extra, "be terse");
    }

    #[test]
    fn providers_list_parsing_skips_and_dedups() {
        let text = r#"
provider = "Second"

[[providers]]
name = "First"
base_url = "https://one.example/v1"
api_key_env = "K1"
model = "m1"

[[providers]]
name = "Second"
base_url = "https://two.example/v1"

[[providers]]
name = "First"
base_url = "https://dupe.example/v1"

[[providers]]
name = ""
base_url = "https://blank-name.example/v1"

[[providers]]
name = "NoEndpoint"
"#;
        let p = AiProviders::from_toml_str(text);
        assert_eq!(p.list.len(), 2, "dupes and unusable entries drop: {:?}", p.list);
        assert_eq!(p.list[0].name, "First");
        assert_eq!(p.list[1].name, "Second");
        assert_eq!(p.list[1].model, "", "an absent model stays unchosen");
        assert_eq!(p.list[1].api_key_env, "", "an absent key env is keyless");
        assert_eq!(p.preferred.as_deref(), Some("Second"));
    }

    #[test]
    fn all_definitions_includes_shadowed_entries_and_shares_the_interpretation() {
        // The un-deduped view (A6g follow-up): the
        // shadowed twin is present with its own
        // fields, interpreted by the same code as
        // the effective parse — while the effective
        // list keeps first-wins, and unusable or
        // auth-rejected entries are excluded from
        // both.
        let text = r#"
[[providers]]
name = "First"
base_url = "https://one.example/v1"
auth = "stored"
credential = "cred-a"

[[providers]]
name = "First"
base_url = "https://dupe.example/v1"
auth = "stored"
credential = "cred-b"

[[providers]]
name = "Rejected"
base_url = "https://bad.example/v1"
auth = "stored"

[[providers]]
name = "NoEndpoint"
auth = "stored"
credential = "cred-c"
"#;
        let effective = AiProviders::from_toml_str(text);
        assert_eq!(effective.list.len(), 1, "{:?}", effective.list);
        assert_eq!(effective.list[0].credential, "cred-a");
        let all = AiProviders::all_definitions_from_toml_str(text);
        assert_eq!(all.len(), 2, "the twin survives in the view: {all:?}");
        assert_eq!(all[0].credential, "cred-a");
        assert_eq!(all[1].name, "First");
        assert_eq!(all[1].base_url, "https://dupe.example/v1");
        assert_eq!(all[1].credential, "cred-b");
    }

    #[test]
    fn resolve_prefers_state_then_config_then_first_and_model_override_wins() {
        let p = AiProviders::from_toml_str(
            "provider = \"Second\"\n\
             [[providers]]\nname = \"First\"\nbase_url = \"https://one/v1\"\nmodel = \"m1\"\n\
             [[providers]]\nname = \"Second\"\nbase_url = \"https://two/v1\"\nmodel = \"m2\"\n",
        );
        // Config selector beats list order.
        let cfg = p.resolve(None, None);
        assert_eq!(cfg.provider_name, "Second");
        assert_eq!(cfg.model, "m2");
        // The state-active provider beats the selector.
        let cfg = p.resolve(Some("First"), None);
        assert_eq!(cfg.provider_name, "First");
        assert_eq!(cfg.base_url, "https://one/v1");
        // A stale state name falls back to the selector.
        let cfg = p.resolve(Some("Gone"), None);
        assert_eq!(cfg.provider_name, "Second");
        // The per-provider model override beats the
        // provider's own model; a blank one does not.
        let cfg = p.resolve(Some("First"), Some("picked/model"));
        assert_eq!(cfg.model, "picked/model");
        let cfg = p.resolve(Some("First"), Some("  "));
        assert_eq!(cfg.model, "m1");
    }

    #[test]
    fn append_provider_appends_without_touching_existing_bytes() {
        let dir = std::env::temp_dir().join(format!("gev-append-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ai.toml");
        let original = "base_url = \"https://openrouter.ai/api/v1\"\nmodel = \"m/1\"\napi_key_env = \"K\"\n";
        std::fs::write(&path, original).unwrap();
        let new = Provider {
            name: "Local \"quoted\"".to_string(),
            base_url: "http://localhost:11434/v1".to_string(),
            model: String::new(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        };
        assert_eq!(append_provider_to_config(&path, &new), AppendOutcome::Appended);
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(after.starts_with(original), "existing bytes untouched");
        // The merged file parses as BOTH providers: the
        // flat synthesis first, the appended entry after.
        let p = AiProviders::from_toml_str(&after);
        assert_eq!(p.list.len(), 2);
        assert_eq!(p.list[0].name, "OpenRouter");
        assert_eq!(p.list[1].name, "Local \"quoted\"");
        assert_eq!(p.list[1].base_url, "http://localhost:11434/v1");
        // A missing file cannot be appended to.
        assert_eq!(
            append_provider_to_config(&dir.join("nope.toml"), &new),
            AppendOutcome::FellBack
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_refuses_when_a_table_header_would_capture_the_entry() {
        let dir = std::env::temp_dir().join(format!("gev-append2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ai.toml");
        std::fs::write(&path, "[other]\nx = 1\n").unwrap();
        let new = Provider::default_openrouter();
        assert_eq!(append_provider_to_config(&path, &new), AppendOutcome::FellBack);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "[other]\nx = 1\n",
            "a refused append writes nothing"
        );
        // Unparseable content refuses too.
        std::fs::write(&path, "this is = not toml =\n").unwrap();
        assert_eq!(append_provider_to_config(&path, &new), AppendOutcome::FellBack);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A6a characterization: the append safety matrix,
    // completed. The two tests above pin the flat-file
    // append, the missing file, a foreign table header,
    // and unparseable content; the tests below pin the
    // remaining cells the A6 management work will rely
    // on. Expectations are derived from the documented
    // rule (append only when the file parses and no
    // table header other than `[[providers]]` appears).

    fn a6a_append_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("gev-a6a-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn a6a_provider(name: &str, base_url: &str) -> Provider {
        Provider {
            name: name.to_string(),
            base_url: base_url.to_string(),
            model: String::new(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        }
    }

    #[test]
    fn append_provider_appends_to_a_providers_only_file() {
        // A file whose only table headers are
        // `[[providers]]` is the canonical safe case.
        let dir = a6a_append_dir("provonly");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\napi_key_env = \"K1\"\nmodel = \"m1\"\n",
        )
        .unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::Appended
        );
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 2);
        assert_eq!(p.list[0].name, "One");
        assert_eq!(p.list[1].name, "Two");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_refuses_a_foreign_table_after_providers_entries() {
        // The foreign header need not come first: any
        // non-`[[providers]]` header anywhere in the
        // file refuses the append, and a refused append
        // writes nothing.
        let dir = a6a_append_dir("foreign-after");
        let path = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n\n[other]\nx = 1\n";
        std::fs::write(&path, original).unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_with_a_duplicate_name_still_appends_and_the_first_wins() {
        // The safety check is about table headers
        // only: it performs NO name-uniqueness check.
        // Appending a name the file already has
        // succeeds — and the parse then keeps the
        // FIRST entry with that name, so the appended
        // duplicate is silently shadowed. (The panel's
        // form refuses duplicates before ever reaching
        // the append; this pins the engine-level
        // behavior the form's check is load-bearing
        // for.)
        let dir = a6a_append_dir("dupname");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[[providers]]\nname = \"Dup\"\nbase_url = \"https://first.example/v1\"\n",
        )
        .unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Dup", "https://second.example/v1")),
            AppendOutcome::Appended
        );
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 1, "the duplicate is shadowed: {:?}", p.list);
        assert_eq!(p.list[0].base_url, "https://first.example/v1");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_refuses_when_a_bracket_line_hides_in_a_multiline_string() {
        // Documented conservative direction: a `[` at
        // a line start inside a multi-line string is
        // not a header, but the scan cannot tell — the
        // file parses cleanly as TOML, yet the append
        // still refuses (falls back).
        let dir = a6a_append_dir("multiline");
        let path = dir.join("ai.toml");
        let original = "system_prompt_extra = \"\"\"\n[not a header\n\"\"\"\n";
        std::fs::write(&path, original).unwrap();
        assert!(
            toml::from_str::<toml::Value>(original).is_ok(),
            "the fixture itself is valid TOML"
        );
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_appends_to_an_empty_file() {
        // An empty file parses as empty TOML and has
        // no headers: safe, and the appended entry is
        // then the file's only provider.
        let dir = a6a_append_dir("empty");
        let path = dir.join("ai.toml");
        std::fs::write(&path, "").unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Only", "https://only.example/v1")),
            AppendOutcome::Appended
        );
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 1);
        assert_eq!(p.list[0].name, "Only");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_appends_when_the_providers_header_is_indented() {
        // Leading whitespace before a header is legal
        // TOML, and the scan trims line starts before
        // its prefix check — so an indented
        // `[[providers]]` header does not refuse.
        let dir = a6a_append_dir("indented");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "  [[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n",
        )
        .unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::Appended
        );
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 2);
        assert_eq!(p.list[1].name, "Two");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_provider_falls_back_when_the_path_is_a_directory() {
        // A directory where the file belongs cannot be
        // read as text: the same FellBack as a missing
        // file, never a panic.
        let dir = a6a_append_dir("dirpath");
        assert_eq!(
            append_provider_to_config(&dir, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A6e-E3 gate-extension characterization: the
    // append gate learns exactly one more admissible
    // header — `[gevcard]`, and only in the file's
    // leading region, before the first
    // `[[providers]]` entry (the position the E3
    // template and the policy writer both use).
    // Written characterization-first against the
    // pre-extension gate: the four admissible cells
    // below FLIP from FellBack to Appended with the
    // extension (recorded here per the A6b/A6c-3
    // pattern); every refusal cell is unchanged
    // pre- and post-extension.

    #[test]
    fn a6e3_append_appends_when_gevcard_precedes_providers() {
        // FLIPPED CELL (E3 gate extension): before
        // the extension this file refused like any
        // foreign table. A `[gevcard]` table in the
        // leading region is a sibling top-level
        // table the appended block cannot land
        // inside — the block carries its own
        // `[[providers]]` header — so the append is
        // now admitted.
        let dir = a6a_append_dir("gevcard-before");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[gevcard]\nstorage = \"auto\"\n\n[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n",
        )
        .unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::Appended
        );
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 2);
        assert_eq!(p.list[1].name, "Two");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_appends_to_a_gevcard_only_file() {
        // FLIPPED CELL (E3 gate extension): a file
        // whose only table is `[gevcard]` (a policy
        // pointer write created it before any
        // provider existed) appends like the empty
        // file did.
        let dir = a6a_append_dir("gevcard-only");
        let path = dir.join("ai.toml");
        std::fs::write(&path, "[gevcard]\nstorage = \"auto\"\nbackend = \"keyring\"\n").unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Only", "https://only.example/v1")),
            AppendOutcome::Appended
        );
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 1);
        assert_eq!(p.list[0].name, "Only");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_appends_when_the_gevcard_header_carries_a_comment() {
        // FLIPPED CELL (E3 gate extension): a
        // trailing comment is part of the header
        // line, not a second shape — the matcher
        // judges the header itself.
        let dir = a6a_append_dir("gevcard-comment");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[gevcard] # credential storage policy\nstorage = \"auto\"\n",
        )
        .unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Only", "https://only.example/v1")),
            AppendOutcome::Appended
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_appends_when_the_gevcard_header_is_indented() {
        // FLIPPED CELL (E3 gate extension): leading
        // whitespace is the indented-`[[providers]]`
        // pin's rule applied to the new header —
        // the scan trims line starts first.
        let dir = a6a_append_dir("gevcard-indented");
        let path = dir.join("ai.toml");
        std::fs::write(&path, "  [gevcard]\nstorage = \"auto\"\n").unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Only", "https://only.example/v1")),
            AppendOutcome::Appended
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_refuses_when_gevcard_follows_providers() {
        // UNCHANGED cell: the extension admits
        // `[gevcard]` in the leading region only. A
        // `[gevcard]` table after provider entries
        // refuses exactly as every foreign table
        // there always has — the policy writer
        // therefore never creates the table there
        // (it inserts before the first header, or
        // updates an existing table in place).
        let dir = a6a_append_dir("gevcard-after");
        let path = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n\n[gevcard]\nstorage = \"auto\"\n";
        std::fs::write(&path, original).unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_refuses_gevcard_beside_a_foreign_table() {
        // UNCHANGED cell: admitting `[gevcard]`
        // admits nothing else — a foreign table
        // anywhere still refuses, even with a
        // well-placed `[gevcard]` beside it.
        let dir = a6a_append_dir("gevcard-foreign");
        let path = dir.join("ai.toml");
        let original = "[gevcard]\nstorage = \"auto\"\n\n[other]\nx = 1\n";
        std::fs::write(&path, original).unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_refuses_an_array_gevcard_header() {
        // UNCHANGED cell: `[[gevcard]]` is a
        // different shape (an array of tables), not
        // the one admissible header.
        let dir = a6a_append_dir("gevcard-array");
        let path = dir.join("ai.toml");
        let original = "[[gevcard]]\nstorage = \"auto\"\n";
        std::fs::write(&path, original).unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_appends_to_a_fresh_template_file() {
        // The coherence pin for the whole E3
        // change: the shipped template (which now
        // carries the active [gevcard] table in
        // its leading region) stays append-
        // eligible — a panel-added provider lands
        // in a template-created file, and the
        // policy still parses afterwards.
        let dir = a6a_append_dir("gevcard-template");
        let path = dir.join("ai.toml");
        std::fs::write(&path, AI_TEMPLATE).unwrap();
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::Appended
        );
        let text = std::fs::read_to_string(&path).unwrap();
        let p = AiProviders::from_toml_str(&text);
        assert_eq!(p.list.len(), 2);
        assert_eq!(p.list[1].name, "Two");
        assert_eq!(
            super::super::gevcard::parse_policy(&text).unwrap(),
            super::super::gevcard::GevcardPolicy::default()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a6e3_append_refuses_a_spaced_gevcard_header() {
        // UNCHANGED cell (the conservative
        // direction): `[ gevcard ]` is valid TOML
        // for the same table, but the gate's
        // textual matcher admits only the exact
        // header spelling — the same discipline
        // that refuses a bracket line it cannot
        // classify. The policy writer only ever
        // writes the exact spelling.
        let dir = a6a_append_dir("gevcard-spaced");
        let path = dir.join("ai.toml");
        let original = "[ gevcard ]\nstorage = \"auto\"\n";
        std::fs::write(&path, original).unwrap();
        assert!(
            toml::from_str::<toml::Value>(original).is_ok(),
            "the fixture itself is valid TOML"
        );
        assert_eq!(
            append_provider_to_config(&path, &a6a_provider("Two", "https://two.example/v1")),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A6c-3 characterization, written against the
    // pre-adoption append (which wrote the block
    // with one physical `write_all` in append
    // mode): a gev killed mid-append left the
    // original bytes plus a truncated block. The
    // file no longer parses, so every later
    // append refused — the file was wedged: no
    // provider could ever be appended again, and
    // every future add fell back to state, until
    // the user hand-fixed the file.
    //
    // FLIPPED by the adoption (append-by-
    // replacement): the torn state below is now
    // only reachable as *legacy residue* — a file
    // an old gev (or a hand edit) tore — never as
    // a product of the append path itself, which
    // can only leave the original bytes or the
    // original plus the whole block (proven by
    // `interrupted_append_leaves_old_or_new_and_never_wedges`).
    // A torn file still refuses — unparseable
    // content is ineligible, the safe direction —
    // and the refusal is now classified as what
    // it is (ineligibility, a content verdict)
    // rather than an undifferentiated FellBack.
    #[test]
    fn a6c3_torn_file_is_refused_as_ineligible() {
        let dir = a6a_append_dir("wedge");
        let path = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n";
        // The state a killed physical append
        // leaves: the whole original plus a prefix
        // of the block it was writing (here cut
        // mid-string, exactly where a torn
        // `write_all` could stop).
        let torn = format!("{original}\n[[providers]]\nname = \"Torn\"\nbase_url = \"https://tor");
        std::fs::write(&path, &torn).unwrap();
        assert!(
            toml::from_str::<toml::Value>(&torn).is_err(),
            "the torn fixture does not parse"
        );
        let new = a6a_provider("Two", "https://two.example/v1");
        assert!(
            matches!(
                try_append_provider_to_config(&path, &new),
                AppendAttempt::Ineligible
            ),
            "a torn file is ineligible, not a persistence failure"
        );
        // The compatibility surface folds the
        // verdict into FellBack, as it always has,
        // and neither attempt wrote anything.
        assert_eq!(
            append_provider_to_config(&path, &new),
            AppendOutcome::FellBack
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), torn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A6c-3 adoption pins: byte preservation at
    // the adopter level. For every success cell
    // of the A6a matrix, the committed file is
    // EXACTLY the original bytes plus the block —
    // not a re-rendering, not a normalization.
    #[test]
    fn append_by_replacement_preserves_every_original_byte() {
        let new = a6a_provider("Two", "https://two.example/v1");
        let block = provider_block(&new);
        let cells: Vec<(&str, &str)> = vec![
            (
                "flat",
                "base_url = \"https://openrouter.ai/api/v1\"\nmodel = \"m/1\"\napi_key_env = \"K\"\n",
            ),
            (
                "provonly",
                "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\napi_key_env = \"K1\"\nmodel = \"m1\"\n",
            ),
            ("empty", ""),
            (
                "indented",
                "  [[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n",
            ),
            // No trailing newline: preservation is
            // byte-exact, not line-based.
            ("noeol", "model = \"x\""),
        ];
        for (tag, original) in cells {
            let dir = a6a_append_dir(&format!("bytes-{tag}"));
            let path = dir.join("ai.toml");
            std::fs::write(&path, original).unwrap();
            assert!(
                matches!(
                    try_append_provider_to_config(&path, &new),
                    AppendAttempt::Appended {
                        durability_uncertain: false
                    }
                ),
                "cell {tag} appends"
            );
            assert_eq!(
                std::fs::read(&path).unwrap(),
                format!("{original}{block}").into_bytes(),
                "cell {tag}: committed bytes are original + block, exactly"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    // A6c-3 adoption pins: the outcome distinction.
    // Ineligibility (the gate's verdicts) and
    // persistence failures (lock, read, replace)
    // are different answers, and only the first
    // belongs to the fallback decision.
    #[test]
    fn append_attempt_distinguishes_ineligibility_from_failure() {
        // A directory where the file belongs: the
        // mechanism cannot re-read it inside the
        // lock — a ReadFailed persistence failure,
        // NOT the ineligibility the compatibility
        // surface folds it into (the A6a matrix
        // pin, which still holds below).
        let dir = a6a_append_dir("distinguish");
        let new = a6a_provider("Two", "https://two.example/v1");
        match try_append_provider_to_config(&dir, &new) {
            AppendAttempt::Failed(AppendFailure::ReadFailed(_)) => {}
            other => panic!("a directory is a read failure, got {other:?}"),
        }
        assert_eq!(
            append_provider_to_config(&dir, &new),
            AppendOutcome::FellBack,
            "the two-verdict surface folds the failure as it always has"
        );
        // A missing file, by contrast, is the
        // gate's own verdict: ineligible.
        let missing = dir.join("nope.toml");
        assert!(matches!(
            try_append_provider_to_config(&missing, &new),
            AppendAttempt::Ineligible
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_attempt_lock_contention_is_a_failure_not_a_verdict() {
        // Hold the sidecar lock on a separate
        // handle: the append's strict 2-second
        // wait expires into LockContended — a
        // failure the caller surfaces, never a
        // silent fallback. (This test takes the
        // full deadline by design: the adopter's
        // wait is fixed, and its expiry is the
        // behavior under test.)
        let dir = a6a_append_dir("contended");
        let path = dir.join("ai.toml");
        let original = "model = \"x\"\n";
        std::fs::write(&path, original).unwrap();
        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("ai.toml.lock"))
            .unwrap();
        lock_file.lock().unwrap();
        let new = a6a_provider("Two", "https://two.example/v1");
        match try_append_provider_to_config(&path, &new) {
            AppendAttempt::Failed(AppendFailure::LockContended) => {}
            other => panic!("contention is a failure, got {other:?}"),
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        lock_file.unlock().unwrap();
        drop(lock_file);
        // After release, the same append lands.
        assert!(matches!(
            try_append_provider_to_config(&path, &new),
            AppendAttempt::Appended { .. }
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A6c-3 adoption pins: operation-level
    // idempotence — the PostCommitDurability
    // defense. An append whose commit landed but
    // whose confirmation failed is retried by
    // the caller as a fresh attempt; the fresh
    // in-lock read shows the entry already
    // present, and the attempt resolves as
    // AlreadyCommitted — not a second append,
    // not a gate refusal.
    #[test]
    fn append_retry_after_a_committed_append_resolves_already_committed() {
        let dir = a6a_append_dir("idempotent");
        let path = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n";
        std::fs::write(&path, original).unwrap();
        let new = a6a_provider("Two", "https://two.example/v1");
        assert!(matches!(
            try_append_provider_to_config(&path, &new),
            AppendAttempt::Appended { .. }
        ));
        let after_first = std::fs::read(&path).unwrap();
        // The retry: same provider, byte for byte.
        assert!(matches!(
            try_append_provider_to_config(&path, &new),
            AppendAttempt::AlreadyCommitted
        ));
        assert_eq!(
            std::fs::read(&path).unwrap(),
            after_first,
            "the retry wrote nothing — no duplicate entry"
        );
        // The compatibility surface reports the
        // retry as the success it is.
        assert_eq!(
            append_provider_to_config(&path, &new),
            AppendOutcome::Appended
        );
        // A same-NAME provider with different
        // fields is not already present: it
        // appends (and is shadowed — the A6a
        // duplicate-name pin's behavior).
        let changed = a6a_provider("Two", "https://changed.example/v1");
        assert!(matches!(
            try_append_provider_to_config(&path, &changed),
            AppendAttempt::Appended { .. }
        ));
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(p.list.len(), 2, "the changed duplicate is shadowed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---------- two-process append suite ----------
    //
    // The adopter-level half of amendment 6's
    // concurrency requirements, in the persistence
    // mechanism's self-spawn style: this test
    // binary re-executed with `--exact` on the one
    // test, an env var selecting the child role.
    // Coordination is by rendezvous files, never
    // by timing: every assertion holds under every
    // interleaving of a correct implementation.

    const APPEND_CHILD_ENV: &str = "GEV_CLIENT_CHILD";
    const APPEND_CHILD_DIR_ENV: &str = "GEV_CLIENT_CHILD_DIR";
    const CLIENT_TEST_PREFIX: &str = "client::tests::";

    fn append_child_spec(test: &str) -> Option<(String, std::path::PathBuf)> {
        let spec = std::env::var(APPEND_CHILD_ENV).ok()?;
        let (name, role) = spec.split_once(':')?;
        if name != test {
            return None;
        }
        let dir = std::path::PathBuf::from(std::env::var(APPEND_CHILD_DIR_ENV).ok()?);
        Some((role.to_string(), dir))
    }

    fn spawn_append_child(test: &str, role: &str, dir: &std::path::Path) -> std::process::Child {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("{CLIENT_TEST_PREFIX}{test}"),
                "--test-threads=1",
            ])
            .env(APPEND_CHILD_ENV, format!("{test}:{role}"))
            .env(APPEND_CHILD_DIR_ENV, dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap()
    }

    fn wait_append_child(mut child: std::process::Child, what: &str) -> std::process::Output {
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        loop {
            match child.try_wait().unwrap() {
                Some(_) => return child.wait_with_output().unwrap(),
                None => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "child ({what}) did not finish"
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }

    fn assert_append_child_ok(output: &std::process::Output, what: &str) {
        assert!(
            output.status.success(),
            "child ({what}) failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// Poll for a rendezvous file another process
    /// guarantees to create — a wait for a state,
    /// not a timing assumption.
    fn wait_for_append_file(path: &std::path::Path, what: &str) {
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        while !path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {what}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn append_child_exit(code: i32) -> ! {
        std::process::exit(code)
    }

    /// Amendment 6, adopter level: two processes
    /// appending *different* providers to the
    /// same ai.toml both land — every provider
    /// exactly once, the original bytes an intact
    /// prefix, the file parseable throughout.
    /// Under the physical append the gate's check
    /// and the write read different bytes; under
    /// append-by-replacement the whole cycle is
    /// one locked transaction.
    #[test]
    fn two_processes_appending_different_providers_both_land() {
        const TEST: &str = "two_processes_appending_different_providers_both_land";
        if let Some((role, dir)) = append_child_spec(TEST) {
            let target = dir.join("ai.toml");
            wait_for_append_file(&dir.join("go"), "the start gate");
            for i in 0..10 {
                let provider = a6a_provider(
                    &format!("{role}-{i}"),
                    &format!("https://{role}-{i}.example/v1"),
                );
                match try_append_provider_to_config(&target, &provider) {
                    AppendAttempt::Appended { .. } => {}
                    other => {
                        eprintln!("child {role} append {i} failed: {other:?}");
                        append_child_exit(3);
                    }
                }
            }
            append_child_exit(0);
        }
        let dir = a6a_append_dir("concurrent");
        let target = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n";
        std::fs::write(&target, original).unwrap();
        let a = spawn_append_child(TEST, "a", &dir);
        let b = spawn_append_child(TEST, "b", &dir);
        std::fs::write(dir.join("go"), "").unwrap();
        assert_append_child_ok(&wait_append_child(a, "appender a"), "appender a");
        assert_append_child_ok(&wait_append_child(b, "appender b"), "appender b");
        let after = std::fs::read_to_string(&target).unwrap();
        assert!(after.starts_with(original), "every original byte preserved");
        let p = AiProviders::from_toml_str(&after);
        assert_eq!(
            p.list.len(),
            21,
            "One + 10 + 10, each exactly once: {:?}",
            p.list.iter().map(|x| &x.name).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Amendment 6, adopter level: a writer
    /// killed mid-append-stream leaves the file
    /// at the original bytes plus an integral
    /// sequence of complete blocks — never torn —
    /// and the next append succeeds: the wedge
    /// the characterization pin recorded for the
    /// physical append is unreachable here.
    #[test]
    fn interrupted_append_leaves_old_or_new_and_never_wedges() {
        const TEST: &str = "interrupted_append_leaves_old_or_new_and_never_wedges";
        if let Some((_role, dir)) = append_child_spec(TEST) {
            let target = dir.join("ai.toml");
            // Append distinct providers in a
            // stream, recording progress after
            // each commit; the parent kills this
            // process mid-stream.
            for i in 0.. {
                let provider = a6a_provider(
                    &format!("victim-{i}"),
                    &format!("https://victim-{i}.example/v1"),
                );
                match try_append_provider_to_config(&target, &provider) {
                    AppendAttempt::Appended { .. } => {
                        std::fs::write(dir.join("progress"), i.to_string()).unwrap();
                    }
                    other => {
                        eprintln!("victim append {i} failed: {other:?}");
                        append_child_exit(3);
                    }
                }
            }
        }
        let dir = a6a_append_dir("interrupted");
        let target = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n";
        std::fs::write(&target, original).unwrap();
        let mut victim = spawn_append_child(TEST, "victim", &dir);
        // Wait until at least one append has
        // committed (its progress marker), or the
        // child died on its own — the assertions
        // below hold either way.
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        loop {
            if dir.join("progress").exists() {
                break;
            }
            if victim.try_wait().unwrap().is_some() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the victim made no progress"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = victim.kill();
        let _ = victim.wait();
        // The file parses, starts with the
        // original bytes, and the victim entries
        // present form a complete prefix
        // victim-0..victim-m: each append was
        // atomic, so the kill truncated the
        // sequence, never an entry.
        let after = std::fs::read_to_string(&target).unwrap();
        assert!(after.starts_with(original), "original bytes preserved");
        let p = AiProviders::from_toml_str(&after);
        let victims: Vec<&str> = p
            .list
            .iter()
            .map(|x| x.name.as_str())
            .filter(|n| n.starts_with("victim-"))
            .collect();
        for (i, name) in victims.iter().enumerate() {
            assert_eq!(
                *name,
                format!("victim-{i}"),
                "victim entries form a complete prefix"
            );
        }
        // No wedge: appending victim-0 again —
        // committed before the kill, or appended
        // now — lands it exactly once, and a
        // fresh provider appends cleanly.
        match try_append_provider_to_config(
            &target,
            &a6a_provider("victim-0", "https://victim-0.example/v1"),
        ) {
            AppendAttempt::Appended { .. } | AppendAttempt::AlreadyCommitted => {}
            other => panic!("the append after the kill must not be wedged: {other:?}"),
        }
        let fresh = a6a_provider("Fresh", "https://fresh.example/v1");
        assert!(matches!(
            try_append_provider_to_config(&target, &fresh),
            AppendAttempt::Appended { .. }
        ));
        let p = AiProviders::from_toml_str(&std::fs::read_to_string(&target).unwrap());
        assert_eq!(
            p.list.iter().filter(|x| x.name == "victim-0").count(),
            1,
            "victim-0 exactly once"
        );
        assert!(p.list.iter().any(|x| x.name == "Fresh"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A6c-3 template adoption pin: creation rides
    // `persist::create_new_file`. A failed attempt
    // leaves nothing behind, so a later attempt
    // retries the creation in full — the
    // pre-adoption hand-rolled sequence left a
    // truncated file that merely existed and was
    // therefore never recreated. (The failure
    // staged here is the open class — a regular
    // file where the config directory belongs;
    // the mid-write class is the primitive's own
    // cleanup path in persist.rs.)
    #[test]
    fn template_creation_retries_after_a_failed_attempt() {
        let dir = a6a_append_dir("template-retry");
        let blocker = dir.join("gev");
        std::fs::write(&blocker, "not a directory").unwrap();
        let path = blocker.join("ai.toml");
        ensure_template_at(&path);
        assert!(!path.exists(), "the failed attempt created nothing");
        // Remove the blocker: the retry creates
        // the whole template.
        std::fs::remove_file(&blocker).unwrap();
        std::fs::create_dir_all(&blocker).unwrap();
        ensure_template_at(&path);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), AI_TEMPLATE);
        // And creation is still exactly-once: an
        // existing file is the user's, untouched.
        std::fs::write(&path, "model = \"mine\"\n").unwrap();
        ensure_template_at(&path);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "model = \"mine\"\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_models_reads_ids_context_and_free() {
        let body = r#"{"data": [
            {"id": "vendor/big", "context_length": 262144,
             "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
            {"id": "vendor/free-one:free", "context_length": 128000,
             "pricing": {"prompt": "0.5", "completion": "0.5"}},
            {"id": "vendor/zero", "pricing": {"prompt": "0", "completion": "0.0"}},
            {"name": "no id here"},
            {"id": "vendor/plain"}
        ]}"#;
        let models = parse_models(body).expect("the list parses");
        assert_eq!(models.len(), 4, "the id-less entry is skipped");
        assert_eq!(models[0].context_length, Some(262144));
        assert!(!models[0].free, "priced is not free");
        assert!(models[1].free, "the :free suffix marks it");
        assert!(models[2].free, "zero pricing marks it");
        assert_eq!(models[2].context_length, None);
        assert!(!models[3].free);
        assert!(parse_models("{}").is_err(), "no data array is an error");
        assert!(parse_models("not json").is_err());
    }

    #[test]
    fn parse_models_reads_reported_capabilities_per_provider_shape() {
        // OpenRouter's full record: all three
        // capabilities reported.
        let body = r#"{"data": [
            {"id": "openai/gpt-oss-20b", "context_length": 131072,
             "architecture": {"input_modalities": ["text", "image"],
                              "output_modalities": ["text"]},
             "supported_parameters": ["tools", "temperature"]},
            {"id": "vendor/text-only", "context_length": 64000,
             "architecture": {"input_modalities": ["text"]},
             "supported_parameters": ["temperature"]}
        ]}"#;
        let models = parse_models(body).expect("the list parses");
        assert_eq!(models[0].context_length, Some(131072));
        assert_eq!(models[0].vision, Some(true), "image among the inputs");
        assert_eq!(models[0].tools, Some(true), "tools among the parameters");
        assert_eq!(models[1].vision, Some(false), "reported, without image");
        assert_eq!(models[1].tools, Some(false), "reported, without tools");

        // Groq's shape: context under its own key,
        // nothing else reported.
        let body = r#"{"data": [
            {"id": "openai/gpt-oss-20b", "context_window": 131072,
             "created": 1700000000, "owned_by": "groq"}
        ]}"#;
        let models = parse_models(body).expect("the list parses");
        assert_eq!(models[0].context_length, Some(131072));
        assert_eq!(models[0].vision, None);
        assert_eq!(models[0].tools, None);

        // The bare OpenAI shape: nothing detectable.
        let body = r#"{"data": [
            {"id": "deepseek-chat", "object": "model",
             "created": 1700000000, "owned_by": "deepseek"}
        ]}"#;
        let models = parse_models(body).expect("the list parses");
        assert_eq!(models[0].context_length, None);
        assert_eq!(models[0].vision, None);
        assert_eq!(models[0].tools, None);

        // Both context keys present: OpenRouter's
        // `context_length` wins.
        let body = r#"{"data": [
            {"id": "vendor/both", "context_length": 100, "context_window": 200}
        ]}"#;
        let models = parse_models(body).expect("the list parses");
        assert_eq!(models[0].context_length, Some(100));
    }

    #[test]
    fn parse_models_tolerates_malformed_capability_fields() {
        // Every capability field misshapen: the model
        // keeps its row, the fields stay unreported.
        let body = r#"{"data": [
            {"id": "vendor/weird", "context_length": "lots",
             "architecture": "not-an-object", "supported_parameters": 42},
            {"id": "vendor/fallback", "context_length": "lots",
             "context_window": 4096}
        ]}"#;
        let models = parse_models(body).expect("the list still parses");
        assert_eq!(models.len(), 2, "no model is lost to a bad field");
        assert_eq!(models[0].context_length, None);
        assert_eq!(models[0].vision, None);
        assert_eq!(models[0].tools, None);
        // An unusable `context_length` falls through
        // to a usable `context_window`.
        assert_eq!(models[1].context_length, Some(4096));
    }

    #[test]
    fn capability_annotation_renders_only_what_was_reported() {
        let bare = |id: &str| ModelInfo {
            id: id.to_string(),
            context_length: None,
            vision: None,
            tools: None,
            free: false,
        };
        assert_eq!(bare("a/b").capability_annotation(), None);
        let mut m = bare("a/full");
        m.context_length = Some(128_000);
        m.vision = Some(true);
        m.tools = Some(true);
        assert_eq!(
            m.capability_annotation().as_deref(),
            Some("128k ctx · vision · tools")
        );
        // The shared context format: the editor's
        // established rule, now pinned here so the
        // two hosts cannot drift.
        let mut m = bare("a/ctx");
        m.context_length = Some(262_144);
        assert_eq!(m.capability_annotation().as_deref(), Some("262k ctx"));
        m.context_length = Some(1_000_000);
        assert_eq!(m.capability_annotation().as_deref(), Some("1M ctx"));
        m.context_length = Some(999);
        assert_eq!(m.capability_annotation().as_deref(), Some("999 ctx"));
        // Known absences render as no annotation at
        // all — omission, not a negative claim.
        let mut m = bare("a/text");
        m.vision = Some(false);
        m.tools = Some(false);
        assert_eq!(m.capability_annotation(), None);
    }

    /// Restores an env var's previous value on drop,
    /// so a panicking assertion in a test that mutates
    /// the environment cannot leak the mutation.
    struct VarRestore(&'static str, Option<std::ffi::OsString>);

    impl VarRestore {
        fn capture(name: &'static str) -> VarRestore {
            VarRestore(name, std::env::var_os(name))
        }
    }

    impl Drop for VarRestore {
        fn drop(&mut self) {
            match &self.1 {
                Some(v) => std::env::set_var(self.0, v),
                None => std::env::remove_var(self.0),
            }
        }
    }

    #[test]
    fn resolve_key_reads_the_named_variable_at_call_time() {
        // A2 characterization: the key comes from the
        // environment variable the provider names, read
        // when asked — unset, empty, and whitespace-only
        // all mean "no key"; a present value is trimmed.
        // The variable name is unique to this test, so
        // no other test can observe the mutation.
        const VAR: &str = "GEV_A2_CHAR_KEY_ONE";
        let _var = VarRestore::capture(VAR);
        std::env::remove_var(VAR);
        let provider = Provider {
            name: "Char".to_string(),
            base_url: "https://char.example/v1".to_string(),
            model: "m".to_string(),
            api_key_env: VAR.to_string(),
            auth: AuthMethod::Env,
            credential: String::new(),
        };
        assert_eq!(resolve_provider_key(&provider), None, "unset");
        std::env::set_var(VAR, "");
        assert_eq!(resolve_provider_key(&provider), None, "empty");
        std::env::set_var(VAR, "   ");
        assert_eq!(resolve_provider_key(&provider), None, "whitespace only");
        std::env::set_var(VAR, "  sk-char  ");
        assert_eq!(
            resolve_provider_key(&provider),
            Some("sk-char".to_string()),
            "a present value is trimmed"
        );
        std::env::remove_var(VAR);
        // A provider naming no variable never has a key.
        let keyless = Provider {
            api_key_env: String::new(),
            ..provider.clone()
        };
        assert_eq!(resolve_provider_key(&keyless), None);
        // `resolve_key` reads the config's named
        // variable the same way. (The method is
        // stated explicitly: this pin is about env
        // resolution, and AiConfig::default's method
        // is the default provider's — Stored since
        // the A6g completion follow-up 2.)
        let cfg = AiConfig {
            api_key_env: VAR.to_string(),
            auth: AuthMethod::Env,
            ..AiConfig::default()
        };
        assert_eq!(resolve_key(&cfg), None, "unset for the config too");
        std::env::set_var(VAR, "sk-cfg");
        assert_eq!(resolve_key(&cfg), Some("sk-cfg".to_string()));
        std::env::remove_var(VAR);
    }

    // ---- A6d: the auth-method schema and resolver ----

    #[test]
    fn a6d_explicit_auth_values_parse() {
        // All three explicit methods parse onto the
        // provider; `auth` absent derives from
        // api_key_env exactly as before A6d.
        let p = AiProviders::from_toml_str(concat!(
            "[[providers]]\nname = \"E\"\nbase_url = \"https://e.example/v1\"\napi_key_env = \"\"\nauth = \"env\"\n",
            "[[providers]]\nname = \"N\"\nbase_url = \"https://n.example/v1\"\napi_key_env = \"SOME_KEY\"\nauth = \"none\"\n",
            "[[providers]]\nname = \"S\"\nbase_url = \"https://s.example/v1\"\nauth = \"stored\"\ncredential = \"s-main\"\n",
            "[[providers]]\nname = \"D\"\nbase_url = \"https://d.example/v1\"\napi_key_env = \"D_KEY\"\n",
            "[[providers]]\nname = \"K\"\nbase_url = \"https://k.example/v1\"\n",
        ));
        assert!(p.auth_errors.is_empty(), "{:?}", p.auth_errors);
        let by_name = |n: &str| p.provider_named(n).unwrap();
        assert_eq!(by_name("E").auth, AuthMethod::Env);
        assert!(
            by_name("E").wants_key(),
            "explicit env expects a key even with an empty variable name"
        );
        assert_eq!(by_name("N").auth, AuthMethod::None);
        assert!(
            !by_name("N").wants_key(),
            "explicit none is keyless even with a variable named"
        );
        assert_eq!(by_name("S").auth, AuthMethod::Stored);
        assert_eq!(by_name("S").credential, "s-main");
        assert!(by_name("S").wants_key());
        assert_eq!(
            by_name("D").auth,
            AuthMethod::Env,
            "absent auth derives env"
        );
        assert_eq!(
            by_name("K").auth,
            AuthMethod::None,
            "absent auth + empty env derives none"
        );
        // A blank auth value is the absent spelling.
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"B\"\nbase_url = \"https://b.example/v1\"\napi_key_env = \"B_KEY\"\nauth = \"\"\n",
        );
        assert_eq!(p.provider_named("B").unwrap().auth, AuthMethod::Env);
        assert!(p.auth_errors.is_empty());
        // Values are case-insensitive, like the
        // context policy's.
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"C\"\nbase_url = \"https://c.example/v1\"\nauth = \"ENV\"\napi_key_env = \"C_KEY\"\n",
        );
        assert_eq!(p.provider_named("C").unwrap().auth, AuthMethod::Env);
        // The v1 flat shape carries the fields too.
        let cfg = AiConfig::from_toml_str(
            "base_url = \"https://f.example/v1\"\nauth = \"stored\"\ncredential = \"f-main\"\n",
        );
        assert_eq!(cfg.auth, AuthMethod::Stored);
        assert_eq!(cfg.credential, "f-main");
    }

    #[test]
    fn a6d_invalid_auth_shapes_are_rejected_and_recorded() {
        // An unrecognized explicit value: the entry
        // is rejected — never derived around — and
        // the rejection is recorded; the other
        // entries load normally.
        let p = AiProviders::from_toml_str(concat!(
            "[[providers]]\nname = \"Broken\"\nbase_url = \"https://b.example/v1\"\nauth = \"bogus\"\n",
            "[[providers]]\nname = \"Fine\"\nbase_url = \"https://f.example/v1\"\n",
        ));
        assert_eq!(p.list.len(), 1);
        assert_eq!(p.list[0].name, "Fine");
        assert_eq!(p.auth_errors.len(), 1, "{:?}", p.auth_errors);
        assert!(
            p.auth_errors[0].contains("\"Broken\""),
            "{}",
            p.auth_errors[0]
        );
        assert!(
            p.auth_errors[0].contains("\"bogus\""),
            "{}",
            p.auth_errors[0]
        );
        // `stored` without a credential reference —
        // absent, empty, or blank — is invalid the
        // same way: never silently keyless.
        for text in [
            "[[providers]]\nname = \"S\"\nbase_url = \"https://s.example/v1\"\nauth = \"stored\"\n",
            "[[providers]]\nname = \"S\"\nbase_url = \"https://s.example/v1\"\nauth = \"stored\"\ncredential = \"\"\n",
            "[[providers]]\nname = \"S\"\nbase_url = \"https://s.example/v1\"\nauth = \"stored\"\ncredential = \"  \"\n",
        ] {
            let p = AiProviders::from_toml_str(text);
            assert_eq!(p.auth_errors.len(), 1, "{text}");
            assert!(
                p.auth_errors[0].contains("credential"),
                "{}",
                p.auth_errors[0]
            );
            // The rejected entry leaves the list to
            // the built-in default — the loader's
            // empty-list discipline, with the error
            // recorded above it.
            assert_eq!(p.list, vec![Provider::default_openrouter()]);
        }
        // The flat shape rejects the same way, and
        // its rejection does not take the list down.
        let p = AiProviders::from_toml_str(concat!(
            "base_url = \"https://f.example/v1\"\nauth = \"nope\"\n",
            "[[providers]]\nname = \"Fine\"\nbase_url = \"https://f.example/v1\"\n",
        ));
        assert_eq!(p.list.len(), 1);
        assert_eq!(p.list[0].name, "Fine");
        assert_eq!(p.auth_errors.len(), 1);
    }

    // ---- A6d follow-up: the selection block ------
    // A rejected explicit selection must not fall
    // through to a substitute (the 4906606
    // characterization); resolution returns the
    // blocked stand-in, and `Session::send` refuses
    // on it. These pins are the engine half — the
    // panel and second-host pins live with their
    // hosts.

    #[test]
    fn a6d_fix_rejections_are_recorded_structured_and_ride_the_merge() {
        let p = AiProviders::from_toml_str(concat!(
            "[[providers]]\nname = \"Broken\"\nbase_url = \"https://b.example/v1\"\nauth = \"bogus\"\n",
            "[[providers]]\nname = \"Fine\"\nbase_url = \"https://f.example/v1\"\n",
        ));
        assert_eq!(p.auth_rejections.len(), 1, "{:?}", p.auth_rejections);
        assert_eq!(p.auth_rejections[0].name, "Broken");
        assert!(
            p.auth_rejections[0]
                .reason
                .contains("unrecognized auth value \"bogus\""),
            "{}",
            p.auth_rejections[0].reason
        );
        // The structured set rides the fallback
        // merge exactly like the display messages.
        let merged = p.merged_with_fallbacks(&[]);
        assert_eq!(merged.auth_rejections.len(), 1);
        assert_eq!(merged.auth_rejections[0].name, "Broken");
    }

    #[test]
    fn a6d_fix_resolve_blocks_a_rejected_pick_and_selector() {
        let text = concat!(
            "provider = \"AlsoBroken\"\n",
            "[[providers]]\nname = \"Broken\"\nbase_url = \"https://b.example/v1\"\nauth = \"bogus\"\nmodel = \"b/1\"\n",
            "[[providers]]\nname = \"AlsoBroken\"\nbase_url = \"https://a.example/v1\"\nauth = \"stored\"\nmodel = \"a/1\"\n",
            "[[providers]]\nname = \"Local\"\nbase_url = \"https://l.example/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n",
        );
        let p = AiProviders::from_toml_str(text);
        // The state pick names a rejected provider:
        // blocked — NOT the selector's provider, NOT
        // the first entry, NOT the default.
        let cfg = p.resolve(Some("Broken"), None);
        assert_eq!(cfg.provider_name, "Broken");
        assert_eq!(cfg.base_url, "", "the blocked config has no endpoint");
        let block = cfg.selection_block.expect("the block is carried");
        assert_eq!(block.provider_name, "Broken");
        assert!(block.reason.contains("unrecognized auth value"));
        // No pick: the config selector names the
        // other rejected provider — blocked the same
        // way (the pick's absence does not unblock
        // the selector's rejection).
        let cfg = p.resolve(None, None);
        assert_eq!(cfg.provider_name, "AlsoBroken");
        let block = cfg.selection_block.expect("the block is carried");
        assert!(block.reason.contains("requires a credential reference"));
        // An unselected resolution (a pick naming a
        // listed provider) is untouched by the
        // rejections around it.
        let cfg = p.resolve(Some("Local"), None);
        assert_eq!(cfg.provider_name, "Local");
        assert_eq!(cfg.base_url, "https://l.example/v1");
        assert!(cfg.selection_block.is_none());
    }

    #[test]
    fn a6d_fix_resolve_blocks_the_only_provider_instead_of_the_default() {
        // The characterized scenario C at engine
        // level: the rejected provider is the only
        // one defined and the pick names it. The
        // list's stand-in is the built-in default —
        // resolution must NOT hand it out as the
        // send target.
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"Broken\"\nbase_url = \"https://b.example/v1\"\nauth = \"bogus\"\n",
        );
        assert_eq!(p.list, vec![Provider::default_openrouter()]);
        let cfg = p.resolve(Some("Broken"), None);
        assert_eq!(cfg.provider_name, "Broken");
        assert_ne!(cfg.base_url, DEFAULT_BASE_URL);
        assert_eq!(cfg.base_url, "");
        assert!(cfg.selection_block.is_some());
        // With NO explicit selection, the same set
        // resolves to the default exactly as before:
        // the block belongs to the selection, not
        // the set.
        let cfg = p.resolve(None, None);
        assert_eq!(cfg.provider_name, "OpenRouter");
        assert!(cfg.selection_block.is_none());
    }

    #[test]
    fn a6d_fix_resolve_keeps_the_deleted_provider_fallthrough() {
        let text = concat!(
            "provider = \"Local\"\n",
            "[[providers]]\nname = \"Local\"\nbase_url = \"https://l.example/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n",
            "[[providers]]\nname = \"Other\"\nbase_url = \"https://o.example/v1\"\napi_key_env = \"\"\nmodel = \"o/1\"\n",
        );
        let p = AiProviders::from_toml_str(text);
        assert!(p.auth_rejections.is_empty());
        // A pick naming a provider absent for a
        // non-auth reason falls through to the
        // selector, as it always has — no block.
        let cfg = p.resolve(Some("Gone"), None);
        assert_eq!(cfg.provider_name, "Local");
        assert!(cfg.selection_block.is_none());
        // With no selector either, the first entry.
        let p = AiProviders::from_toml_str(concat!(
            "[[providers]]\nname = \"Local\"\nbase_url = \"https://l.example/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n",
            "[[providers]]\nname = \"Other\"\nbase_url = \"https://o.example/v1\"\napi_key_env = \"\"\nmodel = \"o/1\"\n",
        ));
        let cfg = p.resolve(Some("Gone"), None);
        assert_eq!(cfg.provider_name, "Local");
        assert!(cfg.selection_block.is_none());
        // And a deleted pick in front of a REJECTED
        // selector still blocks: the walk skips the
        // absent name and stops at the rejection.
        let p = AiProviders::from_toml_str(concat!(
            "provider = \"Broken\"\n",
            "[[providers]]\nname = \"Broken\"\nbase_url = \"https://b.example/v1\"\nauth = \"bogus\"\n",
            "[[providers]]\nname = \"Local\"\nbase_url = \"https://l.example/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n",
        ));
        let cfg = p.resolve(Some("Gone"), None);
        assert_eq!(cfg.provider_name, "Broken");
        assert!(cfg.selection_block.is_some());
    }

    /// A8d (W2): the send-time freshness comparison
    /// is field-scoped over the six security fields.
    /// Each mutation of the installed config is
    /// classified by name; the shared layers and an
    /// identical config are not changes.
    #[test]
    fn a8d_freshness_change_classifies_each_security_field() {
        let installed = AiConfig {
            provider_name: "Alpha".to_string(),
            base_url: "https://alpha.example/v1".to_string(),
            model: "a/1".to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::Stored,
            credential: "alpha-main".to_string(),
            system_prompt_extra: String::new(),
            context_policy: ContextPolicy::Full,
            selection_block: None,
        };
        assert_eq!(freshness_change(&installed, &installed.clone()), None);

        // The shared layers are not security fields:
        // drift there is not a freshness change.
        let mut fresh = installed.clone();
        fresh.system_prompt_extra = "a longer layer".to_string();
        fresh.context_policy = ContextPolicy::View;
        assert_eq!(freshness_change(&installed, &fresh), None);

        // (1) A removal block covering the selection.
        let block = SelectionBlock {
            provider_name: "Alpha".to_string(),
            reason: "provider \"Alpha\" was removed".to_string(),
        };
        let fresh = blocked_config(&block, "", ContextPolicy::Full);
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::ProviderBlocked)
        );

        // (2) A different provider resolved.
        let mut fresh = installed.clone();
        fresh.provider_name = "Beta".to_string();
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::ProviderChanged)
        );

        // (3) The full endpoint — a PATH-only change
        // on the same origin registers (the
        // comparison is not origin-only).
        let mut fresh = installed.clone();
        fresh.base_url = "https://alpha.example/v2".to_string();
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::EndpointChanged)
        );

        // (4) The authentication method.
        let mut fresh = installed.clone();
        fresh.auth = AuthMethod::Env;
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::AuthChanged)
        );

        // (5) The credential reference — the stored
        // identifier, and the env reference alike.
        let mut fresh = installed.clone();
        fresh.credential = "alpha-other".to_string();
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::CredentialChanged)
        );
        let mut fresh = installed.clone();
        fresh.api_key_env = "ALPHA_KEY".to_string();
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::CredentialChanged)
        );

        // (6) The model.
        let mut fresh = installed.clone();
        fresh.model = "a/2".to_string();
        assert_eq!(
            freshness_change(&installed, &fresh),
            Some(FreshnessChange::ModelChanged)
        );
    }

    #[test]
    fn a6f3_resolve_enforces_removal_blocks() {
        // The set as it stands after a removal
        // promoted a shadowed twin: the twin
        // (endpoint two) is the effective "Twin",
        // and the removal recorded a block on the
        // name (A6f-3, carried requirement 4).
        let text = "[[providers]]\nname = \"Twin\"\nbase_url = \"https://two.example/v1\"\nmodel = \"t/2\"\n\n[[providers]]\nname = \"Other\"\nbase_url = \"https://o.example/v1\"\nmodel = \"o/1\"\n";
        let mut p = AiProviders::from_toml_str(text);
        p.selection_blocks = vec![SelectionBlock {
            provider_name: "Twin".to_string(),
            reason: "provider \"Twin\" was removed and a different definition now stands under its name".to_string(),
        }];
        // A selection naming the blocked name stops
        // BEFORE the list lookup: the promoted twin
        // is listed, and is not sent to.
        let cfg = p.resolve(Some("Twin"), None);
        assert_eq!(cfg.provider_name, "Twin");
        assert_eq!(cfg.base_url, "", "the blocked config has no endpoint");
        assert!(cfg.selection_block.is_some());
        // The fallthrough stops too: with no
        // selection, the first entry IS the blocked
        // name.
        let cfg = p.resolve(None, None);
        assert!(cfg.selection_block.is_some());
        // A model override is not a provider
        // selection: it does not lift the block.
        let cfg = p.resolve(Some("Twin"), Some("another-model"));
        assert!(cfg.selection_block.is_some());
        // The block is name-scoped: an explicit
        // selection of a different provider
        // resolves normally.
        let cfg = p.resolve(Some("Other"), None);
        assert_eq!(cfg.provider_name, "Other");
        assert_eq!(cfg.base_url, "https://o.example/v1");
        assert!(cfg.selection_block.is_none());

        // The default stand-in: the set is the
        // built-in default alone and the block
        // names a provider no longer in the list —
        // the default does not silently inherit the
        // removed selection's sends.
        let mut p = AiProviders::from_toml_str("");
        p.selection_blocks = vec![SelectionBlock {
            provider_name: "Gone".to_string(),
            reason: "provider \"Gone\" was removed and the built-in default provider now stands in".to_string(),
        }];
        let cfg = p.resolve(None, None);
        assert_eq!(
            cfg.selection_block
                .as_ref()
                .map(|b| b.provider_name.as_str()),
            Some("Gone")
        );
        // Explicitly selecting the default itself
        // is an explicit selection, and resolves.
        let cfg = p.resolve(Some("OpenRouter"), None);
        assert!(cfg.selection_block.is_none());
        assert_eq!(cfg.base_url, DEFAULT_BASE_URL);
    }

    #[test]
    fn a6g_resolve_fallthrough_guard_covers_any_stand_in() {
        // A6g step 1 (carried requirement 2): the
        // fallthrough guard A6f-3 built for the
        // built-in default standing alone now fires
        // for ANY stand-in when a block names a
        // provider no longer in the list — the
        // removed selection's sends are inherited
        // by nobody implicitly.
        let gone_block = SelectionBlock {
            provider_name: "Gone".to_string(),
            reason: "provider \"Gone\" was removed and nothing stands under its name".to_string(),
        };
        // Stand-in: another listed provider.
        let text = "[[providers]]\nname = \"Alpha\"\nbase_url = \"https://a.example/v1\"\nmodel = \"a/1\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"https://b.example/v1\"\nmodel = \"b/1\"\n";
        let mut p = AiProviders::from_toml_str(text);
        p.selection_blocks = vec![gone_block.clone()];
        let cfg = p.resolve(None, None);
        assert_eq!(
            cfg.selection_block.as_ref().map(|b| b.provider_name.as_str()),
            Some("Gone"),
            "the listed stand-in does not inherit the removed selection"
        );
        // Stand-in: a state fallback (a merged-in
        // entry is a list entry like any other).
        let file = AiProviders::from_toml_str(
            "[[providers]]\nname = \"Alpha\"\nbase_url = \"https://a.example/v1\"\nmodel = \"a/1\"\n",
        );
        let fallback = Provider {
            name: "Fallback".to_string(),
            base_url: "https://f.example/v1".to_string(),
            model: "f/1".to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        };
        let mut p = file.merged_with_fallbacks(&[fallback]);
        p.selection_blocks = vec![gone_block.clone()];
        let cfg = p.resolve(None, None);
        assert!(cfg.selection_block.is_some(), "the fallback stand-in is guarded too");
        // The guard is name-scoped and selection
        // beats it: explicitly selecting a listed
        // provider resolves, block notwithstanding.
        let cfg = p.resolve(Some("Fallback"), None);
        assert_eq!(cfg.provider_name, "Fallback");
        assert!(cfg.selection_block.is_none());
        // A block naming a LISTED provider does
        // not extend to a different stand-in: the
        // walk's own stop and the stand-in stop
        // (above, in the A6f-3 pin) are the only
        // listed-name enforcements.
        let mut p = AiProviders::from_toml_str(text);
        p.selection_blocks = vec![SelectionBlock {
            provider_name: "Beta".to_string(),
            reason: "provider \"Beta\" was removed and a different definition now stands under its name".to_string(),
        }];
        let cfg = p.resolve(None, None);
        assert_eq!(cfg.provider_name, "Alpha");
        assert!(cfg.selection_block.is_none());
    }

    #[test]
    fn a6d_resolution_dispatches_on_the_method_alone() {
        const VAR: &str = "GEV_A6D_DISPATCH_KEY";
        let _var = VarRestore::capture(VAR);
        std::env::set_var(VAR, "sk-env-value");
        let stored_cfg = AiConfig::from_toml_str(
            "base_url = \"https://s.example/v1\"\napi_key_env = \"GEV_A6D_DISPATCH_KEY\"\nauth = \"stored\"\ncredential = \"s-main\"\n",
        );
        // Stored never consults the env variable its
        // definition also names, and with no store
        // installed it refuses as unavailable —
        // never keyless, never by another method.
        assert_eq!(
            resolve_key_outcome(&stored_cfg),
            KeyResolution::StoreUnavailable
        );
        assert_eq!(resolve_key(&stored_cfg), None);
        // None never consults anything either.
        let none_cfg = AiConfig::from_toml_str(
            "base_url = \"https://n.example/v1\"\napi_key_env = \"GEV_A6D_DISPATCH_KEY\"\nauth = \"none\"\n",
        );
        assert_eq!(resolve_key_outcome(&none_cfg), KeyResolution::NoKey);
        assert_eq!(resolve_key(&none_cfg), None);
        // Env reads the variable, as always; an
        // unset variable is the Missing class, not
        // NoKey.
        let env_cfg = AiConfig::from_toml_str(
            "base_url = \"https://e.example/v1\"\napi_key_env = \"GEV_A6D_DISPATCH_KEY\"\n",
        );
        assert_eq!(
            resolve_key_outcome(&env_cfg),
            KeyResolution::Key("sk-env-value".to_string())
        );
        std::env::remove_var(VAR);
        assert_eq!(resolve_key_outcome(&env_cfg), KeyResolution::Missing);
        // Explicit env with an empty variable name
        // still expects a key (and finds none).
        let cfg = AiProviders::from_toml_str(
            "[[providers]]\nname = \"E\"\nbase_url = \"https://e.example/v1\"\napi_key_env = \"\"\nauth = \"env\"\n",
        )
        .resolve(None, None);
        assert_eq!(resolve_key_outcome(&cfg), KeyResolution::Missing);
    }

    #[test]
    fn a6d_store_dispatch_maps_every_failure_class() {
        use std::sync::Mutex;
        struct FakeStore {
            answer: Result<String, StoreError>,
            asked: Mutex<Option<String>>,
        }
        impl CredentialStore for FakeStore {
            fn resolve_credential(&self, credential: &str) -> Result<String, StoreError> {
                *self.asked.lock().unwrap() = Some(credential.to_string());
                self.answer.clone()
            }
        }
        let cfg = AiConfig::from_toml_str(
            "base_url = \"https://s.example/v1\"\nauth = \"stored\"\ncredential = \"s-main\"\n",
        );
        let run = |answer: Result<String, StoreError>| {
            let store = FakeStore {
                answer,
                asked: Mutex::new(None),
            };
            let outcome = resolve_key_with_store(&cfg, Some(&store));
            assert_eq!(
                store.asked.lock().unwrap().as_deref(),
                Some("s-main"),
                "the store is asked for exactly the referenced credential"
            );
            outcome
        };
        assert_eq!(
            run(Ok("  sk-live  ".to_string())),
            KeyResolution::Key("sk-live".to_string()),
            "a store value is trimmed like an env value"
        );
        assert_eq!(
            run(Ok(String::new())),
            KeyResolution::CredentialAbsent,
            "an empty store value is no credential"
        );
        assert_eq!(
            run(Err(StoreError::Absent)),
            KeyResolution::CredentialAbsent
        );
        assert_eq!(
            run(Err(StoreError::Unavailable)),
            KeyResolution::StoreUnavailable
        );
        assert_eq!(run(Err(StoreError::Denied)), KeyResolution::StoreDenied);
        assert_eq!(
            run(Err(StoreError::Cancelled)),
            KeyResolution::StoreCancelled
        );
        // A store is never consulted for the other
        // methods: a panicking store proves it.
        struct PanicStore;
        impl CredentialStore for PanicStore {
            fn resolve_credential(&self, _: &str) -> Result<String, StoreError> {
                panic!("the store must not be consulted");
            }
        }
        let none_cfg =
            AiConfig::from_toml_str("base_url = \"https://n.example/v1\"\napi_key_env = \"\"\n");
        assert_eq!(
            resolve_key_with_store(&none_cfg, Some(&PanicStore)),
            KeyResolution::NoKey
        );
    }

    #[test]
    fn a6d_auth_fields_survive_resolution_and_merge() {
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"S\"\nbase_url = \"https://s.example/v1\"\nauth = \"stored\"\ncredential = \"s-main\"\nmodel = \"s/1\"\n",
        );
        let cfg = p.resolve(None, None);
        assert_eq!(cfg.auth, AuthMethod::Stored);
        assert_eq!(cfg.credential, "s-main");
        // The shared assembly carries them too.
        let cfg = config_for(&p.list[0], Some("other/model"), "", ContextPolicy::View);
        assert_eq!(cfg.auth, AuthMethod::Stored);
        assert_eq!(cfg.credential, "s-main");
        // Through the fallback merge, untouched.
        let fallback = Provider {
            name: "F".to_string(),
            base_url: "https://f.example/v1".to_string(),
            model: String::new(),
            api_key_env: String::new(),
            auth: AuthMethod::Stored,
            credential: "f-main".to_string(),
        };
        let merged = p.merged_with_fallbacks(&[fallback]);
        let f = merged.provider_named("F").unwrap();
        assert_eq!(f.auth, AuthMethod::Stored);
        assert_eq!(f.credential, "f-main");
        // And a rejection recorded on the file set
        // rides the merge to the host.
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"B\"\nbase_url = \"https://b.example/v1\"\nauth = \"bogus\"\n",
        );
        assert_eq!(p.merged_with_fallbacks(&[]).auth_errors.len(), 1);
    }

    // ------------------------------------------------
    // A6f-1 characterization: provider identity at
    // OPERATION level — the engine facts the future
    // management layer (A6f-2/3) enforces against.
    // The panel-level versions of these facts are
    // pinned in app/tests.rs (A6a group 1, group 5);
    // these pins state them where a host-free
    // management core will consume them: the merge
    // is case-SENSITIVE, name matching for picks is
    // exact, and an exact-name fallback is shadowed
    // by the file entry. The identity asymmetry
    // (validation case-insensitive, merge not) is
    // OD-1 in the A6f-1 decision document; under
    // I-3 both pins stand as written here.
    // ------------------------------------------------

    fn a6f1_fallback(name: &str, base_url: &str, model: &str) -> Provider {
        Provider {
            name: name.to_string(),
            base_url: base_url.to_string(),
            model: model.to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::None,
            credential: String::new(),
        }
    }

    #[test]
    fn a6f1_engine_merge_is_case_sensitive_and_pick_matching_is_exact() {
        // A fallback differing from a file provider
        // only by case is NOT a clash at engine
        // level: both join the effective list, in
        // order. (The panel form's duplicate check
        // would refuse to CREATE this pair; the
        // merge's rule is what existing files mean,
        // and it is exact.)
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"Mixed\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file/m\"\n",
        );
        let merged = p.merged_with_fallbacks(&[a6f1_fallback(
            "mixed",
            "http://state.example/v1",
            "state/m",
        )]);
        assert_eq!(merged.list.len(), 2);
        assert_eq!(merged.list[0].name, "Mixed");
        assert_eq!(merged.list[1].name, "mixed");
        // Name matching for the pick is exact too:
        // the fallback's own spelling selects it,
        // and a third case variant selects NEITHER
        // — resolution falls through to the first
        // entry (no selector in this file).
        let cfg = merged.resolve(Some("mixed"), None);
        assert_eq!(cfg.provider_name, "mixed");
        assert_eq!(cfg.base_url, "http://state.example/v1");
        let cfg = merged.resolve(Some("MIXED"), None);
        assert_eq!(
            cfg.provider_name, "Mixed",
            "a case-variant pick matches nothing and falls through"
        );
    }

    #[test]
    fn a6f1_engine_exact_name_fallback_is_shadowed_by_the_file_entry() {
        // The shadow rule at engine level: an
        // exact-name fallback never joins the list,
        // and a pick of that name resolves to the
        // FILE entry's fields — the fallback is
        // invisible to resolution even though it
        // remains a definition in its own home
        // (its survival there is pinned in
        // app/tests.rs).
        let p = AiProviders::from_toml_str(
            "[[providers]]\nname = \"Local\"\nbase_url = \"https://file.example/v1\"\napi_key_env = \"FILE_KEY\"\nmodel = \"file/m\"\n",
        );
        let merged = p.merged_with_fallbacks(&[a6f1_fallback(
            "Local",
            "https://state.example/v1",
            "state/m",
        )]);
        assert_eq!(merged.list.len(), 1);
        assert_eq!(merged.list[0].base_url, "https://file.example/v1");
        let cfg = merged.resolve(Some("Local"), None);
        assert_eq!(cfg.base_url, "https://file.example/v1");
        assert_eq!(cfg.api_key_env, "FILE_KEY");
        assert_eq!(cfg.model, "file/m");
    }

    #[test]
    fn a6d_append_writes_auth_lines_only_where_derivation_would_lose_them() {
        // An ordinary env provider's block is byte-
        // identical to the pre-A6d shape.
        let dir = a6a_append_dir("a6d-block-env");
        let path = dir.join("ai.toml");
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n";
        std::fs::write(&path, original).unwrap();
        let env_provider = Provider {
            name: "Two".to_string(),
            base_url: "https://two.example/v1".to_string(),
            model: "m2".to_string(),
            api_key_env: "TWO_KEY".to_string(),
            auth: AuthMethod::Env,
            credential: String::new(),
        };
        assert_eq!(
            append_provider_to_config(&path, &env_provider),
            AppendOutcome::Appended
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!(
                "{original}\n[[providers]]\nname = \"Two\"\nbase_url = \"https://two.example/v1\"\napi_key_env = \"TWO_KEY\"\nmodel = \"m2\"\n"
            )
        );
        // A stored provider's block carries both
        // auth lines, between api_key_env and model.
        let dir = a6a_append_dir("a6d-block-stored");
        let path = dir.join("ai.toml");
        std::fs::write(&path, original).unwrap();
        let stored_provider = Provider {
            name: "Vault".to_string(),
            base_url: "https://vault.example/v1".to_string(),
            model: "v1".to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::Stored,
            credential: "vault-main".to_string(),
        };
        assert_eq!(
            append_provider_to_config(&path, &stored_provider),
            AppendOutcome::Appended
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!(
                "{original}\n[[providers]]\nname = \"Vault\"\nbase_url = \"https://vault.example/v1\"\napi_key_env = \"\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v1\"\n"
            )
        );
        // The appended stored entry parses back to
        // the same provider — the block round-trips.
        let parsed = AiProviders::from_toml_str(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(parsed.provider_named("Vault"), Some(&stored_provider));
        // An explicit method that contradicts the
        // derivation (none, with a variable named)
        // is written too.
        let dir = a6a_append_dir("a6d-block-none");
        let path = dir.join("ai.toml");
        std::fs::write(&path, original).unwrap();
        let none_provider = Provider {
            name: "Quiet".to_string(),
            base_url: "https://quiet.example/v1".to_string(),
            model: String::new(),
            api_key_env: "QUIET_KEY".to_string(),
            auth: AuthMethod::None,
            credential: String::new(),
        };
        assert_eq!(
            append_provider_to_config(&path, &none_provider),
            AppendOutcome::Appended
        );
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("auth = \"none\"\n"), "{text}");
        let parsed = AiProviders::from_toml_str(&text);
        assert_eq!(parsed.provider_named("Quiet"), Some(&none_provider));
    }

    #[test]
    fn a6d_append_presence_check_counts_the_auth_fields() {
        // The A6c-3 equivalence, audited for the
        // expanded schema: the auth shape is part
        // of provider identity for the already-
        // committed check.
        let original = "[[providers]]\nname = \"One\"\nbase_url = \"https://one.example/v1\"\n";
        let stored = Provider {
            name: "Vault".to_string(),
            base_url: "https://vault.example/v1".to_string(),
            model: "v1".to_string(),
            api_key_env: String::new(),
            auth: AuthMethod::Stored,
            credential: "vault-main".to_string(),
        };
        // A committed stored append resolves as
        // already committed on retry.
        let dir = a6a_append_dir("a6d-present-stored");
        let path = dir.join("ai.toml");
        std::fs::write(&path, original).unwrap();
        assert!(matches!(
            try_append_provider_to_config(&path, &stored),
            AppendAttempt::Appended { .. }
        ));
        let after_first = std::fs::read(&path).unwrap();
        assert!(matches!(
            try_append_provider_to_config(&path, &stored),
            AppendAttempt::AlreadyCommitted
        ));
        assert_eq!(std::fs::read(&path).unwrap(), after_first);
        // Same four fields, a DIFFERENT credential:
        // not the same entry — it appends.
        let other = Provider {
            credential: "vault-other".to_string(),
            ..stored.clone()
        };
        assert!(matches!(
            try_append_provider_to_config(&path, &other),
            AppendAttempt::Appended { .. }
        ));
        // A legacy entry (no auth lines) matches a
        // provider whose method is the derivation
        // from the same fields.
        let dir = a6a_append_dir("a6d-present-legacy");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[[providers]]\nname = \"Leg\"\nbase_url = \"https://leg.example/v1\"\napi_key_env = \"LEG_KEY\"\nmodel = \"l1\"\n",
        )
        .unwrap();
        let legacy = Provider {
            name: "Leg".to_string(),
            base_url: "https://leg.example/v1".to_string(),
            model: "l1".to_string(),
            api_key_env: "LEG_KEY".to_string(),
            auth: AuthMethod::Env,
            credential: String::new(),
        };
        assert!(matches!(
            try_append_provider_to_config(&path, &legacy),
            AppendAttempt::AlreadyCommitted
        ));
        // The same entry with the method spelled
        // out explicitly matches the derived one.
        let dir = a6a_append_dir("a6d-present-explicit");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[[providers]]\nname = \"Leg\"\nbase_url = \"https://leg.example/v1\"\napi_key_env = \"LEG_KEY\"\nauth = \"env\"\nmodel = \"l1\"\n",
        )
        .unwrap();
        assert!(matches!(
            try_append_provider_to_config(&path, &legacy),
            AppendAttempt::AlreadyCommitted
        ));
        // But an entry whose explicit method
        // DIFFERS (none, over the same four fields)
        // is a different provider: it appends.
        let dir = a6a_append_dir("a6d-present-differs");
        let path = dir.join("ai.toml");
        std::fs::write(
            &path,
            "[[providers]]\nname = \"Leg\"\nbase_url = \"https://leg.example/v1\"\napi_key_env = \"LEG_KEY\"\nauth = \"none\"\nmodel = \"l1\"\n",
        )
        .unwrap();
        assert!(matches!(
            try_append_provider_to_config(&path, &legacy),
            AppendAttempt::Appended { .. }
        ));
    }

    #[test]
    fn a6d_append_outcome_mapping_by_fault_injection() {
        // The A6c-3 outcome mapping, driven
        // synthetically (A6d safeguard): the
        // post-commit durability arm cannot be
        // staged through a real directory-fsync
        // failure on demand, so it is injected at
        // the mapping seam and pinned here.
        use super::super::persist::{AppendOutcome as PersistAppend, PersistError};
        let io = || std::io::Error::new(std::io::ErrorKind::Other, "synthetic");
        assert!(matches!(
            append_attempt_from_result(Err(PersistError::PostCommitDurability(io()))),
            AppendAttempt::Appended {
                durability_uncertain: true
            }
        ));
        assert!(matches!(
            append_attempt_from_result(Ok(PersistAppend::Appended)),
            AppendAttempt::Appended {
                durability_uncertain: false
            }
        ));
        assert!(matches!(
            append_attempt_from_result(Ok(PersistAppend::Refused(AppendGate::AlreadyPresent))),
            AppendAttempt::AlreadyCommitted
        ));
        assert!(matches!(
            append_attempt_from_result(Ok(PersistAppend::Refused(AppendGate::Ineligible))),
            AppendAttempt::Ineligible
        ));
        assert!(matches!(
            append_attempt_from_result(Err(PersistError::MalformedContent)),
            AppendAttempt::Ineligible
        ));
        assert!(matches!(
            append_attempt_from_result(Err(PersistError::LockContended)),
            AppendAttempt::Failed(AppendFailure::LockContended)
        ));
        assert!(matches!(
            append_attempt_from_result(Err(PersistError::LockUnavailable(io()))),
            AppendAttempt::Failed(AppendFailure::LockUnavailable(_))
        ));
        assert!(matches!(
            append_attempt_from_result(Err(PersistError::ReadFailed(io()))),
            AppendAttempt::Failed(AppendFailure::ReadFailed(_))
        ));
        assert!(matches!(
            append_attempt_from_result(Err(PersistError::PreCommit(io()))),
            AppendAttempt::Failed(AppendFailure::PreCommit(_))
        ));
    }

    #[test]
    fn usage_line_formats_present_parts() {
        let u = Usage {
            prompt_tokens: Some(1234),
            completion_tokens: Some(567),
            cost: Some(0.004),
            raw: None,
        };
        assert_eq!(u.line(), "· 1,234 in / 567 out · $0.0040");
        let u = Usage {
            prompt_tokens: None,
            completion_tokens: None,
            cost: None,
            raw: None,
        };
        assert_eq!(u.line(), "");
    }

    // ---- A6e-E4: origins, live resolution, redirects ----

    #[test]
    fn e4_endpoint_origin_parses_and_normalizes() {
        let o = endpoint_origin("https://API.Example.com/v1").unwrap();
        assert_eq!(o.scheme, "https");
        assert_eq!(o.host, "api.example.com");
        assert_eq!(o.port, 443, "an absent port is the scheme default");
        assert_eq!(o.canonical(), "https://api.example.com:443");
        // An explicit default port is the same origin
        // as an absent one; a path never matters.
        assert_eq!(
            endpoint_origin("https://api.example.com:443/other?x=1"),
            endpoint_origin("https://api.example.com/v1")
        );
        // A non-default port is a different origin.
        assert_ne!(
            endpoint_origin("https://api.example.com:8443"),
            endpoint_origin("https://api.example.com")
        );
        // The scheme is part of the origin.
        assert_ne!(
            endpoint_origin("http://api.example.com"),
            endpoint_origin("https://api.example.com")
        );
        // Userinfo is not part of the origin.
        assert_eq!(
            endpoint_origin("https://user:pw@api.example.com/v1"),
            endpoint_origin("https://api.example.com")
        );
        // IPv6: bracketed in the URL, bare in the
        // struct, bracketed again in canonical form.
        let v6 = endpoint_origin("http://[::1]:8787/v1").unwrap();
        assert_eq!(v6.host, "::1");
        assert_eq!(v6.port, 8787);
        assert_eq!(v6.canonical(), "http://[::1]:8787");
        // Unparseable values have no origin.
        assert_eq!(endpoint_origin("api.example.com/v1"), None);
        assert_eq!(endpoint_origin("ftp://api.example.com"), None);
        assert_eq!(endpoint_origin("https://"), None);
        assert_eq!(endpoint_origin("https://api.example.com:nope"), None);
        assert_eq!(endpoint_origin(""), None);
    }

    #[test]
    fn e4_endpoint_origin_loopback_classification() {
        for url in [
            "http://localhost:8787",
            "http://localhost.",
            "http://127.0.0.1:9",
            "http://127.44.0.9",
            "http://[::1]",
        ] {
            assert!(
                endpoint_origin(url).unwrap().is_loopback(),
                "{url} is loopback"
            );
        }
        for url in [
            "http://128.0.0.1",
            "http://127.example.com",
            "http://localhost.example.com",
            "http://example.com",
            "https://192.168.0.1",
        ] {
            assert!(
                !endpoint_origin(url).unwrap().is_loopback(),
                "{url} is not loopback"
            );
        }
    }

    /// A store double for the live path: serves one
    /// envelope (or one error) from `get_credential`
    /// and counts the reads.
    struct LiveStore {
        answer: Result<CredentialEnvelope, CredentialError>,
        reads: std::sync::Mutex<usize>,
    }

    impl LiveStore {
        fn new(answer: Result<CredentialEnvelope, CredentialError>) -> LiveStore {
            LiveStore {
                answer,
                reads: std::sync::Mutex::new(0),
            }
        }
        fn reads(&self) -> usize {
            *self.reads.lock().unwrap()
        }
    }

    impl CredentialStore for LiveStore {
        fn resolve_credential(&self, _: &str) -> Result<String, StoreError> {
            panic!("the live path reads envelopes, not the resolver-facing shape")
        }
        fn get_credential(
            &self,
            _: &str,
        ) -> Result<CredentialEnvelope, CredentialError> {
            *self.reads.lock().unwrap() += 1;
            self.answer.clone()
        }
    }

    fn e4_stored_cfg(base_url: &str) -> AiConfig {
        AiConfig::from_toml_str(&format!(
            "base_url = \"{base_url}\"\nauth = \"stored\"\ncredential = \"s-main\"\nmodel = \"m\"\n"
        ))
    }

    fn e4_envelope(origin: &str, secret: &str) -> CredentialEnvelope {
        CredentialEnvelope::new(origin, secret).unwrap()
    }

    #[test]
    fn e4_live_resolution_releases_a_bound_credential() {
        // HTTPS, bound origin == destination origin:
        // the secret is released, trimmed, after
        // exactly one store read.
        let store = LiveStore::new(Ok(e4_envelope(
            "https://api.example.com:443",
            "  sk-live  ",
        )));
        let cfg = e4_stored_cfg("https://api.example.com/v1");
        assert_eq!(
            resolve_key_live(&cfg, Some(&store)),
            KeyResolution::Key("sk-live".to_string())
        );
        assert_eq!(store.reads(), 1, "one resolution, one store read");
        // The provider twin resolves identically.
        let provider = AiProviders::from_toml_str(
            "[[providers]]\nname = \"S\"\nbase_url = \"https://api.example.com/v1\"\nauth = \"stored\"\ncredential = \"s-main\"\n",
        )
        .list
        .into_iter()
        .next()
        .unwrap();
        let store = LiveStore::new(Ok(e4_envelope(
            "https://api.example.com",
            "sk-live",
        )));
        assert_eq!(
            resolve_provider_key_live(&provider, Some(&store)),
            KeyResolution::Key("sk-live".to_string())
        );
        // Loopback HTTP is a permitted destination.
        let store = LiveStore::new(Ok(e4_envelope(
            "http://127.0.0.1:8787",
            "sk-local",
        )));
        let cfg = e4_stored_cfg("http://127.0.0.1:8787/v1");
        assert_eq!(
            resolve_key_live(&cfg, Some(&store)),
            KeyResolution::Key("sk-local".to_string())
        );
    }

    #[test]
    fn e4_live_resolution_withholds_on_origin_mismatch() {
        // The hand-edited re-point: the provider now
        // points somewhere else entirely. The
        // credential exists and is withheld —
        // OriginMismatch, never CredentialAbsent.
        let store = LiveStore::new(Ok(e4_envelope(
            "https://api.example.com",
            "sk-live",
        )));
        let cfg = e4_stored_cfg("https://evil.example.net/v1");
        assert_eq!(
            resolve_key_live(&cfg, Some(&store)),
            KeyResolution::OriginMismatch
        );
        // A port change is a re-point too.
        let store = LiveStore::new(Ok(e4_envelope(
            "https://api.example.com",
            "sk-live",
        )));
        let cfg = e4_stored_cfg("https://api.example.com:8443/v1");
        assert_eq!(
            resolve_key_live(&cfg, Some(&store)),
            KeyResolution::OriginMismatch
        );
        // An endpoint whose origin cannot even be
        // parsed cannot be proven to match.
        let store = LiveStore::new(Ok(e4_envelope(
            "https://api.example.com",
            "sk-live",
        )));
        let cfg = e4_stored_cfg("api.example.com/v1");
        assert_eq!(
            resolve_key_live(&cfg, Some(&store)),
            KeyResolution::OriginMismatch
        );
    }

    #[test]
    fn e4_live_resolution_refuses_remote_http() {
        // Bound origin and destination agree — and
        // the destination is still refused: a stored
        // credential is never released to remote
        // plain HTTP.
        let store = LiveStore::new(Ok(e4_envelope(
            "http://api.example.com",
            "sk-live",
        )));
        let cfg = e4_stored_cfg("http://api.example.com/v1");
        assert_eq!(
            resolve_key_live(&cfg, Some(&store)),
            KeyResolution::InsecureDestination
        );
    }

    #[test]
    fn e4_discovery_resolution_enforces_the_same_destination_rules() {
        // Model discovery resolves a bare provider
        // (`resolve_provider_key_live` — the call
        // the panel's model fetch and the
        // standalone hosts make before any config
        // exists). It funnels into the same live
        // resolution as chat, and these pins hold
        // its own entry point to the same
        // destination rules — origin binding and
        // the HTTPS rule are enforced for
        // discovery, not only for sends (the
        // cfg-shaped pins above cover the send
        // entry; the redirect pins for both
        // transports are
        // `e4_stored_chat_request_never_follows_a_redirect`
        // and
        // `e4_stored_model_fetch_never_follows_a_redirect`).
        let provider = |base_url: &str| {
            AiProviders::from_toml_str(&format!(
                "[[providers]]\nname = \"S\"\nbase_url = \"{base_url}\"\nauth = \"stored\"\ncredential = \"s-main\"\n"
            ))
            .list
            .into_iter()
            .next()
            .unwrap()
        };
        // A mismatched bound origin refuses: the
        // credential exists and is withheld from
        // the re-pointed endpoint.
        let store = LiveStore::new(Ok(e4_envelope(
            "https://api.example.com",
            "sk-live",
        )));
        assert_eq!(
            resolve_provider_key_live(
                &provider("https://evil.example.net/v1"),
                Some(&store)
            ),
            KeyResolution::OriginMismatch
        );
        // A remote-HTTP destination refuses as
        // insecure, even when the bound origin
        // agrees with it.
        let store = LiveStore::new(Ok(e4_envelope(
            "http://api.example.com",
            "sk-live",
        )));
        assert_eq!(
            resolve_provider_key_live(
                &provider("http://api.example.com/v1"),
                Some(&store)
            ),
            KeyResolution::InsecureDestination
        );
        // Loopback HTTP resolves — the local
        // model-server case the rule excepts.
        let store = LiveStore::new(Ok(e4_envelope(
            "http://127.0.0.1:8787",
            "sk-local",
        )));
        assert_eq!(
            resolve_provider_key_live(
                &provider("http://127.0.0.1:8787/v1"),
                Some(&store)
            ),
            KeyResolution::Key("sk-local".to_string())
        );
    }

    #[test]
    fn e4_live_resolution_maps_every_store_class() {
        let cfg = e4_stored_cfg("https://api.example.com/v1");
        let run = |answer: Result<CredentialEnvelope, CredentialError>| {
            let store = LiveStore::new(answer);
            resolve_key_live(&cfg, Some(&store))
        };
        assert_eq!(
            run(Err(CredentialError::Absent)),
            KeyResolution::CredentialAbsent
        );
        assert_eq!(
            run(Err(CredentialError::Unavailable)),
            KeyResolution::StoreUnavailable
        );
        assert_eq!(
            run(Err(CredentialError::Denied)),
            KeyResolution::StoreDenied
        );
        assert_eq!(
            run(Err(CredentialError::Cancelled)),
            KeyResolution::StoreCancelled
        );
        // Integrity is its own outcome at the
        // resolver boundary (the E1 fold is
        // retired): not unavailable, not absent.
        assert_eq!(
            run(Err(CredentialError::Integrity)),
            KeyResolution::StoreIntegrity
        );
        // No store installed: unavailable, and the
        // A6d read shape agrees.
        assert_eq!(
            resolve_key_live(&cfg, None),
            KeyResolution::StoreUnavailable
        );
        // The dispatch maps the integrity class too
        // (the A6d pin's extension: FakeStore answers
        // through resolve_credential).
        struct IntegrityStore;
        impl CredentialStore for IntegrityStore {
            fn resolve_credential(&self, _: &str) -> Result<String, StoreError> {
                Err(StoreError::Integrity)
            }
        }
        assert_eq!(
            resolve_key_with_store(&cfg, Some(&IntegrityStore)),
            KeyResolution::StoreIntegrity
        );
    }

    // ---- Redirect characterization (pinned ureq 3.1.4) ----
    //
    // A recording stub: accepts a fixed number of
    // connections, records each request head + body,
    // and answers from a script of raw responses.

    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// The integration suite's discipline, adopted
    /// here (these are the lib's first socket
    /// tests): ureq reads proxy configuration from
    /// the environment, and a proxied loopback
    /// request would never reach the stub. Scrub
    /// once, before any of these tests builds an
    /// agent.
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

    #[derive(Debug, Default)]
    struct RecordedRequest {
        head: String,
        body: Vec<u8>,
    }

    fn recording_stub(
        responses: Vec<String>,
    ) -> (String, Arc<Mutex<Vec<RecordedRequest>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let sink = recorded.clone();
        std::thread::spawn(move || {
            for response in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut raw: Vec<u8> = Vec::new();
                let mut buf = [0u8; 4096];
                let head_end = loop {
                    let n = stream.read(&mut buf).unwrap_or(0);
                    if n == 0 {
                        break raw.len();
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = find_subslice(&raw, b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head = String::from_utf8_lossy(&raw[..head_end]).to_string();
                let content_length: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse().ok())
                    })
                    .unwrap_or(0);
                let mut body = raw[head_end..].to_vec();
                while body.len() < content_length {
                    let n = stream.read(&mut buf).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    body.extend_from_slice(&buf[..n]);
                }
                body.truncate(content_length);
                sink.lock().unwrap().push(RecordedRequest { head, body });
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });
        (format!("http://{addr}"), recorded)
    }

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|w| w == needle)
    }

    fn redirect_response(location: &str) -> String {
        format!(
            "HTTP/1.1 302 Found\r\nlocation: {location}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        )
    }

    fn sse_response(text: &str) -> String {
        let chunk = serde_json::json!({
            "choices": [{"delta": {"content": text}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2}
        });
        let body = format!(
            "data: {chunk}\n\ndata: {{\"choices\": [{{\"delta\": {{}}, \"finish_reason\": \"stop\"}}]}}\n\ndata: [DONE]\n\n"
        );
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        )
    }

    /// Characterization, pinned ureq 3.1.4, DEFAULT
    /// agent (what a non-stored request uses): a
    /// credentialed POST answered with a cross-origin
    /// 302 IS followed — ureq connects to the second
    /// origin and sends a follow-up request. What the
    /// second origin receives (observed on the wire,
    /// 2026-12-07): a GET for the redirect target,
    /// with the Authorization header WITHHELD (the
    /// `RedirectAuthHeaders::Never` default) — but
    /// retaining the original POST's Content-Length
    /// while the body itself is dropped, so the
    /// exchange never completes against a conforming
    /// server: ureq's follow of a body-carrying POST
    /// does not terminate. (A status-retaining
    /// 307/308, by contrast, is not followed at all:
    /// ureq-proto's redirect logic declines to
    /// re-issue a body-needing call and the request
    /// fails with "redirect failed".)
    ///
    /// Two conclusions the E4 rule rests on: header
    /// stripping alone is not the rule (the follow
    /// itself transmits to an unapproved origin, and
    /// garbles the request besides); and the default
    /// behavior is not a safe fall-back for
    /// stored-auth — which is why stored-auth
    /// disables redirects outright (next tests).
    ///
    /// The probe runs in a child process (the
    /// suite's established `current_exe`
    /// re-invocation pattern) precisely because the
    /// characterized follow does not terminate: the
    /// child records both request heads to a file
    /// and exits as soon as the second head lands,
    /// and the parent asserts on the recording.
    #[test]
    fn e4_characterize_default_agent_post_redirect_attempt() {
        const PROBE_ENV: &str = "GEV_E4_REDIRECT_PROBE";
        if let Ok(out_path) = std::env::var(PROBE_ENV) {
            // ---- Child: run the probe, record the
            // heads, exit (never returns).
            scrub_proxy_env();
            // The second origin: accept one
            // connection, read its request HEAD
            // only (the characterized follow keeps
            // the POST's Content-Length but sends
            // no body, so a body read would wait
            // forever), and hand the head over.
            let second_listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let second_addr = second_listener.local_addr().unwrap();
            let (head_tx, head_rx) = std::sync::mpsc::channel::<String>();
            std::thread::spawn(move || {
                let Ok((mut stream, _)) = second_listener.accept() else {
                    return;
                };
                let mut raw: Vec<u8> = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = stream.read(&mut buf).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if find_subslice(&raw, b"\r\n\r\n").is_some() {
                        break;
                    }
                }
                let _ = head_tx.send(String::from_utf8_lossy(&raw).to_string());
                // Park: the parent process image is
                // about to exit; nothing here may
                // answer the follow-up request.
                std::thread::sleep(Duration::from_secs(30));
            });
            let (first_base, first) = recording_stub(vec![redirect_response(
                &format!("http://{second_addr}/chat/completions"),
            )]);
            let cfg = AiConfig::from_toml_str(&format!(
                "base_url = \"{first_base}/v1\"\nmodel = \"m\"\n"
            ));
            let (tx, _rx) = std::sync::mpsc::channel();
            spawn_request(
                cfg,
                Some("sk-characterize".to_string()),
                vec![],
                tx,
                Arc::new(AtomicBool::new(false)),
            );
            match head_rx.recv_timeout(Duration::from_secs(20)) {
                Ok(second_head) => {
                    let first_head = first
                        .lock()
                        .unwrap()
                        .first()
                        .map(|r| r.head.clone())
                        .unwrap_or_default();
                    std::fs::write(
                        &out_path,
                        format!("{first_head}\n===\n{second_head}"),
                    )
                    .unwrap();
                    std::process::exit(0);
                }
                Err(_) => std::process::exit(3),
            }
        }
        // ---- Parent: re-invoke, then assert on the
        // recorded heads.
        let out_path = std::env::temp_dir().join(format!(
            "gev-e4-redirect-probe-{}-{}.txt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "client::tests::e4_characterize_default_agent_post_redirect_attempt",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(PROBE_ENV, &out_path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(45);
        let status = loop {
            match child.try_wait().unwrap() {
                Some(status) => break status,
                None if std::time::Instant::now() > deadline => {
                    let _ = child.kill();
                    panic!("the redirect probe child did not finish in time");
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        };
        assert!(
            status.success(),
            "the redirect probe child failed: {status}"
        );
        let recorded = std::fs::read_to_string(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        let (first_head, second_head) = recorded
            .split_once("\n===\n")
            .expect("the probe records both heads");
        let first_head = first_head.to_ascii_lowercase();
        let second_head_lc = second_head.to_ascii_lowercase();
        assert!(
            first_head.contains("post /v1/chat/completions"),
            "the first origin receives the POST: {first_head}"
        );
        assert!(
            first_head.contains("authorization: bearer sk-characterize"),
            "the first origin receives the credential"
        );
        let content_length = first_head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:").map(str::to_string))
            .expect("the POST carries a content-length");
        assert!(
            second_head.contains("GET /chat/completions"),
            "the follow converts the POST to a GET at the second origin: {second_head}"
        );
        assert!(
            !second_head_lc.contains("authorization"),
            "ureq's default withholds the Authorization header from the redirected call"
        );
        assert!(
            second_head_lc.contains(&format!("content-length:{content_length}")),
            "the follow retains the POST's Content-Length while dropping its body: {second_head}"
        );
    }

    /// Enforcement, chat path: a stored-auth request
    /// answered with a cross-origin redirect is NOT
    /// followed — the second origin receives no
    /// connection at all, and the turn surfaces the
    /// redirect as the error it is.
    #[test]
    fn e4_stored_chat_request_never_follows_a_redirect() {
        scrub_proxy_env();
        let (second_base, second) = recording_stub(vec![sse_response("landed")]);
        let (first_base, first) = recording_stub(vec![redirect_response(&format!(
            "{second_base}/chat/completions"
        ))]);
        let cfg = AiConfig::from_toml_str(&format!(
            "base_url = \"{first_base}/v1\"\nauth = \"stored\"\ncredential = \"s-main\"\nmodel = \"m\"\n"
        ));
        let (tx, rx) = std::sync::mpsc::channel();
        spawn_request(
            cfg,
            Some("sk-stored".to_string()),
            vec![],
            tx,
            Arc::new(AtomicBool::new(false)),
        );
        let mut errored = false;
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(10)) {
            match ev {
                AiEvent::Error(_) => {
                    errored = true;
                    break;
                }
                AiEvent::Done { .. } => break,
                _ => {}
            }
        }
        assert!(errored, "the redirect surfaces as an error, not a follow");
        let first = first.lock().unwrap();
        assert_eq!(first.len(), 1);
        assert!(
            String::from_utf8_lossy(&first[0].body).contains("\"model\":\"m\""),
            "the first origin received the request content, as sent"
        );
        drop(first);
        // Give a (hypothetical) follow a moment to
        // land, then prove nothing ever arrived.
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(
            second.lock().unwrap().len(),
            0,
            "the second origin receives nothing: no credential, no content, no connection"
        );
    }

    /// Enforcement, discovery path: `list_models`
    /// carries the credential, so the stored variant
    /// does not follow redirects either — while the
    /// plain fetch keeps the transport default
    /// (follows, header withheld), pinned here so
    /// the contrast is evidence, not assertion.
    #[test]
    fn e4_stored_model_fetch_never_follows_a_redirect() {
        scrub_proxy_env();
        let models_body = "{\"data\":[{\"id\":\"m1\"}]}";
        let ok = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            models_body.len(),
            models_body
        );
        // Stored: the redirect is an error and the
        // second origin is never contacted.
        let (second_base, second) = recording_stub(vec![ok.clone()]);
        let (first_base, _first) = recording_stub(vec![redirect_response(&format!(
            "{second_base}/models"
        ))]);
        let stored = list_models_stored(&format!("{first_base}/v1"), Some("sk-stored"));
        assert!(stored.is_err(), "the stored fetch refuses the redirect");
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(second.lock().unwrap().len(), 0);
        // Plain: the default agent follows (and the
        // credential is withheld by ureq's default).
        let (second_base, second) = recording_stub(vec![ok]);
        let (first_base, _first) = recording_stub(vec![redirect_response(&format!(
            "{second_base}/models"
        ))]);
        let plain = list_models(&format!("{first_base}/v1"), Some("sk-plain"));
        assert_eq!(
            plain.map(|v| v.len()),
            Ok(1),
            "the plain fetch follows the redirect, as before"
        );
        let second = second.lock().unwrap();
        assert_eq!(second.len(), 1);
        assert!(
            !second[0].head.to_ascii_lowercase().contains("authorization"),
            "the followed request carries no credential"
        );
    }

    // ---- test_connection (A6f-2, D5) ----
    //
    // The two steps are scripted independently
    // against the recording stub: the models
    // response is consumed first, the chat
    // response second (the operation's own
    // order).

    fn json_response(status: u16, reason: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        )
    }

    fn models_ok_response(ids: &[&str]) -> String {
        let data: Vec<serde_json::Value> = ids
            .iter()
            .map(|id| serde_json::json!({ "id": id }))
            .collect();
        json_response(200, "OK", &serde_json::json!({ "data": data }).to_string())
    }

    fn probe_provider(base_url: &str, model: &str) -> Provider {
        Provider {
            name: "Probe".to_string(),
            base_url: base_url.to_string(),
            model: model.to_string(),
            api_key_env: "PROBE_KEY".to_string(),
            auth: AuthMethod::Env,
            credential: String::new(),
        }
    }

    #[test]
    fn a6f2_test_connection_reports_both_steps_ok() {
        scrub_proxy_env();
        let (base, recorded) = recording_stub(vec![
            models_ok_response(&["m1", "m2"]),
            sse_response("pong"),
        ]);
        let provider = probe_provider(&format!("{base}/v1"), "m1");
        let report = test_connection(&provider, Some("sk-probe"));
        assert_eq!(report.models, ModelsStep::Ok { count: 2 });
        assert_eq!(report.chat, ChatStep::Ok);
        assert!(report.chat_attempted, "the chat step ran — and the outcome says so");
        assert!(report.usable());
        assert!(!report.discovery_caveat());
        let recorded = recorded.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].head.starts_with("GET /v1/models"));
        assert!(recorded[1].head.starts_with("POST /v1/chat/completions"));
        for req in recorded.iter() {
            assert!(
                req.head.to_ascii_lowercase().contains("authorization: bearer sk-probe"),
                "both steps carried the resolved key"
            );
        }
        assert!(
            String::from_utf8_lossy(&recorded[1].body).contains("\"model\":\"m1\""),
            "the chat step used the provider's configured model"
        );
    }

    // ---- GROQ-USAGE-FIX (2026-12-08) ----
    // `"usage": {"include": true}` is OpenRouter's
    // extension, not a standard field; strict
    // providers (Groq) 400 the whole request over
    // it. The body never carries it, for any host:
    // Jojo's live check (Windows, 2026-12-08)
    // confirmed OpenRouter returns usage and cost
    // automatically without the ask, so the earlier
    // openrouter.ai host gate was retired and the
    // field dropped everywhere. The standard
    // stream_options ask goes everywhere.

    fn body_for(base_url: &str) -> serde_json::Value {
        let cfg = AiConfig {
            base_url: base_url.to_string(),
            model: "m1".to_string(),
            ..Default::default()
        };
        build_request_body(&cfg, &[ChatMessage::user("hi".to_string())])
    }

    #[test]
    fn request_body_omits_usage_for_non_openrouter_hosts() {
        for base_url in [
            // Hana's repro: Groq's OpenAI-compatible API.
            "https://api.groq.com/openai/v1",
            // A lookalike host is not OpenRouter
            // (and gets no special treatment either
            // way, now that the field is gone).
            "https://openrouter.ai.example.com/v1",
            // Loopback/local providers.
            "http://localhost:11434/v1",
            // No parseable origin at all.
            "not a url",
        ] {
            let body = body_for(base_url);
            assert!(
                body.get("usage").is_none(),
                "{base_url}: no top-level usage field: {body}"
            );
            assert_eq!(
                body["stream_options"]["include_usage"], true,
                "{base_url}: the standard usage ask still goes out"
            );
        }
    }

    #[test]
    fn request_body_omits_usage_for_openrouter_hosts_too() {
        // The field is dropped for OpenRouter as
        // well: Jojo's live check (Windows,
        // 2026-12-08, nvidia/nemotron-3.5-lightning:
        // free) showed a field-less streaming
        // request still returns a final usage chunk
        // carrying tokens and cost, so no host needs
        // the ask. Host case and an explicit port
        // are covered to show no host variant brings
        // the field back.
        for base_url in [
            "https://openrouter.ai/api/v1",
            "https://OpenRouter.AI/api/v1",
            "https://openrouter.ai:443/api/v1",
        ] {
            let body = body_for(base_url);
            assert!(
                body.get("usage").is_none(),
                "{base_url}: no top-level usage field: {body}"
            );
            assert_eq!(
                body["stream_options"]["include_usage"], true,
                "{base_url}: the standard usage ask still goes out"
            );
        }
    }

    #[test]
    fn test_connection_chat_step_sends_no_usage_off_openrouter() {
        // The wire half of the pin, through
        // test_connection itself (its chat step
        // spawns the real request over the same
        // builder): the body the stub receives for
        // a non-OpenRouter host has no usage field.
        scrub_proxy_env();
        let (base, recorded) = recording_stub(vec![
            models_ok_response(&["m1"]),
            sse_response("pong"),
        ]);
        let provider = probe_provider(&format!("{base}/openai/v1"), "m1");
        let report = test_connection(&provider, Some("sk-probe"));
        assert_eq!(report.chat, ChatStep::Ok);
        let recorded = recorded.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[1].head.starts_with("POST /openai/v1/chat/completions"));
        let body: serde_json::Value =
            serde_json::from_slice(&recorded[1].body).expect("the chat body is JSON");
        assert!(
            body.get("usage").is_none(),
            "no top-level usage field on the wire: {body}"
        );
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn a6f2_test_connection_models_unsupported_chat_ok_is_usable_with_caveat() {
        scrub_proxy_env();
        let (base, _recorded) = recording_stub(vec![
            json_response(404, "Not Found", "{\"error\":{\"message\":\"no such route\"}}"),
            sse_response("pong"),
        ]);
        let provider = probe_provider(&format!("{base}/v1"), "m1");
        let report = test_connection(&provider, Some("sk-probe"));
        assert_eq!(report.models, ModelsStep::Unsupported);
        assert_eq!(report.chat, ChatStep::Ok);
        assert!(report.usable(), "chat success is the usable signal (D5)");
        assert!(report.discovery_caveat(), "…with the discovery caveat noted");
    }

    #[test]
    fn a6f2_test_connection_models_ok_chat_failed_is_not_usable() {
        scrub_proxy_env();
        let (base, _recorded) = recording_stub(vec![
            models_ok_response(&["m1"]),
            json_response(401, "Unauthorized", "{\"error\":{\"message\":\"bad key\"}}"),
        ]);
        let provider = probe_provider(&format!("{base}/v1"), "m1");
        let report = test_connection(&provider, Some("sk-probe"));
        assert_eq!(report.models, ModelsStep::Ok { count: 1 });
        assert!(
            matches!(report.chat, ChatStep::Failed(_)),
            "the chat failure is its own step's verdict: {:?}",
            report.chat
        );
        assert!(!report.usable());
        assert!(report.chat_attempted);
    }

    #[test]
    fn a6f2_test_connection_both_steps_failed() {
        scrub_proxy_env();
        let (base, _recorded) = recording_stub(vec![
            json_response(500, "Internal Server Error", "{\"error\":{\"message\":\"boom\"}}"),
            json_response(500, "Internal Server Error", "{\"error\":{\"message\":\"boom\"}}"),
        ]);
        let provider = probe_provider(&format!("{base}/v1"), "m1");
        let report = test_connection(&provider, Some("sk-probe"));
        assert!(matches!(report.models, ModelsStep::Failed(_)));
        assert!(matches!(report.chat, ChatStep::Failed(_)));
        assert!(!report.usable());
        assert!(!report.discovery_caveat());
    }

    #[test]
    fn a6f2_test_connection_without_a_model_never_attempts_chat() {
        scrub_proxy_env();
        let (base, recorded) = recording_stub(vec![models_ok_response(&["m1"])]);
        let provider = probe_provider(&format!("{base}/v1"), "");
        let report = test_connection(&provider, None);
        assert_eq!(report.models, ModelsStep::Ok { count: 1 });
        assert_eq!(report.chat, ChatStep::NotRunNoModel);
        assert!(!report.chat_attempted, "no model: no chat, no possible charge");
        assert_eq!(
            recorded.lock().unwrap().len(),
            1,
            "only the discovery request was made"
        );
    }

    #[test]
    fn a6f2_test_connection_stored_auth_follows_no_redirect_on_either_step() {
        scrub_proxy_env();
        // The second origin would happily answer —
        // which is exactly what must never happen.
        let (second_base, second) = recording_stub(vec![
            models_ok_response(&["m1"]),
            models_ok_response(&["m1"]),
        ]);
        let (base, _first) = recording_stub(vec![
            redirect_response(&format!("{second_base}/models")),
            redirect_response(&format!("{second_base}/chat/completions")),
        ]);
        let mut provider = probe_provider(&format!("{base}/v1"), "m1");
        provider.auth = AuthMethod::Stored;
        provider.credential = "s-probe".to_string();
        let report = test_connection(&provider, Some("sk-stored-probe"));
        assert!(
            matches!(report.models, ModelsStep::Failed(_)),
            "the models redirect surfaces as a failure, not a follow: {:?}",
            report.models
        );
        assert!(
            matches!(report.chat, ChatStep::Failed(_)),
            "the chat redirect surfaces as a failure, not a follow: {:?}",
            report.chat
        );
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(
            second.lock().unwrap().len(),
            0,
            "the second origin receives nothing on either step"
        );
    }

    #[test]
    fn a6f2_test_connection_never_carries_the_key_in_its_report() {
        scrub_proxy_env();
        let (base, recorded) = recording_stub(vec![
            json_response(401, "Unauthorized", "{\"error\":{\"message\":\"bad key\"}}"),
            json_response(401, "Unauthorized", "{\"error\":{\"message\":\"bad key\"}}"),
        ]);
        let provider = probe_provider(&format!("{base}/v1"), "m1");
        let report = test_connection(&provider, Some("sk-test-connection-secret"));
        assert!(
            recorded
                .lock()
                .unwrap()
                .iter()
                .all(|r| r.head.to_ascii_lowercase().contains("sk-test-connection-secret")),
            "the key really was dispatched (the no-leak assertion is not vacuous)"
        );
        let rendered = format!("{report:?}");
        assert!(
            !rendered.contains("sk-test-connection-secret"),
            "no step outcome carries the key: {rendered}"
        );
    }

    // ------------------------------------------------
    // A6f-1 writer assessment (D6): a span-based,
    // formatting-preserving writer PROTOTYPE, built
    // only to produce the evidence the writer
    // decision needs. Nothing here is production
    // code: the probe lives in this test module,
    // works on in-memory text, and is never called
    // by the engine. Its verdicts are the
    // assessment's vocabulary — Applied (the write
    // is span-safe and round-trip-verified),
    // AlreadyApplied (the parsed state already
    // equals the intended state; the A6c-3/A6d
    // already-committed pattern restated for span
    // writes), and Unmanaged (the probe cannot
    // prove span safety; under the hybrid option
    // this is the report-and-point boundary).
    //
    // How the probe earns trust in its own spans:
    // semantics come from the REAL parser (a
    // mirror of from_toml_str's entry filtering
    // over the toml::Value view, self-checked
    // against from_toml_str's actual output on
    // every call — a disagreement is a refusal,
    // never a guess), while byte spans come from
    // a string-aware line scan that must agree
    // with the parser on the entry count before
    // any span is believed.
    // ------------------------------------------------

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ProbeState {
        Normal,
        Basic,
        Literal,
        MultiBasic,
        MultiLiteral,
        Comment,
    }

    #[derive(Debug, Clone)]
    struct ProbeLine {
        start: usize,
        end: usize,
        term_len: usize,
        start_state: ProbeState,
        end_state: ProbeState,
        start_depth: i32,
    }

    fn probe_line_text<'a>(text: &'a str, line: &ProbeLine) -> &'a str {
        &text[line.start..line.end - line.term_len]
    }

    /// Split `text` into lines, tracking the TOML
    /// lexer state at each line's start and end
    /// (basic/literal strings, their multi-line
    /// forms, comments) and the Normal-state
    /// bracket depth, so a header-shaped line
    /// inside a string or an array value is never
    /// mistaken for a table header.
    fn probe_lines(text: &str) -> Vec<ProbeLine> {
        let bytes = text.as_bytes();
        let mut lines = Vec::new();
        let mut state = ProbeState::Normal;
        let mut depth: i32 = 0;
        let mut i = 0usize;
        let mut line_start = 0usize;
        let mut line_start_state = ProbeState::Normal;
        let mut line_start_depth = 0i32;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' {
                let term_len = if i > line_start && bytes[i - 1] == b'\r' {
                    2
                } else {
                    1
                };
                lines.push(ProbeLine {
                    start: line_start,
                    end: i + 1,
                    term_len,
                    start_state: line_start_state,
                    end_state: state,
                    start_depth: line_start_depth,
                });
                i += 1;
                line_start = i;
                if matches!(
                    state,
                    ProbeState::Comment | ProbeState::Basic | ProbeState::Literal
                ) {
                    state = ProbeState::Normal;
                }
                line_start_state = state;
                line_start_depth = depth;
                continue;
            }
            match state {
                ProbeState::Normal => match b {
                    b'#' => state = ProbeState::Comment,
                    b'"' => {
                        if bytes[i..].starts_with(b"\"\"\"") {
                            state = ProbeState::MultiBasic;
                            i += 2;
                        } else {
                            state = ProbeState::Basic;
                        }
                    }
                    b'\'' => {
                        if bytes[i..].starts_with(b"'''") {
                            state = ProbeState::MultiLiteral;
                            i += 2;
                        } else {
                            state = ProbeState::Literal;
                        }
                    }
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    _ => {}
                },
                ProbeState::Basic => {
                    if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1] != b'\n' {
                        i += 1;
                    } else if b == b'"' {
                        state = ProbeState::Normal;
                    }
                }
                ProbeState::Literal => {
                    if b == b'\'' {
                        state = ProbeState::Normal;
                    }
                }
                ProbeState::MultiBasic => {
                    if b == b'\\' && i + 1 < bytes.len() && bytes[i + 1] != b'\n' {
                        i += 1;
                    } else if bytes[i..].starts_with(b"\"\"\"") {
                        state = ProbeState::Normal;
                        i += 2;
                    }
                }
                ProbeState::MultiLiteral => {
                    if bytes[i..].starts_with(b"'''") {
                        state = ProbeState::Normal;
                        i += 2;
                    }
                }
                ProbeState::Comment => {}
            }
            i += 1;
        }
        if line_start < bytes.len() {
            lines.push(ProbeLine {
                start: line_start,
                end: bytes.len(),
                term_len: 0,
                start_state: line_start_state,
                end_state: state,
                start_depth: line_start_depth,
            });
        }
        lines
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ProbeHeader {
        Providers,
        Other,
    }

    /// Classify a line (already known to start in
    /// Normal state at bracket depth 0) as a table
    /// header. Only the exact `[[providers]]`
    /// spelling — the one the append gate admits —
    /// is a providers header; anything else
    /// header-shaped is Other (it ends an entry
    /// region, and if the parser counts an entry
    /// the scan missed, the agreement check
    /// refuses the file).
    fn probe_header(content: &str) -> Option<ProbeHeader> {
        let t = content.trim_start();
        if !t.starts_with('[') {
            return None;
        }
        if let Some(rest) = t.strip_prefix("[[providers]]") {
            let rest = rest.trim_start();
            if rest.is_empty() || rest.starts_with('#') {
                return Some(ProbeHeader::Providers);
            }
        }
        Some(ProbeHeader::Other)
    }

    /// The bare key of a `key = value` line, when
    /// the line has that shape with a bare key.
    /// Quoted and dotted keys return None — the
    /// probe cannot classify them, which the
    /// per-entry safety check turns into an
    /// Unmanaged verdict for the affected entry.
    fn probe_field_key(content: &str) -> Option<String> {
        let t = content.trim_start();
        let mut end = 0usize;
        for (i, c) in t.char_indices() {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                if i == 0 && c.is_ascii_digit() {
                    return None;
                }
                end = i + c.len_utf8();
            } else {
                break;
            }
        }
        if end == 0 {
            return None;
        }
        let rest = t[end..].trim_start();
        if rest.starts_with('=') && !rest.starts_with("==") {
            Some(t[..end].to_string())
        } else {
            None
        }
    }

    #[derive(Debug, Clone)]
    struct ProbeField {
        key: String,
        line: usize,
        value_last_line: usize,
    }

    #[derive(Debug, Clone)]
    struct ProbeEntry {
        header_line: usize,
        /// First line of the remove span: the
        /// attached comment block's first line, or
        /// the header line when no block attaches.
        /// (Attachment rule: the maximal run of
        /// comment-only lines directly above the
        /// header, with no blank line between.)
        attach_line: usize,
        /// The entry's last field line — the end of
        /// its content. Comments and blank lines
        /// after the last field line are NOT part
        /// of the entry (they are the file's
        /// trailing matter in that region).
        last_field_line: usize,
        fields: Vec<ProbeField>,
        /// Why this entry's span is not provable,
        /// when it is not.
        unsafe_reason: Option<String>,
    }

    impl ProbeEntry {
        fn field(&self, key: &str) -> Option<&ProbeField> {
            self.fields.iter().find(|f| f.key == key)
        }
    }

    const PROBE_KNOWN_KEYS: [&str; 6] = [
        "name",
        "base_url",
        "api_key_env",
        "auth",
        "credential",
        "model",
    ];

    /// Scan `text` for provider entry spans and
    /// validate them against the parsed document.
    /// Returns the entries (in document order,
    /// index-aligned with the parser's raw
    /// `providers` array) or an Unmanaged reason
    /// for the whole file.
    fn probe_scan(text: &str) -> Result<Vec<ProbeEntry>, String> {
        let value: toml::Value =
            toml::from_str(text).map_err(|_| "the file does not parse as TOML".to_string())?;
        let empty: &[toml::Value] = &[];
        let raw_entries: &[toml::Value] = match value.get("providers") {
            None => empty,
            Some(toml::Value::Array(items)) => items,
            Some(_) => return Err("the providers key is not an array of tables".to_string()),
        };
        if raw_entries.iter().any(|e| !e.is_table()) {
            return Err("a providers element is not a table".to_string());
        }
        let lines = probe_lines(text);
        let mut entries: Vec<ProbeEntry> = Vec::new();
        let mut current: Option<ProbeEntry> = None;
        for (idx, line) in lines.iter().enumerate() {
            let content = probe_line_text(text, line);
            if line.start_state == ProbeState::Normal && line.start_depth == 0 {
                if let Some(header) = probe_header(content) {
                    if let Some(entry) = current.take() {
                        entries.push(entry);
                    }
                    if header == ProbeHeader::Providers {
                        // Attached comment block:
                        // comment-only lines directly
                        // above, no blank between.
                        let mut attach = idx;
                        while attach > 0 {
                            let above = &lines[attach - 1];
                            let above_text = probe_line_text(text, above);
                            if above.start_state == ProbeState::Normal
                                && above_text.trim_start().starts_with('#')
                            {
                                attach -= 1;
                            } else {
                                break;
                            }
                        }
                        current = Some(ProbeEntry {
                            header_line: idx,
                            attach_line: attach,
                            last_field_line: idx,
                            fields: Vec::new(),
                            unsafe_reason: None,
                        });
                    }
                    continue;
                }
            }
            if let Some(entry) = current.as_mut() {
                if line.start_state == ProbeState::Normal && line.start_depth == 0 {
                    if let Some(key) = probe_field_key(content) {
                        // The value ends on the
                        // first line at or after this
                        // one whose end state is a
                        // line-scoped one (a scalar
                        // ends here; a multi-line
                        // string ends where it
                        // closes).
                        let mut last = idx;
                        while last < lines.len()
                            && !matches!(
                                lines[last].end_state,
                                ProbeState::Normal | ProbeState::Comment
                            )
                        {
                            last += 1;
                        }
                        if last >= lines.len() {
                            return Err(
                                "a field value does not terminate within the file".to_string()
                            );
                        }
                        entry.fields.push(ProbeField {
                            key,
                            line: idx,
                            value_last_line: last,
                        });
                        entry.last_field_line = last;
                    }
                }
            }
        }
        if let Some(entry) = current.take() {
            entries.push(entry);
        }
        if entries.len() != raw_entries.len() {
            return Err(format!(
                "the scan finds {} entry spans but the parser counts {} entries — span safety cannot be proven",
                entries.len(),
                raw_entries.len()
            ));
        }
        // Per-entry safety: every known key the
        // parser sees (as a string) must have
        // exactly one field line in the span, or
        // the probe cannot prove it would edit the
        // line the parser reads.
        for (entry, raw) in entries.iter_mut().zip(raw_entries.iter()) {
            for key in PROBE_KNOWN_KEYS {
                let parser_sees = raw.get(key).is_some_and(|v| v.is_str());
                let found = entry.fields.iter().filter(|f| f.key == key).count();
                if parser_sees && found != 1 {
                    entry.unsafe_reason = Some(format!(
                        "the parser sees a `{key}` the scan cannot locate as exactly one field line (quoted or dotted key?)"
                    ));
                }
                if !parser_sees && found > 0 {
                    entry.unsafe_reason = Some(format!(
                        "the scan sees a `{key}` line the parser does not read as a string"
                    ));
                }
            }
        }
        Ok(entries)
    }

    /// The effective provider list with, for each
    /// entry, the raw `[[providers]]` index it came
    /// from (`usize::MAX` for the synthesized flat
    /// provider and the built-in default). This is
    /// a mirror of `AiProviders::from_toml_str`'s
    /// filtering (trim, skip unusable, first-wins
    /// on exact names, `interpret_auth`), and it
    /// SELF-CHECKS against the real parser's
    /// output: any disagreement is an error, so a
    /// mirror bug degrades to a refusal, never to
    /// a wrong span.
    fn probe_effective(
        text: &str,
    ) -> Result<(Vec<Provider>, Vec<usize>), String> {
        let value: toml::Value =
            toml::from_str(text).map_err(|_| "the file does not parse as TOML".to_string())?;
        let parsed = AiProviders::from_toml_str(text);
        let (list, raw_idx) = probe_mirror(&value);
        if list != parsed.list {
            return Err(
                "the probe's mirror of the parser disagrees with the parser — refusing"
                    .to_string(),
            );
        }
        Ok((list, raw_idx))
    }

    /// The mirror itself, over an already-parsed
    /// document — also used to MODEL a post-write
    /// state (the document with one raw entry
    /// replaced or removed), which is how the
    /// probe knows the intended effective set even
    /// when a write changes the dedup landscape
    /// (removing the effective entry of a
    /// duplicated name promotes the shadowed one;
    /// a rename can shadow a later entry).
    fn probe_mirror(value: &toml::Value) -> (Vec<Provider>, Vec<usize>) {
        let raw_str = |t: &toml::Value, k: &str| -> Option<String> {
            t.get(k).and_then(|v| v.as_str()).map(str::to_string)
        };
        let trimmed = |t: &toml::Value, k: &str| -> String {
            raw_str(t, k).as_deref().map(str::trim).unwrap_or_default().to_string()
        };
        let mut list: Vec<Provider> = Vec::new();
        let mut raw_idx: Vec<usize> = Vec::new();
        // The v1 flat synthesis, mirrored (the
        // root Value IS the top-level table).
        let flat_present = value.get("base_url").is_some()
            || value.get("model").is_some()
            || value.get("api_key_env").is_some();
        if flat_present {
            let t = &value;
            let mut flat = AiConfig::default();
            if let Some(v) = raw_str(t, "base_url").filter(|s| !s.trim().is_empty()) {
                flat.base_url = v.trim().trim_end_matches('/').to_string();
            }
            if let Some(v) = raw_str(t, "model").filter(|s| !s.trim().is_empty()) {
                flat.model = v.trim().to_string();
            }
            if let Some(v) = raw_str(t, "api_key_env") {
                flat.api_key_env = v.trim().to_string();
            }
            let name = if flat.base_url.contains("openrouter.ai") {
                "OpenRouter"
            } else {
                "default"
            };
            if let Ok((auth, credential)) = interpret_auth(
                raw_str(t, "auth").as_deref(),
                &flat.api_key_env,
                raw_str(t, "credential").as_deref(),
            ) {
                list.push(Provider {
                    name: name.to_string(),
                    base_url: flat.base_url,
                    model: flat.model,
                    api_key_env: flat.api_key_env,
                    auth,
                    credential,
                });
                raw_idx.push(usize::MAX);
            }
        }
        let empty: &[toml::Value] = &[];
        let raw_entries: &[toml::Value] = match value.get("providers") {
            Some(toml::Value::Array(items)) => items,
            _ => empty,
        };
        for (i, entry) in raw_entries.iter().enumerate() {
            let name = trimmed(entry, "name");
            let base_url_raw = trimmed(entry, "base_url");
            if name.is_empty() || base_url_raw.is_empty() {
                continue;
            }
            if list.iter().any(|p| p.name == name) {
                continue;
            }
            let api_key_env = trimmed(entry, "api_key_env");
            let Ok((auth, credential)) = interpret_auth(
                raw_str(entry, "auth").as_deref(),
                &api_key_env,
                raw_str(entry, "credential").as_deref(),
            ) else {
                continue;
            };
            list.push(Provider {
                name,
                base_url: base_url_raw.trim_end_matches('/').to_string(),
                model: trimmed(entry, "model"),
                api_key_env,
                auth,
                credential,
            });
            raw_idx.push(i);
        }
        if list.is_empty() {
            list.push(Provider::default_openrouter());
            raw_idx.push(usize::MAX);
        }
        (list, raw_idx)
    }

    /// The effective set the parser would compute
    /// if raw entry `raw` carried exactly
    /// `target`'s definition (modeled on the
    /// document, not on the effective list, so
    /// dedup side effects — a rename shadowing a
    /// later entry — are modeled too). The modeled
    /// entry states its auth explicitly, which
    /// `interpret_auth` reads back as the target's
    /// method in every case the writer can
    /// produce.
    fn probe_modeled_after_edit(text: &str, raw: usize, target: &Provider) -> Vec<Provider> {
        let mut value: toml::Value = toml::from_str(text).unwrap();
        let mut table = toml::map::Map::new();
        table.insert("name".into(), toml::Value::String(target.name.clone()));
        table.insert(
            "base_url".into(),
            toml::Value::String(target.base_url.clone()),
        );
        table.insert(
            "api_key_env".into(),
            toml::Value::String(target.api_key_env.clone()),
        );
        table.insert("model".into(), toml::Value::String(target.model.clone()));
        table.insert(
            "auth".into(),
            toml::Value::String(target.auth.as_str().to_string()),
        );
        if !target.credential.is_empty() {
            table.insert(
                "credential".into(),
                toml::Value::String(target.credential.clone()),
            );
        }
        if let Some(toml::Value::Array(items)) = value.get_mut("providers") {
            if raw < items.len() {
                items[raw] = toml::Value::Table(table);
            }
        }
        probe_mirror(&value).0
    }

    /// The effective set the parser would compute
    /// with raw entry `raw` deleted from the
    /// document (promotions of shadowed duplicates
    /// included).
    fn probe_modeled_after_remove(text: &str, raw: usize) -> Vec<Provider> {
        let mut value: toml::Value = toml::from_str(text).unwrap();
        if let Some(toml::Value::Array(items)) = value.get_mut("providers") {
            if raw < items.len() {
                items.remove(raw);
            }
        }
        probe_mirror(&value).0
    }

    #[derive(Debug, PartialEq)]
    enum ProbeVerdict {
        Applied(String),
        AlreadyApplied,
        Unmanaged(String),
    }

    fn probe_applied(v: ProbeVerdict) -> String {
        match v {
            ProbeVerdict::Applied(text) => text,
            other => panic!("expected Applied, got {other:?}"),
        }
    }

    /// The lines a field of the target entry
    /// should carry, in the append block's own
    /// discipline (`provider_block`): the four
    /// original fields always; an `auth` line only
    /// where the derivation from `api_key_env`
    /// would lose the method; a `credential` line
    /// whenever a reference is named.
    fn probe_desired_line(target: &Provider, key: &str) -> Option<String> {
        let value: Option<&str> = match key {
            "name" => Some(target.name.as_str()),
            "base_url" => Some(target.base_url.as_str()),
            "api_key_env" => Some(target.api_key_env.as_str()),
            "model" => Some(target.model.as_str()),
            "auth" => {
                if target.auth != AuthMethod::derive(&target.api_key_env) {
                    Some(target.auth.as_str())
                } else {
                    None
                }
            }
            "credential" => {
                if target.credential.is_empty() {
                    None
                } else {
                    Some(&target.credential)
                }
            }
            _ => None,
        };
        value.map(|v| format!("{key} = {}", toml_basic_string(v)))
    }

    fn probe_field_value(p: &Provider, key: &str) -> String {
        match key {
            "name" => p.name.clone(),
            "base_url" => p.base_url.clone(),
            "api_key_env" => p.api_key_env.clone(),
            "model" => p.model.clone(),
            "auth" => p.auth.as_str().to_string(),
            "credential" => p.credential.clone(),
            _ => String::new(),
        }
    }

    /// Reassemble `text` with per-line
    /// replacements/deletions and insert-after
    /// lines applied. Line indices refer to
    /// `lines` (from `probe_lines` on the same
    /// text); bytes outside the touched lines are
    /// copied verbatim.
    fn probe_reassemble(
        text: &str,
        lines: &[ProbeLine],
        replace: &std::collections::BTreeMap<usize, Option<String>>,
        insert_after: &std::collections::BTreeMap<usize, Vec<String>>,
    ) -> String {
        let mut out = String::with_capacity(text.len());
        for (idx, line) in lines.iter().enumerate() {
            match replace.get(&idx) {
                Some(Some(new_content)) => {
                    out.push_str(new_content);
                    out.push_str(&text[line.end - line.term_len..line.end]);
                }
                Some(None) => {}
                None => out.push_str(&text[line.start..line.end]),
            }
            if let Some(extra) = insert_after.get(&idx) {
                for extra_line in extra {
                    out.push_str(extra_line);
                }
            }
        }
        out
    }

    fn probe_line_terminator(text: &str, lines: &[ProbeLine], idx: usize) -> String {
        let line = &lines[idx];
        text[line.end - line.term_len..line.end].to_string()
    }

    fn probe_indent(text: &str, lines: &[ProbeLine], idx: usize) -> String {
        let content = probe_line_text(text, &lines[idx]);
        let trimmed = content.trim_start();
        content[..content.len() - trimmed.len()].to_string()
    }

    /// PROTOTYPE edit: rewrite the first
    /// EFFECTIVE provider named `name` so it
    /// parses to `target`, changing only lines
    /// inside that entry's span. `target` is in
    /// the parser's normalized form (as the
    /// management layer would hold it: trimmed,
    /// base_url without trailing slashes).
    fn probe_edit(text: &str, name: &str, target: &Provider) -> ProbeVerdict {
        let entries = match probe_scan(text) {
            Ok(e) => e,
            Err(reason) => return ProbeVerdict::Unmanaged(reason),
        };
        let (list, raw_idx) = match probe_effective(text) {
            Ok(pair) => pair,
            Err(reason) => return ProbeVerdict::Unmanaged(reason),
        };
        let Some(pos) = list.iter().position(|p| p.name == name) else {
            // A rename that already landed leaves
            // the target itself in the list.
            if target.name != name && list.iter().any(|p| p == target) {
                return ProbeVerdict::AlreadyApplied;
            }
            return ProbeVerdict::Unmanaged(format!(
                "no effective provider named {name} to edit"
            ));
        };
        let current = &list[pos];
        if current == target {
            return ProbeVerdict::AlreadyApplied;
        }
        if target.name.trim().is_empty() || target.base_url.trim().is_empty() {
            return ProbeVerdict::Unmanaged(
                "invalid target: a provider needs a name and a base URL".to_string(),
            );
        }
        if target.auth == AuthMethod::Stored && target.credential.is_empty() {
            return ProbeVerdict::Unmanaged(
                "invalid target: auth = \"stored\" requires a credential reference".to_string(),
            );
        }
        let raw = raw_idx[pos];
        if raw == usize::MAX {
            return ProbeVerdict::Unmanaged(
                "the target is the synthesized flat/default provider — it has no [[providers]] span"
                    .to_string(),
            );
        }
        let entry = &entries[raw];
        if let Some(reason) = &entry.unsafe_reason {
            return ProbeVerdict::Unmanaged(reason.clone());
        }
        let lines = probe_lines(text);
        // The fields the edit names: those whose
        // target value differs from the current
        // parsed value.
        let named: Vec<&str> = PROBE_KNOWN_KEYS
            .iter()
            .copied()
            .filter(|k| probe_field_value(current, k) != probe_field_value(target, k))
            .collect();
        let mut replace: std::collections::BTreeMap<usize, Option<String>> =
            std::collections::BTreeMap::new();
        let mut insert_after: std::collections::BTreeMap<usize, Vec<String>> =
            std::collections::BTreeMap::new();
        // Insertion anchor: the last field line at
        // or before the missing field's canonical
        // position, else the header line.
        let entry_indent = entry
            .fields
            .first()
            .map(|f| probe_indent(text, &lines, f.line))
            .unwrap_or_default();
        let file_term = lines
            .iter()
            .position(|l| l.term_len > 0)
            .map(|i| probe_line_terminator(text, &lines, i))
            .unwrap_or_else(|| "\n".to_string());
        let anchor_for = |key: &str, fields: &[ProbeField]| -> usize {
            let order = PROBE_KNOWN_KEYS.iter().position(|k| *k == key).unwrap();
            let mut anchor = None;
            for f in fields {
                let fo = PROBE_KNOWN_KEYS.iter().position(|k| *k == f.key).unwrap_or(usize::MAX);
                if fo < order {
                    anchor = Some(f.value_last_line);
                }
            }
            anchor.unwrap_or(entry.header_line)
        };
        for key in PROBE_KNOWN_KEYS {
            let is_named = named.contains(&key);
            if key == "auth" && !is_named {
                // Companion rule: an api_key_env
                // change must not silently change
                // the effective method. An explicit
                // auth line already pins it; with no
                // line, the derivation rules — so if
                // the new env derives a different
                // method than the current one, the
                // current method is written
                // explicitly.
                if named.contains(&"api_key_env")
                    && entry.field("auth").is_none()
                    && AuthMethod::derive(&target.api_key_env) != current.auth
                {
                    let anchor = anchor_for("auth", &entry.fields);
                    let term = if anchor == entry.header_line {
                        file_term.clone()
                    } else {
                        probe_line_terminator(text, &lines, anchor)
                    };
                    insert_after.entry(anchor).or_default().push(format!(
                        "{entry_indent}auth = {}{term}",
                        toml_basic_string(current.auth.as_str())
                    ));
                }
                continue;
            }
            if !is_named {
                continue;
            }
            match (probe_desired_line(target, key), entry.field(key)) {
                (Some(_), Some(field)) => {
                    let indent = probe_indent(text, &lines, field.line);
                    // Replace the field's whole line
                    // range (a multi-line value takes
                    // its lines with it).
                    let desired = probe_desired_line(target, key).unwrap();
                    replace.insert(field.line, Some(format!("{indent}{desired}")));
                    for extra in (field.line + 1)..=field.value_last_line {
                        replace.insert(extra, None);
                    }
                }
                (Some(desired), None) => {
                    let anchor = anchor_for(key, &entry.fields);
                    let term = if anchor == entry.header_line {
                        file_term.clone()
                    } else {
                        probe_line_terminator(text, &lines, anchor)
                    };
                    insert_after
                        .entry(anchor)
                        .or_default()
                        .push(format!("{entry_indent}{desired}{term}"));
                }
                (None, Some(field)) => {
                    for doomed in field.line..=field.value_last_line {
                        replace.insert(doomed, None);
                    }
                }
                (None, None) => {}
            }
        }
        let out = probe_reassemble(text, &lines, &replace, &insert_after);
        // The probe never returns an unverified
        // write: the output must parse to exactly
        // the intended effective set (modeled on
        // the document, so dedup side effects of
        // the edit itself are accounted for).
        let intended = probe_modeled_after_edit(text, raw, target);
        match probe_effective(&out) {
            Ok((after, _)) if after == intended => ProbeVerdict::Applied(out),
            Ok(_) => ProbeVerdict::Unmanaged(
                "the post-write parse does not match the intended effective set".to_string(),
            ),
            Err(reason) => ProbeVerdict::Unmanaged(format!(
                "the post-write parse cannot be verified: {reason}"
            )),
        }
    }

    /// PROTOTYPE remove: delete the span of the
    /// entry carrying `expected` (the full
    /// six-field definition, as the management
    /// layer holds it from the effective list).
    /// Already-applied detection compares PARSED
    /// state: when no effective entry equals
    /// `expected`, the removal's intended end
    /// state already holds — including the case
    /// where a shadowed duplicate has surfaced in
    /// its place, which a retry must NOT remove.
    fn probe_remove(text: &str, expected: &Provider) -> ProbeVerdict {
        let entries = match probe_scan(text) {
            Ok(e) => e,
            Err(reason) => return ProbeVerdict::Unmanaged(reason),
        };
        let (list, raw_idx) = match probe_effective(text) {
            Ok(pair) => pair,
            Err(reason) => return ProbeVerdict::Unmanaged(reason),
        };
        let Some(pos) = list.iter().position(|p| p == expected) else {
            return ProbeVerdict::AlreadyApplied;
        };
        let raw = raw_idx[pos];
        if raw == usize::MAX {
            return ProbeVerdict::Unmanaged(
                "the target is the synthesized flat/default provider — it has no [[providers]] span"
                    .to_string(),
            );
        }
        let entry = &entries[raw];
        if let Some(reason) = &entry.unsafe_reason {
            return ProbeVerdict::Unmanaged(reason.clone());
        }
        let lines = probe_lines(text);
        let mut replace: std::collections::BTreeMap<usize, Option<String>> =
            std::collections::BTreeMap::new();
        for doomed in entry.attach_line..=entry.last_field_line {
            replace.insert(doomed, None);
        }
        // Blank-line seam rule: the removal must
        // not leave a blank-line run at the seam,
        // nor a leading/trailing blank line the
        // entry's separator created. If a blank
        // line precedes the span and a blank line
        // (or EOF) follows it, the preceding blank
        // is consumed too; at the file's start, a
        // following blank is consumed instead.
        let before = entry.attach_line.checked_sub(1);
        let after = entry.last_field_line + 1;
        let is_blank = |idx: usize, lines: &[ProbeLine]| {
            probe_line_text(text, &lines[idx]).trim().is_empty()
        };
        if let Some(b) = before {
            if is_blank(b, &lines) && (after >= lines.len() || is_blank(after, &lines)) {
                replace.insert(b, None);
            }
        } else if after < lines.len() && is_blank(after, &lines) {
            replace.insert(after, None);
        }
        let out = probe_reassemble(
            text,
            &lines,
            &replace,
            &std::collections::BTreeMap::new(),
        );
        // The intended post-state is modeled on
        // the document: deleting the effective
        // entry of a duplicated name PROMOTES the
        // shadowed duplicate into the effective
        // list — the same result as deleting the
        // block by hand — so "list minus entry"
        // would be the wrong expectation.
        let intended = probe_modeled_after_remove(text, raw);
        match probe_effective(&out) {
            Ok((after_list, _)) if after_list == intended => ProbeVerdict::Applied(out),
            Ok(_) => ProbeVerdict::Unmanaged(
                "the post-write parse does not match the intended effective set".to_string(),
            ),
            Err(reason) => ProbeVerdict::Unmanaged(format!(
                "the post-write parse cannot be verified: {reason}"
            )),
        }
    }

    // ------------------------------------------------
    // A6f-1 writer assessment: the corpus. Each cell
    // is a real-shaped ai.toml (the brief's §2 list)
    // run through the probe with byte-level
    // assertions: for the small files the FULL
    // expected output is written out by hand; for
    // the template, the span property (bytes
    // outside the span identical) plus verbatim
    // survival of the parts a writer must never
    // eat. Round-trips go through the real
    // AiProviders::from_toml_str.
    // ------------------------------------------------

    fn probe_list(text: &str) -> Vec<Provider> {
        AiProviders::from_toml_str(text).list
    }

    /// The span property: `output` carries
    /// `input`'s bytes before `span_start` and
    /// from `span_end` on, verbatim.
    fn assert_outside_span(input: &str, output: &str, span_start: usize, span_end: usize) {
        assert!(
            output.starts_with(&input[..span_start]),
            "bytes before the span changed"
        );
        assert!(
            output.ends_with(&input[span_end..]),
            "bytes after the span changed"
        );
    }

    #[test]
    fn a6f1_probe_template_edit_and_remove_preserve_everything_else() {
        let entries = probe_scan(AI_TEMPLATE).unwrap();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        // The "# Shown in the panel..." comment sits
        // AFTER the header (inside the entry); the
        // line above the header is blank, so nothing
        // attaches.
        assert_eq!(entry.attach_line, entry.header_line);
        let lines = probe_lines(AI_TEMPLATE);
        let current = probe_list(AI_TEMPLATE)[0].clone();
        assert_eq!(current.name, "OpenRouter");

        // Edit: only the model changes.
        let mut target = current.clone();
        target.model = "vendor/other:free".to_string();
        let out = probe_applied(probe_edit(AI_TEMPLATE, "OpenRouter", &target));
        assert_outside_span(
            AI_TEMPLATE,
            &out,
            lines[entry.header_line].start,
            lines[entry.last_field_line].end,
        );
        // Interior comments and the trailing
        // documentation block survive verbatim.
        assert!(out.contains("# Shown in the panel's provider switcher."));
        assert!(out.contains("# A keyless local provider looks like this (uncomment"));
        assert!(out.contains("model = \"vendor/other:free\""));
        assert_eq!(probe_list(&out), vec![target]);

        // Remove: the entry goes; the [gevcard]
        // table and the trailing documentation
        // block (which sits after the entry's last
        // field line) survive verbatim. The blank
        // line separating [gevcard] from the entry
        // is consumed by the seam rule (a blank
        // follows the span too).
        let out = probe_applied(probe_remove(AI_TEMPLATE, &current));
        let blank_before = entry.header_line - 1;
        assert!(probe_line_text(AI_TEMPLATE, &lines[blank_before]).trim().is_empty());
        let expected = format!(
            "{}{}",
            &AI_TEMPLATE[..lines[blank_before].start],
            &AI_TEMPLATE[lines[entry.last_field_line].end..]
        );
        assert_eq!(out, expected);
        assert!(out.contains("[gevcard]\nstorage = \"auto\""));
        assert!(out.contains("# A keyless local provider looks like this (uncomment"));
        // No entry span remains (the trailing
        // documentation still shows a COMMENTED
        // "# [[providers]]" example — content, not
        // structure; the scan is the authority).
        assert!(probe_scan(&out).unwrap().is_empty());
        // Removing the last entry returns the file
        // to the parser's empty-file behaviour: the
        // built-in default stands in, exactly as
        // for an ai.toml with no entries today.
        assert_eq!(probe_list(&out), vec![Provider::default_openrouter()]);
    }

    const A6F1_HAND: &str = r##"# My providers — hand maintained.

provider = "Two"
x_top_unknown = 42

[[providers]]
# the main one
name = "One"
model = "one/m1"
base_url = "https://one.example/v1"
api_key_env = "ONE_KEY"

# Two is the backup.
# It lives in eu.
[[providers]]
name = "Two"
base_url = "https://two.example/v1"
x_custom = "keep me"
model = "two/m2"
api_key_env = ""

# a detached note about nothing

[[providers]]
name = "Three"
base_url = "https://three.example/v1"
model = "three/m3"
"##;

    #[test]
    fn a6f1_probe_hand_edited_file_and_the_comment_block_rule() {
        let list = probe_list(A6F1_HAND);
        assert_eq!(list.len(), 3);

        // Edit a reordered entry (One keeps model
        // before base_url): the line is replaced in
        // place, order and comments untouched.
        let mut one = list[0].clone();
        one.model = "one/m2".to_string();
        let out = probe_applied(probe_edit(A6F1_HAND, "One", &one));
        let expected = A6F1_HAND.replace("model = \"one/m1\"", "model = \"one/m2\"");
        assert_eq!(out, expected);

        // Edit Two's endpoint: only that line moves;
        // the unknown x_custom line is verbatim.
        let mut two = list[1].clone();
        two.base_url = "https://two-eu.example/v1".to_string();
        let out = probe_applied(probe_edit(A6F1_HAND, "Two", &two));
        let expected = A6F1_HAND.replace(
            "base_url = \"https://two.example/v1\"",
            "base_url = \"https://two-eu.example/v1\"",
        );
        assert_eq!(out, expected);
        assert!(out.contains("x_custom = \"keep me\""));

        // Remove Two: the comment block DIRECTLY
        // above its header (no blank between) is
        // attached and goes with the entry; the
        // detached note (blank line between it and
        // the entry) survives; exactly one blank
        // line remains at the seam.
        let out = probe_applied(probe_remove(A6F1_HAND, &list[1]));
        let expected = r##"# My providers — hand maintained.

provider = "Two"
x_top_unknown = 42

[[providers]]
# the main one
name = "One"
model = "one/m1"
base_url = "https://one.example/v1"
api_key_env = "ONE_KEY"

# a detached note about nothing

[[providers]]
name = "Three"
base_url = "https://three.example/v1"
model = "three/m3"
"##;
        assert_eq!(out, expected);
        assert_eq!(
            probe_list(&out),
            vec![list[0].clone(), list[2].clone()]
        );
    }

    const A6F1_GEVCARD: &str = r##"[gevcard]
storage = "auto"
backend = "file"

[[providers]]
name = "Stored"
base_url = "https://stored.example/v1"
api_key_env = ""
auth = "stored"
credential = "stored-main"
model = "stored/m1"

[[providers]]
name = "Plain"
base_url = "https://plain.example/v1"
api_key_env = "PLAIN_KEY"
model = "plain/m1"
"##;

    #[test]
    fn a6f1_probe_post_a6e_stored_entry_edits() {
        let list = probe_list(A6F1_GEVCARD);
        assert_eq!(list[0].auth, AuthMethod::Stored);

        // Re-point the credential reference: only
        // the credential line changes.
        let mut target = list[0].clone();
        target.credential = "stored-alt".to_string();
        let out = probe_applied(probe_edit(A6F1_GEVCARD, "Stored", &target));
        let expected = A6F1_GEVCARD.replace(
            "credential = \"stored-main\"",
            "credential = \"stored-alt\"",
        );
        assert_eq!(out, expected);
        assert_eq!(probe_list(&out)[0], target);

        // Switch stored -> env: the auth and
        // credential lines are deleted (the target
        // derives env from its named variable and
        // names no reference), the api_key_env line
        // is replaced.
        let mut target = list[0].clone();
        target.auth = AuthMethod::Env;
        target.api_key_env = "STORED_KEY".to_string();
        target.credential = String::new();
        let out = probe_applied(probe_edit(A6F1_GEVCARD, "Stored", &target));
        let expected = r##"[gevcard]
storage = "auto"
backend = "file"

[[providers]]
name = "Stored"
base_url = "https://stored.example/v1"
api_key_env = "STORED_KEY"
model = "stored/m1"

[[providers]]
name = "Plain"
base_url = "https://plain.example/v1"
api_key_env = "PLAIN_KEY"
model = "plain/m1"
"##;
        assert_eq!(out, expected);
        assert_eq!(probe_list(&out)[0], target);

        // Remove the last entry: the preceding
        // blank is consumed at the EOF seam; the
        // file ends at the surviving entry.
        let out = probe_applied(probe_remove(A6F1_GEVCARD, &list[1]));
        let expected = r##"[gevcard]
storage = "auto"
backend = "file"

[[providers]]
name = "Stored"
base_url = "https://stored.example/v1"
api_key_env = ""
auth = "stored"
credential = "stored-main"
model = "stored/m1"
"##;
        assert_eq!(out, expected);
    }

    const A6F1_UNKNOWN: &str = r##"[[providers]]
name = "First"
base_url = "https://first.example/v1"
x_unknown_in_entry = [1, 2]
model = "first/m1"

[[providers]]
name = "Second"
base_url = "https://second.example/v1"
model = "second/m2"

[hand_table]
owner = "me"
note = "do not touch"
"##;

    #[test]
    fn a6f1_probe_unknown_fields_and_a_following_table() {
        let list = probe_list(A6F1_UNKNOWN);
        let mut target = list[0].clone();
        target.model = "first/m2".to_string();
        let out = probe_applied(probe_edit(A6F1_UNKNOWN, "First", &target));
        let expected = A6F1_UNKNOWN.replace(
            "model = \"first/m1\"",
            "model = \"first/m2\"",
        );
        assert_eq!(out, expected);
        // The unknown field line and the foreign
        // table survive byte-identical.
        assert!(out.contains("x_unknown_in_entry = [1, 2]"));
        assert!(out.contains("[hand_table]\nowner = \"me\"\nnote = \"do not touch\""));

        // Remove the first entry (at BOF, the
        // following blank is consumed): the rest
        // of the file is byte-identical.
        let out = probe_applied(probe_remove(A6F1_UNKNOWN, &list[0]));
        let expected = r##"[[providers]]
name = "Second"
base_url = "https://second.example/v1"
model = "second/m2"

[hand_table]
owner = "me"
note = "do not touch"
"##;
        assert_eq!(out, expected);
    }

    const A6F1_MULTILINE: &str = r##"system_prompt_extra = """
be terse.
[notes]
name = "Fake"
"""

[[providers]]
name = "Multi"
base_url = "https://multi.example/v1"
model = """
multi/line1
base_url = "https://decoy.example/v1"
"""

[[providers]]
name = "After"
base_url = "https://after.example/v1"
model = "after/m1"
"##;

    #[test]
    fn a6f1_probe_multi_line_strings_do_not_confuse_the_scan() {
        // The header-shaped and field-shaped lines
        // inside the strings are content, not
        // structure: the scan agrees with the
        // parser on two entries.
        let entries = probe_scan(A6F1_MULTILINE).unwrap();
        assert_eq!(entries.len(), 2);
        let list = probe_list(A6F1_MULTILINE);
        assert_eq!(list.len(), 2);
        assert!(list[0].model.contains("https://decoy.example/v1"));

        // Edit the real base_url; the decoy line
        // inside the model string is untouched.
        let mut target = list[0].clone();
        target.base_url = "https://multi2.example/v1".to_string();
        let out = probe_applied(probe_edit(A6F1_MULTILINE, "Multi", &target));
        let expected = A6F1_MULTILINE.replace(
            "base_url = \"https://multi.example/v1\"",
            "base_url = \"https://multi2.example/v1\"",
        );
        assert_eq!(out, expected);
        assert_eq!(probe_list(&out)[0], target);

        // Edit the entry after the string-bearing
        // one.
        let mut target = list[1].clone();
        target.model = "after/m2".to_string();
        let out = probe_applied(probe_edit(A6F1_MULTILINE, "After", &target));
        let expected = A6F1_MULTILINE.replace(
            "model = \"after/m1\"",
            "model = \"after/m2\"",
        );
        assert_eq!(out, expected);
    }

    const A6F1_DUPES: &str = r##"[[providers]]
name = "Dup"
base_url = "https://first.example/v1"
model = "first/m"

[[providers]]
name = "Dup"
base_url = "https://second.example/v1"
model = "second/m"

[[providers]]
name = "Other"
base_url = "https://other.example/v1"
model = "other/m"
"##;

    #[test]
    fn a6f1_probe_duplicate_names_target_the_effective_entry() {
        let list = probe_list(A6F1_DUPES);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].base_url, "https://first.example/v1");

        // Writer targeting and parser first-wins
        // agree: the edit changes the FIRST Dup
        // only; the shadowed entry's bytes are
        // untouched.
        let mut target = list[0].clone();
        target.model = "first/m2".to_string();
        let out = probe_applied(probe_edit(A6F1_DUPES, "Dup", &target));
        let expected = A6F1_DUPES.replace("model = \"first/m\"", "model = \"first/m2\"");
        assert_eq!(out, expected);
        assert!(out.contains("base_url = \"https://second.example/v1\"\nmodel = \"second/m\""));

        // Removing the effective Dup promotes the
        // shadowed one — the same thing deleting
        // the block by hand does today, stated
        // plainly rather than hidden.
        let out = probe_applied(probe_remove(A6F1_DUPES, &list[0]));
        let expected = r##"[[providers]]
name = "Dup"
base_url = "https://second.example/v1"
model = "second/m"

[[providers]]
name = "Other"
base_url = "https://other.example/v1"
model = "other/m"
"##;
        assert_eq!(out, expected);
        let after = probe_list(&out);
        assert_eq!(after[0].base_url, "https://second.example/v1");

        // A retry of the same removal resolves
        // AlreadyApplied by parsed state and does
        // NOT remove the promoted duplicate.
        assert_eq!(
            probe_remove(&out, &list[0]),
            ProbeVerdict::AlreadyApplied
        );
    }

    const A6F1_ENTANGLED: &str = r##"[[providers]]
name = "Stuck"
base_url = "https://stuck.example/v1"
model = "stuck/m"
[hand_table]
owner = "me"
[[providers]]
name = "Next"
base_url = "https://next.example/v1"
model = "next/m"
"##;

    #[test]
    fn a6f1_probe_entry_entangled_with_a_following_table() {
        let list = probe_list(A6F1_ENTANGLED);
        let mut target = list[0].clone();
        target.model = "stuck/m2".to_string();
        let out = probe_applied(probe_edit(A6F1_ENTANGLED, "Stuck", &target));
        let expected = A6F1_ENTANGLED.replace(
            "model = \"stuck/m\"",
            "model = \"stuck/m2\"",
        );
        assert_eq!(out, expected);
        assert!(out.contains("[hand_table]\nowner = \"me\""));

        // No blank line anywhere: the region still
        // ends exactly at the foreign header.
        let out = probe_applied(probe_remove(A6F1_ENTANGLED, &list[0]));
        let expected = r##"[hand_table]
owner = "me"
[[providers]]
name = "Next"
base_url = "https://next.example/v1"
model = "next/m"
"##;
        assert_eq!(out, expected);
    }

    #[test]
    fn a6f1_probe_crlf_and_missing_final_newline() {
        let crlf = "[[providers]]\r\nname = \"A\"\r\nbase_url = \"https://a.example/v1\"\r\nmodel = \"a/m\"\r\n\r\n[[providers]]\r\nname = \"B\"\r\nbase_url = \"https://b.example/v1\"\r\nmodel = \"b/m\"\r\n";
        let list = probe_list(crlf);
        let mut target = list[0].clone();
        target.model = "a/m2".to_string();
        let out = probe_applied(probe_edit(crlf, "A", &target));
        let expected = crlf.replace("model = \"a/m\"", "model = \"a/m2\"");
        assert_eq!(out, expected);
        assert!(
            !out.replace("\r\n", "").contains('\n'),
            "a bare LF appeared in a CRLF file"
        );

        let no_final = "[[providers]]\nname = \"A\"\nbase_url = \"https://a.example/v1\"\nmodel = \"a/m\"";
        let list = probe_list(no_final);
        let mut target = list[0].clone();
        target.model = "a/m2".to_string();
        let out = probe_applied(probe_edit(no_final, "A", &target));
        assert_eq!(out, no_final.replace("model = \"a/m\"", "model = \"a/m2\""));
        assert!(!out.ends_with('\n'), "a final newline was invented");
    }

    const A6F1_INVALID_FIRST: &str = r##"[[providers]]
name = "Dup"
model = "no-endpoint/m"

[[providers]]
name = "Dup"
base_url = "https://real.example/v1"
model = "real/m"
"##;

    #[test]
    fn a6f1_probe_invalid_first_duplicate_targets_the_effective_entry() {
        // The first Dup is not in the effective
        // list at all (no base_url). "First
        // matching entry" would edit a span the
        // parser ignores; the probe targets the
        // first EFFECTIVE entry — the second span.
        let list = probe_list(A6F1_INVALID_FIRST);
        assert_eq!(list.len(), 1);
        let mut target = list[0].clone();
        target.model = "real/m2".to_string();
        let out = probe_applied(probe_edit(A6F1_INVALID_FIRST, "Dup", &target));
        let expected =
            A6F1_INVALID_FIRST.replace("model = \"real/m\"", "model = \"real/m2\"");
        assert_eq!(out, expected);
        assert!(out.starts_with(
            "[[providers]]\nname = \"Dup\"\nmodel = \"no-endpoint/m\"\n"
        ));
    }

    #[test]
    fn a6f1_probe_inline_and_flat_shapes_are_unmanaged() {
        // Inline array form: the parser sees the
        // provider; there is no [[providers]] span
        // to write.
        let inline = "providers = [{ name = \"Inline\", base_url = \"https://inline.example/v1\", model = \"inline/m\" }]\n";
        let list = probe_list(inline);
        assert_eq!(list.len(), 1);
        let mut target = list[0].clone();
        target.model = "inline/m2".to_string();
        assert!(matches!(
            probe_edit(inline, "Inline", &target),
            ProbeVerdict::Unmanaged(_)
        ));
        assert!(matches!(
            probe_remove(inline, &list[0]),
            ProbeVerdict::Unmanaged(_)
        ));

        // The v1 flat shape: the provider is
        // synthesized from top-level fields; there
        // is no entry span.
        let flat = "base_url = \"https://flat.example/v1\"\nmodel = \"flat/m\"\napi_key_env = \"FLAT_KEY\"\n";
        let list = probe_list(flat);
        assert_eq!(list[0].name, "default");
        let mut target = list[0].clone();
        target.model = "flat/m2".to_string();
        assert!(matches!(
            probe_edit(flat, "default", &target),
            ProbeVerdict::Unmanaged(_)
        ));
        assert!(matches!(
            probe_remove(flat, &list[0]),
            ProbeVerdict::Unmanaged(_)
        ));
    }

    #[test]
    fn a6f1_probe_auth_companion_rule_and_field_insertion() {
        // Changing api_key_env must not silently
        // change the effective method: with no
        // explicit auth line, emptying the variable
        // would flip env -> none, so the probe
        // writes the current method explicitly.
        let comp = "[[providers]]\nname = \"Comp\"\nbase_url = \"https://comp.example/v1\"\napi_key_env = \"COMP_KEY\"\nmodel = \"comp/m\"\n";
        let list = probe_list(comp);
        assert_eq!(list[0].auth, AuthMethod::Env);
        let mut target = list[0].clone();
        target.api_key_env = String::new();
        let out = probe_applied(probe_edit(comp, "Comp", &target));
        let expected = "[[providers]]\nname = \"Comp\"\nbase_url = \"https://comp.example/v1\"\napi_key_env = \"\"\nauth = \"env\"\nmodel = \"comp/m\"\n";
        assert_eq!(out, expected);
        assert_eq!(probe_list(&out)[0], target);

        // A field the entry lacks is inserted after
        // the last preceding field, in the entry's
        // canonical order.
        let nomodel = "[[providers]]\nname = \"NoModel\"\nbase_url = \"https://nomodel.example/v1\"\napi_key_env = \"NM_KEY\"\n";
        let list = probe_list(nomodel);
        let mut target = list[0].clone();
        target.model = "nm/m".to_string();
        let out = probe_applied(probe_edit(nomodel, "NoModel", &target));
        let expected = "[[providers]]\nname = \"NoModel\"\nbase_url = \"https://nomodel.example/v1\"\napi_key_env = \"NM_KEY\"\nmodel = \"nm/m\"\n";
        assert_eq!(out, expected);
        assert_eq!(probe_list(&out)[0], target);
    }

    #[test]
    fn a6f1_probe_already_applied_is_a_parsed_state_comparison() {
        // Apply an edit, then change a COMMENT
        // elsewhere (bytes differ, parsed state
        // identical): the same edit resolves
        // AlreadyApplied. Byte comparison would
        // have re-applied it.
        let list = probe_list(A6F1_HAND);
        let mut two = list[1].clone();
        two.base_url = "https://two-eu.example/v1".to_string();
        let out = probe_applied(probe_edit(A6F1_HAND, "Two", &two));
        assert_eq!(
            probe_edit(&out, "Two", &two),
            ProbeVerdict::AlreadyApplied
        );
        let cosmetically_different = out.replace(
            "# Two is the backup.",
            "# Two is the backup, obviously.",
        );
        assert_ne!(cosmetically_different, out);
        assert_eq!(
            probe_edit(&cosmetically_different, "Two", &two),
            ProbeVerdict::AlreadyApplied
        );
        // And a rename that already landed: the old
        // name is gone, the target itself is in the
        // list.
        let mut renamed = list[1].clone();
        renamed.name = "TwoEU".to_string();
        renamed.base_url = "https://two-eu.example/v1".to_string();
        let out2 = probe_applied(probe_edit(A6F1_HAND, "Two", &renamed));
        assert_eq!(
            probe_edit(&out2, "Two", &renamed),
            ProbeVerdict::AlreadyApplied
        );
    }

    #[test]
    fn a6f1_probe_quoted_key_entry_is_unmanaged_but_its_neighbour_is_not() {
        // The hybrid boundary is PER-ENTRY: an
        // entry whose `name` uses a quoted key
        // parses fine (the parser reads it), but
        // the scan cannot locate that field line,
        // so this entry's span is unprovable —
        // while the plainly-written entry after it
        // stays fully manageable.
        let text = "[[providers]]\n\"name\" = \"Quoted\"\nbase_url = \"https://quoted.example/v1\"\nmodel = \"quoted/m\"\n\n[[providers]]\nname = \"Plain\"\nbase_url = \"https://plain.example/v1\"\nmodel = \"plain/m\"\n";
        let list = probe_list(text);
        assert_eq!(list.len(), 2);
        let mut target = list[0].clone();
        target.model = "quoted/m2".to_string();
        match probe_edit(text, "Quoted", &target) {
            ProbeVerdict::Unmanaged(reason) => {
                assert!(reason.contains("name"), "reason should name the field: {reason}");
            }
            other => panic!("expected Unmanaged for the quoted-key entry, got {other:?}"),
        }
        assert!(matches!(
            probe_remove(text, &list[0]),
            ProbeVerdict::Unmanaged(_)
        ));
        let mut target = list[1].clone();
        target.model = "plain/m2".to_string();
        let out = probe_applied(probe_edit(text, "Plain", &target));
        assert_eq!(out, text.replace("model = \"plain/m\"", "model = \"plain/m2\""));
        assert!(out.contains("\"name\" = \"Quoted\""));
    }

    #[test]
    fn a6f1_probe_comment_attachment_is_mechanical_stated_and_bounded() {
        // The attachment rule is mechanical — the
        // comment block directly above a header
        // belongs to the entry — and this cell
        // pins its known edge honestly: a comment
        // a user meant as a TRAILING note for the
        // table above (no blank line before the
        // next header) is indistinguishable from
        // the entry's own doc block, and is
        // removed with the entry. The alternative
        // (never removing attached comments) would
        // leave doc comments pointing at a deleted
        // provider; the assessment records the
        // trade rather than hiding it.
        let text = "[hand_table]\nowner = \"me\"\n# trailing note about the table above\n[[providers]]\nname = \"Victim\"\nbase_url = \"https://victim.example/v1\"\nmodel = \"victim/m\"\n\n[[providers]]\nname = \"Keeper\"\nbase_url = \"https://keeper.example/v1\"\nmodel = \"keeper/m\"\n";
        let list = probe_list(text);
        let out = probe_applied(probe_remove(text, &list[0]));
        let expected = "[hand_table]\nowner = \"me\"\n\n[[providers]]\nname = \"Keeper\"\nbase_url = \"https://keeper.example/v1\"\nmodel = \"keeper/m\"\n";
        assert_eq!(out, expected);
        assert_eq!(probe_list(&out), vec![list[1].clone()]);
    }

    fn probe_gate_attempt(text: &str, tag: &str) -> AppendAttempt {
        let dir = a6a_append_dir(tag);
        let path = dir.join("ai.toml");
        std::fs::write(&path, text).unwrap();
        let probe = Provider {
            name: "GateProbe".to_string(),
            base_url: "https://probe.example/v1".to_string(),
            model: "probe/m".to_string(),
            api_key_env: "PROBE_KEY".to_string(),
            auth: AuthMethod::Env,
            credential: String::new(),
        };
        try_append_provider_to_config(&path, &probe)
    }

    #[test]
    fn a6f1_probe_gate_interaction_after_writer_edits() {
        // Files the append gate admits stay
        // admittable after a writer edit (the
        // template, the post-A6e file).
        assert!(matches!(
            probe_gate_attempt(AI_TEMPLATE, "a6f1-gate-template-before"),
            AppendAttempt::Appended { .. }
        ));
        let current = probe_list(AI_TEMPLATE)[0].clone();
        let mut target = current.clone();
        target.model = "vendor/other:free".to_string();
        let edited = probe_applied(probe_edit(AI_TEMPLATE, "OpenRouter", &target));
        assert!(matches!(
            probe_gate_attempt(&edited, "a6f1-gate-template-after"),
            AppendAttempt::Appended { .. }
        ));
        assert!(matches!(
            probe_gate_attempt(A6F1_GEVCARD, "a6f1-gate-gevcard-before"),
            AppendAttempt::Appended { .. }
        ));
        let stored = probe_list(A6F1_GEVCARD)[0].clone();
        let mut target = stored.clone();
        target.credential = "stored-alt".to_string();
        let edited = probe_applied(probe_edit(A6F1_GEVCARD, "Stored", &target));
        assert!(matches!(
            probe_gate_attempt(&edited, "a6f1-gate-gevcard-after"),
            AppendAttempt::Appended { .. }
        ));

        // Files the gate refuses (a foreign table;
        // a header-shaped line inside a multi-line
        // string, which the gate's naive line scan
        // cannot see through) stay refused after a
        // writer edit — the writer manages files
        // the append path cannot touch, and
        // neither path changes the other's
        // eligibility.
        for (text, name, target_model, tag) in [
            (A6F1_UNKNOWN, "First", "first/m2", "a6f1-gate-unknown"),
            (A6F1_MULTILINE, "After", "after/m2", "a6f1-gate-multiline"),
            (A6F1_ENTANGLED, "Stuck", "stuck/m2", "a6f1-gate-entangled"),
        ] {
            assert!(
                matches!(
                    probe_gate_attempt(text, &format!("{tag}-before")),
                    AppendAttempt::Ineligible
                ),
                "{tag}: expected Ineligible before the edit"
            );
            let list = probe_list(text);
            let pos = list.iter().position(|p| p.name == name).unwrap();
            let mut target = list[pos].clone();
            target.model = target_model.to_string();
            let edited = probe_applied(probe_edit(text, name, &target));
            assert!(
                matches!(
                    probe_gate_attempt(&edited, &format!("{tag}-after")),
                    AppendAttempt::Ineligible
                ),
                "{tag}: expected Ineligible after the edit"
            );
        }
    }
}
