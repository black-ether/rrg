//! The AI ask panel's app-side behaviour: the panel
//! state and transcript, the ask-target snapshot,
//! context assembly for the three policies, the
//! provider/model switcher and the add-provider
//! form, and the panel's rendering. The conversation
//! lifecycle — send, the event drain, the NEED fetch
//! loop — lives in the panel's `Session` (see
//! `gev_ai::session`); the panel drives it
//! (`poll_ai_events`) and applies its outcomes to the
//! transcript, deciding nothing itself. The wire
//! protocol and client live in `crate::ai`; the
//! research logger is `crate::ailog`.

use std::path::PathBuf;
use std::sync::mpsc::Receiver;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;
use unicode_width::UnicodeWidthChar;

use rrg::model::Section;

use crate::ai;
use crate::ailog;
use crate::model::{Node, Path, RowKind};

use super::{make_live, render, Model};

/// One entry of the AI panel's transcript (see
/// `crate::ai` for the protocol and client). The
/// transcript is the panel's display record; the API
/// history in the panel's `Session` (see
/// `gev_ai::session`) is the wire record —
/// the two are kept in step by the send/finalize
/// paths, not by construction.
#[derive(Debug, Clone)]
pub(super) enum AiEntry {
    /// A question the user sent (the typed text, or the
    /// default "Explain this section.").
    Question(String),
    /// The model's thinking: rendered dimmed under a
    /// one-line header, expanded while it streams,
    /// collapsed when the answer completes, and
    /// re-expandable (Enter on an empty input, or a
    /// click on the header).
    Thinking { text: String, expanded: bool },
    /// An answer (possibly partial, when cancelled).
    Answer {
        text: String,
        usage: Option<ai::Usage>,
        cancelled: bool,
    },
    /// A fetch notice, an error, or another panel-level
    /// fact, rendered muted.
    Notice(String),
}

/// An A8i proposal: a completed turn's reply extracted
/// to exactly one complete fenced block (see
/// `extract_proposal`), held as panel state tied to
/// that turn — the selection target it answers, the
/// containing section it would land in, and the
/// replacement lines. Its life is short: on the
/// turn's completion it LANDS immediately as a draft
/// (auto-land, Amendment 4) unless the user is
/// already typing a follow-up in the input — then
/// it stays pending, and Enter on an emptied input
/// lands it instead. A new send supersedes it, and
/// closing the panel or resetting the conversation
/// discards it. It is never written anywhere else —
/// no file, no state key, no log beyond the research
/// log's ordinary turn record.
#[derive(Debug, Clone)]
pub(super) struct AiProposal {
    /// The selection target snapshot the turn was
    /// sent against (the conversation's target,
    /// cloned at completion).
    target: ai::Target,
    /// The containing section's index path — the
    /// draft's edit home resolves from it.
    container_path: Path,
    /// The extracted replacement lines (the block's
    /// content, split; endings are Policy B's to
    /// assign at the splice, never the model's).
    lines: Vec<String>,
}

/// The AI ask panel's state (Phase 1, explain only).
/// Per-file and in-memory only: nothing here is ever
/// persisted, and a reload from disk resets the
/// conversation (its context describes the old text).
#[derive(Default)]
pub struct AiPanel {
    /// The panel is rendered and owns the keys.
    pub(super) open: bool,
    /// The conversation's engine-owned lifecycle
    /// state (A5b; see `gev_ai::session`):
    /// the resolved config snapshot (a fresh load
    /// each open, so an `ai.toml` edit takes effect
    /// on the next open), the API history, the
    /// in-flight request, the NEED loop counters,
    /// the soft-cap gate and the research-logging
    /// group. The panel holds no shadow of any of
    /// it — reads and writes go through the session.
    pub(super) session: ai::Session,
    /// The transcript the panel renders.
    pub(super) entries: Vec<AiEntry>,
    /// The follow-up input's text (one logical line;
    /// rendered wrapped to at most three lines).
    pub(super) input: String,
    /// The input cursor, as a char index into `input`.
    pub(super) input_cursor: usize,
    /// Transcript scroll: lines above the visible
    /// window. Clamped at draw time against the last
    /// rendered line count.
    scroll: usize,
    /// Stick to the transcript's bottom (streaming and
    /// sending set it; scrolling up clears it).
    follow: bool,
    /// The ask target captured when the conversation
    /// started (the section at the cursor, the gap
    /// block, or the outline text selection the ask
    /// was triggered with — snapshotted at the open),
    /// with its index path for the outline marker.
    /// Fixed for the conversation's life.
    pub(super) target: Option<ai::Target>,
    pub(super) target_path: Option<Path>,
    /// The pending A8i proposal from the last
    /// completed turn, when its reply extracted to
    /// one complete fenced block against a selection
    /// target (see `AiProposal`). A proposal only
    /// stays pending while the user is typing a
    /// follow-up (auto-land, Amendment 4); Enter on
    /// an emptied input then applies it as a draft.
    proposal: Option<AiProposal>,
    /// Transcript entry indices of the in-flight turn's
    /// thinking / answer, while streaming.
    thinking_entry: Option<usize>,
    answer_entry: Option<usize>,
    /// The in-flight turn's shared outcome-disposition
    /// sink (gev-ai's `AnswerSink`, PG1): fed every
    /// outcome alongside the transcript effects, reset
    /// at each dispatch. A Final turn's proposal text
    /// comes from the sink's committed answer, so the
    /// panel and the CLI agree on what the answer was;
    /// the transcript entries stay the panel's own.
    answer_sink: ai::AnswerSink,
    /// The panel's inner rect from the last draw (the
    /// mouse hit test's ground truth).
    pub(super) rect: Option<Rect>,
    /// The panel's outer rect from the last draw (the
    /// title row included): the text selection's panel
    /// region and the chip click's frame.
    pub(super) outer_rect: Option<Rect>,
    /// Thinking-header rows from the last draw:
    /// (terminal row, entry index).
    pub(super) thinking_hits: Vec<(u16, usize)>,
    /// Switcher-dropdown rows from the last draw:
    /// (terminal row, dropdown item) — a plain
    /// click on a row is the mouse twin of Enter
    /// on it (A6g completion follow-up 3).
    pub(super) dropdown_hits: Vec<(u16, DropItem)>,
    /// Provider-form rows from the last draw:
    /// (terminal row, form field) — a plain click
    /// on a row focuses it, cycles a choice row, or
    /// triggers a key-action row (follow-up 3).
    pub(super) form_hits: Vec<(u16, FormField)>,
    /// The chip's provider/model segment spans
    /// from the last draw: (first column, one past
    /// the last column) on the panel's title row —
    /// a click on the provider segment opens the
    /// provider dropdown, a click on the model
    /// segment opens the model dropdown
    /// (follow-up 4).
    pub(super) chip_provider_span: Option<(u16, u16)>,
    pub(super) chip_model_span: Option<(u16, u16)>,
    /// The manual model-entry prompt, while open
    /// (follow-up 4).
    pub(super) model_entry: Option<ModelEntryForm>,
    /// Transcript line count / visible lines at the
    /// last draw — the scroll arithmetic's inputs.
    last_total: usize,
    pub(super) last_visible: usize,
    /// The provider set the panel works with: the
    /// `ai.toml` list (refreshed at every open) merged
    /// with any providers the panel itself added that
    /// live in state (the file's entries win name
    /// clashes).
    pub(super) providers: Vec<ai::Provider>,
    /// The shared system-prompt layer from `ai.toml`,
    /// carried into every resolved config.
    system_extra: String,
    /// The initial-context policy from `ai.toml`'s
    /// `context_policy` key, refreshed at every open
    /// and carried into every resolved config (see
    /// `ai::ContextPolicy`).
    context_policy: ai::ContextPolicy,
    /// Index into `providers` of the active provider.
    pub(super) active_provider: usize,
    /// The selection block armed at the last open
    /// (A6d follow-up): the explicitly selected
    /// provider was rejected for an invalid
    /// authentication definition, so the session's
    /// config is the blocked stand-in and sends
    /// refuse. Re-derived from a fresh load at every
    /// open (a repaired definition lifts it there);
    /// an explicit provider selection supersedes it
    /// (see `ai_apply_provider`).
    selection_block: Option<ai::SelectionBlock>,
    /// A7f.2 fail-closed state: the open-time
    /// reconcile could not read the fresh AI slice
    /// reliably, so the panel must not resolve or
    /// send from its stale slice. While this is
    /// `Some`, `ai_apply_provider` installs only
    /// the blocked stand-in and the credential
    /// prompt stays shut; the value is the
    /// failure's wording for the transcript.
    /// Cleared by the next successful reconcile or
    /// state reload.
    pub(super) state_unreliable: Option<String>,
    /// The provider/model switcher dropdown, while open.
    pub(super) dropdown: Option<AiDropdown>,
    /// The in-flight `GET /models` receiver, and the
    /// provider name it was fetched for.
    models_rx: Option<Receiver<Result<Vec<ai::ModelInfo>, String>>>,
    models_for: Option<String>,
    /// Model lists fetched this session, per provider
    /// name (errors cached too: a failed provider is
    /// not re-fetched on every dropdown open).
    pub(super) models_cache: Vec<(String, Result<Vec<ai::ModelInfo>, String>)>,
    /// The add-provider form, while open.
    pub(super) form: Option<ProviderForm>,
    /// The stored-credential form, while open
    /// (A6g step 3): masked key entry for one
    /// stored provider's credential, driven
    /// through the management layer's credential
    /// wrappers. The key lives here only while
    /// the form is open and is never rendered,
    /// logged, or persisted by the panel.
    pub(super) credential_form: Option<CredentialForm>,
    /// A provider selection whose management-layer
    /// write reported Pending (A6g step 2): the
    /// pick — and the removal-block lift it may
    /// carry — is retried on the poll path until
    /// it lands, fails, or the attempt budget runs
    /// out and the failure is announced. The
    /// session-side selection stands meanwhile
    /// (the historical preference behaviour); only
    /// the disk record is outstanding.
    pub(super) pending_select: Option<PendingSelect>,
    /// The in-flight connection test's receiver
    /// (A6g step 4): the test runs on a thread
    /// (it performs real HTTP) and reports back
    /// the provider name it tested with its
    /// two-step report.
    test_rx: Option<Receiver<(String, ai::ConnectionReport)>>,
    /// The provider a removal is armed for (A6g
    /// step 4): the first Delete press arms,
    /// a second Delete on the same provider
    /// removes. Any other dropdown key disarms.
    remove_arm: Option<String>,
    /// The provider a connection test is armed
    /// for (A6g step 4): the first Ctrl+T press
    /// discloses the possibly-billable chat step
    /// and arms; a second Ctrl+T on the same
    /// provider runs the test. Any other dropdown
    /// key disarms.
    test_arm: Option<String>,
    /// The key-setup notice has been shown for the
    /// current panel open (it is a notice inside the
    /// panel now, once per open — the panel itself
    /// always opens, so providers stay reachable).
    setup_notice_shown: bool,
    /// The `log_dir` from the most recent `ai.toml`
    /// load (the `GEV_AI_LOG_DIR` env var beats it
    /// when the logger is created). The logger itself,
    /// once created, is attached to the session.
    log_dir_cfg: Option<String>,
}

/// A provider selection awaiting its
/// management-layer retry (see
/// `AiPanel::pending_select`).
#[derive(Debug)]
pub(super) struct PendingSelect {
    name: String,
    attempts: u32,
}

/// Which list the switcher dropdown is showing
/// (follow-up 4, Jojo: "make add provider a drop
/// down menu; make the model selection a separate
/// drop down menu after it"): the switcher is
/// THREE lists behind one widget — the provider
/// list, the model list for the active provider,
/// and the add-provider preset menu. Tab (or →)
/// moves provider → model, Tab (or ←) moves back;
/// the preset menu is reached from the provider
/// list's "+ add provider…" row and Esc returns
/// to the provider list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DropMode {
    Providers,
    Models,
    Presets,
}

/// The switcher dropdown's state: which list it
/// shows, a filter typed over the model list, and
/// the selected row's index into the item list
/// (see `Model::dropdown_items`).
#[derive(Debug)]
pub(super) struct AiDropdown {
    pub(super) mode: DropMode,
    filter: String,
    selected: usize,
}

/// One selectable row of the switcher dropdown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum DropItem {
    /// A provider (index into `AiPanel::providers`).
    Provider(usize),
    /// The "+ add provider…" row (provider list):
    /// opens the preset menu.
    AddProvider,
    /// The "replace key" row (follow-up 3): shown
    /// only while the ACTIVE provider is a Stored
    /// one — Enter/click opens its masked
    /// credential entry in replace mode.
    ReplaceKey,
    /// A model (index into the active provider's
    /// fetched list).
    Model(usize),
    /// The current effective model, shown alone when
    /// the fetch failed.
    CurrentModel,
    /// A preset in the add-provider menu
    /// (follow-up 4): an index into
    /// `PROVIDER_PRESETS`. Only presets that are
    /// NOT already set up ever appear.
    Preset(usize),
    /// The preset menu's "Custom…" row: opens the
    /// reduced custom add form.
    CustomAdd,
    /// The model list's "type a model name…" row
    /// (follow-up 4): shown when discovery failed
    /// or offered nothing — opens the single-field
    /// manual model entry.
    ManualModel,
}

/// The manual model-entry prompt's state
/// (follow-up 4): one text field, opened from the
/// model dropdown when discovery could not supply
/// a list. Confirming saves the typed model
/// through the same per-provider persistence a
/// model pick uses.
#[derive(Debug)]
pub(super) struct ModelEntryForm {
    text: String,
    cursor: usize,
}

/// What the provider form is doing (A6g step 4):
/// adding a new provider, or editing the named
/// existing one (the name it was opened with —
/// the definition the confirm addresses, whatever
/// the Name field is changed to).
#[derive(Debug)]
pub(super) enum FormMode {
    Add,
    Edit { original: String },
    /// The preset setup page (follow-up 5): a
    /// preset was picked in the preset menu, and
    /// this page — preset name as title, the
    /// masked API-key row and Auth only — is
    /// confirmed BEFORE anything is created. Its
    /// confirm runs the same add chain as the
    /// custom form's, with the key typed on the
    /// page itself.
    PresetSetup,
}

/// One provider preset (A6g completion,
/// follow-up 4; Ollama added 2026-12-11 on Jojo's
/// instruction): what the preset menu offers and
/// what its setup page starts from.
#[derive(Debug, Clone, Copy)]
pub(super) struct ProviderPreset {
    /// The provider's name — also how an existing
    /// provider is recognised as this preset's.
    name: &'static str,
    /// The preset's endpoint. For a fixed preset
    /// this IS the provider's endpoint; for a
    /// URL-editable one it is the default the
    /// setup page pre-fills. Empty only for the
    /// Custom sentinel, which is not a real preset.
    base_url: &'static str,
    /// The authentication the setup page starts
    /// on: Stored for keyed services, None for
    /// keyless ones (Ollama has no key to enter).
    auth: ai::AuthMethod,
    /// Whether the endpoint is the user's own to
    /// set: a local server's address is its
    /// primary input (URL first), so the setup
    /// page — and the later edit form — carry an
    /// editable Base URL row. A hosted preset's
    /// endpoint is a constant of the service and
    /// stays locked, as before.
    url_editable: bool,
}

/// The provider presets: OpenRouter (gev's
/// built-in default, from the engine's
/// default/template), Ollama (the keyless local
/// profile), and the Custom sentinel. Every other
/// provider (Moyu, DeepSeek, …) is something the
/// user sets up themselves as a Custom provider
/// with their own endpoint; there are deliberately
/// no other presets. The preset menu lists the
/// real presets that are not already set up, plus
/// Custom; picking a preset opens a minimal setup
/// page (follow-up 5) carrying the rows its
/// profile needs — nothing is created before its
/// confirm.
pub(super) const PROVIDER_PRESETS: [ProviderPreset; 3] = [
    ProviderPreset {
        name: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        auth: ai::AuthMethod::Stored,
        url_editable: false,
    },
    ProviderPreset {
        name: "Ollama",
        base_url: ai::OLLAMA_BASE_URL,
        auth: ai::AuthMethod::None,
        url_editable: true,
    },
    ProviderPreset {
        name: "Custom",
        base_url: "",
        auth: ai::AuthMethod::Stored,
        url_editable: true,
    },
];

/// One focusable row of the provider form. The
/// visible set is dynamic (follow-up 4): the
/// add-Custom form shows Name → Base URL → Auth;
/// a custom provider's edit adds the stored-key
/// action rows under Stored; a PRESET provider's
/// edit shows ONLY the key rows and Auth — its
/// name and endpoint are the preset's and are
/// not editable here — except a URL-editable
/// preset (Ollama), whose Base URL row shows in
/// both its setup page and its edit. The env-name row exists
/// only under Env auth. There is no Preset row
/// (the preset is chosen in the preset menu) and
/// no Model row anywhere (models live in the
/// model dropdown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FormField {
    Name,
    BaseUrl,
    ApiKey,
    Auth,
    Env,
    ReplaceKey,
    DeleteKey,
}

/// The provider form's state (follow-up 4 shape,
/// follow-up 5's key row): Auth defaults to
/// Stored; a Stored provider shows NO
/// credential-id field (the management layer
/// generates the id internally) and NO env field.
/// In the ADD flows (the custom form and the
/// preset setup page) the form also carries the
/// API key itself in a masked row — the key is
/// entered on the same page as the rest of the
/// setup and stored by the confirm, through the
/// same store-with-consent helper the credential
/// form uses. (Edit forms never carry a key:
/// replacement there goes through the credential
/// form, as before.)
#[derive(Debug)]
pub(super) struct ProviderForm {
    name: String,
    base_url: String,
    pub(super) auth: ai::AuthMethod,
    api_key_env: String,
    /// The API key typed into the add flows'
    /// masked row (follow-up 5). Rendered as
    /// bullets only; never written anywhere but
    /// the credential store.
    api_key: String,
    /// The plaintext-consent prompt is armed
    /// inside this form (follow-up 5): the
    /// confirm's key store was refused for want
    /// of approval and the form is asking, in
    /// place. Only the prompt's own 'y' retries
    /// the store with approval.
    pub(super) consent_prompt: bool,
    /// The credential reference of the provider
    /// this form's confirm ALREADY created
    /// (follow-up 5): once the add has landed, a
    /// further confirm retries ONLY the key
    /// store — the provider is never re-added.
    /// `None` until the add half succeeds.
    created_credential: Option<String>,
    /// The edit target matches a preset (by name
    /// or endpoint): the minimal view — key rows
    /// + Auth only, and the confirm never touches
    /// name/base_url/model.
    preset_provider: bool,
    /// The form's preset has a user-set endpoint
    /// (the Ollama profile): the Base URL row is
    /// shown — prefilled with the preset's
    /// default on the setup page — and the
    /// confirm DOES write it. Always false for
    /// fixed-endpoint presets and custom forms.
    preset_url_editable: bool,
    /// Index into `visible_fields()`.
    field: usize,
    pub(super) cursor: usize,
    pub(super) error: Option<String>,
    mode: FormMode,
    /// The Delete-key row's two-press arm.
    key_delete_armed: bool,
}

impl ProviderForm {
    /// The rows the form currently shows, in
    /// focus order.
    fn visible_fields(&self) -> Vec<FormField> {
        if matches!(self.mode, FormMode::PresetSetup) {
            // The preset setup page (follow-up 5):
            // the masked key row first (Stored
            // only), then Auth, then the env row
            // Auth's Env choice reveals. The preset
            // supplies the name; a URL-editable
            // preset (Ollama) also shows its Base
            // URL row FIRST — the endpoint is that
            // profile's primary input, prefilled
            // with the preset's default.
            let mut fields = Vec::new();
            if self.preset_url_editable {
                fields.push(FormField::BaseUrl);
            }
            if self.auth == ai::AuthMethod::Stored {
                fields.push(FormField::ApiKey);
            }
            fields.push(FormField::Auth);
            if self.auth == ai::AuthMethod::Env {
                fields.push(FormField::Env);
            }
            return fields;
        }
        let stored_edit = matches!(self.mode, FormMode::Edit { .. })
            && self.auth == ai::AuthMethod::Stored;
        if self.preset_provider {
            // The minimal preset edit (follow-up 4):
            // API KEY rows first, then Auth — nothing
            // else is shown because nothing else can
            // be changed here. A URL-editable preset
            // (Ollama) is the one exception: its Base
            // URL row leads, because the endpoint is
            // the user's own and must stay fixable.
            let mut fields = Vec::new();
            if self.preset_url_editable {
                fields.push(FormField::BaseUrl);
            }
            if stored_edit {
                fields.push(FormField::ReplaceKey);
                fields.push(FormField::DeleteKey);
            }
            fields.push(FormField::Auth);
            if self.auth == ai::AuthMethod::Env {
                fields.push(FormField::Env);
            }
            return fields;
        }
        // The custom flows (follow-up 5's order):
        // Name → Base URL → API key → Auth, with
        // the env row AFTER Auth when Env is the
        // method — each method's dependent row
        // sits next to the Auth row that summons
        // it. The key row exists only in an ADD
        // (an edit replaces its key through the
        // credential form instead).
        let mut fields = vec![FormField::Name, FormField::BaseUrl];
        if matches!(self.mode, FormMode::Add) && self.auth == ai::AuthMethod::Stored {
            fields.push(FormField::ApiKey);
        }
        fields.push(FormField::Auth);
        if self.auth == ai::AuthMethod::Env {
            fields.push(FormField::Env);
        }
        if stored_edit {
            fields.push(FormField::ReplaceKey);
            fields.push(FormField::DeleteKey);
        }
        fields
    }

    /// The last row that CONFIRMS the form when
    /// Enter lands on it: the last non-key-action
    /// row (Enter on a key row triggers the row
    /// instead, as before).
    fn confirm_field(&self) -> FormField {
        self.visible_fields()
            .into_iter()
            .filter(|f| !matches!(f, FormField::ReplaceKey | FormField::DeleteKey))
            .last()
            .unwrap_or(FormField::Auth)
    }

    /// The focused row.
    pub(super) fn current_field(&self) -> FormField {
        let fields = self.visible_fields();
        fields.get(self.field).copied().unwrap_or(FormField::Name)
    }

    /// The text of a text row, when the row is one.
    fn text(&self, field: FormField) -> Option<&str> {
        match field {
            FormField::Name => Some(&self.name),
            FormField::BaseUrl => Some(&self.base_url),
            FormField::ApiKey => Some(&self.api_key),
            FormField::Env => Some(&self.api_key_env),
            _ => None,
        }
    }

    /// Mutable text of a text row.
    fn text_mut(&mut self, field: FormField) -> Option<&mut String> {
        match field {
            FormField::Name => Some(&mut self.name),
            FormField::BaseUrl => Some(&mut self.base_url),
            FormField::ApiKey => Some(&mut self.api_key),
            FormField::Env => Some(&mut self.api_key_env),
            _ => None,
        }
    }

    /// Whether the form's values differ from the
    /// saved definition it edits (the key-action
    /// rows act on the SAVED definition, so they
    /// refuse while an edit is unsaved). A preset
    /// provider's name/endpoint are not the form's
    /// business, so they never count as dirty —
    /// except a URL-editable preset's endpoint,
    /// which is the form's business by design.
    fn is_dirty(&self, current: &ai::Provider) -> bool {
        (!self.preset_provider && self.name.trim() != current.name)
            || ((!self.preset_provider || self.preset_url_editable)
                && self.base_url.trim().trim_end_matches('/') != current.base_url)
            || self.auth != current.auth
            || (self.auth == ai::AuthMethod::Env
                && self.api_key_env.trim() != current.api_key_env)
    }
}

/// The outcome of one store attempt through
/// the shared store-with-consent helper
/// (follow-up 5): the key landed (its notices
/// already emitted), the store is waiting on
/// explicit plaintext consent, or it failed with
/// the wording the calling surface should
/// present.
enum StoreAttempt {
    Stored,
    ConsentNeeded,
    Failed(String),
}

/// Whether a definition IS a preset provider
/// (follow-up 4): its name or its endpoint
/// matches a real preset (the Custom entry,
/// whose endpoint is empty, never matches).
/// Preset providers get the preset menu's
/// set-up check and the minimal edit view.
fn provider_matches_preset(p: &ai::Provider) -> bool {
    preset_for_provider(p).is_some()
}

/// The preset a provider matches, if any (by
/// name or endpoint; the Custom sentinel, whose
/// endpoint is empty, never matches).
fn preset_for_provider(p: &ai::Provider) -> Option<&'static ProviderPreset> {
    PROVIDER_PRESETS.iter().find(|preset| {
        !preset.base_url.is_empty()
            && (p.name == preset.name
                || p.base_url.trim_end_matches('/') == preset.base_url.trim_end_matches('/'))
    })
}

/// Whether the preset a provider matches lets
/// the user set its endpoint (the Ollama
/// profile): its edit form carries the Base URL
/// row and its confirm writes the field.
fn preset_url_editable(p: &ai::Provider) -> bool {
    preset_for_provider(p).is_some_and(|preset| preset.url_editable)
}

/// The stored-credential form's state (A6g
/// step 3): the provider and credential
/// reference it acts on, the masked key entry
/// (chars, with a char-index cursor), whether
/// the plaintext-consent prompt is armed (the
/// setup flow refused for want of approval and
/// the form is asking, explicitly), and an
/// error to show. Consent is never inferred:
/// the prompt is a separate keypress, and only
/// it retries the save with approval.
#[derive(Debug)]
pub(super) struct CredentialForm {
    provider: String,
    pub(super) credential: String,
    key: String,
    cursor: usize,
    pub(super) consent_prompt: bool,
    pub(super) error: Option<String>,
    /// Opened by the provider-driven setup flow
    /// (A6g completion: a provider was selected or
    /// saved with its credential absent), as
    /// opposed to an explicit key-management open
    /// (the edit form's key rows). A
    /// successful store in setup flow reopens the
    /// switcher on the discovered models; a cancel
    /// announces the provider is left
    /// unauthenticated.
    pub(super) setup_flow: bool,
}

impl AiPanel {
    /// A request is streaming in.
    pub(super) fn streaming(&self) -> bool {
        self.session.streaming()
    }
}

/// How a config's missing key gets fixed, worded for
/// its auth method (A6d): a `stored` provider is never
/// told to set an env var — it names the credential
/// reference and points at the store and its policy
/// (the store is live since A6e-E4; the precise
/// refusal class is worded at send time). An `env`
/// provider gets BOTH of its options in the one
/// notice (A6g completion follow-up 2): set the
/// variable in the shell, or switch the provider to
/// a stored key through its edit form — conversion
/// is an explicit choice, never silent, and existing
/// env providers are not migrated.
fn key_setup_hint(cfg: &ai::AiConfig) -> String {
    match cfg.auth {
        ai::AuthMethod::Stored => format!(
            "its stored credential ({}) can't be read — check the gevcard credential store and the [gevcard] storage policy in ai.toml",
            cfg.credential
        ),
        _ => format!(
            "set {} in your shell, or switch this provider to a stored key (open it with Enter, cycle Auth to stored, save; the masked key prompt follows)",
            cfg.api_key_env
        ),
    }
}

/// The key-setup notice text for a config whose key
/// is missing: names the fix and the config file,
/// exactly as the Phase-1 status-line refusal did —
/// it now lives inside the panel.
fn ai_setup_notice(cfg: &ai::AiConfig) -> String {
    let path = ai::ai_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.config/gev/ai.toml".to_string());
    format!(
        "AI isn't set up for {}: {} (config: {path}) — or press Ctrl+P to switch provider",
        cfg.provider_name,
        key_setup_hint(cfg)
    )
}

/// The section at an index path into a section tree.
fn section_at<'a>(sections: &'a [Section], path: &[usize]) -> Option<&'a Section> {
    let mut level = sections;
    let mut current: Option<&Section> = None;
    for &i in path {
        let s = level.get(i)?;
        current = Some(s);
        level = &s.children;
    }
    current
}

/// The A8i edit protocol note (modeless, per the
/// plan's Amendment 2): appended to the first user
/// message of a conversation whose target is a
/// selection — the only send-side difference between
/// an ask and a potential edit. The wording is
/// conditional on purpose: an explanation ask against
/// the same selection is untouched by it, and a
/// rewrite ask is told the one shape whose reply can
/// land as a draft (see `extract_proposal`). The
/// system message is never touched — ask and edit
/// sends share it byte for byte.
const EDIT_PROTOCOL_NOTE: &str = "\n\n[gev note: the user may ask you to rewrite the selected lines. If they do, reply with the complete replacement for the whole selection as exactly one fenced code block and nothing else — no prose before or after it, no explanation, no second block, no diff, and no line numbers. Emit the replacement in full, not a fragment.]";

/// The tag names that open a think block
/// (reasoning models wrap their chain-of-thought
/// in one of these before the actual reply).
const THINK_TAG_NAMES: [&str; 2] = ["think", "thinking"];

/// Whether a think opening tag starts at byte `i` —
/// `<name` (ASCII case-insensitive, either name in
/// THINK_TAG_NAMES) followed by `>`, `/`, whitespace
/// or the end of the text — returning the name's
/// length when it does. A `<` starting a longer
/// lookalike name (`<thinkingoutloud>`) is not a tag.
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

/// Remove every think block from the reply: a
/// paired block goes whole, fences and all; a tag
/// that never closes takes the rest of the reply
/// with it — a reply that opens a think block and
/// never leaves it is all reasoning and no answer.
/// A self-closing tag (`<think/>`) has no block
/// and only the tag goes. Hand-rolled scanning, no
/// regex: the rule stays small, deterministic and
/// auditable, in the codebase's style. Deliberately
/// naive in one recorded way (the cleaner is
/// defensive, not a parser): text whose literal
/// content contains a think tag loses everything
/// from that tag on, exactly as a fenced block
/// inside reasoning is lost with the block.
///
/// This is the editor's own copy of the CLI's
/// `-c` cleaner rule (A8h follow-up 4) — the same
/// deliberate small duplication the clipboard
/// encoder already has across the two hosts,
/// recorded as such, not a shared-crate refactor.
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

/// The outcome of extracting an A8i proposal from
/// a completed turn's reply: the proposal itself,
/// or the reason there is none — split by whether
/// the panel should say so. Most non-proposals are
/// silent (the reply was just an answer); the two
/// retained structural failures are named, because
/// the user asked for an edit, the reply visibly
/// tried to carry one, and silence there reads as
/// gev ignoring the request (Jojo's live report,
/// 2026-12-09 — the A8i.1 offer fix).
enum ProposalExtraction {
    /// Exactly one complete fenced block with
    /// non-whitespace content: its lines are the
    /// proposal.
    Lines(Vec<String>),
    /// No proposal, nothing said: no fenced block
    /// at all (a prose answer), or two or more
    /// complete blocks (gev never guesses which
    /// one is the replacement).
    Silent,
    /// A fence opened and never closed — the
    /// reply was cut off (or malformed) before
    /// its block completed. Named in the panel.
    CutOff,
    /// Exactly one complete fenced block whose
    /// content is all whitespace — the empty
    /// rule: an empty block is a model failing,
    /// not a deletion request. Named in the panel.
    EmptyBlock,
}

/// Extract the A8i proposal from a completed
/// turn's reply (the plan's §3.5 rule, as relaxed
/// by the A8i.1 offer fix — Amendment note in the
/// plan): strip think blocks first, then count
/// complete fenced blocks in what remains.
/// Exactly one, with real content, is the
/// proposal — REGARDLESS of prose elsewhere in
/// the reply. The original rule also demanded
/// whitespace-only outside the fence; Jojo's
/// first live use showed real models answer a
/// rewrite ask in chat shape (a lead-in line, the
/// block, a closing remark), and every such reply
/// silently stayed a chat answer — the feature
/// read as unable to tell a modification request
/// from a question. The relaxation is safe by
/// construction: the landing only ever inserts
/// the block's own lines into the buffer, so
/// prose around the block cannot become file
/// content — the strictness goal is preserved by
/// what the landing consumes, not by rejecting
/// the reply. Zero blocks, or two or more (gev
/// never guesses which block is the
/// replacement), extract to nothing, silently.
/// An unclosed fence and an empty block also
/// extract to nothing, but are named (see
/// `ProposalExtraction`).
///
/// The returned lines are the block's content
/// lines (`str::lines`: a trailing newline makes
/// no phantom final line, and a `\r\n` loses its
/// `\r` — the model does not get to smuggle
/// endings past Policy B, which assigns them at
/// the splice).
fn extract_proposal(reply: &str) -> ProposalExtraction {
    let stripped = strip_think_blocks(reply);
    let mut blocks: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut in_fence = false;
    for line in stripped.lines() {
        if line.trim_start().starts_with("```") {
            if in_fence {
                blocks.push(std::mem::take(&mut current));
                in_fence = false;
            } else {
                in_fence = true;
            }
        } else if in_fence {
            current.push(line.to_string());
        }
    }
    if in_fence {
        return ProposalExtraction::CutOff;
    }
    if blocks.len() != 1 {
        return ProposalExtraction::Silent;
    }
    let lines = blocks.pop().unwrap();
    if lines.iter().all(|l| l.trim().is_empty()) {
        return ProposalExtraction::EmptyBlock;
    }
    ProposalExtraction::Lines(lines)
}

/// Whether a line is trivial for the span check
/// below: trimmed, it is empty or only closing
/// punctuation (`}`, `)`, `]`, `;`, `,`). Braces
/// and blank lines repeat legitimately at every
/// code seam, so they never carry a warning on
/// their own.
fn span_line_is_trivial(line: &str) -> bool {
    let t = line.trim();
    t.is_empty() || t.chars().all(|c| matches!(c, '}' | ')' | ']' | ';' | ','))
}

/// The longest run of consecutive non-trivial
/// lines in `lines`.
fn longest_nontrivial_run(lines: &[String]) -> usize {
    let mut best = 0;
    let mut run = 0;
    for line in lines {
        if span_line_is_trivial(line) {
            run = 0;
        } else {
            run += 1;
            best = best.max(run);
        }
    }
    best
}

/// The A8i span check (auto-land follow-up): does
/// a landed proposal look WIDER than the range it
/// replaced — the model answered for more lines
/// than were selected, so the block repeats lines
/// that already stand immediately outside the
/// range and the draft now holds them twice?
/// (Jojo's live shape: 2 lines selected, the
/// block covered ~8, its tail repeating the file
/// lines that follow the selection.) The rule is
/// deliberately conservative, so a same-span
/// replacement never trips it:
///
/// - an ALIGNED overlap: the block's tail equals
///   the file lines immediately FOLLOWING the
///   replaced range, in order, or the block's
///   head equals the file lines immediately
///   PRECEDING it — the largest such alignment
///   is the overlap; and
/// - the overlap contains a run of at least TWO
///   consecutive non-trivial lines (see
///   `span_line_is_trivial`): a single matched
///   line, or matched braces/blanks alone, is
///   not a warning.
///
/// The check never blocks or alters a landing —
/// it only words the draft's status, so a wide
/// reply is visible before Ctrl+S, not after.
fn proposal_overlaps_neighbours(
    block_lines: &[String],
    file_lines: &[String],
    start_line: usize,
    end_line: usize,
) -> bool {
    // The replaced range is 1-based inclusive;
    // the neighbours are the file lines just
    // outside it (clamped — the ranges are
    // validated before the landing, the clamps
    // are belt-and-braces).
    let following = &file_lines[end_line.min(file_lines.len())..];
    let preceding =
        &file_lines[..start_line.saturating_sub(1).min(file_lines.len())];
    // Tail: the block's last k lines against the
    // first k following lines, largest k first.
    let mut k = block_lines.len().min(following.len());
    while k > 0 && block_lines[block_lines.len() - k..] != following[..k] {
        k -= 1;
    }
    if k > 0 && longest_nontrivial_run(&block_lines[block_lines.len() - k..]) >= 2 {
        return true;
    }
    // Head: the block's first k lines against the
    // last k preceding lines, largest k first.
    let mut k = block_lines.len().min(preceding.len());
    while k > 0 && block_lines[..k] != preceding[preceding.len() - k..] {
        k -= 1;
    }
    k > 0 && longest_nontrivial_run(&block_lines[..k]) >= 2
}

impl Model {
    /// A right-click at `(column, row)`: when it lands
    /// inside an active outline text selection (and
    /// the panel is closed and the find bar is shut),
    /// ask about the selection — `open_ai_panel`
    /// snapshots it as the target, exactly as pressing
    /// `a` with a selection does. Returns true when it
    /// fired; a right-click anywhere else, or with no
    /// selection, does nothing at all.
    pub(super) fn ai_ask_from_selection_at(&mut self, column: u16, row: u16) -> bool {
        if self.ai.open || self.search.bar_open {
            return false;
        }
        let Some(sel) = self.selection else {
            return false;
        };
        if sel.region != crate::textsel::SelRegion::Outline {
            return false;
        }
        let Some(rect) = self.selection_region_rect(crate::textsel::SelRegion::Outline)
        else {
            return false;
        };
        if !crate::textsel::contains(&sel, rect, column, row) {
            return false;
        }
        self.open_ai_panel();
        true
    }

    /// (Re)load the provider set from both homes,
    /// thread the state's removal blocks into it,
    /// resolve the effective config through the
    /// engine's one resolution, and apply it to
    /// the session. Used at panel open (a fresh
    /// load: an ai.toml edit takes effect) and
    /// after every management-layer operation the
    /// panel drives (A6g), so the working list,
    /// the active index, and the armed block
    /// always reflect what the operation left on
    /// disk. Returns the resolved config, the
    /// load's auth-rejection wordings, and the
    /// explicitly requested provider name (the
    /// remembered pick, else the config selector)
    /// for the caller's notices.
    fn ai_reresolve(&mut self) -> (ai::AiConfig, Vec<String>, Option<String>) {
        let parsed = ai::load_providers();
        // A6f-3 (carried requirement 4) via A7e:
        // the effective set is built from the
        // complete state snapshot through the
        // engine's one assembly — the snapshot's
        // fallback definitions merged in and its
        // removal blocks threaded as part of the
        // input, so the resolution below enforces
        // them through the same blocked stand-in as
        // an auth rejection and no step of that
        // threading is the panel's to remember (or
        // forget). The blocks' lifecycle
        // (set/cleared) remains the management
        // layer's; the panel's own block-LIFT rule
        // stays in `ai_apply_provider`.
        let merged = parsed.merged_with_state(&self.state_ai);
        self.ai.providers = merged.list.clone();
        self.ai.system_extra = merged.system_prompt_extra.clone();
        self.ai.context_policy = merged.context_policy;
        self.ai.log_dir_cfg = merged.log_dir.clone();
        // The name the user explicitly selected, when
        // either selection source names one: the
        // remembered choice wins over the config's
        // `provider` selector, matching resolution's
        // own order.
        let requested = self
            .state_ai
            .provider
            .clone()
            .or_else(|| merged.preferred.clone());
        // The active provider, by the engine's
        // resolution rule: the remembered choice,
        // else the config's `provider` selector, else
        // the first entry — located in the merged
        // list for the panel's index bookkeeping.
        // When the selected provider was rejected for
        // an invalid authentication definition the
        // resolution is the blocked stand-in (A6d
        // follow-up): its name is in no list, the
        // index falls back to 0 as bookkeeping only,
        // and the block is armed for
        // `ai_apply_provider` to apply.
        let selected = merged.resolve(self.state_ai.provider.as_deref(), None);
        self.ai.selection_block = selected.selection_block.clone();
        self.ai.active_provider = self
            .ai
            .providers
            .iter()
            .position(|p| p.name == selected.provider_name)
            .unwrap_or(0);
        self.ai_apply_provider();
        let auth_errors = merged
            .auth_errors
            .iter()
            .map(|e| e.to_string())
            .collect();
        (selected, auth_errors, requested)
    }

    /// The `a` key: open the ask panel — or, when the
    /// config expects a key the environment does not
    /// have, show the setup notice naming the config
    /// file and the variable instead of a broken panel.
    pub(super) fn open_ai_panel(&mut self) {
        let _ = ai::ensure_template();
        // A7f.2: reconcile the held AI slice against
        // the fresh state file before anything
        // builds on it — another process's provider
        // removal and selection block must be in
        // force at this open (the W1 window), and an
        // unreadable state file fails the open
        // closed rather than resolving from stale
        // security state.
        self.ai_reconcile_state_at_open();
        // A fresh load on every open: an ai.toml edit
        // takes effect on the next open. Providers the
        // panel itself added that live in state join
        // the file's list through the engine's merge
        // (the file wins name clashes).
        let (selected, auth_errors, requested) = self.ai_reresolve();
        // The selection snapshot, taken at the
        // open: it is both a fresh conversation's
        // initial target and the yardstick a
        // selection-triggered reopen is measured
        // against. (While the panel stays open with
        // no turn sent, outline gestures keep the
        // target following the selection — see
        // `ai_follow_selection`.)
        let sel_snapshot = self.selection_target();
        if let Some((new_target, _)) = &sel_snapshot {
            // A selection-triggered open against an
            // existing conversation: the selection
            // reopens the conversation only when it is
            // the SAME selection the conversation was
            // started with (the same merged ranges). A
            // different selection starts a fresh
            // conversation on the new selection — and a
            // stored section or gap target never matches
            // a selection, so it always restarts. (A
            // plain open with no selection never lands
            // here and reopens exactly as before.)
            if !self.ai.session.history_is_empty() {
                let same = match &self.ai.target {
                    Some(old) if old.selection => {
                        old.ranges() == new_target.ranges()
                    }
                    _ => false,
                };
                if !same {
                    self.clear_ai_conversation();
                }
            }
        }
        if self.ai.session.history_is_empty() {
            // An active outline selection is the ask
            // target when there is one (snapshotted
            // here, at the open; until the first send
            // the follow keeps it tracking the live
            // selection, and once a conversation has
            // started its target no longer moves);
            // else the cursor's section or gap block.
            let (target, path) =
                sel_snapshot.unwrap_or_else(|| self.ai_target());
            self.ai.target = Some(target);
            self.ai.target_path = path;
        }
        self.ai.open = true;
        self.ai.follow = true;
        self.ai.setup_notice_shown = false;
        // The credential store the persisted policy
        // selects (A6e-E4) is installed before
        // logging starts, so the logger's secret
        // registration and the session-start record
        // resolve stored providers live too.
        self.ai_store_ensure();
        // Research logging, when configured, starts
        // (once) here and announces itself with one
        // transcript line per open.
        self.ai_log_ensure();
        if let Some(log) = self.ai.session.logger() {
            let dir = log.session_dir().display().to_string();
            self.ai_notice(format!("research logging on → {dir}"));
        }
        // Provider entries the loader rejected for an
        // invalid authentication shape (A6d) are
        // surfaced, one notice each: a rejected
        // provider must never just be silently absent
        // from the switcher.
        for error in &auth_errors {
            self.ai_notice(format!("ai.toml: {error}"));
        }
        // The selection's fate, stated once at open
        // (A6d follow-up). A blocked selection says
        // sending is off and how it comes back on. A
        // selection lost for any other reason (the
        // provider was deleted or renamed) keeps its
        // historical fallthrough — but the substitute
        // is named, so the switch is never silent.
        if let Some(block) = &selected.selection_block {
            self.ai_notice(format!(
                "the selected provider \"{}\" can't be used — sending is blocked until its definition is repaired or you select another provider (Ctrl+P)",
                block.provider_name
            ));
        } else if let Some(requested) = &requested {
            if selected.provider_name != *requested {
                self.ai_notice(format!(
                    "selected provider \"{requested}\" is unavailable — \"{}\" is active instead",
                    selected.provider_name
                ));
            }
        }
        // The panel always opens — a missing key is a
        // notice inside it (and sends refuse), never a
        // locked door: the provider switcher must stay
        // reachable precisely when the configured
        // provider is unusable.
        if let Some(cfg) = self.ai.session.config().cloned() {
            // A Stored provider whose credential is
            // simply ABSENT is the one case this notice
            // must not pre-empt (A6g completion
            // follow-up 2): the provider-driven check
            // below opens the masked key entry for it,
            // and a "key not set" lecture in front of
            // that prompt contradicts the flow — on a
            // clean configuration this is the shipped
            // default provider's first-run experience.
            // Absence wears two shapes here: a store
            // is installed and the credential is not
            // in it (CredentialAbsent), or no backend
            // has been chosen yet (see
            // ai_no_backend_chosen), where nothing
            // has ever been stored. The truthful
            // notice for the cancel case is the
            // prompt's own. Every other class (store
            // unavailable, env missing, …) keeps this
            // notice, and the check below adds its
            // own class report.
            let resolution = ai::resolve_key_live(
                &cfg,
                self.ai.session.credential_store().map(|s| s.as_ref()),
            );
            let absent_stored = cfg.auth == ai::AuthMethod::Stored
                && (resolution == ai::KeyResolution::CredentialAbsent
                    || (resolution == ai::KeyResolution::StoreUnavailable
                        && self.ai_no_backend_chosen()));
            if cfg.wants_key() && self.ai_key_for(&cfg).is_none() && !absent_stored {
                self.ai_notice(ai_setup_notice(&cfg));
                self.ai.setup_notice_shown = true;
            }
        }
        // The panel opening on a provider is a
        // selection of it (A6g completion): a
        // stored provider whose credential is
        // absent gets the masked key entry
        // automatically — unless a selection block
        // is armed, in which case no listed
        // provider's state may drive anything. A
        // failed open-time reconcile (A7f.2) shuts
        // the prompt for the same reason: nothing
        // provider-shaped may be driven from state
        // whose fresh contents are unknown.
        if selected.selection_block.is_none() && self.ai.state_unreliable.is_none() {
            let idx = self.ai.active_provider;
            self.ai_maybe_prompt_credential(idx);
        }
    }

    /// Resolve the panel's effective config from the
    /// active provider plus the remembered per-provider
    /// model override — through the engine's one
    /// resolution implementation (`config_for`, the
    /// assembly half of `AiProviders::resolve`), so
    /// the panel and any other host resolve
    /// identically, the trimmed-override rule
    /// included (A6b).
    ///
    /// While a selection block is armed (A6d
    /// follow-up), the blocked stand-in is applied
    /// instead: no listed provider's config may take
    /// the session over, or a send would reach the
    /// substitute. The block lifts here only when
    /// the remembered selection has explicitly moved
    /// to another listed provider — a switch in the
    /// dropdown, or a provider added and selected in
    /// the form: both write the pick before applying,
    /// so the pick naming a different listed provider
    /// is exactly the superseding user action. A
    /// model pick for the displayed provider writes
    /// no pick and so never lifts it.
    fn ai_apply_provider(&mut self) {
        // A7f.2 fail-closed (S3): the open-time
        // reconcile could not read the fresh state,
        // so no resolution from the stale slice may
        // install a sendable config — the blocked
        // stand-in is the only config, whatever the
        // pick does, until a successful reconcile or
        // reload clears the failure.
        if let Some(reason) = self.ai.state_unreliable.clone() {
            let name = self
                .state_ai
                .provider
                .clone()
                .or_else(|| {
                    self.ai
                        .providers
                        .get(self.ai.active_provider)
                        .map(|p| p.name.clone())
                })
                .unwrap_or_else(|| "provider".to_string());
            let block = ai::SelectionBlock {
                provider_name: name,
                reason,
            };
            let cfg = ai::blocked_config(
                &block,
                &self.ai.system_extra,
                self.ai.context_policy,
            );
            self.ai.session.set_config(cfg);
            return;
        }
        if let Some(block) = self.ai.selection_block.clone() {
            let moved_on = self.state_ai.provider.as_deref().is_some_and(|pick| {
                pick != block.provider_name && self.ai.providers.iter().any(|p| p.name == pick)
            });
            if !moved_on {
                let cfg = ai::blocked_config(&block, &self.ai.system_extra, self.ai.context_policy);
                self.ai.session.set_config(cfg);
                return;
            }
            self.ai.selection_block = None;
        }
        let Some(provider) = self.ai.providers.get(self.ai.active_provider) else {
            return;
        };
        let provider = provider.clone();
        let cfg = ai::config_for(
            &provider,
            self.state_ai.model_for(&provider.name),
            &self.ai.system_extra,
            self.ai.context_policy,
        );
        self.ai.session.set_config(cfg);
    }

    /// Install the credential store the persisted
    /// storage policy selects (A6e-E4), mirroring
    /// `ai_log_ensure`: built once, at panel open,
    /// from the `[gevcard]` policy in ai.toml, and
    /// attached to the session, so every resolution
    /// in this host — sends, the model fetch, the
    /// "key not set" notices — goes through the
    /// engine's live path. A policy that cannot be
    /// read, or whose explicit value conflicts with
    /// the persisted pointer, is surfaced as a
    /// notice and nothing is installed: resolution
    /// then refuses safely (the store outcomes)
    /// until the policy is repaired — never a
    /// silent fallback to another backend.
    fn ai_store_ensure(&mut self) {
        if self.ai.session.credential_store().is_some() {
            return;
        }
        let Some(path) = ai::ai_path() else {
            return;
        };
        match gev_ai::gevcard::installed_store(&path) {
            Ok(Some(store)) => self.ai.session.attach_store(store),
            Ok(None) => {}
            Err(e) => self.ai_notice(format!("ai.toml: {e}")),
        }
    }

    /// Whether no credential backend has been
    /// chosen yet: the session has no store
    /// installed AND the persisted policy installs
    /// none. Under `storage = "auto"` with no
    /// persisted pointer this is the state before
    /// any credential has ever been stored — the
    /// setup flow chooses the backend at the first
    /// store and persists the choice (E3). In that
    /// state a Stored provider's credential is not
    /// "unavailable": nothing exists that could
    /// hold it, so it is simply ABSENT, and the
    /// provider-driven prompt is the right response
    /// (A6g completion follow-up 2 — without this
    /// distinction, a clean configuration's first
    /// run reports the store unavailable and never
    /// prompts). A policy that cannot be read also
    /// installs nothing, but `installed_store` errs
    /// there: that IS the store-unavailable world,
    /// and this returns false for it.
    fn ai_no_backend_chosen(&self) -> bool {
        if self.ai.session.credential_store().is_some() {
            return false;
        }
        let Some(path) = ai::ai_path() else {
            return false;
        };
        matches!(gev_ai::gevcard::installed_store(&path), Ok(None))
    }

    /// The two paths every management-layer
    /// operation needs (A6g): the config file (the
    /// management lock's anchor and the file home)
    /// and the state file (the fallback home and
    /// the selection records). `None` when either
    /// is unlocatable — the panel then keeps its
    /// historical in-memory behaviour for picks
    /// and cannot offer the management operations
    /// at all (their callers say so).
    fn manage_paths(&self) -> Option<(PathBuf, PathBuf)> {
        let ai_path = ai::ai_path()?;
        // The attached state path only — the same
        // discipline `persist_state` follows (no
        // state attached, no state writes), so a
        // host that never attached state never
        // writes any.
        let state_path = self.state_path.clone()?;
        Some((ai_path, state_path))
    }

    /// Re-read the AI slice from the state file
    /// after a management-layer operation wrote it
    /// directly, adopting the result as both the
    /// working slice and the known slice (so the
    /// preference diff in `persist_state` starts
    /// from the truth the operation left). The
    /// panel's own outstanding preference writes
    /// are recomputed against the adopted slice by
    /// the usual diff.
    fn ai_reload_state(&mut self) {
        let Some(path) = self.state_path.clone() else {
            return;
        };
        let fresh = gev_ai::aistate::load_from_path(&path);
        self.state_ai = fresh.clone();
        self.state_ai_known = Some(fresh);
        // A fresh adoption supersedes an open-time
        // reconcile failure (A7f.2): the slice this
        // reload adopted is the truth a management
        // operation just transacted on.
        self.ai.state_unreliable = None;
    }

    /// A7f.2: reload-and-reconcile the AI slice at
    /// panel open, before `ai_reresolve` builds on
    /// it — closing the W1 re-open window (A7E §1):
    /// the slice the panel held was loaded at state
    /// attach and refreshed only after its own
    /// writes, so another process's provider
    /// removal and selection block could be missed
    /// at a re-open, resurrecting a removed
    /// state-defined provider or resolving its
    /// unblocked twin.
    ///
    /// The reconcile, in order:
    /// 1. Compute the outstanding ops from the
    ///    current (known, working) pair. Since
    ///    A7f.1's per-op fold adoption, every op
    ///    this derivation reports is genuinely
    ///    authored intent in this process — the
    ///    fold-artefact source of non-intent ops
    ///    is removed, and no other source exists:
    ///    the working slice's fields are mutated
    ///    only by the pick/model writes (which the
    ///    diff reads) and by reloads (which adopt
    ///    known and working together). This is the
    ///    brief's S4 question in its post-A7f.1
    ///    form, verified against the machinery.
    /// 2. Fresh-read the slice through the checked
    ///    read (`read_ai_slice_checked`). If it
    ///    cannot be read reliably, fail closed
    ///    (S3): keep the stale slice untouched,
    ///    record the failure, announce it, and let
    ///    `ai_apply_provider` install only the
    ///    blocked stand-in — never resolve or send
    ///    from stale security state.
    /// 3. Adopt the fresh slice as both known and
    ///    working. The panel never authors
    ///    provider definitions or block records, so
    ///    adopting them wholesale from the fresh
    ///    file can restore nothing and overwrite
    ///    nothing: the fresh removals and blocks
    ///    arrive exactly as the other process left
    ///    them (S1).
    /// 4. Re-apply the outstanding preference
    ///    intent onto the adopted working slice, so
    ///    the diff machinery re-derives exactly
    ///    that intent against the new known slice
    ///    and the ordinary bounded retry / exit
    ///    flush lands it (S5). Local intent wins
    ///    same-field conflicts. Two filters guard
    ///    the re-application: a model override is
    ///    NOT recreated for a provider the fresh
    ///    state removed or blocks (S2); and a
    ///    derived `SetAiProviders` is never
    ///    re-applied — definitions come only from
    ///    the adoption in step 3 (S1). A re-applied
    ///    *pick* of a removed provider is safe by
    ///    construction: the adopted block is never
    ///    touched by a preference op, so resolution
    ///    still returns the blocked stand-in, and
    ///    the block lift remains the management
    ///    layer's explicit-selection rule.
    fn ai_reconcile_state_at_open(&mut self) {
        let Some(path) = self.state_path.clone() else {
            return;
        };
        let fresh = match Self::read_ai_slice_checked(&path) {
            Ok(fresh) => fresh,
            Err(detail) => {
                let reason =
                    format!("the state file could not be re-read reliably ({detail})");
                self.ai.state_unreliable = Some(reason.clone());
                self.ai_notice(format!(
                    "{reason} — sending is blocked until it can be read; \
                     the panel is showing the last known state, which may be stale"
                ));
                return;
            }
        };
        self.ai.state_unreliable = None;
        // Step 1: outstanding intent, computed
        // against the pre-adoption pair.
        let (strict_ops, _viewer_ops, ai_pref_ops) = self.state_ops();
        // A derived providers write would be a
        // definition restore waiting to happen; it
        // cannot be authored intent (the panel
        // never authors definitions, and since
        // A7f.1 the fold cannot manufacture one),
        // so it is dropped by the adoption below,
        // never re-applied (S1).
        let _ = &strict_ops;
        // Step 4's filter (S2), applied while the
        // fresh slice is still in hand: what the
        // fresh world still defines, and what it
        // blocks. The file definitions are the same
        // load `ai_reresolve` is about to make.
        // The surviving intent is collected as owned
        // values, so the adoption below can move
        // the fresh slice freely.
        let file_providers = ai::load_providers();
        let mut reapply: Vec<gev_ai::aistate::AiStateOp> = Vec::new();
        for op in &ai_pref_ops {
            use gev_ai::aistate::AiStateOp;
            match op {
                AiStateOp::SetAiProvider(_) => reapply.push(op.clone()),
                AiStateOp::SetAiModel { provider, model } => {
                    let blocked =
                        fresh.blocked.iter().any(|b| &b.name == provider);
                    let defined = fresh.providers.iter().any(|p| &p.name == provider)
                        || file_providers.provider_named(provider).is_some();
                    if !blocked && defined {
                        reapply.push(AiStateOp::SetAiModel {
                            provider: provider.clone(),
                            model: model.clone(),
                        });
                    }
                }
                // Blocks and override-drops are the
                // management layer's writes, never
                // this derivation's intent; the
                // adoption already carries the fresh
                // truth for both.
                AiStateOp::SetAiBlocked(_)
                | AiStateOp::RemoveAiModel { .. }
                | AiStateOp::SetAiProviders(_) => {}
            }
        }
        // Step 3: adopt fresh as known and working.
        self.state_ai = fresh.clone();
        self.state_ai_known = Some(fresh);
        // Step 4: re-apply the surviving intent.
        for op in &reapply {
            use gev_ai::aistate::AiStateOp;
            match op {
                AiStateOp::SetAiProvider(pick) => {
                    self.state_ai.provider = pick.clone();
                }
                AiStateOp::SetAiModel { provider, model } => {
                    self.state_ai.set_model(provider, model);
                }
                _ => {}
            }
        }
    }

    /// The checked fresh read the open-time
    /// reconcile (A7f.2, S3) is built on — the
    /// ordinary slice loads are infallible tolerant
    /// reads (any failure yields the empty slice),
    /// which cannot distinguish "no state" from
    /// "state unreadable"; this read can.
    /// "Reliably" is defined against the existing
    /// load taxonomy: the file is absent (the
    /// empty slice is the truth), or it reads as
    /// UTF-8 and parses as a TOML document (the
    /// per-field tolerance inside a parseable
    /// document is the established discipline, the
    /// same one the transaction machinery's parse
    /// applies). An I/O failure, invalid UTF-8, or
    /// a document that does not parse at all is
    /// unreliable: its security-relevant contents
    /// (definitions, blocks) cannot be known.
    fn read_ai_slice_checked(
        path: &std::path::Path,
    ) -> Result<gev_ai::aistate::AiSlice, String> {
        use std::io::ErrorKind;
        match std::fs::read_to_string(path) {
            Ok(text) => {
                if text.trim().is_empty() {
                    return Ok(gev_ai::aistate::AiSlice::default());
                }
                if toml::from_str::<toml::Value>(&text).is_err() {
                    return Err("the file is not valid TOML".to_string());
                }
                Ok(gev_ai::aistate::parse_ai(&text))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                Ok(gev_ai::aistate::AiSlice::default())
            }
            Err(e) => Err(format!("{e}")),
        }
    }

    /// Retry an outstanding provider selection
    /// (A6g step 2) on the poll path, with the
    /// preference retry budget the state writer
    /// uses. A landed retry announces a block lift
    /// it carried; exhaustion or failure is
    /// announced as what it is — the selection was
    /// never saved, and a block it meant to lift
    /// still stands on disk.
    fn poll_pending_select(&mut self) {
        let Some(mut pending) = self.ai.pending_select.take() else {
            return;
        };
        let Some((ai_path, state_path)) = self.manage_paths() else {
            self.ai.pending_select = Some(pending);
            return;
        };
        match gev_ai::manage::select_provider(&ai_path, &state_path, &pending.name) {
            gev_ai::manage::SelectOutcome::Landed {
                lifted_block,
                durability_uncertain,
            } => {
                self.ai_reload_state();
                if lifted_block {
                    self.ai_notice(format!(
                        "{} selected — its removal block is lifted",
                        pending.name
                    ));
                }
                if durability_uncertain {
                    self.ai_notice(format!(
                        "the selection of {} was saved — durability unconfirmed",
                        pending.name
                    ));
                }
            }
            gev_ai::manage::SelectOutcome::Pending { .. } => {
                pending.attempts += 1;
                if pending.attempts >= 30 {
                    self.ai_notice(format!(
                        "the selection of {} could not be saved after repeated attempts — it is not recorded, and any block on it still stands",
                        pending.name
                    ));
                } else {
                    self.ai.pending_select = Some(pending);
                }
            }
            gev_ai::manage::SelectOutcome::Failed(failure) => {
                self.ai_notice(format!(
                    "the selection of {} could not be saved: {failure}",
                    pending.name
                ));
            }
        }
    }

    /// The key a config resolves to through the
    /// session's installed store (A6e-E4) — the
    /// live counterpart of `ai::resolve_key`, so
    /// the panel's key checks agree with what a
    /// send would resolve. Before the store is
    /// ensured (or when none is in force) this is
    /// exactly the store-less resolution.
    fn ai_key_for(&self, cfg: &ai::AiConfig) -> Option<String> {
        ai::resolve_key_live(
            cfg,
            self.ai.session.credential_store().map(|s| s.as_ref()),
        )
        .into_key()
    }

    /// [`Model::ai_key_for`] for a bare provider
    /// (the model fetch and the switcher resolve
    /// providers before any config exists).
    fn ai_provider_key_for(&self, provider: &ai::Provider) -> Option<String> {
        ai::resolve_provider_key_live(
            provider,
            self.ai.session.credential_store().map(|s| s.as_ref()),
        )
        .into_key()
    }

    /// Create the research logger when a log
    /// directory is configured (the env var beats
    /// `ai.toml`; see `crate::ailog`) and record the
    /// session's start. Runs at panel open; once a
    /// logger exists it is kept for the whole gev
    /// session. With nothing configured — the default
    /// — this is a no-op and no file is ever created.
    fn ai_log_ensure(&mut self) {
        if self.ai.session.logger().is_some() {
            return;
        }
        let Some(dir) = ailog::resolve_log_dir(self.ai.log_dir_cfg.as_deref()) else {
            return;
        };
        // The bootstrap itself — create, scrub-secret
        // registration, the session_start record — is
        // the shared gev-ai helper (PG1); this host
        // keeps its directory resolution, its key
        // resolution, and its own extra record fields.
        // All key resolution lives inside the closure:
        // it runs only after the logger has been
        // created, so an uncreatable log directory
        // causes no credential access at all (E1).
        let Some(logger) = ailog::bootstrap_logger(&dir, self.ai.session.id(), || {
            let cfg = self.ai.session.config().cloned().unwrap_or_default();
            // The keys, handed over only so the logger
            // can scrub them out of anything it records.
            let mut secrets: Vec<Option<String>> = self
                .ai
                .providers
                .iter()
                .map(|p| self.ai_provider_key_for(p))
                .collect();
            secrets.push(self.ai_key_for(&cfg));
            let record = ailog::session_start_record(
                &cfg,
                env!("CARGO_PKG_VERSION"),
                self.ai_key_for(&cfg).is_some(),
                &dir.display().to_string(),
                serde_json::json!({
                    "file": {
                        "path": self.path,
                        "language": self.outline.lang,
                    },
                }),
            );
            (secrets, record)
        }) else {
            return;
        };
        self.ai.session.attach_logger(logger);
    }

    /// Push a panel-level notice and stick the
    /// transcript to its bottom.
    fn ai_notice(&mut self, text: String) {
        self.ai.entries.push(AiEntry::Notice(text));
        self.ai.follow = true;
    }

    /// Drop the conversation's contents — history,
    /// transcript, target, any in-flight request —
    /// without a word. The panel's config and provider
    /// state stay; only the conversation goes.
    fn clear_ai_conversation(&mut self) {
        // The engine-owned half (history, the
        // in-flight request, the loop counters, the
        // log turn's cancelled close) is the session's;
        // the display half is dropped here.
        self.ai.session.reset();
        self.ai.entries.clear();
        self.ai.target = None;
        self.ai.target_path = None;
        self.ai.proposal = None;
        self.ai.thinking_entry = None;
        self.ai.answer_entry = None;
        self.ai.dropdown = None;
        self.ai.form = None;
        self.ai.credential_form = None;
    }

    /// Reset the AI conversation (a reload adopted a
    /// changed file: the conversation's context
    /// describes the old text). An in-flight request is
    /// cancelled; the panel, if open, keeps a notice.
    pub(super) fn reset_ai_conversation(&mut self) {
        let had = !self.ai.session.history_is_empty() || !self.ai.entries.is_empty();
        self.clear_ai_conversation();
        if had && self.ai.open {
            self.ai.entries.push(AiEntry::Notice(
                "the file changed on disk — conversation reset".to_string(),
            ));
        }
    }

    /// The section at an index path in the active view's
    /// tree, as a breadcrumb (`file › parent › title`).
    fn breadcrumb(&self, path: &[usize]) -> String {
        let file = std::path::Path::new(&self.path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.clone());
        let mut parts = vec![file];
        let mut level = self.active_sections();
        for &i in path {
            match level.get(i) {
                Some(s) => {
                    parts.push(ai::section_title(s));
                    level = &s.children;
                }
                None => break,
            }
        }
        parts.join(" › ")
    }

    /// The contiguous root-level block of uncovered
    /// lines containing `line_no` (1-based): bounded by
    /// the neighbouring top-level sections and the
    /// file's ends.
    fn gap_block(&self, line_no: usize) -> (usize, usize) {
        let mut start = 1usize;
        for s in self.active_sections() {
            if line_no < s.start_line {
                return (start, s.start_line.saturating_sub(1).max(start));
            }
            if line_no <= s.end_line {
                return (s.start_line, s.end_line);
            }
            start = s.end_line + 1;
        }
        (start, self.lines.len().max(1))
    }

    /// Source lines `a..=b` (1-based, clamped) joined.
    fn source_lines(&self, a: usize, b: usize) -> String {
        let a = a.max(1);
        let b = b.min(self.lines.len());
        if a > b || self.lines.is_empty() {
            return String::new();
        }
        self.lines[a - 1..b].join("\n")
    }

    /// The ask target at the cursor: the section whose
    /// header or body row is selected, or the gap block
    /// when a root line is selected. The file header (or
    /// anything else) targets the first top-level
    /// section, or the whole file as a gap when the
    /// outline is empty.
    pub(super) fn ai_target(&self) -> (ai::Target, Option<Path>) {
        let sections = self.active_sections();
        let kind = self.rows.get(self.selected).map(|r| &r.kind);
        let path: Option<Path> = match kind {
            Some(RowKind::Section { head, .. }) => Some(head.clone()),
            Some(RowKind::Body { owner, .. }) => Some(owner.clone()),
            Some(RowKind::RootLine { .. }) => None,
            _ if !sections.is_empty() => Some(vec![0]),
            _ => None,
        };
        if let Some(p) = &path {
            if let Some(s) = section_at(sections, p) {
                let (a, b) = (s.start_line, s.end_line.max(s.start_line));
                let source = self.source_lines(a, b);
                return (
                    ai::Target {
                        title: ai::section_title(s),
                        breadcrumb: self.breadcrumb(p),
                        start_line: a,
                        end_line: b,
                        blocks: vec![ai::TargetBlock {
                            start_line: a,
                            end_line: b,
                            source: source.clone(),
                        }],
                        source,
                        gap: false,
                        selection: false,
                        container: None,
                    },
                    Some(p.clone()),
                );
            }
        }
        let line_no = match kind {
            Some(RowKind::RootLine { line_no }) => *line_no,
            _ => 1,
        };
        let (a, b) = self.gap_block(line_no);
        let file = std::path::Path::new(&self.path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.clone());
        let source = self.source_lines(a, b);
        (
            ai::Target {
                title: "gap block".to_string(),
                breadcrumb: file,
                start_line: a,
                end_line: b,
                blocks: vec![ai::TargetBlock {
                    start_line: a,
                    end_line: b,
                    source: source.clone(),
                }],
                source,
                gap: true,
                selection: false,
                container: None,
            },
            None,
        )
    }

    /// Expand the active outline text selection to
    /// whole source lines: each covered rendered row
    /// contributes its source line(s) — a body or root
    /// row its own line; a section header its own line
    /// when the section is expanded, and the section's
    /// FULL range when folded (the header stands for
    /// the whole section then — selecting it asks about
    /// the section). The per-row ranges merge into one
    /// block per contiguous run of source (see
    /// `ai::merge_ranges`); rows with no source line
    /// (the file header) contribute nothing.
    fn selection_ranges(
        &self,
        sel: &crate::textsel::TextSelection,
    ) -> Vec<(usize, usize)> {
        let Some(rect) = self.selection_region_rect(crate::textsel::SelRegion::Outline)
        else {
            return Vec::new();
        };
        let first = self.first_rendered_index();
        let sections = self.active_sections();
        let mut raw = Vec::new();
        for screen_row in crate::textsel::covered_rows(sel, rect) {
            let idx = first + (screen_row - rect.y) as usize;
            let Some(row) = self.rows.get(idx) else {
                continue;
            };
            match &row.kind {
                RowKind::Body { line_no, .. } | RowKind::RootLine { line_no } => {
                    raw.push((*line_no, *line_no));
                }
                RowKind::Section { head, .. } => {
                    if let Some(s) = section_at(sections, head) {
                        if self.expanded.contains(head) {
                            raw.push((s.start_line, s.start_line));
                        } else {
                            raw.push((s.start_line, s.end_line.max(s.start_line)));
                        }
                    }
                }
                _ => {}
            }
        }
        ai::merge_ranges(raw)
    }

    /// The deepest section of the active tree whose
    /// range covers the whole span `start..=end`, as an
    /// index path — the selection's container, when the
    /// selection sits inside one section.
    fn containing_section_path(&self, start: usize, end: usize) -> Option<Path> {
        fn walk(
            sections: &[Section],
            start: usize,
            end: usize,
            path: &mut Vec<usize>,
            best: &mut Option<Vec<usize>>,
        ) {
            for (i, s) in sections.iter().enumerate() {
                if s.start_line <= start && end <= s.end_line.max(s.start_line) {
                    path.push(i);
                    *best = Some(path.clone());
                    walk(&s.children, start, end, path, best);
                    path.pop();
                }
            }
        }
        let mut best = None;
        walk(
            self.active_sections(),
            start,
            end,
            &mut Vec::new(),
            &mut best,
        );
        best
    }

    /// The ask target for the active outline
    /// selection, when there is one: the selection
    /// snapshotted as source ranges (see
    /// `selection_ranges`), with the containing
    /// section — when the whole span sits inside one —
    /// as its outline marker and its `(in …)` name.
    /// `None` when no outline selection is active or it
    /// covers no source lines.
    ///
    /// Two selection sources feed this one path, and
    /// every consumer (the panel open, the follow, the
    /// send) reads targets from here alone: a
    /// rendered-text selection contributes its covered
    /// rows' ranges, and a structural selection contributes its full source range.
    pub(super) fn selection_target(&self) -> Option<(ai::Target, Option<Path>)> {
        let ranges = match &self.selection {
            Some(sel) => {
                if sel.region != crate::textsel::SelRegion::Outline {
                    return None;
                }
                self.selection_ranges(sel)
            }
            None => vec![self.view_selection_range()?],
        };
        if ranges.is_empty() {
            return None;
        }
        let blocks: Vec<ai::TargetBlock> = ranges
            .iter()
            .map(|&(a, b)| ai::TargetBlock {
                start_line: a,
                end_line: b,
                source: self.source_lines(a, b),
            })
            .collect();
        let source = blocks
            .iter()
            .map(|b| b.source.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let start = ranges.first().unwrap().0;
        let end = ranges.last().unwrap().1;
        let container_path = self.containing_section_path(start, end);
        let container = container_path.as_ref().and_then(|p| {
            let display = self
                .breadcrumb(p)
                .split(" › ")
                .skip(1)
                .collect::<Vec<_>>()
                .join(" > ");
            if display.is_empty() {
                None
            } else {
                Some(display)
            }
        });
        let breadcrumb = match &container_path {
            Some(p) => self.breadcrumb(p),
            None => std::path::Path::new(&self.path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| self.path.clone()),
        };
        Some((
            ai::Target {
                title: "selection".to_string(),
                breadcrumb,
                start_line: start,
                end_line: end,
                blocks,
                source,
                gap: false,
                selection: true,
                container,
            },
            container_path,
        ))
    }

    /// The default question an empty input asks: a
    /// selection asks about its lines; under the
    /// `view` policy — no target at all — it asks
    /// about the file; any other target asks about
    /// its section.
    fn ai_default_question(&self) -> &'static str {
        match &self.ai.target {
            Some(t) if t.selection => "Explain these lines.",
            _ => match self.ai.session.config().map(|c| c.context_policy) {
                Some(ai::ContextPolicy::View) => "Explain this file.",
                _ => "Explain this section.",
            },
        }
    }

    /// The folded policy's view of the file, built from
    /// the ACTIVE view's row model (the structure view
    /// or the comments view — whichever is on screen):
    /// one line per row of the whole folded document —
    /// never the scroll viewport, never width-clipped —
    /// in the outline context's style: a section row is
    /// its `{start}-{end}  {title}` line indented by
    /// depth, a source row its line number and text.
    /// Indents follow the viewer's own: a header sits
    /// at its display depth minus one (so a top-level
    /// section's line is byte-identical to its
    /// `outline_context` line), a body row one level
    /// deeper than its owner's header. Returns the
    /// text (newline-terminated, like
    /// `outline_context`) and the set of source lines
    /// the rows make visible: every body/root row's own
    /// line, and every section header row's start line
    /// (the header stands on that line).
    fn ai_view_text(&self) -> (String, std::collections::HashSet<usize>) {
        let sections = self.active_sections();
        // Each section's display depth (1-based, as the
        // row model carries it), keyed by head path: a
        // body row's owner header is always in the same
        // row list, and the path alone cannot recover
        // the display depth (chain links consume a path
        // element but no display level).
        let depths: std::collections::HashMap<&Path, usize> = self
            .rows
            .iter()
            .filter_map(|r| match &r.kind {
                RowKind::Section { head, depth } => Some((head, *depth)),
                _ => None,
            })
            .collect();
        let mut out = String::new();
        let mut visible = std::collections::HashSet::new();
        for row in &self.rows {
            match &row.kind {
                RowKind::FileHeader => {
                    out.push_str(&row.text);
                    out.push('\n');
                }
                RowKind::Section { head, depth } => {
                    if let Some(s) = section_at(sections, head) {
                        visible.insert(s.start_line);
                        out.push_str("    ");
                        for _ in 1..*depth {
                            out.push_str("  ");
                        }
                        out.push_str(&format!(
                            "{}-{}  {}\n",
                            s.start_line,
                            s.end_line,
                            ai::section_title(s)
                        ));
                    }
                }
                RowKind::Body { line_no, owner } => {
                    visible.insert(*line_no);
                    out.push_str("    ");
                    out.push_str(&line_no.to_string());
                    out.push_str("  ");
                    let owner_depth = depths
                        .get(owner)
                        .copied()
                        .unwrap_or(owner.len());
                    for _ in 0..owner_depth {
                        out.push_str("  ");
                    }
                    out.push_str(
                        self.lines
                            .get(line_no.saturating_sub(1))
                            .map(String::as_str)
                            .unwrap_or(""),
                    );
                    out.push('\n');
                }
                RowKind::RootLine { line_no } => {
                    visible.insert(*line_no);
                    out.push_str(&format!(
                        "    {}  {}\n",
                        line_no,
                        self.lines
                            .get(line_no.saturating_sub(1))
                            .map(String::as_str)
                            .unwrap_or("")
                    ));
                }
                RowKind::Edit { .. } => {
                    // The ask panel is a view-mode
                    // surface; an edit row carries no
                    // source line of its own — pass its
                    // text through bare.
                    out.push_str(&row.text);
                    out.push('\n');
                }
            }
        }
        (out, visible)
    }

    /// Whether the cursor sits on the file-header row:
    /// under the folded policy that row's target is the
    /// file itself, not the first section (the header
    /// is not reachable by ordinary navigation — the
    /// case is defensive, and `ai_target` maps it to
    /// the first section for the `full` policy).
    fn ai_cursor_on_file_header(&self) -> bool {
        matches!(
            self.rows.get(self.selected).map(|r| &r.kind),
            Some(RowKind::FileHeader)
        )
    }

    /// The file's base name, as the breadcrumb builds
    /// it.
    fn ai_file_name(&self) -> String {
        std::path::Path::new(&self.path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.clone())
    }

    /// The first user message under the `folded`
    /// policy (see `ai::folded_context_message`): the
    /// current folded view, the target named as a
    /// reference, and — for a selection target only —
    /// the selected lines the view does not already
    /// show. A cursor target never attaches source:
    /// not when its section is collapsed, and not when
    /// it is expanded either (its lines are the view's
    /// already). A cursor on the file-header row
    /// targets the file itself.
    /// A selection target's `Target:` description and
    /// attached blocks under the view-based policies
    /// (`folded` and `view` render a selection ask
    /// identically): the description names the
    /// selection's ranges with the dedupe note, and the
    /// blocks are the selected lines the view does not
    /// already show.
    fn ai_selection_desc_attached(
        &self,
        target: &ai::Target,
        visible: &std::collections::HashSet<usize>,
    ) -> (String, Vec<ai::TargetBlock>) {
        let kept = ai::subtract_visible(&target.ranges(), visible);
        let attached: Vec<ai::TargetBlock> = kept
            .iter()
            .map(|&(a, b)| ai::TargetBlock {
                start_line: a,
                end_line: b,
                source: self.source_lines(a, b),
            })
            .collect();
        let attached_lines: usize = kept.iter().map(|&(a, b)| b - a + 1).sum();
        let total = target.total_lines();
        let base = match &target.container {
            Some(c) => format!(
                "selection, lines {}-{} (in {})",
                target.start_line, target.end_line, c
            ),
            None => format!(
                "selection, lines {}-{}",
                target.start_line, target.end_line
            ),
        };
        let desc = if attached.is_empty() {
            format!(
                "{base} — every selected line is visible in the view above; no source is attached"
            )
        } else if attached_lines < total {
            format!(
                "{base} — {attached_lines} of {total} selected lines are attached below; the rest are visible in the view above"
            )
        } else {
            base
        };
        (desc, attached)
    }

    fn ai_folded_first_message(&self, target: &ai::Target, question: &str) -> String {
        let (view, visible) = self.ai_view_text();
        let (desc, attached): (String, Vec<ai::TargetBlock>) = if target.selection {
            self.ai_selection_desc_attached(target, &visible)
        } else if self.ai_cursor_on_file_header() {
            (
                format!(
                    "{} (the whole file, {} lines) — reference only: no source is attached",
                    self.ai_file_name(),
                    self.lines.len()
                ),
                Vec::new(),
            )
        } else {
            let base = if target.gap {
                format!(
                    "lines {}-{} (code outside any section)",
                    target.start_line, target.end_line
                )
            } else {
                format!(
                    "{} (lines {}-{})",
                    target.breadcrumb, target.start_line, target.end_line
                )
            };
            let all_visible = target.start_line <= target.end_line
                && (target.start_line..=target.end_line).all(|n| visible.contains(&n));
            let desc = if all_visible {
                format!(
                    "{base} — reference only: its source is not attached. It is visible in the view above"
                )
            } else {
                format!("{base} — reference only: its source is not attached")
            };
            (desc, Vec::new())
        };
        ai::folded_context_message(
            &self.path,
            &self.outline.lang,
            &view,
            &desc,
            &attached,
            question,
        )
    }

    /// The first user message under the `view` policy:
    /// the current folded view and the question — the
    /// cursor has no say in it. Without a selection
    /// there is no `Target:` line, no cursor reference
    /// and no attached source: the question concerns
    /// the document as a whole, wherever the cursor
    /// happens to sit. A selection target renders
    /// exactly as under the `folded` policy (its
    /// `Target:` line plus the selected lines the view
    /// does not already show).
    fn ai_view_first_message(
        &self,
        target: Option<&ai::Target>,
        question: &str,
    ) -> String {
        let (view, visible) = self.ai_view_text();
        match target {
            Some(t) if t.selection => {
                let (desc, attached) = self.ai_selection_desc_attached(t, &visible);
                ai::folded_context_message(
                    &self.path,
                    &self.outline.lang,
                    &view,
                    &desc,
                    &attached,
                    question,
                )
            }
            _ => ai::view_context_message(&self.path, &self.outline.lang, &view, question),
        }
    }

    /// The folded policy's first-turn preview line: the
    /// policy, the view's row count, the target as a
    /// reference (or the selection with its post-dedupe
    /// attach count), and the send.
    /// The view-based policies' selection preview
    /// segment (`folded` and `view` phrase a selection
    /// ask identically): the view's row count, the
    /// selection's span, and its post-dedupe attach
    /// count.
    fn ai_selection_preview(
        &self,
        rows: usize,
        t: &ai::Target,
        est: usize,
        cfg: &ai::AiConfig,
    ) -> String {
        let (_, visible) = self.ai_view_text();
        let kept = ai::subtract_visible(&t.ranges(), &visible);
        let attached: usize = kept.iter().map(|&(a, b)| b - a + 1).sum();
        format!(
            "folded view · {} rows · selection · lines {}–{} · {} of {} lines attached · {} tokens → {} @ {}",
            rows,
            t.start_line,
            t.end_line,
            attached,
            t.total_lines(),
            ai::fmt_tokens(est),
            cfg.model,
            cfg.host()
        )
    }

    fn ai_folded_preview(&self, est: usize, cfg: &ai::AiConfig) -> String {
        let rows = self.rows.len();
        match &self.ai.target {
            Some(t) if t.selection => self.ai_selection_preview(rows, t, est, cfg),
            Some(t) => {
                let phrase = if self.ai_cursor_on_file_header() {
                    format!("file {}", self.ai_file_name())
                } else {
                    ai::preview_target(t)
                };
                format!(
                    "folded view · {} rows · target: {} (reference only) · {} tokens → {} @ {}",
                    rows,
                    phrase,
                    ai::fmt_tokens(est),
                    cfg.model,
                    cfg.host()
                )
            }
            None => format!(
                "folded view · {} rows · {} tokens → {} @ {}",
                rows,
                ai::fmt_tokens(est),
                cfg.model,
                cfg.host()
            ),
        }
    }

    /// The view policy's first-turn preview line: the
    /// view and the send, with no target segment — the
    /// cursor does not figure in it. A selection target
    /// carries the same selection segment as the
    /// folded policy's preview.
    fn ai_view_preview(&self, est: usize, cfg: &ai::AiConfig) -> String {
        let rows = self.rows.len();
        match &self.ai.target {
            Some(t) if t.selection => self.ai_selection_preview(rows, t, est, cfg),
            _ => format!(
                "folded view · {} rows · {} tokens → {} @ {}",
                rows,
                ai::fmt_tokens(est),
                cfg.model,
                cfg.host()
            ),
        }
    }

    /// The full message list a send of `question` would
    /// produce: system + history + the new user message
    /// (the context block on the first turn, the bare
    /// question afterwards). The first turn's context
    /// follows the effective config's context policy:
    /// `full` is the original outline-plus-source
    /// assembly; `folded` sends the current folded
    /// view with the cursor target as a reference (see
    /// `ai_folded_first_message`); `view` sends the
    /// folded view alone, with no cursor target at all
    /// (see `ai_view_first_message`).
    pub(super) fn ai_pending_messages(&self, question: &str) -> Vec<ai::ChatMessage> {
        let Some(cfg) = self.ai.session.config() else {
            return Vec::new();
        };
        let mut messages = vec![ai::ChatMessage::system(ai::system_content(cfg))];
        messages.extend(self.ai.session.history().iter().cloned());
        if self.ai.session.history_is_empty() {
            if let Some(t) = &self.ai.target {
                let mut first = match cfg.context_policy {
                    ai::ContextPolicy::Full => {
                        let outline = ai::outline_context(
                            self.active_sections(),
                            self.ai.target_path.as_deref(),
                        );
                        ai::context_message(
                            &self.path,
                            &self.outline.lang,
                            &outline,
                            t,
                            question,
                        )
                    }
                    ai::ContextPolicy::Folded => self.ai_folded_first_message(t, question),
                    ai::ContextPolicy::View => self.ai_view_first_message(Some(t), question),
                };
                // A8i (modeless): a selection target
                // also carries the edit protocol note,
                // appended host-side to the first user
                // message — under every policy, since
                // it rides the assembled message, and
                // inside the token estimate, since the
                // preview assembles through here too.
                // The system message is untouched.
                if t.selection {
                    first.push_str(EDIT_PROTOCOL_NOTE);
                }
                messages.push(ai::ChatMessage::user(first));
            } else if cfg.context_policy == ai::ContextPolicy::View {
                // No target at all: under the view
                // policy the question still goes out,
                // with the view alone.
                messages.push(ai::ChatMessage::user(
                    self.ai_view_first_message(None, question),
                ));
            }
        } else {
            messages.push(ai::ChatMessage::user(question.to_string()));
        }
        messages
    }

    /// The muted preview line above the panel input:
    /// the target and the send, or the streaming state.
    pub(super) fn ai_preview(&self) -> String {
        let Some(cfg) = self.ai.session.config() else {
            return String::new();
        };
        if self.ai.streaming() {
            return format!("asking {} @ {}…", cfg.model, cfg.host());
        }
        // A8i: a pending proposal owns the line —
        // the next Enter does not send, it lands
        // the draft, and the line says so before
        // the key is pressed. (A proposal is only
        // pending when the input was non-empty at
        // the reply's completion — otherwise it
        // auto-landed, Amendment 4.)
        if self.ai.proposal.is_some() {
            return "draft ready — Enter to review it in the editor · Esc discards the proposal"
                .to_string();
        }
        if cfg.wants_key() && self.ai_key_for(cfg).is_none() {
            return format!(
                "{} · key not set — {}, or Ctrl+P to switch provider",
                cfg.provider_name,
                key_setup_hint(cfg)
            );
        }
        if cfg.model.trim().is_empty() {
            return format!(
                "{} · no model chosen — Ctrl+P to pick one",
                cfg.provider_name
            );
        }
        let typed = self.ai.input.trim();
        let question = if typed.is_empty() {
            self.ai_default_question()
        } else {
            typed
        };
        let est = ai::est_messages_tokens(&self.ai_pending_messages(question));
        let base = if self.ai.session.history_is_empty() {
            match cfg.context_policy {
                ai::ContextPolicy::View => self.ai_view_preview(est, cfg),
                ai::ContextPolicy::Folded => self.ai_folded_preview(est, cfg),
                ai::ContextPolicy::Full => match &self.ai.target {
                    Some(t) if t.selection => format!(
                        "selection · lines {}–{} · {} lines · {} tokens → {} @ {}",
                        t.start_line,
                        t.end_line,
                        t.total_lines(),
                        ai::fmt_tokens(est),
                        cfg.model,
                        cfg.host()
                    ),
                    Some(t) => format!(
                        "{} · lines {}–{} · {} tokens → {} @ {}",
                        ai::preview_target(t),
                        t.start_line,
                        t.end_line,
                        ai::fmt_tokens(est),
                        cfg.model,
                        cfg.host()
                    ),
                    None => format!(
                        "{} tokens → {} @ {}",
                        ai::fmt_tokens(est),
                        cfg.model,
                        cfg.host()
                    ),
                },
            }
        } else {
            format!(
                "follow-up · {} tokens → {} @ {}",
                ai::fmt_tokens(est),
                cfg.model,
                cfg.host()
            )
        };
        if est > ai::SOFT_CAP_TOKENS {
            if self.ai.session.cap_warned() {
                format!("{base} · over the ~8k soft cap — Enter again to send anyway")
            } else {
                format!("{base} · over the ~8k soft cap")
            }
        } else {
            base
        }
    }

    /// The ask target as the research log's
    /// `turn_start` records it, under the effective
    /// config: under the view policy a non-selection
    /// ask has no target at all — the log records it
    /// as a document ask (no ranges, no breadcrumb),
    /// whatever the cursor snapshot holds.
    fn ai_target_info(&self, cfg: &ai::AiConfig) -> ailog::TargetInfo {
        let untargeted = cfg.context_policy == ai::ContextPolicy::View
            && !matches!(&self.ai.target, Some(t) if t.selection);
        if untargeted {
            ailog::TargetInfo {
                kind: "document",
                ranges: Vec::new(),
                breadcrumb: String::new(),
            }
        } else {
            match &self.ai.target {
                Some(t) => ailog::TargetInfo {
                    kind: if t.selection {
                        "selection"
                    } else if t.gap {
                        "gap"
                    } else {
                        "section"
                    },
                    ranges: t.ranges(),
                    breadcrumb: t.breadcrumb.clone(),
                },
                None => ailog::TargetInfo {
                    kind: "section",
                    ranges: Vec::new(),
                    breadcrumb: String::new(),
                },
            }
        }
    }

    /// Retarget the open panel onto the CURRENT
    /// outline selection (panel-selection fix). The
    /// open snapshots a target (see `open_ai_panel`),
    /// and from then until the first turn is
    /// dispatched this is what keeps the snapshot
    /// honest: when the user changes the selection in
    /// the outline, the panel's target — the one the
    /// preview line renders and the next send
    /// assembles — follows it; when a gesture clears
    /// the selection, a selection target falls back
    /// to the cursor's section or gap (a cursor
    /// target is left alone). The target shown is
    /// the target sent: the preview and
    /// `ai_pending_messages` both read `ai.target`,
    /// and sends take it as it stands when Enter is
    /// pressed.
    ///
    /// The guards are the semantics: no follow while
    /// a send is streaming (an in-flight turn keeps
    /// the target it was dispatched with), and no
    /// follow once the history is non-empty (a
    /// dispatched turn puts its question in the
    /// history at dispatch, so a started conversation
    /// owns its target — a different selection
    /// restarts it at the next open, as before).
    ///
    /// Called ONLY from the outline mouse gestures
    /// (drag growth/finalisation and the release that
    /// settles a click, in `mouse.rs`). Panel-side
    /// gestures, wheel scrolls and typing never call
    /// it: they leave the target untouched, exactly
    /// as the open-time snapshot behaved before this
    /// follow existed.
    pub(super) fn ai_follow_selection(&mut self) {
        if !self.ai.open || self.ai.streaming() {
            return;
        }
        if !self.ai.session.history_is_empty() {
            return;
        }
        match self.selection_target() {
            Some((target, path)) => {
                self.ai.target = Some(target);
                self.ai.target_path = path;
            }
            None => {
                if matches!(&self.ai.target, Some(t) if t.selection) {
                    let (target, path) = self.ai_target();
                    self.ai.target = Some(target);
                    self.ai.target_path = path;
                }
            }
        }
    }

    /// The edit home of a selection's containing
    /// section: the section an A8i draft is built
    /// over, as (edit path, display depth). A display
    /// node compresses a wrapper chain into one row
    /// keyed by its head, and edit entry resolves a
    /// chain at its head (the chain head's buffer is
    /// the one the display numbers) — so when the
    /// container is a chain's rendered target, the
    /// home is the chain's head section, whose range
    /// covers the container's. A container no display
    /// node renders as head or target (an intermediate
    /// chain link) is its own home, at its tree depth.
    fn ai_edit_home(&self, container: &Path) -> (Path, usize) {
        let mut stack: Vec<&Node> = self.nodes.iter().collect();
        while let Some(n) = stack.pop() {
            if n.head == *container || n.target == *container {
                return (n.head.clone(), n.depth);
            }
            stack.extend(n.children.iter());
        }
        (container.clone(), container.len())
    }

    /// The A8i send-time range-shape check (the
    /// plan's §2.2): the landing machinery is one
    /// edit buffer over one section's edit range, so
    /// a selection send is an edit candidate exactly
    /// when its snapshot is ONE contiguous block,
    /// inside ONE section (its edit home's range —
    /// the section plus its trailing blank gap).
    /// Anything else refuses BY NAME before any
    /// network use, so a refused shape never spends
    /// a request: multi-block, cross-section / gap /
    /// header-only (no container), and a block
    /// running outside its section's editable lines.
    /// Under the modeless design every selection
    /// send carries the protocol note, so the check
    /// gates the send itself, not a mode. Non-
    /// selection targets are untouched: section and
    /// gap asks proceed exactly as before.
    ///
    /// Comments view is deliberately NOT in this
    /// set: selection-ask there is shipped behaviour
    /// (the plan's §2.5 — and the PTY smoke pins a
    /// comments-view selection ask going out), so
    /// its sends proceed as asks; the edit refusal
    /// for a comments-view selection lives at the
    /// LANDING instead (`ai_apply_draft`), where a
    /// draft attempt refuses with edit entry's own
    /// wording. The §6 table's send-time row for
    /// comments view was written against the armed-
    /// mode design, where an edit send was a
    /// distinct thing; modeless, the landing is the
    /// first moment an edit is actually attempted.
    fn ai_edit_shape_check(&self) -> Result<(), String> {
        let Some(t) = &self.ai.target else {
            return Ok(());
        };
        if !t.selection {
            return Ok(());
        }
        if self.view == super::ViewKind::Comments {
            return Ok(());
        }
        if t.blocks.len() != 1 {
            return Err(format!(
                "sending refused — nothing was sent: the selection covers {} separate blocks, and rewriting a selection takes one continuous range of lines inside a single section",
                t.blocks.len()
            ));
        }
        let Some(container) = &self.ai.target_path else {
            return Err("sending refused — nothing was sent: the selection isn't inside a single section (it spans sections, or sits in the gap between them), and rewriting a selection takes lines inside one section".to_string());
        };
        let (home, _) = self.ai_edit_home(container);
        let Some(section) = section_at(self.active_sections(), &home) else {
            return Err("sending refused — nothing was sent: the selection's section no longer resolves, so it can't be rewritten — re-select and ask again".to_string());
        };
        let (start, end) = self.edit_range(section);
        let block = &t.blocks[0];
        if block.start_line < start || block.end_line > end {
            return Err("sending refused — nothing was sent: the selection runs outside its section's editable lines (the section itself and its trailing blank lines), and rewriting a selection takes lines inside one section".to_string());
        }
        Ok(())
    }

    /// A8d (W2): the send-time freshness gate. The
    /// panel's session config is a snapshot installed
    /// at open / last re-resolution; another process
    /// can since have removed the provider it names,
    /// blocked it, re-pointed its endpoint, changed
    /// its authentication or model — and the snapshot
    /// would still send. This gate runs at the top
    /// of EVERY `ai_send` — which is the panel's true
    /// dispatch boundary: both the first Enter and
    /// the cap-confirming second Enter pass through
    /// it, so the check sits after the last user
    /// confirmation and immediately before
    /// `Session::send` dispatches.
    ///
    /// The gate re-resolves from FRESH state — the
    /// checked slice read (A7f.2's reliability
    /// definition), a fresh `ai.toml` load, the one
    /// snapshot assembly (`merged_with_state`), and
    /// the panel's own two-step resolution shape —
    /// and compares the result against the installed
    /// config on the six security fields
    /// (`ai::freshness_change`). Any difference
    /// refuses the turn BEFORE dispatch: nothing is
    /// transmitted, the fresh values are never
    /// silently adopted for this turn, and the
    /// refusal names what changed. The panel then
    /// lands the fresh truth through the ordinary
    /// reconcile + re-resolve (the A7f.2 machinery),
    /// so the NEXT send goes under the current
    /// configuration. A state file that cannot be
    /// read reliably fails the gate closed (S3's
    /// rule, extended from open to send): the
    /// blocked stand-in is installed and the send
    /// refuses. A freshness refusal is not an absent
    /// credential: it never opens the key prompt.
    ///
    /// Two residual windows are accepted and named
    /// (docs/archive/checkpoints/A8D-RECOVERY.md): a change landing between this
    /// check and the request reaching the wire, and
    /// a change landing mid-turn (NEED rounds reuse
    /// the turn-start-verified config; the next turn
    /// catches it).
    ///
    /// Returns true when the send may proceed.
    fn ai_freshness_gate(&mut self) -> bool {
        let Some(installed) = self.ai.session.config().cloned() else {
            return false;
        };
        // An installed blocked stand-in sends
        // nothing by construction — the engine's own
        // refusal stands, and there is no endpoint
        // for staleness to endanger. (This also
        // covers the state-unreliable posture, whose
        // only installed config is the stand-in.)
        if installed.selection_block.is_some() {
            return true;
        }
        // No state attached: there is no fresh slice
        // to read (the reconcile's own boundary), and
        // the held config is this process's only
        // truth.
        let Some(path) = self.state_path.clone() else {
            return true;
        };
        let fresh_slice = match Self::read_ai_slice_checked(&path) {
            Ok(fresh) => fresh,
            Err(detail) => {
                let reason =
                    format!("the state file could not be re-read reliably ({detail})");
                self.ai.state_unreliable = Some(reason.clone());
                self.ai_notice(format!(
                    "{reason} — this send was refused and nothing was sent: \
                     sending is blocked until the state file can be read, \
                     rather than sending under state that may be stale"
                ));
                // The stand-in is the only config
                // until a successful reconcile.
                self.ai_apply_provider();
                return false;
            }
        };
        // The panel's resolution shape over the
        // fresh inputs: build through the one
        // assembly, resolve the pick, then apply the
        // selected provider's remembered override —
        // exactly what `ai_reresolve` +
        // `ai_apply_provider` would install.
        let parsed = ai::load_providers();
        let merged = parsed.merged_with_state(&fresh_slice);
        let selected = merged.resolve(fresh_slice.provider.as_deref(), None);
        let fresh_cfg = if let Some(block) = &selected.selection_block {
            ai::blocked_config(block, &merged.system_prompt_extra, merged.context_policy)
        } else if let Some(provider) = merged.provider_named(&selected.provider_name) {
            ai::config_for(
                provider,
                fresh_slice.model_for(&provider.name),
                &merged.system_prompt_extra,
                merged.context_policy,
            )
        } else {
            selected.clone()
        };
        let Some(change) = ai::freshness_change(&installed, &fresh_cfg) else {
            return true;
        };
        let what = match change {
            ai::FreshnessChange::ProviderBlocked => format!(
                "the selected provider \"{}\" was removed or is now blocked",
                installed.provider_name
            ),
            ai::FreshnessChange::ProviderChanged => format!(
                "the selected provider changed from \"{}\" to \"{}\"",
                installed.provider_name, fresh_cfg.provider_name
            ),
            ai::FreshnessChange::EndpointChanged => format!(
                "the endpoint for \"{}\" changed from {} to {}",
                installed.provider_name, installed.base_url, fresh_cfg.base_url
            ),
            ai::FreshnessChange::AuthChanged => format!(
                "the authentication method for \"{}\" changed",
                installed.provider_name
            ),
            ai::FreshnessChange::CredentialChanged => format!(
                "the credential reference for \"{}\" changed",
                installed.provider_name
            ),
            ai::FreshnessChange::ModelChanged => format!(
                "the model for \"{}\" changed from {} to {}",
                installed.provider_name, installed.model, fresh_cfg.model
            ),
        };
        self.ai_notice(format!(
            "sending refused — nothing was sent: {what} outside this panel \
             since its configuration was resolved. The panel now shows the \
             current configuration; press Enter to send under it."
        ));
        // Land the fresh truth for the next send:
        // reconcile the held slice (A7f.2) and
        // re-resolve over it. This turn stays
        // refused — the fresh values are adopted for
        // the next turn only, never silently for
        // this one.
        self.ai_reconcile_state_at_open();
        self.ai_reresolve();
        false
    }

    /// Send the input's question (Enter in the panel).
    /// The panel-side wrapper around
    /// `Session::send`: it resolves the question,
    /// assembles the pending messages with the
    /// panel's context gatherers, and builds the
    /// log's target record; the session runs the
    /// refusal checks, the soft-cap gate, the log
    /// turn start, the history push and the dispatch.
    /// Over the soft cap, the first Enter only arms
    /// the warning the preview line shows; the
    /// second sends.
    fn ai_send(&mut self) {
        if self.ai.streaming() || self.ai.session.config().is_none() {
            return;
        }
        // A8d (W2): no send under a configuration
        // another process has since changed — the
        // freshness gate re-resolves from fresh
        // state and refuses the turn on any
        // security-field difference, before the
        // question is even assembled.
        if !self.ai_freshness_gate() {
            return;
        }
        // A reset (reload) may have cleared the target
        // while the panel stayed open: recapture it for
        // the fresh conversation.
        if self.ai.session.history_is_empty() && self.ai.target.is_none() {
            let (target, path) = self
                .selection_target()
                .unwrap_or_else(|| self.ai_target());
            self.ai.target = Some(target);
            self.ai.target_path = path;
        }
        // A8i: the range-shape check — a selection
        // whose shape the v1 landing can't hold
        // refuses here, by name, before the question
        // is assembled or anything is transmitted.
        if let Err(notice) = self.ai_edit_shape_check() {
            self.ai_notice(notice);
            return;
        }
        let typed = self.ai.input.trim().to_string();
        let question = if typed.is_empty() {
            self.ai_default_question().to_string()
        } else {
            typed
        };
        let messages = self.ai_pending_messages(&question);
        let cfg = self.ai.session.config().cloned().unwrap_or_default();
        let info = self.ai_target_info(&cfg);
        match self.ai.session.send(&question, messages, &info) {
            ai::SendOutcome::Dispatched => {
                self.ai.entries.push(AiEntry::Question(question));
                self.ai.input.clear();
                self.ai.input_cursor = 0;
                self.ai.follow = true;
                self.ai.answer_sink = ai::AnswerSink::new();
                // A new turn supersedes any pending
                // proposal: it was the previous
                // turn's offer, and this send's
                // reply is the one that may replace
                // it.
                self.ai.proposal = None;
            }
            // The warning is armed in the session; the
            // preview line shows it. Nothing else
            // happens on this Enter.
            ai::SendOutcome::CapWarning { .. } => {}
            // The selection block (A6d follow-up): the
            // send refused in the engine, before any
            // endpoint was involved. The wording names
            // the cause — the selected provider's
            // invalid authentication definition — and
            // both ways out.
            ai::SendOutcome::Refused(ai::Refusal::SelectedProviderRejected) => {
                let detail = cfg
                    .selection_block
                    .as_ref()
                    .map(|b| format!("\"{}\" ({})", b.provider_name, b.reason))
                    .unwrap_or_else(|| format!("\"{}\"", cfg.provider_name));
                self.ai_notice(format!(
                    "sending is blocked: the selected provider {detail} has an invalid authentication definition — repair it in ai.toml, or press Ctrl+P to select another provider"
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::NoKey) => {
                self.ai_notice(ai_setup_notice(&cfg));
            }
            // The stored method's refusals (A6d; the
            // store is live since A6e-E4): the send
            // never goes out keyless and never borrows
            // another method — each store outcome gets
            // its own wording.
            ai::SendOutcome::Refused(ai::Refusal::StoreUnavailable) => {
                self.ai_notice(format!(
                    "{} uses a stored credential ({}), but the gevcard credential store isn't available — check the [gevcard] storage policy in ai.toml, or press Ctrl+P to switch provider",
                    cfg.provider_name, cfg.credential
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::CredentialAbsent) => {
                self.ai_notice(format!(
                    "no credential is stored under {} for {} — or press Ctrl+P to switch provider",
                    cfg.credential, cfg.provider_name
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::StoreDenied) => {
                self.ai_notice(format!(
                    "the credential store refused access to {} — or press Ctrl+P to switch provider",
                    cfg.credential
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::StoreCancelled) => {
                self.ai_notice(format!(
                    "credential access for {} was cancelled — or press Ctrl+P to switch provider",
                    cfg.provider_name
                ));
            }
            // The E4 stored outcomes: the credential
            // exists but is withheld — the store's
            // data is not trustworthy, the endpoint
            // moved away from the origin the
            // credential was bound to, or the
            // endpoint is not HTTPS. Each names its
            // cause and its fix; none of them sends.
            ai::SendOutcome::Refused(ai::Refusal::StoreIntegrity) => {
                self.ai_notice(format!(
                    "the credential store's data for {} is damaged or untrustworthy, so nothing was sent — the stored credential may need to be set up again, or press Ctrl+P to switch provider",
                    cfg.credential
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::OriginMismatch) => {
                self.ai_notice(format!(
                    "{} now points at {}, but its stored credential ({}) was bound to a different endpoint — a stored credential is never sent to a re-pointed endpoint; fix the provider's base_url in ai.toml, or press Ctrl+P to switch provider",
                    cfg.provider_name, cfg.base_url, cfg.credential
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::InsecureDestination) => {
                self.ai_notice(format!(
                    "{} uses plain HTTP ({}), and a stored credential is only ever sent over HTTPS (loopback HTTP is fine) — change the provider's base_url to https:// in ai.toml, or press Ctrl+P to switch provider",
                    cfg.provider_name, cfg.base_url
                ));
            }
            ai::SendOutcome::Refused(ai::Refusal::NoModel) => {
                self.ai_notice(format!(
                    "no model chosen for {} — press Ctrl+P and pick one",
                    cfg.provider_name
                ));
            }
            // The guard above returns first when no
            // config is resolved.
            ai::SendOutcome::Refused(ai::Refusal::NoConfig) => {}
        }
    }

    /// Start a `GET /models` fetch for the active
    /// provider, unless this session already has its
    /// list (or one is in flight).
    fn ai_fetch_models(&mut self) {
        let Some(provider) = self.ai.providers.get(self.ai.active_provider) else {
            return;
        };
        let provider = provider.clone();
        if self.ai.models_cache.iter().any(|(n, _)| n == &provider.name) {
            return;
        }
        if self.ai.models_for.as_deref() == Some(provider.name.as_str()) {
            return;
        }
        // A stored provider's fetch resolves through
        // the installed store and runs under the
        // stored-auth transport discipline (A6e-E4:
        // the discovery request carries the
        // credential too, so its redirects are not
        // followed either).
        let key = self.ai_provider_key_for(&provider);
        let (tx, rx) = std::sync::mpsc::channel();
        if provider.auth == ai::AuthMethod::Stored {
            ai::spawn_models_stored(provider.base_url.clone(), key, tx);
        } else {
            ai::spawn_models(provider.base_url.clone(), key, tx);
        }
        self.ai.models_rx = Some(rx);
        self.ai.models_for = Some(provider.name);
    }

    /// Drain a finished model-list fetch into the
    /// session cache (called on every event-loop
    /// iteration, streaming or not).
    fn poll_ai_models(&mut self) {
        let Some(rx) = self.ai.models_rx.take() else {
            return;
        };
        match rx.try_recv() {
            Ok(result) => {
                if let Some(name) = self.ai.models_for.take() {
                    self.ai.models_cache.push((name, result));
                }
                self.ai_dropdown_clamp();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.ai.models_rx = Some(rx);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                if let Some(name) = self.ai.models_for.take() {
                    self.ai.models_cache.push((
                        name,
                        Err("the model list request ended unexpectedly".to_string()),
                    ));
                }
                self.ai_dropdown_clamp();
            }
        }
    }

    /// The active provider's fetched model list, when
    /// the fetch succeeded.
    fn ai_models_ok(&self) -> Option<&Vec<ai::ModelInfo>> {
        let provider = self.ai.providers.get(self.ai.active_provider)?;
        match self.ai.models_cache.iter().find(|(n, _)| n == &provider.name) {
            Some((_, Ok(list))) => Some(list),
            _ => None,
        }
    }

    /// The active provider's fetch error, when it
    /// failed.
    fn ai_models_err(&self) -> Option<&str> {
        let provider = self.ai.providers.get(self.ai.active_provider)?;
        match self.ai.models_cache.iter().find(|(n, _)| n == &provider.name) {
            Some((_, Err(e))) => Some(e.as_str()),
            _ => None,
        }
    }

    /// The dropdown's current list (follow-up 4):
    /// the provider list unless a dropdown is open
    /// in another mode.
    fn dropdown_mode(&self) -> DropMode {
        self.ai
            .dropdown
            .as_ref()
            .map(|d| d.mode)
            .unwrap_or(DropMode::Providers)
    }

    /// Whether any provider is set up at all: the
    /// model dropdown exists only then, and the
    /// chip shows "-/-" for its model segment
    /// while none is (follow-up 4).
    fn has_provider(&self) -> bool {
        !self.ai.providers.is_empty()
    }

    /// Whether a real preset (an index into
    /// `PROVIDER_PRESETS` other than Custom) is
    /// already set up (follow-up 4): a provider in
    /// the effective list carries its name OR its
    /// endpoint. A set-up preset never appears in
    /// the preset menu — there is no menu path
    /// that ends in "provider already exists".
    fn preset_is_setup(&self, preset: usize) -> bool {
        let Some(preset) = PROVIDER_PRESETS.get(preset) else {
            return false;
        };
        if preset.base_url.is_empty() {
            return false;
        }
        self.ai.providers.iter().any(|p| {
            p.name == preset.name
                || p.base_url.trim_end_matches('/') == preset.base_url.trim_end_matches('/')
        })
    }

    /// The preset menu's rows (follow-up 4): every
    /// real preset that is NOT already set up,
    /// then "Custom…" — always present, even when
    /// every preset is set up.
    fn preset_menu_items(&self) -> Vec<DropItem> {
        let mut items: Vec<DropItem> = (0..PROVIDER_PRESETS.len())
            .filter(|i| !PROVIDER_PRESETS[*i].base_url.is_empty() && !self.preset_is_setup(*i))
            .map(DropItem::Preset)
            .collect();
        items.push(DropItem::CustomAdd);
        items
    }

    /// The dropdown's selectable rows for its
    /// current mode (follow-up 4):
    /// - Providers: every provider, the
    ///   add-provider row, and the replace-key row
    ///   (Stored active provider only, follow-up 3).
    /// - Models: the active provider's models that
    ///   match the filter; a failed fetch
    ///   contributes the current model plus the
    ///   manual-entry row; a pending one
    ///   contributes none (the status line says
    ///   "loading…").
    /// - Presets: the preset menu (see
    ///   `preset_menu_items`).
    pub(super) fn dropdown_items(&self) -> Vec<DropItem> {
        match self.dropdown_mode() {
            DropMode::Providers => {
                let mut items: Vec<DropItem> = (0..self.ai.providers.len())
                    .map(DropItem::Provider)
                    .collect();
                items.push(DropItem::AddProvider);
                if let Some(active) = self.ai.providers.get(self.ai.active_provider) {
                    if active.auth == ai::AuthMethod::Stored && !active.credential.is_empty() {
                        items.push(DropItem::ReplaceKey);
                    }
                }
                items
            }
            DropMode::Models => {
                if !self.has_provider() {
                    return Vec::new();
                }
                let mut items = Vec::new();
                if let Some(models) = self.ai_models_ok() {
                    let filter = self
                        .ai
                        .dropdown
                        .as_ref()
                        .map(|d| d.filter.to_lowercase())
                        .unwrap_or_default();
                    for (i, m) in models.iter().enumerate() {
                        if filter.is_empty() || m.id.to_lowercase().contains(&filter) {
                            items.push(DropItem::Model(i));
                        }
                    }
                    if models.is_empty() {
                        items.push(DropItem::ManualModel);
                    }
                } else if self.ai_models_err().is_some() {
                    items.push(DropItem::CurrentModel);
                    items.push(DropItem::ManualModel);
                }
                items
            }
            DropMode::Presets => self.preset_menu_items(),
        }
    }

    /// Keep the dropdown's selection inside its item
    /// list (the list moves under it: filters, fetches,
    /// provider switches).
    fn ai_dropdown_clamp(&mut self) {
        let len = self.dropdown_items().len();
        if let Some(d) = &mut self.ai.dropdown {
            d.selected = if len == 0 {
                0
            } else {
                d.selected.min(len - 1)
            };
        }
    }

    /// Open the switcher on a given list, or switch
    /// the open switcher to it (follow-up 4). The
    /// selection lands on the list's natural first
    /// row: the active provider, the current model,
    /// the first menu entry. Opening the model list
    /// kicks off discovery for the active provider.
    fn ai_open_dropdown(&mut self, mode: DropMode) {
        let selected = match mode {
            DropMode::Providers => self.ai.active_provider,
            DropMode::Models => {
                let items = self.model_items_for_open();
                items
                    .iter()
                    .position(|i| matches!(i, DropItem::Model(_) | DropItem::CurrentModel))
                    .unwrap_or(0)
            }
            DropMode::Presets => 0,
        };
        self.ai.dropdown = Some(AiDropdown {
            mode,
            filter: String::new(),
            selected,
        });
        if mode == DropMode::Models {
            self.ai_fetch_models();
            // The fetch may have been cached already;
            // recompute the landing row against the
            // real item list.
            let items = self.dropdown_items();
            if let Some(d) = &mut self.ai.dropdown {
                d.selected = items
                    .iter()
                    .position(|i| matches!(i, DropItem::Model(_) | DropItem::CurrentModel))
                    .unwrap_or(0);
            }
        }
    }

    /// The model list's items as they would be with
    /// the dropdown in Models mode (the landing-row
    /// computation in `ai_open_dropdown`).
    fn model_items_for_open(&self) -> Vec<DropItem> {
        if !self.has_provider() {
            return Vec::new();
        }
        let mut items = Vec::new();
        if let Some(models) = self.ai_models_ok() {
            for i in 0..models.len() {
                items.push(DropItem::Model(i));
            }
            if models.is_empty() {
                items.push(DropItem::ManualModel);
            }
        } else if self.ai_models_err().is_some() {
            items.push(DropItem::CurrentModel);
            items.push(DropItem::ManualModel);
        }
        items
    }

    /// Move the open switcher to another list
    /// (follow-up 4: Tab/→ and Tab/← in the
    /// dropdown). The model list refuses to open
    /// while no provider is set up — it says so
    /// instead of opening an empty list. Switching
    /// lists never lifts a selection block: only
    /// an explicit provider selection does.
    fn ai_switch_dropdown_mode(&mut self, mode: DropMode) {
        if mode == DropMode::Models && !self.has_provider() {
            self.ai_notice(
                "no provider is set up yet — add one first (the + add provider… row)"
                    .to_string(),
            );
            return;
        }
        self.ai_open_dropdown(mode);
    }

    /// Open or close the PROVIDER dropdown (the
    /// panel chip's provider segment and Ctrl+P
    /// both land here; follow-up 4 split the
    /// switcher — the model list has its own
    /// toggle). While a request streams, switching
    /// is disabled — the status line says why.
    pub(super) fn ai_toggle_dropdown(&mut self) {
        if self.ai.form.is_some() || self.ai.credential_form.is_some() || self.ai.model_entry.is_some() {
            return;
        }
        if self.ai.dropdown.is_some() {
            self.ai.dropdown = None;
            return;
        }
        if self.ai.streaming() {
            self.status = Some(
                "model switching is disabled while a request is streaming — Esc cancels it"
                    .to_string(),
            );
            return;
        }
        self.ai_open_dropdown(DropMode::Providers);
    }

    /// Open or close the MODEL dropdown (the chip's
    /// model segment; follow-up 4). It exists only
    /// once a provider is set up — with none, the
    /// chip shows "-/-" and this says why instead
    /// of opening.
    pub(super) fn ai_toggle_model_dropdown(&mut self) {
        if self.ai.form.is_some() || self.ai.credential_form.is_some() || self.ai.model_entry.is_some() {
            return;
        }
        if self.ai.dropdown.as_ref().map(|d| d.mode) == Some(DropMode::Models) {
            self.ai.dropdown = None;
            return;
        }
        if self.ai.streaming() {
            self.status = Some(
                "model switching is disabled while a request is streaming — Esc cancels it"
                    .to_string(),
            );
            return;
        }
        if !self.has_provider() {
            self.ai_notice(
                "no provider is set up yet — set one up first (Ctrl+P, then + add provider…)"
                    .to_string(),
            );
            return;
        }
        self.ai_open_dropdown(DropMode::Models);
    }

    /// Switch the active provider: record the
    /// choice through the management layer (A6g
    /// step 2 — the pick write and the removal-
    /// block lift it may carry are one management
    /// operation; the panel never touches the
    /// block records itself), re-resolve the
    /// config, and load its models (the dropdown
    /// stays open on the provider's row).
    ///
    /// The session-side selection stands whatever
    /// the write's outcome (the historical
    /// preference behaviour): a Pending write is
    /// retried on the poll path and its failure is
    /// announced if it never lands; a Failed write
    /// is announced at once. When no management
    /// paths exist the pick keeps the historical
    /// in-memory + preference-write path.
    fn ai_switch_provider(&mut self, idx: usize) {
        if idx >= self.ai.providers.len() {
            return;
        }
        self.ai.active_provider = idx;
        let name = self.ai.providers[idx].name.clone();
        match self.manage_paths() {
            Some((ai_path, state_path)) => {
                match gev_ai::manage::select_provider(&ai_path, &state_path, &name) {
                    gev_ai::manage::SelectOutcome::Landed {
                        lifted_block,
                        durability_uncertain,
                    } => {
                        self.ai_reload_state();
                        if lifted_block {
                            self.ai_notice(format!(
                                "{name} selected — its removal block is lifted"
                            ));
                        }
                        if durability_uncertain {
                            self.ai_notice(format!(
                                "the selection of {name} was saved — durability unconfirmed"
                            ));
                        }
                    }
                    gev_ai::manage::SelectOutcome::Pending { .. } => {
                        self.ai.pending_select = Some(PendingSelect {
                            name: name.clone(),
                            attempts: 0,
                        });
                        self.ai_notice(format!(
                            "selecting {name} — saving the choice is still unconfirmed; it will be retried"
                        ));
                    }
                    gev_ai::manage::SelectOutcome::Failed(failure) => {
                        self.ai_notice(format!(
                            "the selection of {name} could not be saved: {failure}"
                        ));
                    }
                }
            }
            None => {
                self.state_ai.provider = Some(name.clone());
                self.persist_state();
            }
        }
        // The explicit selection supersedes an
        // armed block on this name in the session,
        // whatever the write's outcome (the disk
        // lift is the management layer's, reported
        // above; a selection of a DIFFERENT name
        // disarms through ai_apply_provider's
        // moved-on rule, as before).
        self.state_ai.provider = Some(name.clone());
        if self
            .ai
            .selection_block
            .as_ref()
            .is_some_and(|b| b.provider_name == name)
        {
            self.ai.selection_block = None;
        }
        self.ai_apply_provider();
        // The provider-driven credential check
        // (A6g completion): selecting a stored
        // provider whose credential is absent opens
        // the masked key entry instead of fetching
        // models keylessly and noticing. Other
        // classes (store down, origin mismatch, an
        // Env offer) report inside the check and
        // the switch continues as before.
        if self.ai_maybe_prompt_credential(idx) {
            return;
        }
        self.ai_fetch_models();
        if let Some(d) = &mut self.ai.dropdown {
            if d.mode == DropMode::Providers {
                d.selected = idx;
            }
        }
        if let Some(cfg) = self.ai.session.config().cloned() {
            if cfg.wants_key() && self.ai_key_for(&cfg).is_none() {
                self.ai_notice(format!(
                    "{name}: key not set — {}",
                    key_setup_hint(&cfg)
                ));
            } else if cfg.model.trim().is_empty() {
                self.ai_notice(format!(
                    "{name}: no model chosen yet — pick one below"
                ));
            }
        }
    }

    /// Pick a model for the active provider: the choice
    /// is remembered per provider in state (it beats
    /// `ai.toml`'s model until changed) and the
    /// dropdown closes.
    fn ai_pick_model(&mut self, model_idx: usize) {
        let Some(models) = self.ai_models_ok() else {
            return;
        };
        let Some(info) = models.get(model_idx) else {
            return;
        };
        let id = info.id.clone();
        let Some(provider) = self.ai.providers.get(self.ai.active_provider) else {
            return;
        };
        let name = provider.name.clone();
        self.state_ai.set_model(&name, &id);
        self.persist_state();
        self.ai_apply_provider();
        self.ai.dropdown = None;
        self.ai_notice(format!("model switched to {id} ({name})"));
    }

    /// Keys while the switcher dropdown is open: it
    /// owns them all. The dropdown is one of three
    /// lists (follow-up 4): Tab/→ moves provider →
    /// model, Tab/← moves back, Esc in the preset
    /// menu returns to the provider list (Esc
    /// elsewhere closes, as Ctrl+P does everywhere).
    /// The operation keys (Del, Ctrl+T) are
    /// provider-list operations; in the other lists
    /// they say so instead of acting on a provider
    /// the user is not looking at.
    fn handle_dropdown_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let mode = self.dropdown_mode();
        // The operation keys (A6g steps 3–4) run
        // first: they manage their own arm state.
        // Every other key disarms both armed
        // operations before it is handled.
        match key.code {
            KeyCode::Delete => {
                self.ai.test_arm = None;
                if mode != DropMode::Providers {
                    self.ai_notice(
                        "provider operations live in the provider list — Tab switches lists"
                            .to_string(),
                    );
                } else if let Some(idx) = self.dropdown_target_provider() {
                    self.ai_remove_provider(idx);
                } else {
                    // No provider under the selected
                    // row (the "+ add provider…" row):
                    // say so instead of silently
                    // doing nothing (follow-up 3).
                    self.ai_notice("select a provider row to remove it".to_string());
                }
                return false;
            }
            KeyCode::Char('t' | 'T') if ctrl => {
                self.ai.remove_arm = None;
                if mode != DropMode::Providers {
                    self.ai_notice(
                        "provider operations live in the provider list — Tab switches lists"
                            .to_string(),
                    );
                } else if let Some(idx) = self.dropdown_target_provider() {
                    self.ai_test_connection(idx);
                } else {
                    // No provider under the selected
                    // row (the "+ add provider…" row):
                    // say so instead of silently
                    // doing nothing (follow-up 3,
                    // manual feedback: "Ctrl+T does
                    // nothing").
                    self.ai_notice(
                        "select a provider row to test its connection".to_string(),
                    );
                }
                return false;
            }
            _ => {}
        }
        // Navigation does NOT disarm (follow-up 3):
        // arrowing to re-check the row an operation
        // is armed on must not cancel the
        // confirmation — with the old disarm-on-any-
        // key, Del → arrow → Del re-armed forever
        // and read as completely broken. List
        // switches (Tab/←/→) do not disarm either —
        // they are navigation in the same sense.
        // Every other key still disarms both arms.
        if !matches!(
            key.code,
            KeyCode::Up | KeyCode::Down | KeyCode::Tab | KeyCode::BackTab | KeyCode::Left | KeyCode::Right
        ) {
            self.ai.remove_arm = None;
            self.ai.test_arm = None;
        }
        match key.code {
            KeyCode::Esc => {
                if mode == DropMode::Presets {
                    // The preset menu is a submenu of
                    // the provider list: Esc steps
                    // back to it rather than closing.
                    self.ai_open_dropdown(DropMode::Providers);
                } else {
                    self.ai.dropdown = None;
                }
            }
            KeyCode::Char('p' | 'P') if ctrl => self.ai.dropdown = None,
            KeyCode::Tab | KeyCode::Right => {
                match mode {
                    DropMode::Providers => self.ai_switch_dropdown_mode(DropMode::Models),
                    DropMode::Models => self.ai_switch_dropdown_mode(DropMode::Providers),
                    DropMode::Presets => self.ai_switch_dropdown_mode(DropMode::Providers),
                }
            }
            KeyCode::BackTab | KeyCode::Left => {
                match mode {
                    DropMode::Models => self.ai_switch_dropdown_mode(DropMode::Providers),
                    DropMode::Providers => self.ai_switch_dropdown_mode(DropMode::Models),
                    DropMode::Presets => self.ai_switch_dropdown_mode(DropMode::Providers),
                }
            }
            KeyCode::Up => {
                if let Some(d) = &mut self.ai.dropdown {
                    d.selected = d.selected.saturating_sub(1);
                }
            }
            KeyCode::Down => {
                let len = self.dropdown_items().len();
                if let Some(d) = &mut self.ai.dropdown {
                    d.selected = (d.selected + 1).min(len.saturating_sub(1));
                }
            }
            KeyCode::Enter => {
                let items = self.dropdown_items();
                let selected = self.ai.dropdown.as_ref().map(|d| d.selected);
                match selected.and_then(|s| items.get(s).copied()) {
                    Some(item) => self.ai_dropdown_enter(item),
                    None => {}
                }
            }
            KeyCode::Backspace => {
                if mode == DropMode::Models {
                    if let Some(d) = &mut self.ai.dropdown {
                        d.filter.pop();
                    }
                    self.ai_dropdown_refilter_select();
                }
            }
            KeyCode::Char(c) if !ctrl => {
                match mode {
                    DropMode::Models => {
                        if let Some(d) = &mut self.ai.dropdown {
                            d.filter.push(c);
                        }
                        self.ai_dropdown_refilter_select();
                    }
                    DropMode::Providers => {
                        // Typing in the provider list
                        // is a model search (the
                        // combined list's old
                        // behaviour): it switches to
                        // the model list with the
                        // typed filter.
                        if self.has_provider() {
                            self.ai_open_dropdown(DropMode::Models);
                            if let Some(d) = &mut self.ai.dropdown {
                                d.filter.push(c);
                            }
                            self.ai_dropdown_refilter_select();
                        }
                    }
                    DropMode::Presets => {}
                }
            }
            _ => {}
        }
        false
    }

    /// Open the add-CUSTOM form (the preset menu's
    /// "Custom…" row, by Enter or by click;
    /// follow-up 4): Name + Base URL + Auth only —
    /// Custom was already chosen in the menu, and
    /// the model is picked later in the model
    /// dropdown. Stored auth by default.
    fn ai_open_add_form(&mut self) {
        self.ai.dropdown = None;
        self.ai.form = Some(ProviderForm {
            name: String::new(),
            base_url: String::new(),
            auth: ai::AuthMethod::Stored,
            api_key_env: String::new(),
            api_key: String::new(),
            consent_prompt: false,
            created_credential: None,
            preset_provider: false,
            preset_url_editable: false,
            field: 0,
            cursor: 0,
            error: None,
            mode: FormMode::Add,
            key_delete_armed: false,
        });
    }

    /// Open the preset SETUP PAGE (the preset
    /// menu's preset row; follow-up 4's pick,
    /// follow-up 5's page): the preset supplies
    /// the name and the starting authentication,
    /// and the page carries the rows its profile
    /// needs — the masked API-key row and Auth,
    /// plus an editable Base URL row for a preset
    /// whose endpoint is the user's own (Ollama).
    /// The key is entered on the same page as the
    /// rest of the setup. NOTHING is created
    /// before the page's confirm (Esc leaves no
    /// provider behind); the confirm runs the
    /// shared add chain (`ai_form_confirm_add`),
    /// key store included.
    fn ai_add_preset(&mut self, preset: usize) {
        let Some(preset) = PROVIDER_PRESETS.get(preset) else {
            return;
        };
        let (name, url, auth, url_editable) = (
            preset.name.to_string(),
            preset.base_url.to_string(),
            preset.auth,
            preset.url_editable,
        );
        self.ai.dropdown = None;
        self.ai.form = Some(ProviderForm {
            name,
            base_url: url,
            auth,
            api_key_env: String::new(),
            api_key: String::new(),
            consent_prompt: false,
            created_credential: None,
            preset_provider: true,
            preset_url_editable: url_editable,
            field: 0,
            cursor: 0,
            error: None,
            mode: FormMode::PresetSetup,
            key_delete_armed: false,
        });
    }

    /// Open the manual model-entry prompt (the
    /// model list's "type a model name…" row;
    /// follow-up 4), prefilled with the current
    /// effective model so the common case is an
    /// edit, not a retype.
    fn ai_open_model_entry(&mut self) {
        let current = self
            .ai
            .session
            .config()
            .map(|c| c.model.clone())
            .unwrap_or_default();
        self.ai.dropdown = None;
        let cursor = current.chars().count();
        self.ai.model_entry = Some(ModelEntryForm {
            text: current,
            cursor,
        });
    }

    /// Confirm the manual model entry: the typed
    /// model is saved for the active provider
    /// through the same per-provider persistence a
    /// model pick uses (`state_ai.set_model` +
    /// `persist_state`). An empty entry is a
    /// notice, not a save — it would clear the
    /// provider's model silently.
    fn ai_model_entry_confirm(&mut self) {
        let Some(entry) = self.ai.model_entry.take() else {
            return;
        };
        let id = entry.text.trim().to_string();
        if id.is_empty() {
            self.ai_notice("no model was entered — nothing was saved".to_string());
            return;
        }
        let Some(provider) = self.ai.providers.get(self.ai.active_provider) else {
            return;
        };
        let name = provider.name.clone();
        self.state_ai.set_model(&name, &id);
        self.persist_state();
        self.ai_apply_provider();
        self.ai_notice(format!("model switched to {id} ({name})"));
    }

    /// Keys while the manual model-entry prompt is
    /// open: it owns them all (text editing, Enter
    /// confirms, Esc cancels).
    fn handle_model_entry_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => self.ai.model_entry = None,
            KeyCode::Enter => self.ai_model_entry_confirm(),
            KeyCode::Backspace => {
                if let Some(e) = &mut self.ai.model_entry {
                    if e.cursor > 0 {
                        let byte = e
                            .text
                            .char_indices()
                            .nth(e.cursor - 1)
                            .map(|(b, _)| b)
                            .unwrap_or(0);
                        e.text.remove(byte);
                        e.cursor -= 1;
                    }
                }
            }
            KeyCode::Delete => {
                if let Some(e) = &mut self.ai.model_entry {
                    let byte = e
                        .text
                        .char_indices()
                        .nth(e.cursor)
                        .map(|(b, _)| b)
                        .unwrap_or(e.text.len());
                    if byte < e.text.len() {
                        e.text.remove(byte);
                    }
                }
            }
            KeyCode::Left => {
                if let Some(e) = &mut self.ai.model_entry {
                    e.cursor = e.cursor.saturating_sub(1);
                }
            }
            KeyCode::Right => {
                if let Some(e) = &mut self.ai.model_entry {
                    let n = e.text.chars().count();
                    e.cursor = (e.cursor + 1).min(n);
                }
            }
            KeyCode::Home => {
                if let Some(e) = &mut self.ai.model_entry {
                    e.cursor = 0;
                }
            }
            KeyCode::End => {
                if let Some(e) = &mut self.ai.model_entry {
                    e.cursor = e.text.chars().count();
                }
            }
            KeyCode::Char(c) if !ctrl => {
                if let Some(e) = &mut self.ai.model_entry {
                    let pos = e.cursor;
                    let byte = e
                        .text
                        .char_indices()
                        .nth(pos)
                        .map(|(b, _)| b)
                        .unwrap_or(e.text.len());
                    e.text.insert(byte, c);
                    e.cursor = pos + 1;
                }
            }
            _ => {}
        }
        false
    }

    /// Enter on a switcher-dropdown row — "open
    /// this row" (follow-up 3, manual feedback:
    /// edit belongs on Enter, not Ctrl+E). A
    /// provider row that is NOT active switches to
    /// it (the dropdown stays open, as a switch
    /// always has); a provider row that IS already
    /// active opens its edit form — so the setup
    /// flow is Enter (switch) → Enter again (edit).
    /// Model rows pick, the current-model row
    /// closes, the add row opens the add form, all
    /// as before. The mouse click dispatch shares
    /// this exact rule.
    fn ai_dropdown_enter(&mut self, item: DropItem) {
        match item {
            DropItem::Provider(i) => {
                // The one exception to "active
                // opens edit": while a selection
                // block is armed, the panel is
                // showing a blocked stand-in, and an
                // explicit Enter on ANY provider row
                // is the selection that lifts the
                // block (the A6d follow-up / A6f-3
                // carried rule) — whether the row is
                // the blocked provider itself or the
                // listed provider the user moves to.
                // It is a selection, not an edit.
                if i == self.ai.active_provider && self.ai.selection_block.is_none() {
                    // A Stored active provider whose
                    // credential is absent gets its
                    // automatic key prompt first (the
                    // provider-driven rule — this is
                    // the §3 re-select flow); every
                    // other case (key present, Env
                    // offer reported, None) falls
                    // through to the edit form.
                    if !self.ai_maybe_prompt_credential(i) {
                        self.ai_open_edit_form(i);
                    }
                } else {
                    self.ai_switch_provider(i);
                }
            }
            DropItem::AddProvider => {
                // The add row opens the preset menu
                // (follow-up 4), not a form.
                self.ai_open_dropdown(DropMode::Presets);
            }
            DropItem::Preset(i) => self.ai_add_preset(i),
            DropItem::CustomAdd => self.ai_open_add_form(),
            DropItem::ReplaceKey => {
                let idx = self.ai.active_provider;
                self.ai_open_credential_form_inner(idx, false);
            }
            DropItem::Model(i) => self.ai_pick_model(i),
            DropItem::CurrentModel => self.ai.dropdown = None,
            DropItem::ManualModel => self.ai_open_model_entry(),
        }
    }

    /// A plain click on a switcher-dropdown row
    /// (follow-up 3): the mouse twin of Enter on
    /// that row — it routes through the same
    /// `ai_dropdown_enter` dispatch, so a click on
    /// an inactive provider switches (and the
    /// provider-driven credential prompt still
    /// fires) and a click on the active provider
    /// opens its edit form. Armed operations are
    /// disarmed first, exactly as a non-operation
    /// keypress in the dropdown disarms them.
    pub(super) fn ai_dropdown_click(&mut self, item: DropItem) {
        self.ai.remove_arm = None;
        self.ai.test_arm = None;
        // Land the dropdown's selection on the
        // clicked row, as if the user had arrowed
        // to it before pressing Enter.
        if let Some(pos) = self.dropdown_items().iter().position(|i| *i == item) {
            if let Some(d) = &mut self.ai.dropdown {
                d.selected = pos;
            }
        }
        self.ai_dropdown_enter(item);
    }

    /// A plain click on a provider-form row
    /// (follow-up 3): focus the row. A text row
    /// takes the text cursor from the click column
    /// (the value starts at a fixed offset — the
    /// label is ` {label:<12}: `, 15 columns — and
    /// the renderer positions the cursor by display
    /// width, so the click maps back the same way,
    /// clamped to the text). The Preset/Auth choice
    /// rows cycle forward, as a Right-arrow press
    /// does; the Replace/Delete key rows trigger
    /// their Enter actions (Delete's two-press arm
    /// still applies: a first click arms, a second
    /// confirms).
    pub(super) fn ai_form_click(&mut self, field: FormField, column: u16) {
        use unicode_width::UnicodeWidthChar as _;
        let Some(pos) = self
            .ai
            .form
            .as_ref()
            .and_then(|f| f.visible_fields().iter().position(|x| *x == field))
        else {
            return;
        };
        if let Some(f) = &mut self.ai.form {
            f.field = pos;
        }
        match field {
            FormField::Auth => self.ai_form_cycle_auth(1),
            FormField::ReplaceKey => self.ai_form_replace_key(),
            FormField::DeleteKey => self.ai_form_delete_key(),
            _ => {
                let inner_x = self.ai.rect.map(|r| r.x).unwrap_or(0);
                let want = column.saturating_sub(inner_x + 15) as usize;
                if let Some(f) = &mut self.ai.form {
                    f.key_delete_armed = false;
                    let mut idx = 0usize;
                    let mut width = 0usize;
                    if let Some(text) = f.text(field) {
                        for c in text.chars() {
                            let cw = c.width().unwrap_or(0);
                            if width + cw > want {
                                break;
                            }
                            width += cw;
                            idx += 1;
                        }
                    }
                    f.cursor = idx;
                }
            }
        }
    }

    /// After a filter edit, land the selection on the
    /// first model row (or the first row at all): the
    /// row it was on may have been filtered away.
    fn ai_dropdown_refilter_select(&mut self) {
        let items = self.dropdown_items();
        let first_model = items
            .iter()
            .position(|i| matches!(i, DropItem::Model(_)))
            .unwrap_or(0);
        if let Some(d) = &mut self.ai.dropdown {
            d.selected = first_model.min(items.len().saturating_sub(1));
        }
    }

    /// Keys while the add-provider form is open: it
    /// owns them all.
    fn handle_form_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        // The in-form plaintext-consent prompt
        // (follow-up 5) owns the keys while armed,
        // exactly as the credential form's does:
        // 'y' approves and retries the key store;
        // any other key stands it down (the store
        // does not happen; the already-created
        // provider stays, unauthenticated).
        if self.ai.form.as_ref().is_some_and(|f| f.consent_prompt) {
            match key.code {
                KeyCode::Char('y') => {
                    if let Some(form) = self.ai.form.take() {
                        self.ai_form_store_key(form, true);
                    }
                }
                _ => {
                    if let Some(f) = &mut self.ai.form {
                        f.consent_prompt = false;
                        f.error = Some(
                            "plaintext storage was not approved — the key was not stored"
                                .to_string(),
                        );
                    }
                }
            }
            return false;
        }
        let current = self.ai.form.as_ref().map(|f| f.current_field());
        match key.code {
            KeyCode::Esc => self.ai.form = None,
            KeyCode::Tab => self.ai_form_step(1),
            KeyCode::BackTab => self.ai_form_step(-1),
            // Up/Down are Tab/BackTab's twins
            // (follow-up 3): the same wrapping step
            // over the visible rows.
            KeyCode::Up => self.ai_form_step(-1),
            KeyCode::Down => self.ai_form_step(1),
            KeyCode::Enter => match current {
                Some(FormField::ReplaceKey) => self.ai_form_replace_key(),
                Some(FormField::DeleteKey) => self.ai_form_delete_key(),
                // Enter on the last non-key row
                // confirms (follow-up 4: there is no
                // Model row any more — in the add
                // form and a custom edit that is Auth
                // or the Env row under it; in the
                // preset edit it is Auth/Env, the key
                // rows sitting BEFORE them and
                // reached directly, never by
                // Enter-ing through).
                Some(field) if self
                    .ai
                    .form
                    .as_ref()
                    .is_some_and(|f| f.confirm_field() == field) =>
                {
                    self.ai_form_confirm()
                }
                _ => self.ai_form_step(1),
            },
            KeyCode::Backspace => self.ai_form_delete(-1),
            KeyCode::Delete => self.ai_form_delete(1),
            KeyCode::Left => match current {
                Some(FormField::Auth) => self.ai_form_cycle_auth(-1),
                _ => {
                    if let Some(f) = &mut self.ai.form {
                        f.cursor = f.cursor.saturating_sub(1);
                    }
                }
            },
            KeyCode::Right => match current {
                Some(FormField::Auth) => self.ai_form_cycle_auth(1),
                _ => {
                    if let Some(f) = &mut self.ai.form {
                        let field = f.current_field();
                        let n = f.text(field).map(|t| t.chars().count()).unwrap_or(0);
                        f.cursor = (f.cursor + 1).min(n);
                    }
                }
            },
            KeyCode::Home => {
                if let Some(f) = &mut self.ai.form {
                    f.cursor = 0;
                }
            }
            KeyCode::End => {
                if let Some(f) = &mut self.ai.form {
                    let field = f.current_field();
                    f.cursor = f.text(field).map(|t| t.chars().count()).unwrap_or(0);
                }
            }
            KeyCode::Char(_) if !ctrl => match current {
                Some(FormField::Auth) => self.ai_form_cycle_auth(1),
                Some(field) => {
                    if let Some(f) = &mut self.ai.form {
                        f.error = None;
                        f.key_delete_armed = false;
                        let pos = f.cursor;
                        if let Some(text) = f.text_mut(field) {
                            let byte = text
                                .char_indices()
                                .nth(pos)
                                .map(|(b, _)| b)
                                .unwrap_or(text.len());
                            let c = match key.code {
                                KeyCode::Char(c) => c,
                                _ => unreachable!(),
                            };
                            text.insert(byte, c);
                            f.cursor = pos + 1;
                        }
                    }
                }
                None => {}
            },
            _ => {}
        }
        false
    }

    /// Cycle the form's authentication method
    /// (Stored → Env → None, wrapping). Stored is
    /// the form's default; the visible rows follow
    /// the method (the env row exists only under
    /// Env, the key rows only under Stored in an
    /// edit).
    fn ai_form_cycle_auth(&mut self, delta: i32) {
        if let Some(f) = &mut self.ai.form {
            f.error = None;
            f.key_delete_armed = false;
            const ORDER: [ai::AuthMethod; 3] = [
                ai::AuthMethod::Stored,
                ai::AuthMethod::Env,
                ai::AuthMethod::None,
            ];
            let pos = ORDER.iter().position(|m| *m == f.auth).unwrap_or(0);
            f.auth = ORDER[(pos as i32 + delta).rem_euclid(3) as usize];
            // The visible rows move with the method
            // (follow-up 5's order: the key row
            // exists only under Stored, the env row
            // only under Env), so the Auth row's
            // index changes under the focus —
            // re-land the focus on Auth itself.
            let fields = f.visible_fields();
            if let Some(pos) = fields.iter().position(|x| *x == FormField::Auth) {
                f.field = pos;
            }
            f.cursor = 0;
        }
    }

    /// Move the form's focus by one row (wrapping
    /// over the VISIBLE rows), landing the cursor
    /// at the row text's end.
    fn ai_form_step(&mut self, delta: i32) {
        if let Some(f) = &mut self.ai.form {
            let len = f.visible_fields().len() as i32;
            f.field = (f.field as i32 + delta).rem_euclid(len) as usize;
            f.key_delete_armed = false;
            let field = f.current_field();
            f.cursor = f.text(field).map(|t| t.chars().count()).unwrap_or(0);
        }
    }

    /// Delete one char before (`dir < 0`) or after
    /// the form cursor in the focused TEXT row
    /// (choice and action rows have no text).
    fn ai_form_delete(&mut self, dir: i32) {
        if let Some(f) = &mut self.ai.form {
            f.error = None;
            let field = f.current_field();
            let cursor = f.cursor;
            let Some(text) = f.text_mut(field) else {
                return;
            };
            let pos = if dir < 0 {
                if cursor == 0 {
                    return;
                }
                cursor - 1
            } else {
                cursor
            };
            let mut chars: Vec<char> = text.chars().collect();
            if pos < chars.len() {
                chars.remove(pos);
                *text = chars.into_iter().collect();
                if dir < 0 {
                    f.cursor -= 1;
                }
            }
        }
    }

    /// The edit form's Replace-key row (A6g
    /// completion): key replacement lives in the
    /// edit interface, not behind a shortcut. The
    /// row acts on the SAVED definition, so an
    /// unsaved edit is refused with the reason;
    /// a clean form closes and the masked
    /// credential form opens for the provider.
    fn ai_form_replace_key(&mut self) {
        let Some(form) = self.ai.form.take() else {
            return;
        };
        let FormMode::Edit { original } = &form.mode else {
            return;
        };
        let original = original.clone();
        let Some(current) = self
            .ai
            .providers
            .iter()
            .find(|p| p.name == original)
            .cloned()
        else {
            self.ai_form_fail(form, format!("provider {original} is no longer in the list"));
            return;
        };
        if form.is_dirty(&current) {
            self.ai_form_fail(
                form,
                "save this edit first (Enter on the last field), then reopen the edit form to manage the key"
                    .to_string(),
            );
            return;
        }
        if let Some(idx) = self.ai.providers.iter().position(|p| p.name == original) {
            self.ai_open_credential_form_inner(idx, false);
        }
    }

    /// The edit form's Delete-key row (A6g
    /// completion): two-press, like the other
    /// destructive panel operations. The deletion
    /// itself runs through the management layer's
    /// wrapper (the shared helper the credential
    /// form's Ctrl+D uses) — the still-referenced
    /// protection included.
    fn ai_form_delete_key(&mut self) {
        let Some(mut form) = self.ai.form.take() else {
            return;
        };
        let FormMode::Edit { original } = &form.mode else {
            return;
        };
        let original = original.clone();
        let Some(current) = self
            .ai
            .providers
            .iter()
            .find(|p| p.name == original)
            .cloned()
        else {
            self.ai_form_fail(form, format!("provider {original} is no longer in the list"));
            return;
        };
        if form.is_dirty(&current) {
            self.ai_form_fail(
                form,
                "save this edit first (Enter on the last field), then reopen the edit form to manage the key"
                    .to_string(),
            );
            return;
        }
        if !form.key_delete_armed {
            form.key_delete_armed = true;
            form.error = Some(format!(
                "press Enter again to delete the stored key for {original} — the provider stays, unauthenticated"
            ));
            self.ai.form = Some(form);
            return;
        }
        match self.ai_delete_credential(&original, &current.credential) {
            Ok(notice) => self.ai_notice(notice),
            Err(msg) => {
                form.key_delete_armed = false;
                self.ai_form_fail(form, msg);
            }
        }
    }

    /// Confirm the provider form (A6g step 4): the
    /// add and edit flows both run through the
    /// management layer — validation, the home
    /// decision, persistence, and activation are
    /// manage's; the form keeps the presentation
    /// (its field wording, and the outcome-to-
    /// notice mapping in the panel's voice). The
    /// validation RULES are manage's (the brief's
    /// split: rules in the core, wording in the
    /// host): the empty-name/endpoint refusal is
    /// worded here exactly as the form has always
    /// worded it, over manage's verdict.
    fn ai_form_confirm(&mut self) {
        let Some(form) = self.ai.form.take() else {
            return;
        };
        match &form.mode {
            FormMode::Add | FormMode::PresetSetup => self.ai_form_confirm_add(form),
            FormMode::Edit { original } => {
                let original = original.clone();
                self.ai_form_confirm_edit(form, &original);
            }
        }
    }

    /// Reopen the form with an error (the confirm
    /// paths' shared failure shape).
    fn ai_form_fail(&mut self, form: ProviderForm, msg: String) {
        self.ai.form = Some(ProviderForm {
            error: Some(msg),
            ..form
        });
    }

    /// The host wording for a management
    /// validation refusal the form presents: the
    /// empty-field rule and the duplicate rule
    /// keep the form's historical sentences (the
    /// brief's split — the rules are the core's,
    /// the wording is the host's); every other
    /// refusal carries manage's own wording.
    fn validation_wording(failure: &gev_ai::manage::ValidationFailure, name: &str) -> String {
        use gev_ai::manage::ValidationFailure;
        match failure {
            ValidationFailure::EmptyName | ValidationFailure::EmptyBaseUrl => {
                "a provider needs a name and a base URL".to_string()
            }
            ValidationFailure::DuplicateName { .. } => {
                format!("a provider named {name} already exists")
            }
            other => other.to_string(),
        }
    }

    /// Confirm the form as an ADD (A6g step 4):
    /// `manage::add_provider` validates, appends
    /// to `ai.toml` when provably safe (else
    /// stores in state), and activates the new
    /// provider; the panel maps the outcome to
    /// its historical notices, reloads, and
    /// reopens the dropdown on the new provider
    /// with its models loading — the flow the
    /// form has always presented.
    fn ai_form_confirm_add(&mut self, form: ProviderForm) {
        // Follow-up 5: once this form's add has
        // landed, a further confirm retries ONLY
        // the key store (the consent retry, or a
        // retry after a failed store) — the
        // provider is never re-added.
        if form.created_credential.is_some() {
            self.ai_form_store_key(form, false);
            return;
        }
        let name = form.name.trim().to_string();
        let base_url = form.base_url.trim().trim_end_matches('/').to_string();
        // No model from the form (follow-up 4): the
        // model is chosen afterwards in the model
        // dropdown (or typed via its manual row).
        let model = String::new();
        // The form's chosen method (A6g completion):
        // Stored is the default and carries an
        // internally generated credential id (the
        // user never sees or manages it); Env keeps
        // the typed variable NAME; None sends no
        // key. No derivation from the env field —
        // the method is what the form says it is.
        let auth = form.auth;
        let Some((ai_path, state_path)) = self.manage_paths() else {
            self.ai_form_fail(
                form,
                "provider management is unavailable (no state location)".to_string(),
            );
            return;
        };
        let (api_key_env, credential) = match auth {
            ai::AuthMethod::Stored => (
                String::new(),
                gev_ai::manage::generate_credential_id(&ai_path, &state_path, &name),
            ),
            ai::AuthMethod::Env => (form.api_key_env.trim().to_string(), String::new()),
            ai::AuthMethod::None => (String::new(), String::new()),
        };
        let provider = ai::Provider {
            name: name.clone(),
            base_url,
            model,
            api_key_env,
            auth,
            credential,
        };
        // The same-page key (follow-up 5) is
        // validated BEFORE anything is created —
        // the credential form's own pre-store
        // checks, applied to the form's endpoint:
        // a key that could never be stored fails
        // the confirm with nothing created, rather
        // than stranding a provider behind it.
        if auth == ai::AuthMethod::Stored && !form.api_key.is_empty() {
            if form.api_key.chars().any(|c| c.is_control()) {
                self.ai_form_fail(
                    form,
                    "the key contains characters a credential cannot hold".to_string(),
                );
                return;
            }
            if ai::endpoint_origin(&provider.base_url).is_none() {
                self.ai_form_fail(
                    form,
                    format!(
                        "{}'s endpoint has no usable origin — the key cannot be bound to it",
                        provider.name
                    ),
                );
                return;
            }
        }
        use gev_ai::manage::{AddDefinition, ManageFailure};
        let outcome = gev_ai::manage::add_provider(&ai_path, &state_path, &provider);
        if let Some(backup) = &outcome.state_backup {
            self.ai_notice(format!(
                "the state file was malformed and was backed up to {}",
                backup.display()
            ));
        }
        match outcome.definition {
            AddDefinition::Rejected(failure) => {
                self.ai_form_fail(form, Self::validation_wording(&failure, &name));
                return;
            }
            AddDefinition::Failed(ManageFailure::Append(failure)) => {
                // A persistence failure is not the
                // fallback decision: nothing is
                // added anywhere; the form reopens
                // with the failure as what it is.
                self.ai_form_fail(
                    form,
                    format!("provider could not be saved to ai.toml: {failure}"),
                );
                return;
            }
            AddDefinition::Failed(failure) => {
                self.ai_form_fail(
                    form,
                    format!("provider could not be saved: {failure}"),
                );
                return;
            }
            AddDefinition::Appended {
                durability_uncertain,
            } => {
                if durability_uncertain {
                    // The entry IS in ai.toml; only
                    // its durability confirmation
                    // failed (the committed case,
                    // disclosed as such).
                    self.ai_notice(format!(
                        "provider {name} added (saved to ai.toml — durability unconfirmed)"
                    ));
                } else {
                    self.ai_notice(format!("provider {name} added (saved to ai.toml)"));
                }
            }
            AddDefinition::StoredInState {
                durability_uncertain,
            } => {
                if durability_uncertain {
                    self.ai_notice(format!(
                        "provider {name} added (stored in state.toml — durability unconfirmed)"
                    ));
                } else {
                    self.ai_notice(format!(
                        "provider {name} added (stored in state.toml — ai.toml could not be appended to safely)"
                    ));
                }
            }
            AddDefinition::AlreadyCommitted => {
                // A previous attempt's commit
                // landed (its confirmation may have
                // been the only casualty): the entry
                // is in effect, written once. (The
                // outcome does not say which home
                // holds it, and the notice does not
                // guess.)
                self.ai_notice(format!("provider {name} added (already saved)"));
            }
        }
        // The activation half, reported as it came:
        // a Pending activation is retried through
        // the selection-retry path (its intent is
        // exactly "make this the selection"); a
        // Failed one is announced — the provider
        // WAS added, and the session still shows
        // it active (below), but the recorded pick
        // is not its name.
        match outcome.selection {
            gev_ai::manage::SelectionHalf::Pending => {
                self.ai.pending_select = Some(PendingSelect {
                    name: name.clone(),
                    attempts: 0,
                });
                self.ai_notice(format!(
                    "making {name} the active provider is still unconfirmed; it will be retried"
                ));
            }
            gev_ai::manage::SelectionHalf::Failed(reason) => {
                self.ai_notice(format!(
                    "provider {name} was added, but it could not be made the active provider: {reason}"
                ));
            }
            _ => {}
        }
        // Land the session on the new provider, as
        // the form always has: reload what the
        // operation wrote, re-resolve, then take
        // the new provider as the session's active
        // one and open the dropdown on it with its
        // models loading.
        self.ai_reload_state();
        self.ai_reresolve();
        if let Some(idx) = self.ai.providers.iter().position(|p| p.name == name) {
            self.ai.active_provider = idx;
        }
        self.state_ai.provider = Some(name.clone());
        if self
            .ai
            .selection_block
            .as_ref()
            .is_some_and(|b| b.provider_name == name)
        {
            self.ai.selection_block = None;
        }
        self.ai_apply_provider();
        // The same-page key store (follow-up 5):
        // a Stored add whose page carried a typed
        // key stores it NOW, through the shared
        // store-with-consent helper — the separate
        // credential form never opens in a setup
        // flow. A consent refusal reopens THIS
        // form with the prompt armed (the provider
        // is already created; a later confirm
        // retries only the store). An empty key
        // row skips the store entirely: the
        // provider is created unauthenticated and
        // the provider-driven re-prompt remains
        // the fallback when it is next selected.
        if auth == ai::AuthMethod::Stored && !form.api_key.is_empty() {
            let mut form = form;
            form.created_credential = Some(provider.credential.clone());
            self.ai_form_store_key(form, false);
            return;
        }
        // The setup flow lands in the MODEL
        // dropdown (follow-up 4): discovery runs
        // for the new provider and picking the
        // model is the next step.
        self.ai_open_dropdown(DropMode::Models);
        if let Some(cfg) = self.ai.session.config().cloned() {
            if cfg.wants_key() && self.ai_key_for(&cfg).is_none() {
                self.ai_notice(format!(
                    "{}: key not set — {}",
                    cfg.provider_name,
                    key_setup_hint(&cfg)
                ));
            }
        }
    }

    /// Confirm the form as an EDIT (A6g step 4):
    /// the changed fields only become a
    /// `ProviderEdit` (an unchanged field is not
    /// the edit's business — `apply_edit`'s
    /// meaning-preserving rule for `auth` included:
    /// the form never sends one), addressed at the
    /// provider the form was opened with. A rename
    /// rides the same edit; manage migrates the
    /// selection with it.
    fn ai_form_confirm_edit(&mut self, form: ProviderForm, original: &str) {
        let Some(current) = self
            .ai
            .providers
            .iter()
            .find(|p| p.name == original)
            .cloned()
        else {
            self.ai_form_fail(
                form,
                format!("provider {original} is no longer in the list"),
            );
            return;
        };
        let name = form.name.trim().to_string();
        let base_url = form.base_url.trim().trim_end_matches('/').to_string();
        let api_key_env = form.api_key_env.trim().to_string();
        let mut edit = gev_ai::manage::ProviderEdit::default();
        // A preset provider's name and endpoint are
        // the preset's (follow-up 4): the minimal
        // edit never sends them (nor a model — the
        // model lives in the model dropdown now).
        // The one exception is a URL-editable
        // preset's endpoint (Ollama): it is the
        // user's own address, so a change to it
        // rides the edit like any custom field.
        if !form.preset_provider && name != current.name {
            edit.new_name = Some(name.clone());
        }
        if (!form.preset_provider || form.preset_url_editable) && base_url != current.base_url {
            edit.base_url = Some(base_url);
        }
        // The method change (A6g completion): an
        // explicit form choice, never a derivation
        // and never silent. To Stored mints an
        // internal credential id when the definition
        // carries none (an existing reference — a
        // hand-written one included — is kept); away
        // from Stored clears the reference and
        // deletes NOTHING from the store (the old
        // credential is reported by the usual fate
        // paths if it ends up orphaned). The env
        // NAME rides along whenever the form's
        // method is Env and it changed.
        let became_stored = form.auth == ai::AuthMethod::Stored && current.auth != form.auth;
        if form.auth != current.auth {
            edit.auth = Some(form.auth.as_str().to_string());
            match form.auth {
                ai::AuthMethod::Stored => {
                    if current.credential.is_empty() {
                        let Some((ai_path, state_path)) = self.manage_paths() else {
                            self.ai_form_fail(
                                form,
                                "provider management is unavailable (no state location)"
                                    .to_string(),
                            );
                            return;
                        };
                        edit.credential = Some(gev_ai::manage::generate_credential_id(
                            &ai_path,
                            &state_path,
                            &name,
                        ));
                    }
                }
                ai::AuthMethod::Env => {
                    edit.credential = Some(String::new());
                    if api_key_env != current.api_key_env {
                        edit.api_key_env = Some(api_key_env);
                    }
                }
                ai::AuthMethod::None => {
                    edit.credential = Some(String::new());
                }
            }
        } else if form.auth == ai::AuthMethod::Env && api_key_env != current.api_key_env {
            edit.api_key_env = Some(api_key_env);
        }
        if edit == gev_ai::manage::ProviderEdit::default() {
            self.ai_notice(format!("{original}: nothing changed"));
            return;
        }
        let Some((ai_path, state_path)) = self.manage_paths() else {
            self.ai_form_fail(
                form,
                "provider management is unavailable (no state location)".to_string(),
            );
            return;
        };
        let store = self.ai.session.credential_store();
        let outcome = gev_ai::manage::edit_provider(
            &ai_path,
            &state_path,
            original,
            None,
            &edit,
            store.map(|s| s.as_ref()),
        );
        if let Some(backup) = &outcome.state_backup {
            self.ai_notice(format!(
                "the state file was malformed and was backed up to {}",
                backup.display()
            ));
        }
        use gev_ai::manage::{EditDefinition, Home};
        match outcome.definition {
            EditDefinition::Rejected(failure) => {
                self.ai_form_fail(form, Self::validation_wording(&failure, &name));
                return;
            }
            EditDefinition::Failed(failure) => {
                self.ai_form_fail(form, format!("provider could not be saved: {failure}"));
                return;
            }
            EditDefinition::NotFound => {
                self.ai_form_fail(
                    form,
                    format!("provider {original} no longer exists in either config"),
                );
                return;
            }
            EditDefinition::Unmanaged { reason, .. } => {
                self.ai_form_fail(
                    form,
                    format!(
                        "this entry can't be edited here: {reason} — edit ai.toml by hand"
                    ),
                );
                return;
            }
            EditDefinition::Edited {
                home,
                durability_uncertain,
            } => {
                let where_ = match home {
                    Home::AiToml => "ai.toml",
                    Home::State => "state.toml",
                };
                if durability_uncertain {
                    self.ai_notice(format!(
                        "provider {name} saved (in {where_} — durability unconfirmed)"
                    ));
                } else {
                    self.ai_notice(format!("provider {name} saved (in {where_})"));
                }
            }
            EditDefinition::AlreadyApplied { home } => {
                let where_ = match home {
                    Home::AiToml => "ai.toml",
                    Home::State => "state.toml",
                };
                self.ai_notice(format!(
                    "provider {name} already matches (saved in {where_})"
                ));
            }
        }
        // The facts a truthful report owes, in the
        // panel's voice.
        if outcome.facts.origin_rebind_required {
            self.ai_notice(format!(
                "{name}'s endpoint changed — its stored credential stays bound to the old endpoint and will be refused until the key is stored again (Ctrl+P, Enter to open it, then the edit form's Replace-key row)"
            ));
        }
        if outcome.facts.shadowed {
            self.ai_notice(format!(
                "note: another definition named {name} stands in the other config and still takes effect"
            ));
        }
        if outcome.facts.credential_resolves == Some(false) {
            self.ai_notice(format!(
                "{name}'s credential reference does not resolve to a stored credential"
            ));
        }
        match outcome.selection {
            gev_ai::manage::SelectionHalf::Pending => {
                self.ai_notice(format!(
                    "the selection migration for the rename is still unconfirmed — it completes on a later operation"
                ));
            }
            gev_ai::manage::SelectionHalf::Failed(reason) => {
                self.ai_notice(format!(
                    "the selection migration for the rename failed: {reason}"
                ));
            }
            _ => {}
        }
        self.ai_reload_state();
        self.ai_reresolve();
        // Landing after an edit (A6g completion):
        // a conversion to Stored with no credential
        // yet opens the masked key entry at once;
        // an edit of the ACTIVE provider re-runs
        // the selection check (its credential may
        // have become absent — e.g. a re-pointed
        // endpoint is NOT that case: it reports as
        // an origin mismatch and never prompts).
        if let Some(idx) = self.ai.providers.iter().position(|p| p.name == name) {
            if became_stored || idx == self.ai.active_provider {
                self.ai_maybe_prompt_credential(idx);
            }
        }
    }

    /// Open the provider form in edit mode for a
    /// provider (A6g step 4), prefilled with its
    /// current definition. Follow-up 4: a provider
    /// that matches a preset gets the MINIMAL view
    /// (key rows + Auth only — its name and
    /// endpoint are the preset's and are not
    /// editable here, and there is no Model row);
    /// a custom provider's edit shows Name + Base
    /// URL + Auth + the key rows. Focus starts on
    /// the first row of whichever view opens.
    fn ai_open_edit_form(&mut self, idx: usize) {
        let Some(provider) = self.ai.providers.get(idx).cloned() else {
            return;
        };
        self.ai.dropdown = None;
        let preset_provider = provider_matches_preset(&provider);
        let cursor = provider.name.chars().count();
        let form = ProviderForm {
            name: provider.name.clone(),
            base_url: provider.base_url.clone(),
            auth: provider.auth,
            api_key_env: provider.api_key_env.clone(),
            api_key: String::new(),
            consent_prompt: false,
            created_credential: None,
            preset_provider,
            preset_url_editable: preset_url_editable(&provider),
            field: 0,
            cursor,
            error: None,
            mode: FormMode::Edit {
                original: provider.name.clone(),
            },
            key_delete_armed: false,
        };
        self.ai.form = Some(form);
    }

    /// The provider an operation key in the
    /// dropdown acts on: the selected row's
    /// provider, or — when a model row of the
    /// active provider is selected — the active
    /// provider (its models are what the row
    /// belongs to). The add row has no provider.
    fn dropdown_target_provider(&self) -> Option<usize> {
        let items = self.dropdown_items();
        let selected = self.ai.dropdown.as_ref().map(|d| d.selected)?;
        match items.get(selected).copied() {
            Some(DropItem::Provider(i)) => Some(i),
            Some(DropItem::Model(_))
            | Some(DropItem::CurrentModel)
            | Some(DropItem::ReplaceKey) => Some(self.ai.active_provider),
            _ => None,
        }
    }

    /// The explicit credential-form open (A6g
    /// step 3, reshaped by the A6g completion and
    /// its follow-up): on a `stored` provider it
    /// opens the credential form. On an Env or None
    /// provider it is the CONVERSION path: the
    /// provider's edit form opens with Auth
    /// preselected to Stored (an explicit user
    /// choice, never a silent migration); confirming
    /// the edit lands the method change through the
    /// management layer and chains to the key entry.
    /// No key is bound to this any more (the Ctrl+K
    /// shortcut was removed as redundant — the
    /// provider-driven prompt and the edit form's
    /// key rows cover every ordinary workflow); it
    /// is retained as the programmatic explicit
    /// open/conversion entry.
    #[allow(dead_code)]
    fn ai_open_credential_form(&mut self, idx: usize) {
        let Some(provider) = self.ai.providers.get(idx).cloned() else {
            return;
        };
        if provider.auth != ai::AuthMethod::Stored {
            let name = provider.name.clone();
            self.ai_open_edit_form(idx);
            if let Some(f) = &mut self.ai.form {
                f.auth = ai::AuthMethod::Stored;
                // Land the focus on the Auth row so
                // the preselection is what the user
                // sees first.
                let fields = f.visible_fields();
                if let Some(pos) = fields.iter().position(|x| *x == FormField::Auth) {
                    f.field = pos;
                }
                f.cursor = 0;
            }
            self.ai_notice(format!(
                "{name}: converting to stored authentication — confirm the edit, then enter the key"
            ));
            return;
        }
        if provider.credential.is_empty() {
            self.ai_notice(format!(
                "{} uses stored authentication but names no credential — its definition is invalid",
                provider.name
            ));
            return;
        }
        self.ai_open_credential_form_inner(idx, false);
    }

    /// Open the masked credential form for a stored
    /// provider (shared by the explicit open above,
    /// the edit form's key rows, and the
    /// provider-driven prompt).
    /// `setup_flow` marks the provider-driven opens:
    /// a successful store then runs model discovery
    /// and reopens the switcher on the models.
    fn ai_open_credential_form_inner(&mut self, idx: usize, setup_flow: bool) {
        let Some(provider) = self.ai.providers.get(idx).cloned() else {
            return;
        };
        self.ai.dropdown = None;
        self.ai.credential_form = Some(CredentialForm {
            provider: provider.name.clone(),
            credential: provider.credential.clone(),
            key: String::new(),
            cursor: 0,
            consent_prompt: false,
            error: None,
            setup_flow,
        });
    }

    /// The provider-driven credential check (A6g
    /// completion, the core of the approved
    /// changes): run when a provider is SELECTED —
    /// a dropdown switch, an add/edit landing, or
    /// the panel opening on it. A Stored provider
    /// whose credential is genuinely ABSENT opens
    /// the masked key entry automatically — absence
    /// includes the not-yet-set-up state (no backend
    /// chosen yet under `auto`: nothing has ever
    /// been stored). Every
    /// other failure class is reported as itself
    /// and NEVER prompts for a key: the store being
    /// unavailable/denied/cancelled/damaged, an
    /// origin mismatch (the credential exists and
    /// is withheld — nothing is transmitted), and
    /// an insecure destination. An Env provider
    /// whose variable is missing is OFFERED
    /// conversion to Stored (via its edit form —
    /// an explicit choice, never silent). A None
    /// provider never prompts.
    /// Returns true when the credential form opened.
    fn ai_maybe_prompt_credential(&mut self, idx: usize) -> bool {
        if self.ai.form.is_some() || self.ai.credential_form.is_some() {
            return false;
        }
        let Some(provider) = self.ai.providers.get(idx).cloned() else {
            return false;
        };
        let store = self.ai.session.credential_store().map(|s| s.as_ref());
        match provider.auth {
            ai::AuthMethod::Stored => {
                if provider.credential.is_empty() {
                    return false;
                }
                use ai::KeyResolution;
                let resolution = ai::resolve_provider_key_live(&provider, store);
                // No backend chosen yet (auto, no
                // pointer — a clean configuration)
                // resolves as StoreUnavailable, but
                // nothing has ever been stored there:
                // that is absence, and it prompts
                // (A6g completion follow-up 2). A
                // policy that cannot be read keeps
                // the store-unavailable report below.
                let resolution = if resolution == KeyResolution::StoreUnavailable
                    && self.ai_no_backend_chosen()
                {
                    KeyResolution::CredentialAbsent
                } else {
                    resolution
                };
                match resolution {
                    KeyResolution::Key(_) | KeyResolution::NoKey => false,
                    KeyResolution::CredentialAbsent => {
                        self.ai_open_credential_form_inner(idx, true);
                        true
                    }
                    KeyResolution::StoreUnavailable => {
                        self.ai_notice(format!(
                            "{}: the credential store isn't available, so its stored key can't be read — check the [gevcard] storage policy in ai.toml; no key was requested",
                            provider.name
                        ));
                        false
                    }
                    KeyResolution::StoreDenied => {
                        self.ai_notice(format!(
                            "{}: the credential store refused access to its stored key — no key was requested",
                            provider.name
                        ));
                        false
                    }
                    KeyResolution::StoreCancelled => {
                        self.ai_notice(format!(
                            "{}: credential store access was cancelled — no key was requested",
                            provider.name
                        ));
                        false
                    }
                    KeyResolution::StoreIntegrity => {
                        self.ai_notice(format!(
                            "{}: the stored credential's data is damaged or untrustworthy, so nothing was sent — no key was requested",
                            provider.name
                        ));
                        false
                    }
                    KeyResolution::OriginMismatch => {
                        self.ai_notice(format!(
                            "{} now points at {}, but its stored credential was bound to a different endpoint — it will not be sent there, and no key was requested; store the key again from the provider's edit form to bind it to this endpoint",
                            provider.name, provider.base_url
                        ));
                        false
                    }
                    KeyResolution::InsecureDestination => {
                        self.ai_notice(format!(
                            "{} uses plain HTTP ({}), and a stored credential is only ever sent over HTTPS (loopback HTTP is fine) — no key was requested",
                            provider.name, provider.base_url
                        ));
                        false
                    }
                    KeyResolution::Missing => false,
                }
            }
            ai::AuthMethod::Env => {
                if ai::resolve_provider_key_live(&provider, store) == ai::KeyResolution::Missing {
                    self.ai_notice(format!(
                        "{}: {} is not set — set it in your shell, or switch this provider to a stored key instead: select it, open it with Enter, cycle Auth to stored, and save (an explicit conversion; the masked key prompt follows saving, and nothing changes until you confirm the edit)",
                        provider.name, provider.api_key_env
                    ));
                }
                false
            }
            ai::AuthMethod::None => false,
        }
    }

    /// After a credential stores successfully
    /// (A6g completion): model discovery runs
    /// automatically for that provider — the
    /// `/models` fetch only, never a chat request
    /// and never the billable connection test. A
    /// stale cached list is dropped first, so the
    /// discovery uses the just-stored key. In
    /// setup flow the switcher reopens on the
    /// provider, its models loading, so the next
    /// step is picking one; if discovery fails the
    /// switcher's current-model row and the form's
    /// Model field remain the manual path — the
    /// flow never dead-ends on discovery.
    fn ai_after_credential_stored(&mut self, provider_name: &str, setup_flow: bool) {
        // The store may have chosen the backend
        // just now (the first store under `auto`
        // persists the pointer): install that store
        // in this session, so the discovery below —
        // and later sends — resolve through it
        // instead of reporting it unavailable until
        // the panel is reopened (A6g completion
        // follow-up 2). A store already installed
        // makes this a no-op.
        self.ai_store_ensure();
        self.ai
            .models_cache
            .retain(|(n, _)| n != provider_name);
        if self.ai.models_for.as_deref() == Some(provider_name) {
            self.ai.models_for = None;
            self.ai.models_rx = None;
        }
        let Some(idx) = self.ai.providers.iter().position(|p| p.name == provider_name) else {
            return;
        };
        if idx != self.ai.active_provider {
            return;
        }
        self.ai_fetch_models();
        if setup_flow {
            // Setup continues in the MODEL dropdown
            // (follow-up 4): the provider is set up,
            // its models are loading, and picking
            // one is the next step.
            self.ai_open_dropdown(DropMode::Models);
        }
    }

    /// Keys while the stored-credential form is
    /// open: it owns them all. While the consent
    /// prompt is armed it owns them differently:
    /// `y` approves plaintext storage and retries
    /// the save; any other key stands down (the
    /// save does not happen).
    fn handle_credential_form_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if self
            .ai
            .credential_form
            .as_ref()
            .is_some_and(|f| f.consent_prompt)
        {
            match key.code {
                KeyCode::Char('y') => self.ai_credential_save(true),
                _ => {
                    if let Some(f) = &mut self.ai.credential_form {
                        f.consent_prompt = false;
                        f.error = Some(
                            "plaintext storage was not approved — the key was not stored"
                                .to_string(),
                        );
                    }
                }
            }
            return false;
        }
        match key.code {
            KeyCode::Esc => {
                // Cancelling the provider-driven
                // prompt (A6g completion): the
                // provider stays configured and
                // selected, unauthenticated — and
                // selecting it again reopens this
                // prompt. (An explicit key-management
                // open cancels silently, as before:
                // a key may well already be stored.)
                if let Some(form) = self.ai.credential_form.take() {
                    if form.setup_flow {
                        self.ai_notice(format!(
                            "{}: no key stored — it stays configured but unauthenticated; select it again to enter a key",
                            form.provider
                        ));
                    }
                }
            }
            KeyCode::Enter => self.ai_credential_save(false),
            KeyCode::Char('d' | 'D') if ctrl => self.ai_credential_delete(),
            KeyCode::Backspace => {
                if let Some(f) = &mut self.ai.credential_form {
                    f.error = None;
                    if f.cursor > 0 {
                        let pos = f.cursor - 1;
                        let mut chars: Vec<char> = f.key.chars().collect();
                        chars.remove(pos);
                        f.key = chars.into_iter().collect();
                        f.cursor = pos;
                    }
                }
            }
            KeyCode::Delete => {
                if let Some(f) = &mut self.ai.credential_form {
                    f.error = None;
                    let pos = f.cursor;
                    let mut chars: Vec<char> = f.key.chars().collect();
                    if pos < chars.len() {
                        chars.remove(pos);
                        f.key = chars.into_iter().collect();
                    }
                }
            }
            KeyCode::Left => {
                if let Some(f) = &mut self.ai.credential_form {
                    f.cursor = f.cursor.saturating_sub(1);
                }
            }
            KeyCode::Right => {
                if let Some(f) = &mut self.ai.credential_form {
                    let n = f.key.chars().count();
                    f.cursor = (f.cursor + 1).min(n);
                }
            }
            KeyCode::Home => {
                if let Some(f) = &mut self.ai.credential_form {
                    f.cursor = 0;
                }
            }
            KeyCode::End => {
                if let Some(f) = &mut self.ai.credential_form {
                    f.cursor = f.key.chars().count();
                }
            }
            KeyCode::Char(c) if !ctrl => {
                if let Some(f) = &mut self.ai.credential_form {
                    f.error = None;
                    let pos = f.cursor;
                    let byte = f
                        .key
                        .char_indices()
                        .nth(pos)
                        .map(|(b, _)| b)
                        .unwrap_or(f.key.len());
                    f.key.insert(byte, c);
                    f.cursor = pos + 1;
                }
            }
            _ => {}
        }
        false
    }

    /// Store a key through the management layer's
    /// setup wrapper — THE store-with-consent step
    /// (A6g step 3, factored by follow-up 5 so the
    /// credential form and the provider form's
    /// same-page key row share exactly one
    /// implementation): envelope construction
    /// under the endpoint-origin binding, consent
    /// threading (`approved` is true only from a
    /// consent prompt's own 'y'), and the
    /// outcome-to-notice mapping for the landed
    /// cases (complete and partial alike). The
    /// caller owns what happens next for each
    /// class: discovery after a store, arming its
    /// consent prompt, or presenting the failure.
    fn ai_store_key(
        &mut self,
        provider_name: &str,
        base_url: &str,
        credential: &str,
        key: &str,
        approved: bool,
    ) -> StoreAttempt {
        if key.chars().any(|c| c.is_control()) {
            return StoreAttempt::Failed(
                "the key contains characters a credential cannot hold".to_string(),
            );
        }
        // The envelope binds the key to the
        // provider's CURRENT endpoint origin (the
        // E4 origin binding): a key stored for one
        // endpoint never resolves for another.
        let Some(origin) = ai::endpoint_origin(base_url) else {
            return StoreAttempt::Failed(format!(
                "{provider_name}'s endpoint has no usable origin — the key cannot be bound to it"
            ));
        };
        let envelope = match ai::CredentialEnvelope::new(origin.canonical(), key.to_string()) {
            Ok(envelope) => envelope,
            Err(e) => return StoreAttempt::Failed(format!("the key cannot be stored: {e}")),
        };
        let Some((ai_path, _)) = self.manage_paths() else {
            return StoreAttempt::Failed(
                "no config location is available — the credential cannot be saved".to_string(),
            );
        };
        let consent = if approved {
            gev_ai::gevcard::PlaintextConsent::Approved
        } else {
            gev_ai::gevcard::PlaintextConsent::Withheld
        };
        use gev_ai::gevcard::{SetupOutcome, SetupRefusal};
        match gev_ai::manage::setup_credential(&ai_path, consent, credential, &envelope) {
            Ok(SetupOutcome::Complete { report, .. }) => {
                let backend = match report.backend {
                    gev_ai::gevcard::StorageBackend::Keyring => "the keyring",
                    gev_ai::gevcard::StorageBackend::File => {
                        "the plaintext file backend (gevcard.toml)"
                    }
                };
                let how = match report.credential {
                    gev_ai::gevcard::CredentialHalf::AlreadyStored => {
                        "was already stored"
                    }
                    gev_ai::gevcard::CredentialHalf::Stored(
                        ai::StoreWriteOutcome::CommittedUnconfirmed,
                    ) => "stored — durability unconfirmed",
                    gev_ai::gevcard::CredentialHalf::Stored(
                        ai::StoreWriteOutcome::Committed,
                    ) => "stored",
                };
                self.ai_notice(format!(
                    "credential {credential} for {provider_name} {how} in {backend}"
                ));
                StoreAttempt::Stored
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
                self.ai_notice(format!(
                    "credential {credential} for {provider_name} was stored in {backend}, but the storage pointer could not be saved: {pointer_failure} — the credential may not be found until the [gevcard] policy in ai.toml is repaired"
                ));
                StoreAttempt::Stored
            }
            Ok(SetupOutcome::Refused(SetupRefusal::PlaintextNotApproved)) => {
                // The one refusal that is a question,
                // not an answer: the caller arms its
                // explicit consent prompt.
                StoreAttempt::ConsentNeeded
            }
            Ok(SetupOutcome::Refused(refusal)) => {
                StoreAttempt::Failed(format!("the credential was not stored: {refusal}"))
            }
            Err(failure) => {
                StoreAttempt::Failed(format!("the credential could not be saved: {failure}"))
            }
        }
    }

    /// The provider form's same-page key store
    /// (follow-up 5): the form's confirm created
    /// the provider (its reference is in
    /// `created_credential`), and this step stores
    /// the key typed on the page, through the
    /// shared helper. A landed store closes the
    /// flow into discovery + the model dropdown
    /// (the setup landing); a consent refusal
    /// reopens the form with its prompt armed; a
    /// failure reopens it with the error — a later
    /// confirm retries only this store.
    fn ai_form_store_key(&mut self, form: ProviderForm, approved: bool) {
        let credential = form.created_credential.clone().unwrap_or_default();
        let name = form.name.trim().to_string();
        match self.ai_store_key(
            &name,
            form.base_url.trim().trim_end_matches('/'),
            &credential,
            &form.api_key,
            approved,
        ) {
            StoreAttempt::Stored => {
                self.ai_after_credential_stored(&name, true);
            }
            StoreAttempt::ConsentNeeded => {
                let mut form = form;
                form.consent_prompt = true;
                form.error = None;
                self.ai.form = Some(form);
            }
            StoreAttempt::Failed(msg) => {
                let mut form = form;
                form.consent_prompt = false;
                form.error = Some(msg);
                self.ai.form = Some(form);
            }
        }
    }

    /// Save the credential form's key (A6g step 3):
    /// the store itself is the shared helper's
    /// (`ai_store_key`); this surface owns its
    /// empty-key rule, the provider lookup (the
    /// envelope binds to the listed provider's
    /// current endpoint), and its outcome shapes —
    /// a refusal for want of approval arms the
    /// form's consent prompt; a partial landing is
    /// announced as the partial success it is (in
    /// the helper's notices).
    fn ai_credential_save(&mut self, approved: bool) {
        let Some(form) = self.ai.credential_form.take() else {
            return;
        };
        let fail = |form: CredentialForm, msg: String, m: &mut Model| {
            m.ai.credential_form = Some(CredentialForm {
                error: Some(msg),
                ..form
            });
        };
        if form.key.is_empty() {
            fail(form, "enter the key first".to_string(), self);
            return;
        }
        let Some(provider) = self
            .ai
            .providers
            .iter()
            .find(|p| p.name == form.provider)
            .cloned()
        else {
            let msg = format!("provider {} is no longer in the list", form.provider);
            fail(form, msg, self);
            return;
        };
        match self.ai_store_key(
            &form.provider,
            &provider.base_url,
            &form.credential,
            &form.key,
            approved,
        ) {
            StoreAttempt::Stored => {
                // Discovery follows storage
                // automatically (A6g completion).
                self.ai_after_credential_stored(&form.provider, form.setup_flow);
            }
            StoreAttempt::ConsentNeeded => {
                self.ai.credential_form = Some(CredentialForm {
                    consent_prompt: true,
                    error: None,
                    ..form
                });
            }
            StoreAttempt::Failed(msg) => fail(form, msg, self),
        }
    }

    /// Delete a stored credential through the
    /// management layer's deletion wrapper (A6g
    /// step 3), shared by the credential form's
    /// Ctrl+D and the edit form's Delete-key row
    /// (A6g completion — one implementation, two
    /// surfaces). `Ok` carries the notice for a
    /// landed deletion (the store's own outcome
    /// classes reported as they came); `Err`
    /// carries the refusal wording (a
    /// still-referenced refusal names the providers
    /// that keep the credential alive).
    fn ai_delete_credential(
        &mut self,
        provider_name: &str,
        credential: &str,
    ) -> Result<String, String> {
        let Some((ai_path, state_path)) = self.manage_paths() else {
            return Err(
                "no config location is available — the credential cannot be deleted"
                    .to_string(),
            );
        };
        use gev_ai::manage::CredentialDeleteOutcome;
        match gev_ai::manage::delete_stored_credential(
            &ai_path,
            &state_path,
            credential,
            provider_name,
        ) {
            Ok(CredentialDeleteOutcome::Deleted(ai::StoreDeleteOutcome::Deleted)) => Ok(format!(
                "the stored credential {credential} was deleted — {provider_name} now has no key in the store"
            )),
            Ok(CredentialDeleteOutcome::Deleted(ai::StoreDeleteOutcome::AlreadyAbsent)) => {
                Ok(format!(
                    "the stored credential {credential} was already absent — nothing to delete"
                ))
            }
            Ok(CredentialDeleteOutcome::Deleted(
                ai::StoreDeleteOutcome::DeletedUnconfirmed,
            )) => Ok(format!(
                "the stored credential {credential} was deleted — the deletion could not be confirmed"
            )),
            Ok(CredentialDeleteOutcome::StillReferenced { by }) => Err(format!(
                "the credential is still referenced by {} — it was not deleted",
                by.join(", ")
            )),
            Ok(CredentialDeleteOutcome::NoStoreInstalled) => Err(
                "no credential store is in force under the current [gevcard] policy — nothing to delete"
                    .to_string(),
            ),
            Ok(CredentialDeleteOutcome::StoreFailed(msg)) => {
                Err(format!("the credential could not be deleted: {msg}"))
            }
            Err(failure) => Err(format!("the credential could not be deleted: {failure}")),
        }
    }

    /// Delete the credential the form acts on
    /// (A6g step 3): the shared helper's outcome,
    /// mapped to this form's shapes — a landed
    /// deletion closes the form with its notice; a
    /// refusal reopens it with the error.
    fn ai_credential_delete(&mut self) {
        let Some(form) = self.ai.credential_form.take() else {
            return;
        };
        match self.ai_delete_credential(&form.provider.clone(), &form.credential.clone()) {
            Ok(notice) => self.ai_notice(notice),
            Err(msg) => {
                self.ai.credential_form = Some(CredentialForm {
                    error: Some(msg),
                    ..form
                });
            }
        }
    }

    /// Remove a provider through the management
    /// layer (A6g step 4). The first Delete press
    /// arms (and says what will happen); the
    /// second, on the same provider, runs
    /// `manage::remove_provider` and reports the
    /// outcome as it came — the definition's fate,
    /// the selection half, a block the removal
    /// set, and the credential's fate are separate
    /// facts and are announced separately.
    fn ai_remove_provider(&mut self, idx: usize) {
        let Some(provider) = self.ai.providers.get(idx).cloned() else {
            return;
        };
        if self.ai.remove_arm.as_deref() != Some(provider.name.as_str()) {
            self.ai.remove_arm = Some(provider.name.clone());
            self.ai_notice(format!(
                "press Delete again to remove {} — its definition is deleted from its config; this cannot be undone from here",
                provider.name
            ));
            return;
        }
        self.ai.remove_arm = None;
        self.ai.dropdown = None;
        let name = provider.name.clone();
        let Some((ai_path, state_path)) = self.manage_paths() else {
            self.ai_notice(
                "provider management is unavailable (no state location)".to_string(),
            );
            return;
        };
        let outcome = gev_ai::manage::remove_provider(&ai_path, &state_path, &name, None);
        if let Some(backup) = &outcome.state_backup {
            self.ai_notice(format!(
                "the state file was malformed and was backed up to {}",
                backup.display()
            ));
        }
        use gev_ai::manage::{CredentialFate, Home, RemoveDefinition};
        match outcome.definition {
            RemoveDefinition::Removed {
                home,
                durability_uncertain,
            } => {
                let where_ = match home {
                    Home::AiToml => "ai.toml",
                    Home::State => "state.toml",
                };
                if durability_uncertain {
                    self.ai_notice(format!(
                        "provider {name} removed (from {where_} — durability unconfirmed)"
                    ));
                } else {
                    self.ai_notice(format!("provider {name} removed (from {where_})"));
                }
            }
            RemoveDefinition::AlreadyApplied => {
                self.ai_notice(format!("provider {name} is already removed"));
            }
            RemoveDefinition::Unmanaged { reason, .. } => {
                self.ai_notice(format!(
                    "{name} can't be removed here: {reason} — edit ai.toml by hand"
                ));
                return;
            }
            RemoveDefinition::NotFound { .. } => {
                self.ai_notice(format!(
                    "provider {name} is not in either config — nothing to remove"
                ));
                return;
            }
            RemoveDefinition::Failed(failure) => {
                self.ai_notice(format!("provider {name} could not be removed: {failure}"));
                return;
            }
        }
        match outcome.selection {
            gev_ai::manage::SelectionHalf::Pending => {
                self.ai_notice(format!(
                    "{name}'s selection cleanup is still unconfirmed — removing it again completes it"
                ));
            }
            gev_ai::manage::SelectionHalf::Failed(reason) => {
                self.ai_notice(format!(
                    "{name}'s selection cleanup failed: {reason}"
                ));
            }
            _ => {}
        }
        if outcome.selection_blocked {
            self.ai_notice(format!(
                "{name} was the selected provider — sends stay blocked until you explicitly select a provider (Ctrl+P)"
            ));
        }
        match outcome.aftermath {
            Some(gev_ai::manage::EffectiveAftermath::Promoted {
                name: promoted,
                base_url,
                ..
            }) => {
                self.ai_notice(format!(
                    "the name {promoted} now stands for a different definition (endpoint {base_url})"
                ));
            }
            Some(gev_ai::manage::EffectiveAftermath::DefaultRestored) => {
                self.ai_notice(
                    "no providers remain — the built-in default provider stands in"
                        .to_string(),
                );
            }
            _ => {}
        }
        match outcome.credential {
            CredentialFate::StillReferenced { by } => {
                self.ai_notice(format!(
                    "{name}'s credential is still referenced by {} and was kept in the store",
                    by.join(", ")
                ));
            }
            CredentialFate::Orphaned => {
                self.ai_notice(format!(
                    "{name}'s stored credential is now orphaned — it stays in the credential store, referenced by no provider"
                ));
            }
            CredentialFate::NotApplicable => {}
        }
        self.ai_reload_state();
        self.ai_reresolve();
        // If the removal left the session blocked
        // (the removed name was the selection), say
        // so in the block's own terms, as the open
        // does.
        if let Some(cfg) = self.ai.session.config().cloned() {
            if let Some(block) = &cfg.selection_block {
                self.ai_notice(format!(
                    "the selected provider \"{}\" can't be used — sending is blocked until its definition is repaired or you select another provider (Ctrl+P)",
                    block.provider_name
                ));
            }
        }
    }

    /// Test a provider's connection through the
    /// engine's `test_connection` (A6g step 4).
    /// The first Ctrl+T press discloses the
    /// possibly-billable chat step and arms; the
    /// second, on the same provider, runs the
    /// test on a thread (it performs real HTTP)
    /// and the report lands through the poll path
    /// — the two steps reported separately, as
    /// the operation reports them.
    fn ai_test_connection(&mut self, idx: usize) {
        let Some(provider) = self.ai.providers.get(idx).cloned() else {
            return;
        };
        if self.ai.test_arm.as_deref() != Some(provider.name.as_str()) {
            self.ai.test_arm = Some(provider.name.clone());
            self.ai_notice(format!(
                "testing {} sends one minimal chat request, which can incur a provider charge — press Ctrl+T again to run it",
                provider.name
            ));
            return;
        }
        self.ai.test_arm = None;
        if self.ai.test_rx.is_some() {
            self.ai_notice("a connection test is already running".to_string());
            return;
        }
        let key = self.ai_provider_key_for(&provider);
        let (tx, rx) = std::sync::mpsc::channel();
        let name = provider.name.clone();
        let sent_name = name.clone();
        std::thread::spawn(move || {
            let report = ai::test_connection(&provider, key.as_deref());
            let _ = tx.send((sent_name, report));
        });
        self.ai.test_rx = Some(rx);
        self.ai_notice(format!("testing {name}'s connection…"));
    }

    /// Drain a finished connection test into
    /// notices (called on every event-loop
    /// iteration, alongside the model fetch).
    fn poll_ai_test(&mut self) {
        let Some(rx) = self.ai.test_rx.take() else {
            return;
        };
        match rx.try_recv() {
            Ok((name, report)) => {
                match report.models {
                    ai::ModelsStep::Ok { count } => {
                        self.ai_notice(format!(
                            "{name}: models endpoint OK ({count} models)"
                        ));
                    }
                    ai::ModelsStep::Unsupported => {
                        self.ai_notice(format!(
                            "{name}: the endpoint does not offer model discovery — chat may still work"
                        ));
                    }
                    ai::ModelsStep::Failed(e) => {
                        self.ai_notice(format!("{name}: model discovery failed — {e}"));
                    }
                }
                match report.chat {
                    ai::ChatStep::Ok => {
                        self.ai_notice(format!(
                            "{name}: chat request OK — the provider answers"
                        ));
                    }
                    ai::ChatStep::NotRunNoModel => {
                        self.ai_notice(format!(
                            "{name}: no model is chosen for it, so no chat request was sent"
                        ));
                    }
                    ai::ChatStep::Failed(e) => {
                        self.ai_notice(format!("{name}: chat request failed — {e}"));
                    }
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.ai.test_rx = Some(rx);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.ai_notice("the connection test ended unexpectedly".to_string());
            }
        }
    }

    /// Drain the in-flight request's events (called on
    /// every event-loop iteration and poll timeout).
    /// The drain itself — event consumption, stream
    /// accumulation, the finish logic, NEED fetches,
    /// the cap redispatch, history and logging — is
    /// the session's; the panel hands it the current
    /// document and applies the returned outcomes to
    /// the transcript, in order.
    pub fn poll_ai_events(&mut self) {
        self.poll_ai_models();
        self.poll_pending_select();
        self.poll_ai_test();
        // The host document for a possible NEED fetch,
        // built from the live fields by path — not via
        // `active_sections()`, whose whole-`self`
        // borrow would collide with the session's
        // mutable borrow for the call's duration. The
        // match mirrors `active_sections()` exactly.
        let doc = PanelDocument {
            lines: &self.lines,
            sections: match self.view {
                super::ViewKind::Structure => &self.outline.sections,
                super::ViewKind::Comments => match &self.comments {
                    Some(data) => &data.sections,
                    None => &self.outline.sections,
                },
            },
        };
        let outcomes = self.ai.session.poll(&doc);
        for outcome in outcomes {
            self.ai_apply_outcome(outcome);
        }
    }

    /// Apply one session outcome to the transcript.
    /// Pure entry effects, transcribed from the old
    /// per-event arms: the session has already made
    /// every decision (NEED, cap, history, logging) —
    /// nothing here parses a reply or chooses a fetch.
    fn ai_apply_outcome(&mut self, outcome: ai::Outcome) {
        // The shared disposition sink sees every
        // outcome first (PG1): the Final arm below
        // takes its proposal text from the sink's
        // committed answer.
        self.ai.answer_sink.apply(&outcome);
        match outcome {
            ai::Outcome::ReasoningDelta(s) => {
                let idx = match self.ai.thinking_entry {
                    Some(i) => i,
                    None => {
                        self.ai.entries.push(AiEntry::Thinking {
                            text: String::new(),
                            expanded: true,
                        });
                        let i = self.ai.entries.len() - 1;
                        self.ai.thinking_entry = Some(i);
                        i
                    }
                };
                if let Some(AiEntry::Thinking { text, .. }) = self.ai.entries.get_mut(idx) {
                    text.push_str(&s);
                }
            }
            ai::Outcome::AnswerDelta(s) => {
                let idx = match self.ai.answer_entry {
                    Some(i) => i,
                    None => {
                        self.ai.entries.push(AiEntry::Answer {
                            text: String::new(),
                            usage: None,
                            cancelled: false,
                        });
                        let i = self.ai.entries.len() - 1;
                        self.ai.answer_entry = Some(i);
                        i
                    }
                };
                if let Some(AiEntry::Answer { text, .. }) = self.ai.entries.get_mut(idx) {
                    text.push_str(&s);
                }
            }
            ai::Outcome::AnswerCompleted { usage, disposition } => {
                self.ai_collapse_thinking();
                self.ai.thinking_entry = None;
                let aidx = self.ai.answer_entry.take();
                match disposition {
                    // The reply was a fetch request, not
                    // an answer: drop its entry.
                    ai::AnswerDisposition::DiscardedNeed => {
                        if let Some(i) = aidx {
                            self.ai.entries.remove(i);
                        }
                    }
                    // A committed final answer: the one
                    // disposition an A8i proposal can be
                    // extracted from.
                    ai::AnswerDisposition::Final => {
                        if let Some(i) = aidx {
                            if let Some(AiEntry::Answer { usage: u, .. }) =
                                self.ai.entries.get_mut(i)
                            {
                                *u = usage;
                            }
                        }
                        self.ai_note_proposal();
                    }
                    _ => {
                        if let Some(i) = aidx {
                            if let Some(AiEntry::Answer { usage: u, .. }) =
                                self.ai.entries.get_mut(i)
                            {
                                *u = usage;
                            }
                        }
                    }
                }
            }
            ai::Outcome::Fetched { label, line_count } => {
                let notice = if line_count > 0 {
                    format!("fetching {} · +{} lines", label, line_count)
                } else {
                    format!("fetching {} · nothing found", label)
                };
                self.ai.entries.push(AiEntry::Notice(notice));
                self.ai.follow = true;
            }
            ai::Outcome::Notice(text) => {
                self.ai_collapse_thinking();
                self.ai.entries.push(AiEntry::Notice(text));
                self.ai.thinking_entry = None;
                self.ai.answer_entry = None;
            }
            ai::Outcome::Disconnected => {
                // Collapse and notice, and reset the
                // entry indices like every other
                // terminal arm (Notice, completion,
                // error, cancel). Leaving them set was
                // the stale-index defect: the next
                // send's deltas resolved the dead turn's
                // indices and appended to its entries
                // instead of starting fresh ones.
                self.ai_collapse_thinking();
                self.ai.entries.push(AiEntry::Notice(
                    "error — the request ended unexpectedly".to_string(),
                ));
                self.ai.thinking_entry = None;
                self.ai.answer_entry = None;
            }
            ai::Outcome::TurnEnded => {}
        }
    }

    /// A8i: a Final reply against a selection target
    /// becomes a draft when it extracts to exactly
    /// one complete fenced block (see
    /// `extract_proposal`). The proposal is assembled
    /// as panel state tied to the turn — the target
    /// snapshot, its containing section, the lines —
    /// and then, per Amendment 4 (auto-land), it
    /// LANDS immediately through `ai_apply_draft`
    /// when the panel input is empty: Jojo's live
    /// use showed the Enter-to-apply keypress read
    /// as the feature not working — he asked for a
    /// modification and expected it to happen. The
    /// safety boundary was never the keypress: a
    /// draft is an unsaved buffer, the disk changes
    /// only at Ctrl+S, Esc discards, Ctrl+Z
    /// reverses. The one guard: a NON-EMPTY input
    /// means the user is already typing a follow-up,
    /// and landing would yank them into the editor
    /// mid-thought — then the proposal stays pending
    /// behind the Enter-to-apply offer (announced
    /// once, here; the preview line carries it from
    /// then on), exactly as before auto-land. A
    /// reply with no block (or several) is just an
    /// answer (Amendment 2): nothing held, nothing
    /// landed. The two retained extraction failures
    /// — a block cut off mid-fence, an empty block —
    /// ARE named here (the A8i.1 offer fix): the
    /// user asked for an edit and the reply visibly
    /// tried to carry one, so silence would read
    /// as the request being ignored.
    fn ai_note_proposal(&mut self) {
        let Some(target) = &self.ai.target else {
            return;
        };
        if !target.selection {
            return;
        }
        // The proposal text is the sink's committed
        // answer (PG1): the same string the CLI would
        // print for this turn, accumulated from the
        // same deltas the transcript entry shows.
        let Some(text) = self.ai.answer_sink.committed().map(str::to_string) else {
            return;
        };
        let lines = match extract_proposal(&text) {
            ProposalExtraction::Lines(lines) => lines,
            ProposalExtraction::Silent => return,
            ProposalExtraction::CutOff => {
                self.ai_notice(
                    "no draft — the reply's code block was cut off before it closed; ask again"
                        .to_string(),
                );
                return;
            }
            ProposalExtraction::EmptyBlock => {
                self.ai_notice(
                    "no draft — the reply's code block was empty".to_string(),
                );
                return;
            }
        };
        let Some(container_path) = self.ai.target_path.clone() else {
            return;
        };
        self.ai.proposal = Some(AiProposal {
            target: target.clone(),
            container_path,
            lines,
        });
        self.ai.follow = true;
        if self.ai.input.trim().is_empty() {
            // Auto-land (Amendment 4): the draft
            // lands NOW, on the completion. The
            // landing speaks for itself — the
            // AI-draft status on success, its named
            // refusal notice here in the panel
            // otherwise — so no offer is announced.
            self.ai_apply_draft();
        } else {
            // The one guard: the user is already
            // typing a follow-up — landing would
            // yank them out of the panel mid-thought.
            // The proposal stays pending behind the
            // Enter-to-apply offer, exactly as
            // before auto-land.
            self.ai_notice(
                "draft ready — Enter to review it in the editor · Esc closes and discards the proposal"
                    .to_string(),
            );
        }
    }

    /// A8i: land the pending proposal as a draft edit
    /// session. Two callers: the turn's completion
    /// itself (auto-land, Amendment 4 — the ordinary
    /// path), and Enter on an empty input for a
    /// proposal held pending because the user was
    /// typing at completion. The panel closes and the
    /// editor opens the containing section's edit
    /// buffer — built through the same `make_edit_state`
    /// as a hand-opened session — with the proposal
    /// spliced over the selected lines by
    /// `EditState::replace_lines`. From there
    /// everything is the ordinary editor: review and
    /// edit freely, Ctrl+S keeps it (hash guard and
    /// all), Esc discards it (nothing was ever
    /// written), Ctrl+Z undoes it — the model proposed
    /// text; only the user's own save keystroke ever
    /// writes the file.
    ///
    /// The landing re-validates before it splices
    /// (the plan's §5.3, layer 2): the snapshot's
    /// block source is compared against the live
    /// lines for the same range. The panel is modal,
    /// so the lines cannot have moved interactively —
    /// the check exists because it is one comparison
    /// at the exact seam where a future change (a
    /// non-modal panel, a background reload) would
    /// otherwise silently corrupt, and it is pinned by
    /// a seam-level test that mutates the lines. A
    /// mismatch refuses and drafts nothing. A proposal
    /// identical to the selected lines short-circuits
    /// beside it: drafting it would open a dirty
    /// session whose save rewrites the file for
    /// nothing. Either way the proposal is consumed —
    /// the answer stays in the transcript, and a
    /// fresh ask is the way to a fresh proposal.
    fn ai_apply_draft(&mut self) {
        let Some(proposal) = self.ai.proposal.take() else {
            return;
        };
        if self.view == super::ViewKind::Comments {
            self.ai_notice(
                "editing isn't available in comments view yet — the proposal was discarded"
                    .to_string(),
            );
            return;
        }
        if proposal.target.blocks.len() != 1 {
            self.ai_notice(
                "the proposal's selection no longer has a single editable range — nothing drafted; re-select and ask again"
                    .to_string(),
            );
            return;
        }
        let block = proposal.target.blocks[0].clone();
        if self.source_lines(block.start_line, block.end_line) != block.source {
            self.ai_notice(
                "the selected lines changed since the answer arrived — nothing drafted; re-select and ask again"
                    .to_string(),
            );
            return;
        }
        if proposal.lines.join("\n") == block.source {
            self.ai_notice(
                "the proposal matches the selected lines — nothing to draft".to_string(),
            );
            return;
        }
        let (home, depth) = self.ai_edit_home(&proposal.container_path);
        let state = {
            let Some(section) = section_at(self.active_sections(), &home) else {
                self.ai_notice(
                    "the selection's section no longer resolves — nothing drafted; re-select and ask again"
                        .to_string(),
                );
                return;
            };
            let (range_start, range_end) = self.edit_range(section);
            if block.start_line < range_start || block.end_line > range_end {
                self.ai_notice(
                    "the selection no longer sits inside its section's editable lines — nothing drafted; re-select and ask again"
                        .to_string(),
                );
                return;
            }
            let cursor_line = block.start_line - section.start_line;
            self.make_edit_state(home.clone(), section, depth, cursor_line)
        };
        let Some(mut state) = state else {
            self.ai_notice(
                "editing unavailable: this view has no file backing — nothing drafted"
                    .to_string(),
            );
            return;
        };
        let start_idx = block.start_line - state.start_line;
        let end_idx = block.end_line - state.start_line;
        state.replace_lines(start_idx, end_idx, &proposal.lines);
        // The span check (auto-land follow-up): a
        // block wider than the selection repeats
        // the lines standing beside the range, and
        // the draft now holds them twice — the
        // status below says so before Ctrl+S,
        // never after. Advisory only (see
        // `proposal_overlaps_neighbours` for the
        // exact rule); the landing stands either
        // way.
        let wider = proposal_overlaps_neighbours(
            &proposal.lines,
            &self.lines,
            block.start_line,
            block.end_line,
        );
        // Install the session exactly as edit entry
        // does — the live provider over the new
        // buffer, a fresh edit-scope search — with
        // the AI-draft status in place of the plain
        // edit hint, so the buffer's provenance is
        // never ambiguous.
        self.expanded.insert(home);
        self.live = make_live(
            &self.outline.lang,
            self.lines.clone(),
            self.highlights.as_ref(),
            state.start_line,
            state.orig_range,
        );
        self.edit = Some(state);
        self.search.edit_matches.clear();
        self.search.edit_current = None;
        self.search.edit_stale_since = None;
        self.search.edit_version = 0;
        self.clear_selection();
        self.ai.open = false;
        self.status = Some(if wider {
            "AI draft — review · Ctrl+S keeps it · Esc discards · the reply looks wider than the selection — check for duplicated lines"
                .to_string()
        } else {
            "AI draft — review · Ctrl+S keeps it · Esc discards".to_string()
        });
        self.rebuild();
        self.ensure_selected_visible();
    }

    /// Cancel the in-flight request (Esc while
    /// streaming): the session claims the request's
    /// log end from its own accumulators, closes the
    /// turn, stops the request and applies the history
    /// rules — the partial answer stays as the
    /// assistant's message; with no answer text yet,
    /// the pending question leaves history instead, so
    /// the wire record stays well-formed. What remains
    /// here is the transcript's half: collapse the
    /// thinking block, and mark the answer entry
    /// cancelled when the request had produced one —
    /// or, when it never did, note the cancellation.
    fn ai_cancel(&mut self) {
        let report = self.ai.session.cancel();
        self.ai_collapse_thinking();
        self.ai.thinking_entry = None;
        let aidx = self.ai.answer_entry.take();
        if report.answer_had_text {
            if let Some(i) = aidx {
                if let Some(AiEntry::Answer { cancelled, .. }) =
                    self.ai.entries.get_mut(i)
                {
                    *cancelled = true;
                }
            }
        } else if aidx.is_none() {
            self.ai.entries
                .push(AiEntry::Notice("cancelled".to_string()));
        }
    }

    /// Collapse every thinking block (an answer
    /// completing — or a stream ending — folds the
    /// reasoning back to its header).
    fn ai_collapse_thinking(&mut self) {
        for e in self.ai.entries.iter_mut() {
            if let AiEntry::Thinking { expanded, .. } = e {
                *expanded = false;
            }
        }
    }

    /// Toggle one thinking block's expansion (Enter on
    /// an empty input, or a click on its header).
    pub(super) fn ai_toggle_thinking(&mut self, entry: usize) {
        if let Some(AiEntry::Thinking { expanded, .. }) = self.ai.entries.get_mut(entry) {
            *expanded = !*expanded;
        }
    }

    /// Scroll the transcript by `delta` lines (keys and
    /// wheel share it): scrolling up sticks where it
    /// lands; reaching the bottom re-arms follow mode.
    pub(super) fn ai_scroll(&mut self, delta: i32) {
        let max = self.ai.last_total.saturating_sub(self.ai.last_visible);
        if delta < 0 {
            if self.ai.follow {
                self.ai.scroll = max;
            }
            self.ai.follow = false;
            self.ai.scroll = self.ai.scroll.saturating_sub(delta.unsigned_abs() as usize);
        } else {
            self.ai.scroll = (self.ai.scroll + delta as usize).min(max);
            if self.ai.scroll >= max {
                self.ai.follow = true;
            }
        }
    }

    /// Insert a character at the input cursor.
    pub(super) fn ai_insert(&mut self, c: char) {
        let mut chars: Vec<char> = self.ai.input.chars().collect();
        let at = self.ai.input_cursor.min(chars.len());
        chars.insert(at, c);
        self.ai.input = chars.into_iter().collect();
        self.ai.input_cursor = at + 1;
        self.ai.session.note_input_edited();
    }

    /// Delete from the input: `dir < 0` erases before
    /// the cursor (Backspace), `dir > 0` at it (Delete).
    fn ai_delete(&mut self, dir: i32) -> bool {
        let chars: Vec<char> = self.ai.input.chars().collect();
        let cursor = self.ai.input_cursor.min(chars.len());
        let at = if dir < 0 {
            if cursor == 0 {
                return false;
            }
            cursor - 1
        } else {
            if cursor >= chars.len() {
                return false;
            }
            cursor
        };
        let mut next: Vec<char> = chars[..at].to_vec();
        next.extend_from_slice(&chars[at + 1..]);
        self.ai.input = next.into_iter().collect();
        self.ai.input_cursor = at;
        self.ai.session.note_input_edited();
        true
    }

    /// The panel owns the keys while it is open: text
    /// edits the input, ↑/↓ and PgUp/PgDn scroll the
    /// transcript, Enter sends (or, on an empty input,
    /// toggles the last thinking block), Esc cancels a
    /// stream or closes the panel.
    pub(super) fn handle_ai_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        // The switcher dropdown and the add-provider
        // form own the keys while either is open.
        if self.ai.dropdown.is_some() {
            return self.handle_dropdown_key(key);
        }
        if self.ai.credential_form.is_some() {
            return self.handle_credential_form_key(key);
        }
        if self.ai.model_entry.is_some() {
            return self.handle_model_entry_key(key);
        }
        if self.ai.form.is_some() {
            return self.handle_form_key(key);
        }
        // Ctrl+T with the panel open but no switcher
        // (follow-up 3, manual feedback: the key did
        // nothing outside the dropdown): it tests
        // the ACTIVE provider through the same
        // two-press arm + disclosure as the dropdown
        // path. Any other key disarms a pending arm
        // — except scrolling, which the user may do
        // precisely to read the disclosure — exactly
        // as the dropdown's navigation keys do not
        // disarm there.
        if ctrl && matches!(key.code, KeyCode::Char('t' | 'T')) {
            let idx = self.ai.active_provider;
            self.ai_test_connection(idx);
            return false;
        }
        if !matches!(
            key.code,
            KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown
        ) {
            self.ai.test_arm = None;
        }
        match key.code {
            KeyCode::Char('p' | 'P') if ctrl => self.ai_toggle_dropdown(),
            KeyCode::Esc => {
                if self.ai.streaming() {
                    self.ai_cancel();
                } else {
                    // Closing the panel discards a
                    // pending proposal with it (the
                    // answer stays in the transcript
                    // for the next open; the offer
                    // does not survive).
                    self.ai.proposal = None;
                    self.ai.open = false;
                }
            }
            KeyCode::Enter => {
                if self.ai.streaming() {
                    // Enter is inert mid-stream.
                } else if self.ai.input.trim().is_empty() && self.ai.proposal.is_some() {
                    // A8i: a pending proposal owns
                    // Enter on an empty input — it
                    // lands the draft instead of
                    // sending or toggling thinking.
                    self.ai_apply_draft();
                } else if self.ai.input.trim().is_empty()
                    && self
                        .ai
                        .entries
                        .iter()
                        .any(|e| matches!(e, AiEntry::Thinking { .. }))
                {
                    if let Some(i) = self
                        .ai
                        .entries
                        .iter()
                        .rposition(|e| matches!(e, AiEntry::Thinking { .. }))
                    {
                        self.ai_toggle_thinking(i);
                    }
                } else {
                    self.ai_send();
                }
            }
            KeyCode::Up => self.ai_scroll(-1),
            KeyCode::Down => self.ai_scroll(1),
            KeyCode::PageUp => self.ai_scroll(-(self.ai.last_visible as i32)),
            KeyCode::PageDown => self.ai_scroll(self.ai.last_visible as i32),
            KeyCode::Backspace => {
                self.ai_delete(-1);
            }
            KeyCode::Delete => {
                self.ai_delete(1);
            }
            KeyCode::Left => {
                self.ai.input_cursor = self.ai.input_cursor.saturating_sub(1);
            }
            KeyCode::Right => {
                let n = self.ai.input.chars().count();
                self.ai.input_cursor = (self.ai.input_cursor + 1).min(n);
            }
            KeyCode::Home => self.ai.input_cursor = 0,
            KeyCode::End => {
                self.ai.input_cursor = self.ai.input.chars().count();
            }
            KeyCode::Char(c) if !ctrl && !alt => self.ai_insert(c),
            _ => {}
        }
        false
    }

    /// The transcript as display lines at `width`: each
    /// line carries the thinking-entry index when it is
    /// a thinking header (the mouse hit test's input).
    fn ai_transcript_lines(&self, width: usize) -> Vec<(Option<usize>, Line<'static>)> {
        let ui = self.theme.ui();
        let accent = Style::default()
            .fg(ui.accent)
            .add_modifier(Modifier::BOLD);
        let muted = Style::default().fg(Color::DarkGray);
        // The thinking text takes the theme's [ui]
        // `thinking` style (its header one step bolder):
        // a readable mid gray by default — the original
        // dark-gray + DIM painting was too dark to read.
        let thinking_head = ui.thinking.add_modifier(Modifier::BOLD);
        let thinking_body = ui.thinking;
        let text_w = width.saturating_sub(2).max(1);
        let mut out: Vec<(Option<usize>, Line<'static>)> = Vec::new();
        for (idx, entry) in self.ai.entries.iter().enumerate() {
            if !out.is_empty() {
                out.push((None, Line::from("")));
            }
            match entry {
                AiEntry::Question(q) => {
                    for (i, seg) in render::wrap_text(q, text_w).into_iter().enumerate() {
                        let prefix = if i == 0 { "› " } else { "  " };
                        out.push((
                            None,
                            Line::from(vec![Span::styled(prefix, accent), Span::raw(seg)]),
                        ));
                    }
                }
                AiEntry::Thinking { text, expanded } => {
                    let header = if *expanded {
                        "▾ thinking"
                    } else {
                        "▸ thinking"
                    };
                    out.push((
                        Some(idx),
                        Line::from(Span::styled(header.to_string(), thinking_head)),
                    ));
                    if *expanded {
                        for seg in render::wrap_text(text, text_w) {
                            out.push((
                                None,
                                Line::from(Span::styled(format!("  {seg}"), thinking_body)),
                            ));
                        }
                    }
                }
                AiEntry::Answer {
                    text,
                    usage,
                    cancelled,
                } => {
                    for seg in render::wrap_text(text, width.max(1)) {
                        out.push((None, Line::from(Span::raw(seg))));
                    }
                    if *cancelled {
                        out.push((
                            None,
                            Line::from(Span::styled("(cancelled)".to_string(), muted)),
                        ));
                    }
                    let usage_line = match usage {
                        Some(u) => u.line(),
                        None => String::new(),
                    };
                    let usage_line = if !usage_line.is_empty() {
                        usage_line
                    } else if usage.is_none() && !text.is_empty() {
                        format!(
                            "· {} tokens out (estimate)",
                            ai::fmt_tokens(ai::est_tokens(text))
                        )
                    } else {
                        String::new()
                    };
                    if !usage_line.is_empty() {
                        out.push((
                            None,
                            Line::from(Span::styled(usage_line, muted)),
                        ));
                    }
                }
                AiEntry::Notice(s) => {
                    for seg in render::wrap_text(s, text_w) {
                        out.push((
                            None,
                            Line::from(Span::styled(format!("  {seg}"), muted)),
                        ));
                    }
                }
            }
        }
        out
    }

    /// The input's rendered lines (at most three) plus
    /// the cursor's (line, column) within them: the
    /// input is one logical line, wrapped; when it
    /// wraps past three lines the window follows the
    /// cursor.
    fn ai_input_render(&self, width: usize) -> (Vec<Line<'static>>, usize, usize) {
        let ui = self.theme.ui();
        let accent = Style::default()
            .fg(ui.accent)
            .add_modifier(Modifier::BOLD);
        let text_w = width.saturating_sub(2).max(1);
        // Wrap with char offsets, so the cursor maps to
        // a rendered cell.
        let chars: Vec<char> = self.ai.input.chars().collect();
        let mut segments: Vec<(usize, String)> = Vec::new();
        let mut start = 0usize;
        loop {
            let remaining: String = chars[start..].iter().collect();
            if remaining.is_empty() {
                if segments.is_empty() {
                    segments.push((0, String::new()));
                }
                break;
            }
            let wrapped = render::wrap_line(&remaining, text_w);
            let head = wrapped[0].clone();
            let head_chars = head.chars().count();
            // A space consumed by the wrap does not
            // render; account for it in the next offset.
            let consumed = if head_chars < remaining.chars().count()
                && remaining.chars().nth(head_chars) == Some(' ')
            {
                head_chars + 1
            } else {
                head_chars
            };
            segments.push((start, head));
            start += consumed;
            if start >= chars.len() {
                break;
            }
        }
        let cursor = self.ai.input_cursor.min(chars.len());
        let cur_seg = segments
            .iter()
            .rposition(|(s, _)| *s <= cursor)
            .unwrap_or(0);
        let (win_start, win) = if segments.len() <= 3 {
            (0, &segments[..])
        } else {
            let ws = cur_seg.saturating_sub(1).min(segments.len() - 3);
            (ws, &segments[ws..ws + 3])
        };
        let mut lines = Vec::new();
        for (i, (_, seg)) in win.iter().enumerate() {
            let prefix = if win_start + i == 0 { "› " } else { "  " };
            lines.push(Line::from(vec![
                Span::styled(prefix, accent),
                Span::raw(seg.clone()),
            ]));
        }
        let (seg_start, seg_text) = &segments[cur_seg];
        let col = 2 + seg_text
            .chars()
            .take(cursor - seg_start)
            .map(|c| UnicodeWidthChar::width(c).unwrap_or(0))
            .sum::<usize>();
        (lines, cur_seg - win_start, col)
    }

    /// Render the AI panel into `rect` (a top-bordered
    /// block at the content area's bottom): transcript,
    /// preview line, input. Returns the input cursor's
    /// terminal position. Records the panel rect and
    /// the thinking-header rows for the mouse handler.
    /// The switcher dropdown's display lines, windowed
    /// so the selected row stays visible: a header, the
    /// provider rows, the add row, a models status line
    /// when the list is loading / failed / filtered
    /// empty, then the model rows.
    pub(super) fn ai_dropdown_lines(&self, ui: &crate::theme::UiTheme) -> Vec<Line<'static>> {
        self.ai_dropdown_lines_and_hits(ui).0
    }

    /// The dropdown's rendered lines plus its click
    /// hits: (line offset within the returned lines,
    /// dropdown item) for every selectable row —
    /// header and status lines carry no hit
    /// (follow-up 3).
    fn ai_dropdown_lines_and_hits(
        &self,
        ui: &crate::theme::UiTheme,
    ) -> (Vec<Line<'static>>, Vec<(usize, DropItem)>) {
        let muted = Style::default().fg(Color::DarkGray);
        let selected_style = Style::default().fg(Color::Black).bg(ui.accent);
        let dropdown = self.ai.dropdown.as_ref();
        let filter = dropdown.map(|d| d.filter.clone()).unwrap_or_default();
        let selected = dropdown.map(|d| d.selected).unwrap_or(0);
        let items = self.dropdown_items();
        let active_name = self
            .ai
            .providers
            .get(self.ai.active_provider)
            .map(|p| p.name.clone())
            .unwrap_or_default();
        let mode = self.dropdown_mode();
        let mut header = match mode {
            DropMode::Providers => {
                format!(" providers · Enter open · Del remove · ^T test · Tab → models")
            }
            DropMode::Models => format!(" models for {active_name} · Tab → providers"),
            DropMode::Presets => {
                " add provider — pick a preset (its name + endpoint are handled for you), or Custom…"
                    .to_string()
            }
        };
        if mode == DropMode::Models && !filter.is_empty() {
            header.push_str(&format!(" · filter: {filter}"));
        }
        let mut rows: Vec<(Option<usize>, Line<'static>)> =
            vec![(None, Line::from(Span::styled(header, muted)))];
        // An armed operation shows ITSELF here
        // (follow-up 3, manual feedback: the arm
        // notice alone lands in the transcript
        // behind the dropdown, so a two-press
        // operation read as doing nothing). The
        // removal arm and the connection-test arm
        // are mutually exclusive.
        let arm_style = Style::default()
            .fg(ui.accent)
            .add_modifier(Modifier::BOLD);
        if let Some(name) = &self.ai.remove_arm {
            rows.push((
                None,
                Line::from(Span::styled(
                    format!(" press Del again to remove {name} — this cannot be undone"),
                    arm_style,
                )),
            ));
        } else if let Some(name) = &self.ai.test_arm {
            rows.push((
                None,
                Line::from(Span::styled(
                    format!(
                        " press Ctrl+T again to test {name} — it sends one minimal chat request, which can incur a provider charge"
                    ),
                    arm_style,
                )),
            ));
        }
        let mut status_shown = false;
        for (item_idx, item) in items.iter().enumerate() {
            if matches!(
                item,
                DropItem::Model(_) | DropItem::CurrentModel | DropItem::ManualModel
            ) && !status_shown
            {
                status_shown = true;
                if let Some(err) = self.ai_models_err() {
                    rows.push((
                        None,
                        Line::from(Span::styled(format!(" models: {err}"), muted)),
                    ));
                }
            }
            let style = if item_idx == selected {
                selected_style
            } else {
                Style::default()
            };
            let text = match item {
                DropItem::Provider(i) => {
                    let p = &self.ai.providers[*i];
                    let mut t = format!(" provider: {}", p.name);
                    if *i == self.ai.active_provider {
                        t.push_str(" (active)");
                    }
                    if p.wants_key() && self.ai_provider_key_for(p).is_none() {
                        t.push_str(" · key not set");
                    }
                    t
                }
                DropItem::AddProvider => " + add provider…".to_string(),
                DropItem::ReplaceKey => format!(" replace key — {active_name}"),
                DropItem::Model(i) => {
                    let mut t = String::new();
                    if let Some(m) = self.ai_models_ok().and_then(|list| list.get(*i)) {
                        t = format!(" {}", m.id);
                        // The shared gev-ai annotation
                        // (A8e follow-up 3): the same
                        // string the CLI picker renders,
                        // so the two hosts cannot drift.
                        // A model with nothing reported
                        // renders exactly as before.
                        if let Some(ann) = m.capability_annotation() {
                            t.push_str(&format!(" · {ann}"));
                        }
                        if m.free {
                            t.push_str(" · FREE");
                        }
                    }
                    t
                }
                DropItem::CurrentModel => {
                    let cur = self
                        .ai
                        .session
                        .config()
                        .map(|c| c.model.clone())
                        .unwrap_or_default();
                    format!(" {cur} (current)")
                }
                DropItem::Preset(i) => {
                    let preset = &PROVIDER_PRESETS[*i];
                    format!(" {} — {}", preset.name, preset.base_url)
                }
                DropItem::CustomAdd => {
                    " Custom… — your own name + endpoint".to_string()
                }
                DropItem::ManualModel => " type a model name…".to_string(),
            };
            rows.push((Some(item_idx), Line::from(Span::styled(text, style))));
        }
        if !status_shown && mode == DropMode::Models {
            if self.ai_models_err().is_none() && self.ai_models_ok().is_none() {
                rows.push((
                    None,
                    Line::from(Span::styled(" models: loading…".to_string(), muted)),
                ));
            } else if self.ai_models_ok().is_some()
                && !items.iter().any(|i| matches!(i, DropItem::Model(_)))
            {
                rows.push((
                    None,
                    Line::from(Span::styled(
                        format!(" models: no match for \"{filter}\""),
                        muted,
                    )),
                ));
            }
        }
        // Window around the selected row.
        let total = rows.len();
        let visible = self.ai.last_visible.max(1);
        let start = if total <= visible {
            0
        } else {
            let sel_row = rows
                .iter()
                .position(|(idx, _)| *idx == Some(selected))
                .unwrap_or(0);
            sel_row
                .saturating_sub(visible - 1)
                .min(total.saturating_sub(visible))
        };
        let windowed: Vec<(Option<usize>, Line<'static>)> =
            rows.into_iter().skip(start).take(visible).collect();
        let hits: Vec<(usize, DropItem)> = windowed
            .iter()
            .enumerate()
            .filter_map(|(off, (idx, _))| idx.map(|i| (off, items[i])))
            .collect();
        let lines = windowed.into_iter().map(|(_, line)| line).collect();
        (lines, hits)
    }

    /// Render the add-provider form into the panel's
    /// inner rect; returns the text cursor position for
    /// the focused field.
    fn render_ai_form(
        &mut self,
        frame: &mut Frame,
        inner: Rect,
        ui: &crate::theme::UiTheme,
    ) -> (u16, u16) {
        use unicode_width::UnicodeWidthChar as _;
        let form = self.ai.form.as_ref().expect("the form is open");
        let accent = Style::default()
            .fg(ui.accent)
            .add_modifier(Modifier::BOLD);
        let muted = Style::default().fg(Color::DarkGray);
        let title = match &form.mode {
            FormMode::Add => " add provider".to_string(),
            FormMode::PresetSetup => format!(" add provider — {}", form.name),
            FormMode::Edit { original } => format!(" edit provider — {original}"),
        };
        let mut lines: Vec<Line<'static>> =
            vec![Line::from(Span::styled(title, accent))];
        let mut cursor = (inner.x, inner.y);
        // The visible rows (follow-up 4): each
        // row's label, shown value (or its hint when
        // empty), and whether it takes text. A
        // preset provider's edit leads with an
        // "API KEY:" section header over the key
        // rows — the whole view is those rows plus
        // Auth, per Jojo's sketch.
        let rows: Vec<(&str, String, Option<&str>)> = form
            .visible_fields()
            .iter()
            .map(|field| match field {
                FormField::Name => (
                    "Name",
                    form.name.clone(),
                    Some("e.g. Ollama (local)"),
                ),
                FormField::BaseUrl => (
                    "Base URL",
                    form.base_url.clone(),
                    Some("e.g. http://localhost:11434/v1"),
                ),
                FormField::ApiKey => (
                    "API key",
                    // The key itself is NEVER
                    // rendered (follow-up 5): one
                    // bullet per typed char is all
                    // that reaches the screen.
                    "•".repeat(form.api_key.chars().count()),
                    Some("the key — masked; kept in the credential store, never in a config file"),
                ),
                FormField::Auth => (
                    "Auth",
                    match form.auth {
                        ai::AuthMethod::Stored => "stored".to_string(),
                        ai::AuthMethod::Env => "env".to_string(),
                        ai::AuthMethod::None => "none".to_string(),
                    },
                    Some(match form.auth {
                        ai::AuthMethod::Stored => {
                            if matches!(form.mode, FormMode::Add | FormMode::PresetSetup) {
                                "←/→ change — how the key is kept, not the key itself; Stored takes the key right here, in the API key row (masked)"
                            } else {
                                "←/→ change — how the key is kept, not the key itself; after saving, a masked prompt asks for the key"
                            }
                        }
                        ai::AuthMethod::Env => {
                            "←/→ change — the key stays in your shell, named by the next field"
                        }
                        ai::AuthMethod::None => "←/→ change — no key is sent",
                    }),
                ),
                FormField::Env => (
                    "API key env",
                    form.api_key_env.clone(),
                    Some("the env var NAME — never the key itself"),
                ),
                FormField::ReplaceKey => (
                    "Replace key",
                    "Enter — type a new key (masked entry opens)".to_string(),
                    None,
                ),
                FormField::DeleteKey => (
                    "Delete key",
                    if form.key_delete_armed {
                        "Enter again — really delete the stored key".to_string()
                    } else {
                        "Enter — delete the stored key".to_string()
                    },
                    None,
                ),
            })
            .collect();
        // Record the row hits for the mouse as the
        // lines are built (follow-up 3's pattern,
        // follow-up 4's extra header line): a
        // field's hit row is the terminal row its
        // line lands on.
        let mut hits: Vec<(u16, FormField)> = Vec::new();
        for (i, (label, value, hint)) in rows.iter().enumerate() {
            let field = form.visible_fields()[i];
            if form.preset_provider && field == FormField::ReplaceKey {
                lines.push(Line::from(Span::styled(" API KEY:".to_string(), accent)));
            }
            let active = i == form.field;
            let label_style = if active { accent } else { muted };
            let mut spans = vec![Span::styled(format!(" {label:<12}: "), label_style)];
            if value.is_empty() {
                spans.push(Span::styled(hint.unwrap_or("").to_string(), muted));
            } else {
                spans.push(Span::raw(value.clone()));
                if active {
                    if let Some(hint) = hint {
                        if matches!(form.current_field(), FormField::Auth) {
                            spans.push(Span::styled(format!("  ({hint})"), muted));
                        }
                    }
                }
            }
            hits.push((inner.y + lines.len() as u16, field));
            if active {
                let before: usize = value
                    .chars()
                    .take(form.cursor)
                    .map(|c| c.width().unwrap_or(0))
                    .sum();
                cursor = (
                    inner.x + 15 + before as u16,
                    inner.y + lines.len() as u16,
                );
            }
            lines.push(Line::from(spans));
        }
        self.ai.form_hits = hits;
        lines.push(Line::from(""));
        if form.consent_prompt {
            // The in-form consent question
            // (follow-up 5): the same wording the
            // credential form asks with.
            lines.push(Line::from(Span::styled(
                " storing this key would use the plaintext file backend (gevcard.toml, owner-only permissions) — press y to approve, any other key to cancel",
                accent,
            )));
        } else {
            lines.push(Line::from(Span::styled(
                " Tab/↑/↓ move · ←/→ change a choice · click a row to jump to it · Enter confirm · Esc cancel — stored is the default: a stored key is typed right here (masked) and never written to a config file",
                muted,
            )));
        }
        if let Some(error) = &form.error {
            lines.push(Line::from(Span::styled(format!(" ! {error}"), accent)));
        }
        frame.render_widget(Paragraph::new(lines), inner);
        (
            cursor.0.min(inner.x + inner.width.saturating_sub(1)),
            cursor.1.min(inner.y + inner.height.saturating_sub(1)),
        )
    }

    /// Render the manual model-entry prompt into
    /// the panel's inner rect (follow-up 4): one
    /// text field for a model id, used when the
    /// endpoint's discovery failed or offered
    /// nothing. Returns the text cursor position.
    fn render_model_entry(
        &self,
        frame: &mut Frame,
        inner: Rect,
        ui: &crate::theme::UiTheme,
    ) -> (u16, u16) {
        use unicode_width::UnicodeWidthChar as _;
        let entry = self.ai.model_entry.as_ref().expect("the prompt is open");
        let accent = Style::default()
            .fg(ui.accent)
            .add_modifier(Modifier::BOLD);
        let muted = Style::default().fg(Color::DarkGray);
        let provider = self
            .ai
            .providers
            .get(self.ai.active_provider)
            .map(|p| p.name.clone())
            .unwrap_or_default();
        let lines: Vec<Line<'static>> = vec![
            Line::from(Span::styled(
                format!(" model for {provider} — type a model name"),
                accent,
            )),
            Line::from(vec![
                Span::styled(" Model      : ".to_string(), accent),
                Span::raw(if entry.text.is_empty() {
                    "the model id, exactly as the provider names it".to_string()
                } else {
                    entry.text.clone()
                }),
            ]),
            Line::from(""),
            Line::from(Span::styled(
                " Enter save this model · Esc cancel — discovery could not supply a list, so the name is typed instead of picked",
                muted,
            )),
        ];
        frame.render_widget(Paragraph::new(lines), inner);
        let before: usize = entry
            .text
            .chars()
            .take(entry.cursor)
            .map(|c| c.width().unwrap_or(0))
            .sum();
        (
            (inner.x + 14 + before as u16).min(inner.x + inner.width.saturating_sub(1)),
            (inner.y + 1).min(inner.y + inner.height.saturating_sub(1)),
        )
    }

    /// Render the stored-credential form into the
    /// panel's inner rect; returns the text cursor
    /// position in the masked key field. The key
    /// itself is NEVER rendered — one bullet per
    /// char is all that ever reaches the screen.
    fn render_credential_form(
        &self,
        frame: &mut Frame,
        inner: Rect,
        ui: &crate::theme::UiTheme,
    ) -> (u16, u16) {
        use unicode_width::UnicodeWidthChar as _;
        let form = self.ai.credential_form.as_ref().expect("the form is open");
        let accent = Style::default()
            .fg(ui.accent)
            .add_modifier(Modifier::BOLD);
        let muted = Style::default().fg(Color::DarkGray);
        let masked: String = form.key.chars().map(|_| '•').collect();
        let mut lines: Vec<Line<'static>> = vec![
            Line::from(Span::styled(
                format!(" stored credential — {}", form.provider),
                accent,
            )),
            Line::from(vec![
                Span::styled(" Credential : ".to_string(), muted),
                Span::raw(form.credential.clone()),
            ]),
            Line::from(vec![
                Span::styled(" Key        : ".to_string(), accent),
                Span::raw(if form.key.is_empty() {
                    "the key — it is never shown or written to a config file".to_string()
                } else {
                    masked
                }),
            ]),
            Line::from(""),
        ];
        if form.consent_prompt {
            lines.push(Line::from(Span::styled(
                " storing this key would use the plaintext file backend (gevcard.toml, owner-only permissions) — press y to approve, any other key to cancel",
                accent,
            )));
        } else {
            lines.push(Line::from(Span::styled(
                " Enter store the key · Ctrl+D delete the stored key · Esc cancel — the key goes to the credential store only, bound to this provider's endpoint",
                muted,
            )));
        }
        if let Some(error) = &form.error {
            lines.push(Line::from(Span::styled(format!(" ! {error}"), accent)));
        }
        frame.render_widget(Paragraph::new(lines), inner);
        let before: usize = form
            .key
            .chars()
            .take(form.cursor)
            .map(|c| c.width().unwrap_or(0))
            .sum();
        (
            (inner.x + 14 + before as u16).min(inner.x + inner.width.saturating_sub(1)),
            (inner.y + 2).min(inner.y + inner.height.saturating_sub(1)),
        )
    }

    pub(super) fn draw_ai_scrollbar(&self, frame: &mut Frame, style: Style) {
        let Some(inner) = self.ai.rect else {
            return;
        };
        let visible = self.ai.last_visible;
        let max = self.ai.last_total.saturating_sub(visible);
        if inner.width > 2
            && visible > 0
            && visible < inner.height as usize
            && max > 0
            && self.ai.dropdown.is_none()
            && self.ai.form.is_none()
            && self.ai.credential_form.is_none()
            && self.ai.model_entry.is_none()
        {
            let rect = Rect::new(inner.x, inner.y, inner.width, visible as u16);
            render::draw_scrollbar(frame, rect, max, self.ai.scroll, style);
        }
    }

    pub(super) fn render_ai_panel(&mut self, frame: &mut Frame, rect: Rect) -> Option<(u16, u16)> {
        let ui = self.theme.ui().clone();
        // The title is the provider/model chip
        // (follow-up 4): clicking its provider
        // segment opens the provider dropdown, its
        // model segment the model dropdown (Ctrl+P
        // opens the provider one). With no provider
        // set up, the model segment shows "-/-" —
        // there is nothing a model could belong to.
        let no_provider = !self.has_provider();
        let (provider_name, model_name, key_missing) = match self.ai.session.config() {
            Some(c) if !no_provider => (
                c.provider_name.clone(),
                if c.model.trim().is_empty() {
                    "(no model)".to_string()
                } else {
                    c.model.clone()
                },
                c.wants_key() && self.ai_key_for(c).is_none(),
            ),
            _ => ("no provider".to_string(), "-/-".to_string(), false),
        };
        // Record the segments' column spans for the
        // mouse hit test: the title is
        // " ask · <provider> · <model> …" on the
        // border row (rect.y), starting at rect.x.
        {
            use unicode_width::UnicodeWidthStr as _;
            let prefix_w = " ask · ".width() as u16;
            let provider_w = provider_name.width() as u16;
            let model_start = rect.x + prefix_w + provider_w + " · ".width() as u16;
            self.ai.chip_provider_span = Some((rect.x + prefix_w, rect.x + prefix_w + provider_w));
            self.ai.chip_model_span = Some((
                model_start,
                model_start + model_name.width() as u16,
            ));
        }
        let title = if self.ai.streaming() {
            format!(
                " ask · {provider_name} · {model_name} · streaming — Esc cancels "
            )
        } else if key_missing {
            format!(" ask · {provider_name} · {model_name} · key not set ")
        } else {
            format!(" ask · {provider_name} · {model_name} ")
        };
        let mut border_style = Style::default().fg(ui.accent);
        if let Some(bg) = ui.chrome_background {
            border_style = border_style.bg(bg);
        }
        let block = Block::default()
            .borders(Borders::TOP)
            .border_style(border_style)
            .title(title);
        let inner = block.inner(rect);
        frame.render_widget(block, rect);
        self.ai.rect = Some(inner);
        self.ai.outer_rect = Some(rect);
        if inner.width == 0 || inner.height == 0 {
            self.ai.thinking_hits.clear();
            self.ai.dropdown_hits.clear();
            self.ai.form_hits.clear();
            return None;
        }
        // The add-provider form takes the whole panel.
        if self.ai.form.is_some() {
            self.ai.thinking_hits.clear();
            self.ai.dropdown_hits.clear();
            return Some(self.render_ai_form(frame, inner, &ui));
        }
        // So does the stored-credential form.
        if self.ai.credential_form.is_some() {
            self.ai.thinking_hits.clear();
            self.ai.dropdown_hits.clear();
            self.ai.form_hits.clear();
            return Some(self.render_credential_form(frame, inner, &ui));
        }
        // And the manual model-entry prompt
        // (follow-up 4).
        if self.ai.model_entry.is_some() {
            self.ai.thinking_hits.clear();
            self.ai.dropdown_hits.clear();
            self.ai.form_hits.clear();
            return Some(self.render_model_entry(frame, inner, &ui));
        }
        let width = inner.width as usize;
        let (input_lines, cursor_line, cursor_col) = self.ai_input_render(width);
        let input_h = input_lines.len() as u16;
        let transcript_h = inner.height.saturating_sub(1 + input_h);
        let mut all = self.ai_transcript_lines(width);
        let transcript_bar = width > 2
            && transcript_h > 0
            && all.len() > transcript_h as usize
            && self.ai.dropdown.is_none();
        if transcript_bar {
            all = self.ai_transcript_lines(width - 1);
        }
        self.ai.last_total = all.len();
        self.ai.last_visible = transcript_h as usize;
        let max_scroll = all.len().saturating_sub(transcript_h as usize);
        if self.ai.follow {
            self.ai.scroll = max_scroll;
        }
        if self.ai.scroll > max_scroll {
            self.ai.scroll = max_scroll;
        }
        // The switcher dropdown replaces the transcript
        // area while open (the preview and input lines
        // below it stay live).
        if self.ai.dropdown.is_some() {
            self.ai.thinking_hits.clear();
            self.ai.form_hits.clear();
            let (lines, hits) = self.ai_dropdown_lines_and_hits(&ui);
            // The hits land on the lines' terminal
            // rows, clamped to the transcript area
            // the lines render into (follow-up 3).
            self.ai.dropdown_hits = hits
                .into_iter()
                .filter(|(off, _)| (*off as u16) < transcript_h)
                .map(|(off, item)| (inner.y + off as u16, item))
                .collect();
            frame.render_widget(
                Paragraph::new(lines),
                Rect::new(inner.x, inner.y, inner.width, transcript_h),
            );
            let preview = self.ai_preview();
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    preview,
                    Style::default().fg(Color::DarkGray),
                ))),
                Rect::new(inner.x, inner.y + transcript_h, inner.width, 1),
            );
            frame.render_widget(
                Paragraph::new(input_lines),
                Rect::new(inner.x, inner.y + transcript_h + 1, inner.width, input_h),
            );
            let cx = inner.x.saturating_add(cursor_col as u16);
            let cy = inner.y + transcript_h + 1 + cursor_line as u16;
            return if cx < inner.x + inner.width && cy < inner.y + inner.height {
                Some((cx, cy))
            } else {
                None
            };
        }
        self.ai.dropdown_hits.clear();
        self.ai.form_hits.clear();
        let start = self.ai.scroll;
        let mut hits: Vec<(u16, usize)> = Vec::new();
        let mut rendered: Vec<Line> = Vec::new();
        for (i, (think, line)) in all
            .iter()
            .skip(start)
            .take(transcript_h as usize)
            .enumerate()
        {
            if let Some(entry) = think {
                hits.push((inner.y + i as u16, *entry));
            }
            rendered.push(line.clone());
        }
        self.ai.thinking_hits = hits;
        frame.render_widget(
            Paragraph::new(rendered),
            Rect::new(
                inner.x,
                inner.y,
                inner.width - u16::from(transcript_bar),
                transcript_h,
            ),
        );
        let preview = self.ai_preview();
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                preview,
                Style::default().fg(Color::DarkGray),
            ))),
            Rect::new(inner.x, inner.y + transcript_h, inner.width, 1),
        );
        frame.render_widget(
            Paragraph::new(input_lines),
            Rect::new(inner.x, inner.y + transcript_h + 1, inner.width, input_h),
        );
        let cx = inner.x.saturating_add(cursor_col as u16);
        let cy = inner.y + transcript_h + 1 + cursor_line as u16;
        if cx < inner.x + inner.width && cy < inner.y + inner.height {
            Some((cx, cy))
        } else {
            None
        }
    }
}

/// The panel as the retrieval engine's host
/// document (A4): the model's current file —
/// its live lines and its active section tree —
/// offered through the engine's plain-data
/// interface. The engine resolves the NEED
/// forms; everything document-shaped stays
/// here: the tree traversal that flattens
/// sections into breadcrumb entries, and find
/// itself.
struct PanelDocument<'a> {
    lines: &'a [String],
    sections: &'a [Section],
}

impl ai::HostDocument for PanelDocument<'_> {
    fn source_lines(&self) -> &[String] {
        self.lines
    }

    fn section_entries(&self) -> Vec<ai::SectionEntry> {
        // All sections, by their breadcrumb path
        // (without the file name — the protocol's
        // spelling), in tree order.
        fn collect(
            sections: &[Section],
            trail: &mut Vec<String>,
            out: &mut Vec<ai::SectionEntry>,
        ) {
            for s in sections {
                trail.push(ai::section_title(s));
                out.push(ai::SectionEntry {
                    path: trail.join(" > "),
                    start_line: s.start_line,
                    end_line: s.end_line,
                });
                collect(&s.children, trail, out);
                trail.pop();
            }
        }
        let mut out = Vec::new();
        collect(self.sections, &mut Vec::new(), &mut out);
        out
    }

    fn find_match_lines(&self, term: &str) -> Vec<usize> {
        let line_refs: Vec<&str> = self.lines.iter().map(String::as_str).collect();
        crate::find::find_all(&line_refs, term)
            .into_iter()
            .map(|m| m.line)
            .collect()
    }
}
