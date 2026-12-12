use super::*;
use super::render::{draw, row_line, truncate_middle, with_clip_marker};
use super::ai_panel::{AiEntry, DropItem, FormField};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use crate::ai;
use crate::ailog;
use std::borrow::Cow;
use crate::model::RowKind;
use crate::outline::{finish, outline_loaded};
use crate::state::PersistedState;
use rrg::model::{Section, Stats, Tier};

fn loaded_for(display: &str, source: &str) -> outline::Loaded {
    let profiles = rrg::tier2::LazyProfiles::new(None);
    let (outline, lines) = outline_loaded(display, source.as_bytes(), source, &profiles);
    finish(outline, lines)
}

#[test]
fn unknown_language_file_shows_badge() {
    let model = Model::new(loaded_for("probe.zzz", "hello\nworld\n"));
    assert_eq!(
        model.rows[0].text,
        "probe.zzz  [unknown language: generic outline]"
    );
}

#[test]
fn invalid_theme_file_badges_header_and_keeps_defaults() {
    let loaded_theme = crate::theme::load_from_str(
        "not [valid toml",
        Some(std::path::PathBuf::from("/tmp/theme.toml")),
    );
    let model = Model::with_theme(loaded_for("sample.rs", "fn main() {\n}\n"), loaded_theme);
    assert!(model.theme_invalid);
    assert_eq!(model.theme, crate::theme::Theme::built_in());
    assert_eq!(
        model.rows[0].text,
        "sample.rs  [theme: invalid, using defaults]"
    );
}

#[test]
fn t_key_cycles_presets_and_names_each_in_the_status() {
    use crate::theme::PresetId;
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert_eq!(m.theme, crate::theme::Theme::built_in());
    // No theme file: Custom is skipped, the cycle is
    // Default -> Midnight -> Contrast -> Bare -> Matrix
    // -> Default.
    for (name, preset) in [
        ("Midnight", PresetId::Midnight),
        ("Contrast", PresetId::Contrast),
        ("Bare", PresetId::Bare),
        ("Matrix", PresetId::Matrix),
        ("Default", PresetId::Default),
    ] {
        press(&mut m, KeyCode::Char('t'));
        assert_eq!(m.theme_set.active(), preset);
        assert_eq!(m.status.as_deref(), Some(format!("theme: {name}").as_str()));
        assert_eq!(m.theme, preset.builtin_theme().unwrap());
        assert!(!m.theme_invalid);
    }
    // Bare is the pre-chrome look: no frame.
    press(&mut m, KeyCode::Char('t'));
    press(&mut m, KeyCode::Char('t'));
    press(&mut m, KeyCode::Char('t'));
    assert_eq!(m.theme_set.active(), PresetId::Bare);
    assert!(!m.framed());
}

#[test]
fn t_key_from_a_file_backed_custom_wraps_to_default() {
    use crate::theme::PresetId;
    let loaded_theme = crate::theme::load_from_str(
        "[highlight]\nkeyword = \"green\"\n",
        Some(std::path::PathBuf::from("/tmp/theme.toml")),
    );
    let file_theme = loaded_theme.theme.clone();
    let mut m = Model::with_theme(loaded_for("sample.rs", "fn main() {\n}\n"), loaded_theme);
    // Startup: the file makes Custom the active preset.
    assert_eq!(m.theme_set.active(), PresetId::Custom);
    assert_eq!(m.theme, file_theme);
    // Custom is last in the order, so `t` wraps to
    // Default — and the file's green keyword goes away.
    press(&mut m, KeyCode::Char('t'));
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert_eq!(m.theme, crate::theme::Theme::built_in());
    assert_eq!(m.status.as_deref(), Some("theme: Default"));
    // All the way around, Custom lands on the file again.
    for _ in 0..5 {
        press(&mut m, KeyCode::Char('t'));
    }
    assert_eq!(m.theme_set.active(), PresetId::Custom);
    assert_eq!(m.theme, file_theme);
}

#[test]
fn t_in_edit_mode_types_the_letter_instead_of_switching() {
    use crate::theme::PresetId;
    let (mut m, _target, dir) = create_model("theme-t", "draft.rs");
    assert!(m.edit.is_some(), "a create session opens in edit mode");
    press(&mut m, KeyCode::Char('t'));
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "t");
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert_ne!(m.status.as_deref(), Some("theme: Midnight"));
    std::fs::remove_dir_all(&dir).ok();
}

/// A temp dir holding (once written) a theme file for
/// the live-reload tests; returns (dir, theme path).
fn theme_watch_home(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "gev-theme-watch-{}-{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("theme.toml");
    (dir, path)
}

fn model_on_theme_file(path: &std::path::Path) -> Model {
    let loaded_theme = crate::theme::load_from_path(path);
    Model::with_theme(loaded_for("sample.rs", "fn main() {\n}\n"), loaded_theme)
}

#[test]
fn poll_wait_is_the_theme_tick_when_idle() {
    let m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    assert_eq!(m.poll_wait(), std::time::Duration::from_millis(500));
}

#[test]
fn live_reload_applies_a_valid_edit_while_on_custom() {
    use crate::theme::PresetId;
    let (dir, path) = theme_watch_home("valid-edit");
    std::fs::write(&path, "[highlight]\nkeyword = \"green\"\n").unwrap();
    let mut m = model_on_theme_file(&path);
    assert_eq!(m.theme_set.active(), PresetId::Custom);
    // A no-change poll is a no-op.
    m.poll_theme_file();
    assert_eq!(m.status, None);
    // Rewrite with different content (and length, so
    // the signature moves even on a coarse-mtime fs).
    std::fs::write(
        &path,
        "[highlight]\nkeyword = \"light-magenta\"\nstring = \"gray\"\n",
    )
    .unwrap();
    m.poll_theme_file();
    assert!(!m.theme_invalid);
    assert_eq!(
        m.theme.style(crate::highlight::Group::Keyword),
        ratatui::style::Style::default().fg(ratatui::style::Color::LightMagenta)
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn live_reload_invalid_edit_keeps_last_good_then_recovers() {
    let (dir, path) = theme_watch_home("invalid-edit");
    std::fs::write(&path, "[ui]\naccent = \"red\"\n").unwrap();
    let mut m = model_on_theme_file(&path);
    let good_theme = m.theme.clone();
    assert!(!m.theme_invalid);
    // Break the file: the last good look stays, the
    // badge appears.
    std::fs::write(&path, "not [valid toml at all, nope").unwrap();
    m.poll_theme_file();
    assert!(m.theme_invalid);
    assert_eq!(m.theme, good_theme);
    assert!(m.header.contains("[theme: invalid, using defaults]"));
    // Fix it with a different look: the badge clears
    // and the new look applies.
    std::fs::write(&path, "[ui]\naccent = \"green\"\nborder = \"plain\"\n").unwrap();
    m.poll_theme_file();
    assert!(!m.theme_invalid);
    assert!(!m.header.contains("[theme: invalid"));
    assert_eq!(m.theme.ui().accent, ratatui::style::Color::Green);
    assert_eq!(m.theme.ui().border, crate::theme::BorderStyle::Plain);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn live_reload_deletion_keeps_the_look() {
    use crate::theme::PresetId;
    let (dir, path) = theme_watch_home("deletion");
    std::fs::write(&path, "[ui]\naccent = \"red\"\n").unwrap();
    let mut m = model_on_theme_file(&path);
    let good_theme = m.theme.clone();
    std::fs::remove_file(&path).unwrap();
    m.poll_theme_file();
    assert_eq!(m.theme, good_theme);
    assert!(!m.theme_invalid);
    assert_eq!(m.theme_set.active(), PresetId::Custom);
    assert!(m.theme_set.custom_available());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn live_reload_is_silent_on_a_builtin_preset() {
    use crate::theme::PresetId;
    let (dir, path) = theme_watch_home("silent");
    std::fs::write(&path, "[highlight]\nkeyword = \"green\"\n").unwrap();
    let mut m = model_on_theme_file(&path);
    press(&mut m, KeyCode::Char('t')); // Custom -> Default
    assert_eq!(m.theme_set.active(), PresetId::Default);
    std::fs::write(&path, "[highlight]\nkeyword = \"red\"\nstring = \"gray\"\n").unwrap();
    m.poll_theme_file();
    // Nothing visible moved…
    assert_eq!(m.theme, crate::theme::Theme::built_in());
    // …but cycling around to Custom lands on the
    // fresh file.
    for _ in 0..5 {
        press(&mut m, KeyCode::Char('t'));
    }
    assert_eq!(m.theme_set.active(), PresetId::Custom);
    assert_eq!(
        m.theme.style(crate::highlight::Group::Keyword),
        ratatui::style::Style::default().fg(ratatui::style::Color::Red)
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn live_reload_file_appearing_joins_the_cycle() {
    use crate::theme::PresetId;
    let (dir, path) = theme_watch_home("appearing");
    // No file at startup: Default, Custom unavailable.
    let mut m = model_on_theme_file(&path);
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert!(!m.theme_set.custom_available());
    std::fs::write(&path, "[highlight]\nkeyword = \"green\"\n").unwrap();
    m.poll_theme_file();
    assert!(m.theme_set.custom_available());
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert_eq!(m.theme, crate::theme::Theme::built_in());
    for _ in 0..5 {
        press(&mut m, KeyCode::Char('t'));
    }
    assert_eq!(m.theme_set.active(), PresetId::Custom);
    assert_eq!(
        m.theme.style(crate::highlight::Group::Keyword),
        ratatui::style::Style::default().fg(ratatui::style::Color::Green)
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A temp dir holding (once written) a state file
/// for the persistence tests; returns (dir, state
/// path).
fn state_home(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "gev-state-{}-{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("state.toml");
    (dir, path)
}

#[test]
fn attach_with_no_stored_state_changes_and_writes_nothing() {
    let (dir, path) = state_home("fresh");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    // The startup rules stand, and a no-change run
    // leaves no state file behind.
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert!(!m.compact);
    assert!(!path.exists());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn compact_toggle_persists_and_the_next_run_restores_it() {
    let (dir, path) = state_home("compact");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    assert!(!path.exists(), "attaching alone writes nothing");
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact);
    // Write-through: the file already holds the new
    // pair, before any exit.
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "preset = \"Default\"\ncompact = true\ncomments = false\n"
    );
    // The next startup restores the stored choice.
    let stored = crate::state::load_from_path(&path);
    let mut m2 = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m2.attach_state(Some(path.clone()), stored, false);
    assert!(m2.compact);
    assert_eq!(m2.theme_set.active(), PresetId::Default);
    std::fs::remove_dir_all(&dir).ok();
}

/// A7f.1 fold-artefact regression (the A7F probe 1,
/// landed permanently): process B adds a fallback
/// provider on disk; A lands an unrelated pick. The
/// pre-fix wholesale fold adopted B's list into
/// `known` while A's working list stayed stale, and
/// the next flush derived a `SetAiProviders` nobody
/// authored and deleted Y. Per-op adoption: the
/// pick commit acknowledges only the pick, so no
/// such diff can be derived.
#[test]
fn a7f1_foreign_fallback_provider_survives_an_unrelated_pick_and_exit_flush() {
    let (dir, path) = state_home("a7f1-providers");
    let entry = |name: &str| {
        format!(
            "\n[[ai_providers]]\nname = \"{name}\"\nbase_url = \"http://localhost:9/v1\"\napi_key_env = \"\"\nmodel = \"\"\n"
        )
    };
    std::fs::write(&path, entry("X")).unwrap();
    let stored = crate::state::load_from_path(&path);
    assert_eq!(stored.ai.providers.len(), 1);
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), stored, false);
    // Process B adds fallback provider Y on disk.
    std::fs::write(&path, format!("{}{}", entry("X"), entry("Y"))).unwrap();
    // A lands a preference change (the pick) through
    // the ordinary persist path: the transaction
    // applies to the fresh file, so B's provider
    // survives the landing itself.
    m.state_ai.provider = Some("X".to_string());
    m.persist_state();
    let after_pick = std::fs::read_to_string(&path).unwrap();
    assert!(
        after_pick.contains("\"Y\""),
        "B's provider survives A's pick:\n{after_pick}"
    );
    // The fold adopted ONLY the pick: the known
    // providers list is still this process's
    // attach-time list (known is a per-field
    // reconciliation basis, not a disk snapshot).
    assert_eq!(m.state_ai.providers.len(), 1, "working list is the stale one");
    assert_eq!(
        m.state_ai_known.as_ref().unwrap().providers.len(),
        1,
        "known did NOT adopt B's list wholesale"
    );
    assert_eq!(
        m.state_ai_known.as_ref().unwrap().provider.as_deref(),
        Some("X"),
        "the pick itself was acknowledged"
    );
    // Any later strict-including flush (exit flush
    // here) recomputes the diff: with per-op
    // adoption nothing is outstanding, and Y stays.
    m.flush_state_on_exit();
    let after_exit = std::fs::read_to_string(&path).unwrap();
    assert!(
        after_exit.contains("\"Y\""),
        "Y was clobbered by an outstanding stale SetAiProviders diff:\n{after_exit}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A7f.1 fold-artefact regression (the A7F probe 2,
/// landed permanently), with the granularity pin:
/// B changes the pick on disk and adds a model
/// override for another provider; A lands a model
/// override for X. The model commit must
/// acknowledge only X's entry in the known model
/// map — not the pick, not the whole map — so
/// neither B's pick nor B's other model entry can
/// be reverted by a derived op.
#[test]
fn a7f1_foreign_pick_survives_an_unrelated_model_override() {
    let (dir, path) = state_home("a7f1-pick");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    m.state_ai.provider = Some("X".to_string());
    m.persist_state();
    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("ai_provider = \"X\"")
    );
    // B changes the pick on disk and adds a model
    // override for a different provider.
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(
        &path,
        format!(
            "{}\n[ai_models]\n\"B\" = \"b/model\"\n",
            text.replace("ai_provider = \"X\"", "ai_provider = \"Y\"")
        ),
    )
    .unwrap();
    // A lands a model override (an unrelated field).
    m.state_ai.set_model("X", "x/model-1");
    m.persist_state();
    // The fold acknowledged only X's model entry:
    // the known pick is A's own landed X (never
    // B's Y), and B's model entry was not adopted
    // into the known map.
    let known = m.state_ai_known.as_ref().unwrap();
    assert_eq!(known.provider.as_deref(), Some("X"));
    assert_eq!(known.model_for("X"), Some("x/model-1"));
    assert_eq!(
        known.model_for("B"),
        None,
        "a model commit adopts only its own provider's entry"
    );
    assert_eq!(m.state_ai.provider.as_deref(), Some("X"));
    // The next flush therefore derives nothing, and
    // B's on-disk state stands.
    m.flush_state_on_exit();
    let after = std::fs::read_to_string(&path).unwrap();
    assert!(
        after.contains("ai_provider = \"Y\""),
        "B's pick was clobbered by a fold-derived SetAiProvider:\n{after}"
    );
    assert!(
        after.contains("\"B\" = \"b/model\""),
        "B's model entry survives:\n{after}"
    );
    assert!(
        after.contains("x/model-1"),
        "A's own override landed through the fresh transaction:\n{after}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A7f.1 viewer-fold regression (the viewer probe,
/// landed permanently): the same wholesale-fold
/// artefact existed on the viewer triple — B flips
/// `compact` on disk, A lands an unrelated theme
/// cycle, and the pre-fix fold adopted B's compact
/// into `known` while A's working compact stayed
/// false, so a later flush reverted B's toggle
/// with a `SetCompact` A never authored. Per-op
/// adoption acknowledges only the preset.
#[test]
fn a7f1_foreign_compact_survives_an_unrelated_theme_cycle() {
    let (dir, path) = state_home("a7f1-viewer");
    std::fs::write(
        &path,
        "preset = \"Default\"\ncompact = false\ncomments = false\n",
    )
    .unwrap();
    let stored = crate::state::load_from_path(&path);
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), stored, false);
    assert_eq!(m.state_known, Some((PresetId::Default, false, false)));
    // Process B flips compact on disk.
    std::fs::write(
        &path,
        "preset = \"Default\"\ncompact = true\ncomments = false\n",
    )
    .unwrap();
    // A lands an unrelated viewer change: one `t`
    // theme cycle through the ordinary persist path.
    press(&mut m, KeyCode::Char('t'));
    let after = std::fs::read_to_string(&path).unwrap();
    assert!(
        after.contains("compact = true"),
        "B's compact survives A's theme cycle:\n{after}"
    );
    assert!(
        after.contains("preset = \"Midnight\""),
        "A's own change landed:\n{after}"
    );
    // The fold acknowledged only the preset: known
    // compact is still A's reconciliation-basis
    // value (false), NOT B's adopted true.
    assert_eq!(
        m.state_known,
        Some((m.theme_set.active(), false, false)),
        "known adopted only the preset field"
    );
    assert!(!m.compact, "working compact is A's older value");
    // Any later flush derives ops from known vs
    // working: nothing is outstanding, so B's
    // compact stands.
    m.flush_state_on_exit();
    let after_exit = std::fs::read_to_string(&path).unwrap();
    assert!(
        after_exit.contains("compact = true"),
        "B's compact was clobbered by a fold-derived SetCompact:\n{after_exit}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A7f.1: genuine unlanded intent is not eaten by
/// the narrower fold. A authors a model override
/// in memory (never flushed); B commits a new
/// fallback provider in between; A then lands its
/// intent (plus a pick) through the ordinary
/// persist — the transaction applies to the fresh
/// file, the intent lands, B's provider survives,
/// and a further unrelated commit plus the exit
/// flush still cannot clobber it.
#[test]
fn a7f1_genuine_unlanded_intent_survives_an_intervening_foreign_commit() {
    let (dir, path) = state_home("a7f1-intent");
    let entry = |name: &str| {
        format!(
            "\n[[ai_providers]]\nname = \"{name}\"\nbase_url = \"http://localhost:9/v1\"\napi_key_env = \"\"\nmodel = \"\"\n"
        )
    };
    std::fs::write(&path, entry("X")).unwrap();
    let stored = crate::state::load_from_path(&path);
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), stored, false);
    // A's intent, authored in memory only.
    m.state_ai.set_model("X", "x/model-1");
    // B commits in between: fallback provider Y.
    std::fs::write(&path, format!("{}{}", entry("X"), entry("Y"))).unwrap();
    // A lands its intent, plus a pick.
    m.state_ai.provider = Some("X".to_string());
    m.persist_state();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("\"Y\""),
        "B's provider survives A's landing:\n{text}"
    );
    assert!(text.contains("ai_provider = \"X\""), "A's pick landed:\n{text}");
    assert!(
        text.contains("x/model-1"),
        "A's unlanded intent landed:\n{text}"
    );
    // The known basis adopted exactly the landed
    // fields — pick and X's model entry — and not
    // B's providers list.
    let known = m.state_ai_known.as_ref().unwrap();
    assert_eq!(known.provider.as_deref(), Some("X"));
    assert_eq!(known.model_for("X"), Some("x/model-1"));
    assert_eq!(known.providers.len(), 1, "B's list was not adopted");
    // A further unrelated commit, then the exit
    // flush: Y still stands.
    m.state_ai.set_model("X", "x/model-2");
    m.persist_state();
    m.flush_state_on_exit();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("\"Y\""),
        "B's provider survives A's later commits:\n{text}"
    );
    assert!(text.contains("x/model-2"), "A's second intent landed:\n{text}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A7f.1 first-write behaviour: no state file at
/// attach (known unpinned / empty). The first
/// viewer write completes the whole triple (the
/// historical first-write rule), the fold pins
/// exactly the written triple, and the first AI
/// write (a pick) pins only its own field in the
/// known slice. Nothing stays outstanding.
#[test]
fn a7f1_first_write_from_no_state_file() {
    let (dir, path) = state_home("a7f1-first-write");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    assert!(!path.exists(), "attaching alone writes nothing");
    press(&mut m, KeyCode::Char('c'));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "preset = \"Default\"\ncompact = true\ncomments = false\n"
    );
    assert_eq!(
        m.state_known,
        Some((PresetId::Default, true, false)),
        "the first write pins the whole triple it wrote"
    );
    // The first AI write on the empty basis: a
    // pick lands alone.
    m.state_ai.provider = Some("X".to_string());
    m.persist_state();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("ai_provider = \"X\""), "{text}");
    let known = m.state_ai_known.as_ref().unwrap();
    assert_eq!(known.provider.as_deref(), Some("X"));
    assert!(
        known.providers.is_empty() && known.models.is_empty() && known.blocked.is_empty(),
        "only the pick field was acknowledged: {known:?}"
    );
    // Nothing outstanding: the exit flush leaves
    // the file byte-identical.
    m.flush_state_on_exit();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
    std::fs::remove_dir_all(&dir).ok();
}

/// A7f.1 partially populated state: the file
/// states one viewer key and only the AI pick.
/// The viewer triple stays unpinned (so the next
/// viewer change completes it, per the first-write
/// rule), the stated compact applies, and on the
/// AI side a later pick change acknowledges only
/// the pick — a model override B added on disk in
/// the meantime is neither adopted into `known`
/// nor clobbered by the exit flush.
#[test]
fn a7f1_partially_populated_state_file() {
    let (dir, path) = state_home("a7f1-partial");
    std::fs::write(&path, "compact = true\nai_provider = \"X\"\n").unwrap();
    let stored = crate::state::load_from_path(&path);
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), stored, false);
    assert!(m.compact, "the stated compact applies");
    assert_eq!(
        m.state_known, None,
        "a partial file leaves the triple unpinned"
    );
    // The next viewer change completes the triple.
    press(&mut m, KeyCode::Char('t'));
    assert_eq!(
        m.state_known,
        Some((PresetId::Midnight, true, false)),
        "the completing write pins the triple it wrote"
    );
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("preset = \"Midnight\"")
            && text.contains("compact = true")
            && text.contains("comments = false")
            && text.contains("ai_provider = \"X\""),
        "the triple completed around the stated keys:\n{text}"
    );
    // B adds a model override on disk; A changes
    // only the pick.
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, format!("{text}\n[ai_models]\n\"X\" = \"x/from-b\"\n")).unwrap();
    m.state_ai.provider = Some("Z".to_string());
    m.persist_state();
    let known = m.state_ai_known.as_ref().unwrap();
    assert_eq!(known.provider.as_deref(), Some("Z"));
    assert_eq!(
        known.model_for("X"),
        None,
        "B's model entry was not adopted by the pick commit"
    );
    m.flush_state_on_exit();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("x/from-b"),
        "B's model override survives:\n{text}"
    );
    assert!(
        text.contains("ai_provider = \"Z\""),
        "A's pick landed:\n{text}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cycling_to_a_preset_persists_and_the_next_run_restores_it() {
    use crate::theme::PresetId;
    let (dir, path) = state_home("preset");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    // Default -> Midnight -> Contrast -> Bare -> Matrix.
    for _ in 0..4 {
        press(&mut m, KeyCode::Char('t'));
    }
    assert_eq!(m.theme_set.active(), PresetId::Matrix);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "preset = \"Matrix\"\ncompact = false\ncomments = false\n"
    );
    let stored = crate::state::load_from_path(&path);
    let mut m2 = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m2.attach_state(Some(path.clone()), stored, false);
    assert_eq!(m2.theme_set.active(), PresetId::Matrix);
    assert_eq!(m2.theme, PresetId::Matrix.builtin_theme().unwrap());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn stored_custom_without_a_theme_file_falls_back_to_default() {
    let (dir, path) = state_home("custom-gone");
    // Model::new has no theme file, so Custom is not
    // available this run: the stored Custom cannot
    // apply and the startup selection stands. The
    // stored compact still applies — the fields are
    // independent.
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(
        Some(path.clone()),
        PersistedState {
            preset: Some("Custom".to_string()),
            compact: Some(true),
            comments: None,
            ai: gev_ai::aistate::AiSlice::default(),
        },
        false,
    );
    assert_eq!(m.theme_set.active(), PresetId::Default);
    assert!(m.compact);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn compact_flag_overrides_a_stored_false_and_persists_the_true() {
    let (dir, path) = state_home("flag");
    std::fs::write(&path, "preset = \"Bare\"\ncompact = false\n").unwrap();
    // Startup as main builds it for `--compact`: the
    // flag value is the model's initial compact.
    let mut m = Model::with_options(
        loaded_for("sample.rs", "fn main() {\n}\n"),
        LoadedTheme::built_in(),
        true,
    );
    let stored = crate::state::load_from_path(&path);
    m.attach_state(Some(path.clone()), stored, true);
    assert!(m.compact, "the flag wins over the stored false");
    assert_eq!(m.theme_set.active(), PresetId::Bare);
    // The effective pair was persisted at once.
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "preset = \"Bare\"\ncompact = true\ncomments = false\n"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Hold the state file's sidecar lock from the
/// test, so panel writes contend exactly as they
/// would against another gev process holding it.
fn hold_state_lock(path: &std::path::Path) -> std::fs::File {
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .open(std::path::PathBuf::from(name))
        .unwrap();
    file.lock().unwrap();
    file
}

#[test]
fn a6c2_pending_write_retries_and_lands_the_latest_intent() {
    // A6c-2: a preference write that loses the
    // lock race leaves the change pending — the
    // in-memory choice stands, nothing lands —
    // and the event-loop retry applies the
    // *latest* intention (two toggles coalesce)
    // in a single transaction once the lock frees.
    let (dir, path) = state_home("a6c2-pending");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    let lock = hold_state_lock(&path);
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact, "the toggle applies in memory at once");
    assert!(!path.exists(), "the contended write landed nothing");
    press(&mut m, KeyCode::Char('c'));
    assert!(!m.compact, "the second toggle is the latest intent");
    drop(lock);
    let before = crate::state::transact_count();
    m.poll_state_pending();
    assert_eq!(
        crate::state::transact_count() - before,
        1,
        "the retry is one transaction for the coalesced intent"
    );
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "preset = \"Default\"\ncompact = false\ncomments = false\n"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a6c2_permanent_state_failure_is_disclosed_and_stops_retrying() {
    // A6c-2: a permanent failure (here the state
    // path's parent is a regular file, so no lock
    // or directory can ever be created) discloses
    // on the status line at once and is NOT
    // retried by the poll path — the transaction
    // count stays frozen across polls.
    let dir = std::env::temp_dir().join(format!("gev-a6c2-perm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, "a file, not a directory").unwrap();
    let path = blocker.join("state.toml");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path), PersistedState::default(), false);
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact);
    let status = m.status.clone().unwrap_or_default();
    assert!(
        status.contains("preferences could not be saved"),
        "the failure is disclosed: {status}"
    );
    let before = crate::state::transact_count();
    m.poll_state_pending();
    m.poll_state_pending();
    assert_eq!(
        crate::state::transact_count(),
        before,
        "a permanent failure is not retried on the poll path"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a6c2_exit_flush_makes_a_bounded_final_attempt() {
    // A6c-2: on exit, pending state gets one
    // bounded final attempt; while the lock is
    // still held it fails and the failure is
    // disclosed (the return value drives the
    // exit redraw), and once the lock frees the
    // same attempt lands the change silently.
    let (dir, path) = state_home("a6c2-exit");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    let lock = hold_state_lock(&path);
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact);
    assert!(
        m.flush_state_on_exit(),
        "the failed final attempt asks for the disclosure redraw"
    );
    let status = m.status.clone().unwrap_or_default();
    assert!(
        status.contains("could not be saved"),
        "the exit failure is disclosed: {status}"
    );
    assert!(!path.exists(), "still nothing landed");
    drop(lock);
    assert!(
        !m.flush_state_on_exit(),
        "a landed flush has nothing to disclose"
    );
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "preset = \"Default\"\ncompact = true\ncomments = false\n"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a6c2_transactions_per_user_action() {
    // A6c-2 measurement: one user action is one
    // state transaction (per persistence class
    // with changes outstanding). Counted through
    // the state layer's test counter on this
    // thread.
    let (dir, path) = state_home("a6c2-count");
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    let count = crate::state::transact_count;
    let n = count();
    press(&mut m, KeyCode::Char('c'));
    assert_eq!(count() - n, 1, "compact toggle: one transaction");
    let n = count();
    press(&mut m, KeyCode::Char('t'));
    assert_eq!(count() - n, 1, "theme cycle: one transaction");
    // Provider pick and model pick through the
    // switcher, as in the A6a panel pins.
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.providers.push(ai::Provider {
        name: "second".to_string(),
        base_url: "http://127.0.0.1:9".to_string(),
        model: "second/model".to_string(),
        api_key_env: String::new(),
        auth: ai::AuthMethod::None,
        credential: String::new(),
    });
    m.ai.models_cache
        .push(("second".to_string(), Ok(stub_models())));
    let n = count();
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(m.ai.active_provider, 1);
    assert_eq!(count() - n, 1, "provider pick: one transaction");
    let n = count();
    press(&mut m, KeyCode::Char('f'));
    press(&mut m, KeyCode::Char('r'));
    press(&mut m, KeyCode::Enter);
    assert_eq!(m.state_ai.model_for("second"), Some("vendor/free-one:free"));
    assert_eq!(count() - n, 1, "model pick: one transaction");
    std::fs::remove_dir_all(&dir).ok();

    // A fallback-provider add is the one action
    // that spans both classes: the strict
    // definition write, then the preference write
    // carrying the pick of the new provider.
    let dir = std::env::temp_dir().join(format!("gev-a6c2-countfb-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(cfg_dir.join("ai.toml"), "[other]\nx = 1\n").unwrap();
    let state_path = dir.join("state.toml");
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    m.attach_state(Some(state_path.clone()), PersistedState::default(), false);
    open_ai(&mut m, "http://127.0.0.1:9");
    let n = count();
    form_add_provider(&mut m, "Local", "http://localhost:11434/v1", "");
    // A6g flip (was 2): the add now runs through
    // the management layer, whose state-home add
    // lands the strict definition and the pick in
    // ONE transaction (the A6f-2 design), where
    // the panel's own two-step write used two.
    // The measured bound this pin exists for —
    // one user action, a small known number of
    // transactions, no write storm — still holds.
    assert_eq!(
        count() - n,
        1,
        "fallback add: the management layer's single state transaction"
    );
    let back = crate::state::load_from_path(&state_path);
    assert_eq!(back.ai.providers.len(), 1, "the definition landed");
    assert_eq!(
        back.ai.provider.as_deref(),
        Some("Local"),
        "the pick landed"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A Python file whose comments form three sections,
/// with one code line before the first of them (a root
/// gap line in either view).
const COMMENT_RICH_PY: &str =
    "import os\n# Alpha section\nx = 1\n# Beta section\ny = 2\n# Gamma section\nz = 3\n";

#[test]
fn m_switches_to_comments_view_and_reports_the_counts() {
    let mut m = Model::new(loaded_for("sample.py", COMMENT_RICH_PY));
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Comments);
    assert_eq!(
        m.status.as_deref(),
        Some("comments: 3 sections · 43% of lines")
    );
    // The persistent cue: the header carries the badge.
    assert!(m.header.contains("[comments]"), "{}", m.header);
    // The rows are the comment sections; the leading
    // code line is a root gap row, and compact hides
    // it here exactly as in structure view.
    let titles: Vec<&str> = m
        .rows
        .iter()
        .filter(|r| matches!(r.kind, RowKind::Section { .. }))
        .map(|r| r.text.as_str())
        .collect();
    assert_eq!(titles.len(), 3);
    assert!(titles[0].contains("Alpha section"));
    assert!(m.rows.iter().any(|r| matches!(r.kind, RowKind::RootLine { line_no: 1 })));
    press(&mut m, KeyCode::Char('c'));
    assert!(!m.rows.iter().any(|r| matches!(r.kind, RowKind::RootLine { .. })));
    press(&mut m, KeyCode::Char('c'));
    // And back out: structure view, badge gone.
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Structure);
    assert_eq!(m.status.as_deref(), Some("comments: off"));
    assert!(!m.header.contains("[comments]"));
}

#[test]
fn m_on_an_unsupported_language_refuses_with_a_notice() {
    let mut m = Model::new(loaded_for("data.json", "{\"a\": 1}\n"));
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Structure);
    assert_eq!(
        m.status.as_deref(),
        Some("comments: no comment profile for json")
    );
}

#[test]
fn m_with_too_few_sections_refuses_until_pressed_twice() {
    let mut m = Model::new(loaded_for("sample.py", "# Only section\nx = 1\n"));
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Structure);
    assert_eq!(
        m.status.as_deref(),
        Some(
            "comments: only 1 section (50% of lines) — not much to show · press m again to show anyway"
        )
    );
    // Another key in between disarms the force press:
    // the next `m` refuses again instead of switching.
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Structure);
    // Two in a row: the second press outranks the gate.
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Comments);
    assert_eq!(
        m.status.as_deref(),
        Some("comments: 1 section · 50% of lines")
    );
}

#[test]
fn enter_in_comments_view_refuses_to_edit() {
    let mut m = Model::new(loaded_for("sample.py", COMMENT_RICH_PY));
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Comments);
    // Select a comment section row, then Enter.
    m.selected = m
        .rows
        .iter()
        .position(|r| matches!(r.kind, RowKind::Section { .. }))
        .unwrap();
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_none());
    assert_eq!(
        m.status.as_deref(),
        Some("editing isn't available in comments view yet")
    );
}

#[test]
fn comments_choice_persists_and_restores_only_where_it_applies() {
    let (dir, path) = state_home("comments");
    let mut m = Model::new(loaded_for("sample.py", COMMENT_RICH_PY));
    m.attach_state(Some(path.clone()), PersistedState::default(), false);
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Comments);
    // Write-through: the file already holds the choice.
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("comments = true"), "{text}");
    // The next run over the same file restores the view.
    let stored = crate::state::load_from_path(&path);
    let mut m2 = Model::new(loaded_for("sample.py", COMMENT_RICH_PY));
    m2.attach_state(Some(path.clone()), stored.clone(), false);
    assert_eq!(m2.view, ViewKind::Comments);
    // Over a file where the gate cannot pass, the same
    // stored choice starts in structure view and the
    // attach rewrites nothing.
    let before = std::fs::read_to_string(&path).unwrap();
    let mut m3 = Model::new(loaded_for("sample.py", "x = 1\n"));
    m3.attach_state(Some(path.clone()), stored, false);
    assert_eq!(m3.view, ViewKind::Structure);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_run_without_attach_never_writes_state() {
    // Models main never attaches (dumps, tests) hold
    // no state path: the same key presses write
    // nothing anywhere.
    let mut m = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    press(&mut m, KeyCode::Char('c'));
    press(&mut m, KeyCode::Char('t'));
    assert!(m.compact);
    assert_eq!(m.theme_set.active(), PresetId::Midnight);
    assert!(m.state_path.is_none());
}

#[test]
fn known_language_file_has_no_badge() {
    let model = Model::new(loaded_for("sample.rs", "fn main() {\n}\n"));
    // The header is exactly the path, as the CLI prints it.
    assert_eq!(model.rows[0].text, "sample.rs");
}

#[test]
fn invalid_outline_renders_tree_with_badge() {
    // Two overlapping sibling sections violate the partition
    // guarantee; no producer emits this exact shape, so build
    // it by hand. (Real producers do emit milder violations —
    // pp.ps1's overlapping chain-merge siblings — which is
    // why the policy is advisory.) Verification must still
    // run and surface the violation in the header, but the
    // tree renders: both sections appear as section rows,
    // not as a flat line list.
    let lines: Vec<String> = vec!["fn a() {".into(), "}".into()];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "hand.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections: vec![
            Section::new("fn", "fn a() {", 1, 2),
            Section::new("fn", "fn a() {", 1, 2),
        ],
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    let model = Model::new(finish(outline, lines));
    assert_eq!(model.nodes.len(), 2);
    // Header + one section row per sibling — a tree, not the
    // old flat fallback (which showed one body row per line).
    assert_eq!(model.rows.len(), 3);
    assert_eq!(
        model.rows[0].text,
        "hand.rs  [outline: sibling sections overlap near L1]"
    );
    assert!(model.rows[1..]
        .iter()
        .all(|r| matches!(r.kind, RowKind::Section { .. })));
    assert_eq!(model.rows[1].text, "1 ▶ | fn a() {");
    assert_eq!(model.rows[2].text, "1 ▶ | fn a() {");
}

// ----- arrow-key folding: ← / → from any row -----

/// A three-level nest, each section with body lines of
/// its own: a (1–9) owns lines 2 and 9, b (3–8) owns 4
/// and 8, c (5–7) owns 6 and 7.
fn nested_model() -> Model {
    let src = "fn a() {\n    stmt_a;\n    fn b() {\n        stmt_b;\n        fn c() {\n            stmt_c;\n        }\n    }\n}\n";
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let c = Section::new("fn", "fn c() {", 5, 7);
    let mut b = Section::new("fn", "fn b() {", 3, 8);
    b.children = vec![c];
    let mut a = Section::new("fn", "fn a() {", 1, 9);
    a.children = vec![b];
    let sections = vec![a];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "nested.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    Model::new(finish(outline, lines))
}

fn press(m: &mut Model, code: KeyCode) {
    let quit = m.handle_key(KeyEvent::new(code, KeyModifiers::NONE));
    assert!(!quit, "{code:?} must not quit");
}

fn expand(m: &mut Model, head: &[usize]) {
    m.expanded.insert(head.to_vec());
    m.rebuild();
}

fn select_section(m: &mut Model, head: &[usize]) {
    m.selected = m
        .rows
        .iter()
        .position(|r| matches!(&r.kind, RowKind::Section { head: h, .. } if h.as_slice() == head))
        .expect("section row is visible");
}

fn select_body(m: &mut Model, line_no: usize) {
    m.selected = m
        .rows
        .iter()
        .position(|r| matches!(&r.kind, RowKind::Body { line_no: n, .. } if *n == line_no))
        .expect("body row is visible");
}

fn selected_section_head(m: &Model) -> Option<Path> {
    match &m.rows[m.selected].kind {
        RowKind::Section { head, .. } => Some(head.clone()),
        _ => None,
    }
}

fn expanded_set(m: &Model) -> Vec<Path> {
    let mut v: Vec<Path> = m.expanded.iter().cloned().collect();
    v.sort();
    v
}

#[test]
fn left_on_deep_body_line_collapses_innermost_section() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    expand(&mut m, &[0, 0]);
    expand(&mut m, &[0, 0, 0]);
    select_body(&mut m, 6); // stmt_c; — owned by c, two levels down
    press(&mut m, KeyCode::Left);
    // Only c collapsed, and the selection lands on its title.
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0]]);
    assert_eq!(selected_section_head(&m), Some(vec![0, 0, 0]));
}

#[test]
fn left_on_expanded_title_collapses_that_section() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    expand(&mut m, &[0, 0]);
    select_section(&mut m, &[0, 0]);
    press(&mut m, KeyCode::Left);
    assert_eq!(expanded_set(&m), vec![vec![0]]);
    assert_eq!(selected_section_head(&m), Some(vec![0, 0]));
}

#[test]
fn left_on_collapsed_title_collapses_its_parent() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    select_section(&mut m, &[0, 0]); // b, collapsed
    press(&mut m, KeyCode::Left);
    assert_eq!(expanded_set(&m), Vec::<Path>::new());
    assert_eq!(selected_section_head(&m), Some(vec![0]));
}

#[test]
fn left_at_top_level_with_nothing_expanded_is_noop() {
    let mut m = nested_model();
    select_section(&mut m, &[0]);
    let rows_before = m.rows.len();
    press(&mut m, KeyCode::Left);
    assert!(m.expanded.is_empty());
    assert_eq!(m.rows.len(), rows_before);
    assert_eq!(selected_section_head(&m), Some(vec![0]));
}

#[test]
fn right_on_collapsed_title_expands_it() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    select_section(&mut m, &[0, 0]);
    press(&mut m, KeyCode::Right);
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0]]);
    assert_eq!(selected_section_head(&m), Some(vec![0, 0]));
}

#[test]
fn right_on_body_line_expands_owning_sections_children() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    // Line 9 is a's own body line *below* b's whole range:
    // expanding b inserts rows above it, so this also pins
    // that the selection stays on the same row, not the
    // same index.
    select_body(&mut m, 9);
    press(&mut m, KeyCode::Right);
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0]]);
    match &m.rows[m.selected].kind {
        RowKind::Body { line_no, owner } => {
            assert_eq!(*line_no, 9);
            assert_eq!(owner, &vec![0]);
        }
        other => panic!("selection must stay on the line-9 body row, got {other:?}"),
    }
}

#[test]
fn right_on_nested_body_line_expands_that_sections_children() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    expand(&mut m, &[0, 0]);
    select_body(&mut m, 4); // stmt_b; — owned by b, not by a
    press(&mut m, KeyCode::Right);
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0], vec![0, 0, 0]]);
    match &m.rows[m.selected].kind {
        RowKind::Body { line_no, owner } => {
            assert_eq!(*line_no, 4);
            assert_eq!(owner, &vec![0, 0]);
        }
        other => panic!("selection must stay on the line-4 body row, got {other:?}"),
    }
}

#[test]
fn right_pressed_twice_reveals_the_second_level() {
    let mut m = nested_model();
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Right); // a itself expands
    assert_eq!(expanded_set(&m), vec![vec![0]]);
    assert_eq!(selected_section_head(&m), Some(vec![0]));
    press(&mut m, KeyCode::Right); // a's children expand: b
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0]]);
    // The second level (c's title) is now visible, and the
    // selection never moved off a's title.
    assert!(m
        .rows
        .iter()
        .any(|r| matches!(&r.kind, RowKind::Section { head, .. } if *head == vec![0, 0, 0])));
    assert_eq!(selected_section_head(&m), Some(vec![0]));
    // A third press is a no-op: a's *direct* children are
    // all expanded (c is b's child, not a's).
    press(&mut m, KeyCode::Right);
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0]]);
}

#[test]
fn right_on_expanded_title_expands_its_children() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Right);
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0]]);
    assert_eq!(selected_section_head(&m), Some(vec![0]));
}

#[test]
fn right_on_leaf_body_line_is_noop() {
    let mut m = nested_model();
    expand(&mut m, &[0]);
    expand(&mut m, &[0, 0]);
    expand(&mut m, &[0, 0, 0]);
    select_body(&mut m, 6); // owned by the leaf c
    let rows_before = m.rows.len();
    press(&mut m, KeyCode::Right);
    assert_eq!(expanded_set(&m), vec![vec![0], vec![0, 0], vec![0, 0, 0]]);
    assert_eq!(m.rows.len(), rows_before);
    match &m.rows[m.selected].kind {
        RowKind::Body { line_no, .. } => assert_eq!(*line_no, 6),
        other => panic!("selection must stay on the line-6 body row, got {other:?}"),
    }
}

/// Two top-level sections with a one-blank-line gap
/// (line 4) between them: the truthful root view is
/// header, a's title, the numbered line-4 root row, b's
/// title.
fn two_root_model() -> Model {
    let src = "fn a() {\n    x();\n}\n\nfn b() {\n    y();\n}\n";
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let sections = vec![
        Section::new("fn", "fn a() {", 1, 3),
        Section::new("fn", "fn b() {", 5, 7),
    ];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "two.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    Model::new(finish(outline, lines))
}

/// A model over a REAL temp file (Step 1 entry needs a
/// file backing: `raw` facts plus a writable path).
/// Returns the model and the file's path (the caller
/// cleans it up).
fn temp_model(name: &str, source: &str) -> (Model, std::path::PathBuf) {
    temp_model_ext(name, "rs", source)
}

fn temp_model_ext(name: &str, ext: &str, source: &str) -> (Model, std::path::PathBuf) {
    let path = std::env::temp_dir().join(format!(
        "gev-step1-{name}-{}.{ext}",
        std::process::id()
    ));
    std::fs::write(&path, source).expect("temp file writes");
    let display = path.to_string_lossy().into_owned();
    let profiles = rrg::tier2::LazyProfiles::new(None);
    let loaded = match outline::process_file(&display, &profiles) {
        Ok(loaded) => loaded,
        Err(_) => panic!("temp file must outline"),
    };
    (Model::new(loaded), path)
}

const TWO_ROOT_SRC: &str = "fn a() {\n    x();\n}\n\nfn b() {\n    y();\n}\n";

#[test]
fn root_line_row_is_navigable_and_fold_keys_are_noops_on_it() {
    let (mut m, path) = temp_model("rootgap", TWO_ROOT_SRC);
    let gap = m
        .rows
        .iter()
        .position(|r| r.kind == (RowKind::RootLine { line_no: 4 }))
        .expect("root gap renders a numbered root line row");
    assert_eq!(m.rows[gap].text, "4   | ");
    // ↑/↓ land on it like any other row.
    m.selected = gap - 1;
    press(&mut m, KeyCode::Down);
    assert_eq!(m.selected, gap);
    press(&mut m, KeyCode::Down);
    assert_eq!(m.selected, gap + 1);
    press(&mut m, KeyCode::Up);
    assert_eq!(m.selected, gap);
    // → / ← on the owner-less row: no panic, no fold
    // change, selection stays put.
    let rows_before = m.rows.len();
    for code in [KeyCode::Right, KeyCode::Left] {
        press(&mut m, code);
        assert!(m.expanded.is_empty(), "{code:?} must not fold anything");
        assert_eq!(m.rows.len(), rows_before);
        assert_eq!(m.selected, gap);
        assert_eq!(m.rows[m.selected].kind, RowKind::RootLine { line_no: 4 });
    }
    // Enter on the gap row (Step 1): enters edit mode
    // on the section above the gap (a), with the buffer
    // covering a's range plus the trailing blank line
    // (lines 1..=4) and the cursor on the gap line.
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter on the gap enters edit mode");
    assert_eq!(edit.path, vec![0]);
    assert_eq!(edit.orig_range, (1, 4));
    assert_eq!(edit.lines.len(), 4);
    assert_eq!(edit.cursor_line, 3);
    assert!(!edit.dirty);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn edit_typing_stales_live_provider_and_refresh_recolours() {
    use crate::highlight::Group;
    let (mut m, path) = temp_model("livehl", TWO_ROOT_SRC);
    // Selection starts on a's title: Enter opens the
    // buffer, with a live provider attached and nothing
    // pending.
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some());
    assert!(m.live.as_ref().is_some_and(|l| !l.is_stale()));
    assert_eq!(m.rehighlight_wait(), None);
    let edit_row = |m: &Model, index: usize| {
        m.rows
            .iter()
            .find(|r| r.kind == (RowKind::Edit { index }))
            .expect("edit row exists")
            .clone()
    };
    // At open, `fn` on buffer line 0 is a keyword.
    assert!(edit_row(&m, 0)
        .spans
        .iter()
        .any(|&(_, _, g)| g == Group::Keyword));
    // Typing `x` (making `xfn`) marks the provider
    // stale and starts the debounce — but the rendered
    // spans are still the at-open ones: keystrokes
    // never block on a highlight pass.
    press(&mut m, KeyCode::Char('x'));
    assert!(m.live.as_ref().is_some_and(|l| l.is_stale()));
    assert!(m.rehighlight_wait().is_some());
    assert!(edit_row(&m, 0)
        .spans
        .iter()
        .any(|&(_, _, g)| g == Group::Keyword));
    // After the debounce interval, the refresh runs the
    // whole-file engine: `xfn` is no longer a keyword,
    // and the pending wait clears.
    std::thread::sleep(crate::edit::REHIGHLIGHT_DEBOUNCE + Duration::from_millis(25));
    m.refresh_rehighlight_if_due();
    assert_eq!(m.rehighlight_wait(), None);
    assert!(!edit_row(&m, 0)
        .spans
        .iter()
        .any(|&(_, _, g)| g == Group::Keyword));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn powershell_edit_uses_static_spans_and_no_live_provider() {
    use crate::highlight::Group;
    let src = "function Get-Thing {\n    # a comment\n    Write-Output \"hello\"\n}\n";
    let (mut m, path) = temp_model_ext("psstatic", "ps1", src);
    assert_eq!(m.outline.lang, "powershell");
    // The syntect fallback coloured the file at open:
    // the comment line carries a Comment span.
    let open = m.highlights.clone().expect("fallback highlights at open");
    assert!(
        open.line(2).iter().any(|&(_, _, g)| g == Group::Comment),
        "comment line coloured at open: {:?}",
        open.line(2)
    );
    // Enter opens the buffer with NO live provider —
    // fallback languages stay on the Static provider, so
    // no re-highlight is ever pending.
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some());
    assert!(m.live.is_none());
    assert_eq!(m.rehighlight_wait(), None);
    let edit_row = |m: &Model, index: usize| {
        m.rows
            .iter()
            .find(|r| r.kind == (RowKind::Edit { index }))
            .expect("edit row exists")
            .clone()
    };
    let before = edit_row(&m, 0).spans.clone();
    assert!(!before.is_empty(), "buffer line 0 carries the at-open spans");
    // Type a character and run out the debounce: the
    // rendered spans are still exactly the at-open ones
    // (with the live engine, `xfunction` would have lost
    // its styling on refresh).
    press(&mut m, KeyCode::Char('x'));
    std::thread::sleep(crate::edit::REHIGHLIGHT_DEBOUNCE + Duration::from_millis(25));
    m.refresh_rehighlight_if_due();
    assert!(m.live.is_none());
    assert_eq!(edit_row(&m, 0).spans, before);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn c_toggles_compact_mode_and_keeps_selection_on_its_row() {
    let mut m = two_root_model();
    assert!(!m.compact);
    // Rows: header, a, root line 4, b.
    assert_eq!(m.rows.len(), 4);
    // Select b's title, then toggle: the root line row
    // vanishes and the selection follows b's row.
    select_section(&mut m, &[1]);
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact);
    assert_eq!(m.status.as_deref(), Some("compact: on"));
    assert_eq!(m.rows.len(), 3);
    assert!(
        m.rows
            .iter()
            .all(|r| !matches!(r.kind, RowKind::RootLine { .. }))
    );
    assert_eq!(selected_section_head(&m), Some(vec![1]));
    // Toggling back restores the truthful root, selection
    // still on b.
    press(&mut m, KeyCode::Char('c'));
    assert!(!m.compact);
    assert_eq!(m.status.as_deref(), Some("compact: off"));
    assert_eq!(m.rows.len(), 4);
    assert_eq!(selected_section_head(&m), Some(vec![1]));
}

#[test]
fn c_on_a_root_line_row_that_compact_removes_does_not_panic() {
    let mut m = two_root_model();
    m.selected = m
        .rows
        .iter()
        .position(|r| matches!(r.kind, RowKind::RootLine { .. }))
        .expect("root line row exists");
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact);
    // The anchored row is gone; the selection stays in
    // bounds on some other row.
    assert!(m.selected < m.rows.len());
    assert!(!matches!(m.rows[m.selected].kind, RowKind::RootLine { .. }));
}

#[test]
fn c_on_a_file_with_no_root_lines_still_reports_the_toggle() {
    // Two adjacent sections with no gap lines between
    // or around them: compact mode removes nothing, so
    // the toggle's only visible effect is its status
    // line — the case that read as a dead key.
    let src = "fn a() {\n    x();\n}\nfn b() {\n    y();\n}\n";
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let sections = vec![
        Section::new("fn", "fn a() {", 1, 3),
        Section::new("fn", "fn b() {", 4, 6),
    ];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "nogap.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    let mut m = Model::new(finish(outline, lines));
    let rows_before = m.rows.len();
    press(&mut m, KeyCode::Char('c'));
    assert!(m.compact);
    assert_eq!(m.rows.len(), rows_before);
    assert_eq!(m.status.as_deref(), Some("compact: on"));
}

// ----- Step 1: Enter entry, edit mode, Esc flows -----

const NESTED_SRC: &str = "fn a() {\n    stmt_a;\n    fn b() {\n        stmt_b;\n        fn c() {\n            stmt_c;\n        }\n    }\n}\n";

#[test]
fn enter_on_title_enters_edit_and_auto_expands() {
    let (mut m, path) = temp_model("title", NESTED_SRC);
    expand(&mut m, &[0]);
    select_section(&mut m, &[0, 0]); // b, collapsed
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter on a title enters edit mode");
    assert_eq!(edit.path, vec![0, 0]);
    assert_eq!(edit.orig_range, (3, 8));
    assert_eq!((edit.cursor_line, edit.cursor_col), (0, 0));
    assert!(!edit.dirty);
    // Entry auto-expands the edited section.
    assert!(m.expanded.contains(&vec![0, 0]));
    assert_eq!(m.status.as_deref(), Some(crate::edit::EDIT_HINT));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn enter_on_body_line_enters_on_owner_with_cursor_on_that_line() {
    let (mut m, path) = temp_model("body", NESTED_SRC);
    expand(&mut m, &[0]);
    expand(&mut m, &[0, 0]);
    select_body(&mut m, 4); // stmt_b; — owned by b (3..=8)
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter on a body line enters edit mode");
    assert_eq!(edit.path, vec![0, 0]);
    assert_eq!(edit.cursor_line, 4 - 3);
    assert_eq!(edit.cursor_col, 0);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn enter_on_file_start_gap_is_noop() {
    let (mut m, path) = temp_model("startgap", "\n\nfn a() {\n    x();\n}\n");
    m.selected = m
        .rows
        .iter()
        .position(|r| r.kind == (RowKind::RootLine { line_no: 1 }))
        .expect("the file-start gap renders root line rows");
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_none());
    assert!(m.status.is_none());
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn enter_without_file_backing_refuses_with_status() {
    // Hand-built models have `raw: None`.
    let mut m = nested_model();
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_none());
    assert_eq!(
        m.status.as_deref(),
        Some("editing unavailable: this view has no file backing")
    );
}

#[test]
fn enter_on_read_only_file_is_refused_and_badges_header() {
    let (mut m, path) = temp_model("readonly", TWO_ROOT_SRC);
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&path, perms).expect("make the temp file read-only");
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_none());
    assert!(m.read_only);
    assert!(
        m.rows[0].text.ends_with("  [read-only]"),
        "header gains the badge: {:?}",
        m.rows[0].text
    );
    assert!(m.status.is_some());
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_readonly(false);
    let _ = std::fs::set_permissions(&path, perms);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn editing_replaces_section_rows_and_suppresses_gap_root_lines() {
    let (mut m, path) = temp_model("render", TWO_ROOT_SRC);
    let (fresh, fresh_path) = temp_model("render-fresh", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some());
    // The buffer's four rows (a's range + trailing gap)
    // replace a's own rows, in place, right under the
    // header; no RootLine for line 4 remains.
    let edit_rows: Vec<usize> = m
        .rows
        .iter()
        .filter_map(|r| match r.kind {
            RowKind::Edit { index } => Some(index),
            _ => None,
        })
        .collect();
    assert_eq!(edit_rows, vec![0, 1, 2, 3]);
    assert_eq!(m.rows[1].kind, RowKind::Edit { index: 0 });
    assert!(
        m.rows
            .iter()
            .all(|r| !matches!(r.kind, RowKind::RootLine { .. })),
        "root lines inside the buffer range are suppressed"
    );
    // Rows outside the section are unchanged: b's header
    // row reads exactly as in the fresh view model.
    let b_text = |rows: &[Row]| {
        rows.iter()
            .find(|r| matches!(&r.kind, RowKind::Section { head, .. } if *head == vec![1]))
            .expect("b's header row exists")
            .text
            .clone()
    };
    assert_eq!(b_text(&m.rows), b_text(&fresh.rows));
    // The selection sits on the cursor's buffer line.
    assert_eq!(m.rows[m.selected].kind, RowKind::Edit { index: 0 });
    assert_eq!(m.cursor_pos.map(|(_, c)| c), Some(6));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
    std::fs::remove_file(&fresh_path).expect("temp file is cleaned up");
}

#[test]
fn live_renumbering_shifts_section_below_buffer_and_discard_snaps_back() {
    // Step 1.5 Feature 2: TWO_ROOT_SRC — a's buffer is
    // lines 1-4 (range + trailing gap), b starts at 5.
    let (mut m, path) = temp_model("renumber", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    let b_text = |m: &Model| {
        m.rows
            .iter()
            .find(|r| matches!(&r.kind, RowKind::Section { head, .. } if *head == vec![1]))
            .expect("b's header row exists")
            .text
            .clone()
    };
    assert_eq!(b_text(&m), "5 ▶ | fn b() {");
    // Split a buffer line: delta +1, b displays 6 —
    // while its stored start stays 5 pre-save.
    press(&mut m, KeyCode::Enter);
    assert_eq!(m.edit.as_ref().unwrap().delta(), 1);
    assert_eq!(b_text(&m), "6 ▶ | fn b() {");
    assert_eq!(m.outline.sections[1].start_line, 5);
    // Join buffer lines back (Backspace at a line
    // start undoes the split; a second join on the
    // next line takes the delta to −1): b displays 4.
    press(&mut m, KeyCode::Backspace);
    assert_eq!(m.edit.as_ref().unwrap().delta(), 0);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Backspace);
    assert_eq!(m.edit.as_ref().unwrap().delta(), -1);
    assert_eq!(b_text(&m), "4 ▶ | fn b() {");
    // Esc + y discards: numbers snap back to the
    // originals and nothing reached disk.
    press(&mut m, KeyCode::Esc);
    press(&mut m, KeyCode::Char('y'));
    assert!(m.edit.is_none());
    assert_eq!(b_text(&m), "5 ▶ | fn b() {");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn clean_esc_exits_edit_immediately() {
    let (mut m, path) = temp_model("cleanesc", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some());
    press(&mut m, KeyCode::Esc);
    assert!(m.edit.is_none());
    assert!(m.status.is_none());
    assert!(m.cursor_pos.is_none());
    // The selection lands on the edited section's header.
    assert_eq!(selected_section_head(&m), Some(vec![0]));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn dirty_esc_asks_n_keeps_editing_y_discards() {
    let (mut m, path) = temp_model("dirtyesc", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    let edit = m.edit.as_ref().unwrap();
    assert!(edit.dirty);
    assert!(edit.lines[0].text.starts_with('x'));
    // Esc on a dirty buffer asks instead of exiting.
    press(&mut m, KeyCode::Esc);
    assert!(m.edit.is_some());
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Discard)
    );
    assert!(m.status.as_deref().is_some_and(|s| s.contains("Discard")));
    // `n` returns to editing with the buffer intact.
    press(&mut m, KeyCode::Char('n'));
    let edit = m.edit.as_ref().expect("n keeps editing");
    assert_eq!(edit.pending, None);
    assert!(edit.lines[0].text.starts_with('x'));
    assert_eq!(m.status.as_deref(), Some(crate::edit::EDIT_HINT));
    // Esc again, then `y` discards and exits.
    press(&mut m, KeyCode::Esc);
    press(&mut m, KeyCode::Char('y'));
    assert!(m.edit.is_none());
    assert!(m.status.is_none());
    assert_eq!(selected_section_head(&m), Some(vec![0]));
    // Nothing is ever written in this stage.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ----- Step 1 Stage 3: Ctrl+S save path -----

fn press_ctrl_s(m: &mut Model) {
    let quit = m.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
    assert!(!quit, "Ctrl+S must not quit");
}

#[test]
fn ctrl_s_with_no_edits_round_trips_crlf_bytes_exactly() {
    let src = "fn a() {\r\n    x();\r\n}\r\n\r\nfn b() {\r\n    y();\r\n}\r\n";
    let (mut m, path) = temp_model("roundtrip", src);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some());
    press_ctrl_s(&mut m);
    assert_eq!(std::fs::read(&path).unwrap(), src.as_bytes());
    assert!(m.edit.is_some(), "save-and-stay: still editing");
    assert_eq!(m.status.as_deref(), Some("saved"));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn ctrl_s_preserves_each_lines_own_ending_policy_b() {
    // CRLF file with one LF line (line 2) inside the
    // edited section. Editing that line keeps its LF;
    // a line created by splitting it takes the file's
    // dominant ending (CRLF).
    let src = "fn a() {\r\n    x();\n}\r\n";
    let (mut m, path) = temp_model("policyb", src);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down); // onto the LF line
    press(&mut m, KeyCode::Char('Z')); // edit its text
    press(&mut m, KeyCode::Enter); // split it: tail is a new line
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"fn a() {\r\nZ\n    x();\r\n}\r\n"
    );
    assert!(m.edit.is_some());
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn save_and_stay_clears_dirty_and_a_second_save_lands() {
    let (mut m, path) = temp_model("stay", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    press_ctrl_s(&mut m);
    let edit = m.edit.as_ref().expect("still editing after save");
    assert_eq!(edit.path, vec![0]);
    assert!(!edit.dirty, "dirty cleared by the fresh buffer");
    assert_eq!(m.status.as_deref(), Some("saved"));
    assert!(std::fs::read_to_string(&path)
        .unwrap()
        .starts_with("xfn a() {"));
    // The guard baseline moved to the saved hash: a
    // second immediate save succeeds (it does not
    // refuse), and its edits land too. The fresh
    // buffer's cursor is at (0,0), so `y` lands first.
    press(&mut m, KeyCode::Char('y'));
    press_ctrl_s(&mut m);
    assert!(m.edit.is_some());
    assert_eq!(m.status.as_deref(), Some("saved"));
    assert!(std::fs::read_to_string(&path)
        .unwrap()
        .starts_with("yxfn a() {"));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn save_with_more_lines_shifts_following_sections() {
    let (mut m, path) = temp_model("grow", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // Split the first line at its start: the buffer
    // gains a line above everything in the section.
    press(&mut m, KeyCode::Enter);
    press_ctrl_s(&mut m);
    assert!(m.edit.is_some(), "still editing the same section");
    assert_eq!(m.edit.as_ref().unwrap().path, vec![0]);
    // b moved from line 5 to line 6, on disk and in
    // the re-parsed outline.
    let disk = std::fs::read_to_string(&path).unwrap();
    assert_eq!(disk.lines().count(), 8);
    assert_eq!(m.outline.sections[1].start_line, 6);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn hash_guard_refuses_then_n_keeps_editing_y_reloads() {
    let (mut m, path) = temp_model("guard", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    // The file changes on disk mid-edit.
    let external = "fn ext() {\n    z();\n}\n";
    std::fs::write(&path, external).expect("external rewrite");
    press_ctrl_s(&mut m);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    assert!(m.status.as_deref().is_some_and(|s| s.contains("changed on disk")));
    // The buffer was NOT written over the external change.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), external);
    // `n` keeps editing, buffer intact.
    press(&mut m, KeyCode::Char('n'));
    let edit = m.edit.as_ref().expect("n keeps editing");
    assert_eq!(edit.pending, None);
    assert!(edit.lines[0].text.starts_with('x'));
    assert_eq!(m.status.as_deref(), Some(crate::edit::EDIT_HINT));
    // Saving again prompts again (the guard baseline
    // did not move).
    press_ctrl_s(&mut m);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    // `y` reloads: edit closed, model shows the
    // external content.
    press(&mut m, KeyCode::Char('y'));
    assert!(m.edit.is_none());
    assert_eq!(
        m.status.as_deref(),
        Some("reloaded from disk — edits discarded")
    );
    assert!(m.lines.iter().any(|l| l == "fn ext() {"));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn save_of_a_vanishing_section_saves_but_closes_edit() {
    let src = "fn only() {\n    x();\n}\n";
    let (mut m, path) = temp_model("vanish", src);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // Delete every line's text. (Deleting only the
    // declaration is NOT enough: the fallback producer
    // turns the orphaned body lines into `code`
    // sections, and path [0] would resolve to one of
    // them — verified against the real producer.) A
    // blank file has no sections at all, so the edited
    // section's index-path cannot resolve.
    for (i, len) in ["fn only() {".len(), "    x();".len(), "}".len()]
        .into_iter()
        .enumerate()
    {
        if i > 0 {
            press(&mut m, KeyCode::Down);
        }
        for _ in 0..len {
            press(&mut m, KeyCode::Delete);
        }
    }
    press_ctrl_s(&mut m);
    // The file IS saved with the new content…
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "\n\n\n");
    // …but edit mode closed, with the notice.
    assert!(m.edit.is_none());
    assert!(m
        .status
        .as_deref()
        .is_some_and(|s| s.starts_with("saved") && s.contains("no longer exists")));
    assert!(m.selected < m.rows.len());
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ----- The undo checkpoint: Ctrl+Z / redo -----

fn press_ctrl_z(m: &mut Model) {
    let quit = m.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
    assert!(!quit, "Ctrl+Z must not quit");
}

fn edit_first_line(m: &Model) -> String {
    m.edit.as_ref().expect("in edit mode").lines[0].text.clone()
}

#[test]
fn ctrl_z_undoes_a_typing_burst_and_redo_reapplies_it() {
    let (mut m, path) = temp_model("undoburst", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    type_str(&mut m, "xyz");
    assert_eq!(edit_first_line(&m), "xyzfn a() {");
    assert!(m.edit.as_ref().unwrap().dirty);
    // The whole burst is ONE unit (coalescing).
    press_ctrl_z(&mut m);
    assert_eq!(edit_first_line(&m), "fn a() {");
    assert_eq!(m.status.as_deref(), Some("undone"));
    assert!(
        !m.edit.as_ref().unwrap().dirty,
        "undo back to the entry content is clean"
    );
    // Nothing was ever saved: the disk never moved.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    press_ctrl_z(&mut m);
    assert_eq!(m.status.as_deref(), Some("nothing to undo"));
    // Redo via Ctrl+Shift+Z (the Char('Z') + CONTROL
    // shape), then undo and redo via Ctrl+Y.
    let quit = m.handle_key(KeyEvent::new(
        KeyCode::Char('Z'),
        KeyModifiers::CONTROL | KeyModifiers::SHIFT,
    ));
    assert!(!quit);
    assert_eq!(edit_first_line(&m), "xyzfn a() {");
    assert_eq!(m.status.as_deref(), Some("redone"));
    press_ctrl_z(&mut m);
    press_ctrl(&mut m, KeyCode::Char('y'));
    assert_eq!(edit_first_line(&m), "xyzfn a() {");
    assert_eq!(m.status.as_deref(), Some("redone"));
    // Still nothing written: redo in an unsaved session
    // is a buffer step, never a write.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn undo_after_save_restores_the_prior_file_bytes_and_redo_rewrites_them() {
    let (mut m, path) = temp_model("undocross", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    press_ctrl_s(&mut m);
    assert_eq!(m.status.as_deref(), Some("saved"));
    let saved = std::fs::read(&path).unwrap();
    assert!(saved.starts_with(b"xfn a() {"));
    assert!(m.edit.is_some(), "save-and-stay keeps editing");
    // Ctrl+Z now undoes THE SAVE: the pre-save content
    // goes back through the guarded save path, and the
    // file on disk returns to its prior bytes exactly.
    press_ctrl_z(&mut m);
    assert_eq!(m.status.as_deref(), Some("undone — saved"));
    assert_eq!(std::fs::read(&path).unwrap(), TWO_ROOT_SRC.as_bytes());
    let edit = m.edit.as_ref().expect("still editing after the crossing undo");
    assert!(!edit.dirty, "buffer and disk agree again");
    assert_eq!(edit.lines[0].text, "fn a() {");
    // Redo re-applies the save the same way.
    press_ctrl(&mut m, KeyCode::Char('y'));
    assert_eq!(m.status.as_deref(), Some("redone — saved"));
    assert_eq!(std::fs::read(&path).unwrap(), saved);
    assert!(!m.edit.as_ref().unwrap().dirty);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn undo_of_a_save_refuses_when_the_file_changed_externally() {
    let (mut m, path) = temp_model("undoguard", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    press_ctrl_s(&mut m);
    assert_eq!(m.status.as_deref(), Some("saved"));
    // Someone else rewrites the file after the save.
    let external = "fn ext() {\n    z();\n}\n";
    std::fs::write(&path, external).expect("external rewrite");
    // The crossing undo runs into the hash guard: it
    // refuses, offers the reload, and force-writes
    // nothing — the external bytes survive untouched.
    press_ctrl_z(&mut m);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    assert!(m.status.as_deref().is_some_and(|s| s.contains("changed on disk")));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), external);
    // `n` keeps editing: the buffer holds the restored
    // pre-save text, dirty against the saved state.
    press(&mut m, KeyCode::Char('n'));
    let edit = m.edit.as_ref().expect("n keeps editing");
    assert_eq!(edit.pending, None);
    assert_eq!(edit.lines[0].text, "fn a() {");
    assert!(edit.dirty);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn undo_within_the_buffer_after_a_save_does_not_write() {
    let (mut m, path) = temp_model("undoinner", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    press_ctrl_s(&mut m);
    let saved = std::fs::read(&path).unwrap();
    // A post-save edit, then its undo: both are buffer
    // steps around the saved state — the disk must not
    // move, and landing back on the saved content is
    // clean (no crossing, no write).
    press(&mut m, KeyCode::Char('y'));
    assert!(m.edit.as_ref().unwrap().dirty);
    press_ctrl_z(&mut m);
    assert_eq!(m.status.as_deref(), Some("undone"));
    assert!(!m.edit.as_ref().unwrap().dirty);
    assert_eq!(std::fs::read(&path).unwrap(), saved);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn paste_is_one_undo_unit() {
    let (mut m, path) = temp_model("undopaste", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    m.handle_paste("hello\nworld");
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines[0].text, "hello");
    assert_eq!(edit.lines[1].text, "worldfn a() {");
    // One Ctrl+Z takes the whole paste back.
    press_ctrl_z(&mut m);
    assert_eq!(edit_first_line(&m), "fn a() {");
    assert!(!m.edit.as_ref().unwrap().dirty);
    press_ctrl_z(&mut m);
    assert_eq!(m.status.as_deref(), Some("nothing to undo"));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn esc_after_undo_back_to_clean_exits_without_asking() {
    let (mut m, path) = temp_model("undoesc", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    press_ctrl_z(&mut m);
    // The buffer is clean again, so Esc is the plain
    // exit — no discard confirmation is armed.
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!quit, "leaving edit mode does not quit the viewer");
    assert!(m.edit.is_none(), "Esc exited at once: the buffer was clean");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ----- Step 2 Stage 1: create sessions -----

/// A create-session model for a path in a fresh temp
/// sub-directory that does not exist. Returns the model,
/// the target path (as given on the "command line"), and
/// the directory (the caller cleans it up).
fn create_model(name: &str, file_name: &str) -> (Model, std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "gev-step2-{}-{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir creates");
    let target = dir.join(file_name);
    assert!(!target.exists(), "create target must start absent");
    let display = target.to_string_lossy().into_owned();
    (
        Model::create_session(display, LoadedTheme::built_in(), false),
        target,
        dir,
    )
}

/// The exact bytes a create session's first save
/// writes for the given line texts: each line
/// terminated with the platform's default new-file
/// ending (`rawfile::default_new_file_ending` — CRLF
/// on Windows, LF elsewhere), no BOM. The first-save
/// byte/hash expectations are built from this so they
/// state the platform's deliberate behavior instead
/// of assuming LF.
fn default_ended_bytes(lines: &[&str]) -> Vec<u8> {
    let ending = crate::rawfile::default_new_file_ending().bytes();
    let mut out = Vec::new();
    for line in lines {
        out.extend_from_slice(line.as_bytes());
        out.extend_from_slice(ending);
    }
    out
}

fn type_str(m: &mut Model, s: &str) {
    for c in s.chars() {
        press(m, KeyCode::Char(c));
    }
}

/// Type a string with `\n` as the Enter key (a line
/// split), so the buffer's per-line endings are the
/// editor's own — exactly what a user's typing produces.
fn type_text(m: &mut Model, s: &str) {
    for c in s.chars() {
        if c == '\n' {
            press(m, KeyCode::Enter);
        } else {
            press(m, KeyCode::Char(c));
        }
    }
}

#[test]
fn create_session_opens_in_edit_mode_on_an_empty_buffer_with_badge() {
    let (m, target, dir) = create_model("initial", "draft.rs");
    assert!(m.create);
    assert_eq!(m.path, target.to_string_lossy());
    // Header: the target path as given, plus the badge.
    assert_eq!(
        m.rows[0].text,
        format!("{}  [new file]", target.to_string_lossy())
    );
    assert_eq!(m.rows[0].kind, RowKind::FileHeader);
    // No outline: no sections, no nodes — the whole
    // future file is the buffer.
    assert!(m.outline.sections.is_empty());
    assert!(m.nodes.is_empty());
    // Edit mode is active from the start, on one empty
    // line, cursor at the top, not dirty.
    let edit = m.edit.as_ref().expect("create session opens in edit mode");
    assert_eq!(edit.lines.len(), 1);
    assert_eq!(edit.lines[0].text, "");
    assert_eq!(edit.lines[0].ending, crate::rawfile::Ending::None);
    assert_eq!((edit.cursor_line, edit.cursor_col), (0, 0));
    assert!(!edit.dirty);
    // Synthesised byte defaults: no BOM, and new lines
    // take the OS-conventional ending.
    assert_eq!(edit.dominant, Some(crate::rawfile::default_new_file_ending()));
    let raw = m.raw.as_ref().expect("synthesised raw facts");
    assert!(!raw.bom);
    // Rows: header + the one buffer line; the selection
    // and terminal cursor sit on the buffer line.
    assert_eq!(m.rows.len(), 2);
    assert_eq!(m.rows[1].kind, RowKind::Edit { index: 0 });
    assert_eq!(m.rows[1].text, "1   | ");
    assert_eq!(m.selected, 1);
    assert_eq!(m.cursor_pos.map(|(r, _)| r), Some(1));
    assert_eq!(m.status.as_deref(), Some(crate::edit::EDIT_HINT));
    // Merely opening the session wrote nothing.
    assert!(!target.exists());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn create_session_editing_mechanics() {
    let (mut m, target, dir) = create_model("mechanics", "notes.txt");
    // Typing, Enter split, Backspace join: the ordinary
    // Step 1 mechanics, over the whole-file buffer.
    type_str(&mut m, "ab");
    press(&mut m, KeyCode::Enter);
    type_str(&mut m, "cd");
    let edit = m.edit.as_ref().unwrap();
    assert!(edit.dirty);
    assert_eq!(
        edit.lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(),
        vec!["ab", "cd"]
    );
    // The split line took the synthesised dominant
    // (OS-conventional) ending; the last line is still
    // unterminated.
    assert_eq!(
        edit.lines[0].ending,
        crate::rawfile::default_new_file_ending()
    );
    assert_eq!(edit.lines[1].ending, crate::rawfile::Ending::None);
    assert_eq!(m.rows.len(), 3, "header + two buffer rows");
    assert!(!target.exists(), "nothing is written before the first save");
    // Backspace at a line start joins back to one line.
    press(&mut m, KeyCode::Home);
    press(&mut m, KeyCode::Backspace);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines.len(), 1);
    assert_eq!(edit.lines[0].text, "abcd");
    assert!(!target.exists());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn create_session_rs_buffer_highlights_live_but_txt_stays_plain() {
    use crate::highlight::Group;
    // `.rs`: detection (the loader pipeline's, from the
    // path) yields rust, and the live provider colours
    // the buffer from the first edits.
    let (mut m, _target, dir) = create_model("hl-rs", "code.rs");
    assert_eq!(m.outline.lang, "rust");
    type_str(&mut m, "fn a() {}");
    std::thread::sleep(crate::edit::REHIGHLIGHT_DEBOUNCE + Duration::from_millis(25));
    m.refresh_rehighlight_if_due();
    let row = m
        .rows
        .iter()
        .find(|r| r.kind == (RowKind::Edit { index: 0 }))
        .expect("buffer row exists");
    assert!(
        row.spans.iter().any(|&(_, _, g)| g == Group::Keyword),
        "rust buffer is highlighted live: {:?}",
        row.spans
    );
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
    // `.txt`: detection yields text — no grammar, so the
    // buffer stays plain but fully editable.
    let (mut m, _target, dir) = create_model("hl-txt", "notes.txt");
    assert_eq!(m.outline.lang, "text");
    type_str(&mut m, "fn a() {}");
    std::thread::sleep(crate::edit::REHIGHLIGHT_DEBOUNCE + Duration::from_millis(25));
    m.refresh_rehighlight_if_due();
    let row = m
        .rows
        .iter()
        .find(|r| r.kind == (RowKind::Edit { index: 0 }))
        .expect("buffer row exists");
    assert!(row.spans.is_empty(), "text buffer renders plain");
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "fn a() {}");
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn create_session_ps1_buffer_has_no_live_provider() {
    // A `.ps1` create session: detection yields
    // powershell, a fallback language — no live provider
    // is constructed, and the typed buffer renders its
    // at-open spans (none: the file does not exist yet)
    // until the first save re-reads it as a real file.
    let (mut m, _target, dir) = create_model("hl-ps1", "script.ps1");
    assert_eq!(m.outline.lang, "powershell");
    assert!(m.live.is_none());
    type_str(&mut m, "Write-Output \"hi\"");
    std::thread::sleep(crate::edit::REHIGHLIGHT_DEBOUNCE + Duration::from_millis(25));
    m.refresh_rehighlight_if_due();
    assert!(m.live.is_none());
    let row = m
        .rows
        .iter()
        .find(|r| r.kind == (RowKind::Edit { index: 0 }))
        .expect("buffer row exists");
    assert!(row.spans.is_empty(), "ps1 create buffer renders plain until save");
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "Write-Output \"hi\"");
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn create_session_extensionless_path_is_plain_and_editable() {
    let (mut m, target, dir) = create_model("noext", "notes");
    assert_eq!(m.outline.lang, "unknown");
    type_str(&mut m, "hello");
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "hello");
    assert!(!target.exists());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn create_session_discard_leaves_no_file_on_disk() {
    let (mut m, target, dir) = create_model("discard", "gone.rs");
    type_str(&mut m, "fn never_saved() {}");
    assert!(m.edit.as_ref().unwrap().dirty);
    // Esc asks first (and does not quit); `n` keeps
    // editing; Esc + `y` discards — which ends the
    // session (there is no view to return to).
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!quit);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Discard)
    );
    let quit = m.handle_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE));
    assert!(!quit);
    assert!(m.edit.is_some(), "`n` keeps editing");
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!quit);
    let quit = m.handle_key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE));
    assert!(quit, "discarding a create session ends it");
    assert!(m.edit.is_none());
    assert!(!target.exists(), "discard leaves no file on disk");
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn create_session_clean_esc_ends_it_and_leaves_no_file() {
    let (mut m, target, dir) = create_model("cleanesc", "empty.md");
    assert!(!m.edit.as_ref().unwrap().dirty);
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(quit, "a clean create buffer's Esc ends the session");
    assert!(m.edit.is_none());
    assert!(!target.exists());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

// ----- Step 2 Stage 2: the first save -----

#[test]
fn first_save_writes_exact_bytes_and_lands_in_view_mode_on_the_outline() {
    let (mut m, target, dir) = create_model("firstsave", "draft.rs");
    // Typed with Enter splits: the final Enter is the
    // file's final newline, as typed.
    type_text(&mut m, "fn a() {\n    x();\n}\n");
    assert!(m.edit.as_ref().unwrap().dirty);
    press_ctrl_s(&mut m);
    // The file exists with exactly the typed bytes:
    // every line terminated with the platform's
    // default new-file ending, no BOM.
    let expected = default_ended_bytes(&["fn a() {", "    x();", "}"]);
    assert_eq!(std::fs::read(&target).unwrap(), expected);
    // The session transitioned to an ordinary view
    // session: no create state, no edit buffer, no
    // `[new file]` badge, `created` status.
    assert!(!m.create);
    assert!(m.edit.is_none());
    assert!(m.live.is_none());
    assert!(m.cursor_pos.is_none());
    assert_eq!(m.status.as_deref(), Some("created"));
    assert!(
        !m.rows[0].text.contains("[new file]"),
        "badge is gone after the first save: {:?}",
        m.rows[0].text
    );
    // Landed on the parsed outline of the new file,
    // selection where a normal open puts it.
    assert_eq!(m.outline.sections.len(), 1);
    assert_eq!(m.lines, vec!["fn a() {", "    x();", "}"]);
    assert_eq!(m.selected, 1);
    assert_eq!(selected_section_head(&m), Some(vec![0]));
    // The raw baseline is real now: its hash is the
    // written bytes' hash.
    let raw = m.raw.as_ref().expect("real raw facts after first save");
    assert_eq!(raw.hash, rrg::rules::fnv1a_hex(&expected));
    assert!(!raw.bom);
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn first_save_guard_refuses_when_the_target_appeared_then_dismiss_or_abandon() {
    let (mut m, target, dir) = create_model("guard2", "draft.rs");
    type_str(&mut m, "fn mine() {}");
    // Another process creates the target meanwhile.
    let external = "fn ext() {\n    z();\n}\n";
    std::fs::write(&target, external).expect("external creation");
    press_ctrl_s(&mut m);
    // Refused: nothing written, buffer intact, the
    // reload-style offer is pending.
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    assert!(m
        .status
        .as_deref()
        .is_some_and(|s| s.contains("now exists on disk")));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), external);
    assert!(m.create);
    // Dismiss (`n`): keeps editing the unsaved buffer.
    press(&mut m, KeyCode::Char('n'));
    let edit = m.edit.as_ref().expect("dismiss keeps editing");
    assert_eq!(edit.pending, None);
    assert_eq!(edit.lines[0].text, "fn mine() {}");
    assert_eq!(m.status.as_deref(), Some(crate::edit::EDIT_HINT));
    assert!(m.create);
    assert_eq!(std::fs::read_to_string(&target).unwrap(), external);
    // Saving again refuses again; `y` abandons the
    // create buffer and opens the existing file as an
    // ordinary view session.
    press_ctrl_s(&mut m);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    press(&mut m, KeyCode::Char('y'));
    assert!(m.edit.is_none());
    assert!(!m.create, "abandon lands in a normal view session");
    assert_eq!(
        m.status.as_deref(),
        Some("opened the existing file — create buffer discarded")
    );
    assert!(m.lines.iter().any(|l| l == "fn ext() {"));
    assert!(!m.rows[0].text.contains("[new file]"));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), external);
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn first_save_with_a_missing_parent_fails_naming_the_directory() {
    // `new nope/x.rs`: the parent `nope` never exists.
    let dir = std::env::temp_dir().join(format!(
        "gev-step2-missingparent-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir creates");
    let target = dir.join("nope").join("x.rs");
    let display = target.to_string_lossy().into_owned();
    let mut m = Model::create_session(display, LoadedTheme::built_in(), false);
    type_str(&mut m, "hello");
    press_ctrl_s(&mut m);
    // Failure status names the missing directory; no
    // file, no auto-mkdir, buffer intact, still a
    // create session in edit mode.
    let status = m.status.clone().expect("a failure status is shown");
    assert!(
        status.contains("parent directory does not exist") && status.contains("nope"),
        "status names the missing directory: {status}"
    );
    assert!(!target.exists());
    assert!(!dir.join("nope").exists(), "no directory is created");
    assert!(m.create);
    let edit = m.edit.as_ref().expect("still editing after the failure");
    assert_eq!(edit.lines[0].text, "hello");
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn after_the_first_save_the_session_is_an_ordinary_edit_session() {
    let (mut m, target, dir) = create_model("ordinary", "code.rs");
    type_text(&mut m, "fn a() {\n    x();\n}\n");
    press_ctrl_s(&mut m);
    assert_eq!(m.status.as_deref(), Some("created"));
    assert!(m.edit.is_none());
    // Enter the section, edit, Ctrl+S: Step 1's
    // save-and-stay, byte for byte.
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some(), "Enter enters the new file's section");
    press(&mut m, KeyCode::Char('y'));
    press_ctrl_s(&mut m);
    assert!(m.edit.is_some(), "save-and-stay after the transition");
    assert_eq!(m.status.as_deref(), Some("saved"));
    assert_eq!(
        std::fs::read(&target).unwrap(),
        default_ended_bytes(&["yfn a() {", "    x();", "}"])
    );
    // And the hash guard guards it like any opened
    // file: an external change refuses the next save.
    std::fs::write(&target, "fn ext() {}\n").expect("external rewrite");
    press(&mut m, KeyCode::Char('z'));
    press_ctrl_s(&mut m);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    assert!(m
        .status
        .as_deref()
        .is_some_and(|s| s.contains("changed on disk")));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "fn ext() {}\n");
    press(&mut m, KeyCode::Char('n'));
    assert!(m.edit.is_some());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn first_save_of_an_untouched_empty_buffer_creates_an_empty_file() {
    let (mut m, target, dir) = create_model("empty", "empty.rs");
    assert!(!m.edit.as_ref().unwrap().dirty, "the buffer is untouched");
    // A non-dirty buffer still saves: the file is created.
    press_ctrl_s(&mut m);
    assert!(target.exists());
    assert_eq!(std::fs::read(&target).unwrap(), b"");
    assert!(!m.create);
    assert!(m.edit.is_none());
    assert_eq!(m.status.as_deref(), Some("created"));
    assert!(m.selected < m.rows.len());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn first_save_write_failure_keeps_the_buffer_and_create_state() {
    // The target's parent exists but is a regular
    // file, so the write itself fails (ENOTDIR) even
    // though the parent check passes.
    let dir =
        std::env::temp_dir().join(format!("gev-step2-writefail-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir creates");
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, "not a directory").expect("blocker file writes");
    let target = blocker.join("x.rs");
    let display = target.to_string_lossy().into_owned();
    let mut m = Model::create_session(display, LoadedTheme::built_in(), false);
    type_str(&mut m, "hi");
    press_ctrl_s(&mut m);
    assert!(
        m.status
            .as_deref()
            .is_some_and(|s| s.starts_with("save failed:")),
        "the write failure surfaces as a status: {:?}",
        m.status
    );
    assert!(m.create);
    let edit = m.edit.as_ref().expect("still editing after the failure");
    assert_eq!(edit.lines[0].text, "hi");
    assert_eq!(
        std::fs::read_to_string(&blocker).unwrap(),
        "not a directory"
    );
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

// ----- view-mode clip marker (long-line Feature 2) -----

fn plain_row(text: &str, kind: RowKind) -> Row {
    Row {
        text: text.to_string(),
        kind,
        spans: Vec::new(),
        reversed: None,
        search: Vec::new(),
    }
}

#[test]
fn clip_marker_absent_when_the_line_fits() {
    let row = plain_row("abc", RowKind::RootLine { line_no: 1 });
    let marked = with_clip_marker(&row, 10);
    assert!(matches!(marked, Cow::Borrowed(_)), "no copy, no marker");
    assert_eq!(marked.text, "abc");
}

#[test]
fn clip_marker_absent_when_the_line_exactly_fills_the_width() {
    // Exactly at the width is NOT clipped: the boundary
    // case — every glyph is visible, so no marker.
    let row = plain_row(
        "abcde",
        RowKind::Body {
            line_no: 1,
            owner: vec![0],
        },
    );
    let marked = with_clip_marker(&row, 5);
    assert!(matches!(marked, Cow::Borrowed(_)));
    assert_eq!(marked.text, "abcde");
}

#[test]
fn clip_marker_replaces_the_last_visible_cell_when_one_over() {
    // One cell over the width IS clipped: the marker
    // takes the last visible cell, the row's display
    // width is exactly the frame width, and the model
    // row itself is untouched.
    let row = plain_row(
        "abcdef",
        RowKind::Body {
            line_no: 1,
            owner: vec![0],
        },
    );
    let marked = with_clip_marker(&row, 5);
    assert_eq!(marked.text, "abcd…");
    assert_eq!(row.text, "abcdef", "the model row never changes");
}

#[test]
fn clip_marker_on_a_section_header_row() {
    let row = plain_row(
        "1 ▶ | a very long section description here",
        RowKind::Section {
            head: vec![0],
            depth: 1,
        },
    );
    let marked = with_clip_marker(&row, 20);
    assert_eq!(marked.text, "1 ▶ | a very long s…");
    assert_eq!(marked.text.chars().count(), 20);
}

#[test]
fn clip_marker_on_a_root_line_row() {
    let row = plain_row(
        "7   | a root line that runs well past the frame edge",
        RowKind::RootLine { line_no: 7 },
    );
    let marked = with_clip_marker(&row, 16);
    assert_eq!(marked.text, "7   | a root li…");
    assert_eq!(marked.text.chars().count(), 16);
}

#[test]
fn clip_marker_never_splits_a_wide_glyph_at_the_boundary() {
    // 文 is two cells wide. At width 5 the first 文 fits
    // whole before the marker's cell; the second would
    // straddle the boundary and is dropped whole.
    let row = plain_row("ab文文x", RowKind::RootLine { line_no: 1 });
    let marked = with_clip_marker(&row, 5);
    assert_eq!(marked.text, "ab文…");
    // A wide glyph starting in the last kept cell leaves
    // a one-cell gap: it is padded, so the marker still
    // lands exactly in the last visible cell.
    let row = plain_row("abc文x", RowKind::RootLine { line_no: 1 });
    let marked = with_clip_marker(&row, 5);
    assert_eq!(marked.text, "abc …");
}

#[test]
fn clip_marker_clamps_highlight_spans_to_the_kept_prefix() {
    use crate::highlight::Group;
    let mut row = plain_row(
        "abcdefghij",
        RowKind::Body {
            line_no: 1,
            owner: vec![0],
        },
    );
    row.spans = vec![
        (1, 3, Group::Keyword),  // fully kept
        (3, 9, Group::String),   // crosses the boundary: clamped
        (8, 10, Group::Comment), // past the boundary: dropped
    ];
    let marked = with_clip_marker(&row, 6);
    assert_eq!(marked.text, "abcde…");
    assert_eq!(
        marked.spans,
        vec![(1, 3, Group::Keyword), (3, 5, Group::String)]
    );
    // The marked row still renders through `row_line`
    // without panicking on its span slicing.
    let line = row_line(&marked, false, &Theme::built_in());
    let rendered: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(rendered, "abcde…");
}

// ----- Editing fine-tuning: Shift+arrow selection -----

fn press_shift(m: &mut Model, code: KeyCode) {
    let quit = m.handle_key(KeyEvent::new(code, KeyModifiers::SHIFT));
    assert!(!quit, "shift+{code:?} must not quit");
}

#[test]
fn row_line_reverses_exactly_the_rows_selection_range() {
    use ratatui::style::Modifier;

    use crate::highlight::Group;

    let mut row = plain_row("hello world", RowKind::Edit { index: 0 });
    row.spans = vec![(0, 5, Group::Keyword)];
    row.reversed = Some((3, 8));
    let line = row_line(&row, false, &Theme::built_in());
    // The keyword run is cut at the overlay boundary,
    // and REVERSED covers exactly chars 3..8 — over
    // the styled run and the plain run alike.
    let runs: Vec<(&str, bool)> = line
        .spans
        .iter()
        .map(|s| {
            (
                s.content.as_ref(),
                s.style.add_modifier.contains(Modifier::REVERSED),
            )
        })
        .collect();
    assert_eq!(
        runs,
        vec![
            ("hel", false),
            ("lo", true),
            (" wo", true),
            ("rld", false),
        ]
    );
}

#[test]
fn row_line_selection_reversal_keeps_a_backgrounded_spans_background() {
    use ratatui::style::{Color, Modifier};

    use crate::highlight::Group;

    // A theme whose keyword style carries a background.
    let loaded_theme = crate::theme::load_from_str(
        "[highlight]\nkeyword = { color = \"dark-gray\", background = \"#1a1a2e\" }\n",
        None,
    );
    let mut row = plain_row(
        "hello world",
        RowKind::Body {
            line_no: 1,
            owner: vec![0],
        },
    );
    row.spans = vec![(0, 5, Group::Keyword)];
    let line = row_line(&row, true, &loaded_theme.theme);
    // The selected keyword run keeps its fg and bg, with
    // REVERSED added over them.
    let keyword = &line.spans[0];
    assert_eq!(keyword.content.as_ref(), "hello");
    assert_eq!(keyword.style.fg, Some(Color::DarkGray));
    assert_eq!(keyword.style.bg, Some(Color::Rgb(0x1a, 0x1a, 0x2e)));
    assert!(keyword.style.add_modifier.contains(Modifier::REVERSED));
}

#[test]
fn shift_arrows_extend_typing_replaces_and_save_is_byte_exact() {
    let (mut m, path) = temp_model("seltype", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // Select "fn" (the buffer cursor starts at (0,0)).
    press_shift(&mut m, KeyCode::Right);
    press_shift(&mut m, KeyCode::Right);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.selection_range(), Some(((0, 0), (0, 2))));
    assert!(!edit.dirty, "selecting is not a mutation");
    // The rendered edit row carries the overlay on
    // exactly those cells (prefix is 6 chars here).
    let edit_row = m
        .rows
        .iter()
        .find(|r| matches!(r.kind, RowKind::Edit { index: 0 }))
        .expect("the buffer's first row renders");
    assert_eq!(edit_row.reversed, Some((6, 8)));
    // Typing replaces the selection.
    press(&mut m, KeyCode::Char('F'));
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines[0].text, "F a() {");
    assert!(!edit.has_selection());
    // And the save lands byte-exact.
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"F a() {\n    x();\n}\n\nfn b() {\n    y();\n}\n"
    );
    // Save-and-stay continues on a FRESH buffer: the
    // selection does not survive the refresh.
    let edit = m.edit.as_ref().expect("still editing after save");
    assert!(!edit.has_selection());
    assert_eq!(m.status.as_deref(), Some("saved"));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn shift_down_selects_across_lines_and_backspace_deletes_the_range() {
    let (mut m, path) = temp_model("seldel", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // Shift+Down extends by a display row (no wrap in
    // this harness: a display row is a line) — the
    // selection covers line 0 and its line break.
    press_shift(&mut m, KeyCode::Down);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.selection_range(), Some(((0, 0), (1, 0))));
    // Backspace removes the whole range, not one char:
    // line 1's text becomes the buffer's first line.
    press(&mut m, KeyCode::Backspace);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines[0].text, "    x();");
    assert!(!edit.has_selection());
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"    x();\n}\n\nfn b() {\n    y();\n}\n"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

fn press_ctrl(m: &mut Model, code: KeyCode) {
    let quit = m.handle_key(KeyEvent::new(code, KeyModifiers::CONTROL));
    assert!(!quit, "ctrl+{code:?} must not quit");
}

fn press_ctrl_shift(m: &mut Model, code: KeyCode) {
    let quit = m.handle_key(KeyEvent::new(
        code,
        KeyModifiers::CONTROL | KeyModifiers::SHIFT,
    ));
    assert!(!quit, "ctrl+shift+{code:?} must not quit");
}

#[test]
fn ctrl_shift_arrows_select_words_ctrl_backspace_deletes_and_save_is_byte_exact() {
    let (mut m, path) = temp_model("wordops", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // Buffer line 0 is "fn a() {": Ctrl+Shift+Right
    // from its start selects exactly "fn".
    press_ctrl_shift(&mut m, KeyCode::Right);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.selection_range(), Some(((0, 0), (0, 2))));
    assert!(!edit.dirty, "word-selecting is not a mutation");
    // Plain Ctrl+Right collapses the selection and
    // moves by words: "a" ends at col 4.
    press_ctrl(&mut m, KeyCode::Right);
    let edit = m.edit.as_ref().unwrap();
    assert!(!edit.has_selection());
    assert_eq!((edit.cursor_line, edit.cursor_col), (0, 4));
    // Ctrl+Backspace (crossterm form: Backspace with
    // CONTROL) deletes back to the word-left target:
    // from just after "a" that is the word's start, so
    // exactly "a" goes.
    press_ctrl(&mut m, KeyCode::Backspace);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines[0].text, "fn () {");
    assert_eq!((edit.cursor_line, edit.cursor_col), (0, 3));
    assert!(edit.dirty);
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"fn () {\n    x();\n}\n\nfn b() {\n    y();\n}\n"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ----- Editing fine-tuning, item 3: mouse support -----

fn mouse(m: &mut Model, kind: MouseEventKind, column: u16, row: u16) {
    m.handle_mouse(MouseEvent {
        kind,
        column,
        row,
        modifiers: KeyModifiers::NONE,
    });
}

fn mouse_down(m: &mut Model, column: u16, row: u16) {
    mouse(m, MouseEventKind::Down(MouseButton::Left), column, row);
}

fn mouse_drag(m: &mut Model, column: u16, row: u16) {
    mouse(m, MouseEventKind::Drag(MouseButton::Left), column, row);
}

fn mouse_up(m: &mut Model, column: u16, row: u16) {
    mouse(m, MouseEventKind::Up(MouseButton::Left), column, row);
}

/// A chrome-off theme (border `none`, footer hints
/// off, no backgrounds): the pre-chrome-pass layout.
/// Tests that assert the old geometry run under it;
/// framed geometry has its own tests.
fn chrome_off_theme() -> LoadedTheme {
    crate::theme::load_from_str("[ui]\nborder = \"none\"\nfooter_hints = false\n", None)
}

/// Give the model a real viewport (the mouse handlers
/// read `area` / `term_size`): `w` columns at (0, `y`),
/// `h` rows tall. The pre-existing mouse tests were
/// written for the unframed layout, so this helper pins
/// the model to the chrome-off theme before rebuilding;
/// framed mouse tests set their viewport up themselves.
fn set_viewport(m: &mut Model, w: u16, h: u16, y: u16) {
    m.theme = chrome_off_theme().theme;
    m.term_size = (w, 42);
    m.area = Rect::new(0, y, w, h);
    m.rebuild();
}

/// `set_viewport` for the framed (default) theme: the
/// model keeps its built-in chrome.
fn set_viewport_framed(m: &mut Model, w: u16, h: u16, y: u16) {
    m.term_size = (w, 42);
    m.area = Rect::new(0, y, w, h);
    m.rebuild();
}

fn edit_cursor(m: &Model) -> (usize, usize) {
    let e = m.edit.as_ref().expect("in edit mode");
    (e.cursor_line, e.cursor_col)
}

#[test]
fn mouse_click_places_the_cursor_collapses_and_typing_lands_there() {
    let (mut m, path) = temp_model("mousetype", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    set_viewport(&mut m, 80, 24, 0);
    // A keyboard selection first: the click must collapse it.
    press_shift(&mut m, KeyCode::Right);
    press_shift(&mut m, KeyCode::Right);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (0, 2)))
    );
    // Buffer line 1 ("    x();") renders on row 2; its
    // 'x' sits at display col 12 (prefix 8 + 4 spaces).
    mouse_down(&mut m, 12, 2);
    mouse_up(&mut m, 12, 2);
    assert_eq!(edit_cursor(&m), (1, 4));
    assert!(!m.edit.as_ref().unwrap().has_selection());
    assert!(!m.edit.as_ref().unwrap().dirty, "a click is not a mutation");
    // Typing lands at the clicked position, and the
    // save is byte-exact.
    press(&mut m, KeyCode::Char('y'));
    assert_eq!(m.edit.as_ref().unwrap().lines[1].text, "    yx();");
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"fn a() {\n    yx();\n}\n\nfn b() {\n    y();\n}\n"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_presses_off_the_block_are_ignored_and_below_the_content_clamps_to_the_end() {
    let (mut m, path) = temp_model("mouseignore", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    set_viewport(&mut m, 80, 24, 0);
    mouse_down(&mut m, 12, 2);
    mouse_up(&mut m, 12, 2);
    assert_eq!(edit_cursor(&m), (1, 4));
    // The file header (row 0): ignored.
    mouse_down(&mut m, 6, 0);
    mouse_up(&mut m, 6, 0);
    assert_eq!(edit_cursor(&m), (1, 4));
    // The next section's title row: ignored — no fold
    // toggle, no cursor move (edit mode never folds).
    let b_row = m
        .rows
        .iter()
        .position(|r| matches!(&r.kind, RowKind::Section { head, .. } if *head == vec![1]))
        .expect("section b's title row is visible below the buffer");
    let rows_before = m.rows.len();
    mouse_down(&mut m, 6, b_row as u16);
    mouse_up(&mut m, 6, b_row as u16);
    assert_eq!(edit_cursor(&m), (1, 4));
    assert_eq!(m.rows.len(), rows_before);
    // The status line (the viewport's last row): ignored.
    mouse_down(&mut m, 6, 23);
    mouse_up(&mut m, 6, 23);
    assert_eq!(edit_cursor(&m), (1, 4));
    // Blank space below the last model row, inside the
    // viewport: clamps to the buffer's end (the
    // trailing blank line, index 3).
    mouse_down(&mut m, 6, 10);
    mouse_up(&mut m, 6, 10);
    assert_eq!(edit_cursor(&m), (3, 0));
    assert!(!m.edit.as_ref().unwrap().dirty);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_drag_selects_across_lines_and_release_ends_the_drag() {
    let (mut m, path) = temp_model("mousedrag", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    set_viewport(&mut m, 80, 24, 0);
    // Press at line 0's first cell (row 1, col 6), drag
    // into line 1 (row 2; col 10 is char 2 of it).
    mouse_down(&mut m, 6, 1);
    mouse_drag(&mut m, 10, 2);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (1, 2)))
    );
    // Dragging back shrinks the selection to the pointer.
    mouse_drag(&mut m, 7, 1);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (0, 1)))
    );
    mouse_up(&mut m, 7, 1);
    // A drag event with no press behind it does nothing.
    mouse_drag(&mut m, 12, 2);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (0, 1)))
    );
    let edit = m.edit.as_ref().unwrap();
    assert!(!edit.dirty, "dragging is selection state");
    assert_eq!(edit.version, 0);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_drag_across_a_wrap_boundary_selects_into_the_same_line() {
    let src = "fn abcdefghij() {\n    x();\n}\n";
    let (mut m, path) = temp_model("mousewrap", src);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // 16 columns: line 0 (18 chars, prefix 6) wraps
    // into segments [0,10) and [10,18) on two rows.
    set_viewport(&mut m, 16, 12, 0);
    let block = m
        .rows
        .iter()
        .position(|r| matches!(r.kind, RowKind::Edit { .. }))
        .expect("the edit block renders");
    mouse_down(&mut m, 6, block as u16);
    // The continuation row, 5 cells into the segment:
    // char 10 + 5 = 15 of the same logical line.
    mouse_drag(&mut m, 11, (block + 1) as u16);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (0, 15)))
    );
    mouse_up(&mut m, 11, (block + 1) as u16);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_double_click_selects_the_whole_edit_line() {
    let (mut m, path) = temp_model("mousedbl", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    set_viewport(&mut m, 80, 24, 0);
    click_at(&mut m, 9, 1);
    assert!(!m.edit.as_ref().unwrap().has_selection());
    click_at(&mut m, 10, 1);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (1, 0)))
    );
    press(&mut m, KeyCode::Backspace);
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "    x();");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_wheel_scrolls_the_edit_viewport_without_moving_the_cursor() {
    let src = format!("fn a() {{\n{}}}", "    x();\n".repeat(20));
    let (mut m, path) = temp_model("mousewheel", &src);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    set_viewport(&mut m, 80, 5, 0);
    m.scroll = 0; // edit entry left it at 1 (unit-height viewport then)
    mouse(&mut m, MouseEventKind::ScrollDown, 10, 2);
    assert_eq!(m.scroll, 3, "the wheel scrolls by display rows");
    assert_eq!(
        edit_cursor(&m),
        (0, 0),
        "the cursor does not follow the wheel"
    );
    assert!(!m.edit.as_ref().unwrap().has_selection());
    mouse(&mut m, MouseEventKind::ScrollUp, 10, 2);
    assert_eq!(m.scroll, 0);
    assert!(!m.edit.as_ref().unwrap().dirty);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn wheel_over_the_outline_scrolls_it_while_the_ai_panel_is_open() {
    // Many sections, so the outline has rows to scroll:
    // 20 functions at 3 lines each, no gaps.
    let mut src = String::new();
    for i in 0..20 {
        src.push_str(&format!("fn f{i}() {{\n    x();\n}}\n"));
    }
    let (mut m, path) = temp_model("panelwheel", &src);
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    // Chrome-off 24-row viewport, 16-row panel: the
    // outline occupies rows 0..8, the panel rows 8..24.
    assert_eq!(m.content_height(), 8, "test geometry: outline height");
    // A transcript tall enough to scroll (40 one-line
    // notices against a dozen visible rows), drawn once
    // so the panel's scroll arithmetic has its inputs.
    for i in 0..40 {
        m.ai.entries.push(AiEntry::Notice(format!("note {i:02}")));
    }
    let _ = draw_text(&mut m, 80, 24);
    // Wheel down over the panel until the transcript
    // sticks to its bottom (the state a live panel is
    // in after an answer), then draw the bottom frame.
    for _ in 0..30 {
        mouse(&mut m, MouseEventKind::ScrollDown, 10, 20);
    }
    let frame = draw_text(&mut m, 80, 24);
    let panel_before = frame[8..24].to_vec();
    assert!(
        panel_before.iter().any(|l| l.contains("note 39")),
        "the transcript starts at its bottom: {panel_before:?}"
    );
    // Wheel over the panel: the transcript scrolls up,
    // the outline does not move.
    mouse(&mut m, MouseEventKind::ScrollUp, 10, 20);
    assert_eq!(m.scroll, 0, "a panel wheel does not scroll the outline");
    let frame = draw_text(&mut m, 80, 24);
    assert_ne!(
        frame[8..24],
        panel_before[..],
        "a panel wheel scrolls the transcript"
    );
    let panel_scrolled = frame[8..24].to_vec();
    let outline_scrolled = frame[0..8].to_vec();
    // Wheel over the outline: the view scrolls, the
    // transcript does not, and the cursor stays put.
    let selected = m.selected;
    mouse(&mut m, MouseEventKind::ScrollDown, 10, 2);
    assert_eq!(m.scroll, 3, "the outline scrolls under the open panel");
    assert_eq!(m.selected, selected, "the cursor does not follow the wheel");
    let frame = draw_text(&mut m, 80, 24);
    assert_eq!(
        frame[8..24],
        panel_scrolled[..],
        "an outline wheel does not scroll the transcript"
    );
    assert_ne!(
        frame[0..8],
        outline_scrolled[..],
        "the outline's visible rows moved"
    );
    mouse(&mut m, MouseEventKind::ScrollUp, 10, 2);
    assert_eq!(m.scroll, 0, "the outline scrolls back up");
    let frame = draw_text(&mut m, 80, 24);
    assert_eq!(frame[8..24], panel_scrolled[..], "transcript still parked");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn wheel_over_the_outline_scrolls_it_while_the_ai_panel_is_open_framed() {
    // The same routing under the default framed theme
    // (the geometry a real terminal runs): 24 rows at
    // y=0 — border row 0, outline rows 1..6, panel rows
    // 6..22, footer row 22, border row 23.
    let mut src = String::new();
    for i in 0..20 {
        src.push_str(&format!("fn f{i}() {{\n    x();\n}}\n"));
    }
    let (mut m, path) = temp_model("panelwheelframed", &src);
    set_viewport_framed(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    assert_eq!(m.content_height(), 5, "test geometry: framed outline height");
    for i in 0..40 {
        m.ai.entries.push(AiEntry::Notice(format!("note {i:02}")));
    }
    let _ = draw_text(&mut m, 80, 24);
    for _ in 0..30 {
        mouse(&mut m, MouseEventKind::ScrollDown, 10, 20);
    }
    let frame = draw_text(&mut m, 80, 24);
    let panel_before = frame[6..22].to_vec();
    assert!(
        panel_before.iter().any(|l| l.contains("note 39")),
        "the transcript starts at its bottom: {panel_before:?}"
    );
    // Wheel over the outline (row 2, inside the border):
    // the view scrolls, the transcript does not.
    mouse(&mut m, MouseEventKind::ScrollDown, 10, 2);
    assert_eq!(m.scroll, 3, "the framed outline scrolls under the open panel");
    let frame = draw_text(&mut m, 80, 24);
    assert_eq!(
        frame[6..22],
        panel_before[..],
        "an outline wheel does not scroll the transcript (framed)"
    );
    mouse(&mut m, MouseEventKind::ScrollUp, 10, 2);
    assert_eq!(m.scroll, 0, "the framed outline scrolls back up");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn panel_open_wheel_ignores_frame_chrome() {
    let src = "fn f() {\n    x();\n}\n".repeat(20);
    let (mut m, path) = temp_model("panelwheelchrome", &src);
    set_viewport_framed(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    for i in 0..40 {
        m.ai.entries.push(AiEntry::Notice(format!("note {i:02}")));
    }
    let _ = draw_text(&mut m, 80, 24);
    mouse(&mut m, MouseEventKind::ScrollUp, 10, 12);
    let before = draw_text(&mut m, 80, 24);
    mouse(&mut m, MouseEventKind::ScrollDown, 10, 0);
    mouse(&mut m, MouseEventKind::ScrollDown, 0, 2);
    mouse(&mut m, MouseEventKind::ScrollDown, 10, 22);
    assert_eq!(draw_text(&mut m, 80, 24), before);
    std::fs::remove_file(path).expect("temp file is cleaned up");
}

#[test]
fn panel_open_wheel_reaches_the_whole_outline_when_panel_is_hidden() {
    let src = "fn f() {\n    x();\n}\n".repeat(20);
    let (mut m, path) = temp_model("panelwheelhidden", &src);
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    let _ = draw_text(&mut m, 80, 24);
    assert!(m.ai.outer_rect.is_some());

    // With only two content rows, the renderer gives both to the outline.
    let _ = draw_text(&mut m, 80, 2);
    mouse(&mut m, MouseEventKind::ScrollDown, 10, 1);
    assert_eq!(m.content_height(), 2);
    assert_eq!(m.scroll, 3);
    assert!(m.ai.outer_rect.is_none());
    std::fs::remove_file(path).expect("temp file is cleaned up");
}

#[test]
fn keyboard_paging_moves_each_panes_scrollbar_independently() {
    let src = "fn f() {\n    x();\n}\n".repeat(20);
    let (mut m, path) = temp_model("panepaging", &src);
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.input = "draft".into();
    m.ai.input_cursor = 5;
    for i in 0..20 {
        m.ai.entries.push(AiEntry::Notice(format!("note {i:02}")));
    }

    let before = draw_text(&mut m, 80, 24);
    let panel = m.ai.outer_rect.unwrap();
    let start = panel.y as usize + 1;
    let end = panel.bottom() as usize - 2;
    let track = |rows: &[String]| -> String {
        rows.iter().filter_map(|row| row.chars().last()).collect()
    };
    let outline_before = track(&before[..panel.y as usize]);
    let transcript_before = track(&before[start..end]);
    assert!(outline_before.contains('█') && outline_before.contains('│'));
    assert!(transcript_before.contains('█') && transcript_before.contains('│'));

    let selected = m.selected;
    m.handle_key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::ALT));
    assert_eq!(m.scroll, m.content_height());
    let paged_outline = draw_text(&mut m, 80, 24);
    assert_ne!(track(&paged_outline[..panel.y as usize]), outline_before);
    assert_eq!(&paged_outline[start..end], &before[start..end]);

    press(&mut m, KeyCode::PageDown);
    let paged_panel = draw_text(&mut m, 80, 24);
    assert_ne!(track(&paged_panel[start..end]), transcript_before);
    assert_eq!(
        &paged_panel[..panel.y as usize],
        &paged_outline[..panel.y as usize]
    );
    press(&mut m, KeyCode::PageUp);
    m.handle_key(KeyEvent::new(KeyCode::PageUp, KeyModifiers::ALT));
    assert_eq!(draw_text(&mut m, 80, 24), before);
    assert_eq!(m.selected, selected);
    assert_eq!(m.ai.input, "draft");
    assert_eq!(m.ai.input_cursor, 5);
    std::fs::remove_file(path).expect("temp file is cleaned up");
}

#[test]
fn wheel_routing_follows_the_drawn_panel_top_not_the_computed_one() {
    // Regression pin for Jojo's Windows report
    // (2026-12-11): the first routing recomputed the
    // outline/panel boundary from the terminal size and
    // the panel-height formula, and in his real layout
    // that boundary landed well above the drawn panel —
    // only the outline's top slice scrolled, and a wheel
    // at the bottom of the code view went to the
    // transcript, which sat at its bottom, so nothing
    // visibly moved. The routing must follow the panel's
    // DRAWN top (recorded at the last draw), whatever
    // the formula would say.
    let mut src = String::new();
    for i in 0..20 {
        src.push_str(&format!("fn f{i}() {{\n    x();\n}}\n"));
    }
    let (mut m, path) = temp_model("panelwheeldrawn", &src);
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    for i in 0..40 {
        m.ai.entries.push(AiEntry::Notice(format!("note {i:02}")));
    }
    let _ = draw_text(&mut m, 80, 24);
    // Drawn geometry (chrome-off, 24 rows): outline
    // rows 0..8, panel rows 8..24.
    let drawn_top = m.ai.outer_rect.expect("the panel was drawn").y;
    assert_eq!(drawn_top, 8, "test geometry: drawn panel top");
    for _ in 0..30 {
        mouse(&mut m, MouseEventKind::ScrollDown, 10, 20);
    }
    let frame = draw_text(&mut m, 80, 24);
    let panel_bottom = frame[8..24].to_vec();
    // Corrupt the formula's inputs: a 10-row terminal
    // height makes panel_rows() 5, so the computed
    // outline would run to row 19 — row 12 would be
    // "outline" by formula but is panel on screen.
    m.term_size = (80, 10);
    assert_eq!(m.panel_rows(), 5, "the formula now disagrees with the draw");
    mouse(&mut m, MouseEventKind::ScrollUp, 10, 12);
    assert_eq!(m.scroll, 0, "row 12 is drawn panel: the outline must not scroll");
    // Restore and redraw: the wheel went to the
    // transcript, which scrolled up off its bottom.
    m.term_size = (80, 42);
    let frame = draw_text(&mut m, 80, 24);
    assert_ne!(
        frame[8..24],
        panel_bottom[..],
        "row 12's wheel scrolled the transcript"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_drag_past_the_viewport_edge_auto_scrolls_one_row_per_event() {
    let src = format!("fn a() {{\n{}}}", "    x();\n".repeat(20));
    let (mut m, path) = temp_model("mouseedge", &src);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // A 5-row viewport at y=5; the status line takes
    // its last row, so 4 content rows are visible.
    set_viewport(&mut m, 80, 5, 5);
    // (Edit entry left the scroll at 1: its viewport
    // was unit-height at that point.)
    m.scroll = 0;
    // Press on the first buffer row (row index 1,
    // screen row 5 + 1).
    mouse_down(&mut m, 6, 6);
    assert_eq!(edit_cursor(&m), (0, 0));
    // Drag below the viewport: one row of scroll, and
    // the active end lands on the last visible buffer
    // row (row index 4 = buffer line 3).
    mouse_drag(&mut m, 6, 10);
    assert_eq!(m.scroll, 1);
    assert_eq!(
        m.edit.as_ref().unwrap().selection_range(),
        Some(((0, 0), (3, 0)))
    );
    // Drag above the viewport: scrolls back, and the
    // active end returns to the first visible buffer
    // row — the selection empties onto the anchor.
    mouse_drag(&mut m, 6, 4);
    assert_eq!(m.scroll, 0);
    assert_eq!(edit_cursor(&m), (0, 0));
    assert!(!m.edit.as_ref().unwrap().has_selection());
    mouse_up(&mut m, 6, 4);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn mouse_click_works_in_a_create_session() {
    let path =
        std::env::temp_dir().join(format!("gev-mouse-create-{}.rs", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let display = path.to_string_lossy().into_owned();
    let mut m = Model::create_session(display, LoadedTheme::built_in(), false);
    set_viewport(&mut m, 80, 24, 0);
    type_str(&mut m, "fn x() {}");
    // Click before 'x' (char 3 -> display col 9, row 1)
    // and type: the insertion lands at the click.
    mouse_down(&mut m, 9, 1);
    mouse_up(&mut m, 9, 1);
    assert_eq!(edit_cursor(&m), (0, 3));
    press(&mut m, KeyCode::Char('y'));
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "fn yx() {}");
    let _ = std::fs::remove_file(&path);
}

// ----- Editing fine-tuning, item 4: clipboard -----

#[test]
fn ctrl_c_copies_without_touching_the_buffer_dirty_state_or_selection() {
    let (mut m, path) = temp_model("clipcopy", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press_shift(&mut m, KeyCode::Right);
    press_shift(&mut m, KeyCode::Right);
    let before = m.edit.as_ref().unwrap();
    assert_eq!(before.selection_range(), Some(((0, 0), (0, 2))));
    assert!(!before.dirty);
    assert_eq!(before.version, 0);

    press_ctrl(&mut m, KeyCode::Char('c'));

    let edit = m.edit.as_ref().expect("Ctrl+C stays in edit mode");
    assert_eq!(edit.pending, None, "Ctrl+C must not start the discard flow");
    assert_eq!(edit.lines[0].text, "fn a() {");
    assert!(!edit.dirty);
    assert_eq!(edit.version, 0);
    assert_eq!(edit.selection_range(), Some(((0, 0), (0, 2))));
    assert_eq!(m.status.as_deref(), Some("copied 2 chars"));
    assert_eq!(
        m.take_clipboard_osc52().as_deref(),
        Some("\x1b]52;c;Zm4=\x07")
    );
    assert_eq!(m.take_clipboard_osc52(), None, "the payload is taken once");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn copy_and_cut_with_no_selection_are_status_noops() {
    let (mut m, path) = temp_model("clipnone", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    for code in [KeyCode::Char('c'), KeyCode::Char('x')] {
        press_ctrl(&mut m, code);
        let edit = m.edit.as_ref().unwrap();
        assert_eq!(edit.lines[0].text, "fn a() {");
        assert!(!edit.dirty);
        assert_eq!(edit.version, 0);
        assert_eq!(edit.pending, None);
        assert_eq!(m.status.as_deref(), Some("nothing selected"));
        assert_eq!(m.take_clipboard_osc52(), None);
    }
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn ctrl_x_cuts_with_one_bump_and_the_save_is_byte_exact() {
    let (mut m, path) = temp_model("clipcut", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press_shift(&mut m, KeyCode::Right);
    press_shift(&mut m, KeyCode::Right);

    press_ctrl(&mut m, KeyCode::Char('x'));

    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines[0].text, " a() {");
    assert!(edit.dirty);
    assert_eq!(edit.version, 1, "the cut is one mutation");
    assert!(!edit.has_selection());
    assert_eq!(m.status.as_deref(), Some("cut 2 chars"));
    assert_eq!(
        m.take_clipboard_osc52().as_deref(),
        Some("\x1b]52;c;Zm4=\x07")
    );
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b" a() {\n    x();\n}\n\nfn b() {\n    y();\n}\n"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn view_mode_esc_quits_and_ctrl_c_is_a_noop() {
    let mut m = two_root_model();
    let quit = m.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(!quit, "view-mode Ctrl+C no longer quits");
    assert!(
        !m.compact,
        "view-mode Ctrl+C must not reach the plain-c arm"
    );
    assert!(m.edit.is_none());
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(quit, "view-mode Esc quits like q");
}

#[test]
fn clipboard_keys_are_inert_while_a_reload_confirmation_is_pending() {
    let (mut m, path) = temp_model("clipreloadpending", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press_shift(&mut m, KeyCode::Right);
    press(&mut m, KeyCode::Char('x'));
    std::fs::write(&path, "fn ext() {\n    z();\n}\n").expect("external rewrite");
    press_ctrl_s(&mut m);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Reload)
    );
    let status = m.status.clone();
    for code in [KeyCode::Char('c'), KeyCode::Char('x')] {
        press_ctrl(&mut m, code);
        let edit = m.edit.as_ref().unwrap();
        assert_eq!(edit.pending, Some(crate::edit::Pending::Reload));
        assert_eq!(m.status, status, "an inert key must not dismiss the offer");
        assert!(edit.lines[0].text.starts_with('x'));
        assert_eq!(m.take_clipboard_osc52(), None);
    }
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn clipboard_keys_are_inert_while_a_discard_confirmation_is_pending() {
    let (mut m, path) = temp_model("clipdiscardpending", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('x'));
    press(&mut m, KeyCode::Esc);
    assert_eq!(
        m.edit.as_ref().unwrap().pending,
        Some(crate::edit::Pending::Discard)
    );
    for code in [KeyCode::Char('c'), KeyCode::Char('x')] {
        press_ctrl(&mut m, code);
        let edit = m.edit.as_ref().unwrap();
        assert_eq!(edit.pending, Some(crate::edit::Pending::Discard));
        assert!(edit.lines[0].text.starts_with('x'));
        assert_eq!(m.take_clipboard_osc52(), None);
    }
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn clipboard_works_the_same_in_a_create_session() {
    let (mut m, target, dir) = create_model("clipboard", "notes.txt");
    type_str(&mut m, "abc");
    press(&mut m, KeyCode::Home);
    press_shift(&mut m, KeyCode::Right);
    press_shift(&mut m, KeyCode::Right);
    press_ctrl(&mut m, KeyCode::Char('c'));
    assert_eq!(m.status.as_deref(), Some("copied 2 chars"));
    assert_eq!(
        m.take_clipboard_osc52().as_deref(),
        Some("\x1b]52;c;YWI=\x07")
    );
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "abc");
    press_ctrl(&mut m, KeyCode::Char('x'));
    assert_eq!(m.status.as_deref(), Some("cut 2 chars"));
    assert_eq!(
        m.take_clipboard_osc52().as_deref(),
        Some("\x1b]52;c;YWI=\x07")
    );
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "c");
    assert!(m.create);
    assert!(
        !target.exists(),
        "clipboard operations never write the file"
    );
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn bracketed_paste_event_text_is_inserted_as_text() {
    let (mut m, path) = temp_model("clippaste", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    m.handle_paste("X\r\nY");
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines[0].text, "X");
    assert_eq!(edit.lines[1].text, "Yfn a() {");
    assert!(edit.dirty);
    std::fs::remove_file(&path).expect("temp file is cleaned up");

    // Outside edit mode a paste event changes nothing.
    let mut view = two_root_model();
    let rows_before = view.rows.clone();
    view.handle_paste("ignored");
    assert_eq!(view.rows, rows_before);
    assert!(view.status.is_none());
}

// ----- Chrome pass stage 2: framed rendering + footer -----

fn line_text(line: &Line) -> String {
    line.spans.iter().map(|s| s.content.as_ref()).collect()
}

#[test]
fn desired_height_chrome_off_matches_the_old_formula_and_framed_adds_chrome() {
    let mut m = two_root_model(); // 4 rows, no status
    m.term_size = (80, 42);
    // Framed default: (4 - 1 header) + 2 border + 1 footer (hints on).
    assert_eq!(m.desired_height(), 6);
    // A status message reuses the footer row: no extra height.
    m.status = Some("saved".to_string());
    assert_eq!(m.desired_height(), 6);
    // Chrome-off: exactly the old formula.
    m.theme = chrome_off_theme().theme;
    assert_eq!(m.desired_height(), 5, "rows + 1 for the status");
    m.status = None;
    assert_eq!(m.desired_height(), 4, "rows, no status, no footer");
    // Chrome-off edit mode: EDIT_HINT still occupies its row.
    let (mut m, path) = temp_model("chromeheight", TWO_ROOT_SRC);
    m.theme = chrome_off_theme().theme;
    m.term_size = (80, 42);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert_eq!(m.status.as_deref(), Some(crate::edit::EDIT_HINT));
    let expected = (m.rows.len() as u16 + 1).min(m.cap());
    assert_eq!(m.desired_height(), expected);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn first_rendered_index_skips_the_header_only_when_framed_at_the_top() {
    let mut m = two_root_model();
    assert!(m.framed());
    m.scroll = 0;
    assert_eq!(m.first_rendered_index(), 1);
    m.scroll = 3;
    assert_eq!(m.first_rendered_index(), 3);
    m.theme = chrome_off_theme().theme;
    m.scroll = 0;
    assert_eq!(m.first_rendered_index(), 0);
    m.scroll = 3;
    assert_eq!(m.first_rendered_index(), 3);
}

#[test]
fn footer_view_badges_carry_the_position_indicator_right_aligned() {
    use ratatui::style::Color;
    let mut m = two_root_model();
    // Width 110: with the `m comments`, `/ find` and
    // `a ask` badges added, the nine view badges
    // total 90 cells, and at narrower widths the
    // position indicator no longer fits beside
    // them — it yields, by the footer's designed
    // overflow rule. The indicator's right-alignment
    // is what this test pins, so it runs at a width
    // where it fits.
    let line = m.footer_line(110);
    let text = line_text(&line);
    assert!(text.starts_with(" ←/→ fold "), "badges first: {text:?}");
    for badge in [" Enter edit ", " / find ", " a ask ", " Ctrl+S save ", " c compact ", " m comments ", " q quit "] {
        assert!(text.contains(badge), "badge {badge:?} in {text:?}");
    }
    assert!(text.ends_with("line 1 / 7"), "indicator last: {text:?}");
    assert_eq!(UnicodeWidthStr::width(text.as_str()), 110);
    // Badge styling: black on the accent colour. The
    // badge is three spans now (pad, key, label); with
    // no segment overrides all three carry that style.
    for (i, segment) in [" ", "←/→", " fold "].iter().enumerate() {
        let span = &line.spans[i];
        assert_eq!(span.content.as_ref(), *segment);
        assert_eq!(span.style.fg, Some(Color::Black));
        assert_eq!(span.style.bg, Some(Color::LightBlue));
    }
    // After navigating to b's title (source line 5) the
    // indicator follows the selection.
    select_section(&mut m, &[1]);
    let text = line_text(&m.footer_line(110));
    assert!(text.ends_with("line 5 / 7"), "indicator follows: {text:?}");
}

#[test]
fn footer_status_message_takes_the_footer_over_badges() {
    let mut m = two_root_model();
    m.status = Some("saved".to_string());
    let text = line_text(&m.footer_line(80));
    assert!(text.starts_with("saved"), "status first: {text:?}");
    assert!(!text.contains("fold"), "no badges under a message: {text:?}");
    assert!(text.ends_with("line 1 / 7"));
    assert_eq!(UnicodeWidthStr::width(text.as_str()), 80);
    // A narrow footer drops the indicator, not the status.
    let text = line_text(&m.footer_line(10));
    assert_eq!(text, "saved");
}

#[test]
fn footer_edit_badges_and_position_follow_the_buffer_cursor() {
    let (mut m, path) = temp_model("chromefooter", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    // Status is EDIT_HINT, which is the hint state, not
    // a message: the edit-mode badges show instead.
    let text = line_text(&m.footer_line(80));
    for badge in [" Ctrl+S save ", " Esc discard ", " Ctrl+C copy ", " Ctrl+X cut "] {
        assert!(text.contains(badge), "badge {badge:?} in {text:?}");
    }
    assert!(!text.contains("fold"));
    assert!(text.ends_with("line 1 / 7"), "cursor on line 1: {text:?}");
    press(&mut m, KeyCode::Down);
    let text = line_text(&m.footer_line(80));
    assert!(text.ends_with("line 2 / 7"), "cursor on line 2: {text:?}");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
    // Create session: the total is the buffer's line count.
    let (mut m, target, dir) = create_model("chromepos", "draft.rs");
    type_text(&mut m, "ab\ncd");
    let text = line_text(&m.footer_line(80));
    assert!(text.ends_with("line 2 / 2"), "create total: {text:?}");
    assert!(!target.exists());
    std::fs::remove_dir_all(&dir).expect("temp dir is cleaned up");
}

#[test]
fn footer_badges_with_no_hint_overrides_render_exactly_as_before() {
    // The chrome-pass equivalence, one level down:
    // with no hint_key / hint_label / hint_labels in
    // the theme, the segmented badges produce the same
    // text as the old single-string badges, and every
    // badge cell carries the one badge style.
    let m = two_root_model();
    // Width 110, as in the indicator test above: the
    // nine badges leave no room for the indicator
    // at 80 (or at 100, since the `a ask` badge).
    let line = m.footer_line(110);
    let text = line_text(&line);
    let old_badges = " ←/→ fold  Enter edit  / find  a ask  Ctrl+S save  c compact  m comments  t theme  q quit ";
    assert!(text.starts_with(old_badges), "badge text: {text:?}");
    assert!(text.ends_with("line 1 / 7"));
    assert_eq!(UnicodeWidthStr::width(text.as_str()), 110);
    let badge_style = ratatui::style::Style::default()
        .fg(ratatui::style::Color::Black)
        .bg(ratatui::style::Color::LightBlue);
    // Nine badges × three spans (pad, key, label), all
    // in the badge style; only the alignment pad and
    // the indicator are unstyled.
    let styled: Vec<_> = line
        .spans
        .iter()
        .filter(|s| s.style.bg == Some(ratatui::style::Color::LightBlue))
        .collect();
    assert_eq!(styled.len(), 27);
    assert!(styled.iter().all(|s| s.style == badge_style));
    // A model whose theme came from an empty file
    // (no overrides anywhere) renders the identical
    // line, spans included.
    let mut m2 = two_root_model();
    m2.theme = crate::theme::load_from_str("", None).theme;
    assert_eq!(m2.footer_line(110), line);
}

#[test]
fn footer_hint_segments_take_theme_styles_and_renamed_labels() {
    use ratatui::style::{Color, Modifier};
    let mut m = two_root_model();
    m.theme = crate::theme::load_from_str(
        "[ui]\nhint_key = { color = \"white\", bold = true }\nhint_label = \"red\"\n[ui.hint_labels]\nquit = \"exit\"\nfold = \"\"\n",
        None,
    )
    .theme;
    // Width 100, as in the indicator test above: the
    // eight badges leave no room for the indicator
    // at 80.
    let line = m.footer_line(100);
    let text = line_text(&line);
    // The renamed label shows; the hidden one is gone
    // (its key and padding remain).
    assert!(text.contains(" q exit "), "renamed quit: {text:?}");
    assert!(!text.contains("fold"), "fold label hidden: {text:?}");
    assert!(text.contains(" ←/→ "), "fold key stays: {text:?}");
    assert!(text.ends_with("line 1 / 7"));
    // The key segment: white + bold over the badge's
    // black-on-accent base (the bg survives the patch).
    let key = line
        .spans
        .iter()
        .find(|s| s.content.as_ref() == "Ctrl+S")
        .expect("the save key is its own span");
    assert_eq!(key.style.fg, Some(Color::White));
    assert_eq!(key.style.bg, Some(Color::LightBlue));
    assert!(key.style.add_modifier.contains(Modifier::BOLD));
    // The label segment: red, no bold.
    let label = line
        .spans
        .iter()
        .find(|s| s.content.as_ref() == " save ")
        .expect("the save label is its own span");
    assert_eq!(label.style.fg, Some(Color::Red));
    assert_eq!(label.style.bg, Some(Color::LightBlue));
    assert!(!label.style.add_modifier.contains(Modifier::BOLD));
    // The padding keeps the unpatched badge style.
    let pad = &line.spans[0];
    assert_eq!(pad.content.as_ref(), " ");
    assert_eq!(pad.style.fg, Some(Color::Black));
}

#[test]
fn footer_edit_hints_rename_by_the_same_ids() {
    let (mut m, path) = temp_model("hintrename", TWO_ROOT_SRC);
    m.theme = crate::theme::load_from_str(
        "[ui.hint_labels]\ndiscard = \"drop\"\n",
        None,
    )
    .theme;
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    let text = line_text(&m.footer_line(80));
    assert!(text.contains(" Esc drop "), "renamed discard: {text:?}");
    assert!(!text.contains("discard"));
    // Untouched hints keep their built-in labels.
    assert!(text.contains(" Ctrl+C copy "));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn footer_hint_ids_are_the_themes_known_ids() {
    // Every id the footer can render is one the theme
    // parser accepts in [ui.hint_labels] — the two
    // lists cannot drift apart silently.
    for &(id, _, _) in VIEW_HINTS.iter().chain(EDIT_HINTS.iter()) {
        assert!(crate::theme::HINT_IDS.contains(&id), "hint id {id}");
    }
}

#[test]
fn footer_hints_off_in_edit_mode_is_the_plain_edit_hint_line() {
    let (mut m, path) = temp_model("chromeplain", TWO_ROOT_SRC);
    m.theme = chrome_off_theme().theme;
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.has_footer_row(), "the plain hint still occupies a row");
    assert!(!m.footer_active(), "no message and hints off");
    assert_eq!(
        line_text(&m.footer_line(80)),
        crate::edit::EDIT_HINT,
        "exactly the pre-chrome status line, no indicator"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn framed_mouse_click_toggles_the_section_under_the_inset_and_ignores_chrome() {
    let mut m = two_root_model();
    set_viewport_framed(&mut m, 80, 24, 0);
    // Rows on screen: border/title row 0, a at 1, the
    // root line at 2, b at 3, footer at 22, bottom
    // border at 23.
    let rows_before = m.rows.len();
    for row in [0u16, 22, 23] {
        mouse_down(&mut m, 2, row);
        mouse_up(&mut m, 2, row);
        assert_eq!(m.rows.len(), rows_before, "click on chrome row {row} does nothing");
        assert!(m.expanded.is_empty());
    }
    // Clicking b's title (screen row 3) selects and expands it.
    mouse_down(&mut m, 2, 3);
    mouse_up(&mut m, 2, 3);
    assert_eq!(selected_section_head(&m), Some(vec![1]));
    assert!(m.expanded.contains(&vec![1]));
    assert!(m.rows.len() > rows_before, "b's body lines appear");
}

#[test]
fn framed_edit_mouse_click_maps_through_the_border_inset() {
    let (mut m, path) = temp_model("chromemouse", TWO_ROOT_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    set_viewport_framed(&mut m, 80, 24, 0);
    // The top border row is not content.
    mouse_down(&mut m, 13, 0);
    mouse_up(&mut m, 13, 0);
    assert_eq!(edit_cursor(&m), (0, 0));
    // Buffer line 1 renders on screen row 2 (content
    // starts at y=1 with row index 1); its 'x' is at
    // content col 12, i.e. screen col 13 with the inset.
    mouse_down(&mut m, 13, 2);
    mouse_up(&mut m, 13, 2);
    assert_eq!(edit_cursor(&m), (1, 4));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn row_line_accents_only_the_fold_marker_before_the_bar() {
    use ratatui::style::Color;
    let row = plain_row("1 ▶ | fn a() {", RowKind::Section { head: vec![0], depth: 1 });
    let line = row_line(&row, false, &Theme::built_in());
    let marker = line
        .spans
        .iter()
        .find(|s| s.content.as_ref() == "▶")
        .expect("the marker is its own run");
    assert_eq!(marker.style.fg, Some(Color::LightBlue));
    // A ▶ after the `|` is content, not a marker: no accent.
    let row = plain_row("1   | x ▶ y", RowKind::RootLine { line_no: 1 });
    let line = row_line(&row, false, &Theme::built_in());
    assert!(line
        .spans
        .iter()
        .all(|s| s.style.fg != Some(Color::LightBlue)));
}

#[test]
fn truncate_middle_keeps_both_ends() {
    assert_eq!(truncate_middle("short", 10), "short");
    assert_eq!(truncate_middle("abcdefghij", 5), "ab…ij");
    assert_eq!(truncate_middle("abcdefghij", 1), "…");
    assert_eq!(truncate_middle("abcdefghij", 0), "");
}

fn draw_text(m: &mut Model, w: u16, h: u16) -> Vec<String> {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("test terminal");
    terminal.draw(|f| draw(f, m)).expect("draw succeeds");
    let buffer = terminal.backend().buffer().clone();
    (0..h)
        .map(|y| {
            (0..w)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect()
}

#[test]
fn chrome_off_draw_is_the_legacy_frame() {
    let mut m = two_root_model();
    m.theme = chrome_off_theme().theme;
    let lines = draw_text(&mut m, 20, 4);
    assert_eq!(
        lines,
        vec!["two.rs", "1 ▶ | fn a() {", "4   |", "5 ▶ | fn b() {"]
    );
}

#[test]
fn framed_draw_puts_the_header_in_the_title_and_badges_in_the_footer() {
    let mut m = two_root_model();
    // Width 110 (was 100, was 80): the `m comments`
    // and `a ask` badges leave no room for the footer
    // position indicator at narrower framed widths —
    // it yields by design there.
    let lines = draw_text(&mut m, 110, 6);
    assert!(lines[0].starts_with('╭'), "rounded top border: {:?}", lines[0]);
    assert!(lines[0].contains("two.rs"), "header is the title: {:?}", lines[0]);
    assert!(lines[1].contains("1 ▶ | fn a() {"), "first content row: {:?}", lines[1]);
    assert!(
        !lines[1..4].iter().any(|l| l.contains("two.rs")),
        "the header is not also a content row"
    );
    assert!(lines[4].contains("←/→ fold"), "footer badges: {:?}", lines[4]);
    assert!(lines[4].contains("line 1 / 7"), "footer position: {:?}", lines[4]);
    assert!(lines[5].starts_with('╰'), "bottom border: {:?}", lines[5]);
}

// ------------------------------------------------
// AI ask panel (see `crate::ai`, docs/tui/AI.md).
// ------------------------------------------------

/// The production client resolves proxies from the
/// environment (ureq's default config), which is
/// correct in use — but it makes every localhost
/// stub test depend on the machine's ambient
/// HTTP_PROXY / HTTPS_PROXY / ALL_PROXY (and
/// NO_PROXY) settings: with a proxy configured,
/// requests to the stub can be routed to it and
/// reset (seen on Windows as `os error 10054`).
/// Scrub the variables once per test process,
/// before the first stub request, so the stub tests
/// are independent of the ambient configuration.
/// Nothing else in this suite reads the proxy
/// variables, and production proxy support is
/// untouched — this only changes what the tests'
/// own client calls see. (No restore: re-setting
/// the variables mid-run could catch a sibling
/// test's in-flight request; the scrubbed state is
/// the one every stub test wants.)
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

/// A scripted stub chat server: one canned
/// response per connection, in order. Returns the
/// base URL to configure the panel with. Stub I/O
/// errors panic with context (in the server
/// thread, so the message lands in the test's
/// captured output): no test cancels a live
/// ai_stub stream, so a failed accept/read/write
/// is always a real failure worth diagnosing, not
/// noise to swallow.
fn ai_stub(responses: Vec<String>) -> String {
    use std::io::{Read, Write};
    scrub_proxy_env();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for resp in responses {
            let (mut stream, _) = listener
                .accept()
                .expect("ai stub: accepting a connection");
            // Read the request: headers, then the
            // body per Content-Length.
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut body_at = None;
            while body_at.is_none() {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(p) =
                            buf.windows(4).position(|w| w == b"\r\n\r\n")
                        {
                            body_at = Some(p + 4);
                        }
                    }
                    Err(e) => panic!("ai stub: reading the request head: {e}"),
                }
            }
            if let Some(at) = body_at {
                let head = String::from_utf8_lossy(&buf[..at]).to_string();
                let len: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse().ok())
                    })
                    .unwrap_or(0);
                while buf.len() < at + len {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        Err(e) => panic!("ai stub: reading the request body: {e}"),
                    }
                }
            }
            stream
                .write_all(resp.as_bytes())
                .expect("ai stub: writing the scripted response");
            stream.flush().expect("ai stub: flushing the response");
        }
    });
    format!("http://{addr}/v1")
}

/// An SSE response carrying the given content
/// chunks, then [DONE].
fn ai_sse(contents: &[&str]) -> String {
    let mut body = String::new();
    for c in contents {
        let event = serde_json::json!({"choices": [{"delta": {"content": c}}]});
        body.push_str(&format!("data: {event}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

/// A keyless config pointed at the stub. The
/// policy is the `full` baseline: the established
/// panel tests assert the original assembly; the
/// folded policy has its own tests
/// (`open_ai_folded`).
fn ai_test_config(base_url: &str) -> ai::AiConfig {
    ai::AiConfig {
        provider_name: "stub".to_string(),
        base_url: base_url.to_string(),
        model: "stub/model".to_string(),
        api_key_env: String::new(),
        auth: ai::AuthMethod::None,
        credential: String::new(),
        system_prompt_extra: String::new(),
        context_policy: ai::ContextPolicy::Full,
        selection_block: None,
    }
}

/// Open the panel on `m` with the stub config and
/// the cursor's target, as `a` would after a
/// successful setup check.
fn open_ai(m: &mut Model, base_url: &str) {
    open_ai_with(m, base_url, ai::ContextPolicy::Full);
}

/// `open_ai` under the folded context policy.
fn open_ai_folded(m: &mut Model, base_url: &str) {
    open_ai_with(m, base_url, ai::ContextPolicy::Folded);
}

/// `open_ai` under the view context policy.
fn open_ai_view(m: &mut Model, base_url: &str) {
    open_ai_with(m, base_url, ai::ContextPolicy::View);
}

fn open_ai_with(m: &mut Model, base_url: &str, policy: ai::ContextPolicy) {
    let mut cfg = ai_test_config(base_url);
    cfg.context_policy = policy;
    m.ai.session.set_config(cfg);
    m.ai.providers = vec![ai::Provider {
        name: "stub".to_string(),
        base_url: base_url.to_string(),
        model: "stub/model".to_string(),
        api_key_env: String::new(),
        auth: ai::AuthMethod::None,
        credential: String::new(),
    }];
    m.ai.active_provider = 0;
    let (target, path) = m.ai_target();
    m.ai.target = Some(target);
    m.ai.target_path = path;
    m.ai.open = true;
}

/// Pump the event drain until the in-flight
/// request (and any NEED follow-ups) settles.
fn ai_wait_idle(m: &mut Model) {
    for _ in 0..500 {
        m.poll_ai_events();
        if !m.ai.streaming() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the AI request never finished");
}

fn ai_notices(m: &Model) -> Vec<String> {
    m.ai.entries
        .iter()
        .filter_map(|e| match e {
            AiEntry::Notice(s) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

fn ai_answers(m: &Model) -> Vec<String> {
    m.ai.entries
        .iter()
        .filter_map(|e| match e {
            AiEntry::Answer { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn ai_ask_runs_the_need_fetch_loop() {
    let url = ai_stub(vec![
        ai_sse(&["NEED: lines 1-2"]),
        ai_sse(&["Fetched answer."]),
    ]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.streaming(), "the send dispatched a request");
    ai_wait_idle(&mut m);
    // The fetch shows as a notice; the NEED reply
    // itself is not rendered as an answer.
    assert_eq!(
        ai_notices(&m),
        vec!["fetching lines 1–2 · +2 lines".to_string()]
    );
    assert_eq!(ai_answers(&m), vec!["Fetched answer.".to_string()]);
    // History: context question, the NEED reply,
    // the fetched chunk, the final answer.
    assert_eq!(m.ai.session.history().len(), 4);
    assert!(
        m.ai.session.history()[2]
            .content
            .starts_with("[gev fetched: lines 1–2]"),
        "fetched chunk in history: {}",
        m.ai.session.history()[2].content
    );
    assert_eq!(m.ai.session.history()[3].content, "Fetched answer.");
}

#[test]
fn ai_send_over_the_cap_warns_once_then_sends() {
    let url = ai_stub(vec![ai_sse(&["Big answer."])]);
    // A ~40k-char section: the assembled request
    // estimates well over the ~8k soft cap.
    let big = "x".repeat(40_000);
    let src = format!("fn a() {{\n    {big}\n}}\n");
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let sections = vec![Section::new("fn", "fn a() {", 1, 3)];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "big.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    let mut m = Model::new(finish(outline, lines));
    open_ai(&mut m, &url);
    // First Enter (empty input = the default
    // question) only warns: nothing is sent, no
    // question is recorded, the preview shows why.
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.session.cap_warned(), "the cap warning is armed");
    assert!(!m.ai.streaming(), "nothing was sent");
    assert!(m.ai.entries.is_empty(), "no question recorded yet");
    let preview = m.ai_preview();
    assert!(
        preview.contains("over the ~8k soft cap"),
        "preview shows the overage: {preview}"
    );
    // Second Enter sends anyway.
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.streaming(), "the second Enter sent");
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Big answer.".to_string()]);
}

/// `ai_stub`, but every request body the stub
/// receives is recorded (in order) for the
/// observability tests to compare against the
/// logged payload sidecars.
fn ai_stub_recording(
    responses: Vec<String>,
) -> (String, Arc<std::sync::Mutex<Vec<Vec<u8>>>>) {
    use std::io::{Read, Write};
    scrub_proxy_env();
    let bodies = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = bodies.clone();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for resp in responses {
            let (mut stream, _) = listener
                .accept()
                .expect("ai recording stub: accepting a connection");
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut body_at = None;
            while body_at.is_none() {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            body_at = Some(p + 4);
                        }
                    }
                    Err(e) => {
                        panic!("ai recording stub: reading the request head: {e}")
                    }
                }
            }
            if let Some(at) = body_at {
                let head = String::from_utf8_lossy(&buf[..at]).to_string();
                let len: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse().ok())
                    })
                    .unwrap_or(0);
                while buf.len() < at + len {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        Err(e) => {
                            panic!("ai recording stub: reading the request body: {e}")
                        }
                    }
                }
                lock_unpoisoned(&seen).push(buf[at..at + len].to_vec());
            }
            stream
                .write_all(resp.as_bytes())
                .expect("ai recording stub: writing the scripted response");
            stream
                .flush()
                .expect("ai recording stub: flushing the response");
        }
    });
    (format!("http://{addr}/v1"), bodies)
}

/// An SSE response from raw `data:` payloads (for
/// responses carrying reasoning and usage chunks,
/// which `ai_sse` does not build).
fn ai_sse_events(events: &[&str]) -> String {
    let mut body = String::new();
    for e in events {
        body.push_str(&format!("data: {e}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

/// A temp HOME whose ai.toml points at `base_url`
/// (keyless), for the logging tests: the panel is
/// opened through the real `a` path so the config
/// (and the logger) resolve exactly as in use.
/// Returns (home, log_dir); the caller holds
/// HOME_LOCK and restores the env.
fn ai_log_home(base_url: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "gev-ailog-{}-{}",
        std::process::id(),
        ailog::new_session_id()
    ));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("ai.toml"),
        format!("base_url = \"{base_url}\"\napi_key_env = \"\"\nmodel = \"stub/model\"\ncontext_policy = \"full\"\n"),
    )
    .unwrap();
    let log_dir = dir.join("logs");
    (dir, log_dir)
}

fn read_log_events(session_dir: &std::path::Path) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(session_dir.join("events.jsonl")).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn only_session_dir(log_dir: &std::path::Path) -> PathBuf {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(log_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(entries.len(), 1, "one session directory: {entries:?}");
    entries.remove(0)
}

/// PG3 in the editor: the session log carries the
/// panel session's own identity — the directory is
/// named with `session.id()`, every record is stamped
/// with it, the turn record numbers the session's
/// first turn — and closing the session (dropping the
/// model) terminates the log with session_end, last
/// and exactly once.
#[test]
fn ai_logging_carries_the_session_identity_and_ends_once() {
    let (url, _bodies) = ai_stub_recording(vec![ai_sse_events(&[
        r#"{"choices":[{"delta":{"content":"Answer."}}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#,
    ])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    drop(log_env);
    let session_id = m.ai.session.id().to_string();
    assert!(!session_id.is_empty());
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let session = only_session_dir(&log_dir);
    assert!(
        session.to_string_lossy().ends_with(&session_id),
        "log directory named with the session identity: {session:?}"
    );
    let events = read_log_events(&session);
    for event in &events {
        assert_eq!(event["session_id"], session_id, "record identity: {event}");
    }
    let turn_start = events.iter().find(|e| e["kind"] == "turn_start").unwrap();
    assert_eq!(turn_start["turn_id"], 1, "the log numbers the session's first turn");
    assert!(
        events.iter().all(|e| e["kind"] != "session_end"),
        "no session_end while the session is open"
    );
    // Session closure: dropping the model ends the
    // session; the log terminates with session_end.
    drop(m);
    let events = read_log_events(&session);
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds.last(), Some(&"session_end"), "session_end is last: {kinds:?}");
    assert_eq!(
        kinds.iter().filter(|k| **k == "session_end").count(),
        1,
        "session_end exactly once: {kinds:?}"
    );
}

#[test]
fn ai_logging_records_a_need_round_verbatim() {
    let usage1 = serde_json::json!({
        "prompt_tokens": 100, "completion_tokens": 5, "cost": 0.001,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens_details": {"reasoning_tokens": 3}
    });
    let usage2 = serde_json::json!({
        "prompt_tokens": 150, "completion_tokens": 10, "cost": 0.002,
        "prompt_tokens_details": {"cached_tokens": 50}
    });
    let (url, bodies) = ai_stub_recording(vec![
        ai_sse_events(&[
            r#"{"choices":[{"delta":{"reasoning":"checking"}}]}"#,
            r#"{"choices":[{"delta":{"content":"NEED: lines 1-2"}}]}"#,
            &format!(r#"{{"choices":[],"usage":{usage1}}}"#),
        ]),
        ai_sse_events(&[
            r#"{"choices":[{"delta":{"content":"Fetched answer."}}]}"#,
            &format!(r#"{{"choices":[],"usage":{usage2}}}"#),
        ]),
    ]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    // The logger exists now; the env has done its
    // job — restore it early by dropping the guards
    // (dropped guards also restore on panic, so a
    // failing test cannot leak the env into others).
    drop(home_env);
    drop(log_env);
    assert!(m.ai.session.logger().is_some(), "logging configured → logger created");
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.starts_with("research logging on → ")),
        "the open announced logging: {:?}",
        ai_notices(&m)
    );
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Fetched answer.".to_string()]);

    let session = only_session_dir(&log_dir);
    let events = read_log_events(&session);
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        [
            "session_start",
            "turn_start",
            "request_start",
            "request_end",
            "retrieval",
            "request_start",
            "request_end",
            "turn_end"
        ],
        "the NEED round is fully recorded, in order"
    );
    // session_start: effective config, no key.
    let start = &events[0];
    assert_eq!(start["provider"], "default");
    assert_eq!(start["model"], "stub/model");
    assert_eq!(start["key_present"], false);
    assert_eq!(start["file"]["language"], "rust");
    assert_eq!(start["context_policy"], "full");
    // turn_start: the original question, the target.
    assert_eq!(events[1]["question"], "What does a do?");
    assert_eq!(events[1]["target"]["kind"], "section");
    // The logged request bodies are byte-identical
    // to what the stub received.
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 2, "two API requests");
    for (i, rid) in [(0, 1), (1, 2)] {
        let sidecar =
            std::fs::read(session.join(format!("payloads/t1-r{rid}-request.json"))).unwrap();
        assert_eq!(sidecar, bodies[i], "request {rid} sidecar == wire bytes");
        let ev = &events[2 + i * 3];
        assert_eq!(ev["bytes"], bodies[i].len());
        assert_eq!(ev["sha256"], ailog::sha256_hex(&bodies[i]));
    }
    // request_end: status, timings, verbatim usage.
    let end1 = &events[3];
    assert_eq!(end1["outcome"], "completed");
    assert_eq!(end1["status"], 200);
    assert!(end1["duration_ms"].is_number());
    assert!(end1["time_to_first_token_ms"].is_number());
    assert_eq!(end1["usage"], usage1, "usage recorded verbatim");
    // The NEED response sidecar: full reply +
    // reasoning + the raw NEED line.
    let resp1: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(session.join("payloads/t1-r1-response.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(resp1["content"], "NEED: lines 1-2");
    assert_eq!(resp1["reasoning"], "checking");
    assert_eq!(resp1["need"], "NEED: lines 1-2");
    // The retrieval: the sidecar is exactly the
    // text appended to the conversation.
    let ret = &events[4];
    assert_eq!(ret["need"]["kind"], "lines");
    assert_eq!(ret["need"]["argument"], "1-2");
    assert_eq!(ret["need"]["raw"], "NEED: lines 1-2");
    assert_eq!(ret["request_id"], 1);
    assert_eq!(ret["lines"], 2);
    let fetched = std::fs::read_to_string(session.join("payloads/t1-ret1-result.txt")).unwrap();
    assert_eq!(fetched, m.ai.session.history()[2].content, "retrieval sidecar == appended text");
    // turn_end aggregates equal the sums of the
    // two requests' usage.
    let turn = &events[7];
    assert_eq!(turn["outcome"], "answered");
    assert_eq!(turn["requests"], 2);
    assert_eq!(turn["need_rounds"], 1);
    assert_eq!(turn["usage"]["input_tokens"], 250);
    assert_eq!(turn["usage"]["output_tokens"], 15);
    assert_eq!(turn["usage"]["cache_read_tokens"], 90);
    assert_eq!(turn["usage"]["reasoning_tokens"], 3);
    assert!((turn["usage"]["cost"].as_f64().unwrap() - 0.003).abs() < 1e-9);
    assert_eq!(turn["fetched_lines"], 2);
    // session_end lands when the model (and its
    // logger) is dropped.
    drop(m);
    let events = read_log_events(&session);
    let last = events.last().unwrap();
    assert_eq!(last["kind"], "session_end");
    assert_eq!(last["turns"], 1);
    assert_eq!(last["requests"], 2);
    assert_eq!(last["log_errors"], 0);
    std::fs::remove_dir_all(&home).ok();
}

#[test]
fn ai_logging_off_by_default_creates_nothing() {
    let url = ai_stub(vec![ai_sse(&["Plain answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, _log_dir) = ai_log_home(&url);
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let _log_env = EnvRestore::remove("GEV_AI_LOG_DIR");
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    assert!(m.ai.session.logger().is_none(), "no log config → no logger");
    assert!(
        !ai_notices(&m).iter().any(|n| n.contains("research logging")),
        "no logging notice: {:?}",
        ai_notices(&m)
    );
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Plain answer.".to_string()]);
    // Nothing but the config directory exists in
    // the temp HOME: no session dirs anywhere.
    let names: Vec<String> = std::fs::read_dir(&home)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, [".config".to_string()]);
    std::fs::remove_dir_all(&home).ok();
}

#[test]
fn ai_logging_records_a_cancelled_turn() {
    use std::io::{Read, Write};
    // A slow drip: one token, a long pause, then
    // the rest — cancelling mid-stream is the
    // point. (Own listener, not ai_stub — so the
    // proxy scrub is called explicitly.)
    scrub_proxy_env();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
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
        std::thread::sleep(std::time::Duration::from_secs(3));
        let _ = stream.write_all(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\ndata: [DONE]\n\n",
        );
        let _ = stream.flush();
    });
    let url = format!("http://{addr}/v1");
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    drop(log_env);
    assert!(m.ai.session.logger().is_some());
    m.ai.input = "Slow question?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    // Wait for the first token to land in the
    // transcript, then cancel with Esc.
    for _ in 0..500 {
        m.poll_ai_events();
        if ai_answers(&m).iter().any(|a| a.contains("one")) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(m.ai.streaming(), "the drip is still streaming");
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the request");
    let session = only_session_dir(&log_dir);
    let events = read_log_events(&session);
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        ["session_start", "turn_start", "request_start", "request_end", "turn_end"],
        "a cancelled turn still closes its records"
    );
    assert_eq!(events[3]["outcome"], "cancelled");
    assert!(events[3]["time_to_first_token_ms"].is_number());
    assert_eq!(events[4]["outcome"], "cancelled");
    let resp: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(session.join("payloads/t1-r1-response.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(resp["partial"], true, "the partial response is marked");
    assert_eq!(resp["content"], "one", "what arrived is what is recorded");
    std::fs::remove_dir_all(&home).ok();
}

#[test]
fn ai_open_without_a_key_opens_with_the_setup_notice() {
    // A temp HOME whose ai.toml names an env var
    // that is not set: `a` opens the panel anyway —
    // the provider switcher must stay reachable —
    // with the setup notice inside it, and sending
    // is what refuses.
    let dir = std::env::temp_dir().join(format!("gev-ai-nokey-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("ai.toml"),
        "api_key_env = \"GEV_TEST_KEY_NEVER_SET\"\n",
    )
    .unwrap();
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    assert!(m.ai.open, "the panel opens");
    let notices: Vec<&str> = m
        .ai
        .entries
        .iter()
        .filter_map(|e| match e {
            AiEntry::Notice(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    // A6g completion: the setup notice is joined
    // by the conversion offer (an Env provider
    // whose variable is missing is offered Stored
    // — an explicit choice, never a prompt).
    assert_eq!(notices.len(), 2, "setup notice + conversion offer: {notices:?}");
    assert!(
        notices[1].contains("switch this provider to a stored key"),
        "the second notice is the conversion offer: {}",
        notices[1]
    );
    assert!(
        notices[0].contains("GEV_TEST_KEY_NEVER_SET"),
        "the notice names the env var: {}",
        notices[0]
    );
    assert!(
        notices[0].contains("ai.toml"),
        "the notice names the config file: {}",
        notices[0]
    );
    // Enter (a send attempt) refuses: nothing
    // streams, no history is recorded, and the
    // refusal lands as another notice.
    press(&mut m, KeyCode::Enter);
    assert!(!m.ai.streaming(), "nothing was sent");
    assert!(m.ai.session.history().is_empty(), "no question recorded");
    assert_eq!(
        m.ai
            .entries
            .iter()
            .filter(|e| matches!(e, AiEntry::Notice(_)))
            .count(),
        3,
        "the send refusal follows the setup notice and the conversion offer"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a6d_stored_provider_opens_with_the_store_notice_and_send_refuses() {
    // A6d: a `stored` provider's key comes from the
    // gevcard credential store. The panel opens (the
    // switcher stays reachable), the setup notice
    // names the credential and the store — never an
    // env var — and sending refuses as
    // store-unavailable: the question never goes
    // out keyless.
    //
    // Fixture note (A6g completion follow-up 2):
    // the store here is GENUINELY unavailable —
    // the [gevcard] policy names a bogus storage
    // value, a policy error. The original fixture
    // had no [gevcard] table at all; that state is
    // `auto` with no backend chosen yet, which the
    // completion flow treats as not-yet-set-up
    // (nothing has ever been stored) and answers
    // with the automatic key prompt, so it no
    // longer characterizes an unavailable store.
    let dir = std::env::temp_dir().join(format!("gev-ai-stored-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("ai.toml"),
        "[[providers]]\nname = \"Vault\"\nbase_url = \"https://vault.example/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n\n[gevcard]\nstorage = \"bogus\"\n",
    )
    .unwrap();
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    assert!(m.ai.open, "the panel opens");
    let notices: Vec<String> =
        m.ai.entries
            .iter()
            .filter_map(|e| match e {
                AiEntry::Notice(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
    // A6g completion: the setup notice is joined
    // by the provider-driven check's own report —
    // the store class named as itself, and (the
    // point of the class split) NO key prompt
    // opened for it. The bogus policy is surfaced
    // first, at store installation.
    assert_eq!(
        notices.len(),
        3,
        "policy error + setup notice + store-class report: {notices:?}"
    );
    assert!(
        notices[0].contains("ai.toml"),
        "the policy error is surfaced at open: {}",
        notices[0]
    );
    assert!(
        notices[2].contains("the credential store isn't available"),
        "the store class is reported distinctly: {}",
        notices[2]
    );
    assert!(
        notices[1].contains("vault-main"),
        "the notice names the credential reference: {}",
        notices[1]
    );
    assert!(
        notices[1].contains("gevcard credential store"),
        "the notice names the store: {}",
        notices[1]
    );
    assert!(
        !notices[1].contains("in your shell"),
        "a stored provider is never told to set an env var: {}",
        notices[1]
    );
    assert!(
        m.ai.credential_form.is_none(),
        "a genuinely unavailable store never prompts for a key"
    );
    // Enter refuses with the store wording: nothing
    // streams, no history is recorded.
    press(&mut m, KeyCode::Enter);
    assert!(!m.ai.streaming(), "nothing was sent");
    assert!(m.ai.session.history().is_empty(), "no question recorded");
    let notices: Vec<String> =
        m.ai.entries
            .iter()
            .filter_map(|e| match e {
                AiEntry::Notice(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
    assert_eq!(
        notices.len(),
        4,
        "the refusal follows the three open notices: {notices:?}"
    );
    assert!(
        notices[3].contains("stored credential (vault-main)"),
        "the refusal names the stored credential: {}",
        notices[3]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a6d_rejected_provider_is_surfaced_at_open() {
    // A6d: an entry with an explicitly invalid auth
    // value is rejected by the loader and the
    // rejection is a notice in the panel — the
    // provider never just silently vanishes from
    // the switcher, and no method is derived for it.
    let dir = std::env::temp_dir().join(format!("gev-ai-badauth-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("ai.toml"),
        "[[providers]]\nname = \"Broken\"\nbase_url = \"https://broken.example/v1\"\nauth = \"bogus\"\nmodel = \"b/1\"\n[[providers]]\nname = \"Local\"\nbase_url = \"http://localhost:11434/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n",
    )
    .unwrap();
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    assert!(m.ai.open, "the panel opens");
    assert_eq!(
        m.ai.providers.len(),
        1,
        "only the valid provider loads: {:?}",
        m.ai.providers
    );
    assert_eq!(m.ai.providers[0].name, "Local");
    let notices: Vec<String> =
        m.ai.entries
            .iter()
            .filter_map(|e| match e {
                AiEntry::Notice(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
    assert_eq!(notices.len(), 1, "one rejection notice: {notices:?}");
    assert!(
        notices[0].contains("provider \"Broken\""),
        "the notice names the rejected provider: {}",
        notices[0]
    );
    assert!(
        notices[0].contains("unrecognized auth value \"bogus\""),
        "the notice names the bad value: {}",
        notices[0]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------
// The rejected-selected-provider line: first the
// pre-A6e characterization (4906606, Jojo's
// verification requirement), then the A6d
// follow-up correction (Jojo's order).
//
// As characterized against the unmodified
// implementation: when the EXPLICITLY SELECTED
// provider was the one the loader rejected for an
// invalid authentication definition, resolution
// fell through (state pick → config selector →
// first entry → built-in default) and the panel
// applied the substitute — in scenario A a send
// actually transmitted to the substitute's
// endpoint; in scenario C the substitute was the
// built-in OpenRouter default, an endpoint in no
// user configuration. Only the rejection was
// noticed; the substitution never was.
//
// The correction (engine-level, in
// `AiProviders::resolve` + `Session::send`): a
// rejected explicit selection BLOCKS — no
// fall-through, no transmission to any endpoint —
// until the definition is repaired or the user
// explicitly selects another provider. A selection
// absent for any other reason (deleted, renamed)
// keeps the fallthrough and gains a substitution
// notice. The tests below pin the corrected
// behavior; each records the original observation
// it replaces.
// ------------------------------------------------

#[test]
fn a6d_fix_rejected_state_pick_blocks_the_send_and_a_switch_lifts_it() {
    // Scenario A, flipped. The state pick names
    // "Broken"; Broken's entry carries an
    // unrecognized `auth` value and is rejected at
    // load. As characterized, "Local" became active
    // and a send transmitted to Local's endpoint
    // (the recording stub received it, carrying
    // Local's model). Now the session's config is
    // the blocked stand-in — it names Broken and
    // targets nothing — the send refuses in the
    // engine, and the stub receives NOTHING. The
    // block lifts when the user explicitly switches
    // to Local in the dropdown; only then does a
    // send go out, to the provider just chosen.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Chosen answer."])]);
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = format!(
        "[[providers]]\nname = \"Broken\"\nbase_url = \"https://broken.example/v1\"\nauth = \"bogus\"\nmodel = \"b/1\"\n\
         [[providers]]\nname = \"Local\"\nbase_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"l/1\"\n"
    );
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Broken".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, mut m) = a6a_open_panel("fix-pick", Some(&text), &state);
    // The rejected entry never loads; Local is the
    // whole working list (a display matter — the
    // transmission invariant is the config's).
    assert_eq!(m.ai.providers.len(), 1, "{:?}", m.ai.providers);
    assert_eq!(m.ai.providers[0].name, "Local");
    assert_eq!(m.ai.active_provider, 0);
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Broken");
    assert_eq!(cfg.base_url, "", "the blocked config targets nothing");
    let block = cfg
        .selection_block
        .as_ref()
        .expect("the resolution carries the block");
    assert_eq!(block.provider_name, "Broken");
    assert!(
        block.reason.contains("unrecognized auth value \"bogus\""),
        "the block names the cause: {}",
        block.reason
    );
    // Two notices: the rejection itself, then the
    // block. Nothing names a substitute as active.
    let notices = ai_notices(&m);
    assert_eq!(notices.len(), 2, "rejection + block: {notices:?}");
    assert!(
        notices[0].contains("provider \"Broken\"") && notices[0].contains("the entry was ignored"),
        "the rejection is noticed: {}",
        notices[0]
    );
    assert!(
        notices[1].contains("sending is blocked") && notices[1].contains("\"Broken\""),
        "the block is noticed: {}",
        notices[1]
    );
    assert!(
        !notices.iter().any(|n| n.contains("is active instead")),
        "no substitution is presented as active: {notices:?}"
    );
    // The stale pick is untouched by the open.
    assert_eq!(m.state_ai.provider.as_deref(), Some("Broken"));
    // A send refuses — and nothing reaches the stub
    // at the substitute's endpoint.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 0, "no request left the machine");
    }
    assert!(ai_answers(&m).is_empty(), "no answer arrived");
    assert!(
        m.ai.session.history_is_empty(),
        "a refused send records no turn"
    );
    let notices = ai_notices(&m);
    assert_eq!(notices.len(), 3, "the refusal is noticed too: {notices:?}");
    assert!(
        notices[2].contains("sending is blocked") && notices[2].contains("\"Broken\""),
        "the refusal names the cause: {}",
        notices[2]
    );
    // Lift (b): the user explicitly switches to
    // Local in the dropdown. (The model cache is
    // pre-seeded so opening the switcher does not
    // fire a /models fetch at the stub.)
    m.ai.models_cache
        .push(("Local".to_string(), Ok(Vec::new())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(m.ai.dropdown.is_some(), "the switcher opens while blocked");
    press(&mut m, KeyCode::Enter);
    assert_eq!(m.state_ai.provider.as_deref(), Some("Local"));
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Local");
    assert_eq!(cfg.base_url, url);
    assert!(cfg.selection_block.is_none(), "the switch lifted the block");
    // The switcher stays open on the provider's row
    // after a switch; close it before asking.
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.dropdown.is_none());
    // Now the send goes out — to Local, the provider
    // the user just explicitly selected.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 1, "exactly one request left the machine");
        let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
        assert_eq!(body["model"], "l/1", "the chosen provider's model was used");
    }
    assert_eq!(ai_answers(&m), vec!["Chosen answer.".to_string()]);
}

/// A7f.2 W1 fixture: a temp HOME whose ai.toml
/// holds the given text; the state file starts as
/// `attach_text`; the model attaches state from
/// that file (its process-start slice). Returns
/// the home, the model (NOT yet opened), and the
/// state path — the test then rewrites the state
/// file (and ai.toml, via the home) as "process B"
/// before opening the panel.
fn a7f2_panel(
    tag: &str,
    ai_toml: &str,
    attach_text: &str,
) -> (ConfigHome, Model, std::path::PathBuf) {
    let home = ConfigHome::new(tag);
    home.write_ai_toml(ai_toml);
    let state_path = home.config_dir().join("state.toml");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    std::fs::write(&state_path, attach_text).unwrap();
    let mut m = two_root_model();
    m.attach_state(
        Some(state_path.clone()),
        crate::state::load_from_path(&state_path),
        false,
    );
    (home, m, state_path)
}

const A7F2_ALPHA_TOML: &str = "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n";
const A7F2_TWIN_STATE_ENTRY: &str = "\n[[ai_providers]]\nname = \"Twin\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"twin/m\"\n";
const A7F2_TWIN_BLOCK: &str = "\n[[ai_blocked]]\nname = \"Twin\"\nreason = \"provider \\\"Twin\\\" was removed\"\n";

/// A7f.2, W1 shape (a): the selected provider was
/// STATE-defined; process B removes it (definition
/// deleted, block recorded) after this process
/// attached. At re-open the reconcile adopts B's
/// state: Twin is not resurrected in the provider
/// list, resolution returns the blocked stand-in,
/// and a later flush writes none of it back.
#[test]
fn a7f2_reopen_adopts_a_state_defined_providers_removal_and_block() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m, state_path) = a7f2_panel(
        "a7f2-w1-state",
        A7F2_ALPHA_TOML,
        &format!("ai_provider = \"Twin\"\n{A7F2_TWIN_STATE_ENTRY}"),
    );
    assert_eq!(m.state_ai.providers.len(), 1, "attach-time slice holds Twin");
    // Process B removes Twin: definition deleted,
    // block recorded; the pick still names it.
    std::fs::write(
        &state_path,
        format!("ai_provider = \"Twin\"\n{A7F2_TWIN_BLOCK}"),
    )
    .unwrap();
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    assert!(
        !m.ai.providers.iter().any(|p| p.name == "Twin"),
        "the removed provider is not resurrected in the list: {:?}",
        m.ai.providers.iter().map(|p| &p.name).collect::<Vec<_>>()
    );
    assert!(
        m.state_ai.providers.is_empty(),
        "the working slice adopted the removal"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Twin");
    assert!(
        cfg.selection_block.is_some(),
        "resolution is the blocked stand-in, not the removed provider"
    );
    assert!(cfg.base_url.is_empty(), "the stand-in has no endpoint");
    // Nothing is written back: the exit flush
    // derives no providers op from the adopted
    // slice, so B's file stands byte-for-byte in
    // the respects that matter.
    m.flush_state_on_exit();
    let text = std::fs::read_to_string(&state_path).unwrap();
    assert!(
        !text.contains("[[ai_providers]]"),
        "the removal was not written back:\n{text}"
    );
    assert!(text.contains("[[ai_blocked]]"), "the block stands:\n{text}");
}

/// A7f.2, W1 shape (b): the selected provider was
/// FILE-defined with a state twin; process B
/// removes the file definition and records the
/// block (the state definition stands — the
/// NameVacated shape). This process's stale slice
/// holds the twin with NO block, so without the
/// reconcile the twin would resolve unblocked —
/// the promoted-twin scenario. At re-open the
/// adopted block makes resolution the stand-in.
#[test]
fn a7f2_reopen_adopts_the_block_on_a_promoted_twin() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let twin_toml = format!(
        "{A7F2_ALPHA_TOML}\n[[providers]]\nname = \"Twin\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"twin/m\"\n"
    );
    let (home, mut m, state_path) = a7f2_panel(
        "a7f2-w1-twin",
        &twin_toml,
        &format!("ai_provider = \"Twin\"\n{A7F2_TWIN_STATE_ENTRY}"),
    );
    assert!(
        m.state_ai.blocked.is_empty(),
        "the attach-time slice has no block — that is the window"
    );
    // Process B removes Twin's file definition and
    // records the block in state; the state twin
    // definition stands.
    home.write_ai_toml(A7F2_ALPHA_TOML);
    std::fs::write(
        &state_path,
        format!("ai_provider = \"Twin\"\n{A7F2_TWIN_STATE_ENTRY}{A7F2_TWIN_BLOCK}"),
    )
    .unwrap();
    m.open_ai_panel();
    assert!(
        m.ai.providers.iter().any(|p| p.name == "Twin"),
        "the state twin still stands in the list"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Twin");
    assert!(
        cfg.selection_block.is_some(),
        "the twin resolves BLOCKED under the adopted block, not unblocked"
    );
    assert!(cfg.base_url.is_empty(), "the stand-in has no endpoint");
    assert_eq!(m.state_ai.blocked.len(), 1, "the block was adopted");
}

/// A7f.2 intent preservation: A's unlanded pick
/// and model override (authored in memory, never
/// flushed) survive the open-time reload, win
/// their fields against B's on-disk values, and
/// land afterwards through the ordinary flush —
/// while B's own landed change (a new fallback
/// provider) is adopted and never clobbered.
#[test]
fn a7f2_reopen_preserves_unlanded_intent_and_adopts_foreign_changes() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let alpha_beta_toml = format!(
        "{A7F2_ALPHA_TOML}\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n"
    );
    let (_home, mut m, state_path) = a7f2_panel(
        "a7f2-intent",
        &alpha_beta_toml,
        "ai_provider = \"Alpha\"\n",
    );
    // A's unlanded intent: a pick and a model
    // override, authored in memory only.
    m.state_ai.provider = Some("Beta".to_string());
    m.state_ai.set_model("Beta", "beta/model-x");
    // B lands its own change: a fallback provider
    // in state; its on-disk pick stays Alpha.
    std::fs::write(
        &state_path,
        "ai_provider = \"Alpha\"\n\n[[ai_providers]]\nname = \"Gamma\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"g/1\"\n",
    )
    .unwrap();
    m.open_ai_panel();
    // Intent re-applied over the adopted slice;
    // B's provider adopted alongside.
    assert_eq!(
        m.state_ai.provider.as_deref(),
        Some("Beta"),
        "the unlanded pick wins its field"
    );
    assert_eq!(m.state_ai.model_for("Beta"), Some("beta/model-x"));
    assert!(
        m.state_ai.providers.iter().any(|p| p.name == "Gamma"),
        "B's fallback provider was adopted"
    );
    // Resolution consumed the reconciled slice.
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Beta");
    assert_eq!(cfg.model, "beta/model-x");
    // The intent lands through the ordinary
    // machinery, against the adopted basis, and
    // B's provider is not clobbered by the landing.
    m.flush_state_on_exit();
    let text = std::fs::read_to_string(&state_path).unwrap();
    assert!(text.contains("ai_provider = \"Beta\""), "{text}");
    assert!(text.contains("beta/model-x"), "{text}");
    assert!(
        text.contains("\"Gamma\""),
        "B's provider survives A's landing:\n{text}"
    );
}

/// A7f.2 safeguards S1/S2 at the reconcile: A's
/// unlanded intent names Twin (pick + model
/// override); B has since REMOVED Twin and
/// recorded the block. The reconcile must not
/// restore Twin's definition (adoption is the
/// only source of definitions) and must not
/// recreate Twin's model override; the re-applied
/// pick is safe because the adopted block makes
/// resolution the blocked stand-in — and nothing
/// of Twin's definition or override is written
/// back by the exit flush.
#[test]
fn a7f2_reopen_filters_intent_against_fresh_removals_and_blocks() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m, state_path) = a7f2_panel(
        "a7f2-filters",
        A7F2_ALPHA_TOML,
        &format!("ai_provider = \"Alpha\"\n{A7F2_TWIN_STATE_ENTRY}"),
    );
    // A's unlanded intent names Twin.
    m.state_ai.provider = Some("Twin".to_string());
    m.state_ai.set_model("Twin", "twin/m-x");
    // B removes Twin (definition gone) and records
    // the block; B's landed pick is Alpha.
    std::fs::write(
        &state_path,
        format!("ai_provider = \"Alpha\"\n{A7F2_TWIN_BLOCK}"),
    )
    .unwrap();
    m.open_ai_panel();
    assert!(
        m.state_ai.providers.is_empty(),
        "S1: Twin's definition was not restored"
    );
    assert_eq!(m.state_ai.blocked.len(), 1, "the fresh block was adopted");
    assert_eq!(
        m.state_ai.model_for("Twin"),
        None,
        "S2: no model override recreated for the removed provider"
    );
    // The pick intent stands, but under the
    // adopted block it resolves to the stand-in —
    // it cannot resurrect or un-block Twin.
    assert_eq!(m.state_ai.provider.as_deref(), Some("Twin"));
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Twin");
    assert!(cfg.selection_block.is_some(), "the pick resolves blocked");
    assert!(cfg.base_url.is_empty());
    // The exit flush lands only the pick; no
    // definition, no override, block intact.
    m.flush_state_on_exit();
    let text = std::fs::read_to_string(&state_path).unwrap();
    assert!(!text.contains("[[ai_providers]]"), "no definition restored:\n{text}");
    assert!(!text.contains("twin/m-x"), "no override recreated:\n{text}");
    assert!(text.contains("[[ai_blocked]]"), "the block stands:\n{text}");
}

/// A7f.2 safeguard S3: the state file becomes
/// unreadable-as-TOML between attach and open.
/// The open fails closed: the failure is announced
/// in the transcript, the session's config is the
/// blocked stand-in (no stale resolution sends),
/// and the failure is not sticky — repairing the
/// file and re-opening resolves normally.
#[test]
fn a7f2_reopen_fails_closed_when_the_state_file_cannot_be_read_reliably() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m, state_path) = a7f2_panel(
        "a7f2-fail-closed",
        A7F2_ALPHA_TOML,
        "ai_provider = \"Alpha\"\n",
    );
    // B (or an accident) corrupts the state file.
    std::fs::write(&state_path, "not [valid toml").unwrap();
    m.open_ai_panel();
    assert!(m.ai.open, "the panel still opens — the switcher stays reachable");
    assert!(
        m.ai.state_unreliable.is_some(),
        "the failure is recorded on the panel"
    );
    let notices = ai_notices(&m);
    assert!(
        notices.iter().any(|n| n.contains("could not be re-read reliably")),
        "the failure is announced, not silent: {notices:?}"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert!(
        cfg.selection_block.is_some(),
        "the only config is the blocked stand-in — no stale send is possible"
    );
    assert!(cfg.base_url.is_empty(), "the stand-in has no endpoint");
    // Not sticky: repair the file, re-open, and
    // resolution is the real provider again.
    std::fs::write(&state_path, "ai_provider = \"Alpha\"\n").unwrap();
    m.open_ai_panel();
    assert!(m.ai.state_unreliable.is_none(), "a successful read clears the failure");
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Alpha");
    assert!(cfg.selection_block.is_none(), "the real provider resolves again");
}

/// A7f.2: a state file ABSENT at open is not a
/// reliability failure — the empty slice is the
/// truth (the checked read's NotFound case), the
/// open proceeds, and resolution falls back to
/// the ai.toml provider with no failure notice.
#[test]
fn a7f2_reopen_treats_an_absent_state_file_as_empty_not_unreliable() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m, state_path) = a7f2_panel(
        "a7f2-absent",
        A7F2_ALPHA_TOML,
        "ai_provider = \"Alpha\"\n",
    );
    std::fs::remove_file(&state_path).unwrap();
    m.open_ai_panel();
    assert!(m.ai.state_unreliable.is_none(), "absence is not a failure");
    let notices = ai_notices(&m);
    assert!(
        !notices.iter().any(|n| n.contains("could not be re-read")),
        "no failure is announced: {notices:?}"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Alpha");
    assert!(cfg.selection_block.is_none());
}

/// A7f.2 no-op case: nothing changed on disk
/// between attach and open — the reconcile adopts
/// exactly what the panel already held, writes
/// nothing, and the open behaves as before.
#[test]
fn a7f2_reopen_with_no_disk_change_is_a_no_op() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let alpha_beta_toml = format!(
        "{A7F2_ALPHA_TOML}\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n"
    );
    let (_home, mut m, state_path) =
        a7f2_panel("a7f2-noop", &alpha_beta_toml, "ai_provider = \"Beta\"\n");
    let before = std::fs::read_to_string(&state_path).unwrap();
    let held = m.state_ai.clone();
    m.open_ai_panel();
    assert_eq!(m.state_ai, held, "the held slice is unchanged");
    assert_eq!(
        m.state_ai_known.as_ref(),
        Some(&held),
        "known and working still agree"
    );
    assert_eq!(
        std::fs::read_to_string(&state_path).unwrap(),
        before,
        "the open wrote nothing"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Beta");
    assert!(cfg.selection_block.is_none());
}

// ---- A8d (W2): the send-time freshness gate -----
//
// The panel opens under Alpha (resolved and
// installed through the real open path, state
// attached); process B then changes the files;
// the next Enter must refuse through the gate
// with ZERO requests reaching the recording stub,
// a notice naming what changed, and — where the
// fresh truth installs — the session's config
// reflecting it afterwards. The stub is the
// blocking recording fixture: every request body
// it receives is captured, so "zero requests" is
// an assertion over its record, not an absence of
// evidence.

/// Alpha at the recording stub plus a Beta entry,
/// as one ai.toml text.
fn a8d_toml(url: &str) -> String {
    format!(
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"{url}\"\nmodel = \"a/1\"\napi_key_env = \"\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\nmodel = \"b/1\"\napi_key_env = \"\"\n"
    )
}

/// Open the panel on Alpha in a staged home and
/// return everything a W2 case needs.
fn a8d_open_panel(
    tag: &str,
    url: &str,
) -> (ConfigHome, Model, std::path::PathBuf) {
    let (home, mut m, state_path) =
        a7f2_panel(tag, &a8d_toml(url), "ai_provider = \"Alpha\"\n");
    m.open_ai_panel();
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Alpha");
    assert_eq!(cfg.base_url, url);
    assert!(cfg.selection_block.is_none());
    (home, m, state_path)
}

/// Type the question and press Enter.
fn a8d_send(m: &mut Model) {
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(m, KeyCode::Enter);
}

/// The refusal assertions every changed case
/// shares: no dispatch, no recorded request, and
/// a notice naming the change.
fn a8d_assert_refused(
    m: &Model,
    bodies: &Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    wording: &str,
) {
    assert!(!m.ai.streaming(), "the refused send never dispatched");
    assert!(
        lock_unpoisoned(bodies).is_empty(),
        "zero requests reached the stub"
    );
    let notices = ai_notices(m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("sending refused") && n.contains(wording)),
        "a notice names the change ({wording}): {notices:?}"
    );
}

#[test]
fn a8d_send_refuses_when_the_provider_was_removed_and_blocked() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    let (home, mut m, state_path) = a8d_open_panel("a8d-removed", &url);
    // B removes Alpha (its definition leaves
    // ai.toml) and records the removal block.
    home.write_ai_toml(
        "[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\nmodel = \"b/1\"\napi_key_env = \"\"\n",
    );
    std::fs::write(
        &state_path,
        "ai_provider = \"Alpha\"\n\n[[ai_blocked]]\nname = \"Alpha\"\nreason = \"provider \\\"Alpha\\\" was removed\"\n",
    )
    .unwrap();
    a8d_send(&mut m);
    a8d_assert_refused(&m, &bodies, "was removed or is now blocked");
    // The refusal leaves the panel in the
    // post-removal truth: the installed config is
    // now the blocked stand-in, not re-armed with
    // the stale resolution.
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Alpha");
    assert!(cfg.selection_block.is_some(), "the stand-in is installed");
    assert!(cfg.base_url.is_empty(), "the stand-in has no endpoint");
}

#[test]
fn a8d_send_refuses_when_the_selection_moved_to_another_provider() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    let (_home, mut m, state_path) = a8d_open_panel("a8d-selection", &url);
    // B selects Beta instead.
    std::fs::write(&state_path, "ai_provider = \"Beta\"\n").unwrap();
    a8d_send(&mut m);
    a8d_assert_refused(&m, &bodies, "the selected provider changed");
}

#[test]
fn a8d_send_refuses_when_the_endpoint_path_changed() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    let (home, mut m, _state_path) = a8d_open_panel("a8d-endpoint", &url);
    // B re-points Alpha: same origin, new path —
    // the full endpoint is compared, not the
    // origin alone.
    home.write_ai_toml(&a8d_toml(&format!("{url}/v2")));
    a8d_send(&mut m);
    a8d_assert_refused(&m, &bodies, "the endpoint for \"Alpha\" changed");
}

#[test]
fn a8d_send_refuses_when_the_auth_method_changed() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    let (home, mut m, _state_path) = a8d_open_panel("a8d-auth", &url);
    home.write_ai_toml(&format!(
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"{url}\"\nmodel = \"a/1\"\nauth = \"env\"\napi_key_env = \"ALPHA_KEY\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\nmodel = \"b/1\"\napi_key_env = \"\"\n"
    ));
    a8d_send(&mut m);
    a8d_assert_refused(&m, &bodies, "the authentication method for \"Alpha\" changed");
}

#[test]
fn a8d_send_refuses_when_the_credential_reference_changed() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    // Alpha's auth is pinned to "none", so its key
    // reference (the env var name) can change
    // without the method changing with it.
    let (home, mut m, state_path) = a7f2_panel(
        "a8d-credential",
        &format!(
            "[[providers]]\nname = \"Alpha\"\nbase_url = \"{url}\"\nmodel = \"a/1\"\nauth = \"none\"\napi_key_env = \"\"\n"
        ),
        "ai_provider = \"Alpha\"\n",
    );
    let _ = &state_path;
    m.open_ai_panel();
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Alpha");
    home.write_ai_toml(&format!(
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"{url}\"\nmodel = \"a/1\"\nauth = \"none\"\napi_key_env = \"ALPHA_KEY\"\n"
    ));
    a8d_send(&mut m);
    a8d_assert_refused(&m, &bodies, "the credential reference for \"Alpha\" changed");
}

#[test]
fn a8d_send_refuses_when_the_model_changed() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    let (home, mut m, _state_path) = a8d_open_panel("a8d-model", &url);
    home.write_ai_toml(&a8d_toml(&url).replace("model = \"a/1\"", "model = \"a/2\""));
    a8d_send(&mut m);
    a8d_assert_refused(&m, &bodies, "the model for \"Alpha\" changed");
}

#[test]
fn a8d_send_proceeds_when_only_an_unrelated_provider_changed() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Alpha answers."])]);
    let (home, mut m, _state_path) = a8d_open_panel("a8d-unrelated", &url);
    // B changes only Beta's model: the comparison
    // is field-scoped to the selected provider's
    // resolution, so Alpha's turn is unaffected.
    home.write_ai_toml(&a8d_toml(&url).replace("model = \"b/1\"", "model = \"b/2\""));
    a8d_send(&mut m);
    assert!(m.ai.streaming(), "the send dispatched normally");
    ai_wait_idle(&mut m);
    assert_eq!(lock_unpoisoned(&bodies).len(), 1, "exactly one request went out");
    assert_eq!(ai_answers(&m), vec!["Alpha answers.".to_string()]);
}

#[test]
fn a8d_send_proceeds_when_nothing_changed() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Alpha answers."])]);
    let (_home, mut m, _state_path) = a8d_open_panel("a8d-unchanged", &url);
    a8d_send(&mut m);
    assert!(m.ai.streaming(), "the gate passed and the send dispatched");
    ai_wait_idle(&mut m);
    assert_eq!(lock_unpoisoned(&bodies).len(), 1);
    assert_eq!(ai_answers(&m), vec!["Alpha answers.".to_string()]);
    let notices = ai_notices(&m);
    assert!(
        !notices.iter().any(|n| n.contains("sending refused")),
        "no freshness refusal on the unchanged path: {notices:?}"
    );
}

#[test]
fn a8d_send_fails_closed_when_the_state_file_becomes_unreadable() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unreachable"])]);
    let (_home, mut m, state_path) = a8d_open_panel("a8d-unreadable", &url);
    // B (or an accident) corrupts the state file
    // while the panel is open.
    std::fs::write(&state_path, "not [valid toml").unwrap();
    a8d_send(&mut m);
    assert!(!m.ai.streaming(), "the send never dispatched");
    assert!(lock_unpoisoned(&bodies).is_empty(), "zero requests reached the stub");
    assert!(
        m.ai.state_unreliable.is_some(),
        "the failure is recorded on the panel"
    );
    let notices = ai_notices(&m);
    assert!(
        notices.iter().any(|n| n.contains("could not be re-read reliably")),
        "the failure is announced, not silent: {notices:?}"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert!(
        cfg.selection_block.is_some(),
        "the only config is the blocked stand-in — no stale send is possible"
    );
    assert!(cfg.base_url.is_empty());
}

/// The A6g step-2 fixture: a temp HOME whose
/// state file holds a fallback provider "Twin"
/// (at `twin_url`), the pick naming it, and a
/// removal block recorded against it (the
/// NameVacated-with-fallback shape: the file
/// definition was removed while selected; the
/// state definition stands). The panel opens
/// blocked. Returns the home, the model (state
/// attached at the home's state path, so the
/// management paths are live), and the state
/// path.
fn a6g_blocked_panel(
    tag: &str,
    twin_url: &str,
) -> (ConfigHome, Model, std::path::PathBuf) {
    let home = ConfigHome::new(tag);
    home.write_ai_toml(
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n",
    );
    let state_path = home.config_dir().join("state.toml");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    std::fs::write(
        &state_path,
        format!(
            "ai_provider = \"Twin\"\n\n[[ai_providers]]\nname = \"Twin\"\nbase_url = \"{twin_url}\"\napi_key_env = \"\"\nmodel = \"twin/m\"\n\n[[ai_blocked]]\nname = \"Twin\"\nreason = \"provider \\\"Twin\\\" was removed and nothing stands under its name; sends stay blocked until a provider is explicitly selected\"\n"
        ),
    )
    .unwrap();
    let mut m = two_root_model();
    m.attach_state(
        Some(state_path.clone()),
        crate::state::load_from_path(&state_path),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    (home, m, state_path)
}

#[test]
fn a6g_switch_to_a_blocked_provider_lifts_its_block_and_a_send_resolves() {
    // A6g carried requirement 1, panel half: the
    // panel opens on the blocked stand-in for the
    // removed-but-selected "Twin" (its state
    // definition stands in the list). Explicitly
    // selecting Twin in the switcher routes
    // through the management layer, which lifts
    // the block on disk; the session then
    // resolves Twin and a send reaches its
    // endpoint (the recording stub).
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Lifted answer."])]);
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m, state_path) = a6g_blocked_panel("a6g-lift", &url);
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Twin");
    assert!(
        cfg.selection_block.is_some(),
        "the panel opens blocked on the removed selection"
    );
    // Pre-seed the model caches so opening the
    // switcher fires no /models fetch.
    m.ai.models_cache
        .push(("Twin".to_string(), Ok(Vec::new())));
    m.ai.models_cache
        .push(("Alpha".to_string(), Ok(Vec::new())));
    // The dropdown opens with the selection on
    // the active row — Twin's. Enter selects it:
    // under the follow-up-3 Enter rule a blocked
    // provider's row still SELECTS (the lift),
    // rather than opening its edit form.
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(m.ai.dropdown.is_some());
    press(&mut m, KeyCode::Enter);
    // The lift landed on disk, through manage.
    let state = crate::state::load_from_path(&state_path);
    assert!(
        state.ai.blocked.is_empty(),
        "the explicit selection lifted the block on disk"
    );
    assert_eq!(state.ai.provider.as_deref(), Some("Twin"));
    let notices = ai_notices(&m);
    assert!(
        notices.iter().any(|n| n.contains("removal block is lifted")),
        "the lift is announced: {notices:?}"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Twin");
    assert_eq!(cfg.base_url, url);
    assert!(cfg.selection_block.is_none(), "the session resolves Twin now");
    press(&mut m, KeyCode::Esc);
    // And a send goes out — to Twin, the provider
    // the user just explicitly selected.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 1, "exactly one request left the machine");
        let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
        assert_eq!(body["model"], "twin/m");
    }
    assert_eq!(ai_answers(&m), vec!["Lifted answer.".to_string()]);
}

#[test]
fn a6g_model_pick_on_a_blocked_provider_lifts_nothing() {
    // A6g carried requirement 1, the negative
    // half: picking a MODEL for the blocked
    // provider is not a provider selection — the
    // block record stays on disk, the session
    // stays blocked, and a send still refuses.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m, state_path) =
        a6g_blocked_panel("a6g-model-nolift", "http://127.0.0.1:9/v1");
    let cfg = m.ai.session.config().expect("a config is applied");
    assert!(cfg.selection_block.is_some(), "the panel opens blocked");
    m.ai.models_cache.push((
        "Twin".to_string(),
        Ok(vec![ai::ModelInfo {
            id: "twin/other".to_string(),
            context_length: None,
            vision: None,
            tools: None,
            free: false,
        }]),
    ));
    m.ai.models_cache
        .push(("Alpha".to_string(), Ok(Vec::new())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(m.ai.dropdown.is_some());
    // Follow-up 4: models live in their own list.
    // Tab moves the switcher to Twin's models; the
    // first row is the cached model. (Entering the
    // model list is not a provider selection
    // either — the block assertions below cover
    // the pick; the mode switch changes nothing.)
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    // The model override was recorded...
    assert_eq!(m.state_ai.model_for("Twin"), Some("twin/other"));
    // ...and nothing else moved: the block stands
    // on disk and in the session.
    let state = crate::state::load_from_path(&state_path);
    assert_eq!(state.ai.blocked.len(), 1, "the block was not lifted");
    assert_eq!(state.ai.blocked[0].name, "Twin");
    let cfg = m.ai.session.config().expect("a config is applied");
    assert!(
        cfg.selection_block.is_some(),
        "a model pick leaves the session blocked"
    );
    // A send still refuses, with the block's
    // refusal notice.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert!(ai_answers(&m).is_empty(), "no answer arrived");
    assert!(
        m.ai.session.history_is_empty(),
        "a refused send records no turn"
    );
}

/// The A6g step-3 fixture: a temp HOME whose
/// ai.toml pins the gevcard file backend and
/// holds the given stored providers; state is
/// attached at the home's state path so the
/// management paths are live. The config dir is
/// put under the controlled fixture descriptor
/// on every platform, through the E4
/// test-support mechanism (0755 on Unix; the
/// controlled ACL on Windows, where a directory
/// created under %TEMP% inherits ACEs the file
/// store's posture rule rightly refuses — the
/// E1 finding). Production enforcement is
/// untouched: the fixture earns approval on the
/// descriptor's merits.
///
/// ORDER MATTERS (A6g follow-up, Jojo's Windows
/// verification): the descriptor is applied to
/// the EMPTY directory, before ai.toml is
/// written — the construction sequence the
/// management-level fixtures use. The intended
/// descriptor's ACEs carry no inheritance
/// flags, and replacing a directory's DACL with
/// a protected one recomputes the inherited
/// ACEs of files already inside it: a
/// pre-existing ai.toml, whose DACL was purely
/// inherited, is left with an empty DACL and
/// every later read fails PermissionDenied
/// (observed on Windows as
/// Refused(Policy(Unreadable(PermissionDenied)))).
/// A file created AFTER the descriptor instead
/// receives the creator token's default DACL
/// and stays readable and writable, and files
/// created later still (state.toml, the
/// management lock) are in that same class.
fn a6g_credential_home(tag: &str, providers_toml: &str) -> (ConfigHome, Model) {
    let home = ConfigHome::new(tag);
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(&format!(
        "{providers_toml}\n[gevcard]\nstorage = \"file\"\n"
    ));
    let state_path = home.config_dir().join("state.toml");
    let mut m = two_root_model();
    m.attach_state(
        Some(state_path),
        crate::state::PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    (home, m)
}

#[test]
fn a6g_credential_form_consent_flow_stores_the_key_masked() {
    // A6g step 3, panel half, as reshaped by the
    // A6g completion: the panel opens ON a stored
    // provider whose credential is absent, so the
    // masked credential form is ALREADY open (the
    // provider-driven prompt — no Ctrl+K anywhere
    // in this flow). Saving runs WITHOUT consent
    // first, the flow's plaintext refusal arms the
    // form's explicit consent prompt, a stray key
    // stands it down (nothing stored), and only
    // the prompt's own 'y' stores the key — into
    // the file backend, bound to the provider's
    // origin.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6g-cred-consent",
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    assert!(m.ai.dropdown.is_none(), "no dropdown — the prompt replaced it");
    let form = m.ai.credential_form.as_ref().expect("the credential form opened");
    assert_eq!(form.credential, "vault-main");
    for c in "sk-secret-1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    let form = m.ai.credential_form.as_ref().expect("the form stays open for consent");
    assert!(form.consent_prompt, "the plaintext refusal armed the consent prompt");
    // A stray key stands the prompt down; the key
    // is NOT stored.
    press(&mut m, KeyCode::Char('x'));
    let form = m.ai.credential_form.as_ref().expect("the form is still open");
    assert!(!form.consent_prompt);
    assert!(
        form.error.as_deref().is_some_and(|e| e.contains("not approved")),
        "the stand-down is stated: {:?}",
        form.error
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .expect("the file policy installs a store");
    assert!(
        matches!(
            store.get_credential("vault-main"),
            Err(ai::CredentialError::Absent)
        ),
        "nothing was stored without consent"
    );
    // Save again and approve at the prompt.
    press(&mut m, KeyCode::Enter);
    let form = m.ai.credential_form.as_ref().expect("the form stays open for consent");
    assert!(form.consent_prompt);
    press(&mut m, KeyCode::Char('y'));
    assert!(m.ai.credential_form.is_none(), "the form closed on the store");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("credential vault-main for Vault stored")),
        "the store is announced: {notices:?}"
    );
    let envelope = store.get_credential("vault-main").expect("the key resolves");
    assert_eq!(envelope.origin(), "http://127.0.0.1:9");
    assert_eq!(envelope.secret().as_str(), "sk-secret-1");
}

#[test]
fn a6g_credential_form_delete_reports_the_store_outcome() {
    // Ctrl+D in the credential form deletes
    // through the management wrapper: the
    // deletion is announced, and the store no
    // longer holds the credential.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6g-cred-delete",
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    let envelope =
        ai::CredentialEnvelope::new("http://127.0.0.1:9", "sk-to-delete").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "vault-main",
        &envelope,
    )
    .unwrap();
    assert!(
        matches!(
            setup,
            gev_ai::gevcard::SetupOutcome::Complete { .. }
        ),
        "the fixture setup completes, not merely returns: {setup:?}"
    );
    // No key shortcut exists any more: the
    // credential form is the one the provider-driven
    // prompt opened automatically at panel open
    // (the credential was absent then; the fixture
    // has since stored it directly).
    assert!(m.ai.credential_form.is_some());
    press_ctrl(&mut m, KeyCode::Char('d'));
    assert!(m.ai.credential_form.is_none(), "the form closed on the deletion");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("the stored credential vault-main was deleted")),
        "the deletion is announced: {notices:?}"
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert!(matches!(
        store.get_credential("vault-main"),
        Err(ai::CredentialError::Absent)
    ));
}

#[test]
fn a6g_credential_form_delete_refuses_while_another_provider_references_it() {
    // The still-referenced protection at the
    // panel: two providers share one credential;
    // deleting it from the first provider's form
    // is refused, naming the second, and the
    // credential survives.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6g-cred-shared",
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"shared\"\nmodel = \"v/1\"\n\n[[providers]]\nname = \"VaultTwo\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"shared\"\nmodel = \"v/2\"\n",
    );
    let envelope =
        ai::CredentialEnvelope::new("http://127.0.0.1:9", "sk-shared").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "shared",
        &envelope,
    )
    .unwrap();
    assert!(
        matches!(
            setup,
            gev_ai::gevcard::SetupOutcome::Complete { .. }
        ),
        "the fixture setup completes, not merely returns: {setup:?}"
    );
    // As above: the credential form is the
    // automatically opened provider-driven prompt.
    assert!(m.ai.credential_form.is_some());
    press_ctrl(&mut m, KeyCode::Char('d'));
    let form = m.ai.credential_form.as_ref().expect("the form stays open on the refusal");
    assert!(
        form.error
            .as_deref()
            .is_some_and(|e| e.contains("still referenced by VaultTwo")),
        "the refusal names the other provider: {:?}",
        form.error
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert!(
        store.get_credential("shared").is_ok(),
        "the credential survives the refused deletion"
    );
}

/// The A6g step-4 fixture: a temp HOME whose
/// ai.toml holds the given providers, with the
/// state path attached (management paths live).
/// The caller holds HOME_LOCK.
fn a6g_ops_home(tag: &str, ai_toml: &str) -> (ConfigHome, Model) {
    let home = ConfigHome::new(tag);
    home.write_ai_toml(ai_toml);
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    (home, m)
}

#[test]
fn a6g_model_change_lives_in_the_model_dropdown_not_the_edit_form() {
    // Follow-up 4 replaced the A6g step-4 pin
    // "edit form changes a model through the
    // management layer": the edit form has NO
    // Model row any more — the model is chosen in
    // the model dropdown, where a pick persists
    // as the per-provider state override and the
    // definition in ai.toml is untouched. This
    // pin states both halves.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_ops_home(
        "a6g-edit",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the edit form opened");
    set_viewport(&mut m, 80, 24, 0);
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![FormField::Name, FormField::BaseUrl, FormField::Auth],
        "the custom edit form is Name + Base URL + Auth — no Model row"
    );
    press(&mut m, KeyCode::Esc);
    // The model change itself: seed discovery's
    // answer, open the model list, pick a/2.
    m.ai.models_cache.push((
        "Alpha".to_string(),
        Ok(vec![
            ai::ModelInfo {
                id: "a/1".to_string(),
                context_length: None,
                vision: None,
                tools: None,
                free: false,
            },
            ai::ModelInfo {
                id: "a/2".to_string(),
                context_length: None,
                vision: None,
                tools: None,
                free: false,
            },
        ]),
    ));
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.state_ai.model_for("Alpha"),
        Some("a/2"),
        "the pick persisted as the per-provider override"
    );
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(
        text.contains("model = \"a/1\""),
        "the definition's model is untouched by a pick: {text}"
    );
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("model switched to a/2 (Alpha)")),
        "the pick is announced: {notices:?}"
    );
}

#[test]
fn a6g_edit_form_rename_migrates_the_pick() {
    // A rename through the form rides manage's
    // edit: the ai.toml selector-less pick in
    // state follows the new name, and the session
    // resolves the renamed provider.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_ops_home(
        "a6g-rename",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n",
    );
    // Make Alpha the recorded pick first. (Enter
    // on the active row opens its edit form now —
    // it no longer re-selects — so the pick is
    // recorded directly, as fixture state; the
    // rename migration under test is what reads
    // it.)
    m.state_ai.provider = Some("Alpha".to_string());
    m.persist_state();
    assert_eq!(m.state_ai.provider.as_deref(), Some("Alpha"));
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some());
    for _ in 0..5 {
        press(&mut m, KeyCode::Backspace);
    }
    for c in "Beta".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    // Follow-up 4 form shape: Name → Base URL →
    // Auth, and Enter on Auth (the last row)
    // confirms.
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_none(), "the form closed on the rename");
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(text.contains("name = \"Beta\""), "the rename landed: {text}");
    assert!(!text.contains("\"Alpha\""), "the old name is gone: {text}");
    let state = crate::state::load_from_path(&home.config_dir().join("state.toml"));
    assert_eq!(
        state.ai.provider.as_deref(),
        Some("Beta"),
        "the pick migrated with the rename"
    );
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Beta");
}

#[test]
fn a6g_remove_arms_then_removes_through_the_management_layer() {
    // A6g step 4: Delete on a provider row arms
    // (nothing is removed, and the arm says so);
    // a second Delete runs manage's removal.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_ops_home(
        "a6g-remove",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down); // Beta's row
    press(&mut m, KeyCode::Delete);
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(text.contains("\"Beta\""), "the first Delete only arms: {text}");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("press Delete again to remove Beta")),
        "the arm is announced: {notices:?}"
    );
    press(&mut m, KeyCode::Delete);
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(!text.contains("\"Beta\""), "the removal landed: {text}");
    assert!(text.contains("\"Alpha\""), "the other provider stands: {text}");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("provider Beta removed (from ai.toml)")),
        "the removal is announced: {notices:?}"
    );
    assert_eq!(m.ai.providers.len(), 1);
    assert_eq!(m.ai.providers[0].name, "Alpha");
}

#[test]
fn a6g_remove_of_the_selected_provider_blocks_the_session() {
    // Removing the provider the pick names:
    // manage sets the removal block (its
    // aftermath here is NameVacated), and the
    // panel's session lands on the blocked
    // stand-in with the block announced — the
    // remaining provider is NOT silently
    // substituted.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_ops_home(
        "a6g-remove-selected",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    // Record the pick of Alpha the way the Enter
    // rule now allows: switch away to Beta and
    // back (Enter on the active row opens its
    // edit form instead of re-selecting it).
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter); // switch to Beta
    press(&mut m, KeyCode::Up);
    press(&mut m, KeyCode::Enter); // switch back to Alpha — the pick
    press(&mut m, KeyCode::Esc);
    assert_eq!(m.state_ai.provider.as_deref(), Some("Alpha"));
    press_ctrl(&mut m, KeyCode::Char('p'));
    // The dropdown reopens on the active row (Alpha).
    press(&mut m, KeyCode::Delete);
    press(&mut m, KeyCode::Delete);
    let state = crate::state::load_from_path(&home.config_dir().join("state.toml"));
    assert_eq!(state.ai.blocked.len(), 1, "the removal set the block");
    assert_eq!(state.ai.blocked[0].name, "Alpha");
    let cfg = m.ai.session.config().expect("a config is applied");
    assert!(
        cfg.selection_block.is_some(),
        "the session is blocked, not substituted"
    );
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("sending is blocked")),
        "the block is announced: {notices:?}"
    );
}

#[test]
fn a6g_connection_test_discloses_then_reports_both_steps() {
    // A6g step 4: the first Ctrl+T discloses the
    // possibly-billable chat step and runs
    // nothing; the second runs the test, and the
    // poll path reports the two steps separately
    // (here both fail — deterministically, against
    // a local stub that answers both requests
    // with HTTP 500; the A6g follow-up replaced a
    // dead-loopback-port version whose
    // connection-refused timing assumption did
    // not hold on Windows).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let failure_body = "{\"error\":{\"message\":\"stub failure\"}}";
    let failure = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        failure_body.len(),
        failure_body
    );
    let url = ai_stub(vec![failure.clone(), failure]);
    let (_home, mut m) = a6g_ops_home(
        "a6g-test-conn",
        &format!(
            "[[providers]]\nname = \"Alpha\"\nbase_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"a/1\"\n"
        ),
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press_ctrl(&mut m, KeyCode::Char('t'));
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("can incur a provider charge")),
        "the billing disclosure precedes any request: {notices:?}"
    );
    press_ctrl(&mut m, KeyCode::Char('t'));
    // The test runs on a thread; poll until its
    // two step reports land (bounded).
    for _ in 0..200 {
        m.poll_ai_events();
        if ai_notices(&m)
            .iter()
            .any(|n| n.contains("chat request failed"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("model discovery failed")),
        "the models step is reported: {notices:?}"
    );
    assert!(
        notices
            .iter()
            .any(|n| n.contains("chat request failed")),
        "the chat step is reported: {notices:?}"
    );
}

// ------------------------------------------------
// A6g completion: the provider-driven setup flow
// (presets + auth selector in the form, internal
// credential ids, the automatic key prompt on
// selection, discovery after storage, and the
// edit form's key rows). No test in this section
// uses a key shortcut for credentials — there is
// none; the conversion test takes the edit-form
// route the Env notice describes.
// ------------------------------------------------

#[test]
fn a6gc_add_form_stored_default_stores_the_key_typed_on_the_same_page() {
    // The ordinary setup (follow-up 5): add a
    // provider accepting the form's defaults
    // (Auth = Stored) and type the key INTO the
    // form's own masked API-key row. ONE confirm
    // creates the provider (internally generated
    // credential id) and stores the key — the
    // separate credential form never opens. The
    // plaintext consent prompt arms inside this
    // same form (this fixture's policy is the
    // file backend).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6gc-add-stored",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    assert!(m.ai.credential_form.is_none(), "the keyless provider prompts for nothing");
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    // Follow-up 4: the add row opens the preset
    // menu; "Custom…" opens the reduced form.
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the add form opened");
    // Follow-up 5's field order, exactly:
    // Name → Base URL → API key → Auth.
    set_viewport(&mut m, 80, 24, 0);
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![
            FormField::Name,
            FormField::BaseUrl,
            FormField::ApiKey,
            FormField::Auth
        ],
        "the custom add form's rows, in order"
    );
    for c in "Vault".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    for c in "http://127.0.0.1:9/v1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    // The API-key row: type the key. It renders
    // masked — the raw key never reaches the
    // screen buffer.
    for c in "sk-same-page-1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    let lines = draw_text(&mut m, 80, 24);
    assert!(
        !lines.iter().any(|l| l.contains("sk-same-page-1")),
        "the raw key is never rendered: {lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.contains("••••")),
        "the key row shows bullets: {lines:?}"
    );
    // Auth row: leave the Stored default — Enter
    // on it (the last row) is the ONE confirm.
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    assert!(
        m.ai.credential_form.is_none(),
        "the separate credential form never opened"
    );
    // The provider was created, and the store is
    // waiting on plaintext consent — armed inside
    // the provider form itself.
    let form = m
        .ai
        .form
        .as_ref()
        .expect("the provider form stays open for its in-form consent prompt");
    assert!(form.consent_prompt, "the consent prompt armed in the same page");
    let added = m
        .ai
        .providers
        .iter()
        .find(|p| p.name == "Vault")
        .expect("the new provider is in the working list");
    assert_eq!(added.auth, ai::AuthMethod::Stored, "the form's Stored default");
    assert_eq!(added.credential, "vault-main", "the generated internal id");
    let state_text =
        std::fs::read_to_string(home.config_dir().join("state.toml")).unwrap();
    assert!(
        state_text.contains("vault-main"),
        "the generated id persisted as a reference, never a key: {state_text}"
    );
    assert!(
        !state_text.contains("sk-same-page-1"),
        "the key itself is never written to a config file"
    );
    // Approve: the key stores, the form closes,
    // and the flow lands in the model dropdown.
    press(&mut m, KeyCode::Char('y'));
    assert!(m.ai.form.is_none(), "the form closed on the store");
    assert!(m.ai.credential_form.is_none());
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    let envelope = store.get_credential("vault-main").expect("the key resolves");
    assert_eq!(envelope.secret().as_str(), "sk-same-page-1");
    assert_eq!(envelope.origin(), "http://127.0.0.1:9");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("credential vault-main for Vault stored")),
        "the store is announced: {notices:?}"
    );
    assert_eq!(
        m.ai.dropdown.as_ref().map(|d| d.mode),
        Some(crate::app::ai_panel::DropMode::Models),
        "setup lands in the model dropdown after the store"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_add_form_generated_id_steps_past_an_existing_reference() {
    // The collision rule at the panel: another
    // provider already references `vault-main`, so
    // the new Vault's generated id is `vault-main-2`.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6gc-add-collision",
        "[[providers]]\nname = \"Other\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"o/1\"\n",
    );
    // The panel opened on Other (stored, absent):
    // its prompt is open; cancel it first.
    assert!(m.ai.credential_form.is_some());
    press(&mut m, KeyCode::Esc);
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    for c in "Vault".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    for c in "http://127.0.0.1:9/v1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    // Follow-up 5's order: step over the (empty)
    // API-key row to Auth, and confirm there. An
    // empty key row creates the provider
    // unauthenticated — no credential form, no
    // error; the id is what this pin is about.
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_none(), "the add confirmed");
    assert!(
        m.ai.credential_form.is_none(),
        "no separate key entry opens in a setup flow (follow-up 5)"
    );
    let added = m
        .ai
        .providers
        .iter()
        .find(|p| p.name == "Vault")
        .expect("the new provider is in the working list");
    assert_eq!(added.credential, "vault-main-2");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_selecting_a_stored_provider_with_an_absent_credential_prompts_and_reprompts() {
    // Selection is the trigger: switching to a
    // stored provider with no credential opens the
    // key entry; cancelling leaves it selected but
    // unauthenticated; selecting it again reopens
    // the prompt.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-select-prompt",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n\n[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    assert!(m.ai.credential_form.is_none(), "First is keyless: no prompt at open");
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    let form = m
        .ai
        .credential_form
        .as_ref()
        .expect("selecting Vault opened its key entry");
    assert_eq!(form.credential, "vault-main");
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.credential_form.is_none());
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.contains("stays configured but unauthenticated")),
        "the cancel left it unauthenticated, stated"
    );
    // Away and back: the prompt reopens. (The
    // prompt closed the switcher; reopen it. A
    // switch keeps it open, so the trip back is
    // just Down + Enter.)
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Up);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.credential_form.is_none(), "First never prompts");
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(
        m.ai.credential_form.is_some(),
        "selecting Vault again reopened the prompt"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_storing_the_key_discovers_models_without_any_chat_request() {
    // After the key stores, discovery runs on its
    // own (the /models fetch — here answered by a
    // local stub) and the switcher reopens on the
    // discovered models. No chat request is made:
    // the session history stays empty and every
    // transcript entry is a notice.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let body = "{\"data\":[{\"id\":\"disc/1\"},{\"id\":\"disc/2\"}]}";
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = ai_stub(vec![response]);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-discovery",
        &format!(
            "[[providers]]\nname = \"Vault\"\nbase_url = \"{url}\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"\"\n"
        ),
    );
    let form = m
        .ai
        .credential_form
        .as_ref()
        .expect("the panel opened on Vault, so its key entry is open");
    assert!(form.setup_flow, "the provider-driven open is a setup-flow open");
    for c in "sk-disc-0001".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    assert!(
        m.ai.credential_form
            .as_ref()
            .is_some_and(|f| f.consent_prompt),
        "the plaintext consent prompt armed"
    );
    press(&mut m, KeyCode::Char('y'));
    assert!(m.ai.credential_form.is_none(), "the key stored and the form closed");
    assert!(m.ai.dropdown.is_some(), "the switcher reopened for model selection");
    for _ in 0..200 {
        m.poll_ai_events();
        if m.ai.models_cache.iter().any(|(n, r)| n == "Vault" && r.is_ok()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let (_, result) = m
        .ai
        .models_cache
        .iter()
        .find(|(n, _)| n == "Vault")
        .expect("discovery ran for Vault");
    let models = result.as_ref().expect("discovery succeeded against the stub");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "disc/1");
    assert!(m.ai.session.history_is_empty(), "no chat request was sent");
    assert!(
        m.ai.entries
            .iter()
            .all(|e| matches!(e, AiEntry::Notice(_))),
        "the transcript holds notices only — no question, no answer"
    );
}

#[test]
fn a6gc_store_unavailable_reports_the_store_and_never_prompts() {
    // A bogus [gevcard] policy: no store can be
    // installed. Selecting the stored provider
    // reports the STORE problem — the key entry
    // does not open (a key typed now could go
    // nowhere the resolver would read).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-store-down");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n\n[gevcard]\nstorage = \"bogus\"\n",
    );
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.open);
    assert!(
        m.ai.credential_form.is_none(),
        "no key prompt when the store is unavailable"
    );
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("the credential store isn't available")),
        "the store problem is reported as itself: {notices:?}"
    );
}

#[test]
fn a6gc_origin_mismatch_reports_the_binding_and_never_prompts() {
    // The credential EXISTS, bound to another
    // endpoint's origin: resolution withholds it.
    // That is not absence — no key prompt opens,
    // and the notice names the binding refusal.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-origin");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n\n[gevcard]\nstorage = \"file\"\n",
    );
    let envelope =
        ai::CredentialEnvelope::new("http://127.0.0.1:9999", "sk-bound-elsewhere").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "vault-main",
        &envelope,
    )
    .unwrap();
    assert!(matches!(
        setup,
        gev_ai::gevcard::SetupOutcome::Complete { .. }
    ));
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(
        m.ai.credential_form.is_none(),
        "an origin mismatch is not an absent credential: no prompt"
    );
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("bound to a different endpoint")),
        "the binding refusal is reported as itself: {notices:?}"
    );
}

#[test]
fn a6gc_env_provider_with_a_missing_variable_is_offered_conversion_not_a_prompt() {
    // Env keeps its behaviour; a missing variable
    // draws an OFFER to convert (explicit choice),
    // never a key prompt and never a silent
    // migration. Taking the offer (the edit form,
    // per the notice's wording) and cycling Auth to
    // Stored lands the conversion through manage
    // and chains to the key entry.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    std::env::remove_var("A6GC_UNSET_VAR_9F3");
    let (home, mut m) = a6g_credential_home(
        "a6gc-env-offer",
        "[[providers]]\nname = \"Envoy\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"A6GC_UNSET_VAR_9F3\"\nmodel = \"e/1\"\n",
    );
    assert!(m.ai.credential_form.is_none(), "an Env provider never gets a key prompt");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("A6GC_UNSET_VAR_9F3 is not set") && n.contains("switch this provider to a stored key") && n.contains("open it with Enter") && n.contains("cycle Auth to stored")),
        "the conversion offer is made, pointing at the edit form: {notices:?}"
    );
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(
        !text.contains("auth = \"stored\""),
        "nothing migrated silently: {text}"
    );
    // Take the offer, exactly as the notice
    // describes: ^P to the switcher, Enter to
    // open the (active) provider, cycle Auth to
    // stored, save.
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the edit form opened for the conversion");
    // Focus starts on Name: Tab past Base URL to
    // the Auth row, cycle Env → Stored (Left);
    // Enter on Auth (now the last row) confirms.
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Left);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_none(), "the conversion edit landed");
    let form = m
        .ai
        .credential_form
        .as_ref()
        .expect("the converted provider's key entry opened");
    assert_eq!(form.credential, "envoy-main");
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(text.contains("auth = \"stored\""), "the conversion persisted: {text}");
    assert!(text.contains("credential = \"envoy-main\""), "{text}");
    // Store the key; it resolves for Envoy.
    for c in "sk-envoy-0001".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('y'));
    assert!(m.ai.credential_form.is_none());
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    let envelope = store.get_credential("envoy-main").expect("the key resolves");
    assert_eq!(envelope.origin(), "http://127.0.0.1:9");
    assert_eq!(envelope.secret().as_str(), "sk-envoy-0001");
}

#[test]
fn a6gc_none_provider_never_prompts_and_is_never_offered_a_key() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-none",
        "[[providers]]\nname = \"Local\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n",
    );
    assert!(m.ai.credential_form.is_none());
    assert!(
        ai_notices(&m).iter().all(|n| !n.contains("stored key")),
        "no key offer is made to a keyless provider"
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(
        m.ai.credential_form.is_none(),
        "selecting a None provider prompts for nothing"
    );
}

#[test]
fn a6gc_edit_form_replaces_and_deletes_the_stored_key() {
    // Key management inside the edit interface:
    // the Replace-key row opens the masked entry
    // (the stored value changes); the Delete-key
    // row arms, then deletes through the shared
    // management helper. No Ctrl+K anywhere.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-edit-keys");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n\n[gevcard]\nstorage = \"file\"\n",
    );
    let envelope = ai::CredentialEnvelope::new("http://127.0.0.1:9", "sk-original-1").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "vault-main",
        &envelope,
    )
    .unwrap();
    assert!(matches!(
        setup,
        gev_ai::gevcard::SetupOutcome::Complete { .. }
    ));
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(
        m.ai.credential_form.is_none(),
        "the key is present: no prompt at open"
    );
    // Replace: Enter on the active row, Tab from
    // Name past Base URL and Auth to the
    // Replace-key row (follow-up 4: no Model row).
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the edit form opened");
    for _ in 0..3 {
        press(&mut m, KeyCode::Tab);
    }
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_none(), "the edit form closed into the key entry");
    assert!(m.ai.credential_form.is_some(), "the masked key entry opened");
    for c in "sk-replacement-2".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('y'));
    assert!(m.ai.credential_form.is_none());
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert_eq!(
        store.get_credential("vault-main").unwrap().secret().as_str(),
        "sk-replacement-2",
        "the key was replaced through the edit form"
    );
    // Delete: reopen the edit form, Tab to the
    // Delete-key row (one past Replace), arm, fire.
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some());
    for _ in 0..4 {
        press(&mut m, KeyCode::Tab);
    }
    press(&mut m, KeyCode::Enter);
    let form = m.ai.form.as_ref().expect("the delete arm keeps the form open");
    assert!(
        form.error
            .as_deref()
            .is_some_and(|e| e.contains("press Enter again to delete")),
        "the arm is stated in the form: {:?}",
        form.error
    );
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_none(), "the deletion closed the form");
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.contains("the stored credential vault-main was deleted")),
        "the deletion is announced"
    );
    assert!(matches!(
        store.get_credential("vault-main"),
        Err(ai::CredentialError::Absent)
    ));
}

// ------------------------------------------------
// A6g completion follow-up 3: mouse + arrow keys
// in the AI panel (Jojo's manual feedback — the
// panel was keyboard-only, and the provider form
// had no Up/Down focus movement).
// ------------------------------------------------

/// A plain click (press + release, no drag) at a
/// panel position.
fn panel_click(m: &mut Model, column: u16, row: u16) {
    mouse_down(m, column, row);
    mouse_up(m, column, row);
}

/// The terminal row a dropdown item rendered at
/// (the hits the last draw recorded).
fn dropdown_row_of(m: &Model, item: DropItem) -> u16 {
    m.ai.dropdown_hits
        .iter()
        .find(|(_, i)| *i == item)
        .map(|(row, _)| *row)
        .expect("the dropdown item was drawn")
}

/// The terminal row a provider-form field rendered
/// at (the hits the last draw recorded).
fn form_row_of(m: &Model, field: FormField) -> u16 {
    m.ai.form_hits
        .iter()
        .find(|(_, f)| *f == field)
        .map(|(row, _)| *row)
        .expect("the form field was drawn")
}

#[test]
fn a6gc_form_up_down_arrows_step_focus_like_tab() {
    // Up/Down in the provider form move the focus
    // exactly as Tab/BackTab do — the same wrapping
    // step over the visible rows, landing the cursor
    // at the row text's end.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-form-arrows",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    // Follow-up 4 drive: the add row opens the
    // preset menu; "Custom…" opens the reduced
    // add form (Name + Base URL + Auth).
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.ai.dropdown.as_ref().map(|d| d.mode),
        Some(crate::app::ai_panel::DropMode::Presets),
        "the add row opened the preset menu"
    );
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    let focus = |m: &Model| {
        m.ai.form
            .as_ref()
            .expect("the form is open")
            .current_field()
    };
    assert_eq!(focus(&m), FormField::Name, "the add form opens on Name");
    press(&mut m, KeyCode::Down);
    assert_eq!(focus(&m), FormField::BaseUrl, "Down steps forward");
    press(&mut m, KeyCode::Down);
    // Follow-up 5's order: the API-key row sits
    // between Base URL and Auth.
    assert_eq!(focus(&m), FormField::ApiKey);
    press(&mut m, KeyCode::Down);
    assert_eq!(focus(&m), FormField::Auth);
    press(&mut m, KeyCode::Up);
    assert_eq!(focus(&m), FormField::ApiKey, "Up steps back");
    // Parity with Tab/BackTab from the same row.
    press(&mut m, KeyCode::Tab);
    assert_eq!(focus(&m), FormField::Auth, "Tab == Down");
    press(&mut m, KeyCode::BackTab);
    assert_eq!(focus(&m), FormField::ApiKey, "BackTab == Up");
    // The wrap is Tab's too: Down from the last
    // visible row (Auth, under Stored) lands back
    // on Name, and Up from Name wraps to Auth.
    press(&mut m, KeyCode::Down);
    assert_eq!(focus(&m), FormField::Auth);
    press(&mut m, KeyCode::Down);
    assert_eq!(focus(&m), FormField::Name, "Down wraps over the bottom");
    press(&mut m, KeyCode::Up);
    assert_eq!(focus(&m), FormField::Auth, "Up wraps over the top");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_dropdown_click_switches_provider_and_prompts_for_its_key() {
    // A plain click on a provider row is Enter on
    // that row: the switch runs the provider-driven
    // credential check, so the stored provider's
    // masked key entry opens automatically.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-click-switch",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n\n[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    assert!(m.ai.credential_form.is_none(), "First is keyless: no prompt");
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::Provider(1));
    let col = m.ai.rect.expect("the panel was drawn").x + 2;
    panel_click(&mut m, col, row);
    assert_eq!(
        m.ai.providers[m.ai.active_provider].name, "Vault",
        "the click switched the active provider"
    );
    let form = m
        .ai
        .credential_form
        .as_ref()
        .expect("selecting Vault by click opened its key entry");
    assert_eq!(form.credential, "vault-main");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_dropdown_click_picks_a_model_and_the_add_row_opens_the_form() {
    // A click on a model row picks it (the choice
    // persists as the per-provider override, as an
    // Enter pick does); a click on "+ add provider…"
    // opens the preset menu (follow-up 4), and a
    // click on its "Custom…" row opens the add form.
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.models_cache
        .push(("stub".to_string(), Ok(stub_models())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    // Follow-up 4: models live in their own list —
    // Tab moves the switcher to it.
    press(&mut m, KeyCode::Tab);
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::Model(1));
    let col = m.ai.rect.expect("the panel was drawn").x + 2;
    panel_click(&mut m, col, row);
    assert!(m.ai.dropdown.is_none(), "the pick closed the switcher");
    assert_eq!(
        m.state_ai.model_for("stub"),
        Some("vendor/free-one:free"),
        "the clicked model was picked"
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::AddProvider);
    panel_click(&mut m, col, row);
    assert_eq!(
        m.ai.dropdown.as_ref().map(|d| d.mode),
        Some(crate::app::ai_panel::DropMode::Presets),
        "the add row opened the preset menu"
    );
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::CustomAdd);
    panel_click(&mut m, col, row);
    assert!(m.ai.dropdown.is_none());
    assert!(m.ai.form.is_some(), "the add form opened from the click");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_form_click_focuses_fields_cycles_choices_and_places_the_cursor() {
    // Clicking a form row focuses it: a text row
    // takes its text cursor from the click column,
    // the Auth row cycles the method. (Follow-up
    // 4: the form is the reduced add-Custom form —
    // there is no Preset row to cycle any more;
    // the preset lives in the preset menu.)
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-form-click",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the add form opened");
    // Give the Name row a value to click into.
    for c in "Custom".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    let _ = draw_text(&mut m, 80, 24);
    let inner_x = m.ai.rect.expect("the panel was drawn").x;
    // Name row, clicked two columns into the value
    // (the value starts 15 columns into the row):
    // focus lands there and so does the text cursor.
    let row = form_row_of(&m, FormField::Name);
    panel_click(&mut m, inner_x + 15 + 2, row);
    let form = m.ai.form.as_ref().expect("the form is open");
    assert_eq!(form.current_field(), FormField::Name, "the click focused Name");
    assert_eq!(form.cursor, 2, "the cursor followed the click column");
    // Auth row: a click cycles Stored → Env.
    let row = form_row_of(&m, FormField::Auth);
    panel_click(&mut m, inner_x + 2, row);
    let form = m.ai.form.as_ref().expect("the form is open");
    assert_eq!(form.current_field(), FormField::Auth);
    assert_eq!(form.auth, ai::AuthMethod::Env, "the click cycled Auth");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_edit_form_click_replace_and_delete_key_rows() {
    // The edit form's key rows are clickable: the
    // Replace row opens the masked entry; the
    // Delete row arms on a first click and deletes
    // on a second — the same actions Enter drives.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-edit-click");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n\n[gevcard]\nstorage = \"file\"\n",
    );
    let envelope =
        ai::CredentialEnvelope::new("http://127.0.0.1:9", "sk-click-fixture-1").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "vault-main",
        &envelope,
    )
    .unwrap();
    assert!(matches!(
        setup,
        gev_ai::gevcard::SetupOutcome::Complete { .. }
    ));
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.credential_form.is_none(), "the key is present: no prompt");
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the edit form opened");
    let _ = draw_text(&mut m, 80, 24);
    let inner_x = m.ai.rect.expect("the panel was drawn").x;
    let row = form_row_of(&m, FormField::ReplaceKey);
    panel_click(&mut m, inner_x + 2, row);
    assert!(m.ai.form.is_none(), "the edit form closed into the key entry");
    assert!(
        m.ai.credential_form.is_some(),
        "clicking Replace key opened the masked entry"
    );
    press(&mut m, KeyCode::Esc);
    // Delete: reopen the edit form, click the row
    // twice (arm, then confirm).
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some());
    let _ = draw_text(&mut m, 80, 24);
    let row = form_row_of(&m, FormField::DeleteKey);
    panel_click(&mut m, inner_x + 2, row);
    let form = m.ai.form.as_ref().expect("the arm keeps the form open");
    assert!(
        form.error
            .as_deref()
            .is_some_and(|e| e.contains("press Enter again to delete")),
        "the first click armed the deletion: {:?}",
        form.error
    );
    panel_click(&mut m, inner_x + 2, row);
    assert!(m.ai.form.is_none(), "the second click deleted and closed");
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert!(matches!(
        store.get_credential("vault-main"),
        Err(ai::CredentialError::Absent)
    ));
}

#[test]
fn a6gc_panel_drag_over_dropdown_rows_selects_text_and_switches_nothing() {
    // A drag is a text selection, never a click:
    // dragging across a provider row leaves the
    // selection in place and the active provider —
    // and its credential prompt — untouched.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-click-drag",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n\n[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::Provider(1));
    let col = m.ai.rect.expect("the panel was drawn").x;
    mouse_down(&mut m, col + 1, row);
    mouse_drag(&mut m, col + 14, row);
    mouse_up(&mut m, col + 14, row);
    let sel = m.selection.expect("the drag left a text selection");
    assert_eq!(sel.region, crate::textsel::SelRegion::Panel);
    assert_eq!(
        m.ai.providers[m.ai.active_provider].name, "First",
        "the drag did not switch providers"
    );
    assert!(m.ai.credential_form.is_none(), "and no key prompt opened");
    assert!(m.ai.dropdown.is_some(), "the switcher stayed open");
}

#[test]
fn a6gc_enter_switches_an_inactive_provider_and_opens_the_active_one_for_edit() {
    // Follow-up 3, manual feedback: edit belongs
    // on Enter, not Ctrl+E. Enter on an INACTIVE
    // provider row switches to it (no form); Enter
    // on the now-ACTIVE row opens its edit form —
    // Enter, Enter. Ctrl+E does nothing at all.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_ops_home(
        "a6gc-enter-open",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press_ctrl(&mut m, KeyCode::Char('e'));
    assert!(m.ai.form.is_none(), "Ctrl+E no longer opens anything");
    assert!(m.ai.dropdown.is_some(), "and the switcher stayed open");
    press(&mut m, KeyCode::Down); // Beta's row
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.ai.providers[m.ai.active_provider].name, "Beta",
        "Enter on the inactive row switched to it"
    );
    assert!(m.ai.form.is_none(), "a switch opens no form");
    assert!(m.ai.dropdown.is_some(), "the switcher stayed open");
    press(&mut m, KeyCode::Enter); // Beta again — now the active row
    assert!(m.ai.form.is_some(), "Enter on the active row opened its edit form");
    assert!(m.ai.dropdown.is_none());
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.form.is_none());
}

#[test]
fn a6gc_dropdown_click_on_the_active_provider_opens_its_edit_form() {
    // Mouse parity for the Enter rule: clicking
    // the ACTIVE provider's row opens its edit
    // form (the click dispatch shares
    // ai_dropdown_enter).
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    press_ctrl(&mut m, KeyCode::Char('p'));
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::Provider(0));
    let col = m.ai.rect.expect("the panel was drawn").x + 2;
    panel_click(&mut m, col, row);
    assert!(m.ai.form.is_some(), "the click opened the active provider's edit form");
    assert!(m.ai.dropdown.is_none());
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_enter_on_the_active_stored_provider_with_no_key_reprompts_instead_of_editing() {
    // The provider-driven rule beats the edit
    // rule: Enter on the ACTIVE Stored provider
    // whose credential is absent reopens the
    // automatic key entry (the manual §3 flow —
    // delete the key, re-select, get prompted),
    // not the edit form.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-enter-reprompt",
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    assert!(m.ai.credential_form.is_some(), "the open prompted automatically");
    press(&mut m, KeyCode::Esc); // cancel: configured, unauthenticated
    assert!(m.ai.credential_form.is_none());
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter); // Vault's row — the active provider
    assert!(
        m.ai.credential_form.is_some(),
        "Enter re-opened the key entry, not the edit form"
    );
    assert!(m.ai.form.is_none(), "the edit form did not open");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_dropdown_replace_key_row_is_stored_only_and_the_new_key_resolves() {
    // Follow-up 3 (Jojo: "there should be a
    // replace key option"): the switcher carries
    // a replace-key row for a Stored ACTIVE
    // provider. Enter on it — and a click on it —
    // opens the masked entry for that provider,
    // and after storing, the NEW key is the one
    // in the store.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-replace-row");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n\n[gevcard]\nstorage = \"file\"\n",
    );
    let envelope =
        ai::CredentialEnvelope::new("http://127.0.0.1:9", "sk-before-replace-1").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "vault-main",
        &envelope,
    )
    .unwrap();
    assert!(matches!(
        setup,
        gev_ai::gevcard::SetupOutcome::Complete { .. }
    ));
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.credential_form.is_none(), "the key is present: no prompt");
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(
        m.dropdown_items().contains(&DropItem::ReplaceKey),
        "the Stored active provider offers the row: {:?}",
        m.dropdown_items()
    );
    // Enter on the row (Provider, Add, Replace).
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.dropdown.is_none());
    let form = m
        .ai
        .credential_form
        .as_ref()
        .expect("Enter on the row opened the masked entry");
    assert_eq!(form.credential, "vault-main", "for the active provider");
    for c in "sk-after-replace-2".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('y')); // plaintext consent prompt
    assert!(m.ai.credential_form.is_none(), "the replace stored and closed");
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert_eq!(
        store.get_credential("vault-main").unwrap().secret().as_str(),
        "sk-after-replace-2",
        "the new key is the one that resolves"
    );
    // Clicking the row does the same.
    press_ctrl(&mut m, KeyCode::Char('p'));
    let _ = draw_text(&mut m, 80, 24);
    let row = dropdown_row_of(&m, DropItem::ReplaceKey);
    let col = m.ai.rect.expect("the panel was drawn").x + 2;
    panel_click(&mut m, col, row);
    assert!(
        m.ai.credential_form.is_some(),
        "clicking the row opened the masked entry"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_dropdown_has_no_replace_key_row_for_a_keyless_active_provider() {
    // The row is Stored-only: a None-auth active
    // provider (and by the same check an Env one)
    // offers nothing to replace.
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(
        !m.dropdown_items().contains(&DropItem::ReplaceKey),
        "no replace row for a keyless provider: {:?}",
        m.dropdown_items()
    );
}

#[test]
fn a6gc_delete_arm_shows_in_the_dropdown_and_navigation_keeps_it() {
    // Follow-up 3 (Jojo: "the Del key does
    // nothing"): the arm used to live only in a
    // transcript notice behind the dropdown, and
    // any arrow key disarmed it. Now the dropdown
    // itself shows the armed line, and navigating
    // does not disarm — Del, wander, Del removes.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_ops_home(
        "a6gc-del-arm",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n\n[[providers]]\nname = \"Beta\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down); // Beta's row
    press(&mut m, KeyCode::Delete);
    m.ai.last_visible = 10; // as a draw would have set it
    let text: String = m
        .ai_dropdown_lines(m.theme.ui())
        .iter()
        .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains("press Del again to remove Beta — this cannot be undone"),
        "the dropdown itself shows the arm: {text}"
    );
    // Wander and come back: the arm survives.
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Up);
    let text: String = m
        .ai_dropdown_lines(m.theme.ui())
        .iter()
        .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains("press Del again to remove Beta"),
        "navigation did not disarm: {text}"
    );
    press(&mut m, KeyCode::Delete);
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(!text.contains("\"Beta\""), "the second Del removed Beta: {text}");
    assert!(text.contains("\"Alpha\""), "the other provider stands: {text}");
}

#[test]
fn a6gc_delete_on_the_add_row_notices_and_removes_nothing() {
    // Del with no provider under the selected row
    // answers instead of silently doing nothing.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_ops_home(
        "a6gc-del-add-row",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down); // the "+ add provider…" row
    press(&mut m, KeyCode::Delete);
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("select a provider row to remove it")),
        "the no-target Del is answered: {notices:?}"
    );
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(text.contains("\"Alpha\""), "nothing was removed: {text}");
    assert_eq!(m.ai.providers.len(), 1);
    assert!(m.ai.dropdown.is_some(), "the switcher stayed open");
}

#[test]
fn a6gc_ctrl_t_without_the_dropdown_tests_the_active_provider() {
    // Follow-up 3, manual feedback ("the Ctrl+T
    // test does nothing now"): with the panel open
    // but the switcher closed, Ctrl+T used to be
    // ignored entirely. It now arms on the ACTIVE
    // provider with the same charge disclosure, and
    // a second press runs the same test (here
    // against the local 500 stub — no real network).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let failure_body = "{\"error\":{\"message\":\"stub failure\"}}";
    let failure = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        failure_body.len(),
        failure_body
    );
    let url = ai_stub(vec![failure.clone(), failure]);
    let (_home, mut m) = a6g_ops_home(
        "a6gc-ctrl-t-panel",
        &format!(
            "[[providers]]\nname = \"Alpha\"\nbase_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"a/1\"\n"
        ),
    );
    assert!(m.ai.dropdown.is_none(), "no switcher is open");
    press_ctrl(&mut m, KeyCode::Char('t'));
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("testing Alpha sends one minimal chat request")),
        "the first press arms with the disclosure: {notices:?}"
    );
    assert!(
        !notices.iter().any(|n| n.contains("testing Alpha's connection")),
        "and runs nothing yet: {notices:?}"
    );
    press_ctrl(&mut m, KeyCode::Char('t'));
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.contains("testing Alpha's connection")),
        "the second press runs the test"
    );
    for _ in 0..200 {
        m.poll_ai_events();
        if ai_notices(&m)
            .iter()
            .any(|n| n.contains("chat request failed"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let notices = ai_notices(&m);
    assert!(
        notices.iter().any(|n| n.contains("model discovery failed")),
        "the models step is reported: {notices:?}"
    );
    assert!(
        notices.iter().any(|n| n.contains("chat request failed")),
        "the chat step is reported: {notices:?}"
    );
}

#[test]
fn a6gc_dropdown_ctrl_t_on_the_add_row_notices_and_sends_nothing() {
    // The other silent path: Ctrl+T in the switcher
    // while the "+ add provider…" row is selected
    // has no provider to test. It now says so
    // instead of doing nothing, and no test starts.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_ops_home(
        "a6gc-ctrl-t-add-row",
        "[[providers]]\nname = \"Alpha\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"a/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down); // the "+ add provider…" row
    press_ctrl(&mut m, KeyCode::Char('t'));
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("select a provider row to test its connection")),
        "the no-target press is answered: {notices:?}"
    );
    assert!(
        !notices
            .iter()
            .any(|n| n.contains("testing Alpha") || n.contains("can incur a provider charge")),
        "nothing was armed or run: {notices:?}"
    );
    assert!(m.ai.dropdown.is_some(), "the switcher stayed open");
}

#[test]
fn a6gc_clean_config_default_is_stored_and_prompts_automatically() {
    // A6g completion follow-up 2, pin (a): the
    // first-run experience Jojo reported broken.
    // A clean configuration — no ai.toml at all —
    // creates the shipped template, whose default
    // OpenRouter is a STORED provider. The panel
    // opens on it with its credential absent, and
    // absence here wears the not-yet-set-up shape
    // (the template's [gevcard] is `auto` with no
    // backend chosen yet): the masked key entry
    // opens BY ITSELF, and no notice lectures
    // about setting a variable in the shell first.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-clean-config");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    assert!(
        home.ai_toml_path().exists(),
        "the shipped template was created"
    );
    let template_text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(
        template_text.contains("auth = \"stored\""),
        "the created template's default entry is stored: {template_text}"
    );
    assert_eq!(m.ai.providers.len(), 1);
    let provider = &m.ai.providers[m.ai.active_provider];
    assert_eq!(provider.name, "OpenRouter");
    assert_eq!(
        provider.auth,
        ai::AuthMethod::Stored,
        "the shipped default is a stored provider, not the legacy env one"
    );
    assert_eq!(provider.credential, ai::DEFAULT_CREDENTIAL);
    assert_eq!(provider.credential, "openrouter-main");
    let form = m
        .ai
        .credential_form
        .as_ref()
        .expect("the masked key entry opened automatically on the clean config");
    assert_eq!(form.credential, "openrouter-main");
    assert!(form.setup_flow, "the provider-driven open is a setup-flow open");
    let notices = ai_notices(&m);
    assert!(
        notices.iter().all(|n| !n.contains("in your shell")),
        "no shell instruction precedes the prompt: {notices:?}"
    );
    assert!(
        notices.iter().all(|n| !n.contains("AI isn't set up")),
        "no setup lecture precedes the prompt: {notices:?}"
    );
    // Cancel: the provider stays configured but
    // unauthenticated, and the prompt's own notice
    // says exactly that.
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.credential_form.is_none());
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.contains("no key stored — it stays configured but unauthenticated")),
        "the cancel is stated truthfully: {:?}",
        ai_notices(&m)
    );
}

#[test]
fn a6gc_env_missing_key_notice_offers_both_options() {
    // A6g completion follow-up 2, pin (b): the
    // missing-key guidance an Env provider
    // produces (the setup notice at open, built
    // from key_setup_hint) names BOTH fixes in the
    // one notice — set the variable in the shell,
    // or switch the provider to a stored key
    // through its edit form. The provider is NOT
    // migrated and no key prompt opens.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    std::env::remove_var("A6GC_UNSET_VAR_9F3");
    let (_home, mut m) = a6g_credential_home(
        "a6gc-env-hint",
        "[[providers]]\nname = \"Envoy\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"A6GC_UNSET_VAR_9F3\"\nmodel = \"e/1\"\n",
    );
    assert!(m.ai.credential_form.is_none(), "an Env provider never gets a key prompt");
    let notices = ai_notices(&m);
    assert!(
        notices.iter().any(|n| n.contains(
            "set A6GC_UNSET_VAR_9F3 in your shell, or switch this provider to a stored key (open it with Enter, cycle Auth to stored, save; the masked key prompt follows)"
        )),
        "the one notice offers both options, conversion first-class: {notices:?}"
    );
}

#[test]
fn a6gc_first_store_under_auto_chooses_a_backend_and_discovers_in_session() {
    // A6g completion follow-up 2: the clean-config
    // flow end to end, against a stub endpoint.
    // The config has NO [gevcard] table — `auto`
    // with no backend chosen yet. Adding a Stored
    // provider prompts (absence, not
    // store-unavailable); the first store chooses
    // the backend and persists the pointer; and
    // discovery then resolves in the SAME session
    // (the panel installs the just-chosen store —
    // it does not wait for a reopen).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let body = "{\"data\":[{\"id\":\"disc/1\"},{\"id\":\"disc/2\"}]}";
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let url = ai_stub(vec![response]);
    let home = ConfigHome::new("a6gc-auto-first-store");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.credential_form.is_none(), "the keyless provider prompts for nothing");
    assert!(
        m.ai.session.credential_store().is_none(),
        "no backend chosen yet: no store is installed"
    );
    // Add Vault (the preset menu's Custom…, the
    // stub endpoint, Auth left at the Stored
    // default).
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the add form opened");
    for c in "Vault".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    for c in url.chars() {
        press(&mut m, KeyCode::Char(c));
    }
    // Follow-up 5: the key is typed into the
    // form's own API-key row (the row after Base
    // URL), and ONE confirm on Auth creates the
    // provider and stores it — absence, not
    // store-unavailable, is what a clean config
    // under `auto` resolves.
    press(&mut m, KeyCode::Tab);
    for c in "sk-auto-0001".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    assert!(
        m.ai.credential_form.is_none(),
        "the separate credential form never opens in a setup flow"
    );
    // Under `auto` the first store chooses the
    // backend: the keyring needs no consent; the
    // plaintext file fallback arms the consent
    // prompt first (inside the provider form).
    // Either way the store lands.
    if m.ai.form.as_ref().is_some_and(|f| f.consent_prompt) {
        press(&mut m, KeyCode::Char('y'));
    }
    assert!(m.ai.form.is_none(), "the key stored and the form closed");
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(
        text.contains("backend = "),
        "the chosen backend was persisted as the pointer: {text}"
    );
    assert!(
        m.ai.session.credential_store().is_some(),
        "the just-chosen store is installed in this session"
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .expect("a store is now installed");
    assert_eq!(
        store.get_credential("vault-main").unwrap().secret().as_str(),
        "sk-auto-0001"
    );
    // Discovery ran in-session against the stub.
    for _ in 0..200 {
        m.poll_ai_events();
        if m.ai.models_cache.iter().any(|(n, r)| n == "Vault" && r.is_ok()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let (_, result) = m
        .ai
        .models_cache
        .iter()
        .find(|(n, _)| n == "Vault")
        .expect("discovery ran for Vault in the same session");
    let models = result.as_ref().expect("discovery succeeded against the stub");
    assert_eq!(models.len(), 2);
    assert!(m.ai.session.history_is_empty(), "no chat request was sent");
}

// ------------------------------------------------
// A6g completion follow-up 4: the simplified
// setup — split provider/model dropdowns, the
// preset menu (set-up presets hidden), preset
// pick = key only, the minimal preset edit view,
// and the manual model-entry row.
// ------------------------------------------------

#[test]
fn a6gc_preset_menu_hides_a_setup_preset_by_name_and_by_url() {
    // The menu's core rule: a preset that is
    // already set up — by name OR by endpoint,
    // whatever the existing provider is called —
    // never appears; "Custom…" always does.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    // By name: a provider named OpenRouter exists.
    let (_home, mut m) = a6g_credential_home(
        "a6gc-menu-by-name",
        "[[providers]]\nname = \"OpenRouter\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.dropdown_items(),
        vec![DropItem::Preset(1), DropItem::CustomAdd],
        "the set-up preset is hidden; the un-setup Ollama preset and Custom… remain"
    );
    press(&mut m, KeyCode::Esc);
    press(&mut m, KeyCode::Esc);
    // By URL: a differently-named provider already
    // points at the preset's endpoint.
    let (_home, mut m) = a6g_credential_home(
        "a6gc-menu-by-url",
        "[[providers]]\nname = \"MyRouter\"\nbase_url = \"https://openrouter.ai/api/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.dropdown_items(),
        vec![DropItem::Preset(1), DropItem::CustomAdd],
        "the endpoint match hides the preset too"
    );
    press(&mut m, KeyCode::Esc);
    press(&mut m, KeyCode::Esc);
    // Absent: the preset is offered.
    let (_home, mut m) = a6g_credential_home(
        "a6gc-menu-absent",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.dropdown_items(),
        vec![DropItem::Preset(0), DropItem::Preset(1), DropItem::CustomAdd],
        "un-setup presets are offered in table order, Custom… after them"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_preset_pick_opens_a_setup_page_and_creates_nothing_before_confirm() {
    // Follow-up 5 reshapes follow-up 4's preset
    // pick: the pick opens a minimal SETUP PAGE
    // (preset name as title; rows exactly
    // [API key, Auth]) and creates NOTHING until
    // the page confirms. Esc leaves no provider
    // behind. The confirm creates the provider
    // through manage (preset name + endpoint,
    // Stored, generated id) and stores the key
    // typed on the page — the separate credential
    // form never opens.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6gc-preset-pick",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Enter); // the OpenRouter preset row
    assert!(m.ai.form.is_some(), "the preset setup page opened");
    assert!(
        !m.ai.providers.iter().any(|p| p.name == "OpenRouter"),
        "nothing is created before the page confirms"
    );
    set_viewport(&mut m, 80, 24, 0);
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![FormField::ApiKey, FormField::Auth],
        "the setup page is the key row and Auth only"
    );
    // Esc cancels the whole setup: no provider.
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.form.is_none());
    assert!(
        !m.ai.providers.iter().any(|p| p.name == "OpenRouter"),
        "Esc left no provider behind"
    );
    // Pick it again and complete the page this
    // time: type the key (the key row is focused
    // first), step to Auth, confirm.
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the setup page reopened");
    for c in "sk-preset-page-1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter); // key row → Auth
    press(&mut m, KeyCode::Enter); // Auth confirms
    assert!(
        m.ai.credential_form.is_none(),
        "the separate credential form never opened"
    );
    // The file-backend policy arms the consent
    // prompt inside the setup page; the provider
    // is already created at that point (the
    // create-then-store order).
    let form = m
        .ai
        .form
        .as_ref()
        .expect("the setup page stays open for its consent prompt");
    assert!(form.consent_prompt, "consent armed in the setup page");
    let added = m
        .ai
        .providers
        .iter()
        .find(|p| p.name == "OpenRouter")
        .expect("the preset provider was created at confirm");
    assert_eq!(added.base_url, "https://openrouter.ai/api/v1");
    assert_eq!(added.auth, ai::AuthMethod::Stored);
    assert_eq!(added.credential, "openrouter-main", "the generated internal id");
    let notices = ai_notices(&m);
    assert!(
        notices
            .iter()
            .any(|n| n.contains("provider OpenRouter added")),
        "the add is announced: {notices:?}"
    );
    let state_text =
        std::fs::read_to_string(home.config_dir().join("state.toml")).unwrap();
    assert!(
        state_text.contains("credential = \"openrouter-main\""),
        "the definition persisted through manage: {state_text}"
    );
    press(&mut m, KeyCode::Char('y'));
    assert!(m.ai.form.is_none(), "the page closed on the store");
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    let envelope = store
        .get_credential("openrouter-main")
        .expect("the key stored from the setup page resolves");
    assert_eq!(envelope.secret().as_str(), "sk-preset-page-1");
    assert_eq!(envelope.origin(), "https://openrouter.ai:443");
}

#[test]
fn ollama_preset_setup_page_is_url_first_and_keyless() {
    // The Ollama profile (Jojo, 2026-12-11): its
    // setup page leads with the Base URL row —
    // prefilled with the local default — and
    // carries NO key row: Ollama has no key, its
    // auth starts at None, and the confirm creates
    // the provider keyless (no credential id, no
    // consent prompt, no credential form).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "ollama-preset-setup",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter); // the preset menu
    press(&mut m, KeyCode::Down); // the Ollama row
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the Ollama setup page opened");
    assert!(
        !m.ai.providers.iter().any(|p| p.name == "Ollama"),
        "nothing is created before the page confirms"
    );
    set_viewport(&mut m, 80, 24, 0);
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![FormField::BaseUrl, FormField::Auth],
        "the page is the URL row and Auth — no key row"
    );
    let form = m.ai.form.as_ref().unwrap();
    assert_eq!(form.auth, ai::AuthMethod::None, "the profile starts keyless");
    // Replace the prefilled default with a typed
    // endpoint: End, clear, retype.
    press(&mut m, KeyCode::End);
    for _ in 0.."http://localhost:11434/v1".len() {
        press(&mut m, KeyCode::Backspace);
    }
    for c in "http://127.0.0.1:11434/v1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter); // URL row → Auth
    press(&mut m, KeyCode::Enter); // Auth confirms
    assert!(
        m.ai.form.is_none(),
        "the page closed on confirm — no consent prompt, no key store"
    );
    assert!(
        m.ai.credential_form.is_none(),
        "no credential form for a keyless profile"
    );
    let added = m
        .ai
        .providers
        .iter()
        .find(|p| p.name == "Ollama")
        .expect("the Ollama provider was created at confirm");
    assert_eq!(
        added.base_url, "http://127.0.0.1:11434/v1",
        "the typed URL won over the preset default"
    );
    assert_eq!(added.auth, ai::AuthMethod::None);
    assert!(added.credential.is_empty(), "no credential id for a keyless provider");
    assert!(added.api_key_env.is_empty());
}

#[test]
fn ollama_provider_edit_shows_base_url_and_writes_a_changed_url() {
    // A provider matching the Ollama preset gets
    // the preset edit PLUS its Base URL row: the
    // endpoint is the user's own, so it stays
    // fixable after setup, and the confirm writes
    // a changed URL through the edit (a fixed
    // preset's confirm never touches its endpoint).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("ollama-preset-edit");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"Ollama\"\nbase_url = \"http://localhost:11434/v1\"\nauth = \"none\"\nmodel = \"llama3.2\"\n",
    );
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the edit view opened");
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![FormField::BaseUrl, FormField::Auth],
        "the Ollama edit is the URL row and Auth"
    );
    press(&mut m, KeyCode::End);
    for _ in 0.."http://localhost:11434/v1".len() {
        press(&mut m, KeyCode::Backspace);
    }
    for c in "http://192.168.1.20:11434/v1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter); // URL row → Auth
    press(&mut m, KeyCode::Enter); // Auth confirms
    assert!(m.ai.form.is_none(), "the edit closed on confirm");
    let edited = m
        .ai
        .providers
        .iter()
        .find(|p| p.name == "Ollama")
        .expect("the provider is still there");
    assert_eq!(edited.base_url, "http://192.168.1.20:11434/v1");
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(
        text.contains("http://192.168.1.20:11434/v1"),
        "the new endpoint persisted: {text}"
    );
}

#[test]
fn a6gc_setup_page_consent_declined_stores_no_key_and_keeps_the_provider() {
    // The create-then-store order's consent
    // consequence, pinned (follow-up 5): the
    // provider IS created at confirm; a non-'y'
    // answer at the in-page consent prompt
    // stores NO key and does not roll the
    // provider back — it stays configured but
    // unauthenticated, stated in the form.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6gc-setup-consent-no",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Enter); // the OpenRouter preset row
    for c in "sk-declined-1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Enter);
    let form = m.ai.form.as_ref().expect("the setup page is open");
    assert!(form.consent_prompt, "consent armed");
    press(&mut m, KeyCode::Char('x'));
    let form = m
        .ai
        .form
        .as_ref()
        .expect("the page stays open after the stand-down");
    assert!(!form.consent_prompt);
    assert!(
        form.error
            .as_deref()
            .is_some_and(|e| e.contains("not approved — the key was not stored")),
        "the stand-down is stated: {:?}",
        form.error
    );
    assert!(
        m.ai.providers.iter().any(|p| p.name == "OpenRouter"),
        "the provider was created and is NOT rolled back"
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert!(
        matches!(
            store.get_credential("openrouter-main"),
            Err(ai::CredentialError::Absent)
        ),
        "no key was stored without consent"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_empty_key_confirm_creates_an_unauthenticated_provider_in_both_setup_flows() {
    // An empty key row is not an error in either
    // setup flow (follow-up 5): the provider is
    // created unauthenticated, no credential form
    // opens, and the store stays empty — the
    // provider-driven re-prompt on selection is
    // the fallback that remains.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    // Preset setup page, key left empty.
    let (home, mut m) = a6g_credential_home(
        "a6gc-empty-key-preset",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Enter); // key row → Auth
    press(&mut m, KeyCode::Enter); // confirm with an empty key
    assert!(m.ai.form.is_none(), "the preset setup confirmed");
    assert!(m.ai.credential_form.is_none(), "no key entry opened");
    assert!(
        m.ai.providers.iter().any(|p| p.name == "OpenRouter"),
        "the preset provider was created unauthenticated"
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert!(matches!(
        store.get_credential("openrouter-main"),
        Err(ai::CredentialError::Absent)
    ));
    press(&mut m, KeyCode::Esc);
    // Custom form, key left empty.
    let (home, mut m) = a6g_credential_home(
        "a6gc-empty-key-custom",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    for c in "Vault".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    for c in "http://127.0.0.1:9/v1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_none(), "the custom add confirmed");
    assert!(m.ai.credential_form.is_none(), "no key entry opened");
    assert!(
        m.ai.providers.iter().any(|p| p.name == "Vault"),
        "the custom provider was created unauthenticated"
    );
    let store = gev_ai::gevcard::installed_store(&home.ai_toml_path())
        .unwrap()
        .unwrap();
    assert!(matches!(
        store.get_credential("vault-main"),
        Err(ai::CredentialError::Absent)
    ));
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_add_form_env_order_places_the_env_row_after_auth() {
    // Follow-up 5's field order under Env: the
    // key row is gone, and the env-name row —
    // Auth's dependent field — sits AFTER Auth:
    // exactly [Name, BaseUrl, Auth, Env].
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = a6g_credential_home(
        "a6gc-add-env-order",
        "[[providers]]\nname = \"First\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"f/1\"\n",
    );
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the add form opened");
    // Walk to Auth (Name → Base URL → API key →
    // Auth) and cycle Stored → Env.
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Right);
    set_viewport(&mut m, 80, 24, 0);
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![
            FormField::Name,
            FormField::BaseUrl,
            FormField::Auth,
            FormField::Env
        ],
        "under Env the rows are Name, Base URL, Auth, then the env row"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_preset_provider_edit_shows_only_key_rows_and_auth() {
    // The minimal edit view (Jojo's sketch): a
    // provider matching a preset — here by name,
    // with a non-preset endpoint — shows ONLY the
    // key rows and Auth. No Name, no Base URL, no
    // Model. And its confirm never rewrites the
    // name/endpoint: cycling Auth away and back
    // and confirming leaves ai.toml's entry
    // carrying the original endpoint.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6gc-preset-edit");
    std::fs::create_dir_all(home.config_dir()).unwrap();
    gev_ai::gevcard::test_support::apply_controlled_directory_descriptor(
        &home.config_dir(),
    )
    .unwrap();
    home.write_ai_toml(
        "[[providers]]\nname = \"OpenRouter\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"openrouter-main\"\nmodel = \"f/1\"\n\n[gevcard]\nstorage = \"file\"\n",
    );
    let envelope =
        ai::CredentialEnvelope::new("http://127.0.0.1:9", "sk-preset-0001").unwrap();
    let setup = gev_ai::manage::setup_credential(
        &home.ai_toml_path(),
        gev_ai::gevcard::PlaintextConsent::Approved,
        "openrouter-main",
        &envelope,
    )
    .unwrap();
    assert!(matches!(
        setup,
        gev_ai::gevcard::SetupOutcome::Complete { .. }
    ));
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.credential_form.is_none(), "the key is present: no prompt");
    set_viewport(&mut m, 80, 24, 0);
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the edit view opened");
    let _ = draw_text(&mut m, 80, 24);
    let fields: Vec<FormField> = m.ai.form_hits.iter().map(|(_, f)| *f).collect();
    assert_eq!(
        fields,
        vec![FormField::ReplaceKey, FormField::DeleteKey, FormField::Auth],
        "the preset edit is key rows + Auth only"
    );
    let lines = draw_text(&mut m, 80, 24);
    assert!(
        lines.iter().any(|l| l.contains("API KEY:")),
        "the key rows sit under their header: {lines:?}"
    );
    assert!(
        !lines.iter().any(|l| l.contains("Base URL")),
        "no endpoint row is shown: {lines:?}"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6gc_no_provider_chip_shows_dash_and_model_dropdown_refuses() {
    // No provider set up: the chip's model
    // segment is "-/-", and the model dropdown
    // does not open — it says a provider comes
    // first. (The fixture empties the provider
    // list directly: a real load always yields
    // at least the default, so this state is the
    // panel's own "nothing detected" case.)
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.providers.clear();
    set_viewport(&mut m, 80, 24, 0);
    let lines = draw_text(&mut m, 80, 24);
    assert!(
        lines.iter().any(|l| l.contains("-/-")),
        "the chip shows -/- for the model segment: {lines:?}"
    );
    m.ai_toggle_model_dropdown();
    assert!(m.ai.dropdown.is_none(), "no model dropdown without a provider");
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.contains("no provider is set up yet")),
        "the refusal is stated: {:?}",
        ai_notices(&m)
    );
}

#[test]
fn a6gc_manual_model_entry_saves_a_typed_model_when_discovery_failed() {
    // Discovery failed (the cache holds the
    // error): the model list offers the current
    // model and "type a model name…"; the typed
    // name saves through the per-provider
    // persistence, exactly as a pick does.
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.models_cache.push((
        "stub".to_string(),
        Err("HTTP 500: boom".to_string()),
    ));
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Tab);
    assert_eq!(
        m.dropdown_items(),
        vec![DropItem::CurrentModel, DropItem::ManualModel]
    );
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.model_entry.is_some(), "the manual entry opened");
    // Replace the prefilled current model.
    press(&mut m, KeyCode::End);
    for _ in 0..20 {
        press(&mut m, KeyCode::Backspace);
    }
    for c in "typed/model-1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.model_entry.is_none(), "the entry closed on confirm");
    assert_eq!(
        m.state_ai.model_for("stub"),
        Some("typed/model-1"),
        "the typed model persisted per provider"
    );
    assert_eq!(
        m.ai.session.config().map(|c| c.model.as_str()),
        Some("typed/model-1"),
        "the effective config follows"
    );
}

#[test]
fn a6gc_setup_flow_opens_the_model_dropdown_after_the_key_stores() {
    // The setup flow's landing (follow-up 4):
    // after a successful store in setup flow, the
    // MODEL dropdown — not the provider list — is
    // what reopens, its models discovered from
    // the stub.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (home, mut m) = a6g_credential_home(
        "a6gc-setup-lands-models",
        "[[providers]]\nname = \"Vault\"\nbase_url = \"http://127.0.0.1:9/v1\"\nauth = \"stored\"\ncredential = \"vault-main\"\nmodel = \"v/1\"\n",
    );
    let _ = home;
    // Panel opened on Vault (stored, absent): the
    // prompt is up. Store a key.
    assert!(m.ai.credential_form.is_some(), "the setup prompt opened at select");
    for c in "sk-landing-0001".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('y')); // plaintext consent
    assert!(m.ai.credential_form.is_none(), "the key stored");
    let dropdown = m.ai.dropdown.as_ref().expect("a dropdown reopened");
    assert_eq!(
        dropdown.mode,
        crate::app::ai_panel::DropMode::Models,
        "setup lands in the model dropdown"
    );
    press(&mut m, KeyCode::Esc);
}

#[test]
fn a6d_fix_rejected_config_selector_blocks_the_send() {
    // Scenario B, flipped. The ai.toml `provider =`
    // selector names "Broken"; Broken's entry is
    // `auth = "stored"` with no credential reference
    // and is rejected at load. As characterized, the
    // dead selector fell through to the first
    // surviving entry and the session targeted its
    // endpoint, ready to send. Now the session's
    // config is the blocked stand-in and a send
    // refuses — Local's endpoint (the stub) receives
    // nothing.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unused"])]);
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = format!(
        "provider = \"Broken\"\n\
         [[providers]]\nname = \"Local\"\nbase_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"l/1\"\n\
         [[providers]]\nname = \"Broken\"\nbase_url = \"https://broken.example/v1\"\nauth = \"stored\"\nmodel = \"b/1\"\n"
    );
    let (_home, mut m) = a6a_open_panel(
        "fix-selector",
        Some(&text),
        &gev_ai::aistate::AiSlice::default(),
    );
    assert_eq!(m.ai.providers.len(), 1, "{:?}", m.ai.providers);
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Broken");
    assert_eq!(cfg.base_url, "", "the blocked config targets nothing");
    let block = cfg
        .selection_block
        .as_ref()
        .expect("the resolution carries the block");
    assert!(
        block.reason.contains("requires a credential reference"),
        "the block names the cause: {}",
        block.reason
    );
    let notices = ai_notices(&m);
    assert_eq!(notices.len(), 2, "rejection + block: {notices:?}");
    assert!(
        notices[0].contains("provider \"Broken\"")
            && notices[0].contains("requires a credential reference"),
        "the rejection is noticed with its reason: {}",
        notices[0]
    );
    assert!(
        notices[1].contains("sending is blocked"),
        "the block is noticed: {}",
        notices[1]
    );
    assert!(
        !notices.iter().any(|n| n.contains("is active instead")),
        "no substitution is presented as active: {notices:?}"
    );
    // A send refuses; the substitute's endpoint
    // receives nothing.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 0, "no request left the machine");
    }
    assert!(ai_answers(&m).is_empty(), "no answer arrived");
    assert!(m.ai.session.history_is_empty());
}

#[test]
fn a6d_fix_rejected_only_provider_blocks_instead_of_the_built_in_default() {
    // Scenario C, flipped. The rejected provider is
    // the ONLY one defined, and the state pick names
    // it. As characterized, the built-in OpenRouter
    // default stood in — the panel was armed to send
    // to openrouter.ai, an endpoint in no user
    // configuration, as soon as the default's key
    // variable was present (it is set below, the
    // exact characterized conditions). Now the
    // working list still shows the stand-in entry
    // (a display matter), but the session's config
    // is the blocked stand-in naming Broken: the
    // default never becomes the send target, key or
    // no key, and a send refuses outright.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let _key_env = EnvRestore::set(
        "OPENROUTER_API_KEY",
        std::ffi::OsStr::new("char-test-key"),
    );
    let text = "[[providers]]\nname = \"Broken\"\nbase_url = \"https://broken.example/v1\"\nauth = \"bogus\"\napi_key_env = \"GEV_CHAR_BROKEN_KEY\"\nmodel = \"b/1\"\n";
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Broken".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, mut m) = a6a_open_panel("fix-only", Some(text), &state);
    assert_eq!(m.ai.providers.len(), 1, "{:?}", m.ai.providers);
    assert_eq!(m.ai.providers[0].name, "OpenRouter");
    assert_eq!(m.ai.active_provider, 0);
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Broken");
    assert_eq!(
        cfg.base_url, "",
        "no endpoint — and certainly not the built-in default's"
    );
    assert_ne!(cfg.base_url, "https://openrouter.ai/api/v1");
    assert!(
        cfg.selection_block.is_some(),
        "the block is carried even with the default's key variable set"
    );
    // Two notices — the rejection and the block. No
    // setup notice (the blocked config wants no
    // key), and nothing presents the built-in
    // default as the active substitute.
    let notices = ai_notices(&m);
    assert_eq!(notices.len(), 2, "rejection + block: {notices:?}");
    assert!(
        notices[0].contains("provider \"Broken\""),
        "the rejection is noticed: {}",
        notices[0]
    );
    assert!(
        notices[1].contains("sending is blocked"),
        "the block is noticed: {}",
        notices[1]
    );
    assert!(
        !notices.iter().any(|n| n.contains("is active instead")),
        "no stand-in is presented as active: {notices:?}"
    );
    assert_eq!(m.state_ai.provider.as_deref(), Some("Broken"));
    // A send refuses outright: nothing streams,
    // nothing is recorded, no answer arrives.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert!(!m.ai.streaming(), "no request is in flight");
    assert!(m.ai.session.history_is_empty());
    assert!(ai_answers(&m).is_empty());
    let notices = ai_notices(&m);
    assert_eq!(notices.len(), 3, "the refusal is noticed too: {notices:?}");
    assert!(
        notices[2].contains("sending is blocked"),
        "the refusal names the block: {}",
        notices[2]
    );
}

#[test]
fn a6d_fix_rejected_pick_persists_blocked_and_revives_when_the_definition_is_fixed() {
    // Scenario D, flipped in its first half. The
    // open never rewrites the pick: the stale
    // selection stays in the AI slice — so as
    // characterized the substitution recurred on
    // every launch; now the BLOCK recurs instead.
    // And when the user repairs the auth definition
    // in ai.toml, the next open honors the original
    // selection again with no re-selection step —
    // that half is unchanged.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let broken = "[[providers]]\nname = \"Local\"\nbase_url = \"http://localhost:11434/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n\
        [[providers]]\nname = \"Broken\"\nbase_url = \"https://broken.example/v1\"\nauth = \"bogus\"\nmodel = \"b/1\"\n";
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Broken".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    let (home, mut m) = a6a_open_panel("fix-revive", Some(broken), &state);
    assert_eq!(
        m.ai.session.config().map(|c| c.provider_name.as_str()),
        Some("Broken"),
        "the selection is blocked while the pick is rejected — not substituted"
    );
    assert!(
        m.ai.session
            .config()
            .is_some_and(|c| c.selection_block.is_some()),
        "the block is armed"
    );
    assert_eq!(
        m.state_ai.provider.as_deref(),
        Some("Broken"),
        "the open left the stale pick in place"
    );
    // The user fixes the definition (drops the
    // invalid `auth` line) and reopens: the
    // original selection revives, unblocked.
    let fixed = "[[providers]]\nname = \"Local\"\nbase_url = \"http://localhost:11434/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n\
        [[providers]]\nname = \"Broken\"\nbase_url = \"https://broken.example/v1\"\napi_key_env = \"\"\nmodel = \"b/1\"\n";
    home.write_ai_toml(fixed);
    m.open_ai_panel();
    assert_eq!(m.ai.providers.len(), 2, "{:?}", m.ai.providers);
    assert_eq!(
        m.ai.session.config().map(|c| c.provider_name.as_str()),
        Some("Broken"),
        "the repaired provider is the selection again"
    );
    assert_eq!(
        m.ai.session.config().map(|c| c.base_url.as_str()),
        Some("https://broken.example/v1")
    );
    assert!(
        m.ai.session
            .config()
            .is_some_and(|c| c.selection_block.is_none()),
        "the repair lifted the block"
    );
    assert_eq!(
        ai_notices(&m)
            .iter()
            .filter(|n| n.contains("the entry was ignored"))
            .count(),
        1,
        "the reopen added no new rejection — the one notice is the first open's"
    );
    assert_eq!(
        ai_notices(&m)
            .iter()
            .filter(|n| n.contains("sending is blocked"))
            .count(),
        1,
        "the reopen added no new block notice either"
    );
}

#[test]
fn a6d_fix_repairing_the_definition_lifts_the_block_and_sends_to_the_repaired_provider() {
    // Lift path (a), end to end with transmission:
    // the selected provider is rejected while its
    // endpoint is the recording stub (so any leak
    // would be recorded); the user repairs the
    // definition; the next open resolves the
    // selection normally, and a send reaches the
    // repaired provider — and only it.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Repaired answer."])]);
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let broken = format!(
        "[[providers]]\nname = \"Broken\"\nbase_url = \"{url}\"\nauth = \"bogus\"\napi_key_env = \"\"\nmodel = \"b/1\"\n\
         [[providers]]\nname = \"Local\"\nbase_url = \"http://localhost:11434/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n"
    );
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Broken".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    let (home, mut m) = a6a_open_panel("fix-repair", Some(&broken), &state);
    assert!(
        m.ai.session
            .config()
            .is_some_and(|c| c.selection_block.is_some()),
        "blocked while the definition is invalid"
    );
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 0, "nothing transmitted while blocked");
    }
    let fixed = format!(
        "[[providers]]\nname = \"Broken\"\nbase_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"b/1\"\n\
         [[providers]]\nname = \"Local\"\nbase_url = \"http://localhost:11434/v1\"\napi_key_env = \"\"\nmodel = \"l/1\"\n"
    );
    home.write_ai_toml(&fixed);
    m.open_ai_panel();
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Broken");
    assert_eq!(cfg.base_url, url);
    assert!(cfg.selection_block.is_none(), "the repair lifted the block");
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 1, "exactly one request left the machine");
        let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
        assert_eq!(
            body["model"], "b/1",
            "the repaired provider's model was used"
        );
    }
    assert_eq!(ai_answers(&m), vec!["Repaired answer.".to_string()]);
}

#[test]
fn a6d_fix_deleted_pick_falls_through_with_a_substitution_notice() {
    // The preserved fallback: the pick names a
    // provider that is simply not in the file —
    // deleted, renamed, never existed; crucially NOT
    // rejected for an authentication failure.
    // Resolution falls through to the first entry
    // exactly as it always has — no block — the send
    // still goes out, and the open now names the
    // substitute so the switch is never silent.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Fallback answer."])]);
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = format!(
        "[[providers]]\nname = \"Local\"\nbase_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"l/1\"\n"
    );
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Gone".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, mut m) = a6a_open_panel("fix-deleted", Some(&text), &state);
    let cfg = m.ai.session.config().expect("a config is applied");
    assert_eq!(cfg.provider_name, "Local");
    assert_eq!(cfg.base_url, url);
    assert!(
        cfg.selection_block.is_none(),
        "a provider absent for a non-auth reason does not block"
    );
    let notices = ai_notices(&m);
    assert_eq!(
        notices.len(),
        1,
        "exactly the substitution notice: {notices:?}"
    );
    assert_eq!(
        notices[0],
        "selected provider \"Gone\" is unavailable — \"Local\" is active instead"
    );
    // The fallthrough still sends — to the named
    // substitute.
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    {
        let bodies = lock_unpoisoned(&bodies);
        assert_eq!(bodies.len(), 1, "exactly one request left the machine");
        let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
        assert_eq!(body["model"], "l/1", "the substitute's model was used");
    }
    assert_eq!(ai_answers(&m), vec!["Fallback answer.".to_string()]);
}

/// Tests that point $HOME at a temp directory hold
/// this lock for their whole body: HOME is
/// process-global and the test threads run in
/// parallel, so two such tests must never overlap.
static HOME_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Lock a test mutex, recovering the guard when a
/// previous holder panicked while holding it. The
/// shared locks in this suite guard only test
/// scaffolding (the HOME discipline, recorded stub
/// bodies), so a poisoned lock must not cascade the
/// original failure into every later test as a
/// PoisonError — that inflation is what turned a
/// handful of real Windows failures into ~30. The
/// first failure is the one that matters; this keeps
/// it visible.
fn lock_unpoisoned<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets (or removes) an env var and restores its
/// previous value on drop — including when the test
/// panics, so a failing test cannot leak a temp
/// HOME or log dir into later tests. Tests that
/// deliberately restore early (right after the
/// panel has read the env) drop the guard at that
/// point; the guarded period is otherwise the
/// caller's whole scope.
struct EnvRestore {
    name: &'static str,
    old: Option<std::ffi::OsString>,
}

impl EnvRestore {
    fn set(name: &'static str, value: &std::ffi::OsStr) -> EnvRestore {
        let old = std::env::var_os(name);
        std::env::set_var(name, value);
        EnvRestore { name, old }
    }

    fn remove(name: &'static str) -> EnvRestore {
        let old = std::env::var_os(name);
        std::env::remove_var(name);
        EnvRestore { name, old }
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        match &self.old {
            Some(v) => std::env::set_var(self.name, v),
            None => std::env::remove_var(self.name),
        }
    }
}

fn stub_models() -> Vec<ai::ModelInfo> {
    vec![
        ai::ModelInfo {
            id: "vendor/alpha".to_string(),
            context_length: Some(262_144),
            vision: None,
            tools: None,
            free: false,
        },
        ai::ModelInfo {
            id: "vendor/free-one:free".to_string(),
            context_length: Some(128_000),
            vision: None,
            tools: None,
            free: true,
        },
        ai::ModelInfo {
            id: "other/beta".to_string(),
            context_length: None,
            vision: None,
            tools: None,
            free: false,
        },
    ]
}

#[test]
fn dropdown_lists_providers_then_models_and_a_pick_persists_the_override() {
    // Follow-up 4 shape: Ctrl+P opens the PROVIDER
    // list (providers + add row — no models in
    // it); Tab moves the switcher to the MODEL
    // list for the active provider.
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.models_cache
        .push(("stub".to_string(), Ok(stub_models())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(m.ai.dropdown.is_some(), "Ctrl+P opens the switcher");
    assert_eq!(
        m.dropdown_items(),
        vec![DropItem::Provider(0), DropItem::AddProvider,]
    );
    press(&mut m, KeyCode::Tab);
    assert_eq!(
        m.dropdown_items(),
        vec![
            DropItem::Model(0),
            DropItem::Model(1),
            DropItem::Model(2),
        ]
    );
    // Typing filters the models and lands on the
    // first match.
    press(&mut m, KeyCode::Char('f'));
    press(&mut m, KeyCode::Char('r'));
    assert_eq!(m.dropdown_items(), vec![DropItem::Model(1),]);
    // Enter picks it: the override is remembered in
    // the state slice, the effective config follows,
    // and the dropdown closes.
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.dropdown.is_none());
    assert_eq!(
        m.state_ai.model_for("stub"),
        Some("vendor/free-one:free")
    );
    assert_eq!(
        m.ai.session.config().map(|c| c.model.as_str()),
        Some("vendor/free-one:free")
    );
    // Esc from a reopened dropdown just closes it.
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(m.ai.dropdown.is_some());
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.dropdown.is_none());
    assert!(m.ai.open, "the panel itself stayed open");
}

#[test]
fn dropdown_after_a_failed_fetch_shows_the_error_and_the_current_model() {
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.models_cache.push((
        "stub".to_string(),
        Err("HTTP 500: boom".to_string()),
    ));
    press_ctrl(&mut m, KeyCode::Char('p'));
    // Follow-up 4: the failed fetch's rows live in
    // the MODEL list — the current model, plus the
    // manual-entry row discovery's failure earns.
    press(&mut m, KeyCode::Tab);
    assert_eq!(
        m.dropdown_items(),
        vec![DropItem::CurrentModel, DropItem::ManualModel,]
    );
    m.ai.last_visible = 10; // as a draw would have set it
    let text: String = m
        .ai_dropdown_lines(m.theme.ui())
        .iter()
        .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("HTTP 500: boom"), "the error shows: {text}");
    assert!(
        text.contains("stub/model (current)"),
        "the current model shows: {text}"
    );
}

#[test]
fn dropdown_model_rows_show_reported_capabilities_and_bare_rows_unchanged() {
    // A8e follow-up 3: the editor renders the same
    // gev-ai capability annotation as the CLI
    // picker (`128k ctx · vision · tools`), built
    // from what the provider reported. A model with
    // nothing reported renders exactly as before —
    // no placeholder, no "unknown".
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.models_cache.push((
        "stub".to_string(),
        Ok(vec![
            ai::ModelInfo {
                id: "vendor/full".to_string(),
                context_length: Some(128_000),
                vision: Some(true),
                tools: Some(true),
                free: false,
            },
            ai::ModelInfo {
                id: "vendor/plain".to_string(),
                context_length: None,
                vision: None,
                tools: None,
                free: false,
            },
        ]),
    ));
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Tab);
    m.ai.last_visible = 10; // as a draw would have set it
    let lines: Vec<String> = m
        .ai_dropdown_lines(m.theme.ui())
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.to_string()).collect())
        .collect();
    assert!(
        lines
            .iter()
            .any(|l| l == " vendor/full · 128k ctx · vision · tools"),
        "the reported capabilities ride the row: {lines:?}"
    );
    assert!(
        lines.iter().any(|l| l == " vendor/plain"),
        "a model with nothing reported renders exactly as before: {lines:?}"
    );
}

#[test]
fn provider_switch_persists_the_choice_and_loads_its_models() {
    let dir = std::env::temp_dir().join(format!("gev-ai-switch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("state.toml");
    let mut m = two_root_model();
    m.attach_state(
        Some(path.clone()),
        PersistedState::default(),
        false,
    );
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.providers.push(ai::Provider {
        name: "second".to_string(),
        base_url: "http://127.0.0.1:9".to_string(),
        model: "second/model".to_string(),
        api_key_env: String::new(),
        auth: ai::AuthMethod::None,
        credential: String::new(),
    });
    m.ai.models_cache
        .push(("second".to_string(), Ok(stub_models())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert_eq!(m.ai.active_provider, 1);
    assert_eq!(
        m.ai.session.config().map(|c| c.provider_name.as_str()),
        Some("second")
    );
    assert_eq!(
        m.ai.session.config().map(|c| c.model.as_str()),
        Some("second/model")
    );
    assert!(m.ai.dropdown.is_some(), "the dropdown stays open");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("ai_provider = \"second\""),
        "the choice persisted: {text}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn switching_is_disabled_while_a_request_streams() {
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9");
    let (tx, rx) = std::sync::mpsc::channel();
    m.ai.session
        .install_request(rx, Arc::new(AtomicBool::new(false)));
    press_ctrl(&mut m, KeyCode::Char('p'));
    assert!(m.ai.dropdown.is_none(), "no dropdown mid-stream");
    let status = m.status.clone().unwrap_or_default();
    assert!(
        status.contains("disabled while a request is streaming"),
        "the status explains: {status}"
    );
    drop(tx);
    m.ai.session.cancel();
}

/// A disk-backed panel for the form tests (A6g):
/// a temp HOME whose ai.toml holds the "stub"
/// provider, with the state path attached — the
/// setup the form's management-layer confirm
/// runs against in production. (Before A6g these
/// tests opened the panel in memory only; the
/// confirm now validates and persists against
/// the two homes on disk, so the homes must
/// exist.) The caller holds HOME_LOCK.
fn form_test_panel(tag: &str) -> (ConfigHome, Model) {
    let home = ConfigHome::new(tag);
    home.write_ai_toml(
        "[[providers]]\nname = \"stub\"\nbase_url = \"http://127.0.0.1:9/v1\"\napi_key_env = \"\"\nmodel = \"stub/model\"\n",
    );
    let mut m = two_root_model();
    m.attach_state(
        Some(home.config_dir().join("state.toml")),
        PersistedState::default(),
        false,
    );
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    (home, m)
}

/// Drive the add-provider form: open the dropdown,
/// choose "+ add provider…" (which opens the preset
/// menu, follow-up 4), choose "Custom…", and fill
/// in the reduced form (Name + Base URL + Auth —
/// no model: that is picked afterwards in the
/// model dropdown). The method the legacy
/// arguments mean: a non-empty `env` is an Env
/// provider naming that variable; an empty one is
/// a None (keyless) provider. (Stored — the
/// form's own default — has its own dedicated
/// tests.)
fn form_add_provider(m: &mut Model, name: &str, base_url: &str, env: &str) {
    press_ctrl(m, KeyCode::Char('p'));
    // The add row sits right after the providers.
    let providers = m.ai.providers.len();
    for _ in 0..providers {
        press(m, KeyCode::Down);
    }
    press(m, KeyCode::Enter);
    // The preset menu: walk to "Custom…" wherever
    // it sits (presets already set up are hidden,
    // so its row moves).
    let items = m.dropdown_items();
    let custom_pos = items
        .iter()
        .position(|i| *i == DropItem::CustomAdd)
        .expect("the preset menu always offers Custom…");
    for _ in 0..custom_pos {
        press(m, KeyCode::Down);
    }
    press(m, KeyCode::Enter);
    assert!(m.ai.form.is_some(), "the form opened");
    let type_text = |m: &mut Model, text: &str| {
        for c in text.chars() {
            press(m, KeyCode::Char(c));
        }
    };
    type_text(m, name);
    press(m, KeyCode::Tab);
    type_text(m, base_url);
    press(m, KeyCode::Tab);
    // Follow-up 5's order: the API-key row sits
    // between Base URL and Auth under the Stored
    // default — step over it (left empty here).
    press(m, KeyCode::Tab);
    // Auth row: Stored is the default. Env is one
    // cycle, None is two. Enter on the last row
    // (Auth, or the Env row under Env) confirms.
    if env.is_empty() {
        press(m, KeyCode::Right);
        press(m, KeyCode::Right);
        press(m, KeyCode::Enter);
    } else {
        press(m, KeyCode::Right);
        press(m, KeyCode::Tab);
        type_text(m, env);
        press(m, KeyCode::Enter);
    }
}

#[test]
fn form_add_provider_falls_back_to_state_when_ai_toml_cannot_be_appended() {
    // A temp HOME whose ai.toml ends in a foreign
    // table: appending a [[providers]] entry there
    // would land inside that table, so the provider
    // must be stored in state instead.
    let dir = std::env::temp_dir().join(format!("gev-ai-form-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(cfg_dir.join("ai.toml"), "[other]\nx = 1\n").unwrap();
    let state_path = dir.join("state.toml");
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    m.attach_state(
        Some(state_path.clone()),
        PersistedState::default(),
        false,
    );
    open_ai(&mut m, "http://127.0.0.1:9");
    form_add_provider(&mut m, "Local", "http://localhost:11434/v1", "");
    drop(home_env);
    assert!(m.ai.form.is_none(), "the form closed on confirm");
    assert_eq!(m.state_ai.providers.len(), 1);
    assert_eq!(m.state_ai.providers[0].name, "Local");
    assert_eq!(
        m.ai.session.config().map(|c| c.provider_name.as_str()),
        Some("Local"),
        "the new provider is active"
    );
    let text = std::fs::read_to_string(&state_path).unwrap();
    assert!(
        text.contains("[[ai_providers]]") && text.contains("\"Local\""),
        "the provider persisted to state: {text}"
    );
    // ai.toml was NOT touched.
    assert_eq!(
        std::fs::read_to_string(cfg_dir.join("ai.toml")).unwrap(),
        "[other]\nx = 1\n"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn form_add_provider_appends_to_a_plain_ai_toml() {
    // A temp HOME whose ai.toml is the plain v1 flat
    // shape: the new provider is appended, existing
    // bytes untouched.
    let dir = std::env::temp_dir().join(format!("gev-ai-form2-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    let original = "base_url = \"https://openrouter.ai/api/v1\"\nmodel = \"m/1\"\napi_key_env = \"K\"\n";
    std::fs::write(cfg_dir.join("ai.toml"), original).unwrap();
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    // A6g: state is attached (as production always
    // attaches it) so the form's confirm can run
    // through the management layer.
    m.attach_state(
        Some(dir.join("state.toml")),
        PersistedState::default(),
        false,
    );
    open_ai(&mut m, "http://127.0.0.1:9");
    form_add_provider(&mut m, "Local", "http://localhost:11434/v1", "");
    drop(home_env);
    assert!(m.state_ai.providers.is_empty(), "nothing went to state");
    let after = std::fs::read_to_string(cfg_dir.join("ai.toml")).unwrap();
    assert!(after.starts_with(original), "existing bytes untouched");
    assert!(after.contains("[[providers]]"), "the entry was appended");
    assert!(after.contains("name = \"Local\""));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn form_add_provider_surfaces_an_append_failure_without_falling_back() {
    // A6c-3: a directory where ai.toml belongs.
    // The append cannot even re-read the file
    // inside the lock — a persistence failure
    // (ReadFailed), NOT the gate's ineligibility
    // verdict. The failure must surface as what
    // it is: the form reopens with the error, the
    // provider is added nowhere, and the state
    // fallback does NOT silently absorb it (the
    // state route is a separate strict operation,
    // reached only by the ineligibility verdict —
    // see the foreign-table test above).
    let dir = std::env::temp_dir().join(format!("gev-ai-form3-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(cfg_dir.join("ai.toml")).unwrap();
    let state_path = dir.join("state.toml");
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    m.attach_state(Some(state_path.clone()), PersistedState::default(), false);
    open_ai(&mut m, "http://127.0.0.1:9");
    form_add_provider(&mut m, "Local", "http://localhost:11434/v1", "");
    drop(home_env);
    let form =
        m.ai.form
            .as_ref()
            .expect("the form reopened on the failure");

    assert!(
        form.error
            .as_deref()
            .is_some_and(|e| e.contains("could not be saved to ai.toml")),
        "the failure is surfaced as a failure: {:?}",
        form.error
    );
    assert_eq!(
        m.ai.providers.len(),
        1,
        "nothing was added to the working list"
    );
    assert!(
        m.state_ai.providers.is_empty(),
        "no silent state fallback for a persistence failure"
    );
    assert!(
        !state_path.exists(),
        "no state write happened for the failed add"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn form_rejects_a_duplicate_name_and_an_empty_endpoint() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = form_test_panel("form-dup");
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    // Follow-up 4: the add row opens the preset
    // menu; "Custom…" opens the form (on Name,
    // empty).
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.form.is_some());
    // Name duplicates the existing "stub" provider.
    for c in "stub".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    press(&mut m, KeyCode::Tab);
    for c in "http://x/v1".chars() {
        press(&mut m, KeyCode::Char(c));
    }
    // Follow-up 5's order: step over the (empty)
    // API-key row to Auth, and confirm there.
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Tab);
    press(&mut m, KeyCode::Enter);
    let form = m.ai.form.as_ref().expect("the form stayed open");
    assert!(
        form.error
            .as_deref()
            .is_some_and(|e| e.contains("already exists")),
        "the duplicate is refused: {:?}",
        form.error
    );
    // Esc cancels without adding anything.
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.form.is_none());
    assert_eq!(m.ai.providers.len(), 1);
}

// ------------------------------------------------
// A6a characterization: provider management — the
// panel merge, the ai_apply_provider ≡ resolve()
// equivalence, state writes through the panel, and
// the add-provider form's validation. These tests
// pin the behavior of the code the A6 programme
// moves. The one divergence A6a found (the
// padded-override cell) was corrected in A6b with
// Jojo's approval; its test now pins the unified
// behavior and records the history there.
// ------------------------------------------------

/// A6a: open the REAL panel (`open_ai_panel`)
/// against a temp HOME whose ai.toml is `ai_toml`
/// (None: no file — the template is created on open
/// and loads as the built-in defaults), with `state`
/// installed as the model's AI slice. The caller
/// holds HOME_LOCK for the whole test, as every
/// $HOME-pointing test does. Returns the home (it
/// keeps HOME pointed and the dir alive) and the
/// opened model.
fn a6a_open_panel(
    tag: &str,
    ai_toml: Option<&str>,
    state: &gev_ai::aistate::AiSlice,
) -> (ConfigHome, Model) {
    let home = ConfigHome::new(tag);
    if let Some(text) = ai_toml {
        home.write_ai_toml(text);
    }
    // Logging stays off for these pins regardless of
    // the ambient environment: the merge and the
    // resolution are what is being characterized.
    let _log_env = EnvRestore::remove("GEV_AI_LOG_DIR");
    let mut m = two_root_model();
    m.state_ai = state.clone();
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    (home, m)
}

/// A provider literal for merge expectations.
fn a6a_prov(name: &str, base_url: &str, model: &str, api_key_env: &str) -> ai::Provider {
    ai::Provider {
        name: name.to_string(),
        base_url: base_url.to_string(),
        model: model.to_string(),
        api_key_env: api_key_env.to_string(),
        auth: ai::AuthMethod::derive(api_key_env),
        credential: String::new(),
    }
}

/// A state-fallback provider literal.
fn a6a_added(name: &str, base_url: &str, model: &str, api_key_env: &str) -> gev_ai::aistate::AddedProvider {
    gev_ai::aistate::AddedProvider {
        name: name.to_string(),
        base_url: base_url.to_string(),
        model: model.to_string(),
        api_key_env: api_key_env.to_string(),
        auth: ai::AuthMethod::derive(api_key_env),
        credential: String::new(),
        unknown: Vec::new(),
    }
}

const A6A_TWO_PROVIDERS: &str = "provider = \"Beta\"\n\
[[providers]]\nname = \"Alpha\"\nbase_url = \"https://alpha.example/v1\"\napi_key_env = \"GEV_A6A_ALPHA_KEY\"\nmodel = \"alpha/m1\"\n\
[[providers]]\nname = \"Beta\"\nbase_url = \"https://beta.example/v1\"\nmodel = \"beta/m2\"\n";

#[test]
fn a6a_merge_file_only_with_selector() {
    // Group 1: with no state at all, the merged list
    // is exactly the file's list, and the config's
    // `provider` selector picks the active entry.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = format!("system_prompt_extra = \"be terse\"\n{A6A_TWO_PROVIDERS}");
    let (_home, m) = a6a_open_panel("a6a-g1-file", Some(&text), &gev_ai::aistate::AiSlice::default());
    assert_eq!(
        m.ai.providers,
        vec![
            a6a_prov("Alpha", "https://alpha.example/v1", "alpha/m1", "GEV_A6A_ALPHA_KEY"),
            a6a_prov("Beta", "https://beta.example/v1", "beta/m2", ""),
        ]
    );
    assert_eq!(m.ai.active_provider, 1, "the selector names Beta");
    assert_eq!(
        m.ai.session.config().map(|c| c.system_prompt_extra.as_str()),
        Some("be terse"),
        "the shared layer rides along into the applied config"
    );
}

#[test]
fn a6a_merge_name_clash_file_wins() {
    // Group 1: a state fallback whose name clashes
    // with a file provider is dropped — the file's
    // entry (its URL, model, key env) is the merged
    // one, and a state pick of that name lands on
    // the file's entry.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = "[[providers]]\nname = \"Local\"\nbase_url = \"https://file.example/v1\"\napi_key_env = \"FILE_KEY\"\nmodel = \"file/m\"\n";
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Local".to_string()),
        providers: vec![a6a_added("Local", "https://state.example/v1", "state/m", "STATE_KEY")],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, m) = a6a_open_panel("a6a-g1-clash", Some(text), &state);
    assert_eq!(
        m.ai.providers,
        vec![a6a_prov("Local", "https://file.example/v1", "file/m", "FILE_KEY")],
        "the state twin never joins the list"
    );
    assert_eq!(m.ai.active_provider, 0);
}

#[test]
fn a6a_merge_fallback_only_provider_appends_with_its_fields() {
    // Group 1: a state fallback with no file twin is
    // appended AFTER the file's list, its four
    // fields carried across verbatim.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = "[[providers]]\nname = \"File\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file/m\"\n";
    let state = gev_ai::aistate::AiSlice {
        providers: vec![a6a_added("Solo", "http://solo.example/v1", "solo/m", "SOLO_KEY")],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, m) = a6a_open_panel("a6a-g1-fallback", Some(text), &state);
    assert_eq!(
        m.ai.providers,
        vec![
            a6a_prov("File", "https://file.example/v1", "file/m", ""),
            a6a_prov("Solo", "http://solo.example/v1", "solo/m", "SOLO_KEY"),
        ]
    );
    assert_eq!(m.ai.active_provider, 0, "no pick, no selector: the first entry");
}

#[test]
fn a6a_merge_empty_inputs_yield_the_built_in_default() {
    // Group 1: no ai.toml (the template is created
    // and loads as the defaults) and an empty state
    // slice merge to exactly the built-in default
    // provider, active.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, m) = a6a_open_panel("a6a-g1-empty", None, &gev_ai::aistate::AiSlice::default());
    assert_eq!(m.ai.providers, vec![ai::Provider::default_openrouter()]);
    assert_eq!(m.ai.active_provider, 0);
}

#[test]
fn a6a_merge_state_pick_selects_a_fallback_provider() {
    // Group 1: the remembered pick can name a
    // state-fallback provider; it resolves to that
    // provider's position in the merged list.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = "[[providers]]\nname = \"File\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file/m\"\n";
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Solo".to_string()),
        providers: vec![a6a_added("Solo", "http://solo.example/v1", "solo/m", "")],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, m) = a6a_open_panel("a6a-g1-pickfb", Some(text), &state);
    assert_eq!(m.ai.providers.len(), 2);
    assert_eq!(m.ai.active_provider, 1, "the pick lands on the fallback entry");
}

#[test]
fn a6a_merge_stale_state_pick_falls_back_to_the_selector() {
    // Group 1: a remembered pick naming nothing in
    // the merged list is ignored; the config's
    // selector decides instead.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let state = gev_ai::aistate::AiSlice {
        provider: Some("Gone".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, m) = a6a_open_panel("a6a-g1-stale", Some(A6A_TWO_PROVIDERS), &state);
    assert_eq!(m.ai.providers.len(), 2);
    assert_eq!(m.ai.active_provider, 1, "the selector's Beta, not index 0");
}

#[test]
fn a6a_merge_clash_check_is_case_sensitive() {
    // Group 1: the merge's clash check is an exact
    // string comparison — a fallback differing only
    // by case is NOT a clash and joins the list.
    // (The add-provider FORM's duplicate check is
    // case-insensitive; the merge's is not. Both
    // facts are pinned, here and in group 5.)
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = "[[providers]]\nname = \"Mixed\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file/m\"\n";
    let state = gev_ai::aistate::AiSlice {
        providers: vec![a6a_added("mixed", "http://state.example/v1", "state/m", "")],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, m) = a6a_open_panel("a6a-g1-case", Some(text), &state);
    assert_eq!(
        m.ai.providers,
        vec![
            a6a_prov("Mixed", "https://file.example/v1", "file/m", ""),
            a6a_prov("mixed", "http://state.example/v1", "state/m", ""),
        ]
    );
}

#[test]
fn a6a_merge_duplicate_state_fallbacks_keep_the_first() {
    // Group 1: two state fallbacks with the same
    // name — the merge's clash check runs against
    // the growing list, so only the first joins.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = "[[providers]]\nname = \"File\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file/m\"\n";
    let state = gev_ai::aistate::AiSlice {
        providers: vec![
            a6a_added("Dup", "http://first.example/v1", "first/m", ""),
            a6a_added("Dup", "http://second.example/v1", "second/m", ""),
        ],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (_home, m) = a6a_open_panel("a6a-g1-dupfb", Some(text), &state);
    assert_eq!(
        m.ai.providers,
        vec![
            a6a_prov("File", "https://file.example/v1", "file/m", ""),
            a6a_prov("Dup", "http://first.example/v1", "first/m", ""),
        ]
    );
}

/// A6a group 2: the engine-side counterpart. Build
/// the merged provider set from the parsed file
/// set and the state slice through the engine's
/// one assembly (A7e: `merged_with_state` — file
/// list + state fallbacks appended, file wins
/// clashes, the slice's removal blocks threaded;
/// before A7e this twin hand-wrote that assembly,
/// and its hand copy notably threaded NO blocks —
/// it cloned the parsed set's always-empty field).
/// Then resolve the engine's way: the pick first
/// (to learn which provider the override belongs
/// to), then with that provider's remembered
/// override applied. The twin's remaining
/// independence is exactly this two-phase override
/// application, which is the panel behaviour under
/// test; the assembly it shares with the panel is
/// the point of the consolidation, not a gap in
/// the equivalence.
fn a6a_engine_config(
    parsed: &ai::AiProviders,
    state: &gev_ai::aistate::AiSlice,
) -> ai::AiConfig {
    let merged = parsed.merged_with_state(state);
    let pick = merged.resolve(state.provider.as_deref(), None);
    merged.resolve(
        state.provider.as_deref(),
        state.model_for(&pick.provider_name),
    )
}

/// Group 2 driver: open the panel on a fixture and
/// assert the panel's effective config equals the
/// engine's resolution of the same inputs,
/// field-for-field. Returns both configs for any
/// cell-specific assertions.
fn a6a_assert_equivalent(
    tag: &str,
    ai_toml: Option<&str>,
    state: &gev_ai::aistate::AiSlice,
) -> (ai::AiConfig, ai::AiConfig) {
    let (_home, m) = a6a_open_panel(tag, ai_toml, state);
    let parsed = ai::load_providers();
    let engine = a6a_engine_config(&parsed, state);
    let panel = m
        .ai
        .session
        .config()
        .expect("the open applied a provider")
        .clone();
    assert_eq!(panel, engine, "panel and engine resolution agree");
    (panel, engine)
}

#[test]
fn a6a_equiv_selector_active_with_a_model_override() {
    // Group 2: the config selector picks Beta; the
    // remembered override for Beta beats its file
    // model — identically on both paths.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let mut state = gev_ai::aistate::AiSlice::default();
    state.set_model("Beta", "picked/beta");
    let (panel, _engine) = a6a_assert_equivalent("a6a-g2-sel", Some(A6A_TWO_PROVIDERS), &state);
    assert_eq!(panel.provider_name, "Beta");
    assert_eq!(panel.model, "picked/beta");
    assert_eq!(panel.base_url, "https://beta.example/v1");
}

#[test]
fn a6a_equiv_state_pick_of_a_fallback_provider_with_override() {
    // Group 2: the active provider exists ONLY as a
    // state fallback; both paths resolve it with
    // its remembered override.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let text = "[[providers]]\nname = \"File\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file/m\"\n";
    let mut state = gev_ai::aistate::AiSlice {
        provider: Some("Solo".to_string()),
        providers: vec![a6a_added("Solo", "http://solo.example/v1", "solo/m", "")],
        ..gev_ai::aistate::AiSlice::default()
    };
    state.set_model("Solo", "picked/solo");
    let (panel, _engine) = a6a_assert_equivalent("a6a-g2-fb", Some(text), &state);
    assert_eq!(panel.provider_name, "Solo");
    assert_eq!(panel.model, "picked/solo");
}

#[test]
fn a6a_equiv_stale_pick_and_blank_override_fall_back() {
    // Group 2: a stale pick falls back to the
    // selector on both paths, and a whitespace-only
    // override (an in-memory value the state-file
    // parser would have dropped, but the slice can
    // hold) is ignored by both — the provider's own
    // model stands.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let mut state = gev_ai::aistate::AiSlice {
        provider: Some("Gone".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    state.set_model("Beta", "   ");
    let (panel, _engine) = a6a_assert_equivalent("a6a-g2-blank", Some(A6A_TWO_PROVIDERS), &state);
    assert_eq!(panel.provider_name, "Beta");
    assert_eq!(panel.model, "beta/m2");
}

#[test]
fn a6a_equiv_override_for_another_provider_is_inert() {
    // Group 2: an override recorded for a provider
    // that is not the active one affects neither
    // path — overrides are per-provider by name.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let mut state = gev_ai::aistate::AiSlice::default();
    state.set_model("Beta", "picked/beta");
    let text = "provider = \"Alpha\"\n[[providers]]\nname = \"Alpha\"\nbase_url = \"https://alpha.example/v1\"\nmodel = \"alpha/m1\"\n[[providers]]\nname = \"Beta\"\nbase_url = \"https://beta.example/v1\"\nmodel = \"beta/m2\"\n";
    let (panel, _engine) = a6a_assert_equivalent("a6a-g2-inert", Some(text), &state);
    assert_eq!(panel.provider_name, "Alpha");
    assert_eq!(panel.model, "alpha/m1");
}

#[test]
fn a6a_equiv_padded_model_override_unified_trimmed() {
    // Group 2 — the former DIVERGENCE, corrected in
    // A6b. As characterized in A6a, a model override
    // carrying surrounding whitespace resolved
    // DIFFERENTLY on the two paths: the panel's
    // `ai_apply_provider` applied the remembered
    // override VERBATIM ("  picked/padded  " — it
    // only checked the trimmed value was non-empty),
    // while the engine's `resolve()` TRIMMED it
    // ("picked/padded"). Every other field agreed.
    // Jojo approved adopting the engine's trimmed
    // behavior as the unified one, and A6b's
    // consolidation (the panel resolving through
    // `config_for`, the assembly half of `resolve()`)
    // made it so. This test now pins the CORRECTED
    // behavior — both paths yield the trimmed model
    // and the configs agree in full — and serves as
    // its regression coverage; the A6a record above
    // is retained deliberately, not erased.
    //
    // The padded value is production-reachable: the
    // state-file parser keeps a quoted override's
    // padding (pinned first, below), so a
    // hand-edited state.toml is exactly the input
    // the correction governs.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    // Reachability: the padded override survives
    // the state file's own parser.
    let dir = std::env::temp_dir().join(format!("gev-a6a-g2-pad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state_path = dir.join("state.toml");
    std::fs::write(
        &state_path,
        "preset = \"Default\"\ncompact = false\ncomments = false\nai_provider = \"Pad\"\n\n[ai_models]\n\"Pad\" = \"  picked/padded  \"\n",
    )
    .unwrap();
    let stored = crate::state::load_from_path(&state_path);
    assert_eq!(
        stored.ai.model_for("Pad"),
        Some("  picked/padded  "),
        "the parser keeps the padding — the padded input is reachable"
    );
    let _ = std::fs::remove_dir_all(&dir);

    let text = "[[providers]]\nname = \"Pad\"\nbase_url = \"https://pad.example/v1\"\nmodel = \"pad/default\"\n";
    let mut state = gev_ai::aistate::AiSlice {
        provider: Some("Pad".to_string()),
        ..gev_ai::aistate::AiSlice::default()
    };
    state.set_model("Pad", "  picked/padded  ");
    let (_home, m) = a6a_open_panel("a6a-g2-pad", Some(text), &state);
    let parsed = ai::load_providers();
    let engine = a6a_engine_config(&parsed, &state);
    let panel = m.ai.session.config().expect("a config").clone();
    // Same provider, same everything — and, since
    // the A6b correction, the same model: both paths
    // trim the override, and the configs agree in
    // full. (In A6a the panel's model here was
    // "  picked/padded  " — verbatim — against the
    // engine's trimmed value.)
    assert_eq!(panel.provider_name, "Pad");
    assert_eq!(engine.provider_name, "Pad");
    assert_eq!(panel.base_url, engine.base_url);
    assert_eq!(panel.api_key_env, engine.api_key_env);
    assert_eq!(panel.system_prompt_extra, engine.system_prompt_extra);
    assert_eq!(panel.context_policy, engine.context_policy);
    assert_eq!(panel.model, "picked/padded", "the panel now trims the override too");
    assert_eq!(engine.model, "picked/padded", "resolve() trims the override");
    assert_eq!(panel, engine, "the unified behavior: the configs agree in full");
}

#[test]
fn a6a_panel_state_write_preserves_the_view_triple() {
    // Group 3 (panel level): a switcher write
    // through the panel's own persistence carries
    // the stored view triple through untouched and
    // lands the AI-slice change beside it. (The
    // writer/reader round-trip itself is pinned in
    // state.rs; this pins that the PANEL's writes
    // go through it with the model's effective
    // triple, not a reconstructed one.)
    //
    // A6c-2 setup note: the stored state is seeded
    // into the file before attaching. The old
    // wholesale writer serialized the model's
    // memory, so the original setup could hand
    // attach a state the file never held; the
    // transaction writer applies ops to the file's
    // fresh contents, so the premise production
    // always satisfies — attach's `stored` IS the
    // file's loaded state (main loads it from this
    // path) — is made true here explicitly. The
    // assertions below are the A6a ones, unchanged.
    let dir = std::env::temp_dir().join(format!("gev-a6a-g3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("state.toml");
    std::fs::write(
        &path,
        "preset = \"Matrix\"\ncompact = true\ncomments = false\nai_provider = \"stub\"\n",
    )
    .unwrap();
    let stored = PersistedState {
        preset: Some("Matrix".to_string()),
        compact: Some(true),
        comments: Some(false),
        ai: gev_ai::aistate::AiSlice {
            provider: Some("stub".to_string()),
            ..gev_ai::aistate::AiSlice::default()
        },
    };
    let mut m = two_root_model();
    m.attach_state(Some(path.clone()), stored, false);
    open_ai(&mut m, "http://127.0.0.1:9");
    m.ai.models_cache
        .push(("stub".to_string(), Ok(stub_models())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    // Filter to the free model and pick it: an
    // AI-slice write through persist_state.
    press(&mut m, KeyCode::Char('f'));
    press(&mut m, KeyCode::Char('r'));
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.state_ai.model_for("stub"),
        Some("vendor/free-one:free")
    );
    let back = crate::state::load_from_path(&path);
    assert_eq!(back.preset, Some("Matrix".to_string()), "the preset survived");
    assert_eq!(back.compact, Some(true), "compact survived");
    assert_eq!(back.comments, Some(false), "comments survived");
    assert_eq!(back.ai.provider.as_deref(), Some("stub"));
    assert_eq!(
        back.ai.model_for("stub"),
        Some("vendor/free-one:free"),
        "the pick landed beside the preserved triple"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn form_rejects_an_empty_name_and_typing_clears_the_error() {
    // Group 5: a name is required. The refusal is
    // the shared name/URL message, the form stays
    // open with nothing added, and the error clears
    // as soon as the user types again.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = form_test_panel("form-empty-name");
    form_add_provider(&mut m, "", "http://x.example/v1", "");
    let form = m.ai.form.as_ref().expect("the form stayed open");
    assert_eq!(
        form.error.as_deref(),
        Some("a provider needs a name and a base URL")
    );
    assert_eq!(m.ai.providers.len(), 1, "nothing was added");
    assert!(m.state_ai.providers.is_empty());
    // Typing into the field clears the error.
    press(&mut m, KeyCode::Char('L'));
    let form = m.ai.form.as_ref().expect("the form is still open");
    assert_eq!(form.error, None, "typing cleared the error");
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.form.is_none());
}

#[test]
fn form_rejects_an_empty_or_whitespace_only_base_url() {
    // Group 5: the base URL is required, and the
    // check runs on the TRIMMED value — a
    // whitespace-only URL is as empty as no URL.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = form_test_panel("form-empty-url");
    form_add_provider(&mut m, "Local", "", "");
    let form = m.ai.form.as_ref().expect("the form stayed open");
    assert_eq!(
        form.error.as_deref(),
        Some("a provider needs a name and a base URL")
    );
    assert_eq!(m.ai.providers.len(), 1);
    press(&mut m, KeyCode::Esc);
    form_add_provider(&mut m, "Local", "   ", "");
    let form = m.ai.form.as_ref().expect("the form stayed open again");
    assert_eq!(
        form.error.as_deref(),
        Some("a provider needs a name and a base URL"),
        "whitespace trims to empty"
    );
    assert_eq!(m.ai.providers.len(), 1, "still nothing added");
    press(&mut m, KeyCode::Esc);
}

#[test]
fn form_rejects_a_duplicate_name_case_insensitively() {
    // Group 5: the form's duplicate check ignores
    // case — "STUB" collides with the existing
    // "stub" even though the panel merge's clash
    // check (group 1) is case-sensitive. The error
    // names the name as typed (trimmed).
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let (_home, mut m) = form_test_panel("form-dup-case");
    form_add_provider(&mut m, "STUB", "http://x.example/v1", "");
    let form = m.ai.form.as_ref().expect("the form stayed open");
    assert_eq!(
        form.error.as_deref(),
        Some("a provider named STUB already exists")
    );
    assert_eq!(m.ai.providers.len(), 1, "nothing was added");
    assert!(m.state_ai.providers.is_empty());
    press(&mut m, KeyCode::Esc);
}

#[test]
fn form_trims_every_field_and_strips_trailing_url_slashes() {
    // Group 5: every field is trimmed on confirm,
    // and the base URL additionally loses ALL its
    // trailing slashes. Driven through the state
    // fallback (an unappendable ai.toml) so the
    // stored entry itself can be asserted.
    let dir = std::env::temp_dir().join(format!("gev-a6a-g5-{}", std::process::id()));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(cfg_dir.join("ai.toml"), "[other]\nx = 1\n").unwrap();
    let state_path = dir.join("state.toml");
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home_env = EnvRestore::set("HOME", dir.as_os_str());
    let mut m = two_root_model();
    m.attach_state(
        Some(state_path.clone()),
        PersistedState::default(),
        false,
    );
    open_ai(&mut m, "http://127.0.0.1:9");
    form_add_provider(
        &mut m,
        "  Local  ",
        "http://localhost:11434/v1///",
        "  GEV_A6A_FORM_KEY  ",
    );
    drop(home_env);
    assert!(m.ai.form.is_none(), "the form closed on confirm");
    // Follow-up 4: the form has no Model field —
    // the stored entry's model is empty (the model
    // is chosen in the model dropdown); the fields
    // the form still owns are trimmed as before.
    assert_eq!(
        m.state_ai.providers,
        vec![a6a_added("Local", "http://localhost:11434/v1", "", "GEV_A6A_FORM_KEY")],
        "the stored entry carries the trimmed fields"
    );
    let active = &m.ai.providers[m.ai.active_provider];
    assert_eq!(active.name, "Local");
    assert_eq!(active.base_url, "http://localhost:11434/v1");
    assert_eq!(
        m.ai.session.config().map(|c| c.provider_name.as_str()),
        Some("Local"),
        "the trimmed provider is the active one"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------
// A6f-1 characterization: the provider-management
// rules at OPERATION level — the level the future
// management layer (A6f-2/3) will own. The A6a pins
// above characterize the form and the merge
// separately; these pins state the combined facts
// the management operations must absorb: validation
// runs against the EFFECTIVE (merged) list, it runs
// before the append/fallback home decision, and a
// fallback shadowed by a file provider stays alive
// in its own home. All pins are against unmodified
// behavior; the identity asymmetry they exercise
// (merge case-sensitive, validation
// case-insensitive) is OD-1 in the A6f-1 decision
// document — under I-3 both rules stand as pinned
// here.
// ------------------------------------------------

#[test]
fn a6f1_form_duplicate_check_covers_fallback_names_case_insensitively() {
    // Operation level: the form's duplicate check
    // runs against the merged effective list, which
    // includes state fallbacks — a name that exists
    // ONLY as a fallback still blocks an add, in
    // any case. (Group 5 pinned the check against a
    // session provider; this pins its reach across
    // the merge, which is the list a management
    // `add` will validate against.)
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let state = gev_ai::aistate::AiSlice {
        providers: vec![a6a_added("Solo", "http://solo.example/v1", "solo/m", "")],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (home, mut m) = a6a_open_panel("a6f1-dupfb", None, &state);
    // A6g: the form's confirm runs through the
    // management layer, which validates against
    // the homes on disk — seed the state file the
    // a6a setup held in memory and attach it, as
    // production does.
    let a6g_state_path = home.config_dir().join("state.toml");
    std::fs::write(
        &a6g_state_path,
        "[[ai_providers]]\nname = \"Solo\"\nbase_url = \"http://solo.example/v1\"\napi_key_env = \"\"\nmodel = \"solo/m\"\n",
    )
    .unwrap();
    m.attach_state(
        Some(a6g_state_path.clone()),
        crate::state::load_from_path(&a6g_state_path),
        false,
    );
    assert_eq!(m.ai.providers.len(), 2, "template default + the fallback");
    // A6g completion follow-up 2: the built-in
    // default is a Stored provider now, so the
    // panel opened with its key prompt up (no key
    // has ever been stored on this home). Esc
    // cancels it — the provider stays configured
    // but unauthenticated — and the form flow
    // proceeds as before.
    if m.ai.credential_form.is_some() {
        press(&mut m, KeyCode::Esc);
    }
    form_add_provider(&mut m, "SOLO", "http://x.example/v1", "");
    let form = m.ai.form.as_ref().expect("the form stayed open");
    assert_eq!(
        form.error.as_deref(),
        Some("a provider named SOLO already exists"),
        "the fallback's name blocks the add, case-insensitively"
    );
    assert_eq!(m.ai.providers.len(), 2, "nothing was added");
    assert_eq!(m.state_ai.providers.len(), 1, "no second fallback copy");
    let text = std::fs::read_to_string(home.ai_toml_path()).unwrap();
    assert!(
        !text.contains("SOLO"),
        "nothing was appended to ai.toml either: {text}"
    );
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.form.is_none());
}

#[test]
fn a6f1_form_validation_precedes_the_home_decision() {
    // Operation level: with a gate-ineligible
    // ai.toml (a foreign table — every add would
    // take the state-fallback home), a duplicate
    // name is still refused by validation BEFORE
    // any home is chosen: the fallback does not
    // gain a second copy of the name, and ai.toml
    // is untouched. Validation is not a property
    // of either home; it runs against the
    // effective list first.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let state = gev_ai::aistate::AiSlice {
        providers: vec![a6a_added("Local", "http://local.example/v1", "local/m", "")],
        ..gev_ai::aistate::AiSlice::default()
    };
    let (home, mut m) = a6a_open_panel("a6f1-valfirst", Some("[other]\nx = 1\n"), &state);
    // A6g: as in the pin above — the fallback the
    // a6a setup held in memory is seeded to disk
    // and attached, so the management-layer
    // confirm validates against it.
    let a6g_state_path = home.config_dir().join("state.toml");
    std::fs::write(
        &a6g_state_path,
        "[[ai_providers]]\nname = \"Local\"\nbase_url = \"http://local.example/v1\"\napi_key_env = \"\"\nmodel = \"local/m\"\n",
    )
    .unwrap();
    m.attach_state(
        Some(a6g_state_path.clone()),
        crate::state::load_from_path(&a6g_state_path),
        false,
    );
    assert_eq!(m.ai.providers.len(), 2, "built-in default + the fallback");
    // A6g completion follow-up 2: as in the pin
    // above — the Stored default's key prompt is
    // up; Esc cancels it before the form flow.
    if m.ai.credential_form.is_some() {
        press(&mut m, KeyCode::Esc);
    }
    form_add_provider(&mut m, "local", "http://x.example/v1", "");
    let form = m.ai.form.as_ref().expect("the form stayed open");
    assert_eq!(
        form.error.as_deref(),
        Some("a provider named local already exists")
    );
    assert_eq!(
        m.state_ai.providers.len(),
        1,
        "validation fired before the fallback push could duplicate the name"
    );
    assert_eq!(
        std::fs::read_to_string(home.ai_toml_path()).unwrap(),
        "[other]\nx = 1\n",
        "ai.toml untouched"
    );
    press(&mut m, KeyCode::Esc);
    assert!(m.ai.form.is_none());
}

#[test]
fn a6f1_shadowed_fallback_survives_a_panel_state_write() {
    // Operation level: a state fallback whose name
    // exactly matches a file provider is shadowed
    // — it never joins the effective list (group 1)
    // — but it remains a live definition in its own
    // home: a panel-driven state write (here, a
    // model pick) leaves it in state.toml with its
    // own fields intact. The management layer will
    // edit/remove it in that home (§3 of the A6f
    // brief), so its survival through unrelated
    // writes is pinned now.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("a6f1-shadow");
    home.write_ai_toml(
        "[[providers]]\nname = \"Local\"\nbase_url = \"https://file.example/v1\"\napi_key_env = \"FILE_KEY\"\nmodel = \"file/m\"\n",
    );
    let state_path = home.dir.join("state.toml");
    std::fs::write(
        &state_path,
        "[[ai_providers]]\nname = \"Local\"\nbase_url = \"https://state.example/v1\"\napi_key_env = \"STATE_KEY\"\nmodel = \"state/m\"\n",
    )
    .unwrap();
    let stored = PersistedState {
        ai: gev_ai::aistate::AiSlice {
            providers: vec![a6a_added(
                "Local",
                "https://state.example/v1",
                "state/m",
                "STATE_KEY",
            )],
            ..gev_ai::aistate::AiSlice::default()
        },
        ..PersistedState::default()
    };
    let _log_env = EnvRestore::remove("GEV_AI_LOG_DIR");
    let mut m = two_root_model();
    m.attach_state(Some(state_path.clone()), stored, false);
    m.open_ai_panel();
    assert!(m.ai.open, "the panel opened");
    assert_eq!(
        m.ai.providers,
        vec![a6a_prov("Local", "https://file.example/v1", "file/m", "FILE_KEY")],
        "the shadowed fallback is not in the effective list"
    );
    // A panel state write that has nothing to do
    // with the fallback: pick a model for the
    // active (file) provider.
    m.ai.models_cache
        .push(("Local".to_string(), Ok(stub_models())));
    press_ctrl(&mut m, KeyCode::Char('p'));
    press(&mut m, KeyCode::Char('f'));
    press(&mut m, KeyCode::Char('r'));
    press(&mut m, KeyCode::Enter);
    assert_eq!(
        m.state_ai.model_for("Local"),
        Some("vendor/free-one:free"),
        "the model pick landed"
    );
    let back = crate::state::load_from_path(&state_path);
    assert_eq!(
        back.ai.providers,
        vec![a6a_added(
            "Local",
            "https://state.example/v1",
            "state/m",
            "STATE_KEY"
        )],
        "the shadowed fallback survived the write, fields intact"
    );
    assert_eq!(
        back.ai.model_for("Local"),
        Some("vendor/free-one:free"),
        "and the pick landed beside it"
    );
}

// ------------------------------------------------
// Rendered-text selection (view mode + AI panel;
// see `crate::textsel`).
// ------------------------------------------------

fn scroll_down(m: &mut Model, col: u16, row: u16) {
    m.handle_mouse(MouseEvent {
        kind: MouseEventKind::ScrollDown,
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    });
}

#[test]
fn view_click_toggles_on_release_and_a_drag_selects_instead() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    let expanded = m.expanded.clone();
    // Rows: 0 file header, 1 `fn a` header, 2 the
    // blank gap line, 3 `fn b` header (both sections
    // start collapsed in this synthetic model).
    // A press alone no longer toggles: the click
    // completes on release, so a drag can supersede
    // it. The row selection still lands on the press.
    mouse_down(&mut m, 4, 3);
    assert_eq!(m.expanded, expanded, "no toggle on press");
    assert_eq!(m.selected, 3, "the press selects the row");
    mouse_up(&mut m, 4, 3);
    assert_ne!(m.expanded, expanded, "the click toggles");
    assert!(m.selection.is_none(), "a plain click selects no text");
    // A drag across the first header selects rendered
    // text and toggles nothing.
    let expanded0 = m.expanded.clone();
    mouse_down(&mut m, 0, 1);
    mouse_drag(&mut m, 16, 1);
    mouse_up(&mut m, 16, 1);
    assert_eq!(m.expanded, expanded0, "a drag never toggles");
    let sel = m.selection.expect("the drag left a selection");
    assert_eq!(sel.region, crate::textsel::SelRegion::Outline);
    let _ = draw_text(&mut m, 80, 24);
    assert!(
        m.selection_text.contains("fn a"),
        "the copy text is the rendered row: {:?}",
        m.selection_text
    );
}

#[test]
fn view_ctrl_c_copies_only_with_a_selection() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    // No selection: Ctrl+C stays the established
    // no-op — nothing reaches the clipboard path.
    press_ctrl(&mut m, KeyCode::Char('c'));
    assert!(m.take_clipboard_osc52().is_none());
    assert!(m.status.is_none());
    // With a selection it copies and says so.
    mouse_down(&mut m, 0, 1);
    mouse_drag(&mut m, 8, 1);
    mouse_up(&mut m, 8, 1);
    let _ = draw_text(&mut m, 80, 24);
    press_ctrl(&mut m, KeyCode::Char('c'));
    let status = m.status.clone().unwrap_or_default();
    assert!(status.starts_with("copied "), "status: {status}");
    assert!(status.ends_with(" chars"), "status: {status}");
    assert!(
        m.take_clipboard_osc52().is_some(),
        "the OSC 52 payload was queued"
    );
}

#[test]
fn selection_clears_on_esc_scroll_and_other_keys() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    let drag = |m: &mut Model| {
        mouse_down(m, 0, 1);
        mouse_drag(m, 8, 1);
        mouse_up(m, 8, 1);
        assert!(m.selection.is_some());
    };
    // Esc clears the selection instead of quitting.
    drag(&mut m);
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!quit, "Esc with a selection does not quit");
    assert!(m.selection.is_none());
    // A scroll clears it too.
    drag(&mut m);
    scroll_down(&mut m, 4, 4);
    assert!(m.selection.is_none(), "scrolling clears the selection");
    // Any other key clears it as a side effect.
    drag(&mut m);
    press(&mut m, KeyCode::Down);
    assert!(m.selection.is_none(), "acting clears the selection");
}

#[test]
fn panel_drag_selects_transcript_text_and_ctrl_c_copies() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    open_ai(&mut m, "http://127.0.0.1:9");
    let _ = draw_text(&mut m, 80, 24);
    let outer = m.ai.outer_rect.expect("the panel was drawn");
    // Drag across the send-preview row: it sits
    // directly under the transcript area.
    let inner = m.ai.rect.expect("the panel inner rect");
    let row = inner.y + m.ai.last_visible as u16;
    assert!(row > outer.y && row < outer.y + outer.height);
    mouse_down(&mut m, outer.x + 1, row);
    mouse_drag(&mut m, outer.x + 12, row);
    mouse_up(&mut m, outer.x + 12, row);
    let sel = m.selection.expect("the panel drag selected");
    assert_eq!(sel.region, crate::textsel::SelRegion::Panel);
    let _ = draw_text(&mut m, 80, 24);
    assert!(
        !m.selection_text.trim().is_empty(),
        "the transcript text was captured: {:?}",
        m.selection_text
    );
    press_ctrl(&mut m, KeyCode::Char('c'));
    assert!(m.take_clipboard_osc52().is_some(), "the copy was queued");
    // Esc clears the selection, not the panel.
    mouse_down(&mut m, outer.x + 1, row);
    mouse_drag(&mut m, outer.x + 12, row);
    mouse_up(&mut m, outer.x + 12, row);
    assert!(m.selection.is_some());
    press(&mut m, KeyCode::Esc);
    assert!(m.selection.is_none());
    assert!(m.ai.open, "the panel stayed open");
}

// ------------------------------------------------
// Ask-on-selection: the outline text selection as
// the AI target (see `selection_target`).
// ------------------------------------------------

fn mouse_right(m: &mut Model, column: u16, row: u16) {
    mouse(m, MouseEventKind::Down(MouseButton::Right), column, row);
}

/// Drag-select rendered rows `y0..=y1` of the
/// outline (a two-root-style chrome-off viewport).
fn drag_rows(m: &mut Model, y0: u16, y1: u16) {
    mouse_down(m, 1, y0);
    mouse_drag(m, 12, y1);
    mouse_up(m, 12, y1);
    assert!(m.selection.is_some(), "the drag selected");
}

#[test]
fn selection_target_expands_a_folded_header_to_the_whole_section() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    // Rows: 0 file header, 1 `fn a` header (folded),
    // 2 the line-4 root row, 3 `fn b` header.
    drag_rows(&mut m, 1, 1);
    let (target, path) = m.selection_target().expect("a selection target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (1, 3));
    assert_eq!(
        target.blocks,
        vec![ai::TargetBlock {
            start_line: 1,
            end_line: 3,
            source: "fn a() {\n    x();\n}".to_string(),
        }]
    );
    // The selection IS section a: a contains it and
    // takes the outline marker.
    assert_eq!(path, Some(vec![0]));
    assert_eq!(target.container.as_deref(), Some("fn a() {"));
}

#[test]
fn selection_target_body_rows_are_their_lines_with_the_section_as_container() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows now: 0 header, 1 a header, 2 body line 2,
    // 3 body line 3, 4 root line 4, 5 b header.
    drag_rows(&mut m, 2, 3);
    let (target, path) = m.selection_target().expect("a selection target");
    assert_eq!(target.blocks.len(), 1);
    assert_eq!(
        (target.blocks[0].start_line, target.blocks[0].end_line),
        (2, 3)
    );
    assert_eq!(target.blocks[0].source, "    x();\n}");
    assert_eq!(path, Some(vec![0]));
    assert_eq!(target.container.as_deref(), Some("fn a() {"));
    // The context message names the selection and
    // its container, marks a's header in the
    // outline, and fences exactly lines 2–3.
    m.ai.session.set_config(ai_test_config("http://127.0.0.1:9"));
    m.ai.target = Some(target);
    m.ai.target_path = path;
    let messages = m.ai_pending_messages("What does this do?");
    let content = &messages[1].content;
    assert!(
        content.contains("Target: selection, lines 2-3 (in fn a() {)"),
        "{content}"
    );
    assert!(content.contains(">>> "), "the outline marks a: {content}");
    assert!(content.contains("```rust\n    x();\n}\n```"), "{content}");
    assert!(
        !content.contains("y();"),
        "nothing outside the selection: {content}"
    );
}

#[test]
fn selection_target_merges_a_body_line_and_the_gap_line_after_it() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Body line 3 (row 3) and the root gap line 4
    // (row 4) are adjacent in the source: one block,
    // and no single section contains the span.
    drag_rows(&mut m, 3, 4);
    let (target, path) = m.selection_target().expect("a selection target");
    assert_eq!(target.blocks.len(), 1, "adjacent lines merge");
    assert_eq!((target.start_line, target.end_line), (3, 4));
    assert_eq!(target.blocks[0].source, "}\n");
    assert_eq!(path, None);
    assert_eq!(target.container, None);
}

#[test]
fn selection_target_keeps_disjoint_ranges_as_labeled_blocks() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.expanded.insert(vec![1]);
    press(&mut m, KeyCode::Char('c')); // compact: the line-4 gap row vanishes
    // Rows now: 0 header, 1 a header, 2 body 2,
    // 3 body 3, 4 b header, 5 body 6, 6 body 7.
    drag_rows(&mut m, 3, 5);
    let (target, _) = m.selection_target().expect("a selection target");
    assert_eq!(
        target.blocks.len(),
        2,
        "the hidden gap splits the ranges: {:?}",
        target.blocks
    );
    assert_eq!(
        (target.blocks[0].start_line, target.blocks[0].end_line),
        (3, 3)
    );
    assert_eq!(
        (target.blocks[1].start_line, target.blocks[1].end_line),
        (5, 6)
    );
    assert_eq!(target.total_lines(), 3);
    // The context message labels each block.
    let msg = ai::context_message("two.rs", "rust", "", &target, "Why?");
    assert!(msg.contains("Lines 3–3:\n```rust\n}\n```"), "{msg}");
    assert!(
        msg.contains("Lines 5–6:\n```rust\nfn b() {\n    y();\n```"),
        "{msg}"
    );
}

/// Point HOME at a temp dir whose gev ai.toml names
/// a keyless stub provider, so pressing `a` opens
/// the panel against the stub. Restores HOME and
/// removes the dir on drop; pair with HOME_LOCK.
struct TempAiHome {
    dir: std::path::PathBuf,
    old_home: Option<std::ffi::OsString>,
}

impl TempAiHome {
    fn new(url: &str) -> TempAiHome {
        TempAiHome::with_policy(url, "full")
    }

    /// A home whose ai.toml selects the folded
    /// context policy (the established homes pin
    /// the `full` baseline).
    fn folded(url: &str) -> TempAiHome {
        TempAiHome::with_policy(url, "folded")
    }

    /// A home whose ai.toml selects the view
    /// context policy.
    fn view(url: &str) -> TempAiHome {
        TempAiHome::with_policy(url, "view")
    }

    fn with_policy(url: &str, policy: &str) -> TempAiHome {
        let dir = std::env::temp_dir().join(format!(
            "gev-ai-selhome-{}",
            std::process::id()
        ));
        let cfg_dir = dir.join(".config").join("gev");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        std::fs::write(
            cfg_dir.join("ai.toml"),
            format!(
                "base_url = \"{url}\"\nmodel = \"stub/model\"\napi_key_env = \"\"\ncontext_policy = \"{policy}\"\n"
            ),
        )
        .unwrap();
        let old_home = std::env::var_os("HOME");
        std::env::set_var("HOME", &dir);
        TempAiHome { dir, old_home }
    }
}

impl Drop for TempAiHome {
    fn drop(&mut self) {
        match &self.old_home {
            Some(v) => std::env::set_var("HOME", v),
            None => std::env::remove_var("HOME"),
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A temp HOME for the A2 config-loading
/// characterization tests: the directory starts
/// empty; the test writes (or doesn't) its own
/// `.config/gev/ai.toml`. Hold `HOME_LOCK` for the
/// whole test, like every $HOME-pointing test.
struct ConfigHome {
    dir: std::path::PathBuf,
    old_home: Option<std::ffi::OsString>,
}

impl ConfigHome {
    fn new(tag: &str) -> ConfigHome {
        let dir = std::env::temp_dir().join(format!(
            "gev-a2-config-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let old_home = std::env::var_os("HOME");
        std::env::set_var("HOME", &dir);
        ConfigHome { dir, old_home }
    }

    fn config_dir(&self) -> std::path::PathBuf {
        self.dir.join(".config").join("gev")
    }

    fn ai_toml_path(&self) -> std::path::PathBuf {
        self.config_dir().join("ai.toml")
    }

    fn write_ai_toml(&self, text: &str) {
        std::fs::create_dir_all(self.config_dir()).unwrap();
        std::fs::write(self.ai_toml_path(), text).unwrap();
    }
}

impl Drop for ConfigHome {
    fn drop(&mut self) {
        match &self.old_home {
            Some(v) => std::env::set_var("HOME", v),
            None => std::env::remove_var("HOME"),
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn ai_config_path_resolves_under_home_config_dir() {
    // A2 characterization: the default ai.toml
    // location is `<home>/.config/gev/ai.toml` —
    // beside theme.toml and state.toml.
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("path");
    assert_eq!(ai::ai_path(), Some(home.ai_toml_path()));
}

#[test]
fn ai_config_missing_file_loads_the_built_in_defaults() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let _home = ConfigHome::new("missing");
    assert_eq!(ai::load_providers(), ai::AiProviders::default());
    assert_eq!(ai::load_config(), ai::AiConfig::default());
}

#[test]
fn ai_config_file_loads_with_selector_and_per_field_fallback() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("file");
    home.write_ai_toml(
        "provider = \"Second\"\n\
         [[providers]]\nname = \"First\"\nbase_url = \"https://one.example/v1\"\nmodel = \"m1\"\napi_key_env = \"K1\"\n\
         [[providers]]\nname = \"Second\"\nbase_url = \"https://two.example/v1\"\n",
    );
    let providers = ai::load_providers();
    assert_eq!(providers.list.len(), 2);
    assert_eq!(providers.preferred.as_deref(), Some("Second"));
    // The effective config follows the file's
    // selector; fields the chosen entry omits stay
    // as the entry leaves them (model unchosen, key
    // env keyless) — no defaults are invented here.
    let cfg = ai::load_config();
    assert_eq!(cfg.provider_name, "Second");
    assert_eq!(cfg.base_url, "https://two.example/v1");
    assert_eq!(cfg.model, "", "an absent model stays unchosen");
    assert_eq!(cfg.api_key_env, "", "an absent key env is keyless");
    // Flat fields fill per field: only the model is
    // overridden, the rest fall back to the defaults.
    home.write_ai_toml("model = \"only/model\"\n");
    let cfg = ai::load_config();
    assert_eq!(cfg.model, "only/model");
    assert_eq!(cfg.base_url, ai::AiConfig::default().base_url);
    assert_eq!(cfg.api_key_env, ai::AiConfig::default().api_key_env);
}

#[test]
fn ai_config_malformed_or_unreadable_file_loads_the_defaults() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("bad");
    home.write_ai_toml("this is = = not toml");
    assert_eq!(ai::load_providers(), ai::AiProviders::default());
    assert_eq!(ai::load_config(), ai::AiConfig::default());
    // A directory where the file belongs cannot be
    // read as text: defaults again, never a panic.
    let _ = std::fs::remove_file(home.ai_toml_path());
    std::fs::create_dir_all(home.ai_toml_path()).unwrap();
    assert_eq!(ai::load_providers(), ai::AiProviders::default());
    assert_eq!(ai::load_config(), ai::AiConfig::default());
}

#[test]
fn ai_template_is_created_once_and_never_overwritten() {
    let _guard = lock_unpoisoned(&HOME_LOCK);
    let home = ConfigHome::new("template");
    let path = home.ai_toml_path();
    assert!(!path.exists());
    assert_eq!(ai::ensure_template(), Some(path.clone()));
    let written = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written, ai::AI_TEMPLATE);
    // The created template loads as the defaults.
    assert_eq!(ai::load_providers(), ai::AiProviders::default());
    // An existing file — template or hand-edited —
    // is never overwritten.
    std::fs::write(&path, "model = \"mine\"\n").unwrap();
    assert_eq!(ai::ensure_template(), Some(path.clone()));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "model = \"mine\"\n"
    );
}

#[test]
fn a_with_a_selection_asks_about_it_and_the_snapshot_survives_clearing() {
    let url = ai_stub(vec![ai_sse(&["Selection answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    // `a` is the one key that does not clear the
    // selection first: the panel opens with the
    // selection attached, and the highlight stays.
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    assert!(m.selection.is_some(), "the marker highlight survives");
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
    let preview = m.ai_preview();
    assert!(
        preview.starts_with("selection · lines 2–3 · 2 lines · "),
        "{preview}"
    );
    assert!(preview.contains("stub/model"), "{preview}");
    // Clearing the selection now must not touch the
    // snapshotted target.
    m.clear_selection();
    let target = m.ai.target.as_ref().expect("still a target");
    assert_eq!((target.start_line, target.end_line), (2, 3));
    // The ask goes out with the selection as the
    // context, under the selection's default
    // question.
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains("Target: selection, lines 2-3 (in fn a() {)"),
        "{first}"
    );
    assert!(first.contains("    x();"), "{first}");
    assert!(
        first.contains("Question: Explain these lines."),
        "{first}"
    );
    assert_eq!(ai_answers(&m), vec!["Selection answer."]);
}

#[test]
fn right_click_inside_a_selection_asks_outside_does_nothing() {
    let url = ai_stub(vec![]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    drag_rows(&mut m, 1, 1);
    // A right-click outside the selection: nothing.
    mouse_right(&mut m, 20, 3);
    assert!(!m.ai.open);
    // Inside the selection: the panel opens with
    // the folded section's full range attached.
    mouse_right(&mut m, 5, 1);
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (1, 3));
    // With the panel open, right-clicks are inert.
    mouse_right(&mut m, 5, 1);
    assert!(m.ai.open);
    // And with no selection at all, nothing opens.
    let mut m2 = two_root_model();
    set_viewport(&mut m2, 80, 24, 0);
    mouse_right(&mut m2, 5, 1);
    assert!(!m2.ai.open);
}

#[test]
fn comments_view_selection_asks_about_the_comment_section() {
    let mut m = Model::new(loaded_for("c.py", COMMENT_RICH_PY));
    set_viewport(&mut m, 80, 24, 0);
    press(&mut m, KeyCode::Char('m'));
    // Comments rows: 0 file header, 1 the line-1
    // root row, 2 Alpha's header, 3 Beta, 4 Gamma.
    drag_rows(&mut m, 2, 2);
    let (target, path) = m.selection_target().expect("a selection target");
    assert!(target.selection);
    assert_eq!(path, Some(vec![0]));
    assert_eq!(target.container.as_deref(), Some("Alpha section"));
    // Alpha's header row expands to its whole
    // candidate range: the comment and the code
    // line under it.
    assert_eq!((target.start_line, target.end_line), (2, 3));
    assert_eq!(target.blocks[0].source, "# Alpha section\nx = 1");
}

// ------------------------------------------------
// Panel-selection fix: while the panel is open
// (and no turn has been sent) its target follows
// the outline selection, and a click on a section
// title's text selects the section.
// ------------------------------------------------

/// Click (press + release, no drag) at a cell.
fn click_at(m: &mut Model, column: u16, row: u16) {
    mouse_down(m, column, row);
    mouse_up(m, column, row);
}

/// `draw_text`'s draw, returning the frame buffer
/// itself (for style assertions).
fn draw_buffer(m: &mut Model, w: u16, h: u16) -> ratatui::buffer::Buffer {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("test terminal");
    terminal.draw(|f| draw(f, m)).expect("draw succeeds");
    terminal.backend().buffer().clone()
}

#[test]
fn view_cursor_moves_without_selecting_and_fold_keys_follow_it() {
    use ratatui::{backend::{Backend, TestBackend}, style::Modifier, Terminal};

    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    for row in [1, 2, 3, 2] {
        match row {
            3 => click_at(&mut m, 8, row),
            2 if m.selected == 1 => press(&mut m, KeyCode::Down),
            2 => press(&mut m, KeyCode::Up),
            _ => {}
        }
        terminal.draw(|frame| draw(frame, &mut m)).unwrap();
        assert_eq!(terminal.backend_mut().get_cursor_position().unwrap().y, row);
        assert!(m.view_selection.is_none());
        assert!(!terminal.backend().buffer()[(8, row)].modifier.contains(Modifier::REVERSED));
    }
    press(&mut m, KeyCode::Up);
    press(&mut m, KeyCode::Right);
    assert!(m.expanded.contains(&vec![0]));
    press(&mut m, KeyCode::Left);
    assert!(m.expanded.is_empty());
}

#[test]
fn view_selection_extends_in_both_directions_and_shift_click_keeps_its_anchor() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    press_shift(&mut m, KeyCode::Down);
    assert_eq!(m.view_selection_range(), Some((1, 7)));
    press_shift(&mut m, KeyCode::Up);
    assert_eq!(m.view_selection_range(), Some((1, 3)));
    for kind in [MouseEventKind::Down(MouseButton::Left), MouseEventKind::Up(MouseButton::Left)] {
        m.handle_mouse(MouseEvent { kind, column: 8, row: 3, modifiers: KeyModifiers::SHIFT });
    }
    assert_eq!(m.view_selection_range(), Some((1, 7)));
    assert!(!m.ai.open);
    press(&mut m, KeyCode::Up);
    assert!(m.view_selection.is_none());
}

#[test]
fn view_delete_stages_a_folded_section_and_preserves_unselected_bytes() {
    let source = "\u{feff}fn a() {\r\n    x();\r\n}\r\n\nfn b() {\r\n    y();\n}";
    let (mut m, path) = temp_model("viewdelete", source);
    set_viewport(&mut m, 80, 24, 0);
    press(&mut m, KeyCode::Delete);
    assert!(m.edit.is_none(), "focus alone cannot delete a section");
    click_at(&mut m, 8, 1);
    click_at(&mut m, 8, 1);
    press(&mut m, KeyCode::Delete);
    assert_eq!(std::fs::read(&path).unwrap(), source.as_bytes());
    assert!(m.edit.as_ref().unwrap().dirty);
    press_ctrl(&mut m, KeyCode::Char('z'));
    assert_eq!(m.edit.as_ref().unwrap().lines[0].text, "fn a() {");
    press_ctrl(&mut m, KeyCode::Char('y'));
    press_ctrl_s(&mut m);
    assert!(m.edit.is_none());
    assert_eq!(std::fs::read(&path).unwrap(), b"\xef\xbb\xbf\nfn b() {\r\n    y();\n}");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn view_select_all_and_backspace_include_folded_lines_and_keep_the_save_guard() {
    let (mut m, path) = temp_model("viewdeleteall", TWO_ROOT_SRC);
    set_viewport(&mut m, 80, 2, 0);
    press_ctrl(&mut m, KeyCode::Char('a'));
    assert!(!m.ai.open);
    assert_eq!(m.view_selection_range(), Some((1, 7)));
    press(&mut m, KeyCode::Backspace);
    let edit = m.edit.as_ref().unwrap();
    assert_eq!(edit.lines.len(), 1);
    assert!(edit.lines[0].text.is_empty());
    std::fs::write(&path, b"changed elsewhere").unwrap();
    press_ctrl_s(&mut m);
    assert_eq!(m.edit.as_ref().unwrap().pending, Some(crate::edit::Pending::Reload));
    assert_eq!(std::fs::read(&path).unwrap(), b"changed elsewhere");
    std::fs::write(&path, TWO_ROOT_SRC).unwrap();
    press(&mut m, KeyCode::Char('n'));
    press_ctrl_s(&mut m);
    assert!(m.edit.is_none());
    assert_eq!(std::fs::read(&path).unwrap(), b"");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn panel_target_follows_a_new_selection_made_while_open() {
    let url = ai_stub(vec![ai_sse(&["New selection answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body 2, 3 body 3,
    // 4 root 4, 5 b header. Ask about lines 2–3.
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
    // With the panel OPEN, drag a different
    // selection — fn b's folded header, lines 5–7.
    // The target follows it: in the preview, and in
    // what the next send carries.
    drag_rows(&mut m, 5, 5);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (5, 7));
    let preview = m.ai_preview();
    assert!(
        preview.starts_with("selection · lines 5–7 · 3 lines · "),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains("Target: selection, lines 5-7 (in fn b() {)"),
        "{first}"
    );
    assert!(!first.contains("lines 2-3"), "{first}");
    assert_eq!(ai_answers(&m), vec!["New selection answer."]);
}

#[test]
fn panel_target_falls_back_when_an_outline_click_clears_the_selection() {
    let url = ai_stub(vec![]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.target.as_ref().expect("a target").selection);
    // A plain click on the line-4 root row: the
    // press clears the selection and no drag
    // follows, so the target falls back to the
    // cursor's target — the gap block at line 4.
    click_at(&mut m, 4, 4);
    assert!(m.selection.is_none());
    let target = m.ai.target.as_ref().expect("a target");
    assert!(!target.selection);
    assert!(target.gap);
    assert_eq!((target.start_line, target.end_line), (4, 4));
    let preview = m.ai_preview();
    assert!(!preview.starts_with("selection ·"), "{preview}");
}

#[test]
fn panel_target_stays_with_the_conversation_after_the_first_send() {
    let url = ai_stub(vec![ai_sse(&["First answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(m.ai.session.history().len(), 2);
    // A new selection now belongs to the NEXT
    // conversation, not this one: the target stays
    // with what was sent, and the preview is the
    // follow-up line.
    drag_rows(&mut m, 5, 5);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
    let preview = m.ai_preview();
    assert!(preview.starts_with("follow-up · "), "{preview}");
}

#[test]
fn panel_target_never_retargets_an_in_flight_send() {
    let url = ai_stub_drip(vec![], &[sse_content("par"), sse_content("tial")]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    press(&mut m, KeyCode::Enter);
    ai_wait_until(&mut m, "the drip to start", |m| {
        ai_answers(m).iter().any(|a| a.contains("par"))
    });
    assert!(m.ai.streaming(), "the send is in flight");
    // Dragging a new selection mid-flight must not
    // touch the dispatched turn's target.
    drag_rows(&mut m, 5, 5);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the request");
}

#[test]
fn title_double_click_selects_the_section_and_the_gutter_still_toggles() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    // Rows: 0 file header, 1 `fn a` header (folded),
    // 2 the line-4 root row, 3 `fn b` header. The
    // header text is `1 ▶ | fn a() {`: the gutter
    // (number, marker, `|`) spans columns 0–4 and
    // the title text begins at column 6.
    // A click on the title text selects the
    // section: no toggle, no text selection — and
    // the target is the section's full range, the
    // same target a drag over the folded header
    // gives (see
    // selection_target_expands_a_folded_header…).
    click_at(&mut m, 8, 1);
    click_at(&mut m, 8, 1);
    assert!(m.expanded.is_empty(), "a title click does not toggle");
    assert!(m.selection.is_none(), "and creates no text selection");
    assert!(m.view_selection.is_some());
    let (target, path) = m.selection_target().expect("a selection target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (1, 3));
    assert_eq!(
        target.blocks,
        vec![ai::TargetBlock {
            start_line: 1,
            end_line: 3,
            source: "fn a() {\n    x();\n}".to_string(),
        }]
    );
    assert_eq!(path, Some(vec![0]));
    assert_eq!(target.container.as_deref(), Some("fn a() {"));
    // The draw paints the section's span and the
    // copy text is its rendered text.
    let _ = draw_text(&mut m, 80, 24);
    assert!(
        m.selection_text.contains("fn a() {"),
        "copy text: {:?}",
        m.selection_text
    );
    // Esc clears the section selection like any
    // other (and does not quit).
    let quit = m.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!quit, "Esc with a selection does not quit");
    assert!(m.view_selection.is_none());
    // A click on the gutter — the fold marker's
    // zone — keeps the click's original action.
    click_at(&mut m, 2, 3);
    assert!(m.expanded.contains(&vec![1]), "the gutter click toggles");
    assert!(
        m.view_selection.is_none(),
        "a gutter click selects nothing"
    );
}

#[test]
fn title_double_click_on_an_expanded_section_paints_its_whole_span() {
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body 2, 3 body
    // 3, 4 root 4, 5 b header. Click a's title text:
    // the target is still the section's full range,
    // and the paint covers the header AND its body
    // rows — the body rows are not the cursor row,
    // so their REVERSED cells are the selection
    // paint, not the cursor's.
    click_at(&mut m, 8, 1);
    click_at(&mut m, 8, 1);
    assert!(m.view_selection.is_some());
    let (target, _) = m.selection_target().expect("a selection target");
    assert_eq!((target.start_line, target.end_line), (1, 3));
    use ratatui::style::Modifier;
    let buf = draw_buffer(&mut m, 80, 24);
    for row in [2u16, 3] {
        assert!(
            buf[(0, row)].modifier.contains(Modifier::REVERSED),
            "body row {row} is painted selected"
        );
    }
    for row in [4u16, 5] {
        assert!(
            !buf[(0, row)].modifier.contains(Modifier::REVERSED),
            "row {row} outside the section is not painted"
        );
    }
}

#[test]
fn title_double_click_then_a_opens_the_panel_on_the_whole_section() {
    let url = ai_stub(vec![]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    // Rows: 0 header, 1 a header, 2 root 4, 3 b
    // header. Click b's title text, then ask: the
    // panel opens on the whole section, through
    // the same `a` path a drag selection takes.
    click_at(&mut m, 8, 3);
    click_at(&mut m, 8, 3);
    assert!(m.view_selection.is_some());
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (5, 7));
    let preview = m.ai_preview();
    assert!(
        preview.starts_with("selection · lines 5–7 · 3 lines · "),
        "{preview}"
    );
}

#[test]
fn title_double_click_retargets_an_open_panel_and_the_send_follows() {
    let url = ai_stub(vec![ai_sse(&["Section answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    // Open the panel with no selection: the target
    // is the cursor's section (fn a, lines 1–3).
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(!target.selection);
    assert_eq!((target.start_line, target.end_line), (1, 3));
    // Click fn b's title text: the panel retargets
    // to the whole section — preview and send.
    click_at(&mut m, 8, 3);
    click_at(&mut m, 8, 3);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (5, 7));
    let preview = m.ai_preview();
    assert!(
        preview.starts_with("selection · lines 5–7 · 3 lines · "),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains("Target: selection, lines 5-7 (in fn b() {)"),
        "{first}"
    );
    assert_eq!(ai_answers(&m), vec!["Section answer."]);
}

// ------------------------------------------------
// Reopening the panel against an existing
// conversation: a selection trigger restarts the
// conversation unless the selection is the very
// one the conversation was started with.
// ------------------------------------------------

#[test]
fn selection_reopen_with_a_different_selection_starts_fresh() {
    let url = ai_stub(vec![
        ai_sse(&["First answer."]),
        ai_sse(&["Second answer."]),
    ]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body 2, 3 body 3,
    // 4 root 4, 5 b header. Ask about lines 2–3.
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["First answer."]);
    assert_eq!(m.ai.session.history().len(), 2);
    // Close, select a different range (fn b's
    // folded header: lines 5–7), and reopen with
    // `a`: the old conversation must NOT come back.
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.open);
    drag_rows(&mut m, 5, 5);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (5, 7));
    assert!(m.ai.session.history().is_empty(), "the old history is gone");
    assert!(ai_answers(&m).is_empty(), "the old transcript is gone");
    let preview = m.ai_preview();
    assert!(
        preview.starts_with("selection · lines 5–7 · 3 lines · "),
        "{preview}"
    );
    // The fresh conversation's first send carries
    // the new selection, not the old one's context.
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(m.ai.session.history().len(), 2);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains("Target: selection, lines 5-7 (in fn b() {)"),
        "{first}"
    );
    assert!(!first.contains("lines 2-3"), "{first}");
    assert_eq!(ai_answers(&m), vec!["Second answer."]);
}

#[test]
fn selection_reopen_with_the_same_selection_restores_the_conversation() {
    let url = ai_stub(vec![ai_sse(&["First answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(m.ai.session.history().len(), 2);
    // Close and re-select the SAME lines (a fresh
    // drag over the same rows): the ranges match
    // the stored target's, so the conversation
    // reopens unchanged.
    press(&mut m, KeyCode::Esc);
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    assert_eq!(m.ai.session.history().len(), 2, "the history is kept");
    assert_eq!(ai_answers(&m), vec!["First answer."]);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
}

#[test]
fn plain_reopen_without_a_selection_restores_the_conversation() {
    let url = ai_stub(vec![ai_sse(&["First answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(m.ai.session.history().len(), 2);
    // Close, clear the selection entirely, and
    // reopen with a plain `a`: no comparison is
    // made — the conversation (and its selection
    // target) comes back exactly as it was.
    press(&mut m, KeyCode::Esc);
    m.clear_selection();
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    assert_eq!(m.ai.session.history().len(), 2, "the history is kept");
    assert_eq!(ai_answers(&m), vec!["First answer."]);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
}

#[test]
fn selection_reopen_against_a_section_conversation_starts_fresh() {
    let url = ai_stub(vec![
        ai_sse(&["Section answer."]),
        ai_sse(&["Selection answer."]),
    ]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    // No selection: plain `a` starts a conversation
    // on the cursor's section (fn a, lines 1–3).
    press(&mut m, KeyCode::Char('a'));
    let target = m.ai.target.as_ref().expect("a target");
    assert!(!target.selection, "a section target");
    assert_eq!((target.start_line, target.end_line), (1, 3));
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Section answer."]);
    assert_eq!(m.ai.session.history().len(), 2);
    // Close and select fn a's folded header — the
    // SAME lines 1–3 as the section target. A
    // section target never matches a selection, so
    // even this restarts the conversation.
    press(&mut m, KeyCode::Esc);
    drag_rows(&mut m, 1, 1);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    assert!(m.ai.session.history().is_empty(), "the old history is gone");
    assert!(ai_answers(&m).is_empty(), "the old transcript is gone");
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection, "the new target is the selection");
    assert_eq!((target.start_line, target.end_line), (1, 3));
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(m.ai.session.history().len(), 2);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains("Target: selection, lines 1-3"),
        "{first}"
    );
    assert_eq!(ai_answers(&m), vec!["Selection answer."]);
}

// ------------------------------------------------
// The folded context policy: the first message is
// the current folded view, the cursor target a
// reference only, and a selection's lines attached
// only where the view does not already show them.
// ------------------------------------------------

/// Two sections with distinctive body lines (the
/// `two_root_model` shape): alpha at 1–3, a blank
/// root line 4, beta at 5–7.
fn folded_model() -> Model {
    let src = "fn alpha() {\n    alpha_body();\n}\n\nfn beta() {\n    beta_body();\n}\n";
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let sections = vec![
        Section::new("fn", "fn alpha() {", 1, 3),
        Section::new("fn", "fn beta() {", 5, 7),
    ];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "fold.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    Model::new(finish(outline, lines))
}

/// The row index of the section header at `path`.
fn header_row(m: &Model, path: &[usize]) -> usize {
    m.rows
        .iter()
        .position(|r| matches!(&r.kind, RowKind::Section { head, .. } if head == path))
        .expect("the section has a header row")
}

#[test]
fn folded_collapsed_sections_send_headers_only() {
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Folded answer."])]);
    let mut m = folded_model();
    m.selected = header_row(&m, &[0]);
    open_ai_folded(&mut m, &url);
    // The preview names the policy, the view's row
    // count, and the reference-only target.
    let preview = m.ai_preview();
    assert!(
        preview.starts_with(
            "folded view · 4 rows · target: section fn alpha() { (reference only) · "
        ),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Folded answer.".to_string()]);
    let first = &m.ai.session.history()[0].content;
    // The view text: the header row and both
    // sections' header lines — and no hidden body
    // lines anywhere.
    assert!(
        first.starts_with("File: fold.rs (rust)\n\nView:\nfold.rs\n"),
        "{first}"
    );
    // The whole view block, byte for byte: header
    // row, both section lines at outline depth, the
    // numbered blank root line.
    assert!(
        first.contains(
            "View:\nfold.rs\n    1-3  fn alpha() {\n    4  \n    5-7  fn beta() {\n\nTarget:"
        ),
        "{first}"
    );
    assert!(!first.contains("alpha_body"), "collapsed body stays out: {first}");
    assert!(!first.contains("beta_body"), "collapsed body stays out: {first}");
    // No separate outline block, no attached source.
    assert!(!first.contains("Outline:"), "{first}");
    assert!(!first.contains("```"), "{first}");
    // The cursor target is a reference: name +
    // range, source explicitly not attached.
    assert!(
        first.contains(
            "Target: fold.rs › fn alpha() { (lines 1-3) — reference only: its source is not attached"
        ),
        "{first}"
    );
    assert!(!first.contains("It is visible in the view above"), "{first}");
    // The wire body carries the same first message,
    // under the folded system prompt.
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 1, "one request went out");
    let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    assert_eq!(body["messages"][1]["content"], first.as_str());
    let system = body["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("current folded view of the file"), "{system}");
    assert!(
        system.contains("Collapsed sections appear as header lines only"),
        "{system}"
    );
}

#[test]
fn folded_expanded_section_shows_its_lines_in_the_view() {
    let url = ai_stub(vec![ai_sse(&["Expanded answer."])]);
    let mut m = folded_model();
    m.expanded.insert(vec![0]);
    m.rebuild();
    m.selected = header_row(&m, &[0]);
    open_ai_folded(&mut m, &url);
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    // Alpha's body lines ride along as numbered
    // view rows; beta stays collapsed and hidden.
    assert!(first.contains("    2        alpha_body();"), "{first}");
    assert!(first.contains("    3    }"), "{first}");
    assert!(!first.contains("beta_body"), "{first}");
    assert!(!first.contains("```"), "nothing is attached: {first}");
    // The target note says the section is visible
    // in the view above.
    assert!(
        first.contains(
            "Target: fold.rs › fn alpha() { (lines 1-3) — reference only: its source is not attached. It is visible in the view above"
        ),
        "{first}"
    );
}

#[test]
fn folded_cursor_on_a_collapsed_section_is_reference_only() {
    let url = ai_stub(vec![ai_sse(&["Beta answer."])]);
    let mut m = folded_model();
    m.expanded.insert(vec![0]);
    m.rebuild();
    m.selected = header_row(&m, &[1]);
    open_ai_folded(&mut m, &url);
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    // Alpha is expanded: its body is in the view.
    // Beta is the collapsed cursor target: only its
    // header line is present, its body is not, and
    // nothing is attached for it.
    assert!(first.contains("alpha_body"), "{first}");
    assert!(!first.contains("beta_body"), "{first}");
    assert!(
        first.contains(
            "Target: fold.rs › fn beta() { (lines 5-7) — reference only: its source is not attached"
        ),
        "{first}"
    );
    assert!(!first.contains("It is visible in the view above"), "{first}");
    assert!(!first.contains("```"), "{first}");
}

#[test]
fn folded_selection_of_visible_lines_attaches_nothing() {
    let url = ai_stub(vec![ai_sse(&["Selection answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::folded(&url);
    let mut m = folded_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 alpha header, 2 body 2,
    // 3 body 3, 4 root 4, 5 beta header. Select
    // alpha's two visible body rows.
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (2, 3));
    let preview = m.ai_preview();
    assert!(
        preview.contains("selection · lines 2–3 · 0 of 2 lines attached"),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains(
            "Target: selection, lines 2-3 (in fn alpha() {) — every selected line is visible in the view above; no source is attached"
        ),
        "{first}"
    );
    assert!(!first.contains("```"), "no duplicate block: {first}");
    // Each selected line appears exactly once in
    // the whole payload: in the view, nowhere else.
    assert_eq!(first.matches("alpha_body").count(), 1, "{first}");
    assert_eq!(ai_answers(&m), vec!["Selection answer.".to_string()]);
}

#[test]
fn folded_selection_of_a_folded_header_attaches_its_hidden_lines() {
    let url = ai_stub(vec![ai_sse(&["Header answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::folded(&url);
    let mut m = folded_model();
    set_viewport(&mut m, 80, 24, 0);
    // All folded. Rows: 0 header, 1 alpha header,
    // 2 the line-4 root row, 3 beta header. Select
    // beta's folded header: the selection is lines
    // 5–7, of which only the header line is in the
    // view — lines 6–7 attach.
    drag_rows(&mut m, 3, 3);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (5, 7));
    let preview = m.ai_preview();
    assert!(
        preview.contains("selection · lines 5–7 · 2 of 3 lines attached"),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains(
            "Target: selection, lines 5-7 (in fn beta() {) — 2 of 3 selected lines are attached below; the rest are visible in the view above"
        ),
        "{first}"
    );
    assert!(
        first.contains("```rust\n    beta_body();\n}\n```"),
        "the hidden lines attach as one block: {first}"
    );
    assert_eq!(first.matches("beta_body").count(), 1, "{first}");
    assert!(!first.contains("alpha_body"), "{first}");
    assert_eq!(ai_answers(&m), vec!["Header answer.".to_string()]);
}

#[test]
fn folded_file_header_cursor_targets_the_file() {
    let url = ai_stub(vec![ai_sse(&["File answer."])]);
    let mut m = folded_model();
    // The file-header row (index 0): not reachable
    // by ordinary navigation, but the target must
    // be the file itself — name + line count, no
    // source, no crash.
    m.selected = 0;
    open_ai_folded(&mut m, &url);
    let preview = m.ai_preview();
    assert!(
        preview.contains("target: file fold.rs (reference only)"),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["File answer.".to_string()]);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains(
            "Target: fold.rs (the whole file, 7 lines) — reference only: no source is attached"
        ),
        "{first}"
    );
    assert!(!first.contains("```"), "{first}");
}

#[test]
fn folded_gap_cursor_is_a_visible_reference() {
    let url = ai_stub(vec![ai_sse(&["Gap answer."])]);
    let mut m = folded_model();
    // The blank root line between the sections.
    m.selected = m
        .rows
        .iter()
        .position(|r| r.kind == (RowKind::RootLine { line_no: 4 }))
        .expect("the gap line has a row");
    open_ai_folded(&mut m, &url);
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains(
            "Target: lines 4-4 (code outside any section) — reference only: its source is not attached. It is visible in the view above"
        ),
        "{first}"
    );
    assert!(!first.contains("```"), "{first}");
}

#[test]
fn folded_comments_view_sends_the_comment_rows() {
    let url = ai_stub(vec![ai_sse(&["Comment answer."])]);
    let mut m = Model::new(loaded_for("c.py", COMMENT_RICH_PY));
    press(&mut m, KeyCode::Char('m'));
    assert_eq!(m.view, ViewKind::Comments);
    // Comments rows: 0 header, 1 the line-1 root
    // row, 2 Alpha's header, 3 Beta, 4 Gamma.
    m.selected = 2;
    open_ai_folded(&mut m, &url);
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Comment answer.".to_string()]);
    let first = &m.ai.session.history()[0].content;
    assert!(first.contains("View:\n"), "{first}");
    assert!(first.contains("2-3  Alpha section"), "{first}");
    assert!(
        first.contains(
            "Target: c.py › Alpha section (lines 2-3) — reference only: its source is not attached"
        ),
        "{first}"
    );
    // The code line under the comment is not a row
    // of the comments view and is not attached.
    assert!(!first.contains("x = 1"), "{first}");
    assert!(!first.contains("```"), "{first}");
}

#[test]
fn folded_logging_records_the_policy_in_session_start() {
    let url = ai_stub(vec![ai_sse(&["Logged answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    // The shared logging home pins `full`; rewrite
    // its ai.toml to the folded policy (same stub,
    // same keyless shape).
    std::fs::write(
        home.join(".config").join("gev").join("ai.toml"),
        format!(
            "base_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"stub/model\"\ncontext_policy = \"folded\"\n"
        ),
    )
    .unwrap();
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = folded_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    drop(log_env);
    assert!(m.ai.session.logger().is_some(), "logging configured → logger created");
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Logged answer.".to_string()]);
    let first = &m.ai.session.history()[0].content;
    assert!(first.contains("View:\n"), "the folded assembly went out: {first}");
    drop(m);
    let session = only_session_dir(&log_dir);
    let events = read_log_events(&session);
    assert_eq!(events[0]["kind"], "session_start");
    assert_eq!(events[0]["context_policy"], "folded");
    std::fs::remove_dir_all(&home).ok();
}

// ------------------------------------------------
// The view context policy: the folded view and
// the question, with no cursor target at all. Only
// an explicit selection adds a target.
// ------------------------------------------------

#[test]
fn view_no_selection_sends_view_and_question_only() {
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["View answer."])]);
    let mut m = folded_model();
    m.selected = header_row(&m, &[0]);
    open_ai_view(&mut m, &url);
    // The preview names the view and the send — no
    // target segment, whatever the cursor is on.
    let preview = m.ai_preview();
    assert!(
        preview.starts_with("folded view · 4 rows · ~"),
        "{preview}"
    );
    assert!(!preview.contains("target"), "{preview}");
    assert!(preview.contains("→ stub/model @ "), "{preview}");
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["View answer.".to_string()]);
    // The whole first message, byte for byte: the
    // view block and the document-level default
    // question — no Target line, no fence.
    let first = &m.ai.session.history()[0].content;
    assert_eq!(
        first.as_str(),
        "File: fold.rs (rust)\n\nView:\nfold.rs\n    1-3  fn alpha() {\n    4  \n    5-7  fn beta() {\n\nQuestion: Explain this file."
    );
    assert!(!first.contains("alpha_body"), "collapsed body stays out: {first}");
    assert!(!first.contains("beta_body"), "collapsed body stays out: {first}");
    // The wire body carries the same message, under
    // the view system prompt.
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 1, "one request went out");
    let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    assert_eq!(body["messages"][1]["content"], first.as_str());
    let system = body["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("current folded view of the whole file"), "{system}");
    assert!(system.contains("No target is marked"), "{system}");
}

#[test]
fn view_cursor_position_does_not_change_the_payload() {
    // The crisp property of the policy: with no
    // selection, the cursor — parked on either
    // section, or clicked onto a body row — has
    // zero influence on what goes out. Three asks
    // of the same question over the same folded
    // state must produce byte-identical bodies.
    let (url, bodies) = ai_stub_recording(vec![
        ai_sse(&["One."]),
        ai_sse(&["Two."]),
        ai_sse(&["Three."]),
    ]);
    let ask = |m: &mut Model| {
        open_ai_view(m, &url);
        m.ai.input = "What does this do?".to_string();
        m.ai.input_cursor = m.ai.input.chars().count();
        press(m, KeyCode::Enter);
        ai_wait_idle(m);
        m.ai.session.history()[0].content.clone()
    };
    // Cursor on alpha's header.
    let mut m1 = folded_model();
    m1.expanded.insert(vec![0]);
    m1.rebuild();
    m1.selected = header_row(&m1, &[0]);
    let first1 = ask(&mut m1);
    // Cursor on beta's header — a different section
    // target under any cursor-based policy.
    let mut m2 = folded_model();
    m2.expanded.insert(vec![0]);
    m2.rebuild();
    m2.selected = header_row(&m2, &[1]);
    let first2 = ask(&mut m2);
    // Cursor moved by a click onto one of alpha's
    // body rows (a click there moves the cursor
    // only — no fold toggle, no view change).
    let mut m3 = folded_model();
    m3.expanded.insert(vec![0]);
    m3.rebuild();
    set_viewport(&mut m3, 80, 24, 0);
    let expanded_before = m3.expanded.clone();
    mouse_down(&mut m3, 4, 2);
    mouse_up(&mut m3, 4, 2);
    assert_eq!(m3.expanded, expanded_before, "the click changed no fold");
    assert!(
        matches!(&m3.rows[m3.selected].kind, RowKind::Body { line_no: 2, .. }),
        "the click parked the cursor on alpha's body row: {:?}",
        m3.rows[m3.selected].kind
    );
    let first3 = ask(&mut m3);
    // Identical first messages…
    assert_eq!(first1, first2);
    assert_eq!(first1, first3);
    assert!(first1.contains("View:\n"), "{first1}");
    assert!(first1.contains("    2        alpha_body();"), "{first1}");
    assert!(!first1.contains("Target:"), "no target line at all: {first1}");
    assert!(!first1.contains("beta_body"), "{first1}");
    // …and identical bytes on the wire.
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 3, "three requests went out");
    assert_eq!(bodies[0], bodies[1], "cursor on alpha vs beta");
    assert_eq!(bodies[0], bodies[2], "cursor parked vs clicked");
}

#[test]
fn view_expanded_section_shows_its_lines_in_the_view() {
    let url = ai_stub(vec![ai_sse(&["Expanded answer."])]);
    let mut m = folded_model();
    m.expanded.insert(vec![0]);
    m.rebuild();
    m.selected = header_row(&m, &[1]);
    open_ai_view(&mut m, &url);
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    // Alpha's body lines ride along as numbered
    // view rows; beta stays collapsed and hidden;
    // and there is no target line of any kind.
    assert!(first.contains("    2        alpha_body();"), "{first}");
    assert!(first.contains("    3    }"), "{first}");
    assert!(!first.contains("beta_body"), "{first}");
    assert!(!first.contains("Target:"), "{first}");
    assert!(!first.contains("```"), "nothing is attached: {first}");
}

#[test]
fn view_selection_of_visible_lines_attaches_nothing() {
    let url = ai_stub(vec![ai_sse(&["Selection answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::view(&url);
    let mut m = folded_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Select alpha's two visible body rows: the
    // selection segment of the preview is the
    // folded policy's, and nothing attaches.
    drag_rows(&mut m, 2, 3);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    let preview = m.ai_preview();
    assert!(
        preview.contains("selection · lines 2–3 · 0 of 2 lines attached"),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains(
            "Target: selection, lines 2-3 (in fn alpha() {) — every selected line is visible in the view above; no source is attached"
        ),
        "{first}"
    );
    assert!(!first.contains("```"), "no duplicate block: {first}");
    assert_eq!(first.matches("alpha_body").count(), 1, "{first}");
    assert!(first.contains("Question: Explain these lines."), "{first}");
}

#[test]
fn view_selection_of_a_folded_header_attaches_its_hidden_lines() {
    let url = ai_stub(vec![ai_sse(&["Header answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::view(&url);
    let mut m = folded_model();
    set_viewport(&mut m, 80, 24, 0);
    // All folded; select beta's folded header (row
    // 3): lines 5–7, of which only the header line
    // is in the view — lines 6–7 attach, exactly as
    // under the folded policy.
    drag_rows(&mut m, 3, 3);
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    let target = m.ai.target.as_ref().expect("a target");
    assert!(target.selection);
    assert_eq!((target.start_line, target.end_line), (5, 7));
    let preview = m.ai_preview();
    assert!(
        preview.contains("selection · lines 5–7 · 2 of 3 lines attached"),
        "{preview}"
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let first = &m.ai.session.history()[0].content;
    assert!(
        first.contains(
            "Target: selection, lines 5-7 (in fn beta() {) — 2 of 3 selected lines are attached below; the rest are visible in the view above"
        ),
        "{first}"
    );
    assert!(first.contains("```rust\n    beta_body();\n}\n```"), "{first}");
    assert_eq!(first.matches("beta_body").count(), 1, "{first}");
    assert!(!first.contains("alpha_body"), "{first}");
}

#[test]
fn view_logging_records_a_document_target() {
    let url = ai_stub(vec![ai_sse(&["Logged answer."])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    // The shared logging home pins `full`; rewrite
    // its ai.toml to the view policy.
    std::fs::write(
        home.join(".config").join("gev").join("ai.toml"),
        format!(
            "base_url = \"{url}\"\napi_key_env = \"\"\nmodel = \"stub/model\"\ncontext_policy = \"view\"\n"
        ),
    )
    .unwrap();
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = folded_model();
    // Park the cursor on beta: the log must still
    // record a document ask — no ranges, no
    // breadcrumb.
    m.selected = header_row(&m, &[1]);
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    drop(log_env);
    assert!(m.ai.session.logger().is_some(), "logging configured → logger created");
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Logged answer.".to_string()]);
    drop(m);
    let session = only_session_dir(&log_dir);
    let events = read_log_events(&session);
    assert_eq!(events[0]["kind"], "session_start");
    assert_eq!(events[0]["context_policy"], "view");
    let turn = events
        .iter()
        .find(|e| e["kind"] == "turn_start")
        .expect("a turn_start event");
    assert_eq!(turn["target"]["kind"], "document");
    assert_eq!(turn["target"]["ranges"], serde_json::json!([]));
    assert_eq!(turn["target"]["breadcrumb"], "");
    std::fs::remove_dir_all(&home).ok();
}

// ------------------------------------------------
// Find (see `crate::find`).
// ------------------------------------------------

const FIND_SRC: &str = "fn alpha() {\n    needle_one();\n    if true {\n        needle_two();\n    }\n}\n\nfn beta() {\n    needle_three();\n    NeedleCase();\n}\n";

/// Type a query into the open bar, key by key.
fn bar_type(m: &mut Model, query: &str) {
    for c in query.chars() {
        press(m, KeyCode::Char(c));
    }
}

#[test]
fn find_bar_opens_types_and_lands_on_the_first_match() {
    let (mut m, path) = temp_model("findopen", FIND_SRC);
    press(&mut m, KeyCode::Char('/'));
    assert!(m.search.bar_open, "the bar opens on /");
    bar_type(&mut m, "needle");
    // Smart-case: the all-lowercase query also matches
    // `NeedleCase` — four matches, in source order.
    assert_eq!(m.search.matches.len(), 4);
    assert_eq!(m.search.current, Some(0));
    assert_eq!(m.search.counter(false), "1/4");
    // The first match (line 2) is landed on: alpha was
    // expanded and the selection is its body row.
    assert!(m.expanded.contains(&vec![0]), "alpha expanded");
    let row = &m.rows[m.selected];
    assert!(
        matches!(&row.kind, RowKind::Body { line_no: 2, .. }),
        "landed on line 2: {:?}",
        row.kind
    );
    // The landed row carries the current-match span.
    assert!(
        row.search.iter().any(|&(_, _, current)| current),
        "current span on the row: {:?}",
        row.search
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_smart_case_uppercase_query_is_case_sensitive() {
    let (mut m, path) = temp_model("findcase", FIND_SRC);
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "Needle");
    // Only `NeedleCase();` (line 10) matches exactly.
    assert_eq!(m.search.matches.len(), 1);
    assert_eq!(m.search.matches[0].line, 9);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_esc_keeps_the_search_and_n_and_n_cycle_with_wrap() {
    let (mut m, path) = temp_model("findcycle", FIND_SRC);
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "needle");
    press(&mut m, KeyCode::Esc);
    assert!(!m.search.bar_open, "Esc closes the bar");
    assert_eq!(m.search.matches.len(), 4, "the search survives Esc");
    assert_eq!(m.status.as_deref(), Some("find: 1/4"));
    press(&mut m, KeyCode::Char('n'));
    assert_eq!(m.search.current, Some(1));
    assert_eq!(m.status.as_deref(), Some("find: 2/4"));
    assert!(
        matches!(&m.rows[m.selected].kind, RowKind::Body { line_no: 4, .. }),
        "second match is line 4"
    );
    press(&mut m, KeyCode::Char('n'));
    press(&mut m, KeyCode::Char('n'));
    assert_eq!(m.search.current, Some(3), "fourth match");
    press(&mut m, KeyCode::Char('n'));
    assert_eq!(m.search.current, Some(0), "n wraps to the first");
    press(&mut m, KeyCode::Char('N'));
    assert_eq!(m.search.current, Some(3), "N wraps back to the last");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_jump_expands_ancestors_and_the_containing_section() {
    let (mut m, path) = temp_model("findexpand", FIND_SRC);
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "needle_two");
    assert_eq!(m.search.matches.len(), 1);
    // Line 4 lives in the `if` inside `alpha`: both
    // are expanded, and the selection is the body row.
    assert!(m.expanded.contains(&vec![0]), "alpha expanded: {:?}", m.expanded);
    assert!(
        m.expanded.iter().any(|p| p.len() == 2),
        "the if section expanded too: {:?}",
        m.expanded
    );
    assert!(
        matches!(&m.rows[m.selected].kind, RowKind::Body { line_no: 4, .. }),
        "landed on line 4: {:?}",
        m.rows[m.selected].kind
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_folded_sections_tally_their_hidden_matches() {
    let (mut m, path) = temp_model("findtally", FIND_SRC);
    // A live search, nothing expanded, no jump: the
    // collapsed sections tally their hidden matches.
    m.search.query = "needle".to_string();
    m.recompute_view_matches((0, 0));
    m.rebuild();
    let header_of = |m: &Model, head: &[usize]| {
        m.rows
            .iter()
            .find(|r| matches!(&r.kind, RowKind::Section { head: h, .. } if h.as_slice() == head))
            .map(|r| r.text.clone())
            .expect("section row exists")
    };
    assert!(
        header_of(&m, &[0]).contains("·2"),
        "alpha hides the matches on lines 2 and 4: {:?}",
        header_of(&m, &[0])
    );
    assert!(
        header_of(&m, &[1]).contains("·2"),
        "beta hides lines 9 and 10: {:?}",
        header_of(&m, &[1])
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_compact_reveal_lands_a_root_gap_match_visibly() {
    // A hand-built model whose line 4 is a root gap
    // line carrying the needle.
    let src = "fn a() {\n    x();\n}\n// needle at root\nfn b() {\n    y();\n}\n";
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let sections = vec![
        Section::new("fn", "fn a() {", 1, 3),
        Section::new("fn", "fn b() {", 5, 7),
    ];
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: "gap.rs".to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    let mut m = Model::new(finish(outline, lines));
    m.compact = true;
    m.rebuild();
    assert!(
        !m.rows
            .iter()
            .any(|r| r.kind == (RowKind::RootLine { line_no: 4 })),
        "compact hides the gap line before the search"
    );
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "needle");
    assert_eq!(m.search.matches.len(), 1);
    // The reveal exception: the gap line renders
    // despite compact, and the selection lands on it.
    let row = &m.rows[m.selected];
    assert_eq!(row.kind, RowKind::RootLine { line_no: 4 });
    assert!(
        row.search.iter().any(|&(_, _, current)| current),
        "the revealed row carries the current span"
    );
}

#[test]
fn find_no_matches_counter_and_status() {
    let (mut m, path) = temp_model("findnone", FIND_SRC);
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "zzz");
    assert!(m.search.matches.is_empty());
    assert_eq!(m.search.counter(false), "no matches");
    press(&mut m, KeyCode::Esc);
    assert_eq!(m.status.as_deref(), Some("find: no matches"));
    press(&mut m, KeyCode::Char('n'));
    assert_eq!(m.status.as_deref(), Some("find: no matches"));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_clear_button_semantics_close_find_bar_clear() {
    let (mut m, path) = temp_model("findclear", FIND_SRC);
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "needle");
    assert_eq!(m.search.matches.len(), 4);
    // The ✕ path (close_find_bar with clear): the
    // search is gone entirely — no query, no matches,
    // no overlay spans on any row.
    m.close_find_bar(true);
    assert!(!m.search.bar_open);
    assert!(m.search.query.is_empty());
    assert!(m.search.matches.is_empty());
    assert!(m.rows.iter().all(|r| r.search.is_empty()));
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_bar_buttons_have_hit_regions() {
    let (mut m, path) = temp_model("findhits", FIND_SRC);
    set_viewport_framed(&mut m, 80, 24, 0);
    press(&mut m, KeyCode::Char('/'));
    bar_type(&mut m, "needle");
    let layout = m.bar_layout(78);
    assert_eq!(layout.hits.len(), 3, "three buttons");
    // Every hit range's midpoint maps back to its
    // button through the terminal geometry.
    for (button, start, end) in &layout.hits {
        let col = (start + end - 1) / 2;
        let got = m.bar_button_at(1 + col as u16, 1);
        assert_eq!(got, Some(*button), "button at bar col {col}");
    }
    // The content rows below are not buttons.
    assert_eq!(m.bar_button_at(10, 5), None);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_in_edit_mode_searches_only_the_section_and_selects() {
    let (mut m, path) = temp_model("findedit", FIND_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_some(), "editing alpha");
    press_ctrl(&mut m, KeyCode::Char('f'));
    assert!(m.search.bar_open, "Ctrl+F opens the bar in edit mode");
    bar_type(&mut m, "needle");
    // The buffer is alpha only: beta's two matches are
    // out of scope.
    assert_eq!(m.search.edit_matches.len(), 2);
    assert_eq!(m.search.edit_current, Some(0));
    assert_eq!(m.search.counter(true), "1/2");
    // The match is selected: the cursor sits at its
    // end, the selection spans exactly `needle`.
    let edit = m.edit.as_ref().expect("still editing");
    assert_eq!(
        (edit.cursor_line, edit.cursor_col),
        (1, 10),
        "cursor at the match end"
    );
    assert_eq!(edit.selection_range(), Some(((1, 4), (1, 10))));
    // ↓ cycles within the section; Esc then leaves the
    // cursor on the current match, still editing.
    press(&mut m, KeyCode::Down);
    assert_eq!(m.search.edit_current, Some(1));
    press(&mut m, KeyCode::Esc);
    assert!(!m.search.bar_open);
    let edit = m.edit.as_ref().expect("Esc in the bar stays in edit mode");
    assert_eq!(
        (edit.cursor_line, edit.cursor_col),
        (3, 14),
        "cursor left on the second match"
    );
    // Typing replaces the selected match.
    press(&mut m, KeyCode::Char('z'));
    let edit = m.edit.as_ref().expect("still editing");
    assert_eq!(edit.lines[3].text, "        z_two();");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn find_slash_types_text_in_edit_mode() {
    let (mut m, path) = temp_model("findslash", FIND_SRC);
    select_section(&mut m, &[0]);
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Char('/'));
    assert!(!m.search.bar_open, "/ never opens the bar in edit mode");
    let edit = m.edit.as_ref().expect("still editing");
    assert!(edit.lines[0].text.contains('/'), "/ was typed: {:?}", edit.lines[0].text);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ------------------------------------------------
// A4 characterization: the NEED fetch resolution
// (`ai_fetch`) pinned end-to-end through the panel
// — the exact chunk that re-enters history and the
// exact transcript notice — for all three NEED
// forms, before the host-document seam is cut.
// Expectations are literals derived from the
// fixture documents, never from the code under
// test.
// ------------------------------------------------

/// A fixture model over `src` with an authored
/// section tree (the `two_root_model` pattern,
/// parameterized).
fn fetch_fixture(path: &str, src: &str, sections: Vec<Section>) -> Model {
    let lines: Vec<String> = src.lines().map(|l| l.to_string()).collect();
    let stats = Stats::compute(&[], &lines, 0, 0, Tier::Generic, 0, 0.0);
    let outline = FileOutline {
        path: path.to_string(),
        lang: "rust".to_string(),
        total_lines: lines.len(),
        tier: Tier::Generic,
        hash: String::new(),
        sections,
        stats,
        fallback_reason: None,
        lang_unknown: false,
    };
    Model::new(finish(outline, lines))
}

/// Drive one NEED fetch through the panel: the
/// stub replies with `need_reply`, then a final
/// answer. Returns (the fetched chunk exactly as
/// it entered history, the transcript notice).
fn fetch_round(m: &mut Model, need_reply: &str) -> (String, String) {
    let url = ai_stub(vec![ai_sse(&[need_reply]), ai_sse(&["Done."])]);
    open_ai(m, &url);
    m.ai.input = "q".to_string();
    m.ai.input_cursor = 1;
    press(m, KeyCode::Enter);
    ai_wait_idle(m);
    assert_eq!(
        m.ai.session.history().len(),
        4,
        "context question, NEED reply, fetched chunk, answer"
    );
    assert_eq!(ai_answers(m), vec!["Done.".to_string()]);
    let notices = ai_notices(m);
    assert_eq!(notices.len(), 1, "exactly the fetch notice: {notices:?}");
    (m.ai.session.history()[2].content.clone(), notices.into_iter().next().unwrap())
}

const FETCH_NESTED_SRC: &str = "fn outer() {\n    setup();\n    fn inner() {\n        deep();\n    }\n}\nfn other() {\n    z();\n}\n";

fn fetch_nested_model() -> Model {
    let mut outer = Section::new("fn", "fn outer() {", 1, 6);
    outer.children = vec![Section::new("fn", "fn inner() {", 3, 5)];
    fetch_fixture(
        "nested.rs",
        FETCH_NESTED_SRC,
        vec![outer, Section::new("fn", "fn other() {", 7, 9)],
    )
}

// ---- NEED: lines ----

#[test]
fn fetch_lines_in_range_returns_the_numbered_slice() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: lines 2-3");
    assert_eq!(content, "[gev fetched: lines 2–3]\n2:     x();\n3: }");
    assert_eq!(notice, "fetching lines 2–3 · +2 lines");
}

#[test]
fn fetch_lines_reversed_range_is_normalized() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: lines 3-2");
    assert_eq!(content, "[gev fetched: lines 2–3]\n2:     x();\n3: }");
    assert_eq!(notice, "fetching lines 2–3 · +2 lines");
}

#[test]
fn fetch_lines_single_number_fetches_that_line() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: lines 5");
    assert_eq!(content, "[gev fetched: lines 5–5]\n5: fn b() {");
    assert_eq!(notice, "fetching lines 5–5 · +1 lines");
}

#[test]
fn fetch_lines_first_and_last_line() {
    let mut m = two_root_model();
    let (content, _) = fetch_round(&mut m, "NEED: lines 1-1");
    assert_eq!(content, "[gev fetched: lines 1–1]\n1: fn a() {");
    let mut m = two_root_model();
    let (content, _) = fetch_round(&mut m, "NEED: lines 7-7");
    assert_eq!(content, "[gev fetched: lines 7–7]\n7: }");
}

#[test]
fn fetch_lines_past_eof_clamps_to_the_file_end() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: lines 6-99");
    assert_eq!(content, "[gev fetched: lines 6–7]\n6:     y();\n7: }");
    assert_eq!(notice, "fetching lines 6–7 · +2 lines");
}

#[test]
fn fetch_lines_outside_the_file_reports_its_length() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: lines 8-9");
    assert_eq!(
        content,
        "[gev fetched: lines 8–9]\nThat range is outside the file (7 lines)."
    );
    assert_eq!(notice, "fetching lines 8–9 · nothing found");
}

#[test]
fn fetch_lines_blank_line_keeps_its_number_prefix() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: lines 4-4");
    // Line 4 is blank: the numbered chunk line is
    // the bare prefix, trailing space included.
    assert_eq!(content, "[gev fetched: lines 4–4]\n4: ");
    assert_eq!(notice, "fetching lines 4–4 · +1 lines");
}

// ---- NEED: section ----

#[test]
fn fetch_section_by_full_breadcrumb_path() {
    let mut m = fetch_nested_model();
    let (content, notice) = fetch_round(
        &mut m,
        "NEED: section \"fn outer() { > fn inner() {\"",
    );
    assert_eq!(
        content,
        "[gev fetched: section \"fn outer() { > fn inner() {\" (lines 3–5)]\n3:     fn inner() {\n4:         deep();\n5:     }"
    );
    assert_eq!(
        notice,
        "fetching section \"fn outer() { > fn inner() {\" · +3 lines"
    );
}

#[test]
fn fetch_section_by_unique_leaf_name() {
    let mut m = fetch_nested_model();
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn inner() {\"");
    // The header names the path as requested (the
    // bare leaf), while the chunk is the matched
    // section's range.
    assert_eq!(
        content,
        "[gev fetched: section \"fn inner() {\" (lines 3–5)]\n3:     fn inner() {\n4:         deep();\n5:     }"
    );
    assert_eq!(notice, "fetching section \"fn inner() {\" · +3 lines");
}

#[test]
fn fetch_section_unquoted_name() {
    let mut m = fetch_nested_model();
    let (content, notice) = fetch_round(&mut m, "NEED: section fn other() {");
    assert_eq!(
        content,
        "[gev fetched: section \"fn other() {\" (lines 7–9)]\n7: fn other() {\n8:     z();\n9: }"
    );
    assert_eq!(notice, "fetching section \"fn other() {\" · +3 lines");
}

#[test]
fn fetch_section_no_match_lists_available_sections() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn nope() {\"");
    assert_eq!(
        content,
        "[gev fetched: section \"fn nope() {\"]\nNo section matches that path. Sections include:\nfn a() {\nfn b() {"
    );
    assert_eq!(notice, "fetching section \"fn nope() {\" · nothing found");
}

#[test]
fn fetch_section_ambiguous_leaf_name_matches_nothing() {
    let src = "fn left() {\n    fn inner() {\n        l();\n    }\n}\nfn right() {\n    fn inner() {\n        r();\n    }\n}\n";
    let mut left = Section::new("fn", "fn left() {", 1, 5);
    left.children = vec![Section::new("fn", "fn inner() {", 2, 4)];
    let mut right = Section::new("fn", "fn right() {", 6, 10);
    right.children = vec![Section::new("fn", "fn inner() {", 7, 9)];
    let mut m = fetch_fixture("ambig.rs", src, vec![left, right]);
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn inner() {\"");
    // Two sections share the leaf name, so the
    // fallback refuses and the reply lists every
    // breadcrumb path in tree order.
    assert_eq!(
        content,
        "[gev fetched: section \"fn inner() {\"]\nNo section matches that path. Sections include:\nfn left() {\nfn left() { > fn inner() {\nfn right() {\nfn right() { > fn inner() {"
    );
    assert_eq!(notice, "fetching section \"fn inner() {\" · nothing found");
}

#[test]
fn fetch_section_listing_truncates_at_twenty() {
    let names: Vec<String> = (1..=25).map(|i| format!("fn s{i:02}() {{}}")).collect();
    let src = names
        .iter()
        .map(|n| format!("{n}\n"))
        .collect::<String>();
    let sections: Vec<Section> = names
        .iter()
        .enumerate()
        .map(|(i, n)| Section::new("fn", n, i + 1, i + 1))
        .collect();
    let mut m = fetch_fixture("many.rs", &src, sections);
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn absent() {\"");
    let listing = names[..20].join("\n");
    assert_eq!(
        content,
        format!(
            "[gev fetched: section \"fn absent() {{\"]\nNo section matches that path. Sections include:\n{listing}"
        )
    );
    assert_eq!(notice, "fetching section \"fn absent() {\" · nothing found");
}

#[test]
fn fetch_section_range_is_clamped_by_the_load_pipeline() {
    // Characterization finding: an authored range
    // past EOF (1–99 over a 3-line file) never
    // reaches the fetch — `outline::finish` clamps
    // every section into the file at load time, so
    // the header reports the clamped range and the
    // chunk is the whole file.
    let mut m = fetch_fixture(
        "short.rs",
        "fn a() {\n    x();\n}\n",
        vec![Section::new("fn", "fn a() {", 1, 99)],
    );
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn a() {\"");
    assert_eq!(
        content,
        "[gev fetched: section \"fn a() {\" (lines 1–3)]\n1: fn a() {\n2:     x();\n3: }"
    );
    assert_eq!(notice, "fetching section \"fn a() {\" · +3 lines");
}

#[test]
fn fetch_section_starting_past_eof_is_clamped_to_the_last_line() {
    let mut outer = Section::new("fn", "fn outer() {", 1, 6);
    outer.children = vec![Section::new("fn", "fn inner() {", 3, 5)];
    let mut m = fetch_fixture(
        "nested.rs",
        FETCH_NESTED_SRC,
        vec![
            outer,
            Section::new("fn", "fn other() {", 7, 9),
            Section::new("fn", "fn ghost() {", 20, 22),
        ],
    );
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn ghost() {\"");
    // Same clamp, at the range's start: the
    // authored 20–22 collapses to the file's last
    // line (9–9) at load time, so the fetch
    // returns that line — the fetch's own
    // past-EOF handling is unreachable through
    // the panel today.
    assert_eq!(
        content,
        "[gev fetched: section \"fn ghost() {\" (lines 9–9)]\n9: }"
    );
    assert_eq!(notice, "fetching section \"fn ghost() {\" · +1 lines");
}

#[test]
fn fetch_section_end_before_start_fetches_the_start_line() {
    let mut m = fetch_fixture(
        "two.rs",
        TWO_ROOT_SRC,
        vec![
            Section::new("fn", "fn a() {", 1, 3),
            Section::new("fn", "fn b() {", 5, 3),
        ],
    );
    let (content, notice) = fetch_round(&mut m, "NEED: section \"fn b() {\"");
    assert_eq!(
        content,
        "[gev fetched: section \"fn b() {\" (lines 5–5)]\n5: fn b() {"
    );
    assert_eq!(notice, "fetching section \"fn b() {\" · +1 lines");
}

// ---- NEED: find ----

#[test]
fn fetch_find_returns_matching_lines_numbered() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: find \"x();\"");
    assert_eq!(content, "[gev fetched: find \"x();\"]\n2:     x();");
    assert_eq!(notice, "fetching find \"x();\" · +1 lines");
}

#[test]
fn fetch_find_no_matches() {
    let mut m = two_root_model();
    let (content, notice) = fetch_round(&mut m, "NEED: find \"absent\"");
    assert_eq!(
        content,
        "[gev fetched: find \"absent\"]\nNo matches in this file."
    );
    assert_eq!(notice, "fetching find \"absent\" · nothing found");
}

const ZZ_SRC: &str = "fn a() {\n    zz zz zz\n}\nfn b() {\n    zz\n}\n";

fn zz_model() -> Model {
    fetch_fixture(
        "zz.rs",
        ZZ_SRC,
        vec![
            Section::new("fn", "fn a() {", 1, 3),
            Section::new("fn", "fn b() {", 4, 6),
        ],
    )
}

#[test]
fn fetch_find_dedupes_lines_with_multiple_matches() {
    let mut m = zz_model();
    let (content, notice) = fetch_round(&mut m, "NEED: find \"zz\"");
    // Line 2 matches three times; it is fetched
    // once. Each matching line appears exactly
    // once, in file order.
    assert_eq!(
        content,
        "[gev fetched: find \"zz\"]\n2:     zz zz zz\n5:     zz"
    );
    assert_eq!(notice, "fetching find \"zz\" · +2 lines");
}

#[test]
fn fetch_find_uppercase_query_is_case_sensitive() {
    let mut m = zz_model();
    let (content, notice) = fetch_round(&mut m, "NEED: find \"ZZ\"");
    assert_eq!(
        content,
        "[gev fetched: find \"ZZ\"]\nNo matches in this file."
    );
    assert_eq!(notice, "fetching find \"ZZ\" · nothing found");
}

#[test]
fn fetch_find_caps_at_fifty_lines_and_reports_the_rest() {
    let src = (1..=60)
        .map(|i| format!("needle {i}\n"))
        .collect::<String>();
    let mut m = fetch_fixture(
        "needles.rs",
        &src,
        vec![Section::new("fn", "all", 1, 60)],
    );
    let (content, notice) = fetch_round(&mut m, "NEED: find \"needle\"");
    let mut parts: Vec<String> = (1..=50)
        .map(|i| format!("{i}: needle {i}"))
        .collect();
    parts.push("… and 10 more matching lines".to_string());
    assert_eq!(
        content,
        format!("[gev fetched: find \"needle\"]\n{}", parts.join("\n"))
    );
    // The count is the lines shown (50), not the
    // total matched (60) and not the content's
    // line count (the "more" line is extra).
    assert_eq!(notice, "fetching find \"needle\" · +50 lines");
}

#[test]
fn fetch_find_exactly_fifty_matches_has_no_more_line() {
    let src = (1..=50)
        .map(|i| format!("needle {i}\n"))
        .collect::<String>();
    let mut m = fetch_fixture(
        "needles.rs",
        &src,
        vec![Section::new("fn", "all", 1, 50)],
    );
    let (content, notice) = fetch_round(&mut m, "NEED: find \"needle\"");
    let parts: Vec<String> = (1..=50)
        .map(|i| format!("{i}: needle {i}"))
        .collect();
    assert_eq!(
        content,
        format!("[gev fetched: find \"needle\"]\n{}", parts.join("\n"))
    );
    assert_eq!(notice, "fetching find \"needle\" · +50 lines");
}

// ---- Payload pins (Full policy) ----

/// The Full-policy first user message for
/// `two_root_model` with the cursor on the file
/// header (target: the first section), byte for
/// byte.
const FULL_FIRST_MESSAGE: &str = "File: two.rs (rust)\n\nOutline:\n>>> 1-3  fn a() {\n    5-7  fn b() {\n\nTarget: two.rs › fn a() { (lines 1-3)\n```rust\nfn a() {\n    x();\n}\n```\n\nQuestion: What does a do?";

#[test]
fn full_policy_first_message_is_byte_pinned() {
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Plain answer."])]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(m.ai.session.history()[0].content, FULL_FIRST_MESSAGE);
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(
        messages[1],
        serde_json::json!({"role": "user", "content": FULL_FIRST_MESSAGE})
    );
}

#[test]
fn fetch_round_second_request_is_byte_pinned() {
    let (url, bodies) = ai_stub_recording(vec![
        ai_sse(&["NEED: lines 1-2"]),
        ai_sse(&["Fetched answer."]),
    ]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 2);
    let first: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    let second: serde_json::Value = serde_json::from_slice(&bodies[1]).unwrap();
    // The follow-up request is the stable system
    // prefix, the first message, the NEED reply
    // itself, and the fetched chunk as a user
    // message — nothing else, byte for byte.
    assert_eq!(
        second["messages"],
        serde_json::json!([
            first["messages"][0],
            {"role": "user", "content": FULL_FIRST_MESSAGE},
            {"role": "assistant", "content": "NEED: lines 1-2"},
            {"role": "user", "content": "[gev fetched: lines 1–2]\n1: fn a() {\n2:     x();"}
        ])
    );
}

// ------------------------------------------------
// A5a lifecycle characterization (rrg-a5-plan.md
// §6). These tests pin the CURRENT conversation /
// request lifecycle — cancel shapes, the NEED
// state machine, the error arm, the disconnect
// arm — against the unmodified implementation, so
// the A5 extraction stages can prove parity.
// Expectations are literals derived from the
// fixtures and the observed behavior, never from
// the code under test.
// ------------------------------------------------

/// One SSE `data:` payload carrying a content
/// delta (the framing is added by the drip stub).
fn sse_content(text: &str) -> String {
    serde_json::json!({"choices": [{"delta": {"content": text}}]}).to_string()
}

/// One SSE `data:` payload carrying a reasoning
/// delta.
fn sse_reasoning(text: &str) -> String {
    serde_json::json!({"choices": [{"delta": {"reasoning": text}}]}).to_string()
}

/// Read one stub request fully (headers, then the
/// body per Content-Length) — the same discipline
/// as `ai_stub`'s inline reader.
fn stub_read_request(stream: &mut std::net::TcpStream) {
    use std::io::Read;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut body_at = None;
    while body_at.is_none() {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    body_at = Some(p + 4);
                }
            }
            Err(e) => panic!("ai drip stub: reading the request head: {e}"),
        }
    }
    if let Some(at) = body_at {
        let head = String::from_utf8_lossy(&buf[..at]).to_string();
        let len: usize = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(0);
        while buf.len() < at + len {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e) => panic!("ai drip stub: reading the request body: {e}"),
            }
        }
    }
}

/// A stub whose LAST connection is a slow drip:
/// earlier connections are served the `full`
/// responses verbatim (as `ai_stub` serves them);
/// the final connection gets a stream head, the
/// `drip_events` payloads, and then a multi-second
/// stall before the stream closes — so a test can
/// cancel a genuinely in-flight stream at a chosen
/// point. Returns the base URL.
fn ai_stub_drip(full: Vec<String>, drip_events: &[String]) -> String {
    use std::io::Write;
    scrub_proxy_env();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let drip_events: Vec<String> = drip_events.to_vec();
    std::thread::spawn(move || {
        for resp in full {
            let (mut stream, _) = listener
                .accept()
                .expect("ai drip stub: accepting a full-response connection");
            stub_read_request(&mut stream);
            stream
                .write_all(resp.as_bytes())
                .expect("ai drip stub: writing the scripted response");
            stream.flush().expect("ai drip stub: flushing the response");
        }
        let (mut stream, _) = listener
            .accept()
            .expect("ai drip stub: accepting the drip connection");
        stub_read_request(&mut stream);
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .expect("ai drip stub: writing the stream head");
        for ev in &drip_events {
            stream
                .write_all(format!("data: {ev}\n\n").as_bytes())
                .expect("ai drip stub: writing a drip event");
        }
        stream.flush().expect("ai drip stub: flushing the drip");
        std::thread::sleep(std::time::Duration::from_secs(3));
        // The panel has long since cancelled; the
        // late close is ignored either way.
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
    });
    format!("http://{addr}/v1")
}

/// Poll the drain until `pred` holds (a streamed
/// fragment has landed), panicking after ~5s.
fn ai_wait_until(m: &mut Model, what: &str, pred: impl Fn(&Model) -> bool) {
    for _ in 0..500 {
        m.poll_ai_events();
        if pred(m) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("timed out waiting for {what}");
}

/// The transcript's answer entries as
/// (text, usage_present, cancelled) triples.
fn ai_answer_entries(m: &Model) -> Vec<(String, bool, bool)> {
    m.ai.entries
        .iter()
        .filter_map(|e| match e {
            AiEntry::Answer {
                text,
                usage,
                cancelled,
            } => Some((text.clone(), usage.is_some(), *cancelled)),
            _ => None,
        })
        .collect()
}

/// The transcript's thinking entries as
/// (text, expanded) pairs.
fn ai_thinking_entries(m: &Model) -> Vec<(String, bool)> {
    m.ai.entries
        .iter()
        .filter_map(|e| match e {
            AiEntry::Thinking { text, expanded } => Some((text.clone(), *expanded)),
            _ => None,
        })
        .collect()
}

// ---- Group 1: panel cancel shapes (logging off) ----

#[test]
fn ai_cancel_partial_answer_stays_in_history_marked_cancelled() {
    let url = ai_stub_drip(vec![], &[sse_content("par"), sse_content("tial")]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.streaming(), "the send dispatched a request");
    ai_wait_until(&mut m, "the partial answer to land", |m| {
        ai_answers(m) == vec!["partial".to_string()]
    });
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the request");
    // The partial text stays as the transcript's
    // answer entry, marked cancelled, with no
    // usage attached — and no "cancelled" notice
    // is drawn (that notice belongs to the
    // no-answer branch only).
    assert_eq!(
        ai_answer_entries(&m),
        vec![("partial".to_string(), false, true)],
        "partial kept, usage absent, entry marked cancelled"
    );
    assert!(
        ai_notices(&m).is_empty(),
        "no notice for a kept partial: {:?}",
        ai_notices(&m)
    );
    // History: the context question and the partial
    // as the assistant's message.
    assert_eq!(m.ai.session.history().len(), 2);
    assert_eq!(m.ai.session.history()[0].content, FULL_FIRST_MESSAGE);
    assert_eq!(m.ai.session.history()[1].role, "assistant");
    assert_eq!(m.ai.session.history()[1].content, "partial");
}

#[test]
fn ai_cancel_before_the_first_token_pops_the_question() {
    // The drip sends a head and nothing else: the
    // request is genuinely in flight but no event
    // has ever arrived.
    let url = ai_stub_drip(vec![], &[]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.streaming(), "the send dispatched a request");
    // Give any (non-)events a chance to arrive.
    for _ in 0..20 {
        m.poll_ai_events();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(ai_answers(&m).is_empty(), "no token ever landed");
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the request");
    // With no answer text, the pending question
    // leaves history again — the wire record never
    // holds an unanswered user message from a
    // cancelled turn.
    assert!(
        m.ai.session.history().is_empty(),
        "the pending question was popped: {:?}",
        m.ai.session.history()
    );
    assert!(ai_answer_entries(&m).is_empty(), "no answer entry was created");
    assert_eq!(ai_notices(&m), vec!["cancelled".to_string()]);
}

#[test]
fn ai_cancel_thinking_only_stream_pops_the_question() {
    let url = ai_stub_drip(vec![], &[sse_reasoning("pondering")]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_until(&mut m, "the reasoning fragment to land", |m| {
        ai_thinking_entries(m) == vec![("pondering".to_string(), true)]
    });
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the request");
    // Reasoning alone is not an answer: the same
    // history rule as the no-token cancel applies,
    // and the thinking block is left collapsed.
    assert!(m.ai.session.history().is_empty(), "the pending question was popped");
    assert!(ai_answer_entries(&m).is_empty(), "no answer entry was created");
    assert_eq!(
        ai_thinking_entries(&m),
        vec![("pondering".to_string(), false)],
        "the thinking block stays, collapsed"
    );
    assert_eq!(ai_notices(&m), vec!["cancelled".to_string()]);
}

#[test]
fn ai_cancel_during_a_need_rounds_second_request() {
    let url = ai_stub_drip(
        vec![ai_sse(&["NEED: lines 1-2"])],
        &[sse_content("part")],
    );
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    // The NEED round completes its fetch and the
    // follow-up request starts streaming.
    ai_wait_until(&mut m, "the follow-up request's partial token", |m| {
        ai_answers(m) == vec!["part".to_string()]
    });
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the follow-up request");
    // The fetched chunk stays in history; the
    // partial follow-up answer is kept by the same
    // rule as any partial.
    assert_eq!(m.ai.session.history().len(), 4);
    assert_eq!(m.ai.session.history()[0].content, FULL_FIRST_MESSAGE);
    assert_eq!(m.ai.session.history()[1].role, "assistant");
    assert_eq!(m.ai.session.history()[1].content, "NEED: lines 1-2");
    assert!(
        m.ai.session.history()[2].content.starts_with("[gev fetched: lines 1–2]"),
        "the fetched chunk stayed: {}",
        m.ai.session.history()[2].content
    );
    assert_eq!(m.ai.session.history()[3].role, "assistant");
    assert_eq!(m.ai.session.history()[3].content, "part");
    assert_eq!(
        ai_answer_entries(&m),
        vec![("part".to_string(), false, true)],
        "the follow-up partial is the only answer entry, marked cancelled"
    );
    assert_eq!(
        ai_notices(&m),
        vec!["fetching lines 1–2 · +2 lines".to_string()],
        "only the fetch notice; no cancelled notice for a kept partial"
    );
}

// ---- Group 2: cancel-claim content equivalence ----

#[test]
fn ai_logging_cancel_claim_equals_the_transcript_partial() {
    let url = ai_stub_drip(
        vec![],
        &[sse_reasoning("deep thought"), sse_content("partial answer")],
    );
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    drop(log_env);
    assert!(m.ai.session.logger().is_some(), "logging configured → logger created");
    m.ai.input = "Slow question?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_until(&mut m, "the partial answer to land", |m| {
        ai_answers(m) == vec!["partial answer".to_string()]
    });
    assert_eq!(
        ai_thinking_entries(&m),
        vec![("deep thought".to_string(), true)],
        "the reasoning fragment landed too"
    );
    press(&mut m, KeyCode::Esc);
    assert!(!m.ai.streaming(), "Esc cancelled the request");
    // The transcript side of the equivalence: the
    // partial is the answer entry, marked
    // cancelled; the thinking entry is collapsed.
    assert_eq!(
        ai_answer_entries(&m),
        vec![("partial answer".to_string(), false, true)]
    );
    assert_eq!(
        ai_thinking_entries(&m),
        vec![("deep thought".to_string(), false)]
    );
    assert_eq!(m.ai.session.history().len(), 2);
    assert_eq!(m.ai.session.history()[1].role, "assistant");
    assert_eq!(m.ai.session.history()[1].content, "partial answer");
    // The claim side: the panel-claimed request_end
    // records exactly what the transcript holds —
    // this is the property the A5 session
    // accumulator must reproduce from its own
    // buffers.
    let session = only_session_dir(&log_dir);
    let events = read_log_events(&session);
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        ["session_start", "turn_start", "request_start", "request_end", "turn_end"],
        "the claimed cancel still closes its records in order"
    );
    assert_eq!(events[3]["outcome"], "cancelled");
    assert_eq!(events[4]["outcome"], "cancelled");
    let resp: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(session.join("payloads/t1-r1-response.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(resp["partial"], true, "the claimed response is marked partial");
    assert_eq!(
        resp["content"], "partial answer",
        "the claim's content equals the transcript's answer text"
    );
    assert_eq!(
        resp["reasoning"], "deep thought",
        "the claim's reasoning equals the transcript's thinking text"
    );
    std::fs::remove_dir_all(&home).ok();
}

// ---- Group 3: multi-round NEED chain ----

#[test]
fn need_chain_two_rounds_pins_second_and_third_request_bodies() {
    let (url, bodies) = ai_stub_recording(vec![
        ai_sse(&["NEED: lines 1-2"]),
        ai_sse(&["NEED: lines 5-6"]),
        ai_sse(&["Final answer."]),
    ]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 3, "two fetches → three requests");
    let first: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    let second: serde_json::Value = serde_json::from_slice(&bodies[1]).unwrap();
    let third: serde_json::Value = serde_json::from_slice(&bodies[2]).unwrap();
    let chunk1 = "[gev fetched: lines 1–2]\n1: fn a() {\n2:     x();";
    let chunk2 = "[gev fetched: lines 5–6]\n5: fn b() {\n6:     y();";
    // The second request: system, first message,
    // first NEED reply, first fetched chunk.
    assert_eq!(
        second["messages"],
        serde_json::json!([
            first["messages"][0],
            {"role": "user", "content": FULL_FIRST_MESSAGE},
            {"role": "assistant", "content": "NEED: lines 1-2"},
            {"role": "user", "content": chunk1}
        ])
    );
    // The third request appends the second round
    // in the same shape — nothing else, byte for
    // byte.
    assert_eq!(
        third["messages"],
        serde_json::json!([
            first["messages"][0],
            {"role": "user", "content": FULL_FIRST_MESSAGE},
            {"role": "assistant", "content": "NEED: lines 1-2"},
            {"role": "user", "content": chunk1},
            {"role": "assistant", "content": "NEED: lines 5-6"},
            {"role": "user", "content": chunk2}
        ])
    );
    drop(bodies);
    assert_eq!(
        ai_notices(&m),
        vec![
            "fetching lines 1–2 · +2 lines".to_string(),
            "fetching lines 5–6 · +2 lines".to_string()
        ],
        "both fetch notices, in order"
    );
    assert_eq!(ai_answers(&m), vec!["Final answer.".to_string()]);
    assert_eq!(m.ai.session.history().len(), 6);
    assert_eq!(m.ai.session.history()[5].role, "assistant");
    assert_eq!(m.ai.session.history()[5].content, "Final answer.");
}

// ---- Group 4: cap exhaustion (the observed sequence) ----

/// The must-answer injection, verbatim as the
/// panel appends it when the fetch rounds run
/// out.
const MUST_ANSWER_INJECTION: &str = "You have used all your fetches for this question. Answer with what you have, and say what you could not verify.";

#[test]
fn fetch_cap_exhaustion_pins_the_actual_sequence() {
    // The observed state machine (MAX_FETCH_ROUNDS
    // = 4): NEED replies 1–4 each fetch (rounds
    // 0→4); the FIFTH NEED reply finds the rounds
    // spent, so the injection — not a fetch —
    // follows it; the SIXTH reply is then accepted
    // as the final answer even though it contains
    // a NEED line. Six requests in total.
    let (url, bodies) = ai_stub_recording(vec![
        ai_sse(&["NEED: lines 1-1"]),
        ai_sse(&["NEED: lines 2-2"]),
        ai_sse(&["NEED: lines 3-3"]),
        ai_sse(&["NEED: lines 5-5"]),
        ai_sse(&["NEED: lines 6-6"]),
        ai_sse(&["Final answer.\nNEED: lines 7-7"]),
    ]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(
        bodies.len(),
        6,
        "four fetches + the cap-triggering reply + the must-answer request"
    );
    let parsed: Vec<serde_json::Value> = bodies
        .iter()
        .map(|b| serde_json::from_slice(b).unwrap())
        .collect();
    let system = parsed[0]["messages"][0].clone();
    let msg = |role: &str, content: &str| serde_json::json!({"role": role, "content": content});
    let c1 = "[gev fetched: lines 1–1]\n1: fn a() {";
    let c2 = "[gev fetched: lines 2–2]\n2:     x();";
    let c3 = "[gev fetched: lines 3–3]\n3: }";
    let c4 = "[gev fetched: lines 5–5]\n5: fn b() {";
    // Request 5 goes out after the FOURTH fetch:
    // four NEED/chunk rounds behind it.
    assert_eq!(
        parsed[4]["messages"],
        serde_json::json!([
            system,
            msg("user", FULL_FIRST_MESSAGE),
            msg("assistant", "NEED: lines 1-1"),
            msg("user", c1),
            msg("assistant", "NEED: lines 2-2"),
            msg("user", c2),
            msg("assistant", "NEED: lines 3-3"),
            msg("user", c3),
            msg("assistant", "NEED: lines 5-5"),
            msg("user", c4)
        ]),
        "the fifth request still fetches — the cap has not bitten yet"
    );
    // Request 6: the fifth NEED reply stayed as an
    // assistant message and the injection follows
    // it as the last user message, byte for byte.
    assert_eq!(
        parsed[5]["messages"],
        serde_json::json!([
            system,
            msg("user", FULL_FIRST_MESSAGE),
            msg("assistant", "NEED: lines 1-1"),
            msg("user", c1),
            msg("assistant", "NEED: lines 2-2"),
            msg("user", c2),
            msg("assistant", "NEED: lines 3-3"),
            msg("user", c3),
            msg("assistant", "NEED: lines 5-5"),
            msg("user", c4),
            msg("assistant", "NEED: lines 6-6"),
            msg("user", MUST_ANSWER_INJECTION)
        ]),
        "the injection is the sixth request's last user message"
    );
    drop(bodies);
    // History mirrors the wire: the cap-triggering
    // NEED reply is a committed assistant message,
    // the injection follows it, and the final
    // reply — NEED line and all — closes the turn.
    assert_eq!(m.ai.session.history().len(), 12);
    assert_eq!(m.ai.session.history()[9].role, "assistant");
    assert_eq!(m.ai.session.history()[9].content, "NEED: lines 6-6");
    assert_eq!(m.ai.session.history()[10].role, "user");
    assert_eq!(m.ai.session.history()[10].content, MUST_ANSWER_INJECTION);
    assert_eq!(m.ai.session.history()[11].role, "assistant");
    assert_eq!(m.ai.session.history()[11].content, "Final answer.\nNEED: lines 7-7");
    // Transcript: exactly four fetch notices (the
    // fifth NEED reply fetched nothing); the
    // cap-triggering NEED reply's entry is NOT
    // removed (only fetched NEED replies are), and
    // the final answer stands verbatim.
    assert_eq!(
        ai_notices(&m),
        vec![
            "fetching lines 1–1 · +1 lines".to_string(),
            "fetching lines 2–2 · +1 lines".to_string(),
            "fetching lines 3–3 · +1 lines".to_string(),
            "fetching lines 5–5 · +1 lines".to_string()
        ]
    );
    assert_eq!(
        ai_answers(&m),
        vec![
            "NEED: lines 6-6".to_string(),
            "Final answer.\nNEED: lines 7-7".to_string()
        ],
        "the un-fetched NEED reply and the final answer both stay as answers"
    );
}

#[test]
fn fetch_cap_exhaustion_turn_ends_cap_stopped_under_logging() {
    let url = ai_stub(vec![
        ai_sse(&["NEED: lines 1-1"]),
        ai_sse(&["NEED: lines 2-2"]),
        ai_sse(&["NEED: lines 3-3"]),
        ai_sse(&["NEED: lines 5-5"]),
        ai_sse(&["NEED: lines 6-6"]),
        ai_sse(&["Final answer.\nNEED: lines 7-7"]),
    ]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let (home, log_dir) = ai_log_home(&url);
    let home_env = EnvRestore::set("HOME", home.as_os_str());
    let log_env = EnvRestore::set("GEV_AI_LOG_DIR", log_dir.as_os_str());
    let mut m = two_root_model();
    press(&mut m, KeyCode::Char('a'));
    drop(home_env);
    drop(log_env);
    assert!(m.ai.session.logger().is_some(), "logging configured → logger created");
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(
        ai_answers(&m),
        vec![
            "NEED: lines 6-6".to_string(),
            "Final answer.\nNEED: lines 7-7".to_string()
        ],
        "the same sequence ran under logging"
    );
    let session = only_session_dir(&log_dir);
    let events = read_log_events(&session);
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    let mut expected = vec!["session_start", "turn_start"];
    for _ in 0..4 {
        expected.extend(["request_start", "request_end", "retrieval"]);
    }
    expected.extend(["request_start", "request_end", "request_start", "request_end", "turn_end"]);
    assert_eq!(kinds, expected, "four retrievals across six requests, in order");
    let turn = events.last().unwrap();
    assert_eq!(turn["outcome"], "cap_stopped");
    assert_eq!(turn["requests"], 6);
    assert_eq!(turn["need_rounds"], 4);
    std::fs::remove_dir_all(&home).ok();
}

// ---- Group 5: the error-arm history rule ----

#[test]
fn ai_error_reply_leaves_the_question_without_an_assistant_message() {
    let err_body = r#"{"error":{"message":"boom"}}"#;
    let err = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        err_body.len(),
        err_body
    );
    let (url, bodies) = ai_stub_recording(vec![err, ai_sse(&["Second answer."])]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    m.ai.input = "What does a do?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert!(!m.ai.streaming());
    assert_eq!(
        ai_notices(&m),
        vec!["error — HTTP 500: boom".to_string()],
        "the provider's error surfaces as a notice"
    );
    assert!(ai_answers(&m).is_empty(), "no answer entry for an errored turn");
    // The asymmetry, pinned: the question STAYS in
    // history with no assistant message after it.
    assert_eq!(m.ai.session.history().len(), 1);
    assert_eq!(m.ai.session.history()[0].role, "user");
    assert_eq!(m.ai.session.history()[0].content, FULL_FIRST_MESSAGE);
    // The next send's payload reflects exactly
    // that: system, the unanswered question, the
    // new question — no phantom assistant turn.
    m.ai.input = "Second question?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert_eq!(ai_answers(&m), vec!["Second answer.".to_string()]);
    assert_eq!(m.ai.session.history().len(), 3);
    let bodies = lock_unpoisoned(&bodies);
    assert_eq!(bodies.len(), 2);
    let first: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    let second: serde_json::Value = serde_json::from_slice(&bodies[1]).unwrap();
    assert_eq!(
        second["messages"],
        serde_json::json!([
            first["messages"][0],
            {"role": "user", "content": FULL_FIRST_MESSAGE},
            {"role": "user", "content": "Second question?"}
        ]),
        "the follow-up request carries the unanswered question verbatim"
    );
}

// ---- Group 6: worker disconnect at the drain ----

#[test]
fn ai_worker_disconnect_surfaces_the_unexpected_end_notice() {
    // Pinned at the drain level with a dropped
    // receiver (the sanctioned substitute for a
    // panicking worker, which a stub cannot
    // reproduce): the channel disconnects without
    // a Done, and the drain must surface the
    // notice and finish the turn, never hang.
    let mut m = two_root_model();
    open_ai(&mut m, "http://127.0.0.1:9/v1");
    m.ai.session.seed_history(ai::ChatMessage::user("q".to_string()));
    m.ai.entries.push(AiEntry::Thinking {
        text: "pondering".to_string(),
        expanded: true,
    });
    let (tx, rx) = std::sync::mpsc::channel::<ai::AiEvent>();
    drop(tx);
    m.ai.session
        .install_request(rx, Arc::new(AtomicBool::new(false)));
    assert!(m.ai.streaming(), "a request is in flight");
    m.poll_ai_events();
    assert!(!m.ai.streaming(), "the disconnect finished the turn");
    assert_eq!(
        ai_notices(&m),
        vec!["error — the request ended unexpectedly".to_string()]
    );
    assert_eq!(
        ai_thinking_entries(&m),
        vec![("pondering".to_string(), false)],
        "the thinking block is collapsed as the turn closes"
    );
    // History is untouched by the disconnect arm:
    // the user message stays, no assistant added.
    assert_eq!(m.ai.session.history().len(), 1);
    assert_eq!(m.ai.session.history()[0].role, "user");
}

// ---- Transcript entry indices after a disconnect
// (the stale-index fix, rrg-stale-index-fix-brief.md:
// characterized first in a2abcbb, where this test
// pinned the defective append-to-old-entries
// behavior; the fix flipped exactly the two
// expectations at the end) ----

#[test]
fn ai_disconnect_resets_entry_indices_for_the_next_send() {
    // The Disconnected arm resets the panel's
    // thinking/answer entry indices with its notice,
    // like every other terminal arm (Notice,
    // completion, error and cancel all reset or take
    // them). The next send's deltas therefore start
    // fresh entries instead of resolving the dead
    // turn's indices and appending to its entries.
    // (The defect this guards was display-only since
    // A5d: history and the cancel claim read the
    // session's accumulators, not the entries.)
    let reasoning = sse_reasoning("second thought");
    let content = sse_content("Second answer.");
    let url = ai_stub(vec![ai_sse_events(&[
        reasoning.as_str(),
        content.as_str(),
    ])]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    // First turn, driven at the drain level (the
    // sanctioned disconnect pattern, as in the pin
    // above): reasoning and answer deltas land,
    // creating the thinking and answer entries and
    // setting both entry indices.
    m.ai.session
        .seed_history(ai::ChatMessage::user("First question?".to_string()));
    m.ai.entries
        .push(AiEntry::Question("First question?".to_string()));
    let (tx, rx) = std::sync::mpsc::channel::<ai::AiEvent>();
    tx.send(ai::AiEvent::Reasoning("pondering".to_string()))
        .unwrap();
    tx.send(ai::AiEvent::Token("First answer.".to_string()))
        .unwrap();
    m.ai.session
        .install_request(rx, Arc::new(AtomicBool::new(false)));
    m.poll_ai_events();
    assert_eq!(
        ai_thinking_entries(&m),
        vec![("pondering".to_string(), true)]
    );
    assert_eq!(ai_answers(&m), vec!["First answer.".to_string()]);
    // The worker vanishes: the channel disconnects
    // without a Done. The turn ends with the notice
    // and a collapsed thinking block — and the entry
    // indices are reset with the notice.
    drop(tx);
    m.poll_ai_events();
    assert!(!m.ai.streaming(), "the disconnect finished the turn");
    assert_eq!(
        ai_notices(&m),
        vec!["error — the request ended unexpectedly".to_string()]
    );
    assert_eq!(
        ai_thinking_entries(&m),
        vec![("pondering".to_string(), false)],
        "the disconnect collapsed the thinking block"
    );
    // Second turn, sent for real against the stub.
    m.ai.input = "Second question?".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    press(&mut m, KeyCode::Enter);
    assert!(m.ai.streaming(), "the second send dispatched a request");
    ai_wait_idle(&mut m);
    // Each turn has its OWN thinking and answer
    // entries: the second turn's reasoning and answer
    // started fresh entries below its question,
    // leaving the first turn's entries exactly as
    // the disconnect left them.
    assert_eq!(
        ai_thinking_entries(&m),
        vec![
            ("pondering".to_string(), false),
            ("second thought".to_string(), false)
        ],
        "the second turn's reasoning got its own entry"
    );
    assert_eq!(
        ai_answers(&m),
        vec![
            "First answer.".to_string(),
            "Second answer.".to_string()
        ],
        "the second turn's answer got its own entry"
    );
}

/// The README's lines 40..51 shape, renumbered from 1:
/// a Markdown heading whose bullet paragraph the
/// producer splits into a `text` section (line 7..=8)
/// wrapping a single child (line 8) — a wrapper-link
/// chain whose display row is numbered by the HEAD's
/// start line (7), while the chain target starts at 8.
const MD_CHAIN_SRC: &str = "## gev — Glance, Edit, View\n\
    \n\
    `gev` is the companion terminal viewer for the same outlines. It\n\
    renders inline in your terminal — no full-screen takeover, and the\n\
    final frame stays in your scrollback when you quit.\n\
    \n\
    - **Glance** — the folded outline, foldable by mouse or arrow keys,\n\
    \x20 with syntax colour throughout.\n\
    - **Edit** — press Enter on any section to edit just that section;\n\
    \x20 Ctrl+S saves in place, byte-preserving outside the section.\n";

fn expanded_md_chain_model(tag: &str) -> (Model, std::path::PathBuf) {
    let (mut m, path) = temp_model_ext(tag, "md", MD_CHAIN_SRC);
    let mut stack: Vec<&Node> = m.nodes.iter().collect();
    let mut heads = Vec::new();
    while let Some(n) = stack.pop() {
        heads.push(n.head.clone());
        stack.extend(n.children.iter());
    }
    for h in heads {
        m.expanded.insert(h);
    }
    m.rebuild();
    (m, path)
}

/// The number a row displays: the leading integer of
/// its rendered text (the gutter line number).
fn displayed_line(row: &crate::model::Row) -> usize {
    let text = row.text.trim_start();
    let digits: String = text.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().expect("row displays a line number")
}

#[test]
fn enter_on_markdown_chain_head_row_lands_on_the_displayed_line() {
    let (mut m, path) = expanded_md_chain_model("mdchain-a");
    // The bullet paragraph's row: displayed as line 7,
    // describing both chain fragments.
    let row = m
        .rows
        .iter()
        .position(|r| matches!(&r.kind, RowKind::Section { head, .. } if head.as_slice() == [0, 1]))
        .expect("the bullet paragraph renders a section row");
    assert_eq!(displayed_line(&m.rows[row]), 7);
    assert!(m.rows[row].text.contains("- **Glance**"));
    m.selected = row;
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter opens the edit buffer");
    // The buffer is the DISPLAYED section's range — the
    // head's lines 7..=8, both of them — and the cursor
    // sits on the displayed line, not the chain target's
    // first line (8).
    assert_eq!(edit.start_line, 7);
    assert_eq!(edit.orig_range, (7, 8));
    assert_eq!(edit.cursor_line, 0);
    assert_eq!(edit.lines.len(), 2);
    assert!(edit.lines[0].text.contains("- **Glance**"));
    assert!(edit.lines[1].text.contains("with syntax colour"));
    press(&mut m, KeyCode::Esc);
    assert!(m.edit.is_none(), "clean buffer: Esc leaves edit mode");

    // The chain target's own line as a body row of the
    // head: Enter lands on IT (line 8), in the same
    // head-range buffer.
    select_body(&mut m, 8);
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter opens the edit buffer");
    assert_eq!(edit.start_line + edit.cursor_line, 8);
    assert_eq!(edit.orig_range, (7, 8));
    press(&mut m, KeyCode::Esc);

    // Neighbours: the paragraph section above (displayed
    // 3) and the heading's blank body line (6) land on
    // their displayed lines too.
    let row3 = m
        .rows
        .iter()
        .position(|r| matches!(&r.kind, RowKind::Section { head, .. } if head.as_slice() == [0, 0]))
        .expect("the paragraph renders a section row");
    assert_eq!(displayed_line(&m.rows[row3]), 3);
    m.selected = row3;
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter opens the edit buffer");
    assert_eq!(edit.start_line + edit.cursor_line, 3);
    press(&mut m, KeyCode::Esc);
    select_body(&mut m, 6);
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter opens the edit buffer");
    assert_eq!(edit.start_line + edit.cursor_line, 6);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn enter_lands_on_the_displayed_line_for_every_markdown_row() {
    let (mut m, path) = expanded_md_chain_model("mdchain-b");
    // Every enterable row of the expanded view: Enter's
    // landing line (buffer start + cursor) equals the
    // number the row displays.
    let enterable: Vec<usize> = m
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            matches!(
                r.kind,
                RowKind::Section { .. } | RowKind::Body { .. } | RowKind::RootLine { .. }
            )
        })
        .map(|(i, _)| i)
        .collect();
    assert!(enterable.len() >= 8, "the fixture renders a full table of rows");
    for i in enterable {
        let want = displayed_line(&m.rows[i]);
        m.selected = i;
        press(&mut m, KeyCode::Enter);
        let edit = m
            .edit
            .as_ref()
            .unwrap_or_else(|| panic!("Enter on row {i} opens the edit buffer"));
        assert_eq!(
            edit.start_line + edit.cursor_line,
            want,
            "row {i} displays {want} and must land on it"
        );
        press(&mut m, KeyCode::Esc);
        assert!(m.edit.is_none());
    }
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn enter_on_python_wrapper_chain_row_lands_on_the_displayed_line() {
    // The same defect class in a code file: a tier-1
    // synthetic `if` wrapper (head 1..=3) chained to the
    // `def` inside it (target 2..=3). The row displays
    // the head's line (1).
    let src = "if x:\n    def f():\n        pass\n";
    let (mut m, path) = temp_model_ext("pychain", "py", src);
    let row = m
        .rows
        .iter()
        .position(|r| matches!(r.kind, RowKind::Section { .. }))
        .expect("the wrapper renders a section row");
    assert_eq!(displayed_line(&m.rows[row]), 1);
    m.selected = row;
    press(&mut m, KeyCode::Enter);
    let edit = m.edit.as_ref().expect("Enter opens the edit buffer");
    assert_eq!(edit.start_line, 1);
    assert_eq!(edit.orig_range, (1, 3));
    assert_eq!(edit.cursor_line, 0);
    assert_eq!(edit.lines.len(), 3);
    press(&mut m, KeyCode::Esc);

    // Save-and-stay re-enters the same head range (the
    // save path resolves the section the same way as
    // entry): edit the `pass` line — a change that keeps
    // the outline's shape — save, still on lines 1..=3.
    m.selected = row;
    press(&mut m, KeyCode::Enter);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::Down);
    press(&mut m, KeyCode::End);
    press(&mut m, KeyCode::Char('x'));
    press_ctrl_s(&mut m);
    assert_eq!(m.status.as_deref(), Some("saved"));
    let edit = m.edit.as_ref().expect("save-and-stay keeps the buffer");
    assert_eq!(edit.start_line, 1);
    assert_eq!(edit.orig_range, (1, 3));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "if x:\n    def f():\n        passx\n"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}


// ------------------------------------------------
// A8i.1: modeless selection editing — the protocol
// note on selection sends, strict extraction, the
// apply-as-draft landing, and the send-time
// range-shape refusals.
// ------------------------------------------------

/// Open the panel on `m` with the stub config and
/// the CURRENT outline selection as the target (the
/// A8i counterpart of `open_ai`, which targets the
/// cursor's section instead).
fn open_ai_on_selection(m: &mut Model, base_url: &str) {
    m.ai.session.set_config(ai_test_config(base_url));
    m.ai.providers = vec![ai::Provider {
        name: "stub".to_string(),
        base_url: base_url.to_string(),
        model: "stub/model".to_string(),
        api_key_env: String::new(),
        auth: ai::AuthMethod::None,
        credential: String::new(),
    }];
    m.ai.active_provider = 0;
    let (target, path) = m.selection_target().expect("a selection target");
    m.ai.target = Some(target);
    m.ai.target_path = path;
    m.ai.open = true;
}

/// Type `q` into the open panel and send it.
fn ai_ask(m: &mut Model, q: &str) {
    m.ai.input = q.to_string();
    m.ai.input_cursor = q.chars().count();
    press(m, KeyCode::Enter);
}

/// A two_root temp model with section a expanded and
/// its body lines 2–3 drag-selected, the panel open
/// on that selection against a stub serving
/// `responses`. Returns (model, file path, stub
/// bodies) — the shared A8i landing setup.
fn a8i_setup(
    name: &str,
    responses: Vec<String>,
) -> (Model, std::path::PathBuf, Arc<std::sync::Mutex<Vec<Vec<u8>>>>) {
    let (url, bodies) = ai_stub_recording(responses);
    let (mut m, path) = temp_model(name, TWO_ROOT_SRC);
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body 2, 3 body 3,
    // 4 root 4, 5 b header.
    drag_rows(&mut m, 2, 3);
    open_ai_on_selection(&mut m, &url);
    (m, path, bodies)
}

#[test]
fn a8i_selection_send_carries_the_protocol_note_and_an_ask_does_not() {
    // The selection send: the first user message is
    // the ordinary context message PLUS the edit
    // protocol note; the system message is the ask's
    // own, byte for byte.
    let (mut m, path, bodies) = a8i_setup(
        "a8i-note",
        vec![ai_sse(&["They call x and close the function."])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    {
        let seen = lock_unpoisoned(&bodies);
        assert_eq!(seen.len(), 1, "one request went out");
        let body: serde_json::Value = serde_json::from_slice(&seen[0]).unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(
            messages[0]["content"].as_str().unwrap(),
            ai::system_content(&ai_test_config("http://unused")),
            "the system message is byte-identical to an ask's"
        );
        let first = messages[1]["content"].as_str().unwrap();
        assert!(first.contains("Target: selection, lines 2-3"), "{first}");
        assert!(first.contains("Question: Rewrite these lines."), "{first}");
        assert!(first.contains("[gev note:"), "{first}");
        assert!(
            first.contains("exactly one fenced code block"),
            "{first}"
        );
    }
    std::fs::remove_file(&path).expect("temp file is cleaned up");

    // The plain ask (a section target, no selection):
    // no note anywhere in the request.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["Section answer."])]);
    let mut m = two_root_model();
    open_ai(&mut m, &url);
    ai_ask(&mut m, "What does a do?");
    ai_wait_idle(&mut m);
    let seen = lock_unpoisoned(&bodies);
    assert_eq!(seen.len(), 1);
    let text = String::from_utf8_lossy(&seen[0]).into_owned();
    assert!(
        !text.contains("[gev note:"),
        "a plain ask carries no protocol note: {text}"
    );
}

#[test]
fn a8i_fenced_reply_auto_lands_the_draft_and_splices_the_selection() {
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-land",
        vec![ai_sse(&["```rust\n    x();\n    z();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    // Auto-land (Amendment 4): the input was empty
    // at the completion, so there is no offer to
    // accept — no "draft ready" notice, no Enter.
    // The draft has ALREADY landed: the panel
    // closed into section a's edit buffer, the
    // proposal spliced over lines 2–3, dirty, with
    // the AI-draft status.
    assert!(
        !ai_notices(&m)
            .iter()
            .any(|n| n.starts_with("draft ready")),
        "auto-land announces no offer: {:?}",
        ai_notices(&m)
    );
    assert!(!m.ai.open, "the panel closed into the draft");
    assert_eq!(
        m.status.as_deref(),
        Some("AI draft — review · Ctrl+S keeps it · Esc discards")
    );
    let edit = m.edit.as_ref().expect("a draft edit session");
    assert_eq!(edit.path, vec![0]);
    assert_eq!(edit.orig_range, (1, 4));
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn a() {", "    x();", "    z();", "}", ""]);
    assert!(edit.dirty);
    // Nothing has touched the file: the draft is a
    // buffer, not a write.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_draft_save_writes_only_the_section_and_ctrl_z_reverses_it() {
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-save",
        vec![ai_sse(&["```rust\n    x();\n    z();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed at the completion");
    // Ctrl+S keeps it: the file's bytes change only
    // inside section a — asserted as whole-file
    // equality against the hand-computed result.
    press_ctrl_s(&mut m);
    let edited = "fn a() {\n    x();\n    z();\n}\n\nfn b() {\n    y();\n}\n";
    assert_eq!(std::fs::read_to_string(&path).unwrap(), edited);
    // The undo checkpoint's integration pin for an
    // A8i edit: save-and-stay adopted the draft's
    // history, so Ctrl+Z steps back over the save
    // and the guarded write restores the original
    // bytes exactly.
    press_ctrl_z(&mut m);
    assert_eq!(m.status.as_deref(), Some("undone — saved"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_draft_discard_leaves_the_file_byte_identical() {
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-discard",
        vec![ai_sse(&["```rust\n    x();\n    z();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed at the completion");
    // Esc on the dirty draft asks; `y` discards. The
    // file was never written.
    press(&mut m, KeyCode::Esc);
    press(&mut m, KeyCode::Char('y'));
    assert!(m.edit.is_none(), "the draft session closed");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_prose_only_and_multi_block_replies_offer_no_draft() {
    // Prose only (no block at all): just an answer
    // (Amendment 2) — no offer, no failure notice,
    // and Enter on the empty input is a send again,
    // not a landing.
    let (mut m, path, bodies) = a8i_setup(
        "a8i-prose",
        vec![
            ai_sse(&["These lines call x and close the function."]),
            ai_sse(&["Follow-up answer."]),
        ],
    );
    ai_ask(&mut m, "Explain these lines.");
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(
        !ai_notices(&m).iter().any(|n| n.contains("draft")),
        "{:?}",
        ai_notices(&m)
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert!(m.edit.is_none(), "no draft ever opened");
    assert_eq!(lock_unpoisoned(&bodies).len(), 2, "the Enter sent a follow-up");
    std::fs::remove_file(&path).expect("temp file is cleaned up");

    // Two fenced blocks: gev never guesses which one
    // is the replacement — no offer, and silently so
    // (the retained named failures are only the
    // cut-off and empty blocks; see the offer-fix
    // tests below).
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-two-blocks",
        vec![
            ai_sse(&["```rust\n    y();\n```\n\nor maybe\n\n```rust\n    z();\n```"]),
            ai_sse(&["Follow-up answer."]),
        ],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(
        !ai_notices(&m).iter().any(|n| n.starts_with("no draft")),
        "{:?}",
        ai_notices(&m)
    );
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_none());
    std::fs::remove_file(&path).expect("temp file is cleaned up");

    // (Prose around ONE block offered nothing under
    // the original strict rule; the offer fix
    // relaxed it — that case now lives in
    // `a8i_prose_around_one_block_offers_and_lands_only_the_block`.
    // The empty block moved to
    // `a8i_empty_block_names_the_failure_and_offers_nothing`,
    // which also pins its new notice.)
}

#[test]
fn a8i_think_block_before_the_fence_still_extracts() {
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-think",
        vec![ai_sse(&[
            "<think>Let me reason about ```rust\nnot this\n``` first.</think>\n```rust\n    y();\n}\n```",
        ])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn a() {", "    y();", "}", ""]);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_need_fetch_then_code_block_still_auto_lands_the_draft() {
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-need",
        vec![
            ai_sse(&["NEED: lines 5-7"]),
            ai_sse(&["```rust\n    y();\n}\n```"]),
        ],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.starts_with("fetching lines 5–7")),
        "{:?}",
        ai_notices(&m)
    );
    assert!(
        m.edit.is_some(),
        "the draft auto-landed after the fetch round"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_identical_proposal_short_circuits_without_a_draft() {
    // The reply's block IS the selected lines,
    // verbatim: the landing compares and refuses to
    // open a pointless dirty session. Under
    // auto-land the comparison runs at the
    // completion itself — no Enter is involved.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-identical",
        vec![ai_sse(&["```rust\n    x();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(m.edit.is_none(), "no edit session opened");
    assert!(m.ai.open, "the panel stayed open");
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n == "the proposal matches the selected lines — nothing to draft"),
        "{:?}",
        ai_notices(&m)
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_landing_refuses_when_the_lines_moved_under_the_proposal() {
    // The seam-level staleness pin (the plan's §5.3
    // layer 2): the panel is modal, so this is
    // unreachable interactively — the test mutates
    // the model's lines directly, as a future
    // non-modal panel or background reload would.
    // Under auto-land the proposal must be HELD
    // pending for the mutation to precede the
    // landing: a follow-up typed into the input
    // before the completion does exactly that (the
    // Amendment 4 guard), and Enter on the emptied
    // input then attempts the landing.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-stale",
        vec![ai_sse(&["```rust\n    y();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    m.ai.input = "one more thing".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    ai_wait_idle(&mut m);
    assert!(
        m.ai_preview().starts_with("draft ready — Enter"),
        "the proposal was held pending: {}",
        m.ai_preview()
    );
    assert!(m.edit.is_none(), "nothing landed while typing");
    m.lines[1] = "    changed();".to_string();
    m.ai.input.clear();
    m.ai.input_cursor = 0;
    press(&mut m, KeyCode::Enter);
    assert!(m.edit.is_none(), "nothing was drafted");
    assert!(m.ai.open, "the panel stayed open");
    assert!(
        ai_notices(&m).iter().any(|n| n
            == "the selected lines changed since the answer arrived — nothing drafted; re-select and ask again"),
        "{:?}",
        ai_notices(&m)
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_title_double_click_selects_the_section_and_the_draft_lands_on_it() {
    // Jojo's manual-gate shape, in-process: click
    // fn b's title text (the whole section becomes
    // the selection), ask for a rewrite in the
    // panel, apply, and the draft is b's buffer
    // with the section replaced.
    let url = ai_stub(vec![ai_sse(&["```rust\nfn b() {\n    y2();\n}\n```"])]);
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let _home = TempAiHome::new(&url);
    let (mut m, path) = temp_model("a8i-title", TWO_ROOT_SRC);
    set_viewport(&mut m, 80, 24, 0);
    // Rows: 0 header, 1 a header, 2 root 4, 3 b
    // header.
    click_at(&mut m, 8, 3);
    click_at(&mut m, 8, 3);
    assert!(m.view_selection.is_some());
    press(&mut m, KeyCode::Char('a'));
    assert!(m.ai.open);
    ai_ask(&mut m, "Rewrite this function.");
    ai_wait_idle(&mut m);
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    assert_eq!(edit.path, vec![1]);
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn b() {", "    y2();", "}"]);
    assert_eq!(
        m.status.as_deref(),
        Some("AI draft — review · Ctrl+S keeps it · Esc discards")
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_new_send_supersedes_a_pending_proposal() {
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-supersede",
        vec![
            ai_sse(&["```rust\n    y();\n}\n```"]),
            ai_sse(&["A plain explanation instead."]),
        ],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    // Hold the proposal pending (the Amendment 4
    // guard: text in the input at the completion),
    // so there IS an offer for the next send to
    // supersede — with an empty input the draft
    // would have auto-landed instead.
    m.ai.input = "wait".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    ai_wait_idle(&mut m);
    assert!(m.ai_preview().starts_with("draft ready — Enter"));
    assert!(m.edit.is_none(), "the proposal was held, not landed");
    // Ask something else instead of applying: the
    // dispatch clears the offer, and the prose
    // reply brings no new one.
    ai_ask(&mut m, "Actually, just explain them.");
    assert!(m.ai.streaming());
    assert!(
        !m.ai_preview().contains("draft ready"),
        "the offer lapsed at dispatch: {}",
        m.ai_preview()
    );
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(m.edit.is_none());
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

/// A refused A8i send: the named notice is in the
/// transcript, nothing is streaming, and — after a
/// beat for any stray dispatch to land — the stub
/// has seen ZERO requests.
fn assert_a8i_refused(m: &Model, bodies: &Arc<std::sync::Mutex<Vec<Vec<u8>>>>, needle: &str) {
    assert!(!m.ai.streaming(), "a refused send never dispatches");
    assert!(
        ai_notices(m).iter().any(|n| n.contains(needle)),
        "notices: {:?}",
        ai_notices(m)
    );
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(
        lock_unpoisoned(bodies).len(),
        0,
        "a refused shape spends no request"
    );
}

#[test]
fn a8i_multi_block_selection_refuses_before_any_request() {
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unused"])]);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.expanded.insert(vec![1]);
    press(&mut m, KeyCode::Char('c')); // compact: the line-4 gap row vanishes
    // Rows: 0 header, 1 a header, 2 body 2, 3 body
    // 3, 4 b header, 5 body 6, 6 body 7 — the drag
    // covers two disjoint blocks ((3,3) and (5,6)).
    drag_rows(&mut m, 3, 5);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    assert_a8i_refused(&m, &bodies, "covers 2 separate blocks");
}

#[test]
fn a8i_cross_section_selection_refuses_before_any_request() {
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unused"])]);
    let mut m = two_root_model();
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.expanded.insert(vec![1]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body 2, 3 body
    // 3, 4 root 4, 5 b header, 6 body 6, 7 body 7.
    // One merged block (3–6) that no single section
    // contains.
    drag_rows(&mut m, 3, 6);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    assert_a8i_refused(&m, &bodies, "isn't inside a single section");
}

#[test]
fn a8i_comments_view_selection_asks_but_a_draft_cannot_land_there() {
    // Comments view is NOT in the send-time refusal
    // set: selection-ask there is shipped behaviour
    // (the PTY smoke pins a comments-view selection
    // ask going out), so the send dispatches as an
    // ordinary ask. The edit refusal lives at the
    // landing: a qualifying reply's landing is
    // attempted at the completion (auto-land) and
    // refuses with edit entry's own wording —
    // comment sections are synthetic and have no
    // edit range to land in.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&[
        "```python\n# Alpha section, rewritten\nx = 1\n```",
    ])]);
    let mut m = Model::new(loaded_for("c.py", COMMENT_RICH_PY));
    set_viewport(&mut m, 80, 24, 0);
    press(&mut m, KeyCode::Char('m'));
    // Comments rows: 0 file header, 1 the line-1
    // root row, 2 Alpha's header, 3 Beta, 4 Gamma.
    drag_rows(&mut m, 2, 2);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite this comment section.");
    ai_wait_idle(&mut m);
    assert_eq!(
        lock_unpoisoned(&bodies).len(),
        1,
        "the comments-view ask went out as asks always have"
    );
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(m.edit.is_none(), "no draft can land in comments view");
    assert!(m.ai.open, "the panel stayed open");
    assert!(
        ai_notices(&m).iter().any(|n| n
            == "editing isn't available in comments view yet — the proposal was discarded"),
        "{:?}",
        ai_notices(&m)
    );
}

#[test]
fn a8i_sectionless_file_selection_refuses_before_any_request() {
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unused"])]);
    // A genuinely section-less outline: the file is
    // only blank lines, so the outline has rows but
    // NO sections at all, and no selection has a
    // containing section. (Plain text is NOT this
    // case: the generic tier synthesises a whole-
    // file text section for it, which is a real
    // container with an edit range.)
    let mut m = Model::new(loaded_for("blank.txt", "\n\n\n"));
    set_viewport(&mut m, 80, 24, 0);
    drag_rows(&mut m, 1, 2);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    assert_a8i_refused(&m, &bodies, "isn't inside a single section");
}

#[test]
fn a8i_block_outside_the_edit_range_refuses_before_any_request() {
    // The seam pin for the check's last branch: a
    // hand-built target whose single block has a
    // container but runs past the container's
    // editable lines (its section plus trailing
    // gap) — a shape real selections don't produce
    // (an ancestor would contain the span instead),
    // pinned so the branch is exercised, not dead.
    let (url, bodies) = ai_stub_recording(vec![ai_sse(&["unused"])]);
    let mut m = two_root_model();
    m.ai.session.set_config(ai_test_config(&url));
    m.ai.target = Some(ai::Target {
        title: "selection".to_string(),
        breadcrumb: "two.rs › fn a() {".to_string(),
        start_line: 2,
        end_line: 6,
        blocks: vec![ai::TargetBlock {
            start_line: 2,
            end_line: 6,
            source: "    x();\n}\n\nfn b() {\n    y();".to_string(),
        }],
        source: "    x();\n}\n\nfn b() {\n    y();".to_string(),
        gap: false,
        selection: true,
        container: Some("fn a() {".to_string()),
    });
    m.ai.target_path = Some(vec![0]);
    m.ai.open = true;
    ai_ask(&mut m, "Rewrite these lines.");
    assert_a8i_refused(&m, &bodies, "runs outside its section's editable lines");
}

#[test]
fn a8i_crlf_file_draft_keeps_policy_b_endings() {
    const CRLF_SRC: &str =
        "fn a() {\r\n    x();\r\n}\r\n\r\nfn b() {\r\n    y();\r\n}\r\n";
    let (url, _bodies) = ai_stub_recording(vec![ai_sse(&[
        "```rust\n    y();\n    z();\n}\n```",
    ])]);
    let (mut m, path) = temp_model_ext("a8i-crlf", "rs", CRLF_SRC);
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    drag_rows(&mut m, 2, 3);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    let endings: Vec<crate::rawfile::Ending> =
        edit.lines.iter().map(|l| l.ending).collect();
    assert_eq!(
        endings,
        vec![
            crate::rawfile::Ending::CrLf,
            crate::rawfile::Ending::CrLf,
            crate::rawfile::Ending::CrLf,
            crate::rawfile::Ending::CrLf,
            crate::rawfile::Ending::CrLf,
        ],
        "every buffer line carries the file's CRLF"
    );
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        "fn a() {\r\n    y();\r\n    z();\r\n}\r\n\r\nfn b() {\r\n    y();\r\n}\r\n"
            .as_bytes(),
        "the saved bytes are CRLF throughout, the rest of the file untouched"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_file_without_a_final_newline_stays_without_one() {
    // The range-at-file-end case: the selection
    // reaches the file's unterminated last line, and
    // the draft's last line must inherit `None` —
    // the saved file gains no trailing newline.
    const NOEOL_SRC: &str = "fn a() {\n    x();\n}";
    let (url, _bodies) = ai_stub_recording(vec![ai_sse(&[
        "```rust\n    y();\n}\n```",
    ])]);
    let (mut m, path) = temp_model_ext("a8i-noeol", "rs", NOEOL_SRC);
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body 2, 3 body 3.
    drag_rows(&mut m, 2, 3);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed");
    press_ctrl_s(&mut m);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        "fn a() {\n    y();\n}".as_bytes(),
        "no trailing newline was invented"
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ------------------------------------------------
// A8i.1 offer fix: real model reply shapes. Jojo's
// first live use (2026-12-09) got no offer on
// either target kind — the diagnosis (in
// docs/archive/checkpoints/A8I1-RECOVERY.md) is that the only defect was
// extraction's whitespace-only-outside rule: the
// protocol note goes out for both target kinds,
// field-delivered reasoning never reaches the
// answer text, and think-tagged reasoning is
// stripped — but any prose in the content around
// the one block silently killed the offer. The
// rule is now: exactly one complete fenced block
// is the proposal, prose regardless (the landing
// only ever inserts the block's lines).
// ------------------------------------------------

/// A title double-click counterpart of `a8i_setup`: fn b's
/// title text clicked (the whole section is the
/// selection), the panel open on that selection
/// against a recording stub serving `responses`.
fn a8i_title_setup(
    name: &str,
    responses: Vec<String>,
) -> (Model, std::path::PathBuf, Arc<std::sync::Mutex<Vec<Vec<u8>>>>) {
    let (url, bodies) = ai_stub_recording(responses);
    let (mut m, path) = temp_model(name, TWO_ROOT_SRC);
    set_viewport(&mut m, 80, 24, 0);
    // Rows: 0 header, 1 a header, 2 root 4, 3 b
    // header.
    click_at(&mut m, 8, 3);
    click_at(&mut m, 8, 3);
    assert!(m.view_selection.is_some());
    open_ai_on_selection(&mut m, &url);
    (m, path, bodies)
}

/// An SSE response whose reasoning arrives in the
/// provider's `reasoning` delta field (OpenRouter
/// style), the content chunks after it — the way
/// reasoning models actually deliver in this
/// codebase: reasoning and content are separate
/// streams, the session routes reasoning to its
/// own outcome, and only content reaches the
/// answer entry the extractor reads.
fn ai_sse_reasoning_field(reasoning: &str, contents: &[&str]) -> String {
    let mut events: Vec<String> = vec![
        serde_json::json!({"choices":[{"delta":{"reasoning": reasoning}}]}).to_string(),
    ];
    for c in contents {
        events.push(
            serde_json::json!({"choices":[{"delta":{"content": c}}]}).to_string(),
        );
    }
    let refs: Vec<&str> = events.iter().map(|s| s.as_str()).collect();
    ai_sse_events(&refs)
}

/// Same, with the DeepSeek-style `reasoning_content`
/// delta field.
fn ai_sse_reasoning_content_field(reasoning: &str, contents: &[&str]) -> String {
    let mut events: Vec<String> = vec![
        serde_json::json!({"choices":[{"delta":{"reasoning_content": reasoning}}]})
            .to_string(),
    ];
    for c in contents {
        events.push(
            serde_json::json!({"choices":[{"delta":{"content": c}}]}).to_string(),
        );
    }
    let refs: Vec<&str> = events.iter().map(|s| s.as_str()).collect();
    ai_sse_events(&refs)
}

#[test]
fn a8i_title_double_click_think_tags_plus_block_auto_lands_the_draft() {
    // Shape (a) on a title double-click target: think
    // content inline in the reply (tags in the
    // content stream), then exactly one block —
    // the think strip leaves the block, and the
    // draft auto-lands on the clicked section.
    let (mut m, path, _bodies) = a8i_title_setup(
        "a8i-fix-a-title",
        vec![ai_sse(&[
            "<think>The user wants a comment on fn b.</think>\n```rust\nfn b() {\n    // Does y.\n    y();\n}\n```",
        ])],
    );
    ai_ask(&mut m, "Add a short comment at the top of this function.");
    ai_wait_idle(&mut m);
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    assert_eq!(edit.path, vec![1]);
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn b() {", "    // Does y.", "    y();", "}"]);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_prose_around_one_block_auto_lands_only_the_block() {
    // Shape (b), the offer fix's core: prose
    // BEFORE the block (a chat-style lead-in) —
    // the draft auto-lands, and the landing
    // splices the block's lines only: the prose
    // is in the buffer nowhere, because the
    // landing consumes the block, never the
    // reply around it.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-fix-b-before",
        vec![ai_sse(&[
            "Here is the replacement:\n\n```rust\n    x();\n    z();\n}\n```",
        ])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn a() {", "    x();", "    z();", "}", ""]);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");

    // Prose AFTER the block (a closing remark):
    // same offer.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-fix-b-after",
        vec![ai_sse(&[
            "```rust\n    x();\n    z();\n}\n```\n\nThis adds the z call before the close.",
        ])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_title_double_click_prose_around_block_auto_lands_the_draft() {
    // Shape (b) on a title double-click target — Jojo's
    // exact first attempt ("add a short comment at
    // top this function" on a clicked function):
    // the protocol note went out (asserted on the
    // recorded request), the reply is chat-shaped,
    // and the draft now auto-lands on it.
    let (mut m, path, bodies) = a8i_title_setup(
        "a8i-fix-b-title",
        vec![ai_sse(&[
            "Sure — here is the function with the comment added:\n\n```rust\nfn b() {\n    // Does y.\n    y();\n}\n```",
        ])],
    );
    ai_ask(&mut m, "Add a short comment at the top of this function.");
    ai_wait_idle(&mut m);
    {
        let seen = lock_unpoisoned(&bodies);
        assert_eq!(seen.len(), 1);
        let text = String::from_utf8_lossy(&seen[0]).into_owned();
        assert!(text.contains("[gev note:"), "note missing: {text}");
    }
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    assert_eq!(edit.path, vec![1]);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_reasoning_field_reply_auto_lands_the_draft() {
    // Shape (c), drag target: reasoning delivered
    // in the provider's `reasoning` field — it
    // lands in its own Thinking entry, the answer
    // entry holds content only, and the block-only
    // content auto-lands as the draft.
    let (mut m, path, bodies) = a8i_setup(
        "a8i-fix-c-drag",
        vec![ai_sse_reasoning_field(
            "The user wants these lines rewritten with z.",
            &["```rust\n    x();\n    z();\n}\n```"],
        )],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    {
        let seen = lock_unpoisoned(&bodies);
        assert_eq!(seen.len(), 1);
        let text = String::from_utf8_lossy(&seen[0]).into_owned();
        assert!(text.contains("[gev note:"), "note missing: {text}");
    }
    assert!(
        m.ai.entries.iter().any(|e| matches!(e, AiEntry::Thinking { .. })),
        "the reasoning arrived as a thinking entry"
    );
    assert!(m.edit.is_some(), "the draft auto-landed");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_title_double_click_reasoning_field_reply_auto_lands_the_draft() {
    // Shape (c) on a title double-click target.
    let (mut m, path, _bodies) = a8i_title_setup(
        "a8i-fix-c-title",
        vec![ai_sse_reasoning_field(
            "Add a comment at the top of fn b.",
            &["```rust\nfn b() {\n    // Does y.\n    y();\n}\n```"],
        )],
    );
    ai_ask(&mut m, "Add a short comment at the top of this function.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_reasoning_content_field_reply_auto_lands_the_draft() {
    // Shape (c) via the DeepSeek-style
    // `reasoning_content` field: same routing,
    // same auto-land.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-fix-c-rc",
        vec![ai_sse_reasoning_content_field(
            "Rewrite with z.",
            &["```rust\n    x();\n    z();\n}\n```"],
        )],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed");
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_reasoning_field_and_prose_around_block_auto_lands_the_draft() {
    // Jojo's composite live shape: reasoning in
    // its own field (the panel showed `▸ thinking`)
    // AND chat prose around the block in the
    // content. Before the offer fix this died on
    // the prose; now the block auto-lands as the
    // draft at the completion.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-fix-c-composite",
        vec![ai_sse_reasoning_field(
            "The user wants a comment added at the top.",
            &["Here's the updated function:\n\n```rust\n    x();\n    z();\n}\n```"],
        )],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    let edit = m.edit.as_ref().expect("the draft auto-landed");
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn a() {", "    x();", "    z();", "}", ""]);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_unclosed_fence_names_the_failure_and_offers_nothing() {
    // A retained refusal, now VISIBLE: the reply
    // starts a block and never closes it (the
    // truncated-reply shape). No offer — but the
    // panel names the failure instead of leaving
    // the user to wonder whether the request was
    // understood. Enter on the empty input is a
    // send again, not a landing.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-fix-unclosed",
        vec![
            ai_sse(&["Here is the replacement:\n\n```rust\n    x();\n    z();"]),
            ai_sse(&["Follow-up answer."]),
        ],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(
        ai_notices(&m).iter().any(|n| n
            == "no draft — the reply's code block was cut off before it closed; ask again"),
        "{:?}",
        ai_notices(&m)
    );
    press(&mut m, KeyCode::Enter);
    ai_wait_idle(&mut m);
    assert!(m.edit.is_none(), "no draft ever opened");
    std::fs::remove_file(&path).expect("temp file is cleaned up");

    // Same on a title double-click target.
    let (mut m, path, _bodies) = a8i_title_setup(
        "a8i-fix-unclosed-title",
        vec![ai_sse(&["```rust\nfn b() {\n    // Does y.\n    y();"])],
    );
    ai_ask(&mut m, "Add a short comment at the top of this function.");
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(
        ai_notices(&m).iter().any(|n| n
            == "no draft — the reply's code block was cut off before it closed; ask again"),
        "{:?}",
        ai_notices(&m)
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_empty_block_names_the_failure_and_offers_nothing() {
    // The other retained refusal, now visible: one
    // complete block, all whitespace inside — the
    // empty rule (a model failing, not a deletion
    // request), named in the panel.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-fix-empty-block",
        vec![ai_sse(&["```rust\n\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(!m.ai_preview().contains("draft ready"));
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n == "no draft — the reply's code block was empty"),
        "{:?}",
        ai_notices(&m)
    );
    assert!(m.edit.is_none());
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

// ------------------------------------------------
// A8i.1 auto-land follow-up (Amendment 4): the
// draft lands at the completion — the Enter
// approval gate is gone, the draft/save
// distinction is the safety boundary. The one
// guard: a non-empty input at the completion
// holds the proposal pending behind the old
// Enter offer. And a landed block wider than
// the selection (it repeats the lines beside
// the range) words its draft status with a
// duplication warning — advisory only.
// ------------------------------------------------

#[test]
fn a8i_typing_a_follow_up_holds_the_proposal_for_enter() {
    // The guard branch, pinned end to end: the
    // user starts typing a follow-up while the
    // turn is in flight, so at the completion the
    // input is non-empty and auto-land must NOT
    // yank them into the editor. The proposal
    // stays pending with the Enter-to-apply offer
    // exactly as before auto-land; clearing the
    // input and pressing Enter then lands it.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-autoland-hold",
        vec![ai_sse(&["```rust\n    x();\n    z();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    m.ai.input = "hold on".to_string();
    m.ai.input_cursor = m.ai.input.chars().count();
    ai_wait_idle(&mut m);
    assert!(m.ai.open, "the panel stayed open");
    assert!(m.edit.is_none(), "nothing landed while typing");
    assert!(
        ai_notices(&m)
            .iter()
            .any(|n| n.starts_with("draft ready — Enter")),
        "{:?}",
        ai_notices(&m)
    );
    assert!(
        m.ai_preview().starts_with("draft ready — Enter"),
        "{}",
        m.ai_preview()
    );
    // Clear the input, Enter: the held proposal
    // lands through the same path.
    m.ai.input.clear();
    m.ai.input_cursor = 0;
    press(&mut m, KeyCode::Enter);
    assert!(!m.ai.open, "the panel closed into the draft");
    let edit = m.edit.as_ref().expect("the held draft landed");
    let texts: Vec<&str> = edit.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, vec!["fn a() {", "    x();", "    z();", "}", ""]);
    assert_eq!(
        m.status.as_deref(),
        Some("AI draft — review · Ctrl+S keeps it · Esc discards")
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_ROOT_SRC);
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_span_warning_when_the_block_repeats_the_following_lines() {
    // Jojo's live shape: a small selection, a
    // block that runs past it and repeats the
    // file lines standing after the range — the
    // draft now holds those lines twice, and its
    // status says so. (The block's tail — blank,
    // `fn b() {`, `y();` — aligns with the three
    // following lines; the blank is trivial, the
    // two code lines are the non-trivial run.)
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-span-tail",
        vec![ai_sse(&[
            "```rust\n    x();\n    z();\n}\n\nfn b() {\n    y();\n```",
        ])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the wide draft still landed");
    assert_eq!(
        m.status.as_deref(),
        Some(
            "AI draft — review · Ctrl+S keeps it · Esc discards · the reply looks wider than the selection — check for duplicated lines"
        )
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_span_warning_when_the_block_repeats_the_preceding_lines() {
    // The head twin: the block opens by repeating
    // the two lines standing immediately before
    // the selection (the def line and the first
    // body line), then carries the replacement —
    // the draft holds the repeated pair twice.
    const PY_SRC: &str = "def a():\n    x = 1\n    y = 2\n    z = 3\n";
    let (url, _bodies) = ai_stub_recording(vec![ai_sse(&[
        "```python\ndef a():\n    x = 1\n    y = 22\n    z = 3\n```",
    ])]);
    let (mut m, path) = temp_model_ext("a8i-span-head", "py", PY_SRC);
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body line 2,
    // 3 body line 3, 4 body line 4 — select lines
    // 3–4.
    drag_rows(&mut m, 3, 4);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the wide draft still landed");
    assert_eq!(
        m.status.as_deref(),
        Some(
            "AI draft — review · Ctrl+S keeps it · Esc discards · the reply looks wider than the selection — check for duplicated lines"
        )
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_span_no_warning_for_a_same_span_replacement() {
    // The clean case the rule must never trip: a
    // block that replaces exactly the selected
    // lines, its tail and head matching nothing
    // beside the range — the status is the plain
    // AI-draft line, no warning suffix.
    let (mut m, path, _bodies) = a8i_setup(
        "a8i-span-clean",
        vec![ai_sse(&["```rust\n    x();\n    z();\n}\n```"])],
    );
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed");
    assert_eq!(
        m.status.as_deref(),
        Some("AI draft — review · Ctrl+S keeps it · Esc discards")
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

#[test]
fn a8i_span_no_warning_for_a_single_line_overlap() {
    // One line in common is not a warning: the
    // block runs one line past the selection and
    // that line (`fn b() {`) also stands first
    // after the range — a single aligned
    // non-trivial line, below the two-line bar.
    // The draft lands unwarned (the conservative
    // rule's known blind spot, pinned as such).
    const ADJACENT_SRC: &str = "fn a() {\n    x();\n}\nfn b() {\n    y();\n}\n";
    let (url, _bodies) = ai_stub_recording(vec![ai_sse(&[
        "```rust\n    z();\n}\nfn b() {\n```",
    ])]);
    let (mut m, path) = temp_model_ext("a8i-span-one", "rs", ADJACENT_SRC);
    set_viewport(&mut m, 80, 24, 0);
    m.expanded.insert(vec![0]);
    m.rebuild();
    // Rows: 0 header, 1 a header, 2 body line 2,
    // 3 body line 3, 4 b header — select lines
    // 2–3 of fn a.
    drag_rows(&mut m, 2, 3);
    open_ai_on_selection(&mut m, &url);
    ai_ask(&mut m, "Rewrite these lines.");
    ai_wait_idle(&mut m);
    assert!(m.edit.is_some(), "the draft auto-landed");
    assert_eq!(
        m.status.as_deref(),
        Some("AI draft — review · Ctrl+S keeps it · Esc discards")
    );
    std::fs::remove_file(&path).expect("temp file is cleaned up");
}

/// A credential store that counts its reads and
/// hands out one fixed secret (E1 regression seam for
/// the panel's logger bootstrap). The counter is
/// shared with the test through an `Arc`, since the
/// session holds the store behind the trait object.
struct E1CountingStore {
    reads: Arc<std::sync::atomic::AtomicUsize>,
}

impl ai::CredentialStore for E1CountingStore {
    fn resolve_credential(&self, _credential: &str) -> Result<String, ai::StoreError> {
        self.reads
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok("sk-editor-test-secret".to_string())
    }

    fn get_credential(
        &self,
        _credential: &str,
    ) -> Result<ai::CredentialEnvelope, ai::CredentialError> {
        self.reads
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ai::CredentialEnvelope::new("https://example.test", "sk-editor-test-secret")
    }
}

/// A temp HOME whose ai.toml names one stored
/// provider (origin https://example.test, matching
/// E1CountingStore's envelope), for the E1 logger
/// tests. Returns the home dir; the caller holds
/// HOME_LOCK and restores the env.
fn e1_log_home() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gev-e1log-{}-{}",
        std::process::id(),
        ailog::new_session_id()
    ));
    let cfg_dir = dir.join(".config").join("gev");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("ai.toml"),
        "base_url = \"https://example.test/v1\"\nmodel = \"stub/model\"\nauth = \"stored\"\ncredential = \"cred-1\"\nsystem_prompt_extra = \"the key is sk-editor-test-secret\"\n",
    )
    .unwrap();
    dir
}

fn e1_open_panel_reads(
    log_dir: Option<&std::path::Path>,
) -> (usize, Option<std::path::PathBuf>) {
    let mut m = two_root_model();
    let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let store: Arc<dyn ai::CredentialStore> = Arc::new(E1CountingStore {
        reads: reads.clone(),
    });
    m.ai.session.attach_store(store);
    let _log_env = match log_dir {
        Some(dir) => EnvRestore::set("GEV_AI_LOG_DIR", dir.as_os_str()),
        None => EnvRestore::set("GEV_AI_LOG_DIR", std::ffi::OsStr::new("")),
    };
    press(&mut m, KeyCode::Char('a'));
    let session_dir = m.ai.session.logger().map(|l| l.session_dir().to_path_buf());
    (reads.load(std::sync::atomic::Ordering::SeqCst), session_dir)
}

#[test]
fn e1_log_ensure_failure_adds_no_credential_resolutions() {
    // The panel open itself resolves the selected
    // provider's key for its own purposes (config and
    // state reconciliation) in every revision — the
    // E1 pin is comparative: with an uncreatable log
    // directory, ai_log_ensure must add ZERO
    // resolutions over that baseline, and with a
    // creatable one it must add some (its own), with
    // the secret registered before session_start.
    let _home_guard = lock_unpoisoned(&HOME_LOCK);
    let home = e1_log_home();
    let _home_env = EnvRestore::set("HOME", home.as_os_str());

    let (baseline, no_logger) = e1_open_panel_reads(None);
    assert!(no_logger.is_none(), "no log config, no logger");

    let blocker = home.join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    let (failure, no_logger) = e1_open_panel_reads(Some(&blocker.join("logs")));
    assert!(no_logger.is_none(), "uncreatable dir, no logger");
    assert_eq!(
        failure, baseline,
        "creation failure adds no credential resolutions (E1)"
    );

    let log_dir = home.join("logs");
    let (success, session_dir) = e1_open_panel_reads(Some(&log_dir));
    let session_dir = session_dir.expect("logger attaches on success");
    assert!(
        success > baseline,
        "the bootstrap resolves after creation ({success} > {baseline})"
    );
    let events = std::fs::read_to_string(session_dir.join("events.jsonl"))
        .expect("events.jsonl written");
    assert!(events.contains("\"session_start\""), "got: {events}");
    assert!(
        !events.contains("sk-editor-test-secret"),
        "secret leaked: {events}"
    );
    assert!(events.contains("[redacted]"), "redaction marked: {events}");
    let _ = std::fs::remove_dir_all(&home);
}
