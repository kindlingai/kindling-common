use super::*;

const BASE_HF: &str = "org/base@0000000000000000000000000000000000000000";
const EXTRA_A: &str = "org/asr@1111111111111111111111111111111111111111";
const EXTRA_B: &str = "org/tts@2222222222222222222222222222222222222222";
const EXTRA_B2: &str = "org/tts2@3333333333333333333333333333333333333333";

fn magnet(ch: char) -> String {
    format!("magnet:?xt=urn:btmh:1220{}", ch.to_string().repeat(64))
}

#[test]
fn served_name_validation() {
    let long_ok = "a".repeat(64);
    let long_bad = "a".repeat(65);
    for ok in ["qwen3.8-27b", "a", "foo_bar.1-2", long_ok.as_str()] {
        let base =
            format!("[weights]\nhf = \"{BASE_HF}\"\n[serve]\nserved_model_name = \"{ok}\"\n");
        let parsed = validate_recipe(&base).expect("valid served_model_name");
        assert_eq!(parsed.served_model_name.as_deref(), Some(ok));

        let prof = format!(
            "default_profile = \"p\"\n[weights]\nhf = \"{BASE_HF}\"\n\
             [profile.p.serve]\nserved_model_name = \"{ok}\"\n"
        );
        let parsed = validate_recipe(&prof).expect("valid profile served_model_name");
        assert_eq!(parsed.served_model_name.as_deref(), Some(ok));
    }

    for bad in [
        "",
        "-flag",
        "--served-model-name",
        ".leading-dot",
        "_leading-under",
        "has space",
        "has\\nnewline",
        long_bad.as_str(),
    ] {
        let base =
            format!("[weights]\nhf = \"{BASE_HF}\"\n[serve]\nserved_model_name = \"{bad}\"\n");
        let err = validate_recipe(&base).expect_err("must reject invalid served_model_name");
        assert!(err.message.contains("[serve].served_model_name"), "{err}");

        let prof = format!(
            "[weights]\nhf = \"{BASE_HF}\"\n[profile.p.serve]\nserved_model_name = \"{bad}\"\n"
        );
        let err = validate_recipe(&prof).expect_err("must reject invalid profile name");
        assert!(
            err.message.contains("[profile.p.serve].served_model_name"),
            "{err}"
        );
    }

    let non_str = format!("[weights]\nhf = \"{BASE_HF}\"\n[serve]\nserved_model_name = 42\n");
    assert!(validate_recipe(&non_str).is_err());
}

#[test]
fn weights_revision_magnets() {
    let m1 = magnet('a');
    let m2 = magnet('b');
    let m_asr = magnet('c');
    let m_tts = magnet('d');
    let m_tts2 = magnet('e');
    let m_draft = magnet('f');
    let raw = format!(
        r#"
        [weights]
        hf = "{BASE_HF}"
        magnet = "{m1}"
        revision = "v1"
        [weights.extra]
        asr = "{EXTRA_A}"
        tts = "{EXTRA_B}"
        [weights.extra_magnets]
        asr = "{m_asr}"
        tts = "{m_tts}"

        [profile.inherit.serve]
        slots = 2

        [profile.override.weights]
        magnet = "{m2}"
        revision = "v2"
        [profile.override.weights.extra_magnets]
        tts = "{m_tts2}"
        draft = "{m_draft}"

        [profile.clear.weights]
        revision = ""
        [profile.clear.weights.extra_magnets]
        tts = ""

        [profile.swap_extra.weights.extra]
        asr = "{EXTRA_A}"
        tts = "{EXTRA_B2}"

        [profile.swap_both.weights.extra]
        tts = "{EXTRA_B2}"
        [profile.swap_both.weights.extra_magnets]
        tts = "{m_tts2}"
        "#
    );
    let table: toml::Table = raw.parse().unwrap();

    let base = resolve_weights(&table, None);
    assert_eq!(base.revision, Some("v1"));
    assert_eq!(base.extra_magnets.get("asr"), Some(&m_asr.as_str()));
    assert_eq!(base.extra_magnets.get("tts"), Some(&m_tts.as_str()));
    assert_eq!(base.extra_magnets.len(), 2);

    let inherit = resolve_weights(&table, Some("inherit"));
    assert_eq!(inherit, base);

    let over = resolve_weights(&table, Some("override"));
    assert_eq!(over.magnet, Some(m2.as_str()));
    assert_eq!(over.revision, Some("v2"));
    assert_eq!(over.extra_magnets.get("asr"), Some(&m_asr.as_str()));
    assert_eq!(over.extra_magnets.get("tts"), Some(&m_tts2.as_str()));
    assert_eq!(over.extra_magnets.get("draft"), Some(&m_draft.as_str()));

    let cleared = resolve_weights(&table, Some("clear"));
    assert_eq!(cleared.revision, None);
    assert_eq!(cleared.extra_magnets.get("asr"), Some(&m_asr.as_str()));
    assert_eq!(cleared.extra_magnets.get("tts"), None);

    // Changing extra HF without magnet drops the stale base extra_magnet.
    let swapped = resolve_weights(&table, Some("swap_extra"));
    assert_eq!(swapped.extra.get("tts"), Some(&EXTRA_B2));
    assert_eq!(swapped.extra_magnets.get("tts"), None);
    assert_eq!(swapped.extra_magnets.get("asr"), Some(&m_asr.as_str()));

    let both = resolve_weights(&table, Some("swap_both"));
    assert_eq!(both.extra.get("tts"), Some(&EXTRA_B2));
    assert_eq!(both.extra_magnets.get("tts"), Some(&m_tts2.as_str()));
}

#[test]
fn profile_p2p_revision() {
    let m1 = magnet('1');
    let m_draft = magnet('2');
    let recipe = format!(
        "name = \"p2p\"\n\
         [weights]\n\
         magnet = \"{m1}\"\n\
         revision = \"v1\"\n\
         [weights.extra_magnets]\n\
         draft = \"{m_draft}\"\n\
         [profile.cuda.weights]\n\
         revision = \"v2\"\n"
    );
    let parsed = validate_recipe(&recipe).expect("p2p recipe with profile revision");
    assert!(parsed.has_p2p_only_weights());
    assert!(parsed.pinned_magnets.contains(&PinnedMagnet {
        repo: None,
        name: Some("p2p".into()),
        revision: "v1".into(),
        magnet: m1.clone(),
    }));
    assert!(parsed.pinned_magnets.contains(&PinnedMagnet {
        repo: None,
        name: Some("p2p".into()),
        revision: "v2".into(),
        magnet: m1,
    }));
    assert!(parsed.pinned_magnets.contains(&PinnedMagnet {
        repo: None,
        name: Some("p2p-draft".into()),
        revision: "v2".into(),
        magnet: m_draft,
    }));
}
