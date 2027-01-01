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

    // Raw-TOML clearing behavior (rejected by validate_recipe, handled defensively here).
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
fn json_recipe_matches_toml() {
    let toml = format!(
        "name = \"My_Model\"\nabout = \"x\"\n[weights]\nhf = \"{BASE_HF}\"\n\
         [lower]\nshape = [[\"a:b\", 2]]\n[config.\"generation_config.json\"]\ntop_p = 0.9\n"
    );
    let flat = serde_json::to_value(parse_recipe(&toml).unwrap()).unwrap();
    let json = model_json(&flat, "llm", "k4").unwrap();
    let mut want = parse_recipe(&toml).unwrap();
    want.insert("name".into(), "my-model".into());
    let serve = toml::Table::from_iter([("served_model_name".into(), "My_Model".into())]);
    want.insert("serve".into(), serve.into());
    assert_eq!(parse_recipe(&json).unwrap(), want);
    assert_eq!(validate_recipe(&json).unwrap().repos, ["org/base"]);

    let doc = |base: &str, variants: &str| {
        format!(
            "{{\"schema\":\"2.0.1\",\"kind\":\"model\",\"model\":{{\"id\":\"m\"}},\
             \"base\":{base},\"variants\":[{variants}]}}"
        )
    };
    let hf = format!("{{\"name\":\"v\",\"weights\":{{\"hf\":\"{BASE_HF}\",\"file\":null}}}}");
    let merged = parse_recipe(&doc("{\"weights\":{\"file\":\"a\",\"width\":2}}", &hf)).unwrap();
    assert_eq!(merged["weights"]["width"].as_integer(), Some(2));
    assert!(merged["weights"].get("file").is_none());

    for (base, variants) in [
        ("{}", format!("{hf},{hf}")),
        ("{}", String::new()),
        ("{\"script\":\"x.js\"}", hf.clone()),
        ("{\"module\":\"m\"}", hf.clone()),
        (
            "{\"serve\":{\"kv_cache_tokens\":4096,\"slots\":1}}",
            hf.clone(),
        ),
        ("{\"weights\":{\"path\":\"/etc\"}}", hf.clone()),
    ] {
        assert!(
            validate_recipe(&doc(base, &variants)).is_err(),
            "{base} {variants}"
        );
    }
}

#[test]
fn json_engine_gate() {
    let pick = |toml, json, engine| pick_recipe(toml, json, Some("fast"), engine);
    assert_eq!(pick("t", Some("{}"), "0.8.20"), ("{}", None));
    assert_eq!(pick("t", Some("{}"), "0.8.19"), ("t", Some("fast")));
    assert_eq!(pick("t", None, "0.8.20"), ("t", Some("fast")));
    assert_eq!(pick("", Some("{}"), "0.8.19"), ("{}", None));
}

#[test]
fn magnet_and_engine_gate() {
    let v2 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let v1 = "0123456789abcdef0123456789abcdef01234567";
    let h = parse_magnet_hashes(&format!("magnet:?xt=urn:btmh:1220{v2}&xt=urn:btih:{v1}")).unwrap();
    assert_eq!(h.v2.as_deref(), Some(v2));
    assert_eq!(h.v1.as_deref(), Some(v1));
    assert_eq!(h.primary(), Some(v2));
    assert!(parse_magnet_hashes(&format!("magnet:?xt=urn:btih:{v1}\n")).is_err());

    assert!(engine_at_least("0.8.14", ">=0.8.13"));
    assert!(engine_at_least("v0.8.14", ">=0.8.14"));
    assert!(engine_at_least("0.8.14", "0.8.14"));
    assert!(engine_at_least("0.8.14", ""));
    assert!(engine_at_least("0.8.14", ">=0.8.14-rc.1"));
    assert!(!engine_at_least("0.8.14-rc.1", ">=0.8.14"));
    assert!(engine_at_least("0.8.14-rc.10", ">=0.8.14-rc.2"));
    assert!(!engine_at_least("0.8.13", ">=0.8.14"));
    assert!(!engine_at_least("0.8.14", ">= 0.8.14"));
    assert!(!engine_at_least("0.8.14", "<0.9.0"));
    assert!(!engine_at_least("bad", ">=0.8.0"));
}

#[test]
fn serve_moe_validation() {
    for ok in [
        "ep", "tp", "ep+1", "ep+16", "tp2", "tp12", "tp2+24", "tp4+64",
    ] {
        let raw = format!("[weights]\nhf = \"{BASE_HF}\"\n[serve]\nmoe = \"{ok}\"\n");
        validate_recipe(&raw).unwrap_or_else(|e| panic!("moe={ok} should pass: {e}"));
    }

    for bad in [
        "", "dp", "ep+0", "ep+", "tp0", "tp0+24", "tp2+0", "tp2+", "tp+24", "tp2+04", "tp2+24+1",
        "tp;x",
    ] {
        let raw = format!("[weights]\nhf = \"{BASE_HF}\"\n[serve]\nmoe = \"{bad}\"\n");
        let err = validate_recipe(&raw).expect_err(&format!("moe={bad} must fail"));
        assert!(err.message.contains("[serve].moe"), "{err}");
    }
}
