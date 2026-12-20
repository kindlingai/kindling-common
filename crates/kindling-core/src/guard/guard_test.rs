use super::*;

#[test]
fn knob_args_flags() {
    let knobs = InstanceKnobs {
        max_model_len: Some(4096),
        slots: Some(2),
        served_model_name: Some("qwen".into()),
        kv_cache_tokens: Some(8192),
        default_reasoning_effort: Some("medium".into()),
    };
    let args = knob_args(&knobs);
    for pair in [
        ["--max-model-len", "4096"],
        ["--slots", "2"],
        ["--served-model-name", "qwen"],
        ["--kv-cache-tokens", "8192"],
        ["--default-reasoning-effort", "medium"],
    ] {
        assert!(args.windows(2).any(|w| w == pair));
    }
}

#[test]
fn mentat_args_optional() {
    let min = mentat_cluster_args("10.0.0.1:9000", "g1", 2, "", "  ", 0);
    assert_eq!(
        min,
        ["--mentat", "10.0.0.1:9000", "--group", "g1", "--ranks", "2"]
    );
    let full = mentat_cluster_args("10.0.0.1:9000", "g1", 2, "10.0.0.1", "tp", 7777);
    assert!(full.windows(2).any(|w| w == ["--head", "10.0.0.1"]));
    assert!(full.windows(2).any(|w| w == ["--mentat-shape", "tp"]));
    assert!(full.windows(2).any(|w| w == ["--peer-port", "7777"]));
}
