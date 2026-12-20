use super::*;

#[test]
fn longest_mount_prefix() {
    let mounts = [
        (Path::new("/"), "root"),
        (Path::new("/var"), "var"),
        (Path::new("/var/lib/kindling"), "kindling"),
    ];
    assert_eq!(
        longest_mount(Path::new("/var/lib/kindling/weights"), mounts.into_iter()),
        Some("kindling")
    );
}

#[test]
fn parse_host_fallback() {
    let json = r#"{"os":"linux","arch":"x86_64","device":"CPU","backend":"host","device_memory_gb":0,"host_memory_gb":32,"host_available_gb":20}"#;
    let probe = parse_machine_json(json, "box".into()).unwrap();
    assert!(probe.supported);
    assert!(probe.inventory.shares_host_memory);
    assert_eq!(probe.inventory.device_memory_bytes, gb_to_bytes(32.0));
    assert_eq!(probe.device_free_bytes, Some(gb_to_bytes(20.0)));
}
