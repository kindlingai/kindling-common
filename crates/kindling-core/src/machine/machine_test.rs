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
    assert_eq!(probe.inventory.class, None);
    assert_eq!(probe.inventory.ram_step, None);
}

#[test]
fn parse_machine_class_and_ram_step() {
    let json = r#"{"os":"linux","arch":"aarch64","device":"NVIDIA GB10","backend":"cuda","device_arch":"sm_121","shares_host_memory":true,"device_memory_gb":128,"device_free_gb":120,"host_memory_gb":128,"host_available_gb":120,"class":"cuda.sm_121.128g.1x","ram_step":128}"#;
    let probe = parse_machine_json(json, "spark-0".into()).unwrap();
    assert_eq!(
        probe.inventory.class.as_deref(),
        Some("cuda.sm_121.128g.1x")
    );
    assert_eq!(probe.inventory.ram_step, Some(128));
    let ser = serde_json::to_value(&probe.inventory).unwrap();
    assert_eq!(ser["class"], "cuda.sm_121.128g.1x");
    assert_eq!(ser["ram_step"], 128);
}
