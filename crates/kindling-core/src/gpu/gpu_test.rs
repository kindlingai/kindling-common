use super::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "kindling-core-gpu-{label}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

const IOREG: &str = r#"
          "PerformanceStatistics" = {"Device Utilization %"=7,"Renderer Utilization %"=2}
          "PerformanceStatistics" = {"Device Utilization %" = 23, "Tiler Utilization %"=1}
        "#;

const XPU_DUMP: &str = "\
IGSC warning on /dev/mei0
Timestamp, DeviceId, GPU Utilization (%)
14:23:01.123, 0, 14.60
";

const XPU_STATS: &str = r#"
Permission denied on /dev/mei0
{
  "device_id": 0,
  "device_level": [
    {"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": "N/A"},
    {"metrics_type": "XPUM_STATS_ENGINE_GROUP_COMPUTE_ALL_UTILIZATION", "value": 9.4}
  ]
}
"#;

fn smi_files() -> (PathBuf, String, String) {
    let dir = temp_dir("smi");
    let missing = dir.join("missing-smi");
    let local_bin = dir.join("nvidia-smi");
    fs::write(&local_bin, b"#!/bin/sh\n").unwrap();
    let missing_s = missing.to_string_lossy().into_owned();
    let local_s = local_bin.to_string_lossy().into_owned();
    (dir, missing_s, local_s)
}

#[cfg(unix)]
fn smi_unavailable() -> (PathBuf, String) {
    use std::os::unix::fs::PermissionsExt;
    let dir = temp_dir("smi-na");
    let smi = dir.join("nvidia-smi");
    fs::write(
        &smi,
        "#!/bin/sh\ncase \"$1\" in --query-gpu=*) echo '[N/A]';; *) echo 4242;; esac\n",
    )
    .unwrap();
    fs::set_permissions(&smi, fs::Permissions::from_mode(0o755)).unwrap();
    let smi = smi.to_string_lossy().into_owned();
    (dir, smi)
}

fn rocm_cards() -> PathBuf {
    let dir = temp_dir("rocm");
    for (card, usage) in [("card0", "8\n"), ("card1", "37\n"), ("card0-DP-1", "99\n")] {
        let device = dir.join(card).join("device");
        fs::create_dir_all(&device).unwrap();
        fs::write(device.join("gpu_busy_percent"), usage).unwrap();
    }
    dir
}

#[test]
fn finds_first_candidate() {
    let (dir, missing, local) = smi_files();
    assert_eq!(
        find_nvidia_smi_in(&[&missing, &local]),
        Some(local.as_str())
    );
    assert_eq!(find_nvidia_smi_in(&[&missing]), None);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn parses_smi_max() {
    use NvidiaUtilParse::*;
    for (input, expected) in [
        ("3\n42\n15\n", Percent(42)),
        ("[N/A]\n", NotAvailable),
        ("not-a-number\n", Invalid),
        ("", Invalid),
    ] {
        assert_eq!(parse_nvidia_smi_utilization(input), expected);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn na_fallback_opt() {
    let (dir, smi) = smi_unavailable();
    assert_eq!(probe_cuda(&smi, None).await, None);
    assert_eq!(probe_cuda(&smi, Some(&|_| false)).await, Some(100));
    assert_eq!(probe_cuda(&smi, Some(&|_| true)).await, Some(0));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn filters_descendant_apps() {
    assert_eq!(parse_compute_pids("").unwrap(), Vec::<u32>::new());
    assert_eq!(parse_compute_pids("100\n200\n").unwrap(), vec![100, 200]);
    assert!(parse_compute_pids("error: driver").is_none());

    let parents: HashMap<u32, u32> = HashMap::from([(200, 100), (300, 200), (400, 1)]);
    assert!(is_descendant_with(100, 100, |p| parents.get(&p).copied()));
    assert!(is_descendant_with(300, 100, |p| parents.get(&p).copied()));
    assert!(!is_descendant_with(400, 100, |p| parents.get(&p).copied()));
}

#[test]
fn rocm_reads_max() {
    let dir = rocm_cards();
    assert_eq!(rocm_busy_in(&dir), Some(37));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ioreg_parses_device_utilization() {
    assert_eq!(parse_ioreg_utilization(IOREG), Some(23));
    assert_eq!(parse_ioreg_utilization("no utilization here"), None);
}

#[test]
fn parses_xpu_output() {
    assert_eq!(parse_xpu_smi_dump(XPU_DUMP), Some(15));
    assert_eq!(
        parse_xpu_smi_dump("Timestamp, DeviceId, GPU Utilization (%)\n14:23:01, 0, N/A\n"),
        None
    );

    assert_eq!(parse_xpu_stats(XPU_STATS), Some(9));
    assert_eq!(
        parse_xpu_stats(
            r#"{"device_level":[{"metrics_type":"XPUM_STATS_GPU_UTILIZATION","value":"N/A"}]}"#
        ),
        None
    );
}
