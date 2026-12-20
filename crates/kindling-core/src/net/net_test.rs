use super::*;

#[test]
fn loopback_bind_detection() {
    assert!(is_loopback_bind("127.0.0.1"));
    assert!(is_loopback_bind("::1"));
    assert!(!is_loopback_bind("0.0.0.0"));
    assert!(!is_loopback_bind("192.168.1.10"));
}

#[test]
fn cidr_checks() {
    assert!(ipv4_in_cidr(
        Ipv4Addr::new(192, 168, 1, 42),
        Ipv4Addr::new(192, 168, 1, 0),
        24
    ));
    assert!(!ipv4_in_cidr(
        Ipv4Addr::new(192, 168, 2, 1),
        Ipv4Addr::new(192, 168, 1, 0),
        24
    ));
    assert!(is_inventory_ipv4(Ipv4Addr::new(10, 0, 0, 5)));
    assert!(!is_inventory_ipv4(Ipv4Addr::new(127, 0, 0, 1)));
    assert!(!is_inventory_ipv4(Ipv4Addr::new(169, 254, 1, 1)));
    assert!(parse_proc_limits_memlock(
        "Max locked memory         unlimited            unlimited            bytes\n"
    ));
    assert!(!parse_proc_limits_memlock(
        "Max locked memory         65536                65536                bytes\n"
    ));
}
