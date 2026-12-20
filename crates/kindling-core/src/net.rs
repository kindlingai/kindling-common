use crate::proto::{NetInterface, NetInventory};
#[cfg(unix)]
use nix::net::if_::InterfaceFlags;
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket as StdUdpSocket};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interface {
    pub name: String,
    pub addrs: Vec<(Ipv4Addr, u8)>,
    pub default_route: bool,
    pub rdma: Vec<String>,
}

pub fn is_loopback_bind(bind: &str) -> bool {
    bind.trim()
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Up, non-loopback IPv4 interfaces with default route and RDMA.
pub fn interfaces() -> Vec<Interface> {
    let default_ip = detect_default_route_ipv4();
    let rdma_map = detect_rdma_devices();

    let by_name = host_addrs();

    by_name
        .into_iter()
        .map(|(name, addrs)| {
            let default_route =
                default_ip.is_some_and(|dip| addrs.iter().any(|(ip, _)| *ip == dip));
            let rdma = rdma_map.get(&name).cloned().unwrap_or_default();
            Interface {
                name,
                addrs,
                default_route,
                rdma,
            }
        })
        .collect()
}

#[cfg(unix)]
fn host_addrs() -> BTreeMap<String, Vec<(Ipv4Addr, u8)>> {
    let mut by_name: BTreeMap<String, Vec<(Ipv4Addr, u8)>> = BTreeMap::new();
    if let Ok(iter) = nix::ifaddrs::getifaddrs() {
        for ifa in iter {
            if !ifa.flags.contains(InterfaceFlags::IFF_UP)
                || ifa.flags.contains(InterfaceFlags::IFF_LOOPBACK)
            {
                continue;
            }
            let Some(addr) = ifa.address.and_then(|a| a.as_sockaddr_in().copied()) else {
                continue;
            };
            let ip = addr.ip();
            if ip.is_loopback() {
                continue;
            }
            let prefix = ifa
                .netmask
                .and_then(|m| m.as_sockaddr_in().copied())
                .map(|m| u32::from(m.ip()).leading_ones() as u8)
                .unwrap_or(32);

            let entry = by_name.entry(ifa.interface_name).or_default();
            if !entry.contains(&(ip, prefix)) {
                entry.push((ip, prefix));
            }
        }
    }
    by_name
}

#[cfg(windows)]
fn host_addrs() -> BTreeMap<String, Vec<(Ipv4Addr, u8)>> {
    let mut by_name: BTreeMap<String, Vec<(Ipv4Addr, u8)>> = BTreeMap::new();
    for (name, data) in sysinfo::Networks::new_with_refreshed_list().iter() {
        let addrs: Vec<(Ipv4Addr, u8)> = data
            .ip_networks()
            .iter()
            .filter_map(|n| match n.addr {
                std::net::IpAddr::V4(ip) if is_inventory_ipv4(ip) => Some((ip, n.prefix)),
                _ => None,
            })
            .collect();
        if !addrs.is_empty() {
            by_name.insert(name.clone(), addrs);
        }
    }
    by_name
}

/// Inventory skips loopback and link-local (169.254.0.0/16) addresses.
#[cfg(any(windows, test))]
fn is_inventory_ipv4(ip: Ipv4Addr) -> bool {
    !ip.is_loopback() && !ip.is_link_local()
}

/// Interfaces and memlock status in sync wire shape.
pub fn to_net_inventory() -> NetInventory {
    let ifaces = interfaces();
    NetInventory {
        interfaces: ifaces
            .into_iter()
            .map(|iface| NetInterface {
                name: iface.name,
                addrs: iface
                    .addrs
                    .into_iter()
                    .map(|(ip, prefix)| format!("{ip}/{prefix}"))
                    .collect(),
                default_route: iface.default_route,
                rdma: iface.rdma,
            })
            .collect(),
        memlock_unlimited: memlock_unlimited(),
    }
}

/// Unlimited locked memory (RDMA needs it). Always true on macOS.
pub fn memlock_unlimited() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/limits")
            .map(|raw| parse_proc_limits_memlock(&raw))
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_limits_memlock(contents: &str) -> bool {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("Max locked memory") {
            let mut cols = rest.split_whitespace();
            if let Some(soft) = cols.next() {
                return soft.eq_ignore_ascii_case("unlimited");
            }
        }
    }
    false
}

fn detect_default_route_ipv4() -> Option<Ipv4Addr> {
    let sock = StdUdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("1.1.1.1:53").ok()?;
    match sock.local_addr().ok()? {
        SocketAddr::V4(v4) => Some(*v4.ip()),
        SocketAddr::V6(_) => None,
    }
}

#[cfg(target_os = "linux")]
fn detect_rdma_devices() -> BTreeMap<String, Vec<String>> {
    use std::collections::BTreeSet;
    use std::path::Path;

    let mut by_netdev: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let root = Path::new("/sys/class/infiniband");
    let Ok(entries) = std::fs::read_dir(root) else {
        return BTreeMap::new();
    };

    for entry in entries.flatten() {
        let Some(dev_name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let dev_path = entry.path();
        let mut found_netdev = false;

        if let Ok(net_entries) = std::fs::read_dir(dev_path.join("device/net")) {
            for net_entry in net_entries.flatten() {
                if let Some(netdev) = net_entry.file_name().to_str()
                    && !netdev.is_empty()
                {
                    by_netdev
                        .entry(netdev.to_string())
                        .or_default()
                        .insert(dev_name.clone());
                    found_netdev = true;
                }
            }
        }

        if !found_netdev
            && let Ok(raw) = std::fs::read_to_string(dev_path.join("ports/1/gid_attrs/ndevs/0"))
        {
            let netdev = raw.trim();
            if !netdev.is_empty() {
                by_netdev
                    .entry(netdev.to_string())
                    .or_default()
                    .insert(dev_name);
            }
        }
    }

    by_netdev
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn detect_rdma_devices() -> BTreeMap<String, Vec<String>> {
    BTreeMap::new()
}

/// Returns true if `ip` lies inside the IPv4 CIDR `net_ip/prefix`.
pub fn ipv4_in_cidr(ip: Ipv4Addr, net_ip: Ipv4Addr, prefix: u8) -> bool {
    if prefix > 32 {
        return false;
    }
    if prefix == 0 {
        return true;
    }
    let mask = !0u32 << (32 - prefix);
    (u32::from(ip) & mask) == (u32::from(net_ip) & mask)
}

/// True if `ip` is in a local non-loopback subnet (<32).
pub fn is_local_ip(ip: Ipv4Addr, ifaces: &[Interface]) -> bool {
    ifaces.iter().any(|iface| {
        iface.addrs.iter().any(|&(net_ip, prefix)| {
            prefix < 32 && !net_ip.is_loopback() && ipv4_in_cidr(ip, net_ip, prefix)
        })
    })
}

#[cfg(test)]
mod net_test;
