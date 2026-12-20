#[derive(Debug, Clone, PartialEq, Eq)]
struct Semver {
    major: u64,
    minor: u64,
    patch: u64,
    pre: Vec<String>,
}

fn parse_semver(raw: &str) -> Option<Semver> {
    let s = raw.trim();
    let s = s.strip_prefix('v').unwrap_or(s);
    let (core_pre, _build) = match s.split_once('+') {
        Some((left, b)) => {
            if b.is_empty()
                || b.split('.').any(|seg| {
                    seg.is_empty()
                        || !seg
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'-')
                })
            {
                return None;
            }
            (left, Some(b))
        }
        None => (s, None),
    };
    let (core, pre_str) = match core_pre.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (core_pre, None),
    };
    let mut nums = core.split('.');
    let parse_num = |seg: &str| -> Option<u64> {
        if seg.is_empty()
            || (seg.len() > 1 && seg.starts_with('0'))
            || !seg.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        seg.parse().ok()
    };
    let major = parse_num(nums.next()?)?;
    let minor = parse_num(nums.next()?)?;
    let patch = parse_num(nums.next()?)?;
    if nums.next().is_some() {
        return None;
    }
    let mut pre = Vec::new();
    if let Some(p) = pre_str {
        if p.is_empty() {
            return None;
        }
        for seg in p.split('.') {
            if seg.is_empty()
                || !seg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                return None;
            }
            let numeric = seg.bytes().all(|b| b.is_ascii_digit());
            if numeric && seg.len() > 1 && seg.starts_with('0') {
                return None;
            }
            pre.push(seg.to_string());
        }
    }
    Some(Semver {
        major,
        minor,
        patch,
        pre,
    })
}

fn cmp_semver(a: &Semver, b: &Semver) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.major, a.minor, a.patch).cmp(&(b.major, b.minor, b.patch)) {
        Ordering::Equal => {}
        ord => return ord,
    }
    match (a.pre.is_empty(), b.pre.is_empty()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            for (sa, sb) in a.pre.iter().zip(b.pre.iter()) {
                if sa == sb {
                    continue;
                }
                let na = sa.bytes().all(|c| c.is_ascii_digit());
                let nb = sb.bytes().all(|c| c.is_ascii_digit());
                return match (na, nb) {
                    (true, true) => sa.len().cmp(&sb.len()).then_with(|| sa.cmp(sb)),
                    (true, false) => Ordering::Less,
                    (false, true) => Ordering::Greater,
                    (false, false) => sa.cmp(sb),
                };
            }
            a.pre.len().cmp(&b.pre.len())
        }
    }
}

/// Checks whether `installed` satisfies a SemVer `min_spec` gate.
pub fn engine_at_least(installed: &str, min_spec: &str) -> bool {
    let spec = min_spec.trim();
    if spec.is_empty() {
        return true;
    }
    let floor = if let Some(rest) = spec.strip_prefix(">=") {
        if rest.starts_with(char::is_whitespace) {
            return false;
        }
        rest
    } else if spec.starts_with(['<', '>', '=', '^', '~']) {
        return false;
    } else {
        spec
    };
    let (Some(have), Some(need)) = (parse_semver(installed), parse_semver(floor)) else {
        return false;
    };
    cmp_semver(&have, &need).is_ge()
}
