//! The one pattern grammar for selecting named points by glob: used by the
//! device log, the perfetto categories and the trace sinks.

/// True if `s` matches `p`, where `*` in `p` stands for any run of characters.
pub fn glob(p: &str, s: &str) -> bool {
    match p.split_once('*') {
        None => p == s,
        Some((head, rest)) => s.strip_prefix(head)
            .is_some_and(|s| (0..=s.len()).any(|i| s.is_char_boundary(i) && glob(rest, &s[i..]))),
    }
}

/// The bits of `names` a glob matches.
pub fn matching(p: &str, names: &[(&str, u32)]) -> u32 {
    names.iter().filter(|(n, _)| glob(p, n)).fold(0, |b, (_, x)| b | x)
}

/// The one pattern grammar for names with a bit each: comma-separated globs, `all` for the set
/// `all`, a leading `-` to remove. A term matching nothing is an error.
pub fn select(pattern: &str, names: &[(&str, u32)], all: u32) -> Result<u32, String> {
    let mut mask = 0;
    for term in pattern.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let (neg, body) = term.strip_prefix('-').map_or((false, term), |t| (true, t));
        let bits = if body == "all" { all } else { matching(body, names) };
        if bits == 0 {
            return Err(format!("'{term}' matches nothing (have: all, {})", names.iter().map(|n| n.0).collect::<Vec<_>>().join(", ")));
        }
        if neg { mask &= !bits } else { mask |= bits }
    }
    Ok(mask)
}
