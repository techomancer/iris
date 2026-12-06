//! Calendar arithmetic for the emulated real-time clocks.
//!
//! Every RTC device model needs the same few things: the date a Unix time
//! falls on, how far the guest's clock starts from the host's
//! ([`RtcOffset`], the configuration's `[rtc_offset]` section), and the UTC
//! format the configuration and the monitor print. None of it touches the
//! bus, a device or a thread, so it lives here rather than in
//! `iris::config`, which re-exports all of it: `cargo test -p iris-time`
//! then takes a second instead of building the emulator.
//!
//! Dates are proleptic Gregorian, times are Unix seconds UTC, and the
//! arithmetic is all i64. There is no host time zone anywhere: the chips
//! keep UTC, and what the guest makes of it is IRIX's business.

use serde::{Deserialize, Serialize};

/// Earliest time the DS1386 can hold: 1970-01-01 00:00:00 UTC. The emulated
/// chip counts centiseconds since the Unix epoch, so it cannot go below this.
pub const RTC_MIN_UNIX: i64 = 0;
/// Latest time the DS1386 can hold: 2039-12-31 23:59:59 UTC. The year register
/// is two BCD digits read as 1940 + n, and years before 1970 are unusable
/// (see `RTC_MIN_UNIX`), so 2039 is the last year that round-trips.
pub const RTC_MAX_UNIX: i64 = 2_208_988_799;

fn is_zero_i64(v: &i64) -> bool { *v == 0 }

/// `[rtc_offset]` section — where the guest's real-time clock starts,
/// relative to the host's current time. Every field is a signed amount, so
/// `years = -18` alone sets the clock back 18 years to the day.
///
/// Applied once, when the RTC is seeded from the host clock at startup; the
/// clock then runs forward normally. Once the guest sets the clock it is
/// kept beside the NVRAM file and seeds later runs instead (see
/// `dev::battery_clock`), so this is where a clock the guest has not set
/// starts. Snapshots keep the time they were saved with, and IRIX setting
/// the time itself still works as usual.
///
/// Years and months are calendar steps (applied first, day clamped to the
/// target month, so Mar 31 − 1 month is Feb 28/29). Days, hours, minutes and
/// seconds are then added as a plain duration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
pub struct RtcOffset {
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub years: i64,
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub months: i64,
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub days: i64,
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub hours: i64,
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub minutes: i64,
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub seconds: i64,
}

impl RtcOffset {
    pub fn is_zero(&self) -> bool { *self == Self::default() }

    /// Shift a host Unix time (seconds, UTC) by this offset. Not clamped to
    /// what the RTC can hold; see [`RtcOffset::apply_clamped`].
    pub fn apply(&self, unix_secs: i64) -> i64 {
        let months = self.years.saturating_mul(12).saturating_add(self.months);
        step_months(unix_secs, months)
            .saturating_add(self.days.saturating_mul(86_400))
            .saturating_add(self.hours.saturating_mul(3_600))
            .saturating_add(self.minutes.saturating_mul(60))
            .saturating_add(self.seconds)
    }

    /// The offset that moves `from` to `to`: whole calendar months first,
    /// then the rest as a plain duration. A date a whole number of years
    /// back to the day therefore comes out as `years` alone, as someone
    /// writing the section by hand would put it, and
    /// `RtcOffset::between(a, b).apply(a) == b`.
    pub fn between(from: i64, to: i64) -> Self {
        let (y1, m1, _) = civil_from_days(from.div_euclid(86_400));
        let (y2, m2, _) = civil_from_days(to.div_euclid(86_400));
        let mut months = (y2 * 12 + (m2 - 1)) - (y1 * 12 + (m1 - 1));
        // The day of the month and the time of day can carry the calendar
        // step past `to`; walk it back until what is left points the same
        // way as the whole span, so the parts never disagree in sign.
        let forward = to > from;
        for _ in 0..2 {
            let rest = to - step_months(from, months);
            if months == 0 || rest == 0 || (rest > 0) == forward {
                break;
            }
            months -= months.signum();
        }
        let rest = to - step_months(from, months);
        let (days, r) = (rest / 86_400, rest % 86_400);
        Self { years: months / 12, months: months % 12, days, hours: r / 3_600, minutes: r % 3_600 / 60, seconds: r % 60 }
    }

    /// [`RtcOffset::apply`], clamped to what the DS1386 can represent. The
    /// bool is true when clamping changed the result.
    pub fn apply_clamped(&self, unix_secs: i64) -> (i64, bool) {
        let t = self.apply(unix_secs);
        let c = t.clamp(RTC_MIN_UNIX, RTC_MAX_UNIX);
        (c, c != t)
    }

    /// Compact form for logs, e.g. `-3y -4mo -2d -13h -4m -27s`; `+0` if zero.
    pub fn describe(&self) -> String {
        let parts: Vec<String> = [
            (self.years, "y"), (self.months, "mo"), (self.days, "d"),
            (self.hours, "h"), (self.minutes, "m"), (self.seconds, "s"),
        ]
        .iter()
        .filter(|(v, _)| *v != 0)
        .map(|(v, unit)| format!("{:+}{}", v, unit))
        .collect();
        if parts.is_empty() { "+0".to_string() } else { parts.join(" ") }
    }
}

/// A Unix time (seconds, UTC) moved `months` whole calendar months: the
/// day is clamped to the target month, so Mar 31 - 1 month is Feb 28 or 29.
/// The year is clamped to what the day arithmetic cannot overflow on;
/// anything that far out is clamped to the RTC's own range anyway.
pub fn step_months(unix_secs: i64, months: i64) -> i64 {
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let total = (y * 12 + (m - 1)).saturating_add(months).clamp(0, 10_000 * 12);
    let (y, m) = (total / 12, total % 12 + 1);
    let d = d.min(days_in_month(y, m));
    days_from_civil(y, m, d) * 86_400 + secs_of_day
}

/// `YYYY-MM-DD HH:MM:SS` for a Unix time in seconds (UTC).
pub fn format_unix_utc(unix_secs: i64) -> String {
    let (y, m, d) = civil_from_days(unix_secs.div_euclid(86_400));
    let s = unix_secs.rem_euclid(86_400);
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", y, m, d, s / 3600, s / 60 % 60, s % 60)
}

/// A Unix time (seconds, UTC) from `YYYY-MM-DD HH:MM:SS`, as
/// [`format_unix_utc`] writes it. The seconds, and the whole time, may be
/// left off. `None` when it is not a date, or not a real one.
pub fn parse_unix_utc(text: &str) -> Option<i64> {
    let text = text.trim();
    let (date, time) = text.split_once(['T', ' ']).unwrap_or((text, "0:0:0"));
    let mut d = date.split('-');
    let (y, mo, da) = (d.next()?, d.next()?, d.next()?);
    if d.next().is_some() {
        return None;
    }
    let mut t = time.trim_end_matches('Z').split(':');
    let (h, mi) = (t.next()?, t.next().unwrap_or("0"));
    let se = t.next().unwrap_or("0");
    if t.next().is_some() {
        return None;
    }
    let num = |s: &str| s.trim().parse::<i64>().ok();
    let (y, mo, da) = (num(y)?, num(mo)?, num(da)?);
    let (h, mi, se) = (num(h)?, num(mi)?, num(se)?);
    if !(1..=12).contains(&mo) || da < 1 || da > days_in_month(y, mo) {
        return None;
    }
    if !(0..24).contains(&h) || !(0..60).contains(&mi) || !(0..60).contains(&se) {
        return None;
    }
    Some(days_from_civil(y, mo, da) * 86_400 + h * 3_600 + mi * 60 + se)
}

pub fn is_leap_year(y: i64) -> bool { (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 }

pub fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        2 if is_leap_year(y) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

// Proleptic Gregorian date <-> days since 1970-01-01 (Howard Hinnant's
// `days_from_civil` / `civil_from_days`).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { yoe + era * 400 + 1 } else { yoe + era * 400 }, m, d)
}
#[cfg(test)]
mod rtc_offset_tests {
    use super::*;

    /// Unix time for a UTC date, via the same helper the offset uses.
    fn t(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64) -> i64 {
        days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + s
    }

    #[test]
    fn civil_round_trip_and_known_epochs() {
        assert_eq!(t(1970, 1, 1, 0, 0, 0), 0);
        assert_eq!(t(2000, 3, 1, 0, 0, 0), 951_868_800);
        assert_eq!(t(2039, 12, 31, 23, 59, 59), RTC_MAX_UNIX);
        for days in [-1_000_000i64, -1, 0, 59, 60, 11_016, 25_567, 1_000_000] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
    }

    #[test]
    fn zero_offset_is_identity() {
        let now = t(2026, 9, 19, 14, 22, 5);
        assert_eq!(RtcOffset::default().apply(now), now);
        assert!(RtcOffset::default().is_zero());
    }

    #[test]
    fn years_back_keeps_date_and_time() {
        let off = RtcOffset { years: -18, ..Default::default() };
        assert_eq!(off.apply(t(2026, 9, 19, 14, 22, 5)), t(2008, 9, 19, 14, 22, 5));
    }

    #[test]
    fn mixed_offset() {
        let off = RtcOffset { years: -3, months: -4, days: -2, hours: -13, minutes: -4, seconds: -27 };
        // 2026-09-19 14:22:05 → 2023-05-19 14:22:05 → minus 2d 13:04:27
        assert_eq!(off.apply(t(2026, 9, 19, 14, 22, 5)), t(2023, 5, 17, 1, 17, 38));
        assert_eq!(off.describe(), "-3y -4mo -2d -13h -4m -27s");
    }

    #[test]
    fn between_round_trips_and_prefers_whole_months() {
        let now = t(2026, 9, 19, 14, 22, 5);
        // Whole years and months come out as years and months alone.
        assert_eq!(RtcOffset::between(now, t(2008, 9, 19, 14, 22, 5)), RtcOffset { years: -18, ..Default::default() });
        assert_eq!(RtcOffset::between(now, t(2026, 7, 19, 14, 22, 5)), RtcOffset { months: -2, ..Default::default() });
        assert_eq!(RtcOffset::between(now, now), RtcOffset::default());
        // Whatever the span, applying it to the host time lands on the target.
        for to in [
            t(1970, 1, 1, 0, 0, 0),
            t(1993, 12, 31, 23, 59, 59),
            t(1999, 2, 28, 7, 0, 0),
            t(2024, 2, 29, 23, 59, 59),
            t(2026, 9, 19, 14, 22, 4),
            t(2026, 9, 20, 0, 0, 0),
            t(2039, 12, 31, 23, 59, 59),
        ] {
            let off = RtcOffset::between(now, to);
            assert_eq!(off.apply(now), to, "{} -> {}", format_unix_utc(now), format_unix_utc(to));
            // The parts never disagree in sign: the whole span is one way.
            let parts = [off.years, off.months, off.days, off.hours, off.minutes, off.seconds];
            let forward = to >= now;
            assert!(parts.iter().all(|p| (*p >= 0) == forward || *p == 0), "{parts:?} for {}", off.describe());
        }
        // Every pair in the RTC's range round-trips, whichever way it goes.
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % (RTC_MAX_UNIX as u64 + 1)) as i64
        };
        for _ in 0..20_000 {
            let (a, b) = (next(), next());
            let off = RtcOffset::between(a, b);
            assert_eq!(off.apply(a), b, "{} -> {} gave {}", format_unix_utc(a), format_unix_utc(b), off.describe());
            let parts = [off.years, off.months, off.days, off.hours, off.minutes, off.seconds];
            assert!(parts.iter().all(|p| (*p >= 0) == (b >= a) || *p == 0), "{parts:?} for {} -> {}", format_unix_utc(a), format_unix_utc(b));
        }
        // A month step that would carry past the target is walked back: the
        // 31st to the 1st of the next month is days, not a whole month.
        let from = t(2026, 1, 31, 12, 0, 0);
        let to = t(2026, 3, 1, 12, 0, 0);
        let off = RtcOffset::between(from, to);
        assert_eq!(off.apply(from), to);
        assert_eq!((off.years, off.months), (0, 1));
    }

    #[test]
    fn parse_unix_utc_reads_what_format_writes() {
        for secs in [0, 951_868_800, 1_000_000_000, RTC_MAX_UNIX] {
            assert_eq!(parse_unix_utc(&format_unix_utc(secs)), Some(secs), "{secs}");
        }
        assert_eq!(parse_unix_utc("2001-05-17T09:30:00Z"), Some(t(2001, 5, 17, 9, 30, 0)));
        assert_eq!(parse_unix_utc("2001-05-17 09:30"), Some(t(2001, 5, 17, 9, 30, 0)));
        assert_eq!(parse_unix_utc("  2001-05-17  "), Some(t(2001, 5, 17, 0, 0, 0)));
        for bad in ["", "2001-05", "2001-13-01", "2001-02-29", "2001-05-17 24:00:00", "2001-05-17 09:60", "soon", "2001-05-17-1"] {
            assert_eq!(parse_unix_utc(bad), None, "{bad}");
        }
        assert_eq!(parse_unix_utc("2000-02-29"), Some(t(2000, 2, 29, 0, 0, 0)));
    }

    #[test]
    fn month_step_clamps_day() {
        let back1 = RtcOffset { months: -1, ..Default::default() };
        assert_eq!(back1.apply(t(2024, 3, 31, 12, 0, 0)), t(2024, 2, 29, 12, 0, 0));
        assert_eq!(back1.apply(t(2023, 3, 31, 12, 0, 0)), t(2023, 2, 28, 12, 0, 0));
        let fwd1y = RtcOffset { years: 1, ..Default::default() };
        assert_eq!(fwd1y.apply(t(2024, 2, 29, 0, 0, 0)), t(2025, 2, 28, 0, 0, 0));
        // Months roll the year in both directions.
        let m = RtcOffset { months: 5, ..Default::default() };
        assert_eq!(m.apply(t(2026, 9, 19, 0, 0, 0)), t(2027, 2, 19, 0, 0, 0));
        let m = RtcOffset { months: -10, ..Default::default() };
        assert_eq!(m.apply(t(2026, 9, 19, 0, 0, 0)), t(2025, 11, 19, 0, 0, 0));
    }

    #[test]
    fn positive_small_units_carry() {
        let off = RtcOffset { hours: 30, minutes: 90, seconds: 3_700, ..Default::default() };
        assert_eq!(off.apply(t(2026, 12, 31, 20, 0, 0)), t(2027, 1, 2, 4, 31, 40));
    }

    #[test]
    fn clamped_to_rtc_range() {
        let now = t(2026, 9, 19, 0, 0, 0);
        let (v, c) = RtcOffset { years: 20, ..Default::default() }.apply_clamped(now);
        assert_eq!((v, c), (RTC_MAX_UNIX, true));
        let (v, c) = RtcOffset { years: -60, ..Default::default() }.apply_clamped(now);
        assert_eq!((v, c), (RTC_MIN_UNIX, true));
        // Absurd values saturate instead of overflowing.
        let (v, c) = RtcOffset { years: i64::MAX, seconds: i64::MIN, ..Default::default() }.apply_clamped(now);
        assert!(c && (RTC_MIN_UNIX..=RTC_MAX_UNIX).contains(&v));
        let (_, c) = RtcOffset { years: -18, ..Default::default() }.apply_clamped(now);
        assert!(!c);
    }

    #[test]
    fn serde_omits_the_units_left_at_zero() {
        let off = RtcOffset { years: -18, hours: 2, ..Default::default() };
        let text = toml::to_string(&off).expect("an offset serializes");
        assert_eq!(text, "years = -18\nhours = 2\n");
        assert_eq!(toml::from_str::<RtcOffset>(&text).expect("and reads back"), off);
        assert_eq!(toml::to_string(&RtcOffset::default()).expect("zero serializes"), "");
        // A misspelled unit is an error, not a silent zero.
        assert!(toml::from_str::<RtcOffset>("year = 1\n").is_err());
    }
}
