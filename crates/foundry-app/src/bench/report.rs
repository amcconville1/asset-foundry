//! Roll up benchmark run rows into medians per `(agent, arm)`, baseline ratios, markdown
//! reports, and `ledger.jsonl` history, matching `foundry/bench/report.py`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::BenchError;
use super::judge::JudgedResult;
use super::measure::LimitCheck;
use super::runner::Timing;
use super::usage::UsageReport;

pub const METRICS: &[(&str, &str, usize)] = &[
    ("cost_usd", "cost $", 2),
    ("tokens_total", "tokens", 0),
    ("tokens_output", "output tok", 0),
    ("minutes", "minutes", 1),
    ("turns", "turns", 0),
    ("tool_errors", "tool errors", 0),
    ("looks", "looks", 0),
    ("quality", "quality /10", 2),
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRow {
    pub id: String,
    pub case: String,
    pub arm: String,
    pub agent: String,
    pub repeat: usize,
    pub usage: UsageReport,
    pub timing: Option<Timing>,
    #[serde(default)]
    pub friction: String,
    pub delivered: bool,
    #[serde(default)]
    pub limits: Vec<LimitCheck>,
    #[serde(default)]
    pub stats: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
    pub limits_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judged: Option<JudgedResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlatRow {
    pub id: String,
    pub case: String,
    pub arm: String,
    pub agent: String,
    pub repeat: usize,
    pub delivered: bool,
    pub limits_ok: bool,
    pub clean: bool,
    pub cost_usd: Option<f64>,
    pub tokens_total: Option<f64>,
    pub tokens_output: Option<f64>,
    pub minutes: Option<f64>,
    pub turns: Option<f64>,
    pub tool_errors: Option<f64>,
    pub looks: Option<f64>,
    pub quality: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmAggregate {
    pub agent: String,
    pub arm: String,
    pub runs: usize,
    pub delivered: usize,
    pub limits_ok: usize,
    pub contaminated: usize,
    pub cost_usd: Option<f64>,
    pub tokens_total: Option<f64>,
    pub tokens_output: Option<f64>,
    pub minutes: Option<f64>,
    pub turns: Option<f64>,
    pub tool_errors: Option<f64>,
    pub looks: Option<f64>,
    pub quality: Option<f64>,
}

impl ArmAggregate {
    fn metric(&self, key: &str) -> Option<f64> {
        match key {
            "cost_usd" => self.cost_usd,
            "tokens_total" => self.tokens_total,
            "tokens_output" => self.tokens_output,
            "minutes" => self.minutes,
            "turns" => self.turns,
            "tool_errors" => self.tool_errors,
            "looks" => self.looks,
            "quality" => self.quality,
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersusEntry {
    pub agent: String,
    pub arm: String,
    pub baseline: String,
    pub cost_usd_ratio: Option<f64>,
    pub tokens_total_ratio: Option<f64>,
    pub tokens_output_ratio: Option<f64>,
    pub minutes_ratio: Option<f64>,
    pub turns_ratio: Option<f64>,
    pub quality_diff: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub suite: String,
    pub date: String,
    pub foundry_rev: String,
    pub runs: usize,
    pub groups: Vec<ArmAggregate>,
    pub versus: Vec<VersusEntry>,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Convert one `RunRow` into flat metric numbers (`None` where unknown).
pub fn flat(row: &RunRow) -> FlatRow {
    let seconds = row
        .usage
        .seconds
        .filter(|&s| s != 0.0)
        .or_else(|| row.timing.as_ref().map(|t| t.seconds).filter(|&s| s != 0.0));
    let tok = &row.usage.tokens;
    FlatRow {
        id: row.id.clone(),
        case: row.case.clone(),
        arm: row.arm.clone(),
        agent: row.agent.clone(),
        repeat: row.repeat,
        delivered: row.delivered,
        limits_ok: row.limits_ok,
        clean: row.usage.forbidden.is_empty(),
        cost_usd: row.usage.cost_usd,
        tokens_total: (tok.total > 0).then_some(tok.total as f64),
        tokens_output: (tok.output > 0).then_some(tok.output as f64),
        minutes: seconds.map(|s| round1(s / 60.0)),
        turns: row.usage.turns.map(|t| t as f64),
        tool_errors: Some(row.usage.tool_errors as f64),
        looks: Some(row.usage.looks as f64),
        quality: row.judged.as_ref().and_then(|j| j.quality),
    }
}

fn median(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let mut vals: Vec<f64> = values.flatten().collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n % 2 == 1 {
        Some(vals[n / 2])
    } else {
        Some((vals[n / 2 - 1] + vals[n / 2]) / 2.0)
    }
}

/// Medians per `(agent, arm)` over runs that delivered and stayed inside their arm's rules.
pub fn aggregate(rows: &[RunRow]) -> Vec<ArmAggregate> {
    let mut groups: BTreeMap<(String, String), Vec<FlatRow>> = BTreeMap::new();
    for r in rows.iter().map(flat) {
        groups
            .entry((r.agent.clone(), r.arm.clone()))
            .or_default()
            .push(r);
    }

    let mut out = Vec::with_capacity(groups.len());
    for ((agent, arm), rs) in groups {
        let good: Vec<&FlatRow> = rs.iter().filter(|r| r.delivered && r.clean).collect();
        out.push(ArmAggregate {
            agent,
            arm,
            runs: rs.len(),
            delivered: rs.iter().filter(|r| r.delivered).count(),
            limits_ok: rs.iter().filter(|r| r.limits_ok).count(),
            contaminated: rs.iter().filter(|r| !r.clean).count(),
            cost_usd: median(good.iter().map(|r| r.cost_usd)),
            tokens_total: median(good.iter().map(|r| r.tokens_total)),
            tokens_output: median(good.iter().map(|r| r.tokens_output)),
            minutes: median(good.iter().map(|r| r.minutes)),
            turns: median(good.iter().map(|r| r.turns)),
            tool_errors: median(good.iter().map(|r| r.tool_errors)),
            looks: median(good.iter().map(|r| r.looks)),
            quality: median(good.iter().map(|r| r.quality)),
        });
    }
    out
}

/// Compare each non-baseline arm against `baseline` per agent (ratios for costs, diff for quality).
pub fn versus(aggs: &[ArmAggregate], baseline: Option<&str>) -> Vec<VersusEntry> {
    let Some(base_arm) = baseline else {
        return Vec::new();
    };
    let mut by: BTreeMap<(&str, &str), &ArmAggregate> = BTreeMap::new();
    for a in aggs {
        by.insert((a.agent.as_str(), a.arm.as_str()), a);
    }

    let ratio = |a_val: Option<f64>, b_val: Option<f64>| -> Option<f64> {
        match (a_val, b_val) {
            (Some(x), Some(y)) if x != 0.0 && y != 0.0 => Some(round2(x / y)),
            _ => None,
        }
    };

    let mut out = Vec::new();
    for ((agent, arm), a) in &by {
        if *arm == base_arm {
            continue;
        }
        let Some(base) = by.get(&(*agent, base_arm)) else {
            continue;
        };
        let quality_diff = match (a.quality, base.quality) {
            (Some(x), Some(y)) => Some(round2(x - y)),
            _ => None,
        };
        out.push(VersusEntry {
            agent: (*agent).to_string(),
            arm: (*arm).to_string(),
            baseline: base_arm.to_string(),
            cost_usd_ratio: ratio(a.cost_usd, base.cost_usd),
            tokens_total_ratio: ratio(a.tokens_total, base.tokens_total),
            tokens_output_ratio: ratio(a.tokens_output, base.tokens_output),
            minutes_ratio: ratio(a.minutes, base.minutes),
            turns_ratio: ratio(a.turns, base.turns),
            quality_diff,
        });
    }
    out
}

fn format_commas_fixed(val: f64, digits: usize) -> String {
    let s = format!("{val:.digits$}");
    let (neg, unsigned) = match s.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", s.as_str()),
    };
    let (int_part, frac_part) = match unsigned.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (unsigned, None),
    };
    let mut grouped = String::with_capacity(int_part.len() + int_part.len() / 3);
    for (idx, ch) in int_part.chars().enumerate() {
        if idx > 0 && (int_part.len() - idx).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(ch);
    }
    match frac_part {
        Some(f) => format!("{neg}{grouped}.{f}"),
        None => format!("{neg}{grouped}"),
    }
}

fn cell(value: Option<f64>, digits: usize) -> String {
    match value {
        None => "-".to_string(),
        Some(v) => format_commas_fixed(v, digits),
    }
}

/// Format the markdown summary, versus table, and per-run breakdown.
pub fn markdown(suite_name: &str, rows: &[RunRow], baseline: Option<&str>) -> String {
    let aggs = aggregate(rows);
    let mut lines = vec![
        format!("# Bench report: {suite_name}"),
        String::new(),
        "Medians over runs that delivered a model and kept to their arm's rules.".to_string(),
        String::new(),
        format!(
            "| agent | arm | runs | delivered | limits ok | {} |",
            METRICS
                .iter()
                .map(|(_, label, _)| *label)
                .collect::<Vec<_>>()
                .join(" | ")
        ),
        format!("|---|---|---|---|---|{}", "---|".repeat(METRICS.len())),
    ];

    for a in &aggs {
        let cells: Vec<String> = METRICS
            .iter()
            .map(|(key, _, digits)| cell(a.metric(key), *digits))
            .collect();
        lines.push(format!(
            "| {} | {} | {} | {} | {} | {} |",
            a.agent,
            a.arm,
            a.runs,
            a.delivered,
            a.limits_ok,
            cells.join(" | ")
        ));
    }

    let vs = versus(&aggs, baseline);
    if !vs.is_empty() {
        let base_label = baseline.unwrap_or("baseline");
        lines.push(String::new());
        lines.push(format!(
            "## Against `{base_label}` (1.00 = the same; below 1 is cheaper or faster)"
        ));
        lines.push(String::new());
        lines.push(
            "| agent | arm | cost | tokens | output tok | minutes | turns | quality diff |"
                .to_string(),
        );
        lines.push("|---|---|---|---|---|---|---|---|".to_string());
        for d in &vs {
            let qdiff = match d.quality_diff {
                None => "-".to_string(),
                Some(v) => format!("{v:+.2}"),
            };
            lines.push(format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} |",
                d.agent,
                d.arm,
                cell(d.cost_usd_ratio, 2),
                cell(d.tokens_total_ratio, 2),
                cell(d.tokens_output_ratio, 2),
                cell(d.minutes_ratio, 2),
                cell(d.turns_ratio, 2),
                qdiff
            ));
        }
    }

    lines.push(String::new());
    lines.push("## Runs".to_string());
    lines.push(String::new());
    lines.push(
        "| run | delivered | limits ok | cost $ | tokens | minutes | turns | tool errors | quality |"
            .to_string(),
    );
    lines.push("|---|---|---|---|---|---|---|---|---|".to_string());
    for r in rows.iter().map(flat) {
        let contam = if r.clean { "" } else { " (contaminated)" };
        let deliv = if r.delivered { "yes" } else { "no" };
        let lim = if r.limits_ok { "yes" } else { "no" };
        lines.push(format!(
            "| {}{} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.id,
            contam,
            deliv,
            lim,
            cell(r.cost_usd, 2),
            cell(r.tokens_total, 0),
            cell(r.minutes, 1),
            cell(r.turns, 0),
            cell(r.tool_errors, 0),
            cell(r.quality, 2),
        ));
    }

    let n = aggs.iter().map(|a| a.delivered).min().unwrap_or(0);
    if n < 3 {
        lines.push(String::new());
        lines.push(format!(
            "**Small sample:** the thinnest group has {n} delivered run(s). Treat differences as a hint, not a result; three or more cases with repeats are needed to trust a ratio."
        ));
    }

    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// Current git short SHA under `root`, suffixed with `+dirty` if uncommitted changes exist.
pub fn foundry_rev(root: &Path) -> String {
    let rev = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(root)
        .output()
        .ok()
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(false);
    let head = if rev.is_empty() { "unknown" } else { &rev };
    if dirty {
        format!("{head}+dirty")
    } else {
        head.to_string()
    }
}

fn local_date() -> String {
    let dt = time::OffsetDateTime::now_local().unwrap_or_else(|_| time::OffsetDateTime::now_utc());
    format!(
        "{:04}-{:02}-{:02}",
        dt.year(),
        u8::from(dt.month()),
        dt.day()
    )
}

/// Append one JSONL summary entry to `path`.
pub fn append_ledger(
    path: &Path,
    suite_name: &str,
    rows: &[RunRow],
    baseline: Option<&str>,
    rev: &str,
) -> Result<LedgerEntry, BenchError> {
    let aggs = aggregate(rows);
    let vs = versus(&aggs, baseline);
    let entry = LedgerEntry {
        suite: suite_name.to_string(),
        date: local_date(),
        foundry_rev: rev.to_string(),
        runs: rows.len(),
        groups: aggs,
        versus: vs,
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| BenchError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let line = serde_json::to_string(&entry).map_err(|source| BenchError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|source| BenchError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    writeln!(file, "{line}").map_err(|source| BenchError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::usage::TokenUsage;

    fn make_row(
        rid: &str,
        arm: &str,
        cost: f64,
        tokens: u64,
        seconds: f64,
        quality: Option<f64>,
        forbidden: &[&str],
    ) -> RunRow {
        let delivered = quality.is_some();
        RunRow {
            id: rid.to_string(),
            case: "sword".to_string(),
            arm: arm.to_string(),
            agent: "small".to_string(),
            repeat: 1,
            delivered,
            limits_ok: delivered,
            limits: Vec::new(),
            stats: None,
            error: None,
            friction: String::new(),
            timing: None,
            judged: quality.map(|q| JudgedResult {
                criteria: BTreeMap::new(),
                passes: 1,
                quality: Some(q),
                notes: Vec::new(),
            }),
            usage: UsageReport {
                finished: delivered,
                cost_usd: Some(cost),
                seconds: Some(seconds),
                api_seconds: None,
                turns: Some(10),
                tokens: TokenUsage {
                    input: 0,
                    cache_write: 0,
                    cache_read: 0,
                    output: tokens / 10,
                    total: tokens,
                },
                tool_calls: BTreeMap::new(),
                tool_errors: 1,
                looks: 3,
                forbidden: forbidden.iter().map(|s| (*s).to_string()).collect(),
            },
        }
    }

    #[test]
    fn medians_versus_markdown_and_ledger() {
        let tmp = std::env::temp_dir().join(format!("foundry_bench_report_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let rows = vec![
            make_row("f1", "foundry", 2.0, 1000, 600.0, Some(7.0), &[]),
            make_row("f2", "foundry", 4.0, 3000, 1200.0, Some(8.0), &[]),
            make_row("f3", "foundry", 9.0, 9000, 99.0, None, &[]),
            make_row("b1", "baseline", 6.0, 4000, 1800.0, Some(6.5), &[]),
            make_row("b2", "baseline", 1.0, 100, 60.0, Some(9.9), &["foundry"]),
        ];

        let aggs: BTreeMap<(String, String), ArmAggregate> = aggregate(&rows)
            .into_iter()
            .map(|a| ((a.agent.clone(), a.arm.clone()), a))
            .collect();
        let f = &aggs[&("small".into(), "foundry".into())];
        let b = &aggs[&("small".into(), "baseline".into())];
        assert_eq!(f.runs, 3);
        assert_eq!(f.delivered, 2);
        assert_eq!(f.cost_usd, Some(3.0));
        assert_eq!(f.tokens_total, Some(2000.0));
        assert_eq!(f.minutes, Some(15.0));
        assert_eq!(f.quality, Some(7.5));
        assert_eq!(b.contaminated, 1);
        assert_eq!(b.cost_usd, Some(6.0));
        assert_eq!(b.quality, Some(6.5));

        let vs = versus(&aggregate(&rows), Some("baseline"));
        assert_eq!(
            vs,
            vec![VersusEntry {
                agent: "small".into(),
                arm: "foundry".into(),
                baseline: "baseline".into(),
                cost_usd_ratio: Some(0.5),
                tokens_total_ratio: Some(0.5),
                tokens_output_ratio: Some(0.5),
                minutes_ratio: Some(0.5),
                turns_ratio: Some(1.0),
                quality_diff: Some(1.0),
            }]
        );

        let text = markdown("demo", &rows, Some("baseline"));
        assert!(text.contains("| small | foundry | 3 | 2 |"));
        assert!(text.contains("b2 (contaminated)"));
        assert!(text.contains("Small sample"));
        assert!(text.contains("2,000"));

        let ledger = tmp.join("ledger.jsonl");
        let entry = append_ledger(&ledger, "demo", &rows, Some("baseline"), "abc1234").unwrap();
        append_ledger(&ledger, "demo", &rows, Some("baseline"), "def5678").unwrap();
        let lines: Vec<String> = fs::read_to_string(&ledger)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(lines.len(), 2);
        let parsed: Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(parsed["foundry_rev"], "abc1234");
        assert_eq!(entry.versus[0].cost_usd_ratio, Some(0.5));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn foundry_rev_reports_clean_and_dirty_git_repos() {
        let tmp = std::env::temp_dir().join(format!("foundry_bench_rev_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let git = |args: &[&str]| {
            Command::new("git")
                .args(args)
                .current_dir(&tmp)
                .output()
                .unwrap()
        };
        if !git(&["init"]).status.success() {
            return;
        }
        git(&["config", "user.email", "ci@example.com"]);
        git(&["config", "user.name", "CI"]);
        fs::write(tmp.join("a.txt"), "one\n").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-m", "init"]);

        let clean = foundry_rev(&tmp);
        assert!(!clean.is_empty() && !clean.ends_with("+dirty") && clean != "unknown");

        fs::write(tmp.join("a.txt"), "two\n").unwrap();
        let dirty = foundry_rev(&tmp);
        assert!(dirty.ends_with("+dirty"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
