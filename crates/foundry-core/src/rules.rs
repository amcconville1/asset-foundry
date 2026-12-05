//! Pure geometry and style-contract rules evaluated over `MeshStats`, matching `foundry/rules.py`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::geom::format_py_float;
use crate::stats::{MeshStats, round_half_even_4};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FamilyRules {
    pub tri_budget: Option<usize>,
    pub sockets: Vec<String>,
    pub size_min: Option<f64>,
    pub size_max: Option<f64>,
    pub allow_open: bool,
    pub grounded: bool,
    pub ground_tol: f64,
    pub aspect_min: Option<f64>,
    pub aspect_max: Option<f64>,
    pub region_max_share: BTreeMap<String, f64>,
}

pub type RuleConfig = FamilyRules;

impl Default for FamilyRules {
    fn default() -> Self {
        Self {
            tri_budget: None,
            sockets: Vec::new(),
            size_min: None,
            size_max: None,
            allow_open: false,
            grounded: false,
            ground_tol: 0.02,
            aspect_min: None,
            aspect_max: None,
            region_max_share: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleResult {
    pub rule: String,
    pub ok: bool,
    pub value: Value,
    pub limit: Value,
    pub fix: String,
}

impl RuleResult {
    fn new(
        rule: impl Into<String>,
        ok: bool,
        value: Value,
        limit: Value,
        fix: impl Into<String>,
    ) -> Self {
        Self {
            rule: rule.into(),
            ok,
            value,
            limit,
            fix: fix.into(),
        }
    }
}

/// Evaluate all family geometry and style-contract rules against `stats`.
pub fn check(stats: &MeshStats, family: &FamilyRules) -> Vec<RuleResult> {
    let mut out = vec![
        tri_budget(stats, family),
        RuleResult::new(
            "closed",
            family.allow_open || stats.open_edges == 0,
            json!(stats.open_edges),
            json!(0),
            "a part has a hole: a section with fewer than 3 points, or a custom part that doesn't close",
        ),
        RuleResult::new(
            "manifold",
            stats.nonmanifold_edges == 0,
            json!(stats.nonmanifold_edges),
            json!(0),
            "an edge is shared by more than two faces: two stations in one sweep at the same place",
        ),
        RuleResult::new(
            "no_loose_verts",
            stats.loose_verts == 0,
            json!(stats.loose_verts),
            json!(0),
            "a custom part leaves unused vertices; drop them",
        ),
        RuleResult::new(
            "no_degenerate",
            stats.degenerate_tris == 0,
            json!(stats.degenerate_tris),
            json!(0),
            degenerate_fix(stats),
        ),
        RuleResult::new(
            "normals_out",
            stats.inside_out_parts.is_empty(),
            json!(stats.inside_out_parts),
            json!([]),
            "these parts are inside out: a negative size, or a mirrored custom part",
        ),
        sockets(stats, family),
    ];

    out.extend(size_rules(stats, family));
    out.extend(style_geometry(stats, family));
    out
}

fn degenerate_fix(stats: &MeshStats) -> String {
    if stats.degenerate_parts.is_empty() {
        "zero-area faces: two outline or profile points at the same t/height, or a 0 size"
            .to_string()
    } else {
        let items: Vec<String> = stats
            .degenerate_parts
            .iter()
            .map(|(k, v)| format!("{k} ({v} tris)"))
            .collect();
        format!(
            "zero-area faces in {}: two outline or profile points at the same t/height, or a 0 size",
            items.join(", ")
        )
    }
}

fn tri_budget(stats: &MeshStats, family: &FamilyRules) -> RuleResult {
    let ok = family.tri_budget.is_none_or(|b| stats.tris <= b);
    let mut top: Vec<(&String, &usize)> = stats.part_tris.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    top.truncate(5);
    let heavy = if top.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = top.into_iter().map(|(k, v)| format!("{k}={v}")).collect();
        format!(" — heaviest: {}", items.join(", "))
    };
    RuleResult::new(
        "tri_budget",
        ok,
        json!(stats.tris),
        json!(family.tri_budget),
        format!(
            "fewer outline/profile points, fewer sides on round parts, or lower 'segments'{heavy}"
        ),
    )
}

fn sockets(stats: &MeshStats, family: &FamilyRules) -> RuleResult {
    let have: BTreeSet<&str> = stats.sockets.iter().map(String::as_str).collect();
    let mut need: Vec<&str> = family
        .sockets
        .iter()
        .map(String::as_str)
        .filter(|s| !have.contains(s))
        .collect();
    need.sort();
    need.dedup();
    let fix = if need.is_empty() {
        String::new()
    } else {
        let quoted: Vec<String> = need.iter().map(|s| format!("'{s}'")).collect();
        format!("add to the recipe's 'sockets': [{}]", quoted.join(", "))
    };
    RuleResult::new(
        "sockets",
        need.is_empty(),
        json!(stats.sockets),
        json!(family.sockets),
        fix,
    )
}

fn size_rules(stats: &MeshStats, family: &FamilyRules) -> Vec<RuleResult> {
    let mut out = Vec::new();
    let biggest = stats.size.into_iter().fold(0.0_f64, f64::max);
    if let Some(lo) = family.size_min {
        out.push(RuleResult::new(
            "size_min",
            biggest >= lo,
            json!(biggest),
            json!(lo),
            "the asset's longest side is too small for its family",
        ));
    }
    if let Some(hi) = family.size_max {
        out.push(RuleResult::new(
            "size_max",
            biggest <= hi,
            json!(biggest),
            json!(hi),
            "the asset's longest side is too big for its family",
        ));
    }
    out
}

fn style_geometry(stats: &MeshStats, family: &FamilyRules) -> Vec<RuleResult> {
    let mut out = Vec::new();
    if family.grounded {
        let tol = family.ground_tol;
        let zmin = stats.bounds_min[2];
        let tol_str = format_py_float(tol);
        out.push(RuleResult::new(
            "grounded",
            zmin.abs() <= tol,
            json!(round_half_even_4(zmin)),
            json!(format!("[-{tol_str}, +{tol_str}]")),
            "mesh bottom is not grounded at z = 0: adjust part offsets or origin so bounds_min[2] is 0",
        ));
    }

    if family.aspect_min.is_some() || family.aspect_max.is_some() {
        let [sx, sy, sz] = stats.size;
        let base = sx.max(sy);
        let ratio = if base > 1e-9 {
            round_half_even_4(sz / base)
        } else {
            f64::INFINITY
        };
        if let Some(amin) = family.aspect_min {
            out.push(RuleResult::new(
                "aspect_min",
                ratio >= amin,
                json!(ratio),
                json!(amin),
                "silhouette is too squat/wide for this family: increase height or narrow footprint",
            ));
        }
        if let Some(amax) = family.aspect_max {
            out.push(RuleResult::new(
                "aspect_max",
                ratio <= amax,
                json!(ratio),
                json!(amax),
                "silhouette is too tall/thin for this family: widen base or lower height",
            ));
        }
    }

    if !family.region_max_share.is_empty() {
        let mut over = BTreeMap::new();
        let mut observed = BTreeMap::new();
        for (reg, &cap) in &family.region_max_share {
            let share = stats.region_area_share.get(reg).copied().unwrap_or(0.0);
            observed.insert(reg.clone(), share);
            if share > cap {
                over.insert(reg.clone(), share);
            }
        }
        let ok = over.is_empty();
        let value = if ok { json!(observed) } else { json!(over) };
        let fix = if ok {
            String::new()
        } else {
            let details: Vec<String> = over
                .iter()
                .map(|(r, v)| {
                    let cap = family.region_max_share[r];
                    format!("{r} is {:.0}% (limit {:.0}%)", v * 100.0, cap * 100.0)
                })
                .collect();
            format!("region(s) exceed max surface share: {}", details.join(", "))
        };
        out.push(RuleResult::new(
            "region_balance",
            ok,
            value,
            json!(family.region_max_share),
            fix,
        ));
    }

    out
}

pub fn passed(results: &[RuleResult]) -> bool {
    results.iter().all(|r| r.ok)
}

/// Serialize rule results, omitting `"fix"` when `ok == true`.
pub fn as_json(results: &[RuleResult]) -> Value {
    let items: Vec<Value> = results
        .iter()
        .map(|r| {
            let mut obj = Map::new();
            obj.insert("rule".to_string(), json!(r.rule));
            obj.insert("ok".to_string(), json!(r.ok));
            obj.insert("value".to_string(), r.value.clone());
            obj.insert("limit".to_string(), r.limit.clone());
            if !r.ok {
                obj.insert("fix".to_string(), json!(r.fix));
            }
            Value::Object(obj)
        })
        .collect();
    Value::Array(items)
}
