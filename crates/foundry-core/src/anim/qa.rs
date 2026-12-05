//! Pure-Rust motion QA metrics for baked animation clips,
//! matching `foundry/anim/qa.py`.
//!
//! Evaluates sampled bone/foot trajectories without requiring Blender:
//! - Loop-seam continuity (position in metres, rotation in degrees) for looping clips.
//! - Stance foot-slide distance (horizontal XY drift while foot is grounded), with
//!   in-place cycle median stance velocity subtraction (PC-20).
//! - Floor penetration depth below `z = 0`.
//! - Single-frame rotation pop detection (flags jumps > 60 deg), sorted by `(-deg, frame, bone)` (PC-24).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::spec::AnimError;

pub const LOOP_POS_WARN_M: f64 = 0.025;
pub const LOOP_ROT_WARN_DEG: f64 = 8.0;
pub const FOOT_SLIDE_WARN_M: f64 = 0.045;
pub const FLOOR_PEN_WARN_M: f64 = 0.015;
pub const POP_STEP_WARN_DEG: f64 = 60.0;

#[inline]
fn round_n(c: f64, decimals: usize) -> f64 {
    if !c.is_finite() {
        return c;
    }
    let s = format!("{c:.decimals$}");
    let v: f64 = s.parse().unwrap_or(0.0);
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn quat_angle_deg(q1: [f64; 4], q2: [f64; 4]) -> f64 {
    let dot = (q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3])
        .abs()
        .clamp(0.0, 1.0);
    (2.0 * dot.acos()).to_degrees()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClipQaSamples {
    #[serde(default)]
    pub pelvis_pos: Vec<[f64; 3]>,
    #[serde(default)]
    pub foot_l_pos: Vec<[f64; 3]>,
    #[serde(default)]
    pub foot_r_pos: Vec<[f64; 3]>,
    #[serde(default)]
    pub hand_r_pos: Vec<[f64; 3]>,
    #[serde(default)]
    pub min_z: Vec<f64>,
    #[serde(default)]
    pub bone_quats: BTreeMap<String, Vec<[f64; 4]>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopDetail {
    pub frame: usize,
    pub bone: String,
    pub deg: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipQaReport {
    pub loop_seam_pos_m: Option<f64>,
    pub loop_seam_rot_deg: Option<f64>,
    pub foot_slide_m: f64,
    pub floor_penetration_m: f64,
    pub max_rot_step_deg: f64,
    pub pop_frames: Vec<usize>,
    pub pop_details: Vec<PopDetail>,
    pub qa_warnings: Vec<String>,
}

/// Compute automated motion QA metrics and actionable warnings from sampled trajectories.
pub fn evaluate_clip_qa(
    samples: &ClipQaSamples,
    loop_clip: bool,
    in_place_cycle: bool,
) -> ClipQaReport {
    let mut loop_pos: Option<f64> = None;
    let mut loop_rot: Option<f64> = None;

    if loop_clip {
        let mut max_pos: Option<f64> = None;
        for seq in [
            &samples.pelvis_pos,
            &samples.foot_l_pos,
            &samples.foot_r_pos,
            &samples.hand_r_pos,
        ] {
            if seq.len() >= 2 {
                let d = dist3(seq[0], seq[seq.len() - 1]);
                max_pos = Some(max_pos.map_or(d, |m| m.max(d)));
            }
        }
        loop_pos = Some(round_n(max_pos.unwrap_or(0.0), 4));

        let mut max_rot: Option<f64> = None;
        for qs in samples.bone_quats.values() {
            if qs.len() >= 2 {
                let d = quat_angle_deg(qs[0], qs[qs.len() - 1]);
                max_rot = Some(max_rot.map_or(d, |m| m.max(d)));
            }
        }
        loop_rot = Some(round_n(max_rot.unwrap_or(0.0), 2));
    }

    // Foot slide: max XY movement between consecutive frames when foot is near its lowest contact plane.
    // For in-place treadmill cycles, grounded feet intentionally glide backward at constant stride velocity,
    // so measure deviation from median stance velocity instead of raw world-space speed (PC-20).
    let mut max_slide = 0.0_f64;
    for fseq in [&samples.foot_l_pos, &samples.foot_r_pos] {
        if fseq.len() < 2 {
            continue;
        }
        let low_z = fseq.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let ground_thresh = 0.03_f64.max(low_z + 0.025);
        let mut steps: Vec<(f64, f64)> = Vec::new();
        for i in 1..fseq.len() {
            if fseq[i - 1][2] <= ground_thresh && fseq[i][2] <= ground_thresh {
                steps.push((fseq[i][0] - fseq[i - 1][0], fseq[i][1] - fseq[i - 1][1]));
            }
        }
        if steps.is_empty() {
            continue;
        }
        if in_place_cycle && steps.len() >= 3 {
            let mut xs: Vec<f64> = steps.iter().map(|s| s.0).collect();
            let mut ys: Vec<f64> = steps.iter().map(|s| s.1).collect();
            xs.sort_by(f64::total_cmp);
            ys.sort_by(f64::total_cmp);
            let mx = xs[xs.len() / 2];
            let my = ys[ys.len() / 2];
            for (dx, dy) in steps {
                let slide = (dx - mx).hypot(dy - my);
                if slide > max_slide {
                    max_slide = slide;
                }
            }
        } else {
            for (dx, dy) in steps {
                let slide = dx.hypot(dy);
                if slide > max_slide {
                    max_slide = slide;
                }
            }
        }
    }
    let foot_slide = round_n(max_slide, 4);

    // Floor penetration: deepest point below z = 0
    let floor_pen = if samples.min_z.is_empty() {
        0.0
    } else {
        let min_val = samples.min_z.iter().copied().fold(f64::INFINITY, f64::min);
        round_n(0.0_f64.max(-min_val), 4)
    };

    // Single-frame rotation pop detection (with per-bone attribution)
    let mut max_step = 0.0_f64;
    let mut pop_set: BTreeSet<usize> = BTreeSet::new();
    let mut pop_details: Vec<PopDetail> = Vec::new();
    for (bname, qs) in &samples.bone_quats {
        for i in 1..qs.len() {
            let step = quat_angle_deg(qs[i - 1], qs[i]);
            if step > max_step {
                max_step = step;
            }
            if step > POP_STEP_WARN_DEG {
                pop_set.insert(i);
                pop_details.push(PopDetail {
                    frame: i,
                    bone: bname.clone(),
                    deg: round_n(step, 1),
                });
            }
        }
    }
    let max_step = round_n(max_step, 2);
    let pop_frames: Vec<usize> = pop_set.into_iter().collect();
    pop_details.sort_by(|a, b| {
        b.deg
            .total_cmp(&a.deg)
            .then_with(|| a.frame.cmp(&b.frame))
            .then_with(|| a.bone.cmp(&b.bone))
    });
    pop_details.truncate(10);

    let mut warnings = Vec::new();
    if let Some(lp) = loop_pos
        && lp > LOOP_POS_WARN_M
    {
        warnings.push(format!(
            "loop seam pos {lp:.3}m (> {LOOP_POS_WARN_M}m): match frame 0 and last keyframe"
        ));
    }
    if let Some(lr) = loop_rot
        && lr > LOOP_ROT_WARN_DEG
    {
        warnings.push(format!(
            "loop seam rot {lr:.1}deg (> {LOOP_ROT_WARN_DEG}deg): match frame 0 and last pose"
        ));
    }
    if foot_slide > FOOT_SLIDE_WARN_M {
        warnings.push(format!(
            "foot slide {foot_slide:.3}m (> {FOOT_SLIDE_WARN_M}m): tighten stance_duty or foot planting"
        ));
    }
    if floor_pen > FLOOR_PEN_WARN_M {
        warnings.push(format!(
            "floor penetration {floor_pen:.3}m (> {FLOOR_PEN_WARN_M}m): reduce drop or lift foot z"
        ));
    }
    if !pop_frames.is_empty() {
        let top = &pop_details[0];
        let head = &pop_frames[..pop_frames.len().min(5)];
        warnings.push(format!(
            "rotation pop {:.1}deg ({} @ f{}) at f{:?}: add intermediate keyframe or override elbow_pole",
            top.deg, top.bone, top.frame, head
        ));
    }

    ClipQaReport {
        loop_seam_pos_m: loop_pos,
        loop_seam_rot_deg: loop_rot,
        foot_slide_m: foot_slide,
        floor_penetration_m: floor_pen,
        max_rot_step_deg: max_step,
        pop_frames,
        pop_details,
        qa_warnings: warnings,
    }
}

/// Deserialize `qa_samples` JSON and run [`evaluate_clip_qa`].
pub fn evaluate_clip_qa_value(
    samples: &Value,
    loop_clip: bool,
    in_place_cycle: bool,
) -> Result<ClipQaReport, AnimError> {
    let parsed: ClipQaSamples = serde_json::from_value(samples.clone())
        .map_err(|e| AnimError::msg(format!("invalid qa_samples: {e}")))?;
    Ok(evaluate_clip_qa(&parsed, loop_clip, in_place_cycle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn quat_z(deg: f64) -> [f64; 4] {
        let r = deg.to_radians() * 0.5;
        [r.cos(), 0.0, 0.0, r.sin()]
    }

    #[test]
    fn clean_looping_clip_passes_with_zero_warnings() {
        let samples = ClipQaSamples {
            pelvis_pos: vec![
                [0.0, 0.0, 0.95],
                [0.0, 0.0, 0.93],
                [0.0, 0.0, 0.95],
                [0.0, 0.0, 0.93],
                [0.0, 0.0, 0.95],
            ],
            foot_l_pos: vec![
                [0.1, 0.0, 0.01],
                [0.1, 0.0, 0.01],
                [0.1, 0.05, 0.12],
                [0.1, 0.02, 0.06],
                [0.1, 0.0, 0.01],
            ],
            foot_r_pos: vec![
                [-0.1, 0.0, 0.01],
                [-0.1, 0.05, 0.12],
                [-0.1, 0.0, 0.01],
                [-0.1, 0.0, 0.01],
                [-0.1, 0.0, 0.01],
            ],
            hand_r_pos: vec![
                [-0.2, -0.3, 1.1],
                [-0.2, -0.32, 1.12],
                [-0.2, -0.3, 1.1],
                [-0.2, -0.28, 1.08],
                [-0.2, -0.3, 1.1],
            ],
            min_z: vec![0.01, 0.01, 0.01, 0.01, 0.01],
            bone_quats: BTreeMap::from([(
                "spine_01".to_string(),
                vec![
                    quat_z(0.0),
                    quat_z(10.0),
                    quat_z(0.0),
                    quat_z(-10.0),
                    quat_z(0.0),
                ],
            )]),
        };
        let res = evaluate_clip_qa(&samples, true, false);
        assert_eq!(res.loop_seam_pos_m, Some(0.0));
        assert_eq!(res.loop_seam_rot_deg, Some(0.0));
        assert_eq!(res.foot_slide_m, 0.0);
        assert_eq!(res.floor_penetration_m, 0.0);
        assert!((res.max_rot_step_deg - 10.0).abs() < 0.2);
        assert!(res.pop_frames.is_empty());
        assert!(res.qa_warnings.is_empty());
    }

    #[test]
    fn detects_loop_seam_foot_slide_penetration_and_rotation_pop() {
        let samples = ClipQaSamples {
            pelvis_pos: vec![[0.0, 0.0, 0.95], [0.0, 0.0, 0.90], [0.0, 0.12, 0.95]],
            foot_l_pos: vec![[0.1, 0.0, 0.005], [0.1, 0.08, 0.005], [0.1, 0.08, 0.005]],
            foot_r_pos: vec![[-0.1, 0.0, 0.005], [-0.1, 0.0, -0.03], [-0.1, 0.0, 0.005]],
            hand_r_pos: vec![[0.0, 0.0, 1.1], [0.0, 0.0, 1.1], [0.0, 0.0, 1.1]],
            min_z: vec![0.005, -0.03, 0.005],
            bone_quats: BTreeMap::from([(
                "upper_arm_r".to_string(),
                vec![quat_z(0.0), quat_z(95.0), quat_z(30.0)],
            )]),
        };
        let res = evaluate_clip_qa(&samples, true, false);
        assert!(res.loop_seam_pos_m.unwrap() >= 0.11);
        assert!((res.loop_seam_rot_deg.unwrap() - 30.0).abs() < 0.2);
        assert!(res.foot_slide_m >= 0.079);
        assert!((res.floor_penetration_m - 0.03).abs() < 1e-4);
        assert!((res.max_rot_step_deg - 95.0).abs() < 0.2);
        assert!(res.pop_frames.contains(&1));
        assert_eq!(res.pop_details[0].bone, "upper_arm_r");
        assert_eq!(res.pop_details[0].frame, 1);
        assert!(res.qa_warnings.iter().any(|w| w.contains("upper_arm_r")));
        assert!(res.qa_warnings.len() >= 4);
    }

    #[test]
    fn in_place_cycle_subtracts_median_stance_velocity_and_sorts_pop_details() {
        // Steady 0.06m/frame treadmill glide on grounded foot -> raw slide > 0.045,
        // but median-subtracted slide is 0.0 (PC-20).
        let samples = ClipQaSamples {
            foot_l_pos: vec![
                [0.1, 0.18, 0.01],
                [0.1, 0.12, 0.01],
                [0.1, 0.06, 0.01],
                [0.1, 0.00, 0.01],
            ],
            bone_quats: BTreeMap::from([
                (
                    "lower_arm_r".into(),
                    vec![quat_z(0.0), quat_z(70.0), quat_z(150.0)],
                ),
                (
                    "hand_r".into(),
                    vec![quat_z(0.0), quat_z(80.0), quat_z(150.0)],
                ),
                (
                    "upper_arm_r".into(),
                    vec![quat_z(0.0), quat_z(70.0), quat_z(150.0)],
                ),
            ]),
            ..Default::default()
        };
        let raw_qa = evaluate_clip_qa(&samples, false, false);
        assert!((raw_qa.foot_slide_m - 0.06).abs() < 1e-4);

        let cycle_qa = evaluate_clip_qa(&samples, false, true);
        assert!(cycle_qa.foot_slide_m < 1e-6);

        // PC-24 sort order: (-deg, frame, bone)
        assert_eq!(cycle_qa.pop_details[0].frame, 1);
        assert_eq!(cycle_qa.pop_details[0].bone, "hand_r");
        assert!((cycle_qa.pop_details[0].deg - 80.0).abs() < 0.2);

        // Next highest is 80.0 at frame 2 on lower_arm_r and upper_arm_r (same 80 deg, frame 2)
        assert_eq!(cycle_qa.pop_details[1].frame, 2);
        assert_eq!(cycle_qa.pop_details[1].bone, "lower_arm_r");
        assert_eq!(cycle_qa.pop_details[2].frame, 2);
        assert_eq!(cycle_qa.pop_details[2].bone, "upper_arm_r");

        // JSON entrypoint check
        let val = json!({
            "min_z": [0.0, -0.02],
            "bone_quats": {}
        });
        let jqa = evaluate_clip_qa_value(&val, false, false).unwrap();
        assert!((jqa.floor_penetration_m - 0.02).abs() < 1e-4);
    }
}
