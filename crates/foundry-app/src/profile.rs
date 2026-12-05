//! Project profile loader (`profile.toml`), matching `foundry/profile.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use foundry_core::rules::FamilyRules;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MATERIAL_KINDS: &[&str] = &["metal", "stone", "wood", "leather", "cloth"];
pub const SKIN_MODES: &[&str] = &["none", "transfer", "bone"];
pub const APPROVAL_MODES: &[&str] = &["human", "eval"];
pub const FRONT_AXES: &[&str] = &["+y", "-y"];
pub const RENDER_ENGINES: &[&str] = &["workbench", "eevee", "cycles"];
pub const TINT_SPACES: &[&str] = &["linear", "srgb"];

#[derive(Debug, Error)]
pub enum ProfileError {
    #[error("failed to read profile {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{label}: {message}")]
    Parse { label: String, message: String },
    #[error("{0}")]
    Validation(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewConfig {
    pub distance: f64,
    pub fov: f64,
    pub screen_h: u32,
}

pub fn default_views() -> BTreeMap<String, ViewConfig> {
    let mut map = BTreeMap::new();
    map.insert(
        "near".to_string(),
        ViewConfig {
            distance: 3.0,
            fov: 60.0,
            screen_h: 1080,
        },
    );
    map
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StyleConfig {
    pub bible: Vec<PathBuf>,
    pub rules: Vec<String>,
    pub contract: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rough_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rough_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coat_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_cutoff: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub double_sided: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv_scale: Option<[f64; 2]>,
}

impl MaterialSpec {
    fn merge_from(&mut self, over: &MaterialSpec) {
        if over.kind.is_some() {
            self.kind.clone_from(&over.kind);
        }
        if over.base.is_some() {
            self.base = over.base;
        }
        if over.edge.is_some() {
            self.edge = over.edge;
        }
        if over.tint.is_some() {
            self.tint = over.tint;
        }
        if over.metallic.is_some() {
            self.metallic = over.metallic;
        }
        if over.roughness.is_some() {
            self.roughness = over.roughness;
        }
        if over.rough_min.is_some() {
            self.rough_min = over.rough_min;
        }
        if over.rough_max.is_some() {
            self.rough_max = over.rough_max;
        }
        if over.coat_weight.is_some() {
            self.coat_weight = over.coat_weight;
        }
        if over.alpha.is_some() {
            self.alpha = over.alpha;
        }
        if over.alpha_mode.is_some() {
            self.alpha_mode.clone_from(&over.alpha_mode);
        }
        if over.alpha_cutoff.is_some() {
            self.alpha_cutoff = over.alpha_cutoff;
        }
        if over.double_sided.is_some() {
            self.double_sided = over.double_sided;
        }
        if over.emission.is_some() {
            self.emission = over.emission;
        }
        if over.emission_strength.is_some() {
            self.emission_strength = over.emission_strength;
        }
        if over.bump_scale.is_some() {
            self.bump_scale = over.bump_scale;
        }
        if over.bump_strength.is_some() {
            self.bump_strength = over.bump_strength;
        }
        if over.texture.is_some() {
            self.texture.clone_from(&over.texture);
        }
        if over.normal_map.is_some() {
            self.normal_map.clone_from(&over.normal_map);
        }
        if over.roughness_map.is_some() {
            self.roughness_map.clone_from(&over.roughness_map);
        }
        if over.uv_scale.is_some() {
            self.uv_scale = over.uv_scale;
        }
    }

    fn convert_srgb_colors(&mut self) {
        if let Some(c) = self.base {
            self.base = Some(srgb_to_linear(c));
        }
        if let Some(c) = self.edge {
            self.edge = Some(srgb_to_linear(c));
        }
        if let Some(c) = self.emission {
            self.emission = Some(srgb_to_linear(c));
        }
        if let Some(c) = self.tint {
            self.tint = Some(srgb_to_linear(c));
        }
    }
}

/// Convert an sRGB `[r, g, b]` triplet in `[0, 1]` to linear RGB.
pub fn srgb_to_linear(rgb: [f64; 3]) -> [f64; 3] {
    rgb.map(|raw| {
        let c = raw.max(0.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

pub fn default_tints() -> BTreeMap<String, [f64; 3]> {
    [
        ("metal", [0.72, 0.74, 0.78]),
        ("trim", [0.62, 0.52, 0.36]),
        ("wrap", [0.32, 0.26, 0.22]),
        ("base", [0.6, 0.6, 0.6]),
        ("stone", [0.55, 0.55, 0.52]),
        ("wood", [0.5, 0.38, 0.26]),
        ("cloth", [0.45, 0.42, 0.5]),
        ("skin", [0.7, 0.58, 0.5]),
        ("glow", [0.85, 0.85, 0.6]),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

pub fn default_materials() -> BTreeMap<String, MaterialSpec> {
    let mat = |kind: &str,
               base: [f64; 3],
               edge: [f64; 3],
               metallic: f64,
               rmin: f64,
               rmax: f64,
               bscale: f64,
               bstr: f64| MaterialSpec {
        kind: Some(kind.to_string()),
        base: Some(base),
        edge: Some(edge),
        metallic: Some(metallic),
        rough_min: Some(rmin),
        rough_max: Some(rmax),
        bump_scale: Some(bscale),
        bump_strength: Some(bstr),
        ..Default::default()
    };

    [
        (
            "metal",
            mat(
                "metal",
                [0.34, 0.36, 0.40],
                [0.82, 0.85, 0.90],
                0.92,
                0.16,
                0.40,
                28.0,
                0.20,
            ),
        ),
        (
            "trim",
            mat(
                "metal",
                [0.58, 0.43, 0.17],
                [0.90, 0.74, 0.36],
                0.90,
                0.20,
                0.44,
                26.0,
                0.18,
            ),
        ),
        (
            "wrap",
            mat(
                "leather",
                [0.14, 0.085, 0.05],
                [0.24, 0.15, 0.09],
                0.0,
                0.65,
                0.85,
                34.0,
                0.34,
            ),
        ),
        (
            "stone",
            mat(
                "stone",
                [0.22, 0.21, 0.19],
                [0.40, 0.38, 0.34],
                0.0,
                0.58,
                0.92,
                14.0,
                0.65,
            ),
        ),
        (
            "wood",
            mat(
                "wood",
                [0.14, 0.09, 0.05],
                [0.25, 0.17, 0.10],
                0.0,
                0.62,
                0.90,
                8.0,
                0.45,
            ),
        ),
        (
            "cloth",
            mat(
                "cloth",
                [0.24, 0.06, 0.07],
                [0.38, 0.11, 0.11],
                0.0,
                0.82,
                0.95,
                32.0,
                0.30,
            ),
        ),
        (
            "base",
            mat(
                "stone",
                [0.32, 0.32, 0.32],
                [0.48, 0.48, 0.48],
                0.0,
                0.55,
                0.85,
                12.0,
                0.35,
            ),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

/// Resolved family configuration combining all 36 `DEFAULT_FAMILY` fields with overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Family {
    pub tri_budget: Option<usize>,
    pub sockets: Vec<String>,
    pub size_min: Option<f64>,
    pub size_max: Option<f64>,
    pub allow_open: bool,
    pub extent: Option<f64>,
    pub round_first: usize,
    pub round_next: usize,
    pub reference_offset: [f64; 3],
    pub region_tints: BTreeMap<String, [f64; 3]>,
    pub region_materials: BTreeMap<String, MaterialSpec>,
    pub smooth: bool,
    pub smooth_angle: Option<f64>,
    pub bevel: f64,
    pub bake: bool,
    pub bake_size: u32,
    pub bake_samples: u32,
    pub tint_space: String,
    pub front: String,
    pub render_size: u32,
    pub render_engine: String,
    pub sheet_cell: u32,
    pub show_rig_body: bool,
    pub rig: Option<String>,
    pub skin_mode: String,
    pub skin_bone: Option<String>,
    pub guidance: String,
    pub export_dir: Option<String>,
    pub approval: String,
    pub anchor: Option<String>,
    pub grounded: bool,
    pub ground_tol: f64,
    pub aspect_min: Option<f64>,
    pub aspect_max: Option<f64>,
    pub region_max_share: BTreeMap<String, f64>,
    pub min_silhouette_px: Option<u32>,
    #[serde(rename = "_user_region_materials")]
    pub user_region_materials: Vec<String>,
}

impl Default for Family {
    fn default() -> Self {
        Self {
            tri_budget: None,
            sockets: Vec::new(),
            size_min: None,
            size_max: None,
            allow_open: false,
            extent: None,
            round_first: 8,
            round_next: 4,
            reference_offset: [0.8, 0.0, 0.0],
            region_tints: default_tints(),
            region_materials: default_materials(),
            smooth: false,
            smooth_angle: None,
            bevel: 0.0,
            bake: false,
            bake_size: 1024,
            bake_samples: 24,
            tint_space: "linear".to_string(),
            front: "+y".to_string(),
            render_size: 512,
            render_engine: "workbench".to_string(),
            sheet_cell: 300,
            show_rig_body: true,
            rig: None,
            skin_mode: "none".to_string(),
            skin_bone: None,
            guidance: String::new(),
            export_dir: None,
            approval: "human".to_string(),
            anchor: None,
            grounded: false,
            ground_tol: 0.02,
            aspect_min: None,
            aspect_max: None,
            region_max_share: BTreeMap::new(),
            min_silhouette_px: None,
            user_region_materials: Vec::new(),
        }
    }
}

impl Family {
    /// Convert geometry and style-contract constraints to `foundry_core::rules::FamilyRules`.
    pub fn to_rules(&self) -> FamilyRules {
        FamilyRules {
            tri_budget: self.tri_budget,
            sockets: self.sockets.clone(),
            size_min: self.size_min,
            size_max: self.size_max,
            allow_open: self.allow_open,
            grounded: self.grounded,
            ground_tol: self.ground_tol,
            aspect_min: self.aspect_min,
            aspect_max: self.aspect_max,
            region_max_share: self.region_max_share.clone(),
        }
    }

    /// Regions explicitly configured as `double_sided` or `alpha_mode` in `{MASK, BLEND}`.
    pub fn open_regions(&self) -> BTreeSet<String> {
        self.region_materials
            .iter()
            .filter(|(_, cfg)| {
                cfg.double_sided == Some(true)
                    || cfg.alpha_mode.as_deref().is_some_and(|m| {
                        matches!(m.to_ascii_uppercase().as_str(), "MASK" | "BLEND")
                    })
            })
            .map(|(reg, _)| reg.clone())
            .collect()
    }
}

/// Raw `[family.*]` TOML table with all 36 optional fields and strict unknown-key rejection.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyConfig {
    pub tri_budget: Option<usize>,
    pub sockets: Option<Vec<String>>,
    pub size_min: Option<f64>,
    pub size_max: Option<f64>,
    pub allow_open: Option<bool>,
    pub extent: Option<f64>,
    pub round_first: Option<usize>,
    pub round_next: Option<usize>,
    pub reference_offset: Option<[f64; 3]>,
    pub region_tints: Option<BTreeMap<String, [f64; 3]>>,
    pub region_materials: Option<BTreeMap<String, MaterialSpec>>,
    pub smooth: Option<bool>,
    pub smooth_angle: Option<f64>,
    pub bevel: Option<f64>,
    pub bake: Option<bool>,
    pub bake_size: Option<u32>,
    pub bake_samples: Option<u32>,
    pub tint_space: Option<String>,
    pub front: Option<String>,
    pub render_size: Option<u32>,
    pub render_engine: Option<String>,
    pub sheet_cell: Option<u32>,
    pub show_rig_body: Option<bool>,
    pub rig: Option<String>,
    pub skin_mode: Option<String>,
    pub skin_bone: Option<String>,
    pub guidance: Option<String>,
    pub export_dir: Option<String>,
    pub approval: Option<String>,
    pub anchor: Option<String>,
    pub grounded: Option<bool>,
    pub ground_tol: Option<f64>,
    pub aspect_min: Option<f64>,
    pub aspect_max: Option<f64>,
    pub region_max_share: Option<BTreeMap<String, f64>>,
    pub min_silhouette_px: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub root: PathBuf,
    pub blender: Option<String>,
    pub catalog: PathBuf,
    pub parallel: usize,
    pub plugins: Vec<String>,
    pub parts: Vec<String>,
    pub parts_path: Option<PathBuf>,
    pub reference: Option<PathBuf>,
    pub views: BTreeMap<String, ViewConfig>,
    pub families: BTreeMap<String, FamilyConfig>,
    pub hooks: BTreeMap<String, String>,
    pub style: StyleConfig,
    pub path: Option<PathBuf>,
}

impl Profile {
    pub fn default_in(cwd: &Path) -> Self {
        let root = normalize_path(cwd);
        Self {
            catalog: root.join("out").join("catalog"),
            root,
            blender: None,
            parallel: 4,
            plugins: Vec::new(),
            parts: Vec::new(),
            parts_path: None,
            reference: None,
            views: default_views(),
            families: BTreeMap::new(),
            hooks: BTreeMap::new(),
            style: StyleConfig::default(),
            path: None,
        }
    }

    pub fn load(path: Option<&Path>) -> Result<Self, ProfileError> {
        let Some(p) = path else {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            return Ok(Self::default_in(&cwd));
        };
        let resolved = absolutize_path(p);
        let raw = std::fs::read_to_string(&resolved).map_err(|source| ProfileError::Io {
            path: resolved.clone(),
            source,
        })?;
        let base_dir = resolved.parent().unwrap_or_else(|| Path::new("."));
        let label = resolved
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("profile.toml");
        Self::from_toml_str(&raw, base_dir, Some(resolved.clone()), label)
    }

    pub fn from_toml_str(
        raw: &str,
        profile_dir: &Path,
        profile_path: Option<PathBuf>,
        label: &str,
    ) -> Result<Self, ProfileError> {
        let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
        let data: RawProfile = toml::from_str(text).map_err(|e| ProfileError::Parse {
            label: label.to_string(),
            message: e.to_string(),
        })?;

        let top = data.foundry.unwrap_or_default();
        let profile_dir_abs = absolutize_path(profile_dir);
        let base = resolve_against(&profile_dir_abs, top.root.as_deref().unwrap_or("."));

        let mut families = data.family.unwrap_or_default();
        for (fam_name, fam_cfg) in &mut families {
            validate_family_cfg(&format!("[family.{fam_name}]"), fam_cfg)?;
            if let Some(rig_raw) = fam_cfg.rig.as_ref() {
                fam_cfg.rig = Some(
                    resolve_against(&base, rig_raw)
                        .to_string_lossy()
                        .into_owned(),
                );
            }
            if let Some(rms) = fam_cfg.region_materials.as_mut() {
                for spec in rms.values_mut() {
                    if let Some(t) = spec.texture.as_ref() {
                        spec.texture =
                            Some(resolve_against(&base, t).to_string_lossy().into_owned());
                    }
                    if let Some(t) = spec.normal_map.as_ref() {
                        spec.normal_map =
                            Some(resolve_against(&base, t).to_string_lossy().into_owned());
                    }
                    if let Some(t) = spec.roughness_map.as_ref() {
                        spec.roughness_map =
                            Some(resolve_against(&base, t).to_string_lossy().into_owned());
                    }
                }
            }
        }

        let style_raw = data.style.unwrap_or_default();
        let bible = style_raw
            .bible
            .unwrap_or_default()
            .into_iter()
            .map(|p| resolve_against(&base, &p))
            .collect();
        let contract = match style_raw.contract {
            Some(c) => {
                if c.trim().is_empty() {
                    return Err(ProfileError::Validation(
                        "[style].contract: expected a non-empty path string".to_string(),
                    ));
                }
                Some(resolve_against(&base, &c))
            }
            None => None,
        };
        let style = StyleConfig {
            bible,
            rules: style_raw.rules.unwrap_or_default(),
            contract,
        };

        let parallel = top.parallel.unwrap_or(4);
        if parallel == 0 {
            return Err(ProfileError::Validation(
                "[foundry].parallel: expected integer >= 1".to_string(),
            ));
        }

        let catalog = resolve_against(&base, top.catalog.as_deref().unwrap_or("out/catalog"));
        let reference = top.reference.as_deref().map(|r| resolve_against(&base, r));
        let parts_path = top.parts_path.as_deref().map(|p| resolve_against(&base, p));

        Ok(Self {
            root: base,
            blender: top.blender,
            catalog,
            parallel,
            plugins: top.plugins.unwrap_or_default(),
            parts: top.parts.unwrap_or_default(),
            parts_path,
            reference,
            views: data.views.unwrap_or_else(default_views),
            families,
            hooks: data.hooks.unwrap_or_default(),
            style,
            path: profile_path,
        })
    }

    /// Resolve a named family, applying `DEFAULT_FAMILY`, `DEFAULT_TINTS`, `DEFAULT_MATERIALS`,
    /// `srgb_to_linear` conversion when `tint_space == "srgb"`, and `_user_region_materials`.
    pub fn family(&self, name: &str) -> Family {
        let mut fam = Family::default();
        let Some(raw) = self.families.get(name) else {
            return fam;
        };

        if let Some(v) = raw.tri_budget {
            fam.tri_budget = Some(v);
        }
        if let Some(v) = &raw.sockets {
            fam.sockets = v.clone();
        }
        if let Some(v) = raw.size_min {
            fam.size_min = Some(v);
        }
        if let Some(v) = raw.size_max {
            fam.size_max = Some(v);
        }
        if let Some(v) = raw.allow_open {
            fam.allow_open = v;
        }
        if let Some(v) = raw.extent {
            fam.extent = Some(v);
        }
        if let Some(v) = raw.round_first {
            fam.round_first = v;
        }
        if let Some(v) = raw.round_next {
            fam.round_next = v;
        }
        if let Some(v) = raw.reference_offset {
            fam.reference_offset = v;
        }
        if let Some(v) = raw.smooth {
            fam.smooth = v;
        }
        if let Some(v) = raw.smooth_angle {
            fam.smooth_angle = Some(v);
        }
        if let Some(v) = raw.bevel {
            fam.bevel = v;
        }
        if let Some(v) = raw.bake {
            fam.bake = v;
        }
        if let Some(v) = raw.bake_size {
            fam.bake_size = v;
        }
        if let Some(v) = raw.bake_samples {
            fam.bake_samples = v;
        }
        if let Some(v) = &raw.tint_space {
            fam.tint_space = v.clone();
        }
        if let Some(v) = &raw.front {
            fam.front = v.clone();
        }
        if let Some(v) = raw.render_size {
            fam.render_size = v;
        }
        if let Some(v) = &raw.render_engine {
            fam.render_engine = v.clone();
        }
        if let Some(v) = raw.sheet_cell {
            fam.sheet_cell = v;
        }
        if let Some(v) = raw.show_rig_body {
            fam.show_rig_body = v;
        }
        if let Some(v) = &raw.rig {
            fam.rig = Some(v.clone());
        }
        if let Some(v) = &raw.skin_mode {
            fam.skin_mode = v.clone();
        }
        if let Some(v) = &raw.skin_bone {
            fam.skin_bone = Some(v.clone());
        }
        if let Some(v) = &raw.guidance {
            fam.guidance = v.clone();
        }
        if let Some(v) = &raw.export_dir {
            fam.export_dir = Some(v.clone());
        }
        if let Some(v) = &raw.approval {
            fam.approval = v.clone();
        }
        if let Some(v) = &raw.anchor {
            fam.anchor = Some(v.clone());
        }
        if let Some(v) = raw.grounded {
            fam.grounded = v;
        }
        if let Some(v) = raw.ground_tol {
            fam.ground_tol = v;
        }
        if let Some(v) = raw.aspect_min {
            fam.aspect_min = Some(v);
        }
        if let Some(v) = raw.aspect_max {
            fam.aspect_max = Some(v);
        }
        if let Some(v) = &raw.region_max_share {
            fam.region_max_share = v.clone();
        }
        if let Some(v) = raw.min_silhouette_px {
            fam.min_silhouette_px = Some(v);
        }

        let is_srgb = fam.tint_space == "srgb";
        if let Some(user_tints) = &raw.region_tints {
            for (reg, &rgb) in user_tints {
                fam.region_tints
                    .insert(reg.clone(), if is_srgb { srgb_to_linear(rgb) } else { rgb });
            }
        }

        if let Some(user_mats) = &raw.region_materials {
            let base_default = fam
                .region_materials
                .get("base")
                .cloned()
                .unwrap_or_default();
            let mut user_names = Vec::with_capacity(user_mats.len());
            for (reg, cfg) in user_mats {
                user_names.push(reg.clone());
                let mut c = cfg.clone();
                if is_srgb {
                    c.convert_srgb_colors();
                }
                let mut merged = fam
                    .region_materials
                    .get(reg)
                    .cloned()
                    .unwrap_or_else(|| base_default.clone());
                merged.merge_from(&c);
                fam.region_materials.insert(reg.clone(), merged);
            }
            user_names.sort();
            fam.user_region_materials = user_names;
        }

        fam
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawProfile {
    foundry: Option<RawFoundry>,
    views: Option<BTreeMap<String, ViewConfig>>,
    family: Option<BTreeMap<String, FamilyConfig>>,
    hooks: Option<BTreeMap<String, String>>,
    style: Option<RawStyle>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFoundry {
    root: Option<String>,
    blender: Option<String>,
    catalog: Option<String>,
    parallel: Option<usize>,
    plugins: Option<Vec<String>>,
    parts: Option<Vec<String>>,
    parts_path: Option<String>,
    reference: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStyle {
    bible: Option<Vec<String>>,
    rules: Option<Vec<String>>,
    contract: Option<String>,
}

fn validate_family_cfg(where_str: &str, cfg: &FamilyConfig) -> Result<(), ProfileError> {
    if let Some(v) = cfg.smooth_angle
        && !(0.0..=180.0).contains(&v)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.smooth_angle: expected float in [0.0, 180.0]"
        )));
    }
    if let Some(f) = cfg.front.as_deref()
        && !FRONT_AXES.contains(&f)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.front: unknown {f:?}; allowed: {FRONT_AXES:?}"
        )));
    }
    if let Some(e) = cfg.render_engine.as_deref()
        && !RENDER_ENGINES.contains(&e)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.render_engine: unknown {e:?}; allowed: {RENDER_ENGINES:?}"
        )));
    }
    if let Some(ts) = cfg.tint_space.as_deref()
        && !TINT_SPACES.contains(&ts)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.tint_space: unknown {ts:?}; allowed: {TINT_SPACES:?}"
        )));
    }
    if let Some(v) = cfg.render_size
        && !(128..=2048).contains(&v)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.render_size: expected int in [128, 2048]"
        )));
    }
    if let Some(v) = cfg.sheet_cell
        && !(200..=800).contains(&v)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.sheet_cell: expected int in [200, 800]"
        )));
    }
    if let Some(v) = cfg.bevel
        && !(0.0..=0.25).contains(&v)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.bevel: expected float in [0.0, 0.25]"
        )));
    }
    if let Some(v) = cfg.bake_size
        && !(256..=4096).contains(&v)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.bake_size: expected int in [256, 4096]"
        )));
    }
    if let Some(v) = cfg.bake_samples
        && !(4..=256).contains(&v)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.bake_samples: expected int in [4, 256]"
        )));
    }
    if let Some(rms) = &cfg.region_materials {
        for (reg, spec) in rms {
            if let Some(kind) = spec.kind.as_deref()
                && !MATERIAL_KINDS.contains(&kind)
            {
                return Err(ProfileError::Validation(format!(
                    "{where_str}.region_materials.{reg}.kind: unknown {kind:?}; allowed: {MATERIAL_KINDS:?}"
                )));
            }
            for (tk, tv) in [
                ("texture", spec.texture.as_deref()),
                ("normal_map", spec.normal_map.as_deref()),
                ("roughness_map", spec.roughness_map.as_deref()),
            ] {
                if let Some(s) = tv
                    && s.trim().is_empty()
                {
                    return Err(ProfileError::Validation(format!(
                        "{where_str}.region_materials.{reg}.{tk}: expected a non-empty path string"
                    )));
                }
            }
        }
    }
    if let Some(sm) = cfg.skin_mode.as_deref()
        && !SKIN_MODES.contains(&sm)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.skin_mode: unknown {sm:?}; allowed: {SKIN_MODES:?}"
        )));
    }
    if let Some(sb) = cfg.skin_bone.as_deref()
        && sb.trim().is_empty()
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.skin_bone: expected a non-empty bone name"
        )));
    }
    if cfg.skin_mode.as_deref() == Some("bone")
        && cfg.skin_bone.as_deref().is_none_or(|s| s.trim().is_empty())
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.skin_bone: required when skin_mode = 'bone'"
        )));
    }
    if let Some(ap) = cfg.approval.as_deref()
        && !APPROVAL_MODES.contains(&ap)
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.approval: unknown {ap:?}; allowed: {APPROVAL_MODES:?}"
        )));
    }
    if let Some(anc) = cfg.anchor.as_deref()
        && anc.trim().is_empty()
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.anchor: expected a non-empty path or 'collection/variant' string"
        )));
    }
    if let Some(tol) = cfg.ground_tol
        && tol < 0.0
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.ground_tol: expected number >= 0"
        )));
    }
    if let Some(amin) = cfg.aspect_min
        && amin <= 0.0
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.aspect_min: expected number > 0"
        )));
    }
    if let Some(amax) = cfg.aspect_max
        && amax <= 0.0
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.aspect_max: expected number > 0"
        )));
    }
    if let (Some(amin), Some(amax)) = (cfg.aspect_min, cfg.aspect_max)
        && amin > amax
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}: aspect_min ({amin}) > aspect_max ({amax})"
        )));
    }
    if let Some(shares) = &cfg.region_max_share {
        for (reg, &frac) in shares {
            if !(frac > 0.0 && frac <= 1.0) {
                return Err(ProfileError::Validation(format!(
                    "{where_str}.region_max_share.{reg}: expected float in (0.0, 1.0]"
                )));
            }
        }
    }
    if let Some(px) = cfg.min_silhouette_px
        && px < 1
    {
        return Err(ProfileError::Validation(format!(
            "{where_str}.min_silhouette_px: expected int >= 1"
        )));
    }
    Ok(())
}

fn absolutize_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        normalize_path(p)
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        normalize_path(&cwd.join(p))
    }
}

fn resolve_against(base: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        normalize_path(p)
    } else {
        normalize_path(&base.join(p))
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_example_profile_toml() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let example = manifest_dir
            .join("..")
            .join("..")
            .join("examples")
            .join("profile.toml");
        let prof = Profile::load(Some(&example)).expect("example profile.toml must load");
        assert!(prof.families.contains_key("weapon"));
        assert!(prof.families.contains_key("prop"));
        assert_eq!(prof.parallel, 4);
        assert!(prof.views.contains_key("near"));
        assert!(prof.views.contains_key("far"));

        let weapon = prof.family("weapon");
        assert_eq!(weapon.tri_budget, Some(500));
        assert_eq!(weapon.sockets, vec!["grip"]);
        assert_eq!(weapon.approval, "human");
        assert_eq!(weapon.extent, Some(3.0));
        let rules = weapon.to_rules();
        assert_eq!(rules.tri_budget, Some(500));
        assert_eq!(rules.sockets, vec!["grip"]);

        let prop = prof.family("prop");
        assert!(prop.grounded);
        assert_eq!(prop.approval, "eval");
        assert_eq!(prop.region_tints.get("glass"), Some(&[0.55, 0.75, 0.8]));
    }

    #[test]
    fn srgb_conversion_and_user_region_materials_tracked() {
        let toml_str = r#"
[foundry]
root = "."
plugins = ["python my_plugin.py"]
parts = ["legacy_mod"]
parts_path = "tools"

[family.weapon]
tint_space = "srgb"
smooth_angle = 42.0

[family.weapon.region_tints]
blade = [0.5, 0.5, 0.5]

[family.weapon.region_materials.rune]
base = [0.0, 0.8, 1.0]
metallic = 0.0
roughness = 0.25
coat_weight = 0.5
alpha = 0.9
emission = [0.0, 0.8, 1.0]
emission_strength = 4.0
texture = "tex/rune.png"
uv_scale = [2.0, 2.0]
"#;
        let base = std::env::temp_dir().join("foundry_proj_test");
        let prof = Profile::from_toml_str(toml_str, &base, None, "test.toml").unwrap();
        assert_eq!(prof.plugins, vec!["python my_plugin.py"]);
        assert_eq!(prof.parts, vec!["legacy_mod"]);
        assert_eq!(prof.parts_path, Some(normalize_path(&base.join("tools"))));

        let fam = prof.family("weapon");
        assert!((fam.region_tints["blade"][0] - 0.214041).abs() < 1e-4);
        assert_eq!(fam.user_region_materials, vec!["rune"]);
        let rune = &fam.region_materials["rune"];
        assert!((rune.emission.unwrap()[1] - srgb_to_linear([0.0, 0.8, 1.0])[1]).abs() < 1e-5);
        assert_eq!(rune.emission_strength, Some(4.0));
        assert_eq!(rune.uv_scale, Some([2.0, 2.0]));
        assert!(rune.texture.as_ref().unwrap().ends_with("rune.png"));
    }

    #[test]
    fn rejects_unknown_keys_and_invalid_ranges() {
        let base = Path::new("/tmp");
        let err = Profile::from_toml_str("[bogus]\nx = 1\n", base, None, "bad.toml").unwrap_err();
        assert!(err.to_string().contains("bogus"));

        let err = Profile::from_toml_str("[family.x]\ntri_budgets = 500\n", base, None, "bad.toml")
            .unwrap_err();
        assert!(err.to_string().contains("tri_budgets"));

        let err = Profile::from_toml_str("[family.x]\nfront = \"+z\"\n", base, None, "bad.toml")
            .unwrap_err();
        assert!(err.to_string().contains("front"));

        let err =
            Profile::from_toml_str("[family.x]\nskin_mode = \"bone\"\n", base, None, "bad.toml")
                .unwrap_err();
        assert!(err.to_string().contains("skin_bone"));
    }
}
