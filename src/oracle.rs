//! 9-invariant strict render & geometry oracle and 4-view studio contact sheet composer.
//!
//! Evaluates scene completeness, numeric finiteness, viewport framing, clipping,
//! screen coverage, pixel exposure, tonal contrast, ground contact, and manifold
//! watertightness, returning crisp machine-readable diagnostics with actionable
//! fix hints. Also stitches 4 RGBA renders into a 2x2 PNG-ready contact sheet
//! with an embedded 5x7 ASCII bitmap font (zero external font dependencies).

use serde::{Deserialize, Serialize};

use crate::Scene;
use crate::mesh_ops::check_manifold;
use crate::stage::{Stage, StageError, StageReport};

const DEFAULT_VIEWPORT: [u32; 2] = [1280, 720];
const GROUND_EPS: f32 = 1e-3;
const CONTACT_DIVIDER_PX: u32 = 2;
const CONTACT_DIVIDER_RGBA: [u8; 4] = [42, 46, 54, 255];
const CONTACT_FALLBACK_RGBA: [u8; 4] = [16, 18, 22, 255];
const LABEL_TEXT_RGBA: [u8; 4] = [242, 245, 250, 255];
const LABEL_BG_RGB: [u8; 3] = [14, 16, 20];
const LABEL_BORDER_RGBA: [u8; 4] = [74, 80, 94, 255];

/// Result of a single invariant evaluated by [`evaluate_oracle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleCheck {
    pub name: String,
    pub pass: bool,
    pub message: String,
    pub hint: Option<String>,
}

impl OracleCheck {
    fn ok(name: &str, message: impl Into<String>) -> Self {
        Self {
            name: name.to_owned(),
            pass: true,
            message: message.into(),
            hint: None,
        }
    }

    fn fail(name: &str, message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            name: name.to_owned(),
            pass: false,
            message: message.into(),
            hint: Some(hint.into()),
        }
    }
}

/// Aggregate result across all 9 invariants from [`evaluate_oracle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleReport {
    pub pass: bool,
    pub strict: bool,
    pub passed: usize,
    pub total: usize,
    pub checks: Vec<OracleCheck>,
}

/// Configuration thresholds for [`evaluate_oracle`].
#[derive(Debug, Clone)]
pub struct OracleConfig {
    /// Optional subject entity ID to focus framing, coverage, and manifold checks on.
    pub focus_entity: Option<String>,
    /// Minimum allowed projected viewport area coverage (`0.0..=1.0`; values `> 1.0` treated as percent).
    pub min_coverage: f32,
    /// Maximum allowed projected viewport area coverage (`0.0..=1.0`; values `> 1.0` treated as percent).
    pub max_coverage: f32,
    /// Entity IDs that must rest flush on `y = 0` (`|world_min.y| <= 1e-3`).
    pub grounded_entities: Vec<String>,
    /// When `true`, require checked meshes to be closed watertight manifolds (`B=0`, `NM=0`).
    pub check_manifold: bool,
    /// Minimum mean Rec. 709 relative luminance (`0.0..=1.0`) for pixel exposure.
    pub min_luma: f32,
    /// Maximum percentage (`0.0..=100.0`) of blown-white pixels (`R,G,B >= 252`).
    pub max_blown_white_pct: f32,
    /// Minimum pixel luminance standard deviation (`0.0..=0.5`) for tonal contrast.
    pub min_contrast: f32,
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            focus_entity: None,
            min_coverage: 0.02,
            max_coverage: 0.92,
            grounded_entities: Vec::new(),
            check_manifold: true,
            min_luma: 0.03,
            max_blown_white_pct: 15.0,
            min_contrast: 0.04,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PixelStats {
    mean_luma: f64,
    std_luma: f64,
    blown_white_pct: f64,
    pixel_count: usize,
}

#[allow(clippy::cast_precision_loss)]
fn analyze_pixels(rgba: &[u8], width: u32, height: u32) -> Result<PixelStats, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid pixel dimensions {width}x{height}"));
    }
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let needed = pixel_count.saturating_mul(4);
    if rgba.len() < needed {
        return Err(format!(
            "pixel buffer too small: got {} bytes, need {needed} for {width}x{height} RGBA",
            rgba.len()
        ));
    }

    let slice = &rgba[..needed];
    let mut sum_luma = 0.0_f64;
    let mut blown = 0_usize;
    for px in slice.chunks_exact(4) {
        let luma =
            (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
                / 255.0;
        sum_luma += luma;
        if px[0] >= 252 && px[1] >= 252 && px[2] >= 252 {
            blown += 1;
        }
    }

    let n = pixel_count as f64;
    let mean_luma = sum_luma / n;
    let mut sum_sq = 0.0_f64;
    for px in slice.chunks_exact(4) {
        let luma =
            (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
                / 255.0;
        let d = luma - mean_luma;
        sum_sq += d * d;
    }

    Ok(PixelStats {
        mean_luma,
        std_luma: (sum_sq / n).sqrt(),
        blown_white_pct: (blown as f64 / n) * 100.0,
        pixel_count,
    })
}

fn normalize_coverage_threshold(value: f32) -> f32 {
    if value > 1.0 { value / 100.0 } else { value }
}

fn available_entity_ids(report: &StageReport) -> Vec<&str> {
    report.entities.iter().map(|e| e.id.as_str()).collect()
}

fn check_non_empty(stage: &Stage, inspect: &Result<StageReport, StageError>) -> OracleCheck {
    let entity_count = stage.spec().entities.len();
    if entity_count == 0 {
        return OracleCheck::fail(
            "non_empty",
            "stage has 0 entities",
            "spawn at least one entity with Stage::spawn, StageOp::Spawn, or eval_pipe",
        );
    }
    match inspect {
        Ok(report) if report.triangles > 0 => OracleCheck::ok(
            "non_empty",
            format!("{entity_count} entities, {} triangles", report.triangles),
        ),
        Ok(_) => OracleCheck::fail(
            "non_empty",
            format!("{entity_count} entities produced 0 triangles"),
            "ensure each entity uses a non-degenerate primitive or mesh with >= 1 triangle",
        ),
        Err(err) => OracleCheck::fail("non_empty", err.message.clone(), err.hint.clone()),
    }
}

fn scene_vertices_are_finite(scene: &Scene) -> Result<(), String> {
    if scene.validate().is_err() {
        return Err("scene failed validation (non-finite vertex, index, or transform)".to_owned());
    }
    for (g_idx, geom) in scene.geometries.iter().enumerate() {
        for (v_idx, v) in geom.vertices.iter().enumerate() {
            let finite = v.position.into_iter().all(f32::is_finite)
                && v.normal.into_iter().all(f32::is_finite)
                && v.uv.into_iter().all(f32::is_finite)
                && v.color.into_iter().all(f32::is_finite);
            if !finite {
                return Err(format!(
                    "geometry[{g_idx}].vertices[{v_idx}] contains NaN or Inf"
                ));
            }
        }
    }
    Ok(())
}

fn check_finite_geometry(
    stage: &Stage,
    scene: &Result<Scene, StageError>,
    inspect: &Result<StageReport, StageError>,
) -> OracleCheck {
    if stage.spec().entities.is_empty() {
        return match inspect {
            Ok(report)
                if report.camera_eye.into_iter().all(f32::is_finite)
                    && report.bounds_min.into_iter().all(f32::is_finite)
                    && report.bounds_max.into_iter().all(f32::is_finite) =>
            {
                OracleCheck::ok("finite_geometry", "empty stage; camera transforms finite")
            }
            Ok(_) => OracleCheck::fail(
                "finite_geometry",
                "stage bounds or camera eye contain non-finite coordinates",
                "set finite camera eye/target and entity coordinates",
            ),
            Err(err) => OracleCheck::fail("finite_geometry", err.message.clone(), err.hint.clone()),
        };
    }

    match (scene, inspect) {
        (Ok(compiled), Ok(report)) => {
            if let Err(msg) = scene_vertices_are_finite(compiled) {
                return OracleCheck::fail(
                    "finite_geometry",
                    msg,
                    "replace NaN/Inf coordinates, zero scales, or invalid indices before rendering",
                );
            }
            let bounds_ok = report.bounds_min.into_iter().all(f32::is_finite)
                && report.bounds_max.into_iter().all(f32::is_finite)
                && report.camera_eye.into_iter().all(f32::is_finite);
            if !bounds_ok {
                return OracleCheck::fail(
                    "finite_geometry",
                    "computed world bounds or camera eye contain non-finite values",
                    "check entity transforms and camera settings for extreme or NaN values",
                );
            }
            let total_verts: usize = compiled.geometries.iter().map(|g| g.vertices.len()).sum();
            OracleCheck::ok(
                "finite_geometry",
                format!(
                    "all {total_verts} vertices across {} geometries and {} instances are finite",
                    compiled.geometries.len(),
                    compiled.instances.len()
                ),
            )
        }
        (Err(err), _) | (_, Err(err)) => {
            OracleCheck::fail("finite_geometry", err.message.clone(), err.hint.clone())
        }
    }
}

fn check_framing_in_view(
    inspect: &Result<StageReport, StageError>,
    cfg: &OracleConfig,
) -> OracleCheck {
    let report = match inspect {
        Ok(r) => r,
        Err(err) => {
            return OracleCheck::fail("framing_in_view", err.message.clone(), err.hint.clone());
        }
    };
    if report.entities.is_empty() {
        return OracleCheck::fail(
            "framing_in_view",
            "no entities in view (stage is empty)",
            "spawn at least one entity and frame the camera with auto_frame or Focus",
        );
    }

    if let Some(focus_id) = &cfg.focus_entity {
        let Some(ent) = report.entities.iter().find(|e| e.id == *focus_id) else {
            return OracleCheck::fail(
                "framing_in_view",
                format!("focus entity '{focus_id}' does not exist in stage"),
                format!(
                    "choose an existing entity id: {:?}",
                    available_entity_ids(report)
                ),
            );
        };
        if ent.in_view && !ent.behind_camera {
            return OracleCheck::ok(
                "framing_in_view",
                format!(
                    "focus entity '{focus_id}' is in view (coverage {:.1}%)",
                    ent.coverage_pct
                ),
            );
        }
        let reason = if ent.behind_camera {
            "behind the camera"
        } else {
            "outside the viewport frustum"
        };
        return OracleCheck::fail(
            "framing_in_view",
            format!("focus entity '{focus_id}' is {reason}"),
            format!("apply StageOp::Focus on '{focus_id}' or switch camera to auto_frame"),
        );
    }

    let offscreen: Vec<&str> = report
        .entities
        .iter()
        .filter(|e| !e.in_view || e.behind_camera)
        .map(|e| e.id.as_str())
        .collect();
    if offscreen.is_empty() {
        OracleCheck::ok(
            "framing_in_view",
            format!(
                "all {} entities are within the viewport",
                report.entities.len()
            ),
        )
    } else {
        OracleCheck::fail(
            "framing_in_view",
            format!("entities outside camera view: {offscreen:?}"),
            "frame the scene with auto_frame, apply Focus, or move offscreen entities into view",
        )
    }
}

fn check_framing_unclipped(
    inspect: &Result<StageReport, StageError>,
    cfg: &OracleConfig,
) -> OracleCheck {
    let report = match inspect {
        Ok(r) => r,
        Err(err) => {
            return OracleCheck::fail("framing_unclipped", err.message.clone(), err.hint.clone());
        }
    };
    if report.entities.is_empty() {
        return OracleCheck::fail(
            "framing_unclipped",
            "cannot verify framing on an empty stage",
            "spawn at least one entity before running strict framing checks",
        );
    }

    let camera_inside = |id: &str| {
        report
            .diagnostics
            .iter()
            .any(|d| d.code == "CAMERA_INSIDE_BOUNDS" && d.entity.as_deref() == Some(id))
    };

    if let Some(focus_id) = &cfg.focus_entity {
        let Some(ent) = report.entities.iter().find(|e| e.id == *focus_id) else {
            return OracleCheck::fail(
                "framing_unclipped",
                format!("focus entity '{focus_id}' does not exist in stage"),
                format!(
                    "choose an existing entity id: {:?}",
                    available_entity_ids(report)
                ),
            );
        };
        if camera_inside(focus_id) {
            return OracleCheck::fail(
                "framing_unclipped",
                format!("camera eye lies inside focus entity '{focus_id}' bounds"),
                format!(
                    "pull camera outside '{focus_id}' or call Focus on '{focus_id}' with fill <= 0.75"
                ),
            );
        }
        if ent.clipped {
            return OracleCheck::fail(
                "framing_unclipped",
                format!("focus entity '{focus_id}' is clipped by viewport edges or near plane"),
                format!("pull camera back or apply Focus on '{focus_id}' with fill <= 0.75"),
            );
        }
        return OracleCheck::ok(
            "framing_unclipped",
            format!("focus entity '{focus_id}' is cleanly unclipped"),
        );
    }

    let clipped: Vec<&str> = report
        .entities
        .iter()
        .filter(|e| e.clipped || camera_inside(&e.id))
        .map(|e| e.id.as_str())
        .collect();
    if clipped.is_empty() {
        OracleCheck::ok(
            "framing_unclipped",
            format!(
                "all {} entities fit cleanly inside viewport bounds",
                report.entities.len()
            ),
        )
    } else {
        OracleCheck::fail(
            "framing_unclipped",
            format!("clipped or camera-intersecting entities: {clipped:?}"),
            "pull camera back, lower AutoFrame fill (e.g. 0.65), or set focus_entity to the hero subject",
        )
    }
}

fn check_coverage_band(
    inspect: &Result<StageReport, StageError>,
    cfg: &OracleConfig,
) -> OracleCheck {
    let report = match inspect {
        Ok(r) => r,
        Err(err) => {
            return OracleCheck::fail("coverage_band", err.message.clone(), err.hint.clone());
        }
    };
    if report.entities.is_empty() {
        return OracleCheck::fail(
            "coverage_band",
            "0.0% viewport coverage (empty stage)",
            "spawn at least one entity and frame it within the coverage band",
        );
    }

    let min_cov = normalize_coverage_threshold(cfg.min_coverage);
    let max_cov = normalize_coverage_threshold(cfg.max_coverage);

    let (subject_label, cov) = if let Some(focus_id) = &cfg.focus_entity {
        let Some(ent) = report.entities.iter().find(|e| e.id == *focus_id) else {
            return OracleCheck::fail(
                "coverage_band",
                format!("focus entity '{focus_id}' does not exist in stage"),
                format!(
                    "choose an existing entity id: {:?}",
                    available_entity_ids(report)
                ),
            );
        };
        (format!("entity '{focus_id}'"), ent.coverage_pct / 100.0)
    } else {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;
        for ent in &report.entities {
            if let Some([x0, y0, x1, y1]) = ent.screen_box {
                min_x = min_x.min(x0);
                min_y = min_y.min(y0);
                max_x = max_x.max(x1);
                max_y = max_y.max(y1);
                any = true;
            }
        }
        let area = if any {
            (max_x - min_x).max(0.0) * (max_y - min_y).max(0.0)
        } else {
            0.0
        };
        ("scene union".to_owned(), area)
    };

    if cov < min_cov {
        return OracleCheck::fail(
            "coverage_band",
            format!(
                "{subject_label} covers {:.2}%, below minimum {:.2}%",
                cov * 100.0,
                min_cov * 100.0
            ),
            "move camera closer, increase subject scale, or call Focus with fill ~0.65",
        );
    }
    if cov > max_cov {
        return OracleCheck::fail(
            "coverage_band",
            format!(
                "{subject_label} covers {:.2}%, above maximum {:.2}%",
                cov * 100.0,
                max_cov * 100.0
            ),
            "pull camera farther back or reduce AutoFrame fill (e.g. 0.65)",
        );
    }

    OracleCheck::ok(
        "coverage_band",
        format!(
            "{subject_label} covers {:.2}% (band {:.1}%..={:.1}%)",
            cov * 100.0,
            min_cov * 100.0,
            max_cov * 100.0
        ),
    )
}

fn check_exposure_ok(
    pixel_stats: Option<&Result<PixelStats, String>>,
    cfg: &OracleConfig,
) -> OracleCheck {
    let Some(res) = pixel_stats else {
        return OracleCheck::ok(
            "exposure_ok",
            "no pixel buffer supplied; pass rendered RGBA frame to verify pixel exposure",
        );
    };
    let stats = match res {
        Ok(s) => s,
        Err(msg) => {
            return OracleCheck::fail(
                "exposure_ok",
                msg.clone(),
                "pass a valid width*height*4 RGBA8 pixel buffer",
            );
        }
    };

    if stats.mean_luma < f64::from(cfg.min_luma) {
        return OracleCheck::fail(
            "exposure_ok",
            format!(
                "frame underexposed: mean luma {:.4} < min {:.4} ({} px)",
                stats.mean_luma, cfg.min_luma, stats.pixel_count
            ),
            "switch lighting preset (studio/sunset), brighten base_color, or verify subject is in view",
        );
    }
    if stats.blown_white_pct > f64::from(cfg.max_blown_white_pct) {
        return OracleCheck::fail(
            "exposure_ok",
            format!(
                "frame overexposed: {:.2}% blown-white pixels > max {:.2}%",
                stats.blown_white_pct, cfg.max_blown_white_pct
            ),
            "reduce emissive intensity or switch to moon/studio lighting to avoid clipped highlights",
        );
    }

    OracleCheck::ok(
        "exposure_ok",
        format!(
            "mean luma {:.3}, blown white {:.2}% (limits >= {:.3}, <= {:.1}%)",
            stats.mean_luma, stats.blown_white_pct, cfg.min_luma, cfg.max_blown_white_pct
        ),
    )
}

fn check_contrast_ok(
    pixel_stats: Option<&Result<PixelStats, String>>,
    cfg: &OracleConfig,
) -> OracleCheck {
    let Some(res) = pixel_stats else {
        return OracleCheck::ok(
            "contrast_ok",
            "no pixel buffer supplied; pass rendered RGBA frame to verify tonal contrast",
        );
    };
    let stats = match res {
        Ok(s) => s,
        Err(msg) => {
            return OracleCheck::fail(
                "contrast_ok",
                msg.clone(),
                "pass a valid width*height*4 RGBA8 pixel buffer",
            );
        }
    };

    if stats.std_luma < f64::from(cfg.min_contrast) {
        return OracleCheck::fail(
            "contrast_ok",
            format!(
                "low tonal contrast: luma std dev {:.4} < min {:.4}",
                stats.std_luma, cfg.min_contrast
            ),
            "render looks flat or blank; verify subject framing, material albedo separation, and studio lighting",
        );
    }

    OracleCheck::ok(
        "contrast_ok",
        format!(
            "luma std dev {:.4} >= min {:.4}",
            stats.std_luma, cfg.min_contrast
        ),
    )
}

fn check_ground_contact(
    inspect: &Result<StageReport, StageError>,
    cfg: &OracleConfig,
) -> OracleCheck {
    let report = match inspect {
        Ok(r) => r,
        Err(err) => {
            return OracleCheck::fail("ground_contact", err.message.clone(), err.hint.clone());
        }
    };

    if cfg.grounded_entities.is_empty() {
        let msg = if report.entities.is_empty() {
            "no grounded_entities configured (empty stage)".to_owned()
        } else {
            format!(
                "no grounded_entities configured (scene min_y={:.4})",
                report.bounds_min[1]
            )
        };
        return OracleCheck::ok("ground_contact", msg);
    }

    let mut issues = Vec::new();
    let mut hints = Vec::new();
    for id in &cfg.grounded_entities {
        let Some(ent) = report.entities.iter().find(|e| e.id == *id) else {
            issues.push(format!("'{id}' not found"));
            hints.push(format!("spawn '{id}' or remove it from grounded_entities"));
            continue;
        };
        let min_y = ent.world_min[1];
        if min_y.abs() > GROUND_EPS {
            let state = if min_y > 0.0 { "floating" } else { "sinking" };
            issues.push(format!("'{id}' {state} at min_y={min_y:+.4}"));
            hints.push(format!("run align_y0('{id}') (shift y by {:+.4})", -min_y));
        }
    }

    if issues.is_empty() {
        OracleCheck::ok(
            "ground_contact",
            format!(
                "all {} grounded entities rest cleanly on y=0",
                cfg.grounded_entities.len()
            ),
        )
    } else {
        OracleCheck::fail("ground_contact", issues.join("; "), hints.join("; "))
    }
}

fn check_manifold_clean(stage: &Stage, cfg: &OracleConfig) -> OracleCheck {
    if !cfg.check_manifold {
        return OracleCheck::ok("manifold_clean", "manifold check disabled by config");
    }
    if stage.spec().entities.is_empty() {
        return OracleCheck::ok("manifold_clean", "no meshes to verify (empty stage)");
    }

    let mut checked = 0_usize;
    let mut issues = Vec::new();

    for entity in &stage.spec().entities {
        if let Some(focus) = &cfg.focus_entity
            && entity.id != *focus
        {
            continue;
        }
        let geom = match stage.entity_mesh(&entity.id) {
            Ok(g) => g,
            Err(err) => {
                issues.push(format!("'{}' ({})", entity.id, err.message));
                continue;
            }
        };
        checked += 1;
        let topo = check_manifold(&geom);
        if !topo.watertight || topo.non_manifold_edges > 0 || topo.degenerate_triangles > 0 {
            issues.push(format!(
                "'{}' (WT={} B={} NM={} degen={})",
                entity.id,
                if topo.watertight { "OK" } else { "FAIL" },
                topo.boundary_edges,
                topo.non_manifold_edges,
                topo.degenerate_triangles
            ));
        }
    }

    if let Some(focus) = &cfg.focus_entity
        && checked == 0
    {
        return OracleCheck::fail(
            "manifold_clean",
            format!("focus entity '{focus}' not found for manifold check"),
            "set focus_entity to an existing entity ID",
        );
    }

    if issues.is_empty() {
        OracleCheck::ok(
            "manifold_clean",
            format!("all {checked} checked meshes are watertight manifolds (WT=OK B=0 NM=0)"),
        )
    } else {
        OracleCheck::fail(
            "manifold_clean",
            format!(
                "non-watertight or non-manifold meshes: {}",
                issues.join(", ")
            ),
            "use closed solid primitives (e.g. thin Box instead of open Plane), weld seams, or disable check_manifold for open sheets",
        )
    }
}

/// Evaluate all 9 `--strict` geometry, framing, exposure, contrast, grounding, and
/// manifold invariants against `stage` and optional rendered RGBA8 `pixels`.
#[must_use]
pub fn evaluate_oracle(
    stage: &Stage,
    pixels: Option<(&[u8], u32, u32)>,
    cfg: &OracleConfig,
) -> OracleReport {
    let viewport = pixels
        .and_then(|(_, w, h)| (w > 0 && h > 0).then_some([w, h]))
        .unwrap_or(DEFAULT_VIEWPORT);

    let inspect = stage.inspect(viewport);
    let scene = if stage.spec().entities.is_empty() {
        Err(StageError::new(
            "EMPTY_STAGE",
            "entities",
            "stage contains no entities",
            "spawn at least one entity",
        ))
    } else {
        stage.to_scene()
    };
    let pixel_stats = pixels.map(|(rgba, w, h)| analyze_pixels(rgba, w, h));

    let checks = vec![
        check_non_empty(stage, &inspect),
        check_finite_geometry(stage, &scene, &inspect),
        check_framing_in_view(&inspect, cfg),
        check_framing_unclipped(&inspect, cfg),
        check_coverage_band(&inspect, cfg),
        check_exposure_ok(pixel_stats.as_ref(), cfg),
        check_contrast_ok(pixel_stats.as_ref(), cfg),
        check_ground_contact(&inspect, cfg),
        check_manifold_clean(stage, cfg),
    ];

    let total = checks.len();
    let passed = checks.iter().filter(|c| c.pass).count();
    OracleReport {
        pass: passed == total,
        strict: true,
        passed,
        total,
        checks,
    }
}

/// Stitch 4 `(w, h)` RGBA8 views (e.g. Front / Right / Top / 3/4 Hero) into a 2x2
/// PNG-ready RGBA8 contact sheet with a 2px divider and embedded 5x7 ASCII labels.
#[must_use]
pub fn compose_4view_contact_sheet(
    views: [&[u8]; 4],
    w: u32,
    h: u32,
    labels: [&str; 4],
) -> (Vec<u8>, u32, u32) {
    if w == 0 || h == 0 {
        return (Vec::new(), 0, 0);
    }

    let out_w = w.saturating_mul(2).saturating_add(CONTACT_DIVIDER_PX);
    let out_h = h.saturating_mul(2).saturating_add(CONTACT_DIVIDER_PX);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let mut canvas = vec![0_u8; total_px.saturating_mul(4)];

    for px in canvas.chunks_exact_mut(4) {
        px.copy_from_slice(&CONTACT_DIVIDER_RGBA);
    }

    let offsets = [
        (0_u32, 0_u32),
        (w.saturating_add(CONTACT_DIVIDER_PX), 0_u32),
        (0_u32, h.saturating_add(CONTACT_DIVIDER_PX)),
        (
            w.saturating_add(CONTACT_DIVIDER_PX),
            h.saturating_add(CONTACT_DIVIDER_PX),
        ),
    ];

    let row_bytes = (w as usize).saturating_mul(4);
    let out_stride = (out_w as usize).saturating_mul(4);

    for (idx, (ox, oy)) in offsets.into_iter().enumerate() {
        let src = views[idx];
        for row in 0..h {
            let dst_start = ((oy + row) as usize) * out_stride + (ox as usize) * 4;
            let dst_slice = &mut canvas[dst_start..dst_start + row_bytes];
            let src_start = (row as usize) * row_bytes;
            if let Some(src_row) = src.get(src_start..src_start + row_bytes) {
                dst_slice.copy_from_slice(src_row);
            } else {
                for px in dst_slice.chunks_exact_mut(4) {
                    px.copy_from_slice(&CONTACT_FALLBACK_RGBA);
                }
            }
        }
        draw_tile_label(&mut canvas, out_w, ox, oy, w, h, labels[idx]);
    }

    (canvas, out_w, out_h)
}

fn blend_pixel(dst: &mut [u8], rgb: [u8; 3], alpha_num: u16) {
    let inv = 255_u16.saturating_sub(alpha_num);
    for c in 0..3 {
        let blended = (u16::from(dst[c]) * inv + u16::from(rgb[c]) * alpha_num) / 255;
        dst[c] = u8::try_from(blended).unwrap_or(255);
    }
    dst[3] = 255;
}

fn draw_tile_label(
    canvas: &mut [u8],
    canvas_w: u32,
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    label: &str,
) {
    let text = label.trim();
    if text.is_empty() || tile_w < 8 || tile_h < 9 {
        return;
    }

    let scale: u32 = if tile_w >= 640 && tile_h >= 360 { 2 } else { 1 };
    let pad_x = 4 * scale;
    let pad_y = 3 * scale;
    let margin_x = (6 * scale).min(tile_w.saturating_sub(8));
    let margin_y = (6 * scale).min(tile_h.saturating_sub(9));
    let glyph_step = 6 * scale;
    let glyph_h = 7 * scale;

    let max_text_w = tile_w.saturating_sub(margin_x + pad_x * 2 + 2);
    let max_chars = usize::try_from((max_text_w + scale) / glyph_step).unwrap_or(0);
    if max_chars == 0 {
        return;
    }

    let chars: Vec<char> = text.chars().take(max_chars).collect();
    let text_w = u32::try_from(chars.len())
        .unwrap_or(0)
        .saturating_mul(glyph_step)
        .saturating_sub(scale);
    let box_w = (text_w + pad_x * 2).min(tile_w.saturating_sub(margin_x));
    let box_h = (glyph_h + pad_y * 2).min(tile_h.saturating_sub(margin_y));

    let x0 = tile_x + margin_x;
    let y0 = tile_y + margin_y;
    let x1 = x0 + box_w;
    let y1 = y0 + box_h;

    for py in y0..y1 {
        let is_y_border = py == y0 || py + 1 == y1;
        for px in x0..x1 {
            let offset = ((py as usize) * (canvas_w as usize) + (px as usize)) * 4;
            if let Some(dst) = canvas.get_mut(offset..offset + 4) {
                if is_y_border || px == x0 || px + 1 == x1 {
                    dst.copy_from_slice(&LABEL_BORDER_RGBA);
                } else {
                    blend_pixel(dst, LABEL_BG_RGB, 192);
                }
            }
        }
    }

    let text_x = x0 + pad_x;
    let text_y = y0 + pad_y;
    for (ci, ch) in chars.into_iter().enumerate() {
        let bitmap = glyph_5x7(ch);
        let gx = text_x + u32::try_from(ci).unwrap_or(0) * glyph_step;
        for (row_idx, bits) in bitmap.into_iter().enumerate() {
            let row_u32 = u32::try_from(row_idx).unwrap_or(0);
            for col in 0_u32..5 {
                if (bits & (1_u8 << (4 - col))) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    let py = text_y + row_u32 * scale + sy;
                    if py >= y1 {
                        continue;
                    }
                    for sx in 0..scale {
                        let px = gx + col * scale + sx;
                        if px >= x1 {
                            continue;
                        }
                        let offset = ((py as usize) * (canvas_w as usize) + (px as usize)) * 4;
                        if let Some(dst) = canvas.get_mut(offset..offset + 4) {
                            dst.copy_from_slice(&LABEL_TEXT_RGBA);
                        }
                    }
                }
            }
        }
    }
}

/// Embedded 5x7 uppercase ASCII bitmap font (5 bits wide, MSB = left column).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
        '3' => [0x0e, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '?' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '[' => [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
        ']' => [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
        '=' => [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{CameraSpec, EntitySpec, ShapeSpec};

    fn find_check<'a>(report: &'a OracleReport, name: &str) -> &'a OracleCheck {
        report
            .checks
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("missing oracle check '{name}'"))
    }

    fn make_checker_rgba(w: u32, h: u32, a: [u8; 4], b: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let px = if ((x / 8) + (y / 8)) % 2 == 0 { a } else { b };
                buf.extend_from_slice(&px);
            }
        }
        buf
    }

    fn solid_rgba(w: u32, h: u32, color: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for _ in 0..(w as usize) * (h as usize) {
            buf.extend_from_slice(&color);
        }
        buf
    }

    #[test]
    fn all_nine_invariants_pass_on_healthy_grounded_watertight_scene_with_pixels() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("hero", ShapeSpec::box_xyz(1.0, 2.0, 1.0)).at([0.0, 1.0, 0.0]))
            .expect("spawn hero");
        let cfg = OracleConfig {
            focus_entity: Some("hero".to_owned()),
            grounded_entities: vec!["hero".to_owned()],
            ..OracleConfig::default()
        };
        let frame = make_checker_rgba(64, 64, [40, 50, 70, 255], [200, 190, 175, 255]);
        let report = evaluate_oracle(&stage, Some((&frame, 64, 64)), &cfg);
        assert_eq!(report.total, 9);
        assert_eq!(report.passed, 9, "checks: {:?}", report.checks);
        assert!(report.pass);
        assert!(report.strict);
        assert!(report.checks.iter().all(|c| c.pass && c.hint.is_none()));
    }

    #[test]
    fn oracle_catches_geometry_and_framing_failures_with_hints() {
        // 1. non_empty fails on empty stage.
        let empty = Stage::new();
        let r_empty = evaluate_oracle(&empty, None, &OracleConfig::default());
        assert!(!r_empty.pass);
        let c_empty = find_check(&r_empty, "non_empty");
        assert!(!c_empty.pass);
        assert!(c_empty.hint.is_some());

        // 2. finite_geometry rejects non-finite vertices directly.
        let mut bad_scene = Scene::default();
        bad_scene.materials.push(crate::Material::default());
        bad_scene.geometries.push(crate::Geometry {
            vertices: vec![crate::Vertex {
                position: [f32::NAN, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0; 4],
            }],
            indices: vec![0, 0, 0],
        });
        bad_scene.instances.push(crate::Instance {
            geometry: 0,
            material: 0,
            transform: glam::Mat4::IDENTITY,
        });
        assert!(scene_vertices_are_finite(&bad_scene).is_err());

        // 3. framing_in_view fails when entity is behind camera.
        let mut behind_stage = Stage::new();
        behind_stage
            .spawn(EntitySpec::new("hero", ShapeSpec::cube(1.0)).at([0.0, 0.5, 10.0]))
            .expect("spawn");
        behind_stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 0.5, 4.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 40.0,
            })
            .expect("camera");
        let r_behind = evaluate_oracle(&behind_stage, None, &OracleConfig::default());
        assert!(!find_check(&r_behind, "framing_in_view").pass);
        assert!(find_check(&r_behind, "framing_in_view").hint.is_some());

        // 4. framing_unclipped fails when subject extends past viewport edge.
        let mut clipped_stage = Stage::new();
        clipped_stage
            .spawn(EntitySpec::new("wide", ShapeSpec::box_xyz(8.0, 1.0, 1.0)).at([3.5, 0.5, 0.0]))
            .expect("spawn");
        clipped_stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 0.5, 5.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 40.0,
            })
            .expect("camera");
        let r_clipped = evaluate_oracle(&clipped_stage, None, &OracleConfig::default());
        assert!(!find_check(&r_clipped, "framing_unclipped").pass);
        assert!(find_check(&r_clipped, "framing_unclipped").hint.is_some());

        // 5. coverage_band fails when subject is tiny.
        let mut tiny_stage = Stage::new();
        tiny_stage
            .spawn(EntitySpec::new("speck", ShapeSpec::cube(0.05)).at([0.0, 0.0, -25.0]))
            .expect("spawn");
        tiny_stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                fov_deg: 40.0,
            })
            .expect("camera");
        let r_tiny = evaluate_oracle(&tiny_stage, None, &OracleConfig::default());
        assert!(!find_check(&r_tiny, "coverage_band").pass);
        assert!(find_check(&r_tiny, "coverage_band").hint.is_some());
    }

    #[test]
    fn oracle_catches_pixel_grounding_and_manifold_failures_with_hints() {
        // 6 & 7. exposure_ok and contrast_ok fail on all-black, all-white, and flat-gray pixels.
        let mut ok_stage = Stage::new();
        ok_stage
            .spawn(EntitySpec::new("cube", ShapeSpec::cube(1.0)).at([0.0, 0.5, 0.0]))
            .expect("spawn");

        let black = solid_rgba(32, 32, [0, 0, 0, 255]);
        let r_black = evaluate_oracle(&ok_stage, Some((&black, 32, 32)), &OracleConfig::default());
        assert!(!find_check(&r_black, "exposure_ok").pass);
        assert!(!find_check(&r_black, "contrast_ok").pass);

        let blown = solid_rgba(32, 32, [255, 255, 255, 255]);
        let r_blown = evaluate_oracle(&ok_stage, Some((&blown, 32, 32)), &OracleConfig::default());
        assert!(!find_check(&r_blown, "exposure_ok").pass);
        assert!(!find_check(&r_blown, "contrast_ok").pass);

        let gray = solid_rgba(32, 32, [120, 120, 120, 255]);
        let r_gray = evaluate_oracle(&ok_stage, Some((&gray, 32, 32)), &OracleConfig::default());
        assert!(find_check(&r_gray, "exposure_ok").pass);
        assert!(!find_check(&r_gray, "contrast_ok").pass);

        // 8. ground_contact fails when grounded entity floats above y=0.
        let mut float_stage = Stage::new();
        float_stage
            .spawn(EntitySpec::new("floater", ShapeSpec::cube(1.0)).at([0.0, 2.0, 0.0]))
            .expect("spawn");
        let cfg_ground = OracleConfig {
            grounded_entities: vec!["floater".to_owned()],
            ..OracleConfig::default()
        };
        let r_float = evaluate_oracle(&float_stage, None, &cfg_ground);
        assert!(!find_check(&r_float, "ground_contact").pass);
        assert!(
            find_check(&r_float, "ground_contact")
                .hint
                .as_deref()
                .unwrap_or("")
                .contains("align_y0")
        );

        // 9. manifold_clean fails on an open Plane sheet.
        let mut plane_stage = Stage::new();
        plane_stage
            .spawn(EntitySpec::new("sheet", ShapeSpec::plane(4.0, 4.0)))
            .expect("spawn plane");
        let r_plane = evaluate_oracle(&plane_stage, None, &OracleConfig::default());
        assert!(!find_check(&r_plane, "manifold_clean").pass);
        assert!(find_check(&r_plane, "manifold_clean").hint.is_some());
    }

    #[test]
    fn contact_sheet_stitches_2x2_with_divider_and_bitmap_labels() {
        let w = 64_u32;
        let h = 48_u32;
        let v0 = solid_rgba(w, h, [20, 40, 80, 255]);
        let v1 = solid_rgba(w, h, [80, 30, 30, 255]);
        let v2 = solid_rgba(w, h, [30, 80, 40, 255]);
        let v3 = solid_rgba(w, h, [70, 60, 25, 255]);

        let (sheet, out_w, out_h) = compose_4view_contact_sheet(
            [&v0, &v1, &v2, &v3],
            w,
            h,
            ["FRONT", "RIGHT", "TOP", "3/4 HERO"],
        );
        assert_eq!(out_w, w * 2 + 2);
        assert_eq!(out_h, h * 2 + 2);
        assert_eq!(sheet.len(), (out_w as usize) * (out_h as usize) * 4);

        let pixel = |x: u32, y: u32| -> [u8; 4] {
            let idx = ((y as usize) * (out_w as usize) + (x as usize)) * 4;
            [sheet[idx], sheet[idx + 1], sheet[idx + 2], sheet[idx + 3]]
        };

        // Divider pixels at center seam.
        assert_eq!(pixel(w, 10), CONTACT_DIVIDER_RGBA);
        assert_eq!(pixel(w + 1, 10), CONTACT_DIVIDER_RGBA);
        assert_eq!(pixel(10, h), CONTACT_DIVIDER_RGBA);
        assert_eq!(pixel(10, h + 1), CONTACT_DIVIDER_RGBA);

        // Unlabeled interior pixels in each quadrant match source colors.
        assert_eq!(pixel(w - 4, h - 4), [20, 40, 80, 255]);
        assert_eq!(pixel(out_w - 4, h - 4), [80, 30, 30, 255]);
        assert_eq!(pixel(w - 4, out_h - 4), [30, 80, 40, 255]);
        assert_eq!(pixel(out_w - 4, out_h - 4), [70, 60, 25, 255]);

        // Embedded 5x7 label rendered bright text pixels in top-left of tile 0.
        let mut text_pixels = 0_usize;
        for y in 6..25 {
            for x in 6..50 {
                if pixel(x, y) == LABEL_TEXT_RGBA {
                    text_pixels += 1;
                }
            }
        }
        assert!(
            text_pixels >= 20,
            "expected crisp 5x7 label pixels, found {text_pixels}"
        );
    }
}
