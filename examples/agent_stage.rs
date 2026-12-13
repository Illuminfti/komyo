//! Agent-first declarative stage workflow: JSON authoring, transactional ops,
//! atomic rollback, Komyo-Pipe DSL, manifold verification, GLB export, and
//! CPU spatial oracle verification.
//!
//!     cargo run --example agent_stage
//!     cargo run --example agent_stage -- --json

use anyhow::{Result, bail, ensure};
use komyo::export_glb::export_scene_glb;
use komyo::mesh_ops::check_manifold;
use komyo::oracle::{OracleConfig, evaluate_oracle};
use komyo::pipe::eval_pipe;
use komyo::stage::{Stage, StageReport};

const INITIAL_STAGE_JSON: &str = r#"{
  "light": "studio",
  "camera": {
    "mode": "auto_frame",
    "yaw_deg": 26.0,
    "pitch_deg": 18.0,
    "fill": 0.76
  },
  "entities": [
    {
      "id": "plinth",
      "shape": { "type": "cylinder", "radius_top": 1.6, "radius_bottom": 1.75, "height": 0.25 },
      "at": [0.0, 0.125, 0.0],
      "material": "clay"
    },
    {
      "id": "monolith",
      "shape": { "type": "box", "size": [0.7, 1.5, 0.7] },
      "at": [0.0, 1.0, 0.0],
      "rot_deg": [0.0, 20.0, 0.0],
      "material": "gold"
    },
    {
      "id": "halo",
      "shape": { "type": "torus", "major_radius": 0.95, "minor_radius": 0.08 },
      "at": [0.0, 1.15, 0.0],
      "rot_deg": [28.0, 0.0, -14.0],
      "material": "chrome"
    }
  ]
}"#;

const PATCH_OPS_JSON: &str = r##"[
  {
    "op": "spawn",
    "id": "orb",
    "shape": { "type": "sphere", "radius": 0.28 },
    "at": [1.05, 0.75, 0.55],
    "material": { "preset": "metal", "color": "#ff6b35", "roughness": 0.22 }
  },
  {
    "op": "spawn",
    "id": "beacon",
    "shape": { "type": "capsule", "radius": 0.18, "height": 0.85 },
    "at": [-1.05, 0.675, 0.4],
    "material": { "preset": "emissive", "color": [0.2, 0.75, 1.0] }
  },
  {
    "op": "move",
    "id": "orb",
    "at": [0.95, 0.82, 0.45]
  },
  {
    "op": "set_light",
    "light": "sunset"
  }
]"##;

const BAD_OPS_JSON: &str = r#"[
  { "op": "move", "id": "monolith", "at": [10.0, 10.0, 10.0] },
  { "op": "scale", "id": "monolith", "scale": 0.0 }
]"#;

const PIPE_SNIPPET: &str = r#"
light("studio")
ped = cylinder(1.2, 0.35) | mat("anodized_dark") | align_y0() | check_manifold()
gem = octahedron(0.55) | mat("brushed_titanium") | snap_to(ped, side="top") | check_manifold()
camera(fov=38) | frame(gem, fill=0.62, az=30, el=20)
assert(in_view(gem), clipped(gem) == false, grounded(ped), watertight(ped), watertight(gem))
"#;

fn build_and_verify() -> Result<(Stage, StageReport)> {
    let mut stage = Stage::from_json(INITIAL_STAGE_JSON)?;
    stage.apply_ops_json(PATCH_OPS_JSON)?;

    // Demonstrate atomic rollback: the valid move is discarded when the zero scale fails.
    let before_bad = stage.clone();
    let rollback_err = stage
        .apply_ops_json(BAD_OPS_JSON)
        .expect_err("invalid batch must fail");
    ensure!(
        rollback_err.code == "INVALID_SCALE",
        "expected INVALID_SCALE, got {}",
        rollback_err.code
    );
    ensure!(
        stage == before_bad,
        "failed batch must leave stage untouched"
    );

    let report = stage.inspect([1280, 720])?;
    ensure!(
        !report.has_errors(),
        "expected zero error diagnostics, got {:?}",
        report.diagnostics
    );

    let scene = stage.to_scene()?;
    scene.validate()?;
    let world = stage.to_world()?;
    ensure!(
        world.scene().instances.len() == report.entity_count,
        "world instance count mismatch"
    );

    // Verify watertightness and lossless binary glTF 2.0 round-trip.
    let monolith_topo = check_manifold(&stage.entity_mesh("monolith")?);
    ensure!(monolith_topo.watertight, "monolith must be watertight");
    let glb = export_scene_glb(&scene).map_err(|e| anyhow::anyhow!(e))?;
    let reloaded = komyo::from_glb(&glb)?;
    reloaded.validate()?;

    // Verify Komyo-Pipe DSL + 9-invariant oracle + CAS revision rollback.
    let mut pipe_stage = Stage::new();
    let pipe_report = eval_pipe(&mut pipe_stage, PIPE_SNIPPET)?;
    ensure!(
        pipe_report.assertions_passed == 5,
        "expected 5 pipe assertions"
    );
    let rev = pipe_stage.commit_rev("verified");
    let oracle_cfg = OracleConfig {
        focus_entity: Some("gem".into()),
        grounded_entities: vec!["ped".into()],
        ..OracleConfig::default()
    };
    let oracle = evaluate_oracle(&pipe_stage, None, &oracle_cfg);
    ensure!(oracle.pass, "oracle checks failed: {:?}", oracle.checks);
    pipe_stage.set_lighting_by_name("ink")?;
    pipe_stage.revert_rev(&rev.rev)?;
    ensure!(
        pipe_stage.lighting_name() == "studio",
        "revision revert should restore studio lighting"
    );

    Ok((stage, report))
}

fn main() -> Result<()> {
    let mut emit_json = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--json" => emit_json = true,
            _ => bail!("unknown argument '{arg}' (expected --json)"),
        }
    }

    let (_stage, report) = build_and_verify()?;

    if emit_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!(
        "Stage verified: {} entities, {} triangles, {} materials, light={:?}, diagnostics={}",
        report.entity_count,
        report.triangles,
        report.materials,
        report.light_preset,
        report.diagnostics.len()
    );
    for entity in &report.entities {
        println!(
            "  {:<10} in_view={:<5} clipped={:<5} coverage={:>5.1}% dist={:.2}",
            entity.id, entity.in_view, entity.clipped, entity.coverage_pct, entity.distance
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_stage_passes_oracle_without_errors() -> Result<()> {
        let (_stage, report) = build_and_verify()?;
        assert_eq!(report.entity_count, 5);
        assert!(!report.has_errors());
        assert!(
            report
                .entities
                .iter()
                .all(|e| e.in_view && !e.behind_camera)
        );
        Ok(())
    }
}
