#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use komyo::{
        from_glb,
        render::{Camera, save_frame},
        showcase_with_motion,
    };
    use std::{env, fs};
    let args: Vec<_> = env::args().skip(1).collect();
    let command = args.first().map_or("help", String::as_str);
    if command == "pack-game" {
        return pack(
            "hoshi",
            None,
            args.get(1).context("missing output path")?,
            args.get(2).map_or("web", String::as_str),
            true,
        );
    }
    if command == "stage" {
        return run_stage(&args);
    }
    if command == "stage-render" {
        return run_stage_render(&args);
    }
    if !matches!(command, "render" | "inspect" | "pack") {
        println!(
            "Kōmyō · 光明\n  komyo render <demo|input.glb> <output.png> [width height seconds light]\n  komyo inspect <input.glb>\n  komyo stage <spec.json> [width height]\n  komyo stage-render <spec.json> <output.png> [width height]\n  komyo pack <demo|input.glb> <output.html> [web-directory]\n  komyo pack-game <output.html> [web-directory]"
        );
        ensure!(
            matches!(command, "help" | "--help" | "-h"),
            "unknown command"
        );
        return Ok(());
    }
    let input = args
        .get(1)
        .context("missing model name (use demo for the built-in scene)")?;
    let data = if input == "demo" {
        None
    } else {
        Some(fs::read(input).context("reading GLB")?)
    };
    let (scene, animation) = if let Some(bytes) = &data {
        (from_glb(bytes)?, None)
    } else {
        let (s, m) = showcase_with_motion();
        (s, Some(m))
    };
    scene.validate()?;
    println!(
        "{} instances, {} geometries, {} materials, {} textures, {} triangles",
        scene.instances.len(),
        scene.geometries.len(),
        scene.materials.len(),
        scene.textures.len(),
        scene
            .instances
            .iter()
            .map(|i| scene.geometries[i.geometry].indices.len() / 3)
            .sum::<usize>()
    );
    for warning in &scene.warnings {
        eprintln!("warning: {warning}");
    }
    if command == "inspect" {
        return Ok(());
    }
    let output = args.get(2).context("missing output path")?;
    ensure!(
        !std::path::Path::new(output).exists(),
        "output already exists, choose another path"
    );
    if command == "pack" {
        return pack(
            input,
            data.as_deref(),
            output,
            args.get(3).map_or("web", String::as_str),
            false,
        );
    }
    let width = args.get(3).map_or("1280", String::as_str).parse::<u32>()?;
    let height = args.get(4).map_or("900", String::as_str).parse::<u32>()?;
    let time = args.get(5).map_or("0", String::as_str).parse::<f32>()?;
    let light = args.get(6).map_or("0", String::as_str).parse::<u32>()?;
    ensure!(time.is_finite() && light < 4, "invalid time or lighting");
    save_frame(
        scene,
        animation,
        Camera {
            light,
            ..Default::default()
        },
        [width, height],
        time,
        std::path::Path::new(output),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn run_stage(args: &[String]) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    let spec_path = args.get(1).context("missing stage spec JSON path")?;
    let width = args.get(2).map_or("1280", String::as_str).parse::<u32>()?;
    let height = args.get(3).map_or("720", String::as_str).parse::<u32>()?;
    let raw = std::fs::read_to_string(spec_path).context("reading stage spec")?;
    let stage = komyo::stage::Stage::from_json(&raw)?;
    let report = stage.inspect([width, height])?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    ensure!(!report.has_errors(), "stage report contains errors");
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn stage_camera(stage: &komyo::stage::Stage) -> komyo::render::Camera {
    use komyo::stage::CameraSpec;
    let light = stage.spec().light.as_u32();
    match stage.spec().camera {
        CameraSpec::Orbit {
            yaw_deg,
            pitch_deg,
            distance,
        } => komyo::render::Camera {
            yaw: yaw_deg.to_radians(),
            pitch: pitch_deg.to_radians(),
            distance,
            light,
            wireframe: false,
        },
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        } => komyo::render::Camera {
            yaw: yaw_deg.to_radians(),
            pitch: pitch_deg.to_radians(),
            distance: (0.79 / fill.clamp(0.1, 0.99)).clamp(0.05, 25.0),
            light,
            wireframe: false,
        },
        CameraSpec::LookAt { eye, target, .. } => {
            let delta = komyo::glam::Vec3::from_array(eye) - komyo::glam::Vec3::from_array(target);
            let len = delta.length();
            let (yaw, pitch) = if len > 1e-5 {
                let dir = delta / len;
                (dir.x.atan2(dir.z), dir.y.clamp(-1.0, 1.0).asin())
            } else {
                (0.31, 0.19)
            };
            komyo::render::Camera {
                yaw,
                pitch,
                distance: 1.0,
                light,
                wireframe: false,
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_stage_render(args: &[String]) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    let spec_path = args.get(1).context("missing stage spec JSON path")?;
    let output = args.get(2).context("missing output path")?;
    ensure!(
        !std::path::Path::new(output).exists(),
        "output already exists, choose another path"
    );
    let width = args.get(3).map_or("1280", String::as_str).parse::<u32>()?;
    let height = args.get(4).map_or("720", String::as_str).parse::<u32>()?;
    let raw = std::fs::read_to_string(spec_path).context("reading stage spec")?;
    let stage = komyo::stage::Stage::from_json(&raw)?;
    let scene = stage.to_scene()?;
    scene.validate()?;
    komyo::render::save_frame(
        scene,
        None,
        stage_camera(&stage),
        [width, height],
        0.0,
        std::path::Path::new(output),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn pack(
    input: &str,
    bytes: Option<&[u8]>,
    output: &str,
    web: &str,
    game: bool,
) -> anyhow::Result<()> {
    use base64::{Engine as _, engine::general_purpose::STANDARD as b64};
    use std::{fs, io::Write, path::Path};
    let web = Path::new(web);
    let (page, script, imports) = if game {
        ("hoshi.html", "hoshi.js", "Hoshi, Viewer")
    } else {
        ("index.html", "app.js", "Viewer")
    };
    let html = fs::read_to_string(web.join(page))?;
    let css = if game {
        String::new()
    } else {
        fs::read_to_string(web.join("style.css"))?
    };
    let app = fs::read_to_string(web.join(script))?;
    let notices = fs::read_to_string(web.join("pkg/THIRD_PARTY.txt"))?
        .replace('&', "&amp;")
        .replace('<', "&lt;");
    let html = html.replace(
        "</body>",
        &format!(r#"<template id="third-party-notices"><pre>{notices}</pre></template></body>"#),
    );
    let glue = fs::read_to_string(web.join("pkg/komyo.js"))?;
    let wasm = b64.encode(fs::read(web.join("pkg/komyo_bg.wasm"))?);
    let filename = Path::new(input)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    let name = serde_json::to_string(&filename)?.replace('<', "\\u003c");
    let bundle = bytes.map(|v| b64.encode(v)).unwrap_or_default();
    let boot = format!(
        r"globalThis.KOMYO_BUNDLE='{bundle}';globalThis.KOMYO_NAME={name};
const {{default:init,{imports}}}=await import('data:text/javascript;base64,{}');",
        b64.encode(glue)
    );
    let entry = app
        .replace(
            &format!("import init, {{ {imports} }} from './pkg/komyo.js';"),
            &boot,
        )
        .replace(
            "await init();",
            &format!(
                "await init({{module_or_path:Uint8Array.from(atob('{wasm}'),c=>c.charCodeAt(0))}});"
            ),
        );
    let html = html
        .replace(
            r#"<link rel="stylesheet" href="./style.css">"#,
            &format!("<style>{css}</style>"),
        )
        .replace(
            &format!(r#"<script type="module" src="./{script}"></script>"#),
            &format!(r#"<script type="module">{entry}</script>"#),
        );
    anyhow::ensure!(
        html.contains(&boot) && html.contains(&wasm) && html.contains(&css),
        "web template mismatch"
    );
    fs::File::create_new(output)?.write_all(html.as_bytes())?;
    println!("standalone {page} · {output}");
    Ok(())
}
#[cfg(target_arch = "wasm32")]
fn main() {}
