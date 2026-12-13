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
    match command {
        "pack-game" => {
            return pack(
                "hoshi",
                None,
                args.get(1).context("missing output path")?,
                args.get(2).map_or("web", String::as_str),
                true,
            );
        }
        "stage" => return run_stage(&args),
        "stage-render" => return run_stage_render(&args),
        "eval" => return run_eval(&args),
        "mcp" => return komyo::mcp::run_stdio_mcp(),
        "schema" => return run_schema(&args),
        "inspect" => return run_inspect(&args),
        "pathtrace" => return run_pathtrace(&args),
        "hdr-info" => return run_hdr_info(&args),
        "splat-info" => return run_splat_info(&args),
        "simplify" => return run_simplify(&args),
        "render" | "pack" => {}
        _ => {
            print_help();
            ensure!(
                matches!(command, "help" | "--help" | "-h"),
                "unknown command"
            );
            return Ok(());
        }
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
    print_scene_summary(&scene);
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
fn print_help() {
    println!(
        "Kōmyō · 光明\n  \
         komyo render <demo|input.glb> <output.png> [width height seconds light]\n  \
         komyo pathtrace <input.pipe|input.glb|input.obj|input.stl|input.ply|spec.json|demo> <output.png> [width height spp] [--hdr <file.hdr|file.exr>]\n  \
         komyo hdr-info <file.hdr|file.exr> [--json]\n  \
         komyo splat-info <file.splat|file.ply> [--json]\n  \
         komyo simplify <input.glb> <output.glb> [ratio]\n  \
         komyo inspect <input.glb|input.obj|input.stl|input.ply|spec.json|script.pipe> [--json] [--strict] [--topology] [--width W] [--height H]\n  \
         komyo eval <script.pipe|input.obj|input.stl|input.ply|-> [--script <src>] [--strict] [--out <file.glb|file.json|file.png>] [--width W] [--height H]\n  \
         komyo mcp\n  \
         komyo schema [pipe|mcp|json|gbnf]\n  \
         komyo stage <spec.json> [width height]\n  \
         komyo stage-render <spec.json> <output.png> [width height]\n  \
         komyo pack <demo|input.glb> <output.html> [web-directory]\n  \
         komyo pack-game <output.html> [web-directory]"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn print_scene_summary(scene: &komyo::Scene) {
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
}

#[cfg(not(target_arch = "wasm32"))]
fn run_schema(args: &[String]) -> anyhow::Result<()> {
    let kind = args.get(1).map_or("pipe", String::as_str);
    match kind {
        "pipe" => print!("{}", komyo::pipe::pipe_spec_compact()),
        "mcp" => println!(
            "{}",
            serde_json::to_string_pretty(&komyo::mcp::tools_list_value())?
        ),
        "json" => print!("{}", include_str!("../docs/stage-schema.json")),
        "gbnf" => print!("{}", include_str!("../docs/komyo-pipe.gbnf")),
        _ => anyhow::bail!("unknown schema '{kind}' (expected pipe, mcp, json, or gbnf)"),
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn lower_extension(path: &str) -> Option<String> {
    std::path::Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_file_with_dirs(path: &str, bytes: &[u8]) -> anyhow::Result<()> {
    use anyhow::Context;
    let out_path = std::path::Path::new(path);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating directory '{}'", parent.display()))?;
    }
    std::fs::write(out_path, bytes).with_context(|| format!("writing '{path}'"))
}

#[cfg(not(target_arch = "wasm32"))]
fn is_exr_input(path: Option<&str>, bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x76, 0x2f, 0x31, 0x01])
        || path
            .and_then(lower_extension)
            .is_some_and(|ext| ext == "exr")
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_hdr_auto(path: Option<&str>, bytes: &[u8]) -> anyhow::Result<komyo::hdr::HdrImage> {
    if is_exr_input(path, bytes) {
        komyo::hdr::decode_exr_hdr(bytes)
    } else {
        komyo::hdr::decode_rgbe_hdr(bytes)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_sibling_mtl_bytes(obj_path: &str, obj_bytes: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(obj_bytes).ok()?;
    let parent = std::path::Path::new(obj_path).parent()?;
    for line in text.lines() {
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = trimmed.strip_prefix("mtllib") {
            let name = rest.trim();
            if !name.is_empty()
                && let Ok(bytes) = std::fs::read(parent.join(name))
            {
                return Some(bytes);
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn load_scene_from_path(input: &str) -> anyhow::Result<komyo::Scene> {
    use anyhow::Context;
    if input == "demo" {
        return Ok(komyo::showcase());
    }
    let bytes = std::fs::read(input).with_context(|| format!("reading 3D asset '{input}'"))?;
    match lower_extension(input).as_deref() {
        Some("obj") => {
            let mtl = read_sibling_mtl_bytes(input, &bytes);
            komyo::assets::load_obj(&bytes, mtl.as_deref())
        }
        Some("stl") => komyo::assets::load_asset_by_format(&bytes, "stl"),
        Some("ply") => komyo::assets::load_asset_by_format(&bytes, "ply"),
        _ => komyo::from_glb(&bytes),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_asset_into_stage(stage: &mut komyo::stage::Stage, input: &str) -> anyhow::Result<String> {
    use anyhow::Context;
    let entity_id = std::path::Path::new(input)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("asset")
        .to_owned();
    let bytes = std::fs::read(input).with_context(|| format!("reading 3D asset '{input}'"))?;
    let ext = lower_extension(input);
    let fmt = match ext.as_deref() {
        Some(f @ ("obj" | "stl" | "ply" | "glb")) => f,
        _ if bytes.starts_with(b"glTF") => "glb",
        other => anyhow::bail!(
            "unsupported asset format '{}' for '{input}' (expected .glb, .obj, .stl, or .ply)",
            other.unwrap_or("none")
        ),
    };
    if fmt == "obj"
        && let Some(mtl) = read_sibling_mtl_bytes(input, &bytes)
    {
        let scene = komyo::assets::load_obj(&bytes, Some(&mtl))?;
        let glb = komyo::export_glb::export_scene_glb(&scene).map_err(|e| anyhow::anyhow!(e))?;
        stage.load_asset_bytes(&entity_id, &glb, "glb")?;
    } else {
        stage.load_asset_bytes(&entity_id, &bytes, fmt)?;
    }
    Ok(entity_id)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_splat_info(args: &[String]) -> anyhow::Result<()> {
    use anyhow::Context;
    let mut input: Option<String> = None;
    let mut json_out = false;
    for arg in args.iter().skip(1) {
        match arg.as_str() {
            "--json" => json_out = true,
            flag if flag.starts_with("--") => anyhow::bail!("unknown splat-info flag '{flag}'"),
            pos if input.is_none() => input = Some(pos.to_owned()),
            extra => anyhow::bail!("unexpected splat-info argument '{extra}'"),
        }
    }
    let path = input.context("missing input .splat or .ply file path")?;
    let bytes = std::fs::read(&path).with_context(|| format!("reading splat file '{path}'"))?;
    let is_ply = match lower_extension(&path).as_deref() {
        Some("ply") => true,
        Some("splat") => false,
        _ => bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n"),
    };
    let (cloud, fmt_label) = if is_ply {
        (komyo::SplatCloud::from_ply_bytes(&bytes)?, "ply")
    } else {
        (komyo::SplatCloud::from_splat_bytes(&bytes)?, "splat")
    };
    let info = cloud.info();

    if json_out {
        let payload = serde_json::json!({
            "path": path,
            "format": fmt_label,
            "count": info.count,
            "bounds_min": info.bounds_min,
            "bounds_max": info.bounds_max,
            "has_sh1": info.has_sh1,
            "memory_bytes": info.memory_bytes,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "splat-info {path} ({fmt_label}): {} splats, bounds=[{:.3},{:.3},{:.3}]..[{:.3},{:.3},{:.3}], sh1={}, memory={} bytes",
            info.count,
            info.bounds_min[0],
            info.bounds_min[1],
            info.bounds_min[2],
            info.bounds_max[0],
            info.bounds_max[1],
            info.bounds_max[2],
            info.has_sh1,
            info.memory_bytes,
        );
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::cast_precision_loss)]
fn run_hdr_info(args: &[String]) -> anyhow::Result<()> {
    use anyhow::Context;
    let mut input: Option<String> = None;
    let mut json_out = false;
    for arg in args.iter().skip(1) {
        match arg.as_str() {
            "--json" => json_out = true,
            flag if flag.starts_with("--") => anyhow::bail!("unknown hdr-info flag '{flag}'"),
            pos if input.is_none() => input = Some(pos.to_owned()),
            extra => anyhow::bail!("unexpected hdr-info argument '{extra}'"),
        }
    }
    let path = input.context("missing input .hdr or .exr file path")?;
    let bytes = std::fs::read(&path).with_context(|| format!("reading HDR '{path}'"))?;
    let img = decode_hdr_auto(Some(&path), &bytes)?;

    let mut min_lum = f32::INFINITY;
    let mut min_pos_lum = f32::INFINITY;
    let mut max_lum = 0.0_f32;
    let mut sum_lum = 0.0_f64;
    for &[r, g, b] in &img.rgb {
        let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
        if lum < min_lum {
            min_lum = lum;
        }
        if lum > 1e-9 && lum < min_pos_lum {
            min_pos_lum = lum;
        }
        if lum > max_lum {
            max_lum = lum;
        }
        sum_lum += f64::from(lum);
    }
    if !min_lum.is_finite() {
        min_lum = 0.0;
    }
    let mean_lum = if img.rgb.is_empty() {
        0.0_f64
    } else {
        sum_lum / (img.rgb.len() as f64)
    };
    let dynamic_range_stops = if max_lum > 0.0 && min_pos_lum.is_finite() && max_lum > min_pos_lum {
        (max_lum / min_pos_lum).log2()
    } else {
        0.0
    };

    if json_out {
        let payload = serde_json::json!({
            "path": path,
            "width": img.width,
            "height": img.height,
            "pixels": img.rgb.len(),
            "min_luminance": min_lum,
            "max_luminance": max_lum,
            "mean_luminance": mean_lum,
            "dynamic_range_stops": dynamic_range_stops,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "hdr-info {path}: {}x{} ({} px), min_lum={min_lum:.6}, max_lum={max_lum:.4}, dynamic_range={dynamic_range_stops:.2} stops",
            img.width,
            img.height,
            img.rgb.len()
        );
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn attach_hdr_to_scene(
    scene: &mut komyo::Scene,
    hdr_path: Option<&str>,
    hdr_bytes: &[u8],
) -> anyhow::Result<()> {
    let img = decode_hdr_auto(hdr_path, hdr_bytes)?;
    let (tex, sampler) = img.to_rgbm_texture_with_sampler();
    let idx = scene.push_texture_with_sampler(tex, sampler);
    scene.environment.hdr_env_texture = Some(idx);
    scene.environment.hdr_env_intensity = 1.0;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn attach_hdr_to_stage(
    stage: &mut komyo::stage::Stage,
    hdr_path: Option<&str>,
    hdr_bytes: &[u8],
) -> anyhow::Result<()> {
    if is_exr_input(hdr_path, hdr_bytes) {
        stage.load_exr_bytes(hdr_bytes, 1.0, 0.0)?;
    } else {
        stage.load_hdr_bytes(hdr_bytes, 1.0, 0.0)?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn run_pathtrace(args: &[String]) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use image::ImageEncoder;
    let mut positional: Vec<&str> = Vec::new();
    let mut hdr_path: Option<&str> = None;
    let mut idx = 1_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--hdr" => {
                idx += 1;
                hdr_path = Some(args.get(idx).context("missing --hdr file path")?.as_str());
            }
            flag if flag.starts_with("--") => anyhow::bail!("unknown pathtrace flag '{flag}'"),
            val => positional.push(val),
        }
        idx += 1;
    }

    let input = *positional
        .first()
        .context("missing input (input.pipe, input.glb, input.obj, input.stl, input.ply, spec.json, or demo)")?;
    let output = *positional.get(1).context("missing output PNG path")?;
    let width = positional.get(2).copied().unwrap_or("512").parse::<u32>()?;
    let height = positional.get(3).copied().unwrap_or("384").parse::<u32>()?;
    let spp = positional.get(4).copied().unwrap_or("16").parse::<u32>()?;
    ensure!(width > 0 && height > 0, "width and height must be positive");
    ensure!(spp > 0, "spp must be >= 1");

    let hdr_bytes = hdr_path
        .map(|path| std::fs::read(path).with_context(|| format!("reading HDR '{path}'")))
        .transpose()?;

    let ext = lower_extension(input);
    let result = if input == "demo" {
        let mut scene = komyo::showcase();
        if let Some(bytes) = hdr_bytes.as_deref() {
            attach_hdr_to_scene(&mut scene, hdr_path, bytes)?;
        }
        scene.validate()?;
        let cfg = komyo::PathTraceConfig::framed_for_scene(&scene, width, height, spp);
        komyo::pathtrace::render_pathtraced_scene(&scene, &cfg)?
    } else if matches!(ext.as_deref(), Some("pipe" | "kp")) {
        let raw =
            std::fs::read_to_string(input).with_context(|| format!("reading pipe '{input}'"))?;
        let mut stage = komyo::stage::Stage::new();
        komyo::pipe::eval_pipe(&mut stage, &raw)?;
        if let Some(bytes) = hdr_bytes.as_deref() {
            attach_hdr_to_stage(&mut stage, hdr_path, bytes)?;
        }
        stage.render_pathtraced(width, height, spp)?
    } else if ext.as_deref() == Some("json") {
        let raw =
            std::fs::read_to_string(input).with_context(|| format!("reading stage '{input}'"))?;
        let mut stage = komyo::stage::Stage::from_json(&raw)?;
        if let Some(bytes) = hdr_bytes.as_deref() {
            attach_hdr_to_stage(&mut stage, hdr_path, bytes)?;
        }
        stage.render_pathtraced(width, height, spp)?
    } else {
        let mut scene = load_scene_from_path(input)?;
        if let Some(hdr) = hdr_bytes.as_deref() {
            attach_hdr_to_scene(&mut scene, hdr_path, hdr)?;
        }
        scene.validate()?;
        let cfg = komyo::PathTraceConfig::framed_for_scene(&scene, width, height, spp);
        komyo::pathtrace::render_pathtraced_scene(&scene, &cfg)?
    };

    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(
            &result.rgba,
            result.width,
            result.height,
            image::ExtendedColorType::Rgba8,
        )
        .context("encoding pathtrace PNG")?;
    write_file_with_dirs(output, &png)?;
    println!(
        "pathtrace {output}: {}x{}, {} spp, {} rays, {} bytes",
        result.width,
        result.height,
        result.samples,
        result.rays_traced,
        png.len()
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn run_simplify(args: &[String]) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    let input = args.get(1).context("missing input GLB path")?;
    let output = args.get(2).context("missing output GLB path")?;
    let ratio = args.get(3).map_or("0.5", String::as_str).parse::<f32>()?;
    ensure!(
        ratio.is_finite() && (0.05..=1.0).contains(&ratio),
        "simplify ratio must be in [0.05, 1.0], got {ratio}"
    );

    let bytes = std::fs::read(input).with_context(|| format!("reading GLB '{input}'"))?;
    let mut scene = komyo::from_glb(&bytes)?;
    scene.validate()?;

    let count_tris = |s: &komyo::Scene| -> usize {
        s.instances
            .iter()
            .map(|i| s.geometries[i.geometry].indices.len() / 3)
            .sum()
    };
    let before_tris = count_tris(&scene);

    for geom in &mut scene.geometries {
        *geom = komyo::mesh_ops::simplify_mesh(geom, ratio)?;
    }
    scene.morph_targets.clear();
    scene.validate()?;

    let after_tris = count_tris(&scene);
    let out_bytes =
        komyo::export_glb::export_scene_glb(&scene).map_err(|err| anyhow::anyhow!(err))?;
    write_file_with_dirs(output, &out_bytes)?;
    println!(
        "simplify {input} -> {output}: {before_tris} -> {after_tris} triangles (ratio={ratio:.2}), {} bytes",
        out_bytes.len()
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn run_inspect(args: &[String]) -> anyhow::Result<()> {
    use anyhow::Context;
    let input = args.get(1).context(
        "missing path (input.glb, input.obj, input.stl, input.ply, spec.json, or script.pipe)",
    )?;
    let mut json_out = false;
    let mut strict = false;
    let mut topology = false;
    let mut width = 1280_u32;
    let mut height = 720_u32;

    let mut idx = 2_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--json" => json_out = true,
            "--strict" => strict = true,
            "--topology" => topology = true,
            "--width" => {
                idx += 1;
                width = args.get(idx).context("missing --width value")?.parse()?;
            }
            "--height" => {
                idx += 1;
                height = args.get(idx).context("missing --height value")?.parse()?;
            }
            other => anyhow::bail!("unknown inspect flag '{other}'"),
        }
        idx += 1;
    }

    let ext = lower_extension(input);
    if matches!(ext.as_deref(), Some("json" | "pipe" | "kp")) {
        return inspect_stage_input(
            input,
            ext.as_deref() == Some("json"),
            [width, height],
            strict,
            topology,
        );
    }
    if strict && input != "demo" {
        let mut stage = komyo::stage::Stage::new();
        load_asset_into_stage(&mut stage, input)?;
        return inspect_loaded_stage(&stage, [width, height], true, topology);
    }
    inspect_asset_input(input, json_out, topology)
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_loaded_stage(
    stage: &komyo::stage::Stage,
    viewport: [u32; 2],
    strict: bool,
    topology: bool,
) -> anyhow::Result<()> {
    use anyhow::ensure;
    let report = stage.inspect(viewport)?;
    let topo = if topology || strict {
        Some(collect_stage_topology(stage)?)
    } else {
        None
    };
    let oracle = strict.then(|| {
        komyo::oracle::evaluate_oracle(stage, None, &komyo::oracle::OracleConfig::default())
    });
    let payload = serde_json::json!({
        "report": report,
        "topology": topo,
        "oracle": oracle,
    });
    println!("{}", serde_json::to_string_pretty(&payload)?);
    if let Some(o) = &oracle {
        ensure!(o.pass, "strict oracle failed ({}/{})", o.passed, o.total);
    }
    ensure!(!report.has_errors(), "stage report contains errors");
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_stage_input(
    input: &str,
    is_json: bool,
    viewport: [u32; 2],
    strict: bool,
    topology: bool,
) -> anyhow::Result<()> {
    use anyhow::Context;
    let raw = std::fs::read_to_string(input).context("reading stage input")?;
    let stage = if is_json {
        komyo::stage::Stage::from_json(&raw)?
    } else {
        let mut s = komyo::stage::Stage::new();
        komyo::pipe::eval_pipe(&mut s, &raw)?;
        s
    };
    inspect_loaded_stage(&stage, viewport, strict, topology)
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_asset_input(input: &str, json_out: bool, topology: bool) -> anyhow::Result<()> {
    let scene = load_scene_from_path(input)?;
    scene.validate()?;
    if !json_out && !topology {
        print_scene_summary(&scene);
        return Ok(());
    }
    let triangles: usize = scene
        .instances
        .iter()
        .map(|i| scene.geometries[i.geometry].indices.len() / 3)
        .sum();
    let topo = topology.then(|| {
        scene
            .geometries
            .iter()
            .map(komyo::mesh_ops::check_manifold)
            .collect::<Vec<_>>()
    });
    let payload = serde_json::json!({
        "instances": scene.instances.len(),
        "geometries": scene.geometries.len(),
        "materials": scene.materials.len(),
        "textures": scene.textures.len(),
        "triangles": triangles,
        "warnings": scene.warnings,
        "topology": topo,
    });
    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_stage_topology(
    stage: &komyo::stage::Stage,
) -> anyhow::Result<Vec<(String, komyo::mesh_ops::TopologyReport)>> {
    let mut out = Vec::with_capacity(stage.spec().entities.len());
    for entity in &stage.spec().entities {
        let mesh = stage.entity_mesh(&entity.id)?;
        out.push((entity.id.clone(), komyo::mesh_ops::check_manifold(&mesh)));
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_eval(args: &[String]) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::io::Read;

    let mut source_arg: Option<String> = None;
    let mut inline_script: Option<String> = None;
    let mut strict = false;
    let mut out_path: Option<String> = None;
    let mut width = 1280_u32;
    let mut height = 720_u32;

    let mut idx = 1_usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--strict" => strict = true,
            "-e" | "--script" => {
                idx += 1;
                inline_script = Some(args.get(idx).context("missing --script value")?.clone());
            }
            "--out" => {
                idx += 1;
                out_path = Some(args.get(idx).context("missing --out path")?.clone());
            }
            "--width" => {
                idx += 1;
                width = args.get(idx).context("missing --width value")?.parse()?;
            }
            "--height" => {
                idx += 1;
                height = args.get(idx).context("missing --height value")?.parse()?;
            }
            arg if arg.starts_with("--") => anyhow::bail!("unknown eval flag '{arg}'"),
            pos if source_arg.is_none() => source_arg = Some(pos.to_owned()),
            extra => anyhow::bail!("unexpected eval argument '{extra}'"),
        }
        idx += 1;
    }

    let mut stage = komyo::stage::Stage::new();
    let pipe_report = if let Some(src) = inline_script {
        Some(komyo::pipe::eval_pipe(&mut stage, &src)?)
    } else {
        let path = source_arg.context(
            "missing Komyo-Pipe script, 3D asset (.obj/.stl/.ply/.glb), '-', or --script <src>",
        )?;
        if path != "-"
            && matches!(
                lower_extension(&path).as_deref(),
                Some("obj" | "stl" | "ply" | "glb")
            )
        {
            load_asset_into_stage(&mut stage, &path)?;
            None
        } else {
            let script = if path == "-" {
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                std::fs::read_to_string(&path).with_context(|| format!("reading '{path}'"))?
            };
            Some(komyo::pipe::eval_pipe(&mut stage, &script)?)
        }
    };
    let stage_report = stage.inspect([width, height])?;
    let oracle = strict.then(|| {
        komyo::oracle::evaluate_oracle(&stage, None, &komyo::oracle::OracleConfig::default())
    });

    let exported = if let Some(target) = &out_path {
        Some(export_eval_output(&stage, target, [width, height])?)
    } else {
        None
    };

    let pass = oracle
        .as_ref()
        .map_or(!stage_report.has_errors(), |o| o.pass);
    let summary = serde_json::json!({
        "ok": pass,
        "pipe": pipe_report,
        "report": stage_report,
        "oracle": oracle,
        "exported": exported,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    if let Some(o) = &oracle {
        ensure!(o.pass, "strict oracle failed ({}/{})", o.passed, o.total);
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn export_eval_output(
    stage: &komyo::stage::Stage,
    path: &str,
    viewport: [u32; 2],
) -> anyhow::Result<serde_json::Value> {
    match lower_extension(path).as_deref() {
        Some("glb") => {
            let scene = stage.to_scene()?;
            let bytes =
                komyo::export_glb::export_scene_glb(&scene).map_err(|e| anyhow::anyhow!(e))?;
            std::fs::write(path, &bytes)?;
            Ok(serde_json::json!({ "format": "glb", "path": path, "bytes": bytes.len() }))
        }
        Some("json") => {
            let json = stage.to_json()?;
            std::fs::write(path, json.as_bytes())?;
            Ok(serde_json::json!({ "format": "json", "path": path, "bytes": json.len() }))
        }
        Some("png") => {
            let scene = stage.to_scene()?;
            scene.validate()?;
            komyo::render::save_frame(
                scene,
                None,
                stage_camera(stage),
                viewport,
                0.0,
                std::path::Path::new(path),
            )?;
            let bytes = std::fs::metadata(path)?.len();
            Ok(serde_json::json!({ "format": "png", "path": path, "bytes": bytes }))
        }
        _ => anyhow::bail!(
            "unsupported --out extension for '{path}' (expected .glb, .json, or .png)"
        ),
    }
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
