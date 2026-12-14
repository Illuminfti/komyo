//! Zero-monomorphization wire-JSON decoders and writers for `core-webgl` and `streams`.
//!
//! Replaces `serde` + `serde_json` in the slim browser build (`--no-default-features --features core-webgl`)
//! while preserving exact field names, defaults, aliases, `deny_unknown_fields` checks, and wire
//! compatibility with `full` builds (verified by round-trip unit tests against `serde_json`).

#![allow(dead_code)]

use crate::SmallMap;

use anyhow::{Context, Result, bail};
use glam::Mat4;

#[cfg(feature = "glb-parse")]
use crate::DracoPrimitiveInfo;
use crate::mini_json::{JsonOut, JsonVal, json_err, parse};
use crate::{
    BlendFactor, BlendMode, BlendOp, CullMode, CustomBlend, CustomVertexAttr, DepthFunc,
    EnvironmentConfig, FogMode, FrontFace, InstanceState, LightKind, MToonParams, Material,
    MutationReceipt, RawShaderDesc, RenderGraphCommand, RenderGraphReceipt, RenderPassDesc,
    RenderTargetDesc, RenderTargetFormat, SamplerFilter, SamplerWrap, SceneLight, SceneMutation,
    ShaderHooks, SidecarSkinReceipt, SidecarSkinSpec, SkyMode, StencilFunc, StencilOp,
    StencilState, TextureBindingSource, TextureRef, TextureSampler, TonemapMode, UniformValue,
    VrmExpression, VrmLookAtConfig, VrmLookAtRangeMap,
};

fn opt_u32_arr<const N: usize>(v: &JsonVal, ctx: &str) -> Result<[u32; N]> {
    let arr = v.req_arr(ctx)?;
    if arr.len() != N {
        return Err(json_err("bad u32 array len for ", ctx));
    }
    let mut out = [0u32; N];
    for (dst, item) in out.iter_mut().zip(arr) {
        *dst = item.req_u32(ctx)?;
    }
    Ok(out)
}

pub(crate) fn parse_sampler_wrap(v: &JsonVal) -> Result<SamplerWrap> {
    match v.req_str("SamplerWrap")? {
        "repeat" | "Repeat" => Ok(SamplerWrap::Repeat),
        "clamp_to_edge" | "ClampToEdge" | "clamp" => Ok(SamplerWrap::ClampToEdge),
        "mirrored_repeat" | "MirroredRepeat" | "mirror" => Ok(SamplerWrap::MirroredRepeat),
        other => Err(json_err("unknown SamplerWrap: ", other)),
    }
}

pub(crate) fn parse_sampler_filter(v: &JsonVal) -> Result<SamplerFilter> {
    match v.req_str("SamplerFilter")? {
        "linear" | "Linear" => Ok(SamplerFilter::Linear),
        "nearest" | "Nearest" => Ok(SamplerFilter::Nearest),
        other => Err(json_err("unknown SamplerFilter: ", other)),
    }
}

#[inline(never)]
pub(crate) fn parse_texture_sampler_val(v: &JsonVal) -> Result<TextureSampler> {
    v.reject_unknown(
        &["wrap_u", "wrap_v", "filter", "is_hdr_rgbm", "mipmaps"],
        "TextureSampler",
    )?;
    let mut s = TextureSampler::default();
    if let Some(x) = v.get("wrap_u").filter(|x| !x.is_null()) {
        s.wrap_u = parse_sampler_wrap(x)?;
    }
    if let Some(x) = v.get("wrap_v").filter(|x| !x.is_null()) {
        s.wrap_v = parse_sampler_wrap(x)?;
    }
    if let Some(x) = v.get("filter").filter(|x| !x.is_null()) {
        s.filter = parse_sampler_filter(x)?;
    }
    v.set_bool("is_hdr_rgbm", &mut s.is_hdr_rgbm)?;
    v.set_bool("mipmaps", &mut s.mipmaps)?;
    Ok(s)
}

pub(crate) fn parse_texture_sampler(json: &str) -> Result<TextureSampler> {
    parse_texture_sampler_val(&parse(json)?)
}

#[inline(never)]
pub(crate) fn parse_texture_ref_val(v: &JsonVal) -> Result<TextureRef> {
    v.reject_unknown(&["texture", "offset", "scale", "rotation"], "TextureRef")?;
    let mut tr = TextureRef::default();
    v.set_usize("texture", &mut tr.texture)?;
    v.set_f32s("offset", &mut tr.offset)?;
    v.set_f32s("scale", &mut tr.scale)?;
    v.set_f32("rotation", &mut tr.rotation)?;
    Ok(tr)
}

fn parse_cull_mode(v: &JsonVal) -> Result<CullMode> {
    match v.req_str("CullMode")? {
        "back" | "Back" | "front_side" => Ok(CullMode::Back),
        "front" | "Front" | "back_side" => Ok(CullMode::Front),
        "none" | "None" | "double_side" => Ok(CullMode::None),
        other => Err(json_err("unknown CullMode: ", other)),
    }
}

fn parse_blend_factor(v: &JsonVal) -> Result<BlendFactor> {
    match v.req_str("BlendFactor")? {
        "zero" => Ok(BlendFactor::Zero),
        "one" => Ok(BlendFactor::One),
        "src_color" => Ok(BlendFactor::SrcColor),
        "one_minus_src_color" => Ok(BlendFactor::OneMinusSrcColor),
        "src_alpha" => Ok(BlendFactor::SrcAlpha),
        "one_minus_src_alpha" => Ok(BlendFactor::OneMinusSrcAlpha),
        "dst_alpha" => Ok(BlendFactor::DstAlpha),
        "one_minus_dst_alpha" => Ok(BlendFactor::OneMinusDstAlpha),
        "dst_color" => Ok(BlendFactor::DstColor),
        "one_minus_dst_color" => Ok(BlendFactor::OneMinusDstColor),
        other => Err(json_err("unknown BlendFactor: ", other)),
    }
}

fn parse_blend_op(v: &JsonVal) -> Result<BlendOp> {
    match v.req_str("BlendOp")? {
        "add" => Ok(BlendOp::Add),
        "subtract" => Ok(BlendOp::Subtract),
        "reverse_subtract" => Ok(BlendOp::ReverseSubtract),
        "min" => Ok(BlendOp::Min),
        "max" => Ok(BlendOp::Max),
        other => Err(json_err("unknown BlendOp: ", other)),
    }
}

fn parse_custom_blend(v: &JsonVal) -> Result<CustomBlend> {
    v.reject_unknown(
        &[
            "src_rgb",
            "dst_rgb",
            "op_rgb",
            "src_alpha",
            "dst_alpha",
            "op_alpha",
        ],
        "CustomBlend",
    )?;
    let mut b = CustomBlend::default();
    if let Some(x) = v.get("src_rgb").filter(|x| !x.is_null()) {
        b.src_rgb = parse_blend_factor(x)?;
    }
    if let Some(x) = v.get("dst_rgb").filter(|x| !x.is_null()) {
        b.dst_rgb = parse_blend_factor(x)?;
    }
    if let Some(x) = v.get("op_rgb").filter(|x| !x.is_null()) {
        b.op_rgb = parse_blend_op(x)?;
    }
    if let Some(x) = v.get("src_alpha").filter(|x| !x.is_null()) {
        b.src_alpha = parse_blend_factor(x)?;
    }
    if let Some(x) = v.get("dst_alpha").filter(|x| !x.is_null()) {
        b.dst_alpha = parse_blend_factor(x)?;
    }
    if let Some(x) = v.get("op_alpha").filter(|x| !x.is_null()) {
        b.op_alpha = parse_blend_op(x)?;
    }
    Ok(b)
}

pub(crate) fn parse_blend_mode(v: &JsonVal) -> Result<BlendMode> {
    if let Some(s) = v.as_str() {
        return match s {
            "opaque" => Ok(BlendMode::Opaque),
            "alpha" => Ok(BlendMode::Alpha),
            "additive" => Ok(BlendMode::Additive),
            "multiply" => Ok(BlendMode::Multiply),
            "premultiplied_alpha" => Ok(BlendMode::PremultipliedAlpha),
            other => Err(json_err("unknown BlendMode: ", other)),
        };
    }
    if let Some(c) = v.get("custom") {
        return Ok(BlendMode::Custom(parse_custom_blend(c)?));
    }
    bail!("expected BlendMode string or custom object")
}

fn parse_depth_func(v: &JsonVal) -> Result<DepthFunc> {
    match v.req_str("DepthFunc")? {
        "less" => Ok(DepthFunc::Less),
        "less_equal" => Ok(DepthFunc::LessEqual),
        "greater" => Ok(DepthFunc::Greater),
        "greater_equal" => Ok(DepthFunc::GreaterEqual),
        "equal" => Ok(DepthFunc::Equal),
        "not_equal" => Ok(DepthFunc::NotEqual),
        "always" => Ok(DepthFunc::Always),
        "never" => Ok(DepthFunc::Never),
        other => Err(json_err("unknown DepthFunc: ", other)),
    }
}

fn parse_stencil_func(v: &JsonVal) -> Result<StencilFunc> {
    match v.req_str("StencilFunc")? {
        "always" => Ok(StencilFunc::Always),
        "never" => Ok(StencilFunc::Never),
        "less" => Ok(StencilFunc::Less),
        "less_equal" => Ok(StencilFunc::LessEqual),
        "greater" => Ok(StencilFunc::Greater),
        "greater_equal" => Ok(StencilFunc::GreaterEqual),
        "equal" => Ok(StencilFunc::Equal),
        "not_equal" => Ok(StencilFunc::NotEqual),
        other => Err(json_err("unknown StencilFunc: ", other)),
    }
}

fn parse_stencil_op(v: &JsonVal) -> Result<StencilOp> {
    match v.req_str("StencilOp")? {
        "keep" => Ok(StencilOp::Keep),
        "zero" => Ok(StencilOp::Zero),
        "replace" => Ok(StencilOp::Replace),
        "increment" => Ok(StencilOp::Increment),
        "decrement" => Ok(StencilOp::Decrement),
        "invert" => Ok(StencilOp::Invert),
        "increment_wrap" => Ok(StencilOp::IncrementWrap),
        "decrement_wrap" => Ok(StencilOp::DecrementWrap),
        other => Err(json_err("unknown StencilOp: ", other)),
    }
}

#[inline(never)]
pub(crate) fn parse_stencil_state(v: &JsonVal) -> Result<StencilState> {
    v.reject_unknown(
        &[
            "func",
            "reference",
            "read_mask",
            "write_mask",
            "fail_op",
            "zfail_op",
            "zpass_op",
        ],
        "StencilState",
    )?;
    let mut s = StencilState::default();
    if let Some(x) = v.get("func").filter(|x| !x.is_null()) {
        s.func = parse_stencil_func(x)?;
    }
    v.set_i32("reference", &mut s.reference)?;
    v.set_u32("read_mask", &mut s.read_mask)?;
    v.set_u32("write_mask", &mut s.write_mask)?;
    if let Some(x) = v.get("fail_op").filter(|x| !x.is_null()) {
        s.fail_op = parse_stencil_op(x)?;
    }
    if let Some(x) = v.get("zfail_op").filter(|x| !x.is_null()) {
        s.zfail_op = parse_stencil_op(x)?;
    }
    if let Some(x) = v.get("zpass_op").filter(|x| !x.is_null()) {
        s.zpass_op = parse_stencil_op(x)?;
    }
    Ok(s)
}

#[inline(never)]
fn parse_mtoon_params(v: &JsonVal) -> Result<MToonParams> {
    v.reject_unknown(
        &[
            "shade_color",
            "shading_shift",
            "shading_toony",
            "rim_color",
            "rim_fresnel_power",
            "rim_lift",
            "matcap_factor",
            "outline_width",
            "outline_color",
            "outline_lighting_mix",
            "shade_multiply_texture",
            "matcap_texture",
        ],
        "MToonParams",
    )?;
    let mut m = MToonParams::default();
    v.set_f32s("shade_color", &mut m.shade_color)?;
    v.set_f32("shading_shift", &mut m.shading_shift)?;
    v.set_f32("shading_toony", &mut m.shading_toony)?;
    v.set_f32s("rim_color", &mut m.rim_color)?;
    v.set_f32("rim_fresnel_power", &mut m.rim_fresnel_power)?;
    v.set_f32("rim_lift", &mut m.rim_lift)?;
    v.set_f32s("matcap_factor", &mut m.matcap_factor)?;
    v.set_f32("outline_width", &mut m.outline_width)?;
    v.set_f32s("outline_color", &mut m.outline_color)?;
    v.set_f32("outline_lighting_mix", &mut m.outline_lighting_mix)?;
    if let Some(x) = v.get("shade_multiply_texture") {
        m.shade_multiply_texture = if x.is_null() {
            None
        } else {
            Some(parse_texture_ref_val(x)?)
        };
    }
    if let Some(x) = v.get("matcap_texture") {
        m.matcap_texture = if x.is_null() {
            None
        } else {
            Some(parse_texture_ref_val(x)?)
        };
    }
    Ok(m)
}

#[inline(never)]
fn opt_tex_ref(val: &JsonVal) -> Result<Option<TextureRef>> {
    if val.is_null() {
        Ok(None)
    } else {
        Ok(Some(parse_texture_ref_val(val)?))
    }
}

#[inline(never)]
fn opt_u32_v(val: &JsonVal, ctx: &str) -> Result<Option<u32>> {
    if val.is_null() {
        Ok(None)
    } else {
        Ok(Some(val.req_u32(ctx)?))
    }
}

#[inline(never)]
fn opt_usize_v(val: &JsonVal, ctx: &str) -> Result<Option<usize>> {
    if val.is_null() {
        Ok(None)
    } else {
        Ok(Some(val.req_usize(ctx)?))
    }
}

#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn patch_material_val(m: &mut Material, v: &JsonVal, deny_unknown: bool) -> Result<()> {
    for (k, val) in v.req_obj("Material")? {
        let ks = k.as_str();
        if let Some(dst) = match ks {
            "metallic" => Some(&mut m.metallic),
            "roughness" => Some(&mut m.roughness),
            "normal_scale" => Some(&mut m.normal_scale),
            "alpha_cutoff" => Some(&mut m.alpha_cutoff),
            "clearcoat" => Some(&mut m.clearcoat),
            "clearcoat_roughness" => Some(&mut m.clearcoat_roughness),
            "sheen_roughness" => Some(&mut m.sheen_roughness),
            "transmission" => Some(&mut m.transmission),
            "ior" => Some(&mut m.ior),
            "iridescence" => Some(&mut m.iridescence),
            "occlusion_strength" => Some(&mut m.occlusion_strength),
            "anisotropy" => Some(&mut m.anisotropy),
            "anisotropy_rotation" => Some(&mut m.anisotropy_rotation),
            "specular_intensity" => Some(&mut m.specular_intensity),
            "thickness" => Some(&mut m.thickness),
            "attenuation_distance" => Some(&mut m.attenuation_distance),
            "stylized_param" => Some(&mut m.stylized_param),
            "time_phase" => Some(&mut m.time_phase),
            _ => None,
        } {
            *dst = val.req_f32(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "emissive" => Some(&mut m.emissive),
            "sheen_color" => Some(&mut m.sheen_color),
            "specular_color" => Some(&mut m.specular_color),
            "attenuation_color" => Some(&mut m.attenuation_color),
            _ => None,
        } {
            *dst = val.req_f32_arr(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "base_map" => Some(&mut m.base_map),
            "normal_map" => Some(&mut m.normal_map),
            "mr_map" => Some(&mut m.mr_map),
            "emissive_map" => Some(&mut m.emissive_map),
            "occlusion" => Some(&mut m.occlusion),
            _ => None,
        } {
            *dst = opt_tex_ref(val)?;
            continue;
        }
        if let Some(dst) = match ks {
            "blend" => Some(&mut m.blend),
            "double_sided" => Some(&mut m.double_sided),
            "unlit" => Some(&mut m.unlit),
            "depth_test" => Some(&mut m.depth_test),
            "color_write" => Some(&mut m.color_write),
            _ => None,
        } {
            *dst = val.req_bool(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "custom_shader" => Some(&mut m.custom_shader),
            "raw_shader" => Some(&mut m.raw_shader),
            "custom_depth_shader" => Some(&mut m.custom_depth_shader),
            _ => None,
        } {
            *dst = opt_u32_v(val, ks)?;
            continue;
        }
        match ks {
            "name" => val.req_str(ks)?.clone_into(&mut m.name),
            "base_color" => m.base_color = val.req_f32_arr(ks)?,
            "stylized_mode" => m.stylized_mode = val.req_u8(ks)?,
            "custom_params" => m.custom_params = val.req_f32_arr(ks)?,
            "cull_mode" => m.cull_mode = parse_cull_mode(val)?,
            "blend_mode" => m.blend_mode = parse_blend_mode(val)?,
            "depth_write" => {
                m.depth_write = (!val.is_null()).then(|| val.req_bool(ks)).transpose()?;
            }
            "depth_func" => m.depth_func = parse_depth_func(val)?,
            "stencil" => {
                m.stencil = (!val.is_null())
                    .then(|| parse_stencil_state(val))
                    .transpose()?;
            }
            "polygon_offset" => {
                m.polygon_offset = (!val.is_null()).then(|| val.req_f32_arr(ks)).transpose()?;
            }
            "render_order" => m.render_order = val.req_i32(ks)?,
            "mtoon" => {
                m.mtoon = (!val.is_null())
                    .then(|| parse_mtoon_params(val))
                    .transpose()?;
            }
            other if deny_unknown => return Err(json_err("unknown Material field: ", other)),
            _ => {}
        }
    }
    Ok(())
}

pub(crate) fn parse_material_val(v: &JsonVal) -> Result<Material> {
    let mut m = Material::default();
    patch_material_val(&mut m, v, true)?;
    Ok(m)
}

pub(crate) fn patch_material_json(m: &mut Material, json: &str) -> Result<()> {
    patch_material_val(m, &parse(json)?, false)
}

#[inline(never)]
pub(crate) fn parse_instance_state_val(v: &JsonVal) -> Result<InstanceState> {
    v.reject_unknown(
        &["visible", "layer_mask", "render_order", "cast_shadow"],
        "InstanceState",
    )?;
    let mut st = InstanceState::default();
    v.set_bool("visible", &mut st.visible)?;
    v.set_u32("layer_mask", &mut st.layer_mask)?;
    v.set_opt_i32("render_order", &mut st.render_order)?;
    v.set_bool("cast_shadow", &mut st.cast_shadow)?;
    Ok(st)
}

pub(crate) fn parse_instance_state(json: &str) -> Result<InstanceState> {
    parse_instance_state_val(&parse(json)?)
}

fn parse_light_kind(v: &JsonVal) -> Result<LightKind> {
    match v.req_str("LightKind")? {
        "directional" | "Directional" | "dir" => Ok(LightKind::Directional),
        "point" | "Point" => Ok(LightKind::Point),
        "spot" | "Spot" => Ok(LightKind::Spot),
        "area" | "Area" | "rect_area" | "rect" => Ok(LightKind::Area),
        other => Err(json_err("unknown LightKind: ", other)),
    }
}

#[inline(never)]
fn parse_scene_light_val(v: &JsonVal) -> Result<SceneLight> {
    let mut l = SceneLight::default();
    for (k, val) in v.req_obj("SceneLight")? {
        let ks = k.as_str();
        if let Some(dst) = match ks {
            "intensity" => Some(&mut l.intensity),
            "range" => Some(&mut l.range),
            "inner_cone" => Some(&mut l.inner_cone),
            "outer_cone" => Some(&mut l.outer_cone),
            "area_width" => Some(&mut l.area_width),
            "area_height" => Some(&mut l.area_height),
            _ => None,
        } {
            *dst = val.req_f32(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "position" => Some(&mut l.position),
            "direction" => Some(&mut l.direction),
            "color" => Some(&mut l.color),
            "area_right" => Some(&mut l.area_right),
            "area_up" => Some(&mut l.area_up),
            _ => None,
        } {
            *dst = val.req_f32_arr(ks)?;
            continue;
        }
        match ks {
            "kind" => l.kind = parse_light_kind(val)?,
            other => return Err(json_err("unknown SceneLight field: ", other)),
        }
    }
    Ok(l)
}

#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn parse_environment(json: &str) -> Result<EnvironmentConfig> {
    let v = parse(json)?;
    let mut env = EnvironmentConfig::default();
    for (k, val) in v.req_obj("EnvironmentConfig")? {
        let ks = k.as_str();
        if let Some(dst) = match ks {
            "ambient_intensity" => Some(&mut env.ambient_intensity),
            "ibl_intensity" => Some(&mut env.ibl_intensity),
            "fog_near" => Some(&mut env.fog_near),
            "fog_far" => Some(&mut env.fog_far),
            "fog_density" => Some(&mut env.fog_density),
            "fog_height_falloff" => Some(&mut env.fog_height_falloff),
            "bloom_intensity" => Some(&mut env.bloom_intensity),
            "bloom_threshold" => Some(&mut env.bloom_threshold),
            "bloom_radius" => Some(&mut env.bloom_radius),
            "exposure" => Some(&mut env.exposure),
            "vignette" => Some(&mut env.vignette),
            "chromatic_aberration" => Some(&mut env.chromatic_aberration),
            "ssao_intensity" => Some(&mut env.ssao_intensity),
            "ssao_radius" => Some(&mut env.ssao_radius),
            "dof_focus" => Some(&mut env.dof_focus),
            "dof_aperture" => Some(&mut env.dof_aperture),
            "dof_max_blur" => Some(&mut env.dof_max_blur),
            "shadow_softness" => Some(&mut env.shadow_softness),
            "saturation" => Some(&mut env.saturation),
            "contrast" => Some(&mut env.contrast),
            "temperature" => Some(&mut env.temperature),
            "hdr_env_intensity" => Some(&mut env.hdr_env_intensity),
            "hdr_env_rotation" => Some(&mut env.hdr_env_rotation),
            "ssr_intensity" => Some(&mut env.ssr_intensity),
            _ => None,
        } {
            *dst = val.req_f32(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "ambient_sky" => Some(&mut env.ambient_sky),
            "ambient_ground" => Some(&mut env.ambient_ground),
            "fog_color" => Some(&mut env.fog_color),
            "sky_color" => Some(&mut env.sky_color),
            "sun_direction" => Some(&mut env.sun_direction),
            _ => None,
        } {
            *dst = val.req_f32_arr(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "fxaa" => Some(&mut env.fxaa),
            "oit_enabled" => Some(&mut env.oit_enabled),
            "shadow_auto_update" => Some(&mut env.shadow_auto_update),
            "shadow_needs_update" => Some(&mut env.shadow_needs_update),
            "pmrem_bake" => Some(&mut env.pmrem_bake),
            _ => None,
        } {
            *dst = val.req_bool(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "ibl_preset" => Some(&mut env.ibl_preset),
            "shadow_cascades" => Some(&mut env.shadow_cascades),
            "bloom_mip_levels" => Some(&mut env.bloom_mip_levels),
            _ => None,
        } {
            *dst = val.req_u8(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "shadow_map_size" => Some(&mut env.shadow_map_size),
            "ssr_max_steps" => Some(&mut env.ssr_max_steps),
            "active_layer_mask" => Some(&mut env.active_layer_mask),
            _ => None,
        } {
            *dst = val.req_u32(ks)?;
            continue;
        }
        if let Some(dst) = match ks {
            "hdr_env_texture" => Some(&mut env.hdr_env_texture),
            "override_material" => Some(&mut env.override_material),
            _ => None,
        } {
            *dst = opt_usize_v(val, ks)?;
            continue;
        }
        match ks {
            "lights" => {
                let mut lights = Vec::new();
                for item in val.req_arr(ks)? {
                    lights.push(parse_scene_light_val(item)?);
                }
                env.lights = lights;
            }
            "fog_mode" => {
                env.fog_mode = match val.req_str(ks)? {
                    "none" | "None" => FogMode::None,
                    "linear" | "Linear" => FogMode::Linear,
                    "exp2" | "Exp2" => FogMode::Exp2,
                    other => return Err(json_err("unknown FogMode: ", other)),
                };
            }
            "sky_mode" => {
                env.sky_mode = match val.req_str(ks)? {
                    "backdrop" | "Backdrop" | "studio" => SkyMode::Backdrop,
                    "atmospheric" | "Atmospheric" => SkyMode::Atmospheric,
                    "sunset" | "Sunset" => SkyMode::Sunset,
                    "night_stars" | "NightStars" | "night" => SkyMode::NightStars,
                    "solid" | "Solid" => SkyMode::Solid,
                    other => return Err(json_err("unknown SkyMode: ", other)),
                };
            }
            "tonemap" => {
                env.tonemap = match val.req_str(ks)? {
                    "aces" | "Aces" | "ACES" => TonemapMode::Aces,
                    "agx" | "AgX" | "ag_x" | "AGX" => TonemapMode::AgX,
                    "neutral" | "Neutral" | "pbr_neutral" => TonemapMode::Neutral,
                    "reinhard" | "Reinhard" => TonemapMode::Reinhard,
                    other => return Err(json_err("unknown TonemapMode: ", other)),
                };
            }
            "clip_planes" => {
                let mut planes = Vec::new();
                for p in val.req_arr(ks)? {
                    planes.push(p.req_f32_arr(ks)?);
                }
                env.clip_planes = planes;
            }
            "spot_shadow_index" => {
                env.spot_shadow_index = (!val.is_null()).then(|| val.req_u8(ks)).transpose()?;
            }
            "point_shadow_index" => env.point_shadow_index = opt_u32_v(val, ks)?,
            "shadow_bounds" => {
                env.shadow_bounds = (!val.is_null()).then(|| val.req_f32_arr(ks)).transpose()?;
            }
            other => return Err(json_err("unknown EnvironmentConfig field: ", other)),
        }
    }
    Ok(env)
}

pub(crate) fn parse_uniform_value_val(v: &JsonVal) -> Result<UniformValue> {
    let _ = v.req_obj("UniformValue")?;
    let kind = v
        .get("type")
        .context("UniformValue missing 'type'")?
        .req_str("UniformValue.type")?;
    let val = v.get("value").context("UniformValue missing 'value'")?;
    match kind {
        "float" => Ok(UniformValue::Float(val.req_f32("float uniform")?)),
        "int" => Ok(UniformValue::Int(val.req_i32("int uniform")?)),
        "vec2" => Ok(UniformValue::Vec2(val.req_f32_arr("vec2 uniform")?)),
        "vec3" => Ok(UniformValue::Vec3(val.req_f32_arr("vec3 uniform")?)),
        "vec4" => Ok(UniformValue::Vec4(val.req_f32_arr("vec4 uniform")?)),
        "mat4" => {
            let arr = val.req_arr("mat4 uniform")?;
            if arr.len() == 4 && arr[0].as_arr().is_some() {
                let mut cols = [[0.0_f32; 4]; 4];
                for (dst, c) in cols.iter_mut().zip(arr) {
                    *dst = c.req_f32_arr("mat4 column")?;
                }
                Ok(UniformValue::Mat4(cols))
            } else {
                let flat: [f32; 16] = val.req_f32_arr("mat4 flat uniform")?;
                Ok(UniformValue::Mat4([
                    [flat[0], flat[1], flat[2], flat[3]],
                    [flat[4], flat[5], flat[6], flat[7]],
                    [flat[8], flat[9], flat[10], flat[11]],
                    [flat[12], flat[13], flat[14], flat[15]],
                ]))
            }
        }
        "float_array" => Ok(UniformValue::FloatArray(val.req_vec_f32("float_array")?)),
        "vec4_array" => {
            let arr = val.req_arr("vec4_array")?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(item.req_f32_arr("vec4_array item")?);
            }
            Ok(UniformValue::Vec4Array(out))
        }
        other => Err(json_err("unknown UniformValue type: ", other)),
    }
}

pub(crate) fn parse_uniforms_map_val(v: &JsonVal) -> Result<SmallMap<String, UniformValue>> {
    let mut out = SmallMap::new();
    for (k, val) in v.req_obj("uniforms")? {
        out.insert(k.clone(), parse_uniform_value_val(val)?);
    }
    Ok(out)
}

pub(crate) fn parse_uniforms_map(json: &str) -> Result<SmallMap<String, UniformValue>> {
    parse_uniforms_map_val(&parse(json)?)
}

pub(crate) fn parse_texture_binding_val(v: &JsonVal) -> Result<TextureBindingSource> {
    let _ = v.req_obj("TextureBindingSource")?;
    let kind = v
        .get("kind")
        .context("TextureBindingSource missing 'kind'")?
        .req_str("TextureBindingSource.kind")?;
    let req_idx = |k: &str| -> Result<usize> { v.f_usize(k) };
    match kind {
        "scene2_d" | "scene_2d" => Ok(TextureBindingSource::Scene2D(req_idx("index")?)),
        "scene3_d" | "scene_3d" => Ok(TextureBindingSource::Scene3D(req_idx("index")?)),
        "render_target_color" => Ok(TextureBindingSource::RenderTargetColor(req_idx("index")?)),
        "render_target_attachment" => {
            let target = v
                .get("target")
                .or_else(|| v.get("index"))
                .context("render_target_attachment missing target")?
                .req_usize("target")?;
            let attachment = v.get("attachment").and_then(JsonVal::as_usize).unwrap_or(0);
            Ok(TextureBindingSource::RenderTargetAttachment { target, attachment })
        }
        "render_target_depth" => Ok(TextureBindingSource::RenderTargetDepth(req_idx("index")?)),
        "scene_color" => Ok(TextureBindingSource::SceneColor),
        "scene_depth" => Ok(TextureBindingSource::SceneDepth),
        "engine_shadow_map" => Ok(TextureBindingSource::EngineShadowMap),
        "engine_env_ibl" => Ok(TextureBindingSource::EngineEnvIbl),
        "engine_point_shadow" => Ok(TextureBindingSource::EnginePointShadow),
        other => Err(json_err("unknown texture binding kind: ", other)),
    }
}

fn parse_textures_map_val(v: &JsonVal) -> Result<SmallMap<String, TextureBindingSource>> {
    let mut out = SmallMap::new();
    for (k, val) in v.req_obj("textures")? {
        out.insert(k.clone(), parse_texture_binding_val(val)?);
    }
    Ok(out)
}

#[inline(never)]
fn parse_shader_hooks_val(v: &JsonVal) -> Result<ShaderHooks> {
    v.reject_unknown(
        &[
            "vertex_pars",
            "vertex_transform",
            "fragment_pars",
            "fragment_surface",
            "fragment_lighting",
            "fragment_output",
        ],
        "ShaderHooks",
    )?;
    let mut h = ShaderHooks::default();
    v.set_str("vertex_pars", &mut h.vertex_pars)?;
    v.set_str("vertex_transform", &mut h.vertex_transform)?;
    v.set_str("fragment_pars", &mut h.fragment_pars)?;
    v.set_str("fragment_surface", &mut h.fragment_surface)?;
    v.set_str("fragment_lighting", &mut h.fragment_lighting)?;
    v.set_str("fragment_output", &mut h.fragment_output)?;
    Ok(h)
}

#[inline(never)]
pub(crate) fn parse_raw_shader_desc(json: &str) -> Result<RawShaderDesc> {
    let v = parse(json)?;
    v.reject_unknown(
        &[
            "name",
            "glsl_vs",
            "glsl_fs",
            "wgsl",
            "base_material",
            "hooks",
            "uniforms",
            "textures",
            "custom_attrs",
            "supports_skinning",
            "supports_morph",
        ],
        "RawShaderDesc",
    )?;
    let mut d = RawShaderDesc::default();
    v.set_str("name", &mut d.name)?;
    v.set_str("glsl_vs", &mut d.glsl_vs)?;
    v.set_str("glsl_fs", &mut d.glsl_fs)?;
    v.set_opt_str("wgsl", &mut d.wgsl)?;
    v.set_opt_str("base_material", &mut d.base_material)?;
    if let Some(x) = v.get("hooks").filter(|x| !x.is_null()) {
        d.hooks = Some(parse_shader_hooks_val(x)?);
    }
    if let Some(x) = v.get("uniforms").filter(|x| !x.is_null()) {
        d.uniforms = parse_uniforms_map_val(x)?;
    }
    if let Some(x) = v.get("textures").filter(|x| !x.is_null()) {
        d.textures = parse_textures_map_val(x)?;
    }
    if let Some(x) = v.get("custom_attrs").filter(|x| !x.is_null()) {
        d.custom_attrs = x.req_vec_string("custom_attrs")?;
    }
    v.set_bool("supports_skinning", &mut d.supports_skinning)?;
    v.set_bool("supports_morph", &mut d.supports_morph)?;
    Ok(d)
}

fn parse_rt_format(v: &JsonVal) -> Result<RenderTargetFormat> {
    match v.req_str("RenderTargetFormat")? {
        "rgba8_unorm" => Ok(RenderTargetFormat::Rgba8Unorm),
        "rgba16_float" => Ok(RenderTargetFormat::Rgba16Float),
        "rg32_float" => Ok(RenderTargetFormat::Rg32Float),
        "r8_unorm" => Ok(RenderTargetFormat::R8Unorm),
        "r16_float" => Ok(RenderTargetFormat::R16Float),
        "rg16_float" => Ok(RenderTargetFormat::Rg16Float),
        "rgba32_uint" => Ok(RenderTargetFormat::Rgba32Uint),
        other => Err(json_err("unknown RenderTargetFormat: ", other)),
    }
}

fn parse_front_face(v: &JsonVal) -> Result<FrontFace> {
    match v.req_str("FrontFace")? {
        "ccw" => Ok(FrontFace::Ccw),
        "cw" => Ok(FrontFace::Cw),
        other => Err(json_err("unknown FrontFace: ", other)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn parse_render_graph_cmd_val(v: &JsonVal) -> Result<RenderGraphCommand> {
    let _ = v.req_obj("RenderGraphCommand")?;
    let op = v.field("op")?.req_str("op")?;
    match op {
        "create_target" => {
            let mut d = RenderTargetDesc::default();
            v.set_u32("width", &mut d.width)?;
            v.set_u32("height", &mut d.height)?;
            if let Some(x) = v.get("format").filter(|x| !x.is_null()) {
                d.format = parse_rt_format(x)?;
            }
            v.set_bool("depth", &mut d.depth)?;
            v.set_u32("samples", &mut d.samples)?;
            v.set_bool("stencil", &mut d.stencil)?;
            v.set_bool("mipmaps", &mut d.mipmaps)?;
            if let Some(x) = v.get("color_attachments").filter(|x| !x.is_null()) {
                let mut fmts = Vec::new();
                for f in x.req_arr("color_attachments")? {
                    fmts.push(parse_rt_format(f)?);
                }
                d.color_attachments = fmts;
            }
            v.set_bool("auto_resize", &mut d.auto_resize)?;
            if let Some(x) = v.get("scale_percent").filter(|x| !x.is_null()) {
                let sp = x.req_u32("scale_percent")?;
                d.scale_percent = u16::try_from(sp).context("scale_percent overflow")?;
            }
            Ok(RenderGraphCommand::CreateTarget(d))
        }
        "resize_target" => Ok(RenderGraphCommand::ResizeTarget {
            id: v.f_usize("id")?,
            width: v.f_u32("width")?,
            height: v.f_u32("height")?,
        }),
        "destroy_target" => Ok(RenderGraphCommand::DestroyTarget {
            id: v.f_usize("id")?,
        }),
        "render_pass" => {
            let mut d = RenderPassDesc::default();
            v.set_opt_usize("target", &mut d.target)?;
            v.opt_f32_arr("clear_color", &mut d.clear_color)?;
            v.set_opt_f32("clear_depth", &mut d.clear_depth)?;
            v.set_opt_i32("clear_stencil", &mut d.clear_stencil)?;
            v.set_opt_bool("color_write", &mut d.color_write)?;
            if let Some(x) = v.get("stencil") {
                d.stencil = if x.is_null() {
                    None
                } else {
                    Some(parse_stencil_state(x)?)
                };
            }
            v.opt_u32_arr4("viewport", &mut d.viewport)?;
            v.opt_u32_arr4("scissor", &mut d.scissor)?;
            v.set_opt_u32("layer_mask", &mut d.layer_mask)?;
            v.set_opt_usize("override_material", &mut d.override_material)?;
            v.opt_f32_arr("view", &mut d.view)?;
            if let Some(x) = v.get("front_face") {
                d.front_face = if x.is_null() {
                    None
                } else {
                    Some(parse_front_face(x)?)
                };
            }
            if let Some(x) = v.get("clip_planes") {
                d.clip_planes = if x.is_null() {
                    None
                } else {
                    let mut planes = Vec::new();
                    for p in x.req_arr("clip_planes")? {
                        planes.push(p.req_f32_arr("clip_plane")?);
                    }
                    Some(planes)
                };
            }
            v.set_f32("seconds", &mut d.seconds)?;
            v.set_u32("light", &mut d.light)?;
            v.set_bool("wireframe", &mut d.wireframe)?;
            Ok(RenderGraphCommand::RenderPass(Box::new(d)))
        }
        "blit_post_pass" => {
            let mut d = crate::BlitPostPassDesc::default();
            v.set_opt_usize("target", &mut d.target)?;
            d.shader_slot = v.f_usize("shader_slot")?;
            v.opt_f32_arr("clear_color", &mut d.clear_color)?;
            if let Some(x) = v.get("blend_mode").filter(|x| !x.is_null()) {
                d.blend_mode = parse_blend_mode(x)?;
            }
            v.set_opt_bool("color_write", &mut d.color_write)?;
            if let Some(x) = v.get("stencil") {
                d.stencil = if x.is_null() {
                    None
                } else {
                    Some(parse_stencil_state(x)?)
                };
            }
            v.opt_u32_arr4("viewport", &mut d.viewport)?;
            v.opt_u32_arr4("scissor", &mut d.scissor)?;
            if let Some(x) = v.get("textures").filter(|x| !x.is_null()) {
                d.textures = parse_textures_map_val(x)?;
            }
            if let Some(x) = v.get("uniforms").filter(|x| !x.is_null()) {
                d.uniforms = parse_uniforms_map_val(x)?;
            }
            Ok(RenderGraphCommand::BlitPostPass(Box::new(d)))
        }
        "generate_mipmap" => {
            let mut attachment = None;
            v.set_opt_usize("attachment", &mut attachment)?;
            Ok(RenderGraphCommand::GenerateMipmap {
                target: v.f_usize("target")?,
                attachment,
            })
        }
        "read_pixels" => {
            let mut target = None;
            let mut attachment = None;
            v.set_opt_usize("target", &mut target)?;
            v.set_opt_usize("attachment", &mut attachment)?;
            Ok(RenderGraphCommand::ReadPixels {
                target,
                attachment,
                x: v.get("x").and_then(JsonVal::as_u32).unwrap_or(0),
                y: v.get("y").and_then(JsonVal::as_u32).unwrap_or(0),
                width: v.f_u32("width")?,
                height: v.f_u32("height")?,
            })
        }
        "execute" => {
            let mut commands = Vec::new();
            for c in v.field("commands")?.req_arr("commands")? {
                commands.push(parse_render_graph_cmd_val(c)?);
            }
            Ok(RenderGraphCommand::Execute { commands })
        }
        "define_graph" => {
            let id = v.f_usize("id")?;
            let mut commands = Vec::new();
            for c in v.field("commands")?.req_arr("commands")? {
                commands.push(parse_render_graph_cmd_val(c)?);
            }
            Ok(RenderGraphCommand::DefineGraph { id, commands })
        }
        "run_graph" => {
            let mut seconds = None;
            let mut view = None;
            v.set_opt_f32("seconds", &mut seconds)?;
            v.opt_f32_arr("view", &mut view)?;
            Ok(RenderGraphCommand::RunGraph {
                id: v.f_usize("id")?,
                seconds,
                view,
            })
        }
        other => Err(json_err("unknown render graph op: ", other)),
    }
}

pub(crate) fn parse_render_graph_cmd(json: &str) -> Result<RenderGraphCommand> {
    parse_render_graph_cmd_val(&parse(json)?)
}

fn parse_custom_vertex_attr_val(v: &JsonVal) -> Result<CustomVertexAttr> {
    let _ = v.req_obj("CustomVertexAttr")?;
    let name = v
        .get("name")
        .context("CustomVertexAttr missing name")?
        .req_str("CustomVertexAttr.name")?
        .to_owned();
    let arr = v
        .get("data")
        .context("CustomVertexAttr missing data")?
        .req_arr("CustomVertexAttr.data")?;
    let mut data = Vec::with_capacity(arr.len());
    for item in arr {
        data.push(item.req_f32_arr("CustomVertexAttr.data item")?);
    }
    let divisor = v.get("divisor").and_then(JsonVal::as_u32).unwrap_or(0);
    Ok(CustomVertexAttr {
        name,
        data,
        divisor,
    })
}

#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn parse_scene_mutations(json: &str) -> Result<Vec<SceneMutation>> {
    let root = parse(json)?;
    let arr = root.req_arr("SceneMutation[]")?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let _ = v.req_obj("SceneMutation")?;
        let op = v.field("op")?.req_str("op")?;
        let m = match op {
            "add_material" => SceneMutation::AddMaterial {
                material: Box::new(parse_material_val(v.field("material")?)?),
            },
            "add_geometry" => SceneMutation::AddGeometry {
                vertices: v.field("vertices")?.req_vec_f32("vertices")?,
                indices: v.field("indices")?.req_vec_u32("indices")?,
            },
            "add_instance" => {
                let mut tf = None;
                v.opt_f32_arr("transform", &mut tf)?;
                SceneMutation::AddInstance {
                    geometry: v.f_usize("geometry")?,
                    material: v.f_usize("material")?,
                    transform: tf.unwrap_or_else(|| Mat4::IDENTITY.to_cols_array()),
                    state: v
                        .get("state")
                        .filter(|x| !x.is_null())
                        .map(parse_instance_state_val)
                        .transpose()?,
                }
            }
            "remove_instance" => SceneMutation::RemoveInstance {
                index: v.f_usize("index")?,
            },
            "set_instance_material" => SceneMutation::SetInstanceMaterial {
                index: v.f_usize("index")?,
                material: v.f_usize("material")?,
            },
            "set_instance_visible" => SceneMutation::SetInstanceVisible {
                index: v.f_usize("index")?,
                visible: v.f_bool("visible")?,
            },
            "set_instance_state" => SceneMutation::SetInstanceState {
                index: v.f_usize("index")?,
                state: parse_instance_state_val(v.field("state")?)?,
            },
            "set_instance_range_visible" => SceneMutation::SetInstanceRangeVisible {
                start: v.f_usize("start")?,
                count: v.f_usize("count")?,
                active_count: v.f_usize("active_count")?,
            },
            "set_geometry_custom_attr" => SceneMutation::SetGeometryCustomAttr {
                geometry: v.f_usize("geometry")?,
                slot: v.f_usize("slot")?,
                attr: parse_custom_vertex_attr_val(v.field("attr")?)?,
            },
            "set_geometry_draw_range" => SceneMutation::SetGeometryDrawRange {
                geometry: v.f_usize("geometry")?,
                start: v.get("start").and_then(JsonVal::as_usize).unwrap_or(0),
                count: v.f_usize("count")?,
            },
            "update_geometry_indices" => SceneMutation::UpdateGeometryIndices {
                geometry: v.f_usize("geometry")?,
                offset: v.get("offset").and_then(JsonVal::as_usize).unwrap_or(0),
                indices: v.field("indices")?.req_vec_u32("indices")?,
            },
            "update_geometry_pos_normal" => SceneMutation::UpdateGeometryPosNormal {
                geometry: v.f_usize("geometry")?,
                vertex_offset: v
                    .get("vertex_offset")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(0),
                data: v.field("data")?.req_vec_f32("data")?,
            },
            "query_bone_worlds" => SceneMutation::QueryBoneWorlds {
                actor_id: v.f_usize("actor_id")?,
                nodes: v
                    .get("nodes")
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_vec_usize("nodes"))
                    .transpose()?
                    .unwrap_or_default(),
            },
            "attach_instance_to_bone" => SceneMutation::AttachInstanceToBone {
                instance: v.f_usize("instance")?,
                actor_id: v.f_usize("actor_id")?,
                node: v.f_usize("node")?,
                offset: v
                    .get("bone_offset")
                    .or_else(|| v.get("transform"))
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_f32_arr("bone_offset"))
                    .transpose()?,
            },
            "detach_instance_from_bone" => SceneMutation::DetachInstanceFromBone {
                instance: v.f_usize("instance")?,
            },
            other => return Err(json_err("unknown scene mutation op: ", other)),
        };
        out.push(m);
    }
    Ok(out)
}

#[inline(never)]
pub(crate) fn parse_sidecar_skin_spec(json: &str) -> Result<SidecarSkinSpec> {
    let v = parse(json)?;
    v.reject_unknown(
        &[
            "material",
            "actor_id",
            "skin_id",
            "joint_nodes",
            "inverse_bind_matrices",
            "joint_count",
            "transform",
            "state",
        ],
        "SidecarSkinSpec",
    )?;
    let mut s = SidecarSkinSpec::default();
    v.set_usize("material", &mut s.material)?;
    v.set_opt_usize("actor_id", &mut s.actor_id)?;
    v.set_opt_usize("skin_id", &mut s.skin_id)?;
    if let Some(x) = v.get("joint_nodes").filter(|x| !x.is_null()) {
        s.joint_nodes = x.req_vec_usize("joint_nodes")?;
    }
    if let Some(x) = v.get("inverse_bind_matrices").filter(|x| !x.is_null()) {
        s.inverse_bind_matrices = x.req_vec_f32("inverse_bind_matrices")?;
    }
    v.set_opt_usize("joint_count", &mut s.joint_count)?;
    v.opt_f32_arr("transform", &mut s.transform)?;
    if let Some(x) = v.get("state").filter(|x| !x.is_null()) {
        s.state = Some(parse_instance_state_val(x)?);
    }
    Ok(s)
}

// ---------------------------------------------------------------------------
// Compact JSON Serializers (zero serde / zero core::fmt::float bloat)
// ---------------------------------------------------------------------------

#[inline(never)]
pub(crate) fn write_mutation_receipt(r: &MutationReceipt) -> String {
    let mut w = JsonOut::new();
    w.begin_obj();
    w.key("geometry_ids");
    w.begin_arr();
    for &id in &r.geometry_ids {
        w.usize_val(id);
    }
    w.end_arr();
    w.key("material_ids");
    w.begin_arr();
    for &id in &r.material_ids {
        w.usize_val(id);
    }
    w.end_arr();
    w.key("instance_ids");
    w.begin_arr();
    for &id in &r.instance_ids {
        w.usize_val(id);
    }
    w.end_arr();
    if !r.bone_worlds.is_empty() {
        w.key("bone_worlds");
        w.begin_arr();
        for mat in &r.bone_worlds {
            w.begin_arr();
            for &f in mat {
                w.f32_val(f);
            }
            w.end_arr();
        }
        w.end_arr();
    }
    w.end_obj();
    w.finish()
}

pub(crate) fn write_sidecar_receipt(r: &SidecarSkinReceipt) -> String {
    let mut w = JsonOut::new();
    w.begin_obj();
    w.key("geometry_id");
    w.usize_val(r.geometry_id);
    w.key("instance_id");
    w.usize_val(r.instance_id);
    w.key("skin_id");
    match r.skin_id {
        Some(id) => w.usize_val(id),
        None => w.null_val(),
    }
    w.end_obj();
    w.finish()
}

pub(crate) fn write_render_graph_receipt(r: &RenderGraphReceipt) -> String {
    let mut w = JsonOut::new();
    w.begin_obj();
    w.key("created_targets");
    w.begin_arr();
    for &id in &r.created_targets {
        w.usize_val(id);
    }
    w.end_arr();
    w.key("passes_executed");
    w.usize_val(r.passes_executed);
    if !r.read_pixels.is_empty() {
        w.key("read_pixels");
        w.begin_arr();
        for buf in &r.read_pixels {
            w.begin_arr();
            for &b in buf {
                w.u8_val(b);
            }
            w.end_arr();
        }
        w.end_arr();
    }
    w.end_obj();
    w.finish()
}

#[cfg(feature = "glb-parse")]
pub(crate) fn write_draco_primitives(prims: &[DracoPrimitiveInfo]) -> String {
    let mut w = JsonOut::new();
    w.begin_arr();
    for p in prims {
        w.begin_obj();
        w.key("mesh_index");
        w.usize_val(p.mesh_index);
        w.key("primitive_index");
        w.usize_val(p.primitive_index);
        w.key("buffer_view");
        w.usize_val(p.buffer_view);
        w.key("glb_byte_offset");
        match p.glb_byte_offset {
            Some(off) => w.usize_val(off),
            None => w.null_val(),
        }
        w.key("byte_length");
        w.usize_val(p.byte_length);
        w.key("indices_accessor");
        match p.indices_accessor {
            Some(idx) => w.usize_val(idx),
            None => w.null_val(),
        }
        w.key("attributes");
        w.begin_obj();
        for (k, &v) in &p.attributes {
            w.key(k);
            w.u32_val(v);
        }
        w.end_obj();
        w.end_obj();
    }
    w.end_arr();
    w.finish()
}

#[cfg(feature = "glb-parse")]
pub(crate) fn write_ktx2_slices(slices: &[Option<(usize, usize)>]) -> String {
    let mut w = JsonOut::new();
    w.begin_arr();
    for item in slices {
        match item {
            Some((off, len)) => {
                w.begin_arr();
                w.usize_val(*off);
                w.usize_val(*len);
                w.end_arr();
            }
            None => w.null_val(),
        }
    }
    w.end_arr();
    w.finish()
}

#[cfg(feature = "glb-parse")]
pub(crate) fn write_image_slices(slices: &[Option<(usize, usize, String)>]) -> String {
    let mut w = JsonOut::new();
    w.begin_arr();
    for item in slices {
        match item {
            Some((off, len, mime)) => {
                w.begin_arr();
                w.usize_val(*off);
                w.usize_val(*len);
                w.str_val(mime);
                w.end_arr();
            }
            None => w.null_val(),
        }
    }
    w.end_arr();
    w.finish()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_core_stats(
    backend: &str,
    palette_bytes: usize,
    instances: usize,
    geometries: usize,
    triangles: usize,
    materials: usize,
    draws: usize,
    warnings: &[String],
) -> String {
    let mut w = JsonOut::new();
    w.begin_obj();
    w.key("backend");
    w.str_val(backend);
    w.key("paletteBytes");
    w.usize_val(palette_bytes);
    w.key("instances");
    w.usize_val(instances);
    w.key("geometries");
    w.usize_val(geometries);
    w.key("triangles");
    w.usize_val(triangles);
    w.key("materials");
    w.usize_val(materials);
    w.key("draws");
    w.usize_val(draws);
    w.key("warnings");
    w.begin_arr();
    for warn in warnings {
        w.str_val(warn);
    }
    w.end_arr();
    w.end_obj();
    w.finish()
}

fn write_range_map(w: &mut JsonOut, m: VrmLookAtRangeMap) {
    w.begin_obj();
    w.key("input_max_value");
    w.f32_val(m.input_max_value);
    w.key("output_scale");
    w.f32_val(m.output_scale);
    w.end_obj();
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn write_core_rig_info(
    names: &[String],
    rotations: &[f32],
    humanoid: &SmallMap<String, usize>,
    expressions: &[VrmExpression],
    look_at: Option<&VrmLookAtConfig>,
    morph_target_names: &SmallMap<usize, Vec<String>>,
    bone_worlds: &[[f32; 16]],
) -> String {
    let mut w = JsonOut::new();
    w.begin_obj();
    w.key("names");
    w.begin_arr();
    for nm in names {
        w.str_val(nm);
    }
    w.end_arr();
    w.key("rotations");
    w.begin_arr();
    for &r in rotations {
        w.f32_val(r);
    }
    w.end_arr();
    w.key("humanoid");
    w.begin_obj();
    for (k, &v) in humanoid {
        w.key(k);
        w.usize_val(v);
    }
    w.end_obj();
    w.key("expressions");
    w.begin_arr();
    for e in expressions {
        w.begin_obj();
        w.key("name");
        w.str_val(&e.name);
        if let Some(p) = &e.preset {
            w.key("preset");
            w.str_val(p);
        }
        w.key("is_binary");
        w.bool_val(e.is_binary);
        if !e.binds.is_empty() {
            w.key("binds");
            w.begin_arr();
            for b in &e.binds {
                w.begin_obj();
                if let Some(n) = b.node {
                    w.key("node");
                    w.usize_val(n);
                }
                if let Some(m) = b.mesh {
                    w.key("mesh");
                    w.usize_val(m);
                }
                if let Some(g) = b.geometry {
                    w.key("geometry");
                    w.usize_val(g);
                }
                w.key("index");
                w.usize_val(b.index);
                w.key("weight");
                w.f32_val(b.weight);
                w.end_obj();
            }
            w.end_arr();
        }
        if !e.material_color_binds.is_empty() {
            w.key("material_color_binds");
            w.begin_arr();
            for mc in &e.material_color_binds {
                w.begin_obj();
                if let Some(mi) = mc.material {
                    w.key("material");
                    w.usize_val(mi);
                }
                if let Some(mn) = &mc.material_name {
                    w.key("material_name");
                    w.str_val(mn);
                }
                w.key("kind");
                w.str_val(&mc.kind);
                w.key("target_value");
                w.begin_arr();
                for &c in &mc.target_value {
                    w.f32_val(c);
                }
                w.end_arr();
                w.end_obj();
            }
            w.end_arr();
        }
        if let Some(ob) = &e.override_blink {
            w.key("override_blink");
            w.str_val(ob);
        }
        if let Some(ol) = &e.override_look_at {
            w.key("override_look_at");
            w.str_val(ol);
        }
        if let Some(om) = &e.override_mouth {
            w.key("override_mouth");
            w.str_val(om);
        }
        w.end_obj();
    }
    w.end_arr();
    w.key("look_at");
    match look_at {
        None => w.null_val(),
        Some(la) => {
            w.begin_obj();
            w.key("kind");
            w.str_val(&la.kind);
            w.key("offset_from_head");
            w.begin_arr();
            for &c in &la.offset_from_head {
                w.f32_val(c);
            }
            w.end_arr();
            if let Some(b) = la.first_person_bone {
                w.key("first_person_bone");
                w.usize_val(b);
            }
            w.key("horizontal_inner");
            write_range_map(&mut w, la.horizontal_inner);
            w.key("horizontal_outer");
            write_range_map(&mut w, la.horizontal_outer);
            w.key("vertical_down");
            write_range_map(&mut w, la.vertical_down);
            w.key("vertical_up");
            write_range_map(&mut w, la.vertical_up);
            w.end_obj();
        }
    }
    w.key("morph_target_names");
    w.begin_obj();
    for (g, list) in morph_target_names {
        w.key(&g.to_string());
        w.begin_arr();
        for nm in list {
            w.str_val(nm);
        }
        w.end_arr();
    }
    w.end_obj();
    w.key("bone_worlds");
    w.begin_arr();
    for mat in bone_worlds {
        w.begin_arr();
        for &f in mat {
            w.f32_val(f);
        }
        w.end_arr();
    }
    w.end_arr();
    w.end_obj();
    w.finish()
}

#[cfg(all(test, feature = "serde-wire"))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn core_json_matches_serde_json_roundtrip_across_all_wire_types() {
        let mat = Material {
            name: "idol_mtoon".into(),
            base_color: [0.9, 0.8, 0.7, 1.0],
            metallic: 0.25,
            roughness: 0.4,
            cull_mode: CullMode::Front,
            blend_mode: BlendMode::Custom(CustomBlend {
                src_rgb: BlendFactor::One,
                dst_rgb: BlendFactor::OneMinusSrcAlpha,
                op_rgb: BlendOp::Add,
                src_alpha: BlendFactor::One,
                dst_alpha: BlendFactor::One,
                op_alpha: BlendOp::Max,
            }),
            stencil: Some(StencilState {
                func: StencilFunc::Equal,
                reference: 2,
                read_mask: 0xff,
                write_mask: 0,
                fail_op: StencilOp::Keep,
                zfail_op: StencilOp::Keep,
                zpass_op: StencilOp::Replace,
            }),
            polygon_offset: Some([-1.0, -2.0]),
            mtoon: Some(MToonParams {
                outline_width: 0.004,
                shade_multiply_texture: Some(TextureRef {
                    texture: 3,
                    ..TextureRef::default()
                }),
                ..MToonParams::default()
            }),
            ..Material::default()
        };
        let mat_json = serde_json::to_string(&mat).unwrap();
        assert_eq!(parse_material_val(&parse(&mat_json).unwrap()).unwrap(), mat);

        let env = EnvironmentConfig {
            lights: vec![SceneLight::point(
                [1.0, 2.0, 3.0],
                [1.0, 0.5, 0.2],
                4.0,
                12.0,
            )],
            fog_mode: FogMode::Exp2,
            tonemap: TonemapMode::AgX,
            shadow_cascades: 2,
            shadow_map_size: 2048,
            pmrem_bake: true,
            ..EnvironmentConfig::default()
        };
        let env_json = serde_json::to_string(&env).unwrap();
        assert_eq!(parse_environment(&env_json).unwrap(), env);

        let raw = RawShaderDesc {
            name: "custom_anime".into(),
            base_material: Some("mtoon".into()),
            hooks: Some(ShaderHooks {
                fragment_lighting: "lit *= 1.1;".into(),
                ..ShaderHooks::default()
            }),
            uniforms: BTreeMap::from([
                ("u_f".into(), UniformValue::Float(1.5)),
                ("u_v4".into(), UniformValue::Vec4([1.0, 2.0, 3.0, 4.0])),
            ]),
            textures: BTreeMap::from([
                ("u_t0".into(), TextureBindingSource::Scene2D(2)),
                (
                    "u_rt".into(),
                    TextureBindingSource::RenderTargetAttachment {
                        target: 1,
                        attachment: 2,
                    },
                ),
            ]),
            supports_skinning: true,
            supports_morph: true,
            ..RawShaderDesc::default()
        };
        let raw_json = serde_json::to_string(&raw).unwrap();
        assert_eq!(parse_raw_shader_desc(&raw_json).unwrap(), raw);

        let cmd = RenderGraphCommand::Execute {
            commands: vec![
                RenderGraphCommand::CreateTarget(RenderTargetDesc {
                    width: 1280,
                    height: 720,
                    format: RenderTargetFormat::Rgba16Float,
                    samples: 4,
                    auto_resize: true,
                    scale_percent: 50,
                    ..RenderTargetDesc::default()
                }),
                RenderGraphCommand::RenderPass(Box::new(RenderPassDesc {
                    target: Some(0),
                    clear_color: None,
                    clear_depth: None,
                    front_face: Some(FrontFace::Cw),
                    clip_planes: Some(vec![[0.0, 1.0, 0.0, 0.0]]),
                    ..RenderPassDesc::default()
                })),
            ],
        };
        let cmd_json = serde_json::to_string(&cmd).unwrap();
        assert_eq!(parse_render_graph_cmd(&cmd_json).unwrap(), cmd);
    }
}
