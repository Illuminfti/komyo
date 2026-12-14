struct Frame {
    vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f, view: mat4x4f, proj: mat4x4f,
}
struct Material {
    base: vec4f,
    emission: vec4f,
    options: vec4f,
    flags: vec4f,
    physical: vec4f,
    sheen: vec4f,
    extra: vec4f,
    aniso_spec: vec4f,
    spec_color_att_dist: vec4f,
    attenuation_style: vec4f,
    stylized: vec4f,
    custom_p0: vec4f,
    custom_p1: vec4f,
    rows: array<vec4f, 10>,
}
struct GpuLight {
    pos_kind: vec4f,
    dir_range: vec4f,
    color_intensity: vec4f,
    cone_area: vec4f,
    area_right: vec4f,
    area_up: vec4f,
}
struct LightCluster {
    lights: array<GpuLight, 128>,
    tile_masks: array<vec4<u32>, 192>,
}
struct EnvBlock {
    inv_vp: mat4x4f,
    csm_vp: array<mat4x4f, 3>,
    sh9: array<vec4f, 9>,
    lighting: vec4f,
    ambient_sky: vec4f,
    ambient_ground: vec4f,
    fog_color_near: vec4f,
    fog_sky: vec4f,
    sky_color_exp: vec4f,
    sun_tonemap: vec4f,
    post_fx: vec4f,
    post_extra: vec4f,
    cam_right_shadow: vec4f,
    cam_up_fxaa: vec4f,
    ssao_dof: vec4f,
    grade_dof: vec4f,
    depth_flags: vec4f,
    hdr_env_params: vec4f,
    clip_info: vec4f,
    csm_splits: vec4f,
    point_shadow_pos_range: vec4f,
    point_shadow_meta: vec4f,
    pmrem_info: vec4f,
    post_ksl_p0: vec4f,
    post_ksl_p1: vec4f,
    clip_planes: array<vec4f, 4>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> mat: Material;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var base_map: texture_2d<f32>;
@group(1) @binding(3) var normal_map: texture_2d<f32>;
@group(1) @binding(4) var mr_map: texture_2d<f32>;
@group(1) @binding(5) var emissive_map: texture_2d<f32>;
@group(1) @binding(6) var occlusion_map: texture_2d<f32>;
@group(1) @binding(7) var normal_sampler: sampler;
@group(1) @binding(8) var mr_sampler: sampler;
@group(1) @binding(9) var emissive_sampler: sampler;
@group(1) @binding(10) var occlusion_sampler: sampler;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var comparison: sampler_comparison;
@group(2) @binding(2) var<uniform> env: EnvBlock;
@group(2) @binding(3) var env_map: texture_2d<f32>;
@group(2) @binding(4) var env_sampler: sampler;
@group(2) @binding(5) var refraction_tex: texture_2d<f32>;
@group(2) @binding(6) var refraction_sampler: sampler;
@group(2) @binding(7) var<uniform> cluster: LightCluster;
@group(2) @binding(8) var pmrem_map: texture_2d<f32>;
@group(2) @binding(9) var point_shadow_map: texture_depth_2d;

const KSL_ENABLED: bool = false;
// __KSL_MATERIAL_HOOKS_START__
struct KslSurface {
    base_color: vec3<f32>,
    emissive: vec3<f32>,
    roughness: f32,
    metallic: f32,
    alpha: f32,
    discard_frag: bool,
}
fn ksl_vertex_offset(
    local_pos: vec3<f32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    uv_in: vec2<f32>,
    vert_color: vec4<f32>,
    time: f32,
    p0: vec4<f32>,
    p1: vec4<f32>,
) -> vec3<f32> {
    return vec3<f32>(0.0, 0.0, 0.0);
}
fn ksl_eval_surface(
    local_pos: vec3<f32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    uv_in: vec2<f32>,
    vert_color: vec4<f32>,
    time: f32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    in_base: vec3<f32>,
    in_emissive: vec3<f32>,
    in_roughness: f32,
    in_metallic: f32,
    in_alpha: f32,
) -> KslSurface {
    return KslSurface(in_base, in_emissive, in_roughness, in_metallic, in_alpha, false);
}
// __KSL_MATERIAL_HOOKS_END__

struct In {
    @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) color: vec4f,
    @location(4) a: vec4f, @location(5) b: vec4f, @location(6) c: vec4f, @location(7) d: vec4f,
    @location(8) nx: vec4f, @location(9) ny: vec4f, @location(10) nz: vec4f,
}
struct Out {
    @builtin(position) clip: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f,
    @location(2) uv: vec2f, @location(3) color: vec4f, @location(4) handed: f32,
    @location(5) local_pos: vec3f,
}
struct ShadowOpaqueIn {
    @location(0) p: vec3f,
    @location(4) a: vec4f, @location(5) b: vec4f, @location(6) c: vec4f, @location(7) d: vec4f,
}
struct ColorIn {
    @location(0) p: vec3f, @location(2) uv: vec2f, @location(3) color: vec4f,
    @location(4) a: vec4f, @location(5) b: vec4f, @location(6) c: vec4f, @location(7) d: vec4f,
}
struct ShadowOut {
    @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) alpha: f32,
}
fn safe_unit(v:vec3f)->vec3f { return v*inverseSqrt(max(1e-22,dot(v,v))); }

fn vertex(v: In, vp: mat4x4f) -> Out {
    let model = mat4x4f(v.a,v.b,v.c,v.d);
    var p = model * vec4f(v.p,1.);
    let n = mat3x3f(v.nx.xyz,v.ny.xyz,v.nz.xyz) * v.n;
    if KSL_ENABLED {
        let time_val = env.clip_info.z + mat.stylized.y;
        let disp = ksl_vertex_offset(
            v.p,
            p.xyz,
            safe_unit(n),
            v.uv,
            v.color,
            time_val,
            mat.custom_p0,
            mat.custom_p1,
        );
        p = vec4f(p.xyz + disp, 1.0);
    }
    return Out(vp*p,p.xyz,n,v.uv,v.color,sign(dot(cross(v.a.xyz,v.b.xyz),v.c.xyz)),v.p);
}
fn shadow_vertex(v: ColorIn, p: vec3f) -> ShadowOut {
    let model = mat4x4f(v.a,v.b,v.c,v.d);
    return ShadowOut(frame.light_vp*(model*vec4f(p,1.)),uv(v.uv,0u),v.color.a*mat.base.a);
}
fn shadow_opaque(v: ShadowOpaqueIn, p: vec3f) -> vec4f {
    let model = mat4x4f(v.a,v.b,v.c,v.d);
    return frame.light_vp*(model*vec4f(p,1.));
}
@vertex fn vs_main(v: In) -> Out { return vertex(v,frame.vp); }
@vertex fn vs_shadow(v: ColorIn) -> ShadowOut { return shadow_vertex(v,v.p); }
@vertex fn vs_shadow_opaque(v: ShadowOpaqueIn) -> @builtin(position) vec4f {
    return shadow_opaque(v,v.p);
}
@vertex fn vs_ksl_shadow(v: In) -> ShadowOut {
    let out = vertex(v, frame.light_vp);
    return ShadowOut(out.clip, uv(v.uv, 0u), v.color.a * mat.base.a);
}

fn uv(p:vec2f, i:u32) -> vec2f {
    let q = vec3f(p,1.);
    return vec2f(dot(mat.rows[i].xyz,q),dot(mat.rows[i+1u].xyz,q));
}
@fragment fn fs_shadow(v: ShadowOut) {
    if textureSample(base_map,base_sampler,v.uv).a * v.alpha < mat.options.z { discard; }
}
fn ign(pos: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pos, vec2f(0.06711056, 0.00583715))));
}

fn is_clipped(world_pos: vec3f) -> bool {
    let count = env.clip_info.x;
    if count > 0.5 {
        if dot(world_pos, env.clip_planes[0].xyz) + env.clip_planes[0].w < 0.0 { return true; }
        if count > 1.5 && dot(world_pos, env.clip_planes[1].xyz) + env.clip_planes[1].w < 0.0 { return true; }
        if count > 2.5 && dot(world_pos, env.clip_planes[2].xyz) + env.clip_planes[2].w < 0.0 { return true; }
        if count > 3.5 && dot(world_pos, env.clip_planes[3].xyz) + env.clip_planes[3].w < 0.0 { return true; }
    }
    return false;
}

fn sample_shadow_pcf(coord: vec2f, ref_z: f32, uv_min: vec2f, uv_max: vec2f, frag_xy: vec2f, bias: f32) -> f32 {
    let inv_dim = env.clip_info.y;
    let softness = env.cam_right_shadow.w;
    if softness <= 0.001 {
        var value = 0.0;
        for (var i = 0; i < 4; i++) {
            let delta = (vec2f(f32(i % 2), f32(i / 2)) - 0.5) * inv_dim;
            let sample_uv = clamp(coord + delta, uv_min, uv_max);
            value += textureSampleCompareLevel(shadow_map, comparison, sample_uv, ref_z - bias);
        }
        return value * 0.25;
    }
    let rot = ign(frag_xy) * 6.2831853;
    let radius_uv = (softness * 2.5) * inv_dim;
    let soft_bias = bias + softness * 0.00035;
    var sum = 0.0;
    for (var i = 0; i < 12; i++) {
        let r = sqrt((f32(i) + 0.5) / 12.0);
        let theta = f32(i) * 2.39996323 + rot;
        let offset = vec2f(cos(theta), sin(theta)) * (r * radius_uv);
        let sample_uv = clamp(coord + offset, uv_min, uv_max);
        sum += textureSampleCompareLevel(shadow_map, comparison, sample_uv, ref_z - soft_bias);
    }
    return sum / 12.0;
}

fn visibility_csm(p: vec3f, frag_xy: vec2f) -> f32 {
    let lin_z = max(dot(p - frame.eye.xyz, env.depth_flags.xyz), 0.0);
    let max_c = select(1u, 2u, env.csm_splits.w > 2.5);
    var c = max_c;
    if lin_z < env.csm_splits.x {
        c = 0u;
    } else if lin_z < env.csm_splits.y {
        c = 1u;
    }
    var clip = env.csm_vp[c] * vec4f(p, 1.0);
    var q = clip.xyz / max(clip.w, 1e-5);
    if c < max_c && (clip.w <= 1e-5 || any(abs(q.xy) >= vec2f(0.98)) || q.z <= 0.0 || q.z >= 1.0) {
        c = c + 1u;
        clip = env.csm_vp[c] * vec4f(p, 1.0);
        q = clip.xyz / max(clip.w, 1e-5);
    }
    if c < max_c && (clip.w <= 1e-5 || any(abs(q.xy) >= vec2f(0.98)) || q.z <= 0.0 || q.z >= 1.0) {
        c = max_c;
        clip = env.csm_vp[max_c] * vec4f(p, 1.0);
        q = clip.xyz / max(clip.w, 1e-5);
    }
    let in_bounds = clip.w > 1e-5 && all(abs(q.xy) < vec2f(0.996)) && q.z > 0.0 && q.z < 1.0;
    let quad_off = select(select(vec2f(0.0, 0.5), vec2f(0.5, 0.0), c == 1u), vec2f(0.0, 0.0), c == 0u);
    let local_uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    let atlas_uv = quad_off + local_uv * 0.5;
    let pad = env.clip_info.y * 1.5;
    let uv_min = quad_off + vec2f(pad);
    let uv_max = quad_off + vec2f(0.5 - pad);
    let bias = select(select(0.0022, 0.0012, c == 1u), 0.0006, c == 0u);
    let vis = sample_shadow_pcf(atlas_uv, q.z, uv_min, uv_max, frag_xy, bias);
    return select(1.0, vis, in_bounds);
}

fn visibility(p: vec3f, frag_xy: vec2f) -> f32 {
    if env.csm_splits.w > 1.5 && env.hdr_env_params.w < -0.5 {
        return visibility_csm(p, frag_xy);
    }
    let clip = frame.light_vp * vec4f(p, 1.0);
    if clip.w <= 1e-5 {
        return 1.0;
    }
    let q = clip.xyz / clip.w;
    let coord = q.xy * vec2f(0.5, -0.5) + 0.5;
    let in_bounds = all(abs(q.xy) < vec2f(0.998)) && q.z < 1.0 && q.z > 0.0;
    let vis = sample_shadow_pcf(coord, q.z, vec2f(0.0), vec2f(1.0), frag_xy, 0.00055);
    return select(1.0, vis, in_bounds);
}

fn visibility_point(p: vec3f) -> f32 {
    let rel = p - env.point_shadow_pos_range.xyz;
    let far = max(env.point_shadow_pos_range.w, 0.5);
    let near = max(env.point_shadow_meta.y, 0.01);
    let ax = abs(rel.x);
    let ay = abs(rel.y);
    let az = abs(rel.z);
    var cam_x = 0.0;
    var cam_y = 0.0;
    var cam_z = 1.0;
    var tile = vec2f(0.0, 0.0);
    if ax >= ay && ax >= az {
        if rel.x >= 0.0 {
            cam_z = rel.x; cam_x = rel.z; cam_y = rel.y; tile = vec2f(0.0, 0.0);
        } else {
            cam_z = -rel.x; cam_x = -rel.z; cam_y = rel.y; tile = vec2f(1.0, 0.0);
        }
    } else if ay >= ax && ay >= az {
        if rel.y >= 0.0 {
            cam_z = rel.y; cam_x = rel.x; cam_y = rel.z; tile = vec2f(2.0, 0.0);
        } else {
            cam_z = -rel.y; cam_x = rel.x; cam_y = -rel.z; tile = vec2f(0.0, 1.0);
        }
    } else {
        if rel.z >= 0.0 {
            cam_z = rel.z; cam_x = -rel.x; cam_y = rel.y; tile = vec2f(1.0, 1.0);
        } else {
            cam_z = -rel.z; cam_x = rel.x; cam_y = rel.y; tile = vec2f(2.0, 1.0);
        }
    }
    if cam_z <= near || cam_z >= far {
        return 1.0;
    }
    let local_u = clamp((cam_x / cam_z) * 0.5 + 0.5, 0.008, 0.992);
    let local_v = clamp(0.5 - (cam_y / cam_z) * 0.5, 0.008, 0.992);
    let base_uv = vec2f((tile.x + local_u) / 3.0, (tile.y + local_v) / 2.0);
    let uv_min = vec2f((tile.x + 0.006) / 3.0, (tile.y + 0.006) / 2.0);
    let uv_max = vec2f((tile.x + 0.994) / 3.0, (tile.y + 0.994) / 2.0);
    let ndc_z = (far * (cam_z - near)) / (cam_z * (far - near));
    let bias = 0.0022;
    let texel = vec2f(1.0 / 768.0, 1.0 / 512.0);
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let delta = (vec2f(f32(i % 2), f32(i / 2)) - 0.5) * texel;
        let tap_uv = clamp(base_uv + delta, uv_min, uv_max);
        sum += textureSampleCompareLevel(point_shadow_map, comparison, tap_uv, ndc_z - bias);
    }
    return sum * 0.25;
}

fn studio(r:vec3f, blur:f32) -> vec3f {
    // Smooth-edged softboxes give curved metal a readable profile in motion.
    let top = smoothstep(0.68-blur,0.78+blur,r.y);
    let strip = smoothstep(0.86-blur,0.93+blur,-r.x)*smoothstep(-0.65,-0.44,r.y);
    let rim = smoothstep(0.72-blur,0.79+blur,r.x)*smoothstep(-0.15,0.08,-r.z);
    let hz = abs(r.y+0.38)/(0.042+blur);
    let ht = 1./(1.+0.25*hz);
    let ht2 = ht*ht;
    let horizon = ht2*ht2*0.72;
    let env_c = vec3f(0.042,0.048,0.065)+vec3f(0.18)*max(r.y,0.);
    return env_c + (vec3f(1.45,1.52,1.7)*top + vec3f(3.5,2.7,1.9)*strip +
        vec3f(2.2,2.9,3.8)*rim + vec3f(1.,0.6,0.38)*horizon)*(1.-blur*1.6);
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn karis_dfg(rough: f32, nv: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2f(-1.04, 1.04) * a004 + r.zw;
}

fn multi_scatter_brdf(f0: vec3f, rough: f32, nv: f32) -> vec3f {
    let dfg = karis_dfg(rough, nv);
    let fss_ess = f0 * dfg.x + vec3f(dfg.y);
    let ess = dfg.x + dfg.y;
    let ems = max(1.0 - ess, 0.0);
    let favg = f0 + (vec3f(1.0) - f0) / 21.0;
    let fms = fss_ess * favg / max(vec3f(1.0) - ems * favg, vec3f(1e-4));
    return fss_ess + fms * ems;
}

fn dir_to_equirect_uv(dir: vec3f, rot: f32) -> vec2f {
    let d = safe_unit(dir);
    let u = fract((atan2(d.z, d.x) + rot) / 6.2831853 + 0.5);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) / 3.14159265, 0.001, 0.999);
    return vec2f(u, v);
}

fn decode_env_sample(s: vec4f, mode: f32) -> vec3f {
    if mode > 1.5 {
        return s.rgb * (s.a * 16.0);
    }
    return s.rgb;
}

fn sample_pmrem_band(uv_eq: vec2f, band: f32, mip_count: f32, band_h: f32) -> vec3f {
    let half_v = 0.5 / max(band_h, 1.0);
    let v_clamped = clamp(uv_eq.y, half_v, 1.0 - half_v);
    let atlas_v = (band + v_clamped) / max(mip_count, 1.0);
    let s = textureSampleLevel(pmrem_map, env_sampler, vec2f(uv_eq.x, atlas_v), 0.0);
    return s.rgb * (s.a * 16.0);
}

fn sample_pmrem_spec(dir: vec3f, rough: f32) -> vec3f {
    let rot = env.hdr_env_params.z;
    let mip_count = max(env.pmrem_info.x, 1.0);
    let band_h = max(env.pmrem_info.y, 1.0);
    let uv_eq = dir_to_equirect_uv(dir, rot);
    let max_mip = max(mip_count - 1.0, 0.0);
    let mip_f = clamp(sqrt(saturate(rough)) * max_mip, 0.0, max_mip);
    let m0 = floor(mip_f);
    let m1 = min(m0 + 1.0, max_mip);
    let frac = mip_f - m0;
    let c0 = sample_pmrem_band(uv_eq, m0, mip_count, band_h);
    let c1 = sample_pmrem_band(uv_eq, m1, mip_count, band_h);
    return mix(c0, c1, frac) * env.hdr_env_params.y;
}

fn eval_sh9(dir_in: vec3f) -> vec3f {
    let rot = env.hdr_env_params.z;
    let c_r = cos(rot);
    let s_r = sin(rot);
    let u = safe_unit(vec3f(
        dir_in.x * c_r - dir_in.z * s_r,
        dir_in.y,
        dir_in.x * s_r + dir_in.z * c_r,
    ));
    var sum = env.sh9[0].rgb * 0.2820948;
    sum += env.sh9[1].rgb * (0.48860252 * u.y);
    sum += env.sh9[2].rgb * (0.48860252 * u.z);
    sum += env.sh9[3].rgb * (0.48860252 * u.x);
    sum += env.sh9[4].rgb * (1.0925485 * u.x * u.y);
    sum += env.sh9[5].rgb * (1.0925485 * u.y * u.z);
    sum += env.sh9[6].rgb * (0.31539157 * (3.0 * u.z * u.z - 1.0));
    sum += env.sh9[7].rgb * (1.0925485 * u.x * u.z);
    sum += env.sh9[8].rgb * (0.54627424 * (u.x * u.x - u.y * u.y));
    return max(sum, vec3f(0.0)) * env.hdr_env_params.y;
}

fn sample_probe_diffuse(n: vec3f) -> vec3f {
    let mip_count = max(env.pmrem_info.x, 1.0);
    let band_h = max(env.pmrem_info.y, 1.0);
    let last_band = max(mip_count - 1.0, 0.0);
    let rot = env.hdr_env_params.z;
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = safe_unit(cross(up, n));
    let b = cross(n, t);
    var acc = sample_pmrem_band(dir_to_equirect_uv(n, rot), last_band, mip_count, band_h) * 0.4;
    acc += sample_pmrem_band(dir_to_equirect_uv(safe_unit(n * 0.65 + t * 0.76), rot), last_band, mip_count, band_h) * 0.15;
    acc += sample_pmrem_band(dir_to_equirect_uv(safe_unit(n * 0.65 - t * 0.76), rot), last_band, mip_count, band_h) * 0.15;
    acc += sample_pmrem_band(dir_to_equirect_uv(safe_unit(n * 0.65 + b * 0.76), rot), last_band, mip_count, band_h) * 0.15;
    acc += sample_pmrem_band(dir_to_equirect_uv(safe_unit(n * 0.65 - b * 0.76), rot), last_band, mip_count, band_h) * 0.15;
    return acc * env.hdr_env_params.y;
}

fn sample_hdr_env(dir: vec3f, rough: f32) -> vec3f {
    if env.pmrem_info.z > 0.5 {
        return sample_pmrem_spec(dir, rough);
    }
    let mode = env.hdr_env_params.x;
    let intensity = env.hdr_env_params.y;
    let rot = env.hdr_env_params.z;
    let uv0 = dir_to_equirect_uv(dir, rot);
    if rough <= 0.06 {
        return decode_env_sample(textureSampleLevel(env_map, env_sampler, uv0, 0.0), mode) * intensity;
    }
    let d = safe_unit(dir);
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(d.y) > 0.92);
    let t = safe_unit(cross(up, d));
    let b = cross(d, t);
    let spread = rough * rough * 0.72;
    var acc = decode_env_sample(textureSampleLevel(env_map, env_sampler, uv0, 0.0), mode) * 2.0;
    for (var i = 0; i < 6; i++) {
        let ang = f32(i) * 1.0471976;
        let sample_dir = safe_unit(d + (t * cos(ang) + b * sin(ang)) * spread);
        let tap_uv = dir_to_equirect_uv(sample_dir, rot);
        acc += decode_env_sample(textureSampleLevel(env_map, env_sampler, tap_uv, 0.0), mode);
    }
    return (acc / 8.0) * intensity;
}

fn sample_hdr_irradiance(n: vec3f) -> vec3f {
    if env.pmrem_info.z > 0.5 {
        if env.pmrem_info.w > 0.5 {
            return sample_probe_diffuse(n);
        }
        return eval_sh9(n);
    }
    let mode = env.hdr_env_params.x;
    let intensity = env.hdr_env_params.y;
    let rot = env.hdr_env_params.z;
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = safe_unit(cross(up, n));
    let b = cross(n, t);
    var acc = decode_env_sample(textureSampleLevel(env_map, env_sampler, dir_to_equirect_uv(n, rot), 0.0), mode) * 0.4;
    let s0 = safe_unit(n * 0.65 + t * 0.76);
    let s1 = safe_unit(n * 0.65 - t * 0.76);
    let s2 = safe_unit(n * 0.65 + b * 0.76);
    let s3 = safe_unit(n * 0.65 - b * 0.76);
    acc += decode_env_sample(textureSampleLevel(env_map, env_sampler, dir_to_equirect_uv(s0, rot), 0.0), mode) * 0.15;
    acc += decode_env_sample(textureSampleLevel(env_map, env_sampler, dir_to_equirect_uv(s1, rot), 0.0), mode) * 0.15;
    acc += decode_env_sample(textureSampleLevel(env_map, env_sampler, dir_to_equirect_uv(s2, rot), 0.0), mode) * 0.15;
    acc += decode_env_sample(textureSampleLevel(env_map, env_sampler, dir_to_equirect_uv(s3, rot), 0.0), mode) * 0.15;
    return acc * intensity;
}

fn sample_refraction(uv_coord: vec2f, rough: f32, frag_xy: vec2f) -> vec4f {
    if rough <= 0.08 {
        return textureSampleLevel(refraction_tex, refraction_sampler, uv_coord, 0.0);
    }
    let blur_px = (rough - 0.08) * 18.0;
    let radius_uv = blur_px * frame.options.xy;
    let rot = ign(frag_xy) * 6.2831853;
    var acc = textureSampleLevel(refraction_tex, refraction_sampler, uv_coord, 0.0);
    for (var i = 0; i < 8; i++) {
        let r = sqrt((f32(i) + 0.5) / 8.0);
        let theta = f32(i) * 2.39996323 + rot;
        let tap_uv = clamp(uv_coord + vec2f(cos(theta), sin(theta)) * (r * radius_uv), vec2f(0.001), vec2f(0.999));
        acc += textureSampleLevel(refraction_tex, refraction_sampler, tap_uv, 0.0);
    }
    return acc / 9.0;
}

fn hash31_scene(p: vec3f) -> f32 {
    var q = fract(p * 0.1031);
    q += vec3f(dot(q, q.yzx + vec3f(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn noise3d(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash31_scene(i + vec3f(0.0, 0.0, 0.0));
    let n100 = hash31_scene(i + vec3f(1.0, 0.0, 0.0));
    let n010 = hash31_scene(i + vec3f(0.0, 1.0, 0.0));
    let n110 = hash31_scene(i + vec3f(1.0, 1.0, 0.0));
    let n001 = hash31_scene(i + vec3f(0.0, 0.0, 1.0));
    let n101 = hash31_scene(i + vec3f(1.0, 0.0, 1.0));
    let n011 = hash31_scene(i + vec3f(0.0, 1.0, 1.0));
    let n111 = hash31_scene(i + vec3f(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn eval_ibl_spec(dir: vec3f, rough: f32, preset: u32, sun_dir: vec3f) -> vec3f {
    let a = rough * rough;
    if preset == 0u {
        return studio(dir, a * 0.38);
    }
    let y = clamp(dir.y, -1.0, 1.0);
    let up_t = pow(max(1.0 - max(y, 0.0), 1e-5), mix(3.0, 1.1, rough));
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_pow = mix(96.0, 4.0, rough);
    let sun_lobe = pow(max(sun_dot, 1e-5), sun_pow) * mix(2.4, 0.25, rough);
    if preset == 1u {
        let sky = mix(vec3f(0.18, 0.45, 0.92), vec3f(0.78, 0.87, 0.97), up_t);
        let ground = mix(vec3f(0.28, 0.25, 0.21), vec3f(0.16, 0.14, 0.12), saturate(-y));
        let base_env = mix(ground, sky, smoothstep(-0.18 - rough * 0.2, 0.12 + rough * 0.2, y));
        return base_env + vec3f(1.35, 1.22, 0.95) * sun_lobe;
    }
    if preset == 2u {
        let sky = mix(vec3f(0.10, 0.14, 0.34), vec3f(1.35, 0.48, 0.18), up_t);
        let ground = mix(vec3f(0.18, 0.09, 0.06), vec3f(0.06, 0.04, 0.04), saturate(-y));
        let base_env = mix(ground, sky, smoothstep(-0.18 - rough * 0.2, 0.12 + rough * 0.2, y));
        return base_env + vec3f(2.2, 0.85, 0.28) * sun_lobe;
    }
    let sky = mix(vec3f(0.015, 0.025, 0.065), vec3f(0.055, 0.088, 0.165), up_t);
    let ground = vec3f(0.016, 0.020, 0.030);
    let base_env = mix(ground, sky, smoothstep(-0.15 - rough * 0.2, 0.15 + rough * 0.2, y));
    return base_env + vec3f(0.55, 0.72, 1.05) * sun_lobe * 0.65;
}

fn eval_ibl_irradiance(n: vec3f, preset: u32) -> vec3f {
    let t = n.y * 0.5 + 0.5;
    if preset == 0u {
        return mix(vec3f(0.17, 0.113, 0.105), vec3f(0.54, 0.62, 0.79), t);
    }
    if preset == 1u {
        return mix(vec3f(0.24, 0.22, 0.19), vec3f(0.45, 0.66, 0.95), t);
    }
    if preset == 2u {
        return mix(vec3f(0.14, 0.07, 0.05), vec3f(0.75, 0.38, 0.26), t);
    }
    return mix(vec3f(0.018, 0.022, 0.034), vec3f(0.05, 0.08, 0.16), t);
}

fn iridescence_tint(nv: f32, strength: f32) -> vec3f {
    let sin2 = max(0.0, 1.0 - nv * nv);
    let cos_t = sqrt(max(0.0, 1.0 - sin2 / (1.3 * 1.3)));
    let phase = 6.2831853 * (1.885 * cos_t);
    let spectrum = vec3f(0.5) + 0.5 * cos(vec3f(phase) + vec3f(0.0, 2.0943951, 4.1887902));
    return mix(vec3f(1.0), vec3f(0.35) + 1.3 * spectrum, strength);
}

fn charlie_d(roughness: f32, nh: f32) -> f32 {
    let inv_r = 1.0 / max(roughness * roughness, 0.01);
    let sin2h = max(1.0 - nh * nh, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / 6.2831853;
}

fn ltc_edge_vec(v1: vec3f, v2: vec3f) -> vec3f {
    let x = clamp(dot(v1, v2), -0.99999, 0.99999);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let theta_sintheta = select(
        0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - v,
        v,
        x > 0.0,
    );
    return cross(v1, v2) * theta_sintheta;
}

fn ltc_integrate_quad(l0: vec3f, l1: vec3f, l2: vec3f, l3: vec3f) -> f32 {
    var in_v = array<vec3f, 4>(l0, l1, l2, l3);
    var out_v = array<vec3f, 5>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    var n_out = 0u;
    for (var i = 0u; i < 4u; i++) {
        let curr = in_v[i];
        let next = in_v[(i + 1u) & 3u];
        let curr_in = curr.z > 0.0;
        let next_in = next.z > 0.0;
        if curr_in {
            out_v[n_out] = curr;
            n_out += 1u;
        }
        if curr_in != next_in {
            let t = abs(curr.z) / max(abs(curr.z - next.z), 1e-6);
            let inter = mix(curr, next, t);
            out_v[n_out] = vec3f(inter.x, inter.y, 0.0);
            n_out += 1u;
        }
    }
    if n_out < 3u {
        return 0.0;
    }
    for (var i = 0u; i < n_out; i++) {
        out_v[i] = safe_unit(out_v[i]);
    }
    var vsum = vec3f(0.0);
    for (var i = 0u; i < n_out; i++) {
        let j = select(i + 1u, 0u, i + 1u >= n_out);
        vsum += ltc_edge_vec(out_v[i], out_v[j]);
    }
    return abs(vsum.z) * 0.15915494;
}

fn eval_ltc_area_light(
    lt: GpuLight,
    world_pos: vec3f,
    n: vec3f,
    view: vec3f,
    nv: f32,
    diffuse_base: vec3f,
    f0_eff: vec3f,
    rough: f32,
    clearcoat: f32,
    cc_rough: f32,
) -> vec3f {
    let l_pos = lt.pos_kind.xyz;
    let l_dir = safe_unit(lt.dir_range.xyz);
    let to_surf = world_pos - l_pos;
    if dot(to_surf, l_dir) <= 0.0 {
        return vec3f(0.0);
    }
    let hw = max(lt.cone_area.z * 0.5, 1e-4);
    let hh = max(lt.cone_area.w * 0.5, 1e-4);
    let r_vec = safe_unit(lt.area_right.xyz) * hw;
    let u_vec = safe_unit(lt.area_up.xyz) * hh;
    var att = 1.0;
    let range = lt.dir_range.w;
    if range > 0.0 {
        let half_diag = sqrt(hw * hw + hh * hh);
        let dist_eff = max(length(to_surf) - half_diag, 0.0);
        let ratio = dist_eff / max(range, 1e-4);
        let r2 = ratio * ratio;
        let win = saturate(1.0 - r2 * r2);
        att = win * win;
        if att <= 1e-5 {
            return vec3f(0.0);
        }
    }

    let p0 = l_pos - r_vec - u_vec - world_pos;
    let p1 = l_pos + r_vec - u_vec - world_pos;
    let p2 = l_pos + r_vec + u_vec - world_pos;
    let p3 = l_pos - r_vec + u_vec - world_pos;

    let t1_raw = view - n * dot(view, n);
    let fallback_up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t1 = select(safe_unit(cross(fallback_up, n)), safe_unit(t1_raw), dot(t1_raw, t1_raw) > 1e-8);
    let t2 = cross(n, t1);
    let world_to_local = transpose(mat3x3f(t1, t2, n));

    let q0 = world_to_local * p0;
    let q1 = world_to_local * p1;
    let q2 = world_to_local * p2;
    let q3 = world_to_local * p3;

    let ltc_diff = ltc_integrate_quad(q0, q1, q2, q3);

    let sin_t = sqrt(max(0.0, 1.0 - nv * nv));
    let r2 = rough * rough;
    let dom = safe_unit(mix(vec3f(-sin_t, 0.0, nv), vec3f(0.0, 0.0, 1.0), r2 * 0.45));
    let dx = vec3f(dom.z, 0.0, -dom.x);
    let dy = vec3f(0.0, 1.0, 0.0);
    let inv_sx = 1.0 / max(r2 * (1.0 + 0.35 * sin_t), 0.025);
    let inv_sy = 1.0 / max(r2, 0.025);
    let s0 = vec3f(dot(q0, dx) * inv_sx, dot(q0, dy) * inv_sy, dot(q0, dom));
    let s1 = vec3f(dot(q1, dx) * inv_sx, dot(q1, dy) * inv_sy, dot(q1, dom));
    let s2 = vec3f(dot(q2, dx) * inv_sx, dot(q2, dy) * inv_sy, dot(q2, dom));
    let s3 = vec3f(dot(q3, dx) * inv_sx, dot(q3, dy) * inv_sy, dot(q3, dom));
    let ltc_spec = ltc_integrate_quad(s0, s1, s2, s3);

    let spec_brdf = multi_scatter_brdf(f0_eff, rough, nv);
    var contrib = diffuse_base * ltc_diff + spec_brdf * ltc_spec;
    if clearcoat > 0.0 {
        let cc_r2 = cc_rough * cc_rough;
        let cc_dom = safe_unit(mix(vec3f(-sin_t, 0.0, nv), vec3f(0.0, 0.0, 1.0), cc_r2 * 0.45));
        let cc_dx = vec3f(cc_dom.z, 0.0, -cc_dom.x);
        let cc_inv_sx = 1.0 / max(cc_r2 * (1.0 + 0.35 * sin_t), 0.025);
        let cc_inv_sy = 1.0 / max(cc_r2, 0.025);
        let c0 = vec3f(dot(q0, cc_dx) * cc_inv_sx, dot(q0, dy) * cc_inv_sy, dot(q0, cc_dom));
        let c1 = vec3f(dot(q1, cc_dx) * cc_inv_sx, dot(q1, dy) * cc_inv_sy, dot(q1, cc_dom));
        let c2 = vec3f(dot(q2, cc_dx) * cc_inv_sx, dot(q2, dy) * cc_inv_sy, dot(q2, cc_dom));
        let c3 = vec3f(dot(q3, cc_dx) * cc_inv_sx, dot(q3, dy) * cc_inv_sy, dot(q3, cc_dom));
        let cc_ltc = ltc_integrate_quad(c0, c1, c2, c3);
        let cc_f = 0.04 + 0.96 * pow5(1.0 - nv);
        contrib = contrib * (1.0 - clearcoat * cc_f) + vec3f(cc_ltc * clearcoat * cc_f);
    }
    return contrib * (lt.color_intensity.rgb * att);
}

fn shade_direct_pbr(
    n: vec3f,
    t_aniso: vec3f,
    b_aniso: vec3f,
    anisotropy: f32,
    view: vec3f,
    l: vec3f,
    nv: f32,
    diffuse_base: vec3f,
    f0_eff: vec3f,
    rough: f32,
    clearcoat: f32,
    cc_rough: f32,
    sheen_col: vec3f,
    sheen_rough: f32,
    has_sheen: bool,
    radiance: vec3f,
) -> vec3f {
    let nl = saturate(dot(n, l));
    if nl <= 0.0 {
        return vec3f(0.0);
    }
    let h = safe_unit(view + l);
    let nh = saturate(dot(n, h));
    let vh = saturate(dot(view, h));
    let a = rough * rough;
    var distribution = 0.0;
    var vis = 0.0;
    if anisotropy > 0.01 {
        let at = max(mix(a, 1.0, anisotropy * anisotropy), 0.004);
        let ab = max(a * (1.0 - 0.55 * anisotropy), 0.004);
        let th = dot(t_aniso, h);
        let bh = dot(b_aniso, h);
        let a2 = at * ab;
        let v_vec = vec3f(ab * th, at * bh, a2 * nh);
        let w2 = a2 / max(dot(v_vec, v_vec), 1e-8);
        distribution = a2 * w2 * w2 / 3.14159265;
        let tv = dot(t_aniso, view);
        let bv = dot(b_aniso, view);
        let tl = dot(t_aniso, l);
        let bl = dot(b_aniso, l);
        let lambda_v = nl * length(vec3f(at * tv, ab * bv, nv));
        let lambda_l = nv * length(vec3f(at * tl, ab * bl, nl));
        vis = 0.5 / max(lambda_v + lambda_l, 1e-5);
    } else {
        let den = nh * nh * (a * a - 1.0) + 1.0;
        distribution = a * a / (3.141593 * den * den + 0.000001);
        let k = (rough + 1.0) * (rough + 1.0) * 0.125;
        vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    }
    let fresnel = f0_eff + (vec3f(1.0) - f0_eff) * pow5(1.0 - vh);
    let spec = distribution * vis * fresnel;
    var layer = diffuse_base * (vec3f(1.0) - fresnel) / 3.141593 + spec;
    if has_sheen {
        let s_d = charlie_d(sheen_rough, nh);
        let s_v = 1.0 / (4.0 * (nl + nv - nl * nv) + 0.001);
        let max_s = max(sheen_col.r, max(sheen_col.g, sheen_col.b));
        layer = layer * (1.0 - saturate(max_s) * 0.35) + sheen_col * (s_d * s_v);
    }
    if clearcoat > 0.0 {
        let cc_a = cc_rough * cc_rough;
        let cc_den = nh * nh * (cc_a * cc_a - 1.0) + 1.0;
        let cc_d = cc_a * cc_a / (3.141593 * cc_den * cc_den + 0.000001);
        let cc_k = (cc_rough + 1.0) * (cc_rough + 1.0) * 0.125;
        let cc_v = 0.25 / (mix(nl, 1.0, cc_k) * mix(nv, 1.0, cc_k));
        let cc_f = 0.04 + 0.96 * pow5(1.0 - vh);
        layer = layer * (1.0 - clearcoat * cc_f) + vec3f(cc_d * cc_v * cc_f * clearcoat);
    }
    return layer * nl * radiance;
}

fn eval_single_light(
    i: u32,
    world_pos: vec3f,
    n: vec3f,
    t_aniso: vec3f,
    b_aniso: vec3f,
    anisotropy: f32,
    view: vec3f,
    nv: f32,
    diffuse_base: vec3f,
    f0_eff: vec3f,
    rough: f32,
    clearcoat: f32,
    cc_rough: f32,
    sheen_col: vec3f,
    sheen_rough: f32,
    has_sheen: bool,
    shadow: f32,
    spot_shadow_idx: f32,
    point_shadow_idx: f32,
    first_dir_idx: u32,
) -> vec3f {
    let lt = cluster.lights[i];
    let kind = u32(lt.pos_kind.w + 0.5);
    if kind == 3u {
        return eval_ltc_area_light(
            lt, world_pos, n, view, nv, diffuse_base, f0_eff, rough, clearcoat, cc_rough,
        );
    }
    var l = vec3f(0.0, 1.0, 0.0);
    var att = 1.0;
    var vis = 1.0;
    if kind == 0u {
        l = safe_unit(-lt.dir_range.xyz);
        if spot_shadow_idx < -0.5 && i == first_dir_idx {
            vis = shadow;
        }
    } else {
        let to_l = lt.pos_kind.xyz - world_pos;
        let dist = length(to_l);
        l = to_l / max(dist, 1e-5);
        let ratio = dist / max(lt.dir_range.w, 1e-4);
        let r2 = ratio * ratio;
        let win = saturate(1.0 - r2 * r2);
        att = (win * win) / (dist * dist + 1.0);
        if kind == 1u {
            if point_shadow_idx >= -0.5 && i == u32(point_shadow_idx + 0.5) {
                vis = visibility_point(world_pos);
            }
        } else if kind == 2u {
            let cos_theta = dot(-l, safe_unit(lt.dir_range.xyz));
            let cos_in = lt.cone_area.x;
            let cos_out = lt.cone_area.y;
            let st = saturate((cos_theta - cos_out) / max(cos_in - cos_out, 1e-4));
            att *= st * st * (3.0 - 2.0 * st);
            if spot_shadow_idx >= -0.5 && i == u32(spot_shadow_idx + 0.5) {
                vis = shadow;
            }
        }
    }
    let radiance = lt.color_intensity.rgb * att * vis;
    return shade_direct_pbr(
        n, t_aniso, b_aniso, anisotropy, view, l, nv, diffuse_base, f0_eff, rough,
        clearcoat, cc_rough, sheen_col, sheen_rough, has_sheen, radiance,
    );
}

fn apply_fog(rgb: vec3f, world_pos: vec3f) -> vec3f {
    let fog_mode = u32(env.ambient_ground.w + 0.5);
    if fog_mode == 0u {
        return rgb;
    }
    let dist = length(frame.eye.xyz - world_pos);
    var factor = 0.0;
    if fog_mode == 1u {
        let near_d = env.fog_color_near.w;
        let far_d = max(env.fog_sky.x, near_d + 1e-4);
        factor = saturate((dist - near_d) / (far_d - near_d));
    } else {
        let dd = dist * env.fog_sky.y;
        factor = 1.0 - exp(-dd * dd);
    }
    let h_falloff = env.fog_sky.z;
    if h_falloff > 0.0 {
        factor = saturate(factor * exp(-max(world_pos.y, 0.0) * h_falloff));
    }
    return mix(rgb, env.fog_color_near.rgb, saturate(factor));
}

fn eval_main_fragment(v: Out, front: bool) -> vec4f {
    let albedo = textureSample(base_map,base_sampler,uv(v.uv,0u));
    var color = albedo.rgb*mat.base.rgb*v.color.rgb;
    var alpha = mat.base.a*v.color.a*albedo.a;
    let normal_uv = uv(v.uv,2u);
    let bump = textureSample(normal_map,normal_sampler,normal_uv).xyz*2.-1.;
    let mr = textureSample(mr_map,mr_sampler,uv(v.uv,4u));
    var glow = mat.emission.xyz*textureSample(emissive_map,emissive_sampler,uv(v.uv,6u)).rgb;
    let occ_sample = textureSample(occlusion_map,occlusion_sampler,uv(v.uv,8u)).r;
    let px = dpdx(v.world);
    let py = dpdy(v.world);
    let tx = dpdx(normal_uv);
    let ty = dpdy(normal_uv);
    let view = safe_unit(frame.eye.xyz-v.world);
    let faceted = dot(v.normal,v.normal)<1e-16;
    var n = safe_unit(select(v.normal,cross(py,px),faceted));
    let facing = front == (v.handed > 0.);
    let stylized_mode = u32(mat.attenuation_style.w + 0.5);
    let stylized_param = mat.stylized.x;
    let time_phase = mat.stylized.y;
    var dissolve_n = 1.0;
    if stylized_mode == 4u {
        dissolve_n = noise3d(v.world * 4.5 + vec3f(0.0, time_phase * 0.35, 0.0)) * 0.65
            + noise3d(v.world * 9.5) * 0.35;
    }
    var rough = clamp(mr.g*mat.options.y,0.065,1.);
    var metal = clamp(mr.b*mat.options.x,0.,1.);
    var ksl_discard = false;
    if KSL_ENABLED {
        let time_val = env.clip_info.z + time_phase;
        let ks = ksl_eval_surface(
            v.local_pos,
            v.world,
            n,
            view,
            v.uv,
            v.color,
            time_val,
            mat.custom_p0,
            mat.custom_p1,
            color,
            glow,
            rough,
            metal,
            alpha,
        );
        color = max(ks.base_color, vec3f(0.0));
        glow = max(ks.emissive, vec3f(0.0));
        rough = clamp(ks.roughness, 0.04, 1.0);
        metal = clamp(ks.metallic, 0.0, 1.0);
        alpha = saturate(ks.alpha);
        ksl_discard = ks.discard_frag;
    }
    if alpha < mat.options.z
        || (mat.flags.z < 0.5 && select(!facing, facing, mat.flags.w > 0.5))
        || is_clipped(v.world)
        || (stylized_mode == 4u && dissolve_n < saturate(stylized_param))
        || ksl_discard
    {
        discard;
    }
    if !KSL_ENABLED && mat.flags.x>0.5 && frame.eye.w!=3. && stylized_mode == 0u && mat.physical.z <= 0.01 {
        return vec4f(apply_fog(color+glow,v.world),select(1.,alpha,mat.flags.y>0.5));
    }
    if dot(n,view)<0. { n = -n; }
    if mat.options.w>0. {
        let q = cross(py,n);
        let r = cross(n,px);
        let tangent = q*tx.x+r*ty.x;
        let bitangent = q*tx.y+r*ty.y;
        let strength = mat.emission.w * inverseSqrt(max(1e-20,max(dot(tangent,tangent),dot(bitangent,bitangent))));
        n = safe_unit(n*bump.z + strength*(tangent*bump.x+bitangent*bump.y));
    }
    if stylized_mode == 3u {
        let wp = v.world.xz * (3.5 + saturate(stylized_param) * 4.0);
        let wt = time_phase * 2.2;
        let dx = cos(wp.x * 1.7 + wt) * 0.45
            + cos(wp.x * 3.1 - wp.y * 2.3 + wt * 1.4) * 0.28
            + cos(wp.y * 5.2 + wt * 1.9) * 0.14;
        let dz = sin(wp.y * 1.9 - wt * 1.1) * 0.45
            + sin(wp.x * 2.7 + wp.y * 3.4 - wt * 1.6) * 0.28
            + sin(wp.x * 4.8 - wt * 2.1) * 0.14;
        let amp = 0.08 + saturate(stylized_param) * 0.18;
        n = safe_unit(n + vec3f(dx * amp, 0.0, dz * amp));
        rough = min(rough, 0.12);
    }
    let nv = max(0.001,saturate(dot(n,view)));
    let shadow = visibility(v.world, v.clip.xy);
    let mode = frame.eye.w;

    // Fast bit-identical Wave 5 legacy path when Wave 6/9/Apex lights, HDR, IBL, KSL, and physical extensions are off.
    if !KSL_ENABLED && env.lighting.y < 0.5 && mat.extra.w < 0.5 {
        let l = frame.sun.xyz;
        let h = safe_unit(view+l);
        let nl = saturate(dot(n,l));
        let nh = saturate(dot(n,h));
        let vh = saturate(dot(view,h));
        let a = rough*rough;
        let den = nh*nh*(a*a-1.)+1.;
        let distribution = a*a/(3.141593*den*den+0.000001);
        let k = (rough+1.)*(rough+1.)*0.125;
        let vis = 0.25/(mix(nl,1.,k)*mix(nv,1.,k));
        let f0 = mix(vec3f(0.04),color,metal);
        let fv = 1.-vh;
        let fv2 = fv*fv;
        let fresnel = f0+(1.-f0)*(fv2*fv2*fv);
        let spec = distribution*vis*fresnel;
        let warm = mode==1.;
        let cold = mode==2.;
        let key = select(select(vec3f(1.,0.9,0.78),vec3f(1.4,0.5,0.2),warm),vec3f(0.45,0.68,1.28),cold);
        let sky = select(vec3f(0.54,0.62,0.79),vec3f(0.22,0.38,0.72),cold);
        let fill = mix(vec3f(0.17,0.113,0.105),sky,n.y*0.5+0.5);
        let fnv = 1.-nv;
        let fnv2 = fnv*fnv;
        let fnv3 = fnv2*fnv;
        let indirect = studio(reflect(-view,n),a*0.38)*mix(f0,vec3f(1.),fnv3*fnv2);
        let rim = fnv3*saturate(dot(n,normalize(vec3f(1.,1.,-0.6))));
        let diffuse = color*(1.-metal);
        var result = (diffuse*(1.-fresnel)/3.141593+spec)*nl*shadow*key*4.25 + fill*diffuse + indirect + sky*rim*0.6;
        if mode==3. {
            let level = smoothstep(0.34,0.38,nl*shadow);
            let ink = smoothstep(0.08,0.15,nv);
            result = mix(vec3f(0.008,0.006,0.016), color*mix(vec3f(0.45,0.35,0.55),vec3f(1.2,1.13,0.97),level)+
                vec3f(0.4)*smoothstep(0.955,0.97,nh)*shadow + vec3f(0.85,0.43,0.29)*rim,ink);
        }
        return vec4f(apply_fog(result+glow,v.world),select(1.,alpha,mat.flags.y>0.5));
    }

    // Unified 128-Light Tile-Clustered Forward+ + LTC Area + PMREM/SH9 IBL + PBR-Next + KSL path.
    let ao = select(1.0, mix(1.0, occ_sample, mat.extra.y), mat.extra.z > 0.5);
    let clearcoat = mat.physical.x;
    let cc_rough = clamp(mat.physical.y, 0.04, 1.0);
    let transmission = mat.physical.z;
    let ior = mat.physical.w;
    let sheen_col = mat.sheen.rgb;
    let sheen_rough = clamp(mat.sheen.w, 0.04, 1.0);
    let has_sheen = (sheen_col.r + sheen_col.g + sheen_col.b) > 0.0;
    let iridescence = mat.extra.x;
    let anisotropy = mat.aniso_spec.x;
    let aniso_rot = mat.aniso_spec.y;
    let spec_intensity = mat.aniso_spec.z;
    let thickness = mat.aniso_spec.w;
    let spec_color = mat.spec_color_att_dist.rgb;
    let att_dist = mat.spec_color_att_dist.w;
    let att_col = mat.attenuation_style.rgb;

    let q_tan = cross(py, n);
    let r_tan = cross(n, px);
    let uv_tan = q_tan * tx.x + r_tan * ty.x;
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let raw_tan = select(cross(up_ref, n), uv_tan, dot(uv_tan, uv_tan) > 1e-12);
    let t0 = safe_unit(raw_tan - n * dot(raw_tan, n));
    let b0 = safe_unit(cross(n, t0));
    let cos_a = cos(aniso_rot);
    let sin_a = sin(aniso_rot);
    let t_aniso = t0 * cos_a + b0 * sin_a;
    let b_aniso = -t0 * sin_a + b0 * cos_a;

    let ior_r = (ior - 1.0) / (ior + 1.0);
    let dielectric_f0 = min(vec3f(ior_r * ior_r) * spec_color, vec3f(1.0)) * spec_intensity;
    let base_f0 = mix(dielectric_f0, color, metal);
    let f0_eff = select(
        base_f0,
        mix(base_f0, max(base_f0, vec3f(0.25)) * iridescence_tint(nv, iridescence), iridescence),
        iridescence > 0.0,
    );
    let diffuse_base = color * (1.0 - metal) * (1.0 - transmission);
    let light_count = min(u32(env.lighting.x + 0.5), 128u);
    let ibl_intensity = env.lighting.z;
    let ibl_preset = u32(env.lighting.w + 0.5);
    let has_hdr = env.hdr_env_params.x > 0.5 || env.pmrem_info.z > 0.5;
    let spot_shadow_idx = env.hdr_env_params.w;
    let point_shadow_idx = env.point_shadow_meta.x;
    let sun_dir = env.sun_tonemap.xyz;
    var refl_n = n;
    if anisotropy > 0.01 {
        let aniso_t = cross(b_aniso, view);
        let aniso_n = safe_unit(cross(aniso_t, b_aniso));
        refl_n = safe_unit(mix(n, aniso_n, anisotropy * saturate(5.0 * rough)));
    }
    let refl = reflect(-view, refl_n);
    let fnv5 = pow5(1.0 - nv);
    let fresnel_nv = f0_eff + (vec3f(1.0) - f0_eff) * fnv5;
    let spec_brdf_ibl = multi_scatter_brdf(f0_eff, rough, nv);
    let cc_f_nv = 0.04 + 0.96 * fnv5;

    var result = vec3f(0.0);
    if light_count > 0u {
        var first_dir_idx = 255u;
        for (var d = 0u; d < light_count; d++) {
            if u32(cluster.lights[d].pos_kind.w + 0.5) == 0u {
                first_dir_idx = d;
                break;
            }
        }
        if light_count <= 8u {
            for (var i = 0u; i < light_count; i++) {
                result += eval_single_light(
                    i, v.world, n, t_aniso, b_aniso, anisotropy, view, nv, diffuse_base, f0_eff,
                    rough, clearcoat, cc_rough, sheen_col, sheen_rough, has_sheen,
                    shadow, spot_shadow_idx, point_shadow_idx, first_dir_idx,
                );
            }
        } else {
            let screen_uv = v.clip.xy * frame.options.xy;
            let tx_tile = clamp(u32(screen_uv.x * 16.0), 0u, 15u);
            let ty_tile = clamp(u32((1.0 - screen_uv.y) * 12.0), 0u, 11u);
            let mask = cluster.tile_masks[ty_tile * 16u + tx_tile];
            for (var w = 0u; w < 4u; w++) {
                var bits = mask[w];
                while bits != 0u {
                    let bit_idx = countTrailingZeros(bits);
                    bits &= bits - 1u;
                    let i = w * 32u + bit_idx;
                    if i < light_count {
                        result += eval_single_light(
                            i, v.world, n, t_aniso, b_aniso, anisotropy, view, nv, diffuse_base,
                            f0_eff, rough, clearcoat, cc_rough, sheen_col, sheen_rough, has_sheen,
                            shadow, spot_shadow_idx, point_shadow_idx, first_dir_idx,
                        );
                    }
                }
            }
        }
    } else if !has_hdr && env.ambient_sky.w <= 0.0 && ibl_intensity <= 0.0 {
        let warm = mode == 1.;
        let cold = mode == 2.;
        let key = select(select(vec3f(1.,0.9,0.78),vec3f(1.4,0.5,0.2),warm),vec3f(0.45,0.68,1.28),cold);
        result += shade_direct_pbr(
            n, t_aniso, b_aniso, anisotropy, view, frame.sun.xyz, nv, diffuse_base, f0_eff, rough,
            clearcoat, cc_rough, sheen_col, sheen_rough, has_sheen, key * (4.25 * shadow),
        );
    }

    // Indirect lighting: hemisphere ambient + SH9/PMREM HDR or analytic IBL.
    var indirect_env = vec3f(0.0);
    var ambient_irr = vec3f(0.0);
    if env.ambient_sky.w > 0.0 {
        ambient_irr += mix(env.ambient_ground.rgb, env.ambient_sky.rgb, n.y * 0.5 + 0.5) * env.ambient_sky.w;
    } else if light_count == 0u && ibl_intensity <= 0.0 && !has_hdr {
        let cold = mode == 2.;
        let sky = select(vec3f(0.54,0.62,0.79),vec3f(0.22,0.38,0.72),cold);
        ambient_irr += mix(vec3f(0.17,0.113,0.105), sky, n.y * 0.5 + 0.5);
    }

    if has_hdr {
        ambient_irr += sample_hdr_irradiance(n);
        let ibl_spec_w = select(fresnel_nv, spec_brdf_ibl, env.pmrem_info.z > 0.5);
        indirect_env += sample_hdr_env(refl, rough) * ibl_spec_w;
    } else if ibl_intensity > 0.0 {
        ambient_irr += eval_ibl_irradiance(n, ibl_preset) * ibl_intensity;
        indirect_env += eval_ibl_spec(refl, rough, ibl_preset, sun_dir) * fresnel_nv * ibl_intensity;
    } else if light_count == 0u && env.ambient_sky.w <= 0.0 {
        let a = rough * rough;
        let cold = mode == 2.;
        let sky = select(vec3f(0.54,0.62,0.79),vec3f(0.22,0.38,0.72),cold);
        let fnv = 1.0 - nv;
        let rim = (fnv * fnv * fnv) * saturate(dot(n, normalize(vec3f(1., 1., -0.6))));
        indirect_env += studio(refl, a * 0.38) * fresnel_nv + sky * rim * 0.6;
    }

    var env_layer = (ambient_irr * diffuse_base + indirect_env) * ao;
    if has_sheen {
        let sheen_fres = pow(max(1.0 - nv, 1e-5), 2.5);
        let sheen_env = max(ambient_irr, vec3f(0.22));
        env_layer += sheen_col * (0.25 + 0.75 * sheen_fres) * sheen_env * ao;
    }
    if transmission > 0.0 {
        let refr = refract(-view, n, 1.0 / ior);
        let refr_dir = select(-view, safe_unit(refr), dot(refr, refr) > 1e-6);
        var vol_tint = vec3f(1.0);
        if thickness > 0.0 && att_dist > 0.0 {
            let sigma = -log(max(att_col, vec3f(1e-4))) / max(att_dist, 1e-4);
            vol_tint = exp(-sigma * thickness);
        }
        let sky_mode = u32(env.fog_sky.w + 0.5);
        var refr_bg = vec3f(0.0);
        if sky_mode == 4u {
            refr_bg = env.sky_color_exp.rgb;
        } else if sky_mode == 0u {
            refr_bg = vec3f(0.012, 0.014, 0.022);
        } else if has_hdr {
            refr_bg = sample_hdr_env(refr_dir, rough * 0.65);
        } else {
            let refr_scale = select(1.0, ibl_intensity, ibl_intensity > 0.0);
            refr_bg = eval_ibl_spec(refr_dir, rough * 0.65, ibl_preset, sun_dir) * refr_scale;
        }
        if transmission > 0.01 {
            let screen_uv = v.clip.xy * frame.options.xy;
            let eff_thickness = select(0.22, thickness, thickness > 0.0);
            let refr_world = v.world + refr_dir * eff_thickness;
            let refr_clip = frame.vp * vec4f(refr_world, 1.0);
            let refr_ndc = refr_clip.xy / max(abs(refr_clip.w), 1e-5);
            let proj_uv = vec2f(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5);
            let uv_delta = clamp(proj_uv - screen_uv, vec2f(-0.22), vec2f(0.22));
            let disp = clamp((ior - 1.0) * 0.11 * (1.0 - rough * 2.5), 0.0, 0.075);
            let uv_r = clamp(screen_uv + uv_delta * (1.0 - disp), vec2f(0.001), vec2f(0.999));
            let uv_g = clamp(screen_uv + uv_delta, vec2f(0.001), vec2f(0.999));
            let uv_b = clamp(screen_uv + uv_delta * (1.0 + disp), vec2f(0.001), vec2f(0.999));
            let tap_r = sample_refraction(uv_r, rough, v.clip.xy);
            let tap_g = sample_refraction(uv_g, rough, v.clip.xy);
            let tap_b = sample_refraction(uv_b, rough, v.clip.xy);
            let bg_rgb = max(vec3f(tap_r.r, tap_g.g, tap_b.b), vec3f(0.0));
            let bg_a = saturate(tap_g.a);
            refr_bg = refr_bg * (1.0 - bg_a) + bg_rgb;
        }
        let refr_contrib = refr_bg * vol_tint * color * (vec3f(1.0) - fresnel_nv) * transmission * (1.0 - metal);
        env_layer += refr_contrib;
    }
    if clearcoat > 0.0 {
        var cc_env = vec3f(0.0);
        if has_hdr {
            cc_env = sample_hdr_env(refl, cc_rough);
        } else {
            let cc_scale = select(1.0, ibl_intensity, ibl_intensity > 0.0);
            cc_env = eval_ibl_spec(refl, cc_rough, ibl_preset, sun_dir) * cc_scale;
        }
        env_layer = env_layer * (1.0 - clearcoat * cc_f_nv) + cc_env * (clearcoat * cc_f_nv);
    }
    result += env_layer;

    var out_alpha = select(1., alpha, mat.flags.y > 0.5);
    if mat.flags.y > 0.5 && transmission > 0.0 {
        if transmission > 0.01 {
            out_alpha = mix(alpha, 1.0, transmission);
        } else {
            let f_max = max(fresnel_nv.r, max(fresnel_nv.g, fresnel_nv.b));
            out_alpha = mix(out_alpha, saturate(f_max + (1.0 - transmission) * alpha), transmission);
        }
    }

    if stylized_mode == 1u {
        let bands = clamp(floor(2.0 + saturate(stylized_param) * 4.0), 2.0, 6.0);
        var toon_l = frame.sun.xyz;
        if light_count > 0u && u32(cluster.lights[0].pos_kind.w + 0.5) == 0u {
            toon_l = safe_unit(-cluster.lights[0].dir_range.xyz);
        }
        let nl_raw = saturate(dot(n, toon_l)) * shadow;
        let q_nl = (floor(nl_raw * bands) + 0.35) / bands;
        let h_toon = safe_unit(view + toon_l);
        let spec_band = smoothstep(0.92, 0.95, saturate(dot(n, h_toon))) * shadow;
        let rim = pow(max(1.0 - nv, 0.0), 3.0) * 0.75;
        let outline = smoothstep(0.12, 0.22, nv);
        let cel = color * mix(vec3f(0.28, 0.30, 0.42), vec3f(1.25, 1.22, 1.15), saturate(q_nl))
            + vec3f(0.55) * spec_band
            + vec3f(0.45, 0.65, 0.95) * rim;
        result = mix(vec3f(0.03, 0.03, 0.06), cel, outline);
    } else if stylized_mode == 2u {
        let freq = 24.0 + saturate(stylized_param) * 40.0;
        let scan = 0.55 + 0.45 * sin(v.world.y * freq - time_phase * 8.0);
        let fres = pow(max(1.0 - nv, 0.0), 1.8);
        let holo_col = mix(vec3f(0.10, 0.85, 1.25), color * 1.4 + vec3f(0.1, 0.7, 1.0), 0.45);
        result = holo_col * (0.28 + 1.45 * fres) * scan;
        if mat.flags.y > 0.5 {
            out_alpha = saturate(0.25 + 0.75 * fres) * scan;
        }
    } else if stylized_mode == 3u {
        let water_fres = 0.04 + 0.96 * fnv5;
        var water_refl = vec3f(0.0);
        if has_hdr {
            water_refl = sample_hdr_env(refl, 0.08);
        } else {
            water_refl = eval_ibl_spec(refl, 0.08, ibl_preset, sun_dir);
        }
        result = mix(result * vec3f(0.55, 0.88, 1.05) + vec3f(0.02, 0.14, 0.22), water_refl, saturate(water_fres * 0.85));
    } else if stylized_mode == 4u {
        let threshold = saturate(stylized_param);
        let edge = 1.0 - smoothstep(0.0, 0.10, dissolve_n - threshold);
        result += mix(vec3f(0.15, 0.85, 1.6), vec3f(2.8, 0.95, 0.2), edge) * edge * 2.2;
    } else if stylized_mode == 5u {
        // Native VRMC_materials_mtoon 2-band cel shading + parametric Fresnel rim.
        let shade_tint = mat.custom_p0.rgb;
        let shift = mat.custom_p0.w;
        let toony = clamp(mat.stylized.z, 0.0, 1.0);
        let rim_col = mat.custom_p1.rgb;
        let rim_pow = max(mat.custom_p1.w, 0.001);
        let rim_lift = mat.stylized.w;
        let feather = max(1.0 - toony, 1e-4);
        let lit_col = color;
        let shade_col = color * shade_tint;
        var mtoon_direct = vec3f(0.0);
        if light_count > 0u {
            var first_dir_idx = 255u;
            for (var d = 0u; d < light_count; d++) {
                if u32(cluster.lights[d].pos_kind.w + 0.5) == 0u {
                    first_dir_idx = d;
                    break;
                }
            }
            let count_eval = min(light_count, 8u);
            for (var i = 0u; i < count_eval; i++) {
                let lt = cluster.lights[i];
                let kind = u32(lt.pos_kind.w + 0.5);
                var ml = vec3f(0.0, 1.0, 0.0);
                var att = 1.0;
                var vis = 1.0;
                if kind == 0u {
                    ml = safe_unit(-lt.dir_range.xyz);
                    if spot_shadow_idx < -0.5 && i == first_dir_idx {
                        vis = shadow;
                    }
                } else if kind == 1u || kind == 2u {
                    let to_l = lt.pos_kind.xyz - v.world;
                    let dist = length(to_l);
                    ml = to_l / max(dist, 1e-5);
                    let ratio = dist / max(lt.dir_range.w, 1e-4);
                    let r2 = ratio * ratio;
                    let win = saturate(1.0 - r2 * r2);
                    att = (win * win) / (dist * dist + 1.0);
                    if kind == 1u {
                        if point_shadow_idx >= -0.5 && i == u32(point_shadow_idx + 0.5) {
                            vis = visibility_point(v.world);
                        }
                    } else {
                        let cos_theta = dot(-ml, safe_unit(lt.dir_range.xyz));
                        let cos_in = lt.cone_area.x;
                        let cos_out = lt.cone_area.y;
                        let st = saturate((cos_theta - cos_out) / max(cos_in - cos_out, 1e-4));
                        att *= st * st * (3.0 - 2.0 * st);
                        if spot_shadow_idx >= -0.5 && i == u32(spot_shadow_idx + 0.5) {
                            vis = shadow;
                        }
                    }
                } else {
                    ml = safe_unit(lt.pos_kind.xyz - v.world);
                    att = 0.5;
                }
                let shade_t = saturate((dot(n, ml) + shift + feather) / (2.0 * feather)) * vis;
                mtoon_direct += mix(shade_col, lit_col, shade_t) * (lt.color_intensity.rgb * att);
            }
        } else {
            let warm = mode == 1.;
            let cold = mode == 2.;
            let key = select(
                select(vec3f(1.06, 1.02, 0.96), vec3f(1.25, 0.82, 0.65), warm),
                vec3f(0.78, 0.90, 1.22),
                cold,
            );
            let ml = frame.sun.xyz;
            let shade_t = saturate((dot(n, ml) + shift + feather) / (2.0 * feather)) * shadow;
            mtoon_direct = mix(shade_col, lit_col, shade_t) * key;
        }
        let legacy_mtoon = light_count == 0u && env.ambient_sky.w <= 0.0 && ibl_intensity <= 0.0 && !has_hdr;
        let gi = select(ambient_irr, vec3f(0.0), legacy_mtoon);
        let rim_dot = saturate(1.0 - nv + rim_lift);
        let rim_term = select(vec3f(0.0), rim_col * pow(rim_dot, rim_pow), rim_dot > 1e-5);
        result = (mtoon_direct + shade_col * gi) * ao + rim_term;
    }

    if mode == 3. && stylized_mode == 0u && !KSL_ENABLED {
        let l = frame.sun.xyz;
        let h = safe_unit(view + l);
        let nl = saturate(dot(n, l));
        let nh = saturate(dot(n, h));
        let fnv = 1.0 - nv;
        let rim = (fnv * fnv * fnv) * saturate(dot(n, normalize(vec3f(1., 1., -0.6))));
        let level = smoothstep(0.34, 0.38, nl * shadow);
        let ink = smoothstep(0.08, 0.15, nv);
        result = mix(
            vec3f(0.008, 0.006, 0.016),
            color * mix(vec3f(0.45, 0.35, 0.55), vec3f(1.2, 1.13, 0.97), level)
                + vec3f(0.4) * smoothstep(0.955, 0.97, nh) * shadow
                + vec3f(0.85, 0.43, 0.29) * rim,
            ink,
        );
    }
    return vec4f(apply_fog(result + glow, v.world), out_alpha);
}

@fragment fn fs_main(v: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return eval_main_fragment(v, front);
}

struct WboitOut {
    @location(0) accum: vec4f,
    @location(1) reveal: vec4f,
}

@fragment fn fs_wboit(v: Out, @builtin(front_facing) front: bool) -> WboitOut {
    let shaded = eval_main_fragment(v, front);
    let a = clamp(shaded.a, 0.0, 1.0);
    if a <= 0.001 {
        discard;
    }
    let z_inv = clamp(1.0 - v.clip.z, 0.01, 1.0);
    let w = clamp(a * (0.03 + 10.0 * z_inv * z_inv * z_inv), 1e-2, 3e3);
    return WboitOut(
        vec4f(shaded.rgb * a * w, a * w),
        vec4f(a, a, a, a),
    );
}

@fragment fn fs_wire(v:Out)->@location(0) vec4f{
    if is_clipped(v.world) { discard; }
    return vec4f(sqrt(max(mat.base.rgb*v.color.rgb,vec3f(0.)))+vec3f(0.11,0.085,0.045),1.);
}

// Vertex-only uniforms fit the minimum 16 KiB WebGL 2 uniform block.
@group(0) @binding(1) var<uniform> joints: array<mat4x4f,256>;
@group(0) @binding(2) var<uniform> projected_joints: array<mat4x4f,256>;
struct Weights {
    @location(11) index: vec4u,
    @location(12) weight: vec4f,
}
fn skin(w: Weights) -> mat4x4f {
    var m = joints[w.index.x];
    if w.weight.y>0. {
        m = m*w.weight.x + joints[w.index.y]*w.weight.y;
        if w.weight.z>0. {
            m += joints[w.index.z]*w.weight.z;
            if w.weight.w>0. { m += joints[w.index.w]*w.weight.w; }
        }
    }
    return m;
}
fn skin_point(p: vec3f, w: Weights) -> vec3f {
    let p4 = vec4f(p,1.);
    var q = (joints[w.index.x]*p4).xyz;
    if w.weight.y>0. {
        q = q*w.weight.x + (joints[w.index.y]*p4).xyz*w.weight.y;
        if w.weight.z>0. {
            q += (joints[w.index.z]*p4).xyz*w.weight.z;
            if w.weight.w>0. { q += (joints[w.index.w]*p4).xyz*w.weight.w; }
        }
    }
    return q;
}
fn posed(v: In, w: Weights) -> In {
    var result = v;
    let m = skin(w);
    result.p = (m * vec4f(v.p,1.)).xyz;
    let sizes = max(max(abs(m[0].xyz),abs(m[1].xyz)),abs(m[2].xyz));
    let scale = max(max(sizes.x,sizes.y),sizes.z);
    let divisor = select(1.,scale,scale>0.);
    let a = m[0].xyz/divisor;
    let b = m[1].xyz/divisor;
    let c = m[2].xyz/divisor;
    let cof = mat3x3f(cross(b,c),cross(c,a),cross(a,b));
    let det = dot(a,cof[0]);
    let n = select(mat3x3f(a,b,c)*v.n, (cof*v.n)*sign(det), det != 0.);
    let mag = max(max(abs(n.x),abs(n.y)),abs(n.z));
    result.n = select(v.n, safe_unit(n/select(1.,mag,mag>0.)), mag>0.);
    return result;
}
@vertex fn vs_skin(v: In, w: Weights) -> Out { return vertex(posed(v,w),frame.vp); }
@vertex fn vs_skin_shadow(v: ColorIn, w: Weights) -> ShadowOut {
    return shadow_vertex(v,skin_point(v.p,w));
}
@vertex fn vs_skin_shadow_opaque(v: ShadowOpaqueIn, w: Weights) -> @builtin(position) vec4f {
    return shadow_opaque(v,skin_point(v.p,w));
}

// GPU Morph Targets (@group(3) bindings 0, 1; only bound by morph pipelines).
struct MorphParams {
    pairs: array<vec4f, 16>,
    counts: vec4<u32>,
}
@group(3) @binding(0) var<storage, read> morph_deltas: array<vec4f>;
@group(3) @binding(1) var<uniform> morph_params: MorphParams;

fn morph_pos_only(p_in: vec3f, vid: u32) -> vec3f {
    let vcount = morph_params.counts.x;
    let active_n = min(morph_params.counts.y, 32u);
    var pos = p_in;
    for (var p = 0u; p < active_n; p++) {
        let pair = morph_params.pairs[p >> 1u];
        let tid = u32(select(pair.z, pair.x, (p & 1u) == 0u));
        let w = select(pair.w, pair.y, (p & 1u) == 0u);
        if abs(w) > 1e-6 {
            pos += morph_deltas[tid * vcount + vid].xyz * w;
        }
    }
    return pos;
}

fn apply_morph(v_in: In, vid: u32) -> In {
    var v = v_in;
    let vcount = morph_params.counts.x;
    let active_n = min(morph_params.counts.y, 32u);
    let has_n = morph_params.counts.z != 0u;
    let n_base = morph_params.counts.w * vcount;
    var pos = v.p;
    var nrm = v.n;
    for (var p = 0u; p < active_n; p++) {
        let pair = morph_params.pairs[p >> 1u];
        let tid = u32(select(pair.z, pair.x, (p & 1u) == 0u));
        let w = select(pair.w, pair.y, (p & 1u) == 0u);
        if abs(w) > 1e-6 {
            let idx = tid * vcount + vid;
            pos += morph_deltas[idx].xyz * w;
            if has_n {
                nrm += morph_deltas[n_base + idx].xyz * w;
            }
        }
    }
    v.p = pos;
    if has_n && dot(nrm, nrm) > 1e-12 {
        v.n = safe_unit(nrm);
    }
    return v;
}

@vertex fn vs_morph(@builtin(vertex_index) vid: u32, v: In) -> Out {
    return vertex(apply_morph(v, vid), frame.vp);
}
@vertex fn vs_morph_shadow(@builtin(vertex_index) vid: u32, v: ColorIn) -> ShadowOut {
    return shadow_vertex(v, morph_pos_only(v.p, vid));
}
@vertex fn vs_morph_shadow_opaque(@builtin(vertex_index) vid: u32, v: ShadowOpaqueIn) -> @builtin(position) vec4f {
    return shadow_opaque(v, morph_pos_only(v.p, vid));
}
@vertex fn vs_skin_morph(@builtin(vertex_index) vid: u32, v: In, w: Weights) -> Out {
    return vertex(posed(apply_morph(v, vid), w), frame.vp);
}
@vertex fn vs_skin_morph_shadow(@builtin(vertex_index) vid: u32, v: ColorIn, w: Weights) -> ShadowOut {
    return shadow_vertex(v, skin_point(morph_pos_only(v.p, vid), w));
}
@vertex fn vs_skin_morph_shadow_opaque(@builtin(vertex_index) vid: u32, v: ShadowOpaqueIn, w: Weights) -> @builtin(position) vec4f {
    return shadow_opaque(v, skin_point(morph_pos_only(v.p, vid), w));
}

// Mega-Buffer Batching (@group(3) binding 2; only bound by mega-batch pipelines).
struct MegaPose {
    a: vec4f, b: vec4f, c: vec4f, d: vec4f,
    nx: vec4f, ny: vec4f, nz: vec4f,
}
@group(3) @binding(2) var<storage, read> mega_poses: array<MegaPose>;

struct MegaIn {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) draw_id: u32,
}
struct MegaShadowOpaqueIn {
    @location(0) p: vec3f,
    @location(4) draw_id: u32,
}
struct MegaShadowIn {
    @location(0) p: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) draw_id: u32,
}

@vertex fn vs_mega(v: MegaIn) -> Out {
    let mp = mega_poses[v.draw_id];
    let model = mat4x4f(mp.a, mp.b, mp.c, mp.d);
    let p = model * vec4f(v.p, 1.0);
    let n = mat3x3f(mp.nx.xyz, mp.ny.xyz, mp.nz.xyz) * v.n;
    return Out(
        frame.vp * p,
        p.xyz,
        n,
        v.uv,
        v.color,
        sign(dot(cross(mp.a.xyz, mp.b.xyz), mp.c.xyz)),
        v.p,
    );
}
@vertex fn vs_mega_shadow_opaque(v: MegaShadowOpaqueIn) -> @builtin(position) vec4f {
    let mp = mega_poses[v.draw_id];
    let model = mat4x4f(mp.a, mp.b, mp.c, mp.d);
    return frame.light_vp * (model * vec4f(v.p, 1.0));
}
@vertex fn vs_mega_shadow(v: MegaShadowIn) -> ShadowOut {
    let mp = mega_poses[v.draw_id];
    let model = mat4x4f(mp.a, mp.b, mp.c, mp.d);
    return ShadowOut(
        frame.light_vp * (model * vec4f(v.p, 1.0)),
        uv(v.uv, 0u),
        v.color.a * mat.base.a,
    );
}

// Unlit geometry has no normal, shadow, roughness or view-space work.
struct ColorOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f, @location(1) emissive_uv: vec2f, @location(2) color: vec4f, @location(3) handed: f32,
}
fn color_vertex(v: ColorIn, p: vec3f) -> ColorOut {
    let model = mat4x4f(v.a,v.b,v.c,v.d);
    return ColorOut(
        frame.vp*(model*vec4f(p,1.)),
        uv(v.uv,0u),
        uv(v.uv,6u),
        v.color,
        sign(dot(cross(v.a.xyz,v.b.xyz),v.c.xyz)),
    );
}
@vertex fn vs_color(v: ColorIn) -> ColorOut { return color_vertex(v,v.p); }
@vertex fn vs_skin_color(v: ColorIn, w: Weights) -> ColorOut {
    return color_vertex(v,skin_point(v.p,w));
}
@fragment fn fs_color(v: ColorOut,@builtin(front_facing) front:bool) -> @location(0) vec4f {
    let albedo = textureSample(base_map,base_sampler,v.uv);
    let alpha = mat.base.a*v.color.a*albedo.a;
    let glow = mat.emission.xyz*textureSample(emissive_map,emissive_sampler,v.emissive_uv).rgb;
    let facing = front == (v.handed > 0.);
    if alpha < mat.options.z || (mat.flags.z < 0.5 && select(!facing, facing, mat.flags.w > 0.5)) { discard; }
    return vec4f(albedo.rgb*mat.base.rgb*v.color.rgb + glow, select(1.,alpha,mat.flags.y>0.5));
}
struct TexturedIn {
    @location(0) p: vec3f, @location(2) uv: vec2f,
    @location(4) a: vec4f, @location(5) b: vec4f, @location(6) c: vec4f, @location(7) d: vec4f,
}
struct TexturedOut {
    @builtin(position) clip: vec4f, @location(0) uv: vec2f,
}
fn textured(v: TexturedIn, p: vec3f) -> TexturedOut {
    let model = mat4x4f(v.a,v.b,v.c,v.d);
    return TexturedOut(frame.vp*(model*vec4f(p,1.)),uv(v.uv,0u));
}
@vertex fn vs_opaque(v: TexturedIn) -> TexturedOut { return textured(v,v.p); }
@vertex fn vs_skin_opaque(v: TexturedIn, w: Weights) -> TexturedOut {
    return textured(v,skin_point(v.p,w));
}
@fragment fn fs_opaque(v: TexturedOut) -> @location(0) vec4f {
    let rgb = textureSample(base_map,base_sampler,v.uv).rgb;
    return vec4f(rgb*mat.base.rgb,1.);
}

@vertex fn vs_projected(@location(0) p: vec3f, @location(2) coord: vec2f, w: Weights) -> TexturedOut {
    let p4 = vec4f(p,1.);
    var clip = projected_joints[w.index.x]*p4;
    if w.weight.y>0. {
        clip = clip*w.weight.x + (projected_joints[w.index.y]*p4)*w.weight.y;
        if w.weight.z>0. {
            clip += (projected_joints[w.index.z]*p4)*w.weight.z;
            if w.weight.w>0. { clip += (projected_joints[w.index.w]*p4)*w.weight.w; }
        }
    }
    return TexturedOut(clip,uv(coord,0u));
}
@fragment fn fs_cutout(v: TexturedOut) -> @location(0) vec4f {
    let c = textureSample(base_map,base_sampler,v.uv);
    let alpha = mat.base.a*c.a;
    if alpha<mat.options.z { discard; }
    return vec4f(c.rgb*mat.base.rgb,select(1.,alpha,mat.flags.y>0.5));
}

struct LineOut {
    @builtin(position) clip: vec4f,
    @location(0) color: vec4f,
}

@vertex fn vs_line(@location(0) pos: vec3f, @location(1) color: vec4f) -> LineOut {
    return LineOut(frame.vp * vec4f(pos, 1.0), color);
}

@fragment fn fs_line(v: LineOut) -> @location(0) vec4f {
    let a = saturate(v.color.a);
    if a < 0.005 {
        discard;
    }
    return vec4f(max(v.color.rgb, vec3f(0.0)), a);
}

struct SpriteOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
}

@vertex fn vs_sprite(
    @builtin(vertex_index) vid: u32,
    @location(0) pos_size: vec4f,
    @location(1) color: vec4f,
    @location(2) uv_rect: vec4f,
) -> SpriteOut {
    var corners = array<vec2f, 6>(
        vec2f(-0.5, -0.5),
        vec2f( 0.5, -0.5),
        vec2f( 0.5,  0.5),
        vec2f(-0.5, -0.5),
        vec2f( 0.5,  0.5),
        vec2f(-0.5,  0.5),
    );
    var uvs = array<vec2f, 6>(
        vec2f(0.0, 1.0),
        vec2f(1.0, 1.0),
        vec2f(1.0, 0.0),
        vec2f(0.0, 1.0),
        vec2f(1.0, 0.0),
        vec2f(0.0, 0.0),
    );
    let idx = vid % 6u;
    let corner = corners[idx];
    let q_uv = uvs[idx];
    let cam_right = env.cam_right_shadow.xyz;
    let cam_up = env.cam_up_fxaa.xyz;
    let world = pos_size.xyz + (cam_right * corner.x + cam_up * corner.y) * pos_size.w;
    let tex_uv = mix(uv_rect.xy, uv_rect.zw, q_uv);
    return SpriteOut(frame.vp * vec4f(world, 1.0), tex_uv, color);
}

@fragment fn fs_sprite(v: SpriteOut) -> @location(0) vec4f {
    let texel = textureSample(base_map, base_sampler, v.uv);
    let alpha = saturate(v.color.a * texel.a);
    if alpha < 0.01 {
        discard;
    }
    return vec4f(max(v.color.rgb * texel.rgb, vec3f(0.0)), alpha);
}

struct ParticleOut {
    @builtin(position) clip: vec4f,
    @location(0) quad_uv: vec2f,
    @location(1) color: vec4f,
}

@vertex fn vs_particle(
    @builtin(vertex_index) vid: u32,
    @location(0) pos_size: vec4f,
    @location(1) color: vec4f,
) -> ParticleOut {
    var corners = array<vec2f, 6>(
        vec2f(-0.5, -0.5),
        vec2f( 0.5, -0.5),
        vec2f( 0.5,  0.5),
        vec2f(-0.5, -0.5),
        vec2f( 0.5,  0.5),
        vec2f(-0.5,  0.5),
    );
    let corner = corners[vid % 6u];
    let cam_right = env.cam_right_shadow.xyz;
    let cam_up = env.cam_up_fxaa.xyz;
    let world = pos_size.xyz + (cam_right * corner.x + cam_up * corner.y) * pos_size.w;
    return ParticleOut(frame.vp * vec4f(world, 1.0), corner, color);
}

@fragment fn fs_particle(v: ParticleOut) -> @location(0) vec4f {
    let soft = smoothstep(0.5, 0.08, length(v.quad_uv));
    let alpha = saturate(v.color.a) * soft;
    if alpha < 0.01 {
        discard;
    }
    return vec4f(max(v.color.rgb, vec3f(0.0)), alpha);
}
