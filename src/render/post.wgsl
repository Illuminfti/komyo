struct Frame {
    vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f, view: mat4x4f, proj: mat4x4f,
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
@group(1) @binding(0) var scene: texture_2d<f32>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var bloom_tex: texture_2d<f32>;
@group(1) @binding(3) var depth_tex: texture_2d<f32>;
@group(2) @binding(0) var<uniform> env: EnvBlock;
@group(2) @binding(1) var env_map: texture_2d<f32>;
@group(2) @binding(2) var env_sampler: sampler;

const KSL_POST_ENABLED: bool = false;
// __KSL_POST_HOOK_START__
fn ksl_eval_post(
    scene_color: vec3<f32>,
    screen_uv: vec2<f32>,
    depth: f32,
    time: f32,
    p0: vec4<f32>,
    p1: vec4<f32>,
) -> vec3<f32> {
    return scene_color;
}
// __KSL_POST_HOOK_END__

struct Full { @builtin(position) clip:vec4f, @location(0) uv:vec2f }
@vertex fn vs_post(@builtin(vertex_index) i:u32)->Full{
    let p=vec2f(f32((i<<1u)&2u),f32(i&2u));
    return Full(vec4f(p*2.-1.,0.,1.),p*vec2f(1.,-1.)+vec2f(0.,1.));
}

fn safe_unit(v: vec3f) -> vec3f {
    return v * inverseSqrt(max(1e-22, dot(v, v)));
}

fn film(x:vec3f)->vec3f{
    return saturate((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14));
}

fn tonemap_agx(color: vec3f) -> vec3f {
    let agx_mat = mat3x3f(
        vec3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3f(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3f(
        vec3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3f(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    var val = agx_mat * max(color, vec3f(0.0));
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    val = clamp(log2(max(val, vec3f(1e-10))), vec3f(min_ev), vec3f(max_ev));
    val = (val - vec3f(min_ev)) / (max_ev - min_ev);
    let x2 = val * val;
    let x4 = x2 * x2;
    val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4
        - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - vec3f(0.00232);
    val = saturate(agx_mat_inv * val);
    return pow(max(val, vec3f(0.0)), vec3f(2.2));
}

fn tonemap_neutral(c_in: vec3f) -> vec3f {
    let c = max(c_in, vec3f(0.0));
    let start_compression = 0.76;
    let desaturation = 0.15;
    let x = min(c.r, min(c.g, c.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = c - vec3f(offset);
    let peak = max(color.r, max(color.g, color.b));
    if peak < start_compression {
        return saturate(color);
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return saturate(mix(color, vec3f(new_peak), g));
}

fn tonemap_reinhard(c: vec3f) -> vec3f {
    let x = max(c, vec3f(0.0));
    return x / (vec3f(1.0) + x);
}

fn apply_tonemap(c: vec3f, mode: u32) -> vec3f {
    if mode == 1u {
        return tonemap_agx(c);
    }
    if mode == 2u {
        return tonemap_neutral(c);
    }
    if mode == 3u {
        return tonemap_reinhard(c);
    }
    if mode == 4u {
        return saturate(c);
    }
    return film(c);
}

fn hash31(p: vec3f) -> f32 {
    var q = fract(p * 0.1031);
    q += vec3f(dot(q, q.yzx + vec3f(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn sky_ray_dir(uv_coord: vec2f) -> vec3f {
    let ndc = vec2f(uv_coord.x * 2.0 - 1.0, 1.0 - uv_coord.y * 2.0);
    let p0 = env.inv_vp * vec4f(ndc, 0.0, 1.0);
    let p1 = env.inv_vp * vec4f(ndc, 0.5, 1.0);
    let w0 = p0.xyz / select(1.0, p0.w, abs(p0.w) > 1e-6);
    let w1 = p1.xyz / select(1.0, p1.w, abs(p1.w) > 1e-6);
    return safe_unit(w1 - w0);
}

fn dir_to_equirect_uv(dir: vec3f, rot: f32) -> vec2f {
    let d = safe_unit(dir);
    let u = fract((atan2(d.z, d.x) + rot) / 6.2831853 + 0.5);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) / 3.14159265, 0.001, 0.999);
    return vec2f(u, v);
}

fn eval_sky_linear(uv_coord: vec2f) -> vec3f {
    let sky_mode = u32(env.fog_sky.w + 0.5);
    if sky_mode == 4u {
        return env.sky_color_exp.rgb;
    }
    if env.hdr_env_params.x > 0.5 {
        let dir = sky_ray_dir(uv_coord);
        let uv_env = dir_to_equirect_uv(dir, env.hdr_env_params.z);
        let s = textureSampleLevel(env_map, env_sampler, uv_env, 0.0);
        let rgb = select(s.rgb, s.rgb * (s.a * 16.0), env.hdr_env_params.x > 1.5);
        return rgb * env.hdr_env_params.y;
    }
    if sky_mode == 0u {
        let p = (uv_coord - 0.5) * vec2f(frame.options.w, 1.0);
        let halo = exp(-dot(p, p) * 5.5);
        let cool = frame.eye.w == 2.0;
        let warm = frame.eye.w == 1.0;
        var backdrop = vec3f(0.044, 0.046, 0.06) + vec3f(0.092, 0.097, 0.123) * halo;
        if warm { backdrop += vec3f(0.135, 0.031, 0.004) * halo; }
        if cool { backdrop += vec3f(0.01, 0.05, 0.115) * halo; }
        return pow(max(backdrop, vec3f(0.0)), vec3f(2.2));
    }
    let dir = sky_ray_dir(uv_coord);
    let sun_dir = env.sun_tonemap.xyz;
    let y = clamp(dir.y, -1.0, 1.0);
    let horizon_t = pow(max(1.0 - max(y, 0.0), 1e-5), 3.2);
    let sun_dot = max(dot(dir, sun_dir), 0.0);

    if sky_mode == 1u {
        let zenith = vec3f(0.08, 0.24, 0.68);
        let horizon = vec3f(0.58, 0.76, 0.94);
        var sky = mix(zenith, horizon, horizon_t);
        let mie = pow(max(sun_dot, 1e-5), 16.0) * vec3f(0.45, 0.38, 0.25);
        let disc = smoothstep(0.9985, 0.9996, sun_dot) * vec3f(4.0, 3.6, 2.8);
        sky += mie + disc;
        let ground = mix(vec3f(0.22, 0.23, 0.25), vec3f(0.08, 0.09, 0.10), saturate(-y * 3.0));
        return mix(ground, sky, smoothstep(-0.04, 0.02, y));
    }
    if sky_mode == 2u {
        let zenith = vec3f(0.04, 0.07, 0.22);
        let mid = vec3f(0.42, 0.16, 0.24);
        let horizon = vec3f(1.25, 0.42, 0.12);
        var sky = mix(zenith, mid, pow(max(1.0 - max(y, 0.0), 1e-5), 1.6));
        sky = mix(sky, horizon, horizon_t);
        let glow = pow(max(sun_dot, 1e-5), 10.0) * vec3f(0.95, 0.36, 0.10);
        let disc = smoothstep(0.998, 0.9995, sun_dot) * vec3f(5.0, 2.6, 1.1);
        sky += glow + disc;
        let ground = mix(vec3f(0.12, 0.06, 0.05), vec3f(0.03, 0.02, 0.025), saturate(-y * 3.0));
        return mix(ground, sky, smoothstep(-0.04, 0.02, y));
    }
    let zenith = vec3f(0.006, 0.011, 0.035);
    let horizon = vec3f(0.025, 0.042, 0.085);
    var sky = mix(zenith, horizon, horizon_t);
    let moon_glow = pow(max(sun_dot, 1e-5), 24.0) * vec3f(0.12, 0.18, 0.28);
    let moon_disc = smoothstep(0.999, 0.9997, sun_dot) * vec3f(1.6, 1.7, 1.9);
    sky += moon_glow + moon_disc;
    if y > 0.02 {
        let cell = floor(dir * 260.0);
        let h = hash31(cell);
        if h > 0.9965 {
            let twinkle = (h - 0.9965) / 0.0035;
            let tint = mix(vec3f(0.8, 0.88, 1.0), vec3f(1.0, 0.92, 0.78), hash31(cell + vec3f(17.0)));
            sky += tint * (0.45 + 1.8 * twinkle * twinkle) * smoothstep(0.02, 0.15, y);
        }
    }
    let ground = vec3f(0.008, 0.010, 0.016);
    return mix(ground, sky, smoothstep(-0.03, 0.02, y));
}

fn bloom_prefilter(c: vec3f, threshold: f32) -> vec3f {
    let brightness = max(c.r, max(c.g, c.b));
    let knee = max(threshold * 0.15, 0.05);
    let rq = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(brightness - threshold, (rq * rq) / (4.0 * knee));
    let scale = contrib / max(brightness, 1e-5);
    return min(c * scale, vec3f(12.0));
}

@fragment fn fs_bloom_extract(v: Full) -> @location(0) vec4f {
    let texel = vec2f(1.0) / vec2f(textureDimensions(scene));
    let o = texel * 0.5;
    let s0 = max(textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x, -o.y), 0.0).rgb, vec3f(0.0));
    let s1 = max(textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x, -o.y), 0.0).rgb, vec3f(0.0));
    let s2 = max(textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x,  o.y), 0.0).rgb, vec3f(0.0));
    let s3 = max(textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x,  o.y), 0.0).rgb, vec3f(0.0));
    let avg = (s0 + s1 + s2 + s3) * 0.25;
    return vec4f(bloom_prefilter(avg, env.post_fx.y), 1.0);
}

@fragment fn fs_bloom_down(v: Full) -> @location(0) vec4f {
    let texel = vec2f(1.0) / vec2f(textureDimensions(scene));
    let o = texel * max(env.post_fx.z, 0.25);
    let c = textureSampleLevel(scene, linear_sampler, v.uv, 0.0).rgb * 0.5;
    let d0 = textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x, -o.y), 0.0).rgb;
    let d1 = textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x, -o.y), 0.0).rgb;
    let d2 = textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x,  o.y), 0.0).rgb;
    let d3 = textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x,  o.y), 0.0).rgb;
    return vec4f(c + (d0 + d1 + d2 + d3) * 0.125, 1.0);
}

@fragment fn fs_bloom_up(v: Full) -> @location(0) vec4f {
    let texel = vec2f(1.0) / vec2f(textureDimensions(scene));
    let o = texel * max(env.post_fx.z, 0.25);
    var sum = vec3f(0.0);
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x * 2.0, 0.0), 0.0).rgb;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x * 2.0, 0.0), 0.0).rgb;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f(0.0, -o.y * 2.0), 0.0).rgb;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f(0.0,  o.y * 2.0), 0.0).rgb;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x, -o.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x, -o.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f(-o.x,  o.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(scene, linear_sampler, v.uv + vec2f( o.x,  o.y), 0.0).rgb * 2.0;
    let finer = max(textureSampleLevel(bloom_tex, linear_sampler, v.uv, 0.0).rgb, vec3f(0.0));
    return vec4f(sum / 12.0 + finer * 0.5, 1.0);
}

@fragment fn fs_wboit_compose(v: Full) -> @location(0) vec4f {
    let accum = textureSampleLevel(scene, linear_sampler, v.uv, 0.0);
    let reveal = textureSampleLevel(bloom_tex, linear_sampler, v.uv, 0.0).r;
    if accum.a <= 1e-4 || reveal >= 0.9999 {
        discard;
    }
    let avg = clamp(accum.rgb / max(accum.a, 1e-4), vec3f(0.0), vec3f(65504.0));
    return vec4f(avg, clamp(1.0 - reveal, 0.0, 1.0));
}

fn ign_post(pos: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pos, vec2f(0.06711056, 0.00583715))));
}

fn load_depth_px(px: vec2i, dims: vec2i) -> f32 {
    let clamped = clamp(px, vec2i(0), dims - vec2i(1));
    return textureLoad(depth_tex, clamped, 0).r;
}

fn reconstruct_world(uv_coord: vec2f, depth: f32) -> vec3f {
    let ndc = vec2f(uv_coord.x * 2.0 - 1.0, 1.0 - uv_coord.y * 2.0);
    let world = env.inv_vp * vec4f(ndc, depth, 1.0);
    return world.xyz / select(1.0, world.w, abs(world.w) > 1e-6);
}

fn linear_depth_at(uv_coord: vec2f, depth: f32) -> f32 {
    let world = reconstruct_world(uv_coord, depth);
    return max(dot(world - frame.eye.xyz, env.depth_flags.xyz), 0.001);
}

fn reconstruct_normal(px: vec2i, dims: vec2i, inv_dims: vec2f, p0: vec3f, center_d: f32) -> vec3f {
    let px_r = min(px + vec2i(1, 0), dims - vec2i(1));
    let px_l = max(px - vec2i(1, 0), vec2i(0));
    let px_d = min(px + vec2i(0, 1), dims - vec2i(1));
    let px_u = max(px - vec2i(0, 1), vec2i(0));
    let dr = load_depth_px(px_r, dims);
    let dl = load_depth_px(px_l, dims);
    let dd = load_depth_px(px_d, dims);
    let du = load_depth_px(px_u, dims);
    let pr = reconstruct_world((vec2f(px_r) + 0.5) * inv_dims, dr);
    let pl = reconstruct_world((vec2f(px_l) + 0.5) * inv_dims, dl);
    let pd = reconstruct_world((vec2f(px_d) + 0.5) * inv_dims, dd);
    let pu = reconstruct_world((vec2f(px_u) + 0.5) * inv_dims, du);
    let use_r = (px.x == 0) || ((px.x < dims.x - 1) && abs(dr - center_d) < abs(center_d - dl));
    let use_d = (px.y == 0) || ((px.y < dims.y - 1) && abs(dd - center_d) < abs(center_d - du));
    let dpx = select(p0 - pl, pr - p0, use_r);
    let dpy = select(p0 - pu, pd - p0, use_d);
    var n0 = safe_unit(cross(dpy, dpx));
    let to_eye = safe_unit(frame.eye.xyz - p0);
    if dot(n0, to_eye) < 0.0 {
        n0 = -n0;
    }
    return n0;
}

fn eval_ssao(frag_xy: vec2f) -> f32 {
    let dims = vec2i(textureDimensions(depth_tex));
    if dims.x < 2 || dims.y < 2 {
        return 1.0;
    }
    let px = clamp(vec2i(frag_xy), vec2i(0), dims - vec2i(1));
    let center_d = load_depth_px(px, dims);
    if center_d >= 0.99995 {
        return 1.0;
    }
    let inv_dims = vec2f(1.0) / vec2f(dims);
    let center_uv = (vec2f(px) + 0.5) * inv_dims;
    let p0 = reconstruct_world(center_uv, center_d);
    let n0 = reconstruct_normal(px, dims, inv_dims, p0, center_d);

    let radius = max(env.ssao_dof.y, 0.05);
    let p_off = p0 + env.cam_right_shadow.xyz * radius;
    let clip_off = frame.vp * vec4f(p_off, 1.0);
    let uv_off_x = (clip_off.x / max(abs(clip_off.w), 1e-5)) * 0.5 + 0.5;
    let screen_r_uv = clamp(abs(uv_off_x - center_uv.x), 0.012, 0.14);
    let rot = ign_post(frag_xy) * 6.2831853;
    var occ = 0.0;
    for (var i = 0; i < 12; i++) {
        let frac_r = sqrt((f32(i) + 0.5) / 12.0);
        let angle = f32(i) * 2.39996323 + rot;
        let off_uv = vec2f(cos(angle), sin(angle) * frame.options.w) * (screen_r_uv * frac_r);
        let sample_uv = clamp(center_uv + off_uv, vec2f(0.0), vec2f(1.0));
        let sample_px = clamp(vec2i(sample_uv * vec2f(dims)), vec2i(0), dims - vec2i(1));
        let sd = load_depth_px(sample_px, dims);
        if sd < 0.99995 {
            let sp = reconstruct_world((vec2f(sample_px) + 0.5) * inv_dims, sd);
            let diff = sp - p0;
            let dist = sqrt(max(dot(diff, diff), 1e-8));
            let ndotv = dot(n0, diff / dist);
            let range_fade = saturate(1.0 - dist / (radius * 2.2));
            occ += max(0.0, ndotv - 0.08) * range_fade * range_fade;
        }
    }
    return saturate(1.0 - (occ / 12.0) * 2.8);
}

fn eval_ssr(uv_coord: vec2f, frag_xy: vec2f) -> vec3f {
    let dims = vec2i(textureDimensions(depth_tex));
    if dims.x < 2 || dims.y < 2 {
        return vec3f(0.0);
    }
    let px = clamp(vec2i(frag_xy), vec2i(0), dims - vec2i(1));
    let center_d = load_depth_px(px, dims);
    if center_d >= 0.99995 {
        return vec3f(0.0);
    }
    let inv_dims = vec2f(1.0) / vec2f(dims);
    let p0 = reconstruct_world(uv_coord, center_d);
    let n0 = reconstruct_normal(px, dims, inv_dims, p0, center_d);
    let view = safe_unit(frame.eye.xyz - p0);
    let refl = reflect(-view, n0);
    if dot(refl, n0) <= 0.01 {
        return vec3f(0.0);
    }
    let nv = saturate(dot(n0, view));
    let fresnel = 0.28 + 0.72 * pow(1.0 - nv, 3.0);
    let lin_z = linear_depth_at(uv_coord, center_d);
    let max_dist = clamp(lin_z * 2.2, 6.0, 48.0);
    let steps = clamp(u32(env.point_shadow_meta.w + 0.5), 4u, 64u);
    let origin = p0 + n0 * 0.035;
    let jitter = 0.75 + 0.25 * ign_post(frag_xy);
    var prev_dist = 0.0;
    for (var s = 1u; s <= steps; s++) {
        let t = (f32(s) - 1.0 + jitter) / f32(steps);
        let ray_dist = max_dist * t * t;
        let ray_p = origin + refl * ray_dist;
        let clip = frame.vp * vec4f(ray_p, 1.0);
        if clip.w <= 1e-4 {
            break;
        }
        let ndc = clip.xyz / clip.w;
        let ray_uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if any(ray_uv < vec2f(0.002)) || any(ray_uv > vec2f(0.998)) || ndc.z <= 0.0 || ndc.z >= 1.0 {
            break;
        }
        let hit_px = clamp(vec2i(ray_uv * vec2f(dims)), vec2i(0), dims - vec2i(1));
        let hit_d = load_depth_px(hit_px, dims);
        if hit_d < 0.99995 {
            let ray_lin = linear_depth_at(ray_uv, ndc.z);
            let scene_lin = linear_depth_at(ray_uv, hit_d);
            let dz = ray_lin - scene_lin;
            let thickness = max(0.45, ray_dist * 0.22);
            if dz > 0.008 && dz < thickness {
                var lo = prev_dist;
                var hi = ray_dist;
                var best_uv = ray_uv;
                var best_dist = ray_dist;
                for (var b = 0; b < 4; b++) {
                    let mid = 0.5 * (lo + hi);
                    let mp = origin + refl * mid;
                    let mc = frame.vp * vec4f(mp, 1.0);
                    if mc.w > 1e-4 {
                        let mndc = mc.xyz / mc.w;
                        let muv = vec2f(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
                        if all(muv >= vec2f(0.001)) && all(muv <= vec2f(0.999)) {
                            let mpx = clamp(vec2i(muv * vec2f(dims)), vec2i(0), dims - vec2i(1));
                            let md = load_depth_px(mpx, dims);
                            let m_dz = linear_depth_at(muv, mndc.z) - linear_depth_at(muv, md);
                            if md < 0.99995 && m_dz > 0.005 {
                                hi = mid;
                                best_uv = muv;
                                best_dist = mid;
                            } else {
                                lo = mid;
                            }
                        }
                    }
                }
                let hit_sample = textureSampleLevel(scene, linear_sampler, best_uv, 0.0);
                let edge = min(min(best_uv.x, 1.0 - best_uv.x), min(best_uv.y, 1.0 - best_uv.y));
                let fade = smoothstep(0.0, 0.08, edge) * (1.0 - saturate(best_dist / max_dist));
                return max(hit_sample.rgb, vec3f(0.0)) * saturate(hit_sample.a) * fresnel * fade;
            }
        }
        prev_dist = ray_dist;
    }
    return vec3f(0.0);
}

fn dof_coc(uv_coord: vec2f, d: f32) -> f32 {
    let focus = env.ssao_dof.z;
    let aperture = env.ssao_dof.w;
    let max_blur = env.grade_dof.x;
    if d >= 0.99995 {
        return clamp(aperture * max_blur * 2.0, 0.0, max_blur);
    }
    let lin_z = linear_depth_at(uv_coord, d);
    let rel = abs(lin_z - focus) / max(lin_z, 0.05);
    return clamp(rel * aperture * max_blur * 3.5, 0.0, max_blur);
}

fn eval_bokeh_dof(
    uv_coord: vec2f,
    frag_xy: vec2f,
    center_lin: vec3f,
    bg_linear: vec3f,
    ao_mul: f32,
) -> vec3f {
    let dims = vec2i(textureDimensions(depth_tex));
    if dims.x < 2 || dims.y < 2 {
        return center_lin;
    }
    let px = clamp(vec2i(frag_xy), vec2i(0), dims - vec2i(1));
    let center_d = load_depth_px(px, dims);
    let center_coc = dof_coc(uv_coord, center_d);
    if center_coc < 0.05 {
        return center_lin;
    }
    let inv_dims = vec2f(1.0) / vec2f(dims);
    let rot = ign_post(frag_xy + vec2f(13.7, 7.3)) * 6.2831853;
    var acc = center_lin;
    var w_sum = 1.0;
    for (var i = 0; i < 12; i++) {
        let frac_r = sqrt((f32(i) + 0.5) / 12.0);
        let angle = f32(i) * 2.39996323 + rot;
        let off_px = vec2f(cos(angle), sin(angle)) * (center_coc * frac_r);
        let tap_uv = clamp(uv_coord + off_px * inv_dims, vec2f(0.0), vec2f(1.0));
        let tap_px = clamp(vec2i(tap_uv * vec2f(dims)), vec2i(0), dims - vec2i(1));
        let tap_d = load_depth_px(tap_px, dims);
        let tap_coc = dof_coc(tap_uv, tap_d);
        let w = select(1.0, saturate(tap_coc / max(center_coc, 0.001)), tap_d < center_d);
        let tap_data = textureSampleLevel(scene, linear_sampler, tap_uv, 0.0);
        let tap_a = saturate(tap_data.a);
        let tap_lin = bg_linear * (1.0 - tap_a) + max(tap_data.rgb, vec3f(0.0)) * ao_mul;
        acc += tap_lin * w;
        w_sum += w;
    }
    return acc / w_sum;
}

fn tone_and_grade(lin_in: vec3f) -> vec3f {
    var lin = lin_in * env.sky_color_exp.w;
    let temp = env.grade_dof.w;
    if abs(temp) > 1e-4 {
        let wb = vec3f(1.0 + temp * 0.25, 1.0 + temp * 0.04, 1.0 - temp * 0.25);
        lin *= max(wb, vec3f(0.1));
    }
    var mapped = apply_tonemap(lin, u32(env.sun_tonemap.w + 0.5));
    let contrast = env.grade_dof.z;
    if abs(contrast - 1.0) > 1e-4 {
        mapped = saturate((mapped - vec3f(0.18)) * contrast + vec3f(0.18));
    }
    let saturation = env.grade_dof.y;
    if abs(saturation - 1.0) > 1e-4 {
        let luma = dot(mapped, vec3f(0.2126, 0.7152, 0.0722));
        mapped = saturate(mix(vec3f(luma), mapped, saturation));
    }
    return mapped;
}

fn fxaa_tap_mapped(
    tap_uv: vec2f,
    bg_linear: vec3f,
    bloom_strength: f32,
    has_bloom: bool,
    ao_mul: f32,
) -> vec3f {
    let clamped_uv = clamp(tap_uv, vec2f(0.0), vec2f(1.0));
    let s = textureSampleLevel(scene, linear_sampler, clamped_uv, 0.0);
    let sa = saturate(s.a);
    var lin = bg_linear * (1.0 - sa) + max(s.rgb, vec3f(0.0)) * ao_mul;
    if has_bloom {
        lin += max(textureSampleLevel(bloom_tex, linear_sampler, clamped_uv, 0.0).rgb, vec3f(0.0)) * bloom_strength;
    }
    return tone_and_grade(lin);
}

fn apply_fxaa(uv_coord: vec2f, mapped: vec3f, bg_linear: vec3f, ao_mul: f32) -> vec3f {
    let texel = frame.options.xy;
    let has_bloom = env.post_extra.w > 0.5;
    let bloom_s = env.post_fx.x;
    let nw = fxaa_tap_mapped(uv_coord + vec2f(-texel.x, -texel.y), bg_linear, bloom_s, has_bloom, ao_mul);
    let ne = fxaa_tap_mapped(uv_coord + vec2f( texel.x, -texel.y), bg_linear, bloom_s, has_bloom, ao_mul);
    let sw = fxaa_tap_mapped(uv_coord + vec2f(-texel.x,  texel.y), bg_linear, bloom_s, has_bloom, ao_mul);
    let se = fxaa_tap_mapped(uv_coord + vec2f( texel.x,  texel.y), bg_linear, bloom_s, has_bloom, ao_mul);
    let luma_w = vec3f(0.299, 0.587, 0.114);
    let luma_m = dot(sqrt(max(mapped, vec3f(0.0))), luma_w);
    let luma_nw = dot(sqrt(max(nw, vec3f(0.0))), luma_w);
    let luma_ne = dot(sqrt(max(ne, vec3f(0.0))), luma_w);
    let luma_sw = dot(sqrt(max(sw, vec3f(0.0))), luma_w);
    let luma_se = dot(sqrt(max(se, vec3f(0.0))), luma_w);
    let luma_min = min(luma_m, min(min(luma_nw, luma_ne), min(luma_sw, luma_se)));
    let luma_max = max(luma_m, max(max(luma_nw, luma_ne), max(luma_sw, luma_se)));
    let luma_range = luma_max - luma_min;
    if luma_range < max(0.0312, luma_max * 0.125) {
        return mapped;
    }
    var dir = vec2f(
        -((luma_nw + luma_ne) - (luma_sw + luma_se)),
        ((luma_nw + luma_sw) - (luma_ne + luma_se)),
    );
    let dir_reduce = max((luma_nw + luma_ne + luma_sw + luma_se) * 0.03125, 1.0 / 128.0);
    let rcp_dir_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
    dir = clamp(dir * rcp_dir_min, vec2f(-8.0), vec2f(8.0)) * texel;
    let rgb_a = 0.5 * (
        fxaa_tap_mapped(uv_coord + dir * (1.0 / 3.0 - 0.5), bg_linear, bloom_s, has_bloom, ao_mul)
        + fxaa_tap_mapped(uv_coord + dir * (2.0 / 3.0 - 0.5), bg_linear, bloom_s, has_bloom, ao_mul)
    );
    let rgb_b = rgb_a * 0.5 + 0.25 * (
        fxaa_tap_mapped(uv_coord + dir * -0.5, bg_linear, bloom_s, has_bloom, ao_mul)
        + fxaa_tap_mapped(uv_coord + dir * 0.5, bg_linear, bloom_s, has_bloom, ao_mul)
    );
    let luma_b = dot(sqrt(max(rgb_b, vec3f(0.0))), luma_w);
    return select(rgb_b, rgb_a, luma_b < luma_min || luma_b > luma_max);
}

fn finish_pro(v: Full) -> vec4f {
    let ca = env.post_extra.x;
    var data = textureSampleLevel(scene, linear_sampler, v.uv, 0.0);
    if ca > 0.0 {
        let dir = (v.uv - 0.5) * (ca * 0.012);
        let tap_r = textureSampleLevel(scene, linear_sampler, clamp(v.uv + dir, vec2f(0.0), vec2f(1.0)), 0.0);
        let tap_b = textureSampleLevel(scene, linear_sampler, clamp(v.uv - dir, vec2f(0.0), vec2f(1.0)), 0.0);
        data = vec4f(tap_r.r, data.g, tap_b.b, data.a);
    }
    let a = saturate(data.a);
    let bg_linear = eval_sky_linear(v.uv);
    let has_depth = env.depth_flags.w > 0.5;
    var ao_mul = 1.0;
    if env.ssao_dof.x > 0.0 && has_depth {
        let ao = eval_ssao(v.clip.xy);
        ao_mul = saturate(mix(1.0, ao, env.ssao_dof.x));
    }
    var linear_rgb = bg_linear * (1.0 - a) + max(data.rgb, vec3f(0.0)) * ao_mul;
    if env.point_shadow_meta.z > 0.0 && has_depth {
        linear_rgb += eval_ssr(v.uv, v.clip.xy) * env.point_shadow_meta.z;
    }
    if env.ssao_dof.w > 0.0 && env.grade_dof.x > 0.0 && has_depth {
        linear_rgb = eval_bokeh_dof(v.uv, v.clip.xy, linear_rgb, bg_linear, ao_mul);
    }
    if env.post_extra.w > 0.5 {
        linear_rgb += max(textureSampleLevel(bloom_tex, linear_sampler, v.uv, 0.0).rgb, vec3f(0.0)) * env.post_fx.x;
    }
    var mapped = tone_and_grade(linear_rgb);
    if env.cam_up_fxaa.w > 0.5 {
        mapped = apply_fxaa(v.uv, mapped, bg_linear, ao_mul);
    }
    let vig_strength = env.post_fx.w;
    if vig_strength > 0.0 {
        let vp = (v.uv - 0.5) * 2.0;
        let vig = saturate(1.0 - dot(vp, vp) * vig_strength * 0.45);
        mapped *= vig;
    }
    if KSL_POST_ENABLED {
        var depth_val = 1.0;
        if has_depth {
            let d_dims = vec2i(textureDimensions(depth_tex));
            if d_dims.x > 1 && d_dims.y > 1 {
                let d_px = clamp(vec2i(v.clip.xy), vec2i(0), d_dims - vec2i(1));
                depth_val = load_depth_px(d_px, d_dims);
            }
        }
        mapped = saturate(ksl_eval_post(
            mapped,
            v.uv,
            depth_val,
            env.clip_info.z,
            env.post_ksl_p0,
            env.post_ksl_p1,
        ));
    }
    let noise = fract(52.982 * fract(dot(v.clip.xy, vec2f(0.06711056, 0.00583715)))) - 0.5;
    let display = saturate(pow(max(mapped, vec3f(0.0)), vec3f(1.0 / 2.2)) + vec3f(noise / 255.0));
    let linear_out = saturate(mapped + vec3f((noise / 255.0) * 0.25));
    return vec4f(select(display, linear_out, frame.options.z > 0.5), 1.0);
}

fn finish(v:Full, hdr:bool)->vec4f{
    if env.post_extra.z > 0.5 || KSL_POST_ENABLED {
        return finish_pro(v);
    }
    let data=textureSampleLevel(scene,linear_sampler,v.uv,0.);
    if !hdr && data.a==1. && frame.options.z<0.5 {
        return vec4f(pow(film(data.rgb),vec3f(1./2.2)),1.);
    }
    let p=(v.uv-0.5)*vec2f(frame.options.w,1.);
    let halo=exp(-dot(p,p)*5.5);
    let cool=frame.eye.w==2.;
    let warm=frame.eye.w==1.;
    var backdrop=vec3f(0.044,0.046,0.06)+vec3f(0.092,0.097,0.123)*halo;
    if warm{backdrop+=vec3f(0.135,0.031,0.004)*halo;}
    if cool{backdrop+=vec3f(0.01,0.05,0.115)*halo;}
    let noise=fract(52.982*fract(dot(v.clip.xy,vec2f(0.06711056,0.00583715))))-0.5;
    backdrop+=noise/255.;
    if !hdr && data.a==0. && frame.options.z<0.5 {
        return vec4f(backdrop,1.);
    }
    var glow=vec3f(0.);
    if hdr {
        for(var i=0;i<8;i++){
            let t=f32(i)*2.399963;
            let delta=vec2f(cos(t),sin(t))*(1.8+0.65*f32(i))*frame.options.xy;
            let tap=textureSampleLevel(scene,linear_sampler,v.uv+delta,0.).rgb;
            glow+=min(max(tap-1.05,vec3f(0.)),vec3f(4.));
        }
    }
    let a=data.a;
    let body=film(max(data.rgb/max(a,0.0001),vec3f(0.)))*a;
    let rgb=pow(backdrop,vec3f(2.2))*(1.-a)+body+glow*0.019;
    return vec4f(select(pow(max(rgb,vec3f(0.)),vec3f(1./2.2)),rgb,frame.options.z>0.5),1.);
}
@fragment fn fs_post(v:Full)->@location(0) vec4f{ return finish(v,true); }
@fragment fn fs_ldr(v:Full)->@location(0) vec4f{ return finish(v,false); }
