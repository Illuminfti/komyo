struct Frame {
    vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f,
}
struct Material {
    base: vec4f,
    emission: vec4f,
    options: vec4f,
    flags: vec4f,
    physical: vec4f,
    sheen: vec4f,
    extra: vec4f,
    rows: array<vec4f, 10>,
}
struct GpuLight {
    pos_kind: vec4f,
    dir_range: vec4f,
    color_intensity: vec4f,
    cone: vec4f,
}
struct EnvBlock {
    inv_vp: mat4x4f,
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
    lights: array<GpuLight, 16>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> mat: Material;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var base_map: texture_2d<f32>;
@group(1) @binding(3) var normal_map: texture_2d<f32>;
@group(1) @binding(4) var mr_map: texture_2d<f32>;
@group(1) @binding(5) var emissive_map: texture_2d<f32>;
@group(1) @binding(6) var occlusion_map: texture_2d<f32>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var comparison: sampler_comparison;
@group(2) @binding(2) var<uniform> env: EnvBlock;

struct In {
    @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) color: vec4f,
    @location(4) a: vec4f, @location(5) b: vec4f, @location(6) c: vec4f, @location(7) d: vec4f,
    @location(8) nx: vec4f, @location(9) ny: vec4f, @location(10) nz: vec4f,
}
struct Out {
    @builtin(position) clip: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f,
    @location(2) uv: vec2f, @location(3) color: vec4f, @location(4) handed: f32,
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
fn vertex(v: In, vp: mat4x4f) -> Out {
    let model = mat4x4f(v.a,v.b,v.c,v.d);
    let p = model * vec4f(v.p,1.);
    let n = mat3x3f(v.nx.xyz,v.ny.xyz,v.nz.xyz) * v.n;
    return Out(vp*p,p.xyz,n,v.uv,v.color,sign(dot(cross(v.a.xyz,v.b.xyz),v.c.xyz)));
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

fn uv(p:vec2f, i:u32) -> vec2f {
    let q = vec3f(p,1.);
    return vec2f(dot(mat.rows[i].xyz,q),dot(mat.rows[i+1u].xyz,q));
}
@fragment fn fs_shadow(v: ShadowOut) {
    if textureSample(base_map,linear_sampler,v.uv).a * v.alpha < mat.options.z { discard; }
}
fn ign(pos: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pos, vec2f(0.06711056, 0.00583715))));
}

fn visibility(p: vec3f, frag_xy: vec2f) -> f32 {
    let q = (frame.light_vp * vec4f(p, 1.)).xyz;
    let coord = q.xy * vec2f(0.5, -0.5) + 0.5;
    let in_bounds = all(abs(q.xy) < vec2f(0.998)) && q.z < 1. && q.z > 0.;
    let softness = env.cam_right_shadow.w;
    if softness <= 0.001 {
        var value = 0.;
        for (var i = 0; i < 4; i++) {
            let delta = (vec2f(f32(i % 2), f32(i / 2)) - 0.5) / 1024.;
            value += textureSampleCompareLevel(shadow_map, comparison, coord + delta, q.z - 0.00055);
        }
        return select(1., value * 0.25, in_bounds);
    }
    let rot = ign(frag_xy) * 6.2831853;
    let radius_uv = (softness * 2.5) / 1024.0;
    let bias = 0.00055 + softness * 0.00035;
    var sum = 0.0;
    for (var i = 0; i < 12; i++) {
        let r = sqrt((f32(i) + 0.5) / 12.0);
        let theta = f32(i) * 2.39996323 + rot;
        let offset = vec2f(cos(theta), sin(theta)) * (r * radius_uv);
        let sample_uv = clamp(coord + offset, vec2f(0.0), vec2f(1.0));
        sum += textureSampleCompareLevel(shadow_map, comparison, sample_uv, q.z - bias);
    }
    return select(1.0, sum / 12.0, in_bounds);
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

fn safe_unit(v:vec3f)->vec3f { return v*inverseSqrt(max(1e-22,dot(v,v))); }

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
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
        // Daylight sky
        let sky = mix(vec3f(0.18, 0.45, 0.92), vec3f(0.78, 0.87, 0.97), up_t);
        let ground = mix(vec3f(0.28, 0.25, 0.21), vec3f(0.16, 0.14, 0.12), saturate(-y));
        let base_env = mix(ground, sky, smoothstep(-0.18 - rough * 0.2, 0.12 + rough * 0.2, y));
        return base_env + vec3f(1.35, 1.22, 0.95) * sun_lobe;
    }
    if preset == 2u {
        // Sunset golden hour
        let sky = mix(vec3f(0.10, 0.14, 0.34), vec3f(1.35, 0.48, 0.18), up_t);
        let ground = mix(vec3f(0.18, 0.09, 0.06), vec3f(0.06, 0.04, 0.04), saturate(-y));
        let base_env = mix(ground, sky, smoothstep(-0.18 - rough * 0.2, 0.12 + rough * 0.2, y));
        return base_env + vec3f(2.2, 0.85, 0.28) * sun_lobe;
    }
    // Night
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

fn shade_direct_pbr(
    n: vec3f,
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
    let den = nh * nh * (a * a - 1.0) + 1.0;
    let distribution = a * a / (3.141593 * den * den + 0.000001);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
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

@fragment fn fs_main(v: Out,@builtin(front_facing) front:bool) -> @location(0) vec4f {
    let albedo = textureSample(base_map,linear_sampler,uv(v.uv,0u));
    let color = albedo.rgb*mat.base.rgb*v.color.rgb;
    let alpha = mat.base.a*v.color.a*albedo.a;
    let normal_uv = uv(v.uv,2u);
    let bump = textureSample(normal_map,linear_sampler,normal_uv).xyz*2.-1.;
    let mr = textureSample(mr_map,linear_sampler,uv(v.uv,4u));
    let glow = mat.emission.xyz*textureSample(emissive_map,linear_sampler,uv(v.uv,6u)).rgb;
    let occ_sample = textureSample(occlusion_map,linear_sampler,uv(v.uv,8u)).r;
    let px = dpdx(v.world);
    let py = dpdy(v.world);
    let tx = dpdx(normal_uv);
    let ty = dpdy(normal_uv);
    let view = safe_unit(frame.eye.xyz-v.world);
    let faceted = dot(v.normal,v.normal)<1e-16;
    var n = safe_unit(select(v.normal,cross(py,px),faceted));
    let facing = front == (v.handed > 0.);
    if alpha<mat.options.z || (!facing && mat.flags.z<0.5) { discard; }
    if mat.flags.x>0.5 && frame.eye.w!=3. {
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
    let rough = clamp(mr.g*mat.options.y,0.065,1.);
    let metal = clamp(mr.b*mat.options.x,0.,1.);
    let nv = max(0.001,saturate(dot(n,view)));
    let shadow = visibility(v.world, v.clip.xy);
    let mode = frame.eye.w;

    // Fast bit-identical Wave 5 legacy path when Wave 6 lights/IBL/physical extensions are off.
    if env.lighting.y < 0.5 && mat.extra.w < 0.5 {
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

    // Wave 6 Unified Multi-Light + Analytic IBL + Physical PBR path.
    let ao = select(1.0, mix(1.0, occ_sample, mat.extra.y), mat.extra.z > 0.5);
    let clearcoat = mat.physical.x;
    let cc_rough = clamp(mat.physical.y, 0.04, 1.0);
    let transmission = mat.physical.z;
    let ior = mat.physical.w;
    let sheen_col = mat.sheen.rgb;
    let sheen_rough = clamp(mat.sheen.w, 0.04, 1.0);
    let has_sheen = (sheen_col.r + sheen_col.g + sheen_col.b) > 0.0;
    let iridescence = mat.extra.x;
    let ior_r = (ior - 1.0) / (ior + 1.0);
    let dielectric_f0 = ior_r * ior_r;
    let base_f0 = mix(vec3f(dielectric_f0), color, metal);
    let f0_eff = select(
        base_f0,
        mix(base_f0, max(base_f0, vec3f(0.25)) * iridescence_tint(nv, iridescence), iridescence),
        iridescence > 0.0,
    );
    let diffuse_base = color * (1.0 - metal) * (1.0 - transmission);
    let light_count = min(u32(env.lighting.x + 0.5), 16u);
    let ibl_intensity = env.lighting.z;
    let ibl_preset = u32(env.lighting.w + 0.5);
    let sun_dir = env.sun_tonemap.xyz;
    let refl = reflect(-view, n);
    let fnv5 = pow5(1.0 - nv);
    let fresnel_nv = f0_eff + (vec3f(1.0) - f0_eff) * fnv5;
    let cc_f_nv = 0.04 + 0.96 * fnv5;

    var result = vec3f(0.0);
    if light_count > 0u {
        var used_dir_shadow = false;
        for (var i = 0u; i < light_count; i++) {
            let lt = env.lights[i];
            let kind = u32(lt.pos_kind.w + 0.5);
            var l = vec3f(0.0, 1.0, 0.0);
            var att = 1.0;
            var vis = 1.0;
            if kind == 0u {
                l = safe_unit(-lt.dir_range.xyz);
                vis = select(1.0, shadow, !used_dir_shadow);
                used_dir_shadow = true;
            } else {
                let to_l = lt.pos_kind.xyz - v.world;
                let dist = length(to_l);
                l = to_l / max(dist, 1e-5);
                let ratio = dist / max(lt.dir_range.w, 1e-4);
                let r2 = ratio * ratio;
                let win = saturate(1.0 - r2 * r2);
                att = (win * win) / (dist * dist + 1.0);
                if kind == 2u {
                    let cos_theta = dot(-l, safe_unit(lt.dir_range.xyz));
                    let cos_in = lt.cone.x;
                    let cos_out = lt.cone.y;
                    let st = saturate((cos_theta - cos_out) / max(cos_in - cos_out, 1e-4));
                    att *= st * st * (3.0 - 2.0 * st);
                }
            }
            let radiance = lt.color_intensity.rgb * att * vis;
            result += shade_direct_pbr(
                n, view, l, nv, diffuse_base, f0_eff, rough,
                clearcoat, cc_rough, sheen_col, sheen_rough, has_sheen, radiance,
            );
        }
    } else {
        // No explicit dynamic lights: retain the preset directional key light.
        let warm = mode == 1.;
        let cold = mode == 2.;
        let key = select(select(vec3f(1.,0.9,0.78),vec3f(1.4,0.5,0.2),warm),vec3f(0.45,0.68,1.28),cold);
        result += shade_direct_pbr(
            n, view, frame.sun.xyz, nv, diffuse_base, f0_eff, rough,
            clearcoat, cc_rough, sheen_col, sheen_rough, has_sheen, key * (4.25 * shadow),
        );
    }

    // Indirect lighting: hemisphere ambient + analytic IBL (or legacy fill/studio when unset).
    var indirect_env = vec3f(0.0);
    var ambient_irr = vec3f(0.0);
    if env.ambient_sky.w > 0.0 {
        ambient_irr += mix(env.ambient_ground.rgb, env.ambient_sky.rgb, n.y * 0.5 + 0.5) * env.ambient_sky.w;
    } else if light_count == 0u && ibl_intensity <= 0.0 {
        let cold = mode == 2.;
        let sky = select(vec3f(0.54,0.62,0.79),vec3f(0.22,0.38,0.72),cold);
        ambient_irr += mix(vec3f(0.17,0.113,0.105), sky, n.y * 0.5 + 0.5);
    }

    if ibl_intensity > 0.0 {
        ambient_irr += eval_ibl_irradiance(n, ibl_preset) * ibl_intensity;
        indirect_env += eval_ibl_spec(refl, rough, ibl_preset, sun_dir) * fresnel_nv * ibl_intensity;
    } else if light_count == 0u {
        let a = rough * rough;
        let cold = mode == 2.;
        let sky = select(vec3f(0.54,0.62,0.79),vec3f(0.22,0.38,0.72),cold);
        let fnv = 1.0 - nv;
        let rim = (fnv * fnv * fnv) * saturate(dot(n, normalize(vec3f(1., 1., -0.6))));
        indirect_env += studio(refl, a * 0.38) * fresnel_nv + sky * rim * 0.6;
    }

    var env_layer = ambient_irr * diffuse_base + indirect_env;
    if has_sheen {
        let sheen_fres = pow(max(1.0 - nv, 1e-5), 2.5);
        let sheen_env = max(ambient_irr, vec3f(0.22));
        env_layer += sheen_col * (0.25 + 0.75 * sheen_fres) * sheen_env;
    }
    if transmission > 0.0 {
        let refr = refract(-view, n, 1.0 / ior);
        let refr_dir = select(-view, safe_unit(refr), dot(refr, refr) > 1e-6);
        let refr_scale = select(1.0, ibl_intensity, ibl_intensity > 0.0);
        let refr_env = eval_ibl_spec(refr_dir, rough * 0.65, ibl_preset, sun_dir) * refr_scale;
        let refr_contrib = refr_env * color * (vec3f(1.0) - fresnel_nv) * transmission * (1.0 - metal);
        env_layer += refr_contrib;
    }
    if clearcoat > 0.0 {
        let cc_scale = select(1.0, ibl_intensity, ibl_intensity > 0.0);
        let cc_env = eval_ibl_spec(refl, cc_rough, ibl_preset, sun_dir) * cc_scale;
        env_layer = env_layer * (1.0 - clearcoat * cc_f_nv) + cc_env * (clearcoat * cc_f_nv);
    }
    result += env_layer * ao;

    if mode == 3. {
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
    var out_alpha = select(1., alpha, mat.flags.y > 0.5);
    if mat.flags.y > 0.5 && transmission > 0.0 {
        let f_max = max(fresnel_nv.r, max(fresnel_nv.g, fresnel_nv.b));
        out_alpha = mix(out_alpha, saturate(f_max + (1.0 - transmission) * alpha), transmission);
    }
    return vec4f(apply_fog(result + glow, v.world), out_alpha);
}
@fragment fn fs_wire(v:Out)->@location(0) vec4f{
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
    // Remove uniform scale before taking cofactors to keep tiny assets'
    // normal directions when the actor placement scales them back up.
    let sizes = max(max(abs(m[0].xyz),abs(m[1].xyz)),abs(m[2].xyz));
    let scale = max(max(sizes.x,sizes.y),sizes.z);
    let divisor = select(1.,scale,scale>0.);
    let a = m[0].xyz/divisor;
    let b = m[1].xyz/divisor;
    let c = m[2].xyz/divisor;
    // Inverse transpose up to a positive scalar, removed by normalization.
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
    let albedo = textureSample(base_map,linear_sampler,v.uv);
    let alpha = mat.base.a*v.color.a*albedo.a;
    let glow = mat.emission.xyz*textureSample(emissive_map,linear_sampler,v.emissive_uv).rgb;
    if alpha<mat.options.z || (front != (v.handed > 0.) && mat.flags.z<0.5) { discard; }
    return vec4f(albedo.rgb*mat.base.rgb*v.color.rgb + glow, select(1.,alpha,mat.flags.y>0.5));
}
// Opaque draws without emission can use early depth rejection. Mirrored
// single-sided batches keep the general fragment-side orientation check.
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
    let rgb = textureSample(base_map,linear_sampler,v.uv).rgb;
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
    let c = textureSample(base_map,linear_sampler,v.uv);
    let alpha = mat.base.a*c.a;
    if alpha<mat.options.z { discard; }
    return vec4f(c.rgb*mat.base.rgb,select(1.,alpha,mat.flags.y>0.5));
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
