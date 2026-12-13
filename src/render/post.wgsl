struct Frame {
    vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f,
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
    lights: array<GpuLight, 16>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var scene: texture_2d<f32>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var bloom_tex: texture_2d<f32>;
@group(2) @binding(0) var<uniform> env: EnvBlock;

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
    // AgX contrast sigmoid outputs display-encoded sRGB; convert back to linear.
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

fn eval_sky_linear(uv_coord: vec2f) -> vec3f {
    let sky_mode = u32(env.fog_sky.w + 0.5);
    if sky_mode == 4u {
        return env.sky_color_exp.rgb;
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
        // Atmospheric Rayleigh/Mie daylight sky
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
        // Sunset golden-hour sky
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
    // NightStars (sky_mode == 3u)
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
    return vec4f(sum / 12.0, 1.0);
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
    var linear_rgb = bg_linear * (1.0 - a) + max(data.rgb, vec3f(0.0));
    if env.post_extra.w > 0.5 {
        linear_rgb += max(textureSampleLevel(bloom_tex, linear_sampler, v.uv, 0.0).rgb, vec3f(0.0)) * env.post_fx.x;
    }
    linear_rgb *= env.sky_color_exp.w;
    var mapped = apply_tonemap(linear_rgb, u32(env.sun_tonemap.w + 0.5));
    let vig_strength = env.post_fx.w;
    if vig_strength > 0.0 {
        let vp = (v.uv - 0.5) * 2.0;
        let vig = saturate(1.0 - dot(vp, vp) * vig_strength * 0.45);
        mapped *= vig;
    }
    let noise = fract(52.982 * fract(dot(v.clip.xy, vec2f(0.06711056, 0.00583715)))) - 0.5;
    let display = saturate(pow(max(mapped, vec3f(0.0)), vec3f(1.0 / 2.2)) + vec3f(noise / 255.0));
    let linear_out = saturate(mapped + vec3f((noise / 255.0) * 0.25));
    return vec4f(select(display, linear_out, frame.options.z > 0.5), 1.0);
}

fn finish(v:Full, hdr:bool)->vec4f{
    if env.post_extra.z > 0.5 {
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
    // An 8-bit target never exceeds the 1.05 threshold.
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
