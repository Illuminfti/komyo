struct Frame {
    vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f,
}
struct Material {
    base: vec4f, emission: vec4f, options: vec4f, flags: vec4f, rows: array<vec4f, 8>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> mat: Material;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var base_map: texture_2d<f32>;
@group(1) @binding(3) var normal_map: texture_2d<f32>;
@group(1) @binding(4) var mr_map: texture_2d<f32>;
@group(1) @binding(5) var emissive_map: texture_2d<f32>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var comparison: sampler_comparison;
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
fn visibility(p:vec3f) -> f32 {
    let q = (frame.light_vp*vec4f(p,1.)).xyz;
    let coord = q.xy*vec2f(0.5,-0.5)+0.5;
    var value = 0.;
    for(var i=0;i<4;i++){
        let delta = (vec2f(f32(i%2),f32(i/2))-0.5)/1024.;
        value += textureSampleCompareLevel(shadow_map,comparison,coord+delta,q.z-0.00055);
    }
    return select(1.,value*0.25,all(abs(q.xy)<vec2f(0.998)) && q.z<1. && q.z>0.);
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
    let env = vec3f(0.042,0.048,0.065)+vec3f(0.18)*max(r.y,0.);
    return env + (vec3f(1.45,1.52,1.7)*top + vec3f(3.5,2.7,1.9)*strip +
        vec3f(2.2,2.9,3.8)*rim + vec3f(1.,0.6,0.38)*horizon)*(1.-blur*1.6);
}

fn safe_unit(v:vec3f)->vec3f { return v*inverseSqrt(max(1e-22,dot(v,v))); }
@fragment fn fs_main(v: Out,@builtin(front_facing) front:bool) -> @location(0) vec4f {
    let albedo = textureSample(base_map,linear_sampler,uv(v.uv,0u));
    let color = albedo.rgb*mat.base.rgb*v.color.rgb;
    let alpha = mat.base.a*v.color.a*albedo.a;
    let normal_uv = uv(v.uv,2u);
    let bump = textureSample(normal_map,linear_sampler,normal_uv).xyz*2.-1.;
    let mr = textureSample(mr_map,linear_sampler,uv(v.uv,4u));
    let glow = mat.emission.xyz*textureSample(emissive_map,linear_sampler,uv(v.uv,6u)).rgb;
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
        return vec4f(color+glow,select(1.,alpha,mat.flags.y>0.5));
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
    let l = frame.sun.xyz;
    let h = safe_unit(view+l);
    let nl = saturate(dot(n,l));
    let nv = max(0.001,saturate(dot(n,view)));
    let nh = saturate(dot(n,h));
    let vh = saturate(dot(view,h));
    let shadow = visibility(v.world);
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
    let mode = frame.eye.w;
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
    return vec4f(result+glow,select(1.,alpha,mat.flags.y>0.5));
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
