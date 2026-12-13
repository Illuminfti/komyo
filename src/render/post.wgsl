struct Frame {
    vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var scene: texture_2d<f32>;
@group(1) @binding(1) var linear_sampler: sampler;
struct Full { @builtin(position) clip:vec4f, @location(0) uv:vec2f }
@vertex fn vs_post(@builtin(vertex_index) i:u32)->Full{
    let p=vec2f(f32((i<<1u)&2u),f32(i&2u));
    return Full(vec4f(p*2.-1.,0.,1.),p*vec2f(1.,-1.)+vec2f(0.,1.));
}
fn film(x:vec3f)->vec3f{
    return saturate((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14));
}
fn finish(v:Full, hdr:bool)->vec4f{
    let data=textureSample(scene,linear_sampler,v.uv);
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
