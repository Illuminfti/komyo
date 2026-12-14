//! Flat binary WebGL2 command buffer (`Vec<u32>` + `Vec<f32>` + `Vec<u8>`) with a JS-side
//! integer handle table (`H[id]`), collapsing hundreds of per-frame `web-sys` WASM<->JS
//! boundary crossings and typed-array allocations into one single JS flush call per frame.

#![cfg(all(target_arch = "wasm32", feature = "webgl"))]

use wasm_bindgen::prelude::*;

#[wasm_bindgen(inline_js = r#"
const C = new Map();
let nextCtx = 1;

export function komyo_gl_init(gl) {
  const id = nextCtx++;
  const cv = gl && gl.canvas;
  const st = { gl, h: [null], lost: 0, cv: null, fl: null, fr: null };
  if (cv && cv.addEventListener) {
    st.cv = cv;
    st.fl = (e) => { e.preventDefault(); st.lost = 1; };
    st.fr = () => { st.lost = 2; };
    cv.addEventListener("webglcontextlost", st.fl);
    cv.addEventListener("webglcontextrestored", st.fr);
  }
  C.set(id, st);
  return id;
}

export function komyo_gl_drop(ctxId) {
  const c = C.get(ctxId);
  if (c && c.cv) {
    c.cv.removeEventListener("webglcontextlost", c.fl);
    c.cv.removeEventListener("webglcontextrestored", c.fr);
  }
  C.delete(ctxId);
}

export function komyo_gl_ctx_state(ctxId, consume) {
  const c = C.get(ctxId);
  if (!c) return 0;
  const s = c.lost;
  if (consume && s === 2) c.lost = 0;
  if (consume === 2) c.lost = 0;
  return s;
}

export function komyo_gl_reg(ctxId, obj) {
  const c = C.get(ctxId);
  if (!c || obj == null) return 0;
  const id = c.h.length;
  c.h.push(obj);
  return id;
}

export function komyo_gl_flush(ctxId, cmds, floats, bytes) {
  const c = C.get(ctxId);
  if (!c) return;
  const g = c.gl;
  const h = c.h;
  const n = cmds.length;
  let i = 0;
  while (i < n) {
    const op = cmds[i++];
    switch (op) {
      case 1: g.useProgram(h[cmds[i++]]); break;
      case 2: g.bindVertexArray(h[cmds[i++]]); break;
      case 3: { const u = cmds[i++]; g.activeTexture(0x84C0 + u); g.bindTexture(0x0DE1, h[cmds[i++]]); break; }
      case 4: { const u = cmds[i++]; g.activeTexture(0x84C0 + u); g.bindTexture(0x806F, h[cmds[i++]]); break; }
      case 5: { const t = cmds[i++], idx = cmds[i++]; g.bindBufferBase(t, idx, h[cmds[i++]]); break; }
      case 6: { const t = cmds[i++], idx = cmds[i++], b = cmds[i++], off = cmds[i++], sz = cmds[i++]; g.bindBufferRange(t, idx, h[b], off, sz); break; }
      case 7: { const t = cmds[i++], b = cmds[i++], d = cmds[i++], s = cmds[i++], l = cmds[i++]; g.bindBuffer(t, h[b]); g.bufferSubData(t, d, bytes, s, l); break; }
      case 8: { const t = cmds[i++], b = cmds[i++], tot = cmds[i++], usg = cmds[i++], d = cmds[i++], s = cmds[i++], l = cmds[i++]; g.bindBuffer(t, h[b]); g.bufferData(t, tot, usg); if (l > 0) g.bufferSubData(t, d, bytes, s, l); break; }
      case 9: g.enable(cmds[i++]); break;
      case 10: g.disable(cmds[i++]); break;
      case 11: g.cullFace(cmds[i++]); break;
      case 12: g.depthMask(cmds[i++] !== 0); break;
      case 13: g.depthFunc(cmds[i++]); break;
      case 14: { const m = cmds[i++] !== 0; g.colorMask(m, m, m, m); break; }
      case 15: { const a = cmds[i++], b = cmds[i++], cc = cmds[i++], d = cmds[i++]; g.blendFuncSeparate(a, b, cc, d); break; }
      case 16: { const a = cmds[i++], b = cmds[i++]; g.blendEquationSeparate(a, b); break; }
      case 17: { const f = cmds[i++]; g.polygonOffset(floats[f], floats[f + 1]); break; }
      case 18: { const fn = cmds[i++], rf = cmds[i++] | 0, rm = cmds[i++], wm = cmds[i++], sf = cmds[i++], df = cmds[i++], dp = cmds[i++]; g.stencilFunc(fn, rf, rm); g.stencilMask(wm); g.stencilOp(sf, df, dp); break; }
      case 19: { const t = cmds[i++]; g.bindFramebuffer(t, h[cmds[i++]]); break; }
      case 20: { const x = cmds[i++] | 0, y = cmds[i++] | 0, w = cmds[i++] | 0, hh = cmds[i++] | 0; g.viewport(x, y, w, hh); break; }
      case 21: { const x = cmds[i++] | 0, y = cmds[i++] | 0, w = cmds[i++] | 0, hh = cmds[i++] | 0; g.scissor(x, y, w, hh); break; }
      case 22: g.clear(cmds[i++]); break;
      case 23: { const f = cmds[i++]; g.clearColor(floats[f], floats[f + 1], floats[f + 2], floats[f + 3]); break; }
      case 24: g.frontFace(cmds[i++]); break;
      case 25: { const l = h[cmds[i++]], f = cmds[i++]; g.uniform1f(l, floats[f]); break; }
      case 26: { const l = h[cmds[i++]], v = cmds[i++] | 0; g.uniform1i(l, v); break; }
      case 27: { const l = h[cmds[i++]], a = cmds[i++] | 0, b = cmds[i++] | 0, cc = cmds[i++] | 0, d = cmds[i++] | 0; g.uniform4i(l, a, b, cc, d); break; }
      case 28: { const l = h[cmds[i++]], f = cmds[i++], cnt = cmds[i++]; g.uniform4fv(l, floats, f, cnt); break; }
      case 29: { const l = h[cmds[i++]], f = cmds[i++]; g.uniformMatrix4fv(l, false, floats, f, 16); break; }
      case 30: { const m = cmds[i++], a = cmds[i++] | 0, cnt = cmds[i++] | 0; g.drawArrays(m, a, cnt); break; }
      case 31: { const m = cmds[i++], cnt = cmds[i++] | 0, ty = cmds[i++], off = cmds[i++] | 0; g.drawElements(m, cnt, ty, off); break; }
      case 32: { const m = cmds[i++], cnt = cmds[i++] | 0, ty = cmds[i++], off = cmds[i++] | 0, inst = cmds[i++] | 0; g.drawElementsInstanced(m, cnt, ty, off, inst); break; }
      case 35: { const s = cmds[i++], d = cmds[i++], sx0 = cmds[i++] | 0, sy0 = cmds[i++] | 0, sx1 = cmds[i++] | 0, sy1 = cmds[i++] | 0, dx0 = cmds[i++] | 0, dy0 = cmds[i++] | 0, dx1 = cmds[i++] | 0, dy1 = cmds[i++] | 0, m = cmds[i++], fl = cmds[i++]; g.bindFramebuffer(0x8CA8, h[s]); g.bindFramebuffer(0x8CA9, h[d]); g.blitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, m, fl); break; }
      case 36: { const l = h[cmds[i++]], f = cmds[i++]; g.uniform2f(l, floats[f], floats[f + 1]); break; }
      case 37: { const l = h[cmds[i++]], f = cmds[i++]; g.uniform3f(l, floats[f], floats[f + 1], floats[f + 2]); break; }
      case 38: { const l = h[cmds[i++]], f = cmds[i++]; g.uniform4f(l, floats[f], floats[f + 1], floats[f + 2], floats[f + 3]); break; }
      case 41: g.clearDepth(floats[cmds[i++]]); break;
      case 42: g.stencilMask(0xff); g.clearStencil(cmds[i++] | 0); break;
      case 43: { const l = h[cmds[i++]], f = cmds[i++], cnt = cmds[i++]; g.uniform1fv(l, floats, f, cnt); break; }
      case 44: { const l = h[cmds[i++]], f = cmds[i++], cnt = cmds[i++]; g.uniform2fv(l, floats, f, cnt); break; }
      case 45: { const l = h[cmds[i++]], f = cmds[i++], cnt = cmds[i++]; g.uniform3fv(l, floats, f, cnt); break; }
      case 46: { const l = h[cmds[i++]], f = cmds[i++], cnt = cmds[i++]; g.uniformMatrix3fv(l, false, floats, f, cnt); break; }
      case 47: { const l = h[cmds[i++]], f = cmds[i++], cnt = cmds[i++]; g.uniformMatrix4fv(l, false, floats, f, cnt); break; }
      default: return;
    }
  }
}
"#)]
extern "C" {
    fn komyo_gl_init(gl: &JsValue) -> u32;
    fn komyo_gl_drop(ctx_id: u32);
    fn komyo_gl_ctx_state(ctx_id: u32, consume: u32) -> u32;
    fn komyo_gl_reg(ctx_id: u32, obj: &JsValue) -> u32;
    fn komyo_gl_flush(ctx_id: u32, cmds: &[u32], floats: &[f32], bytes: &[u8]);
}

const OP_USE_PROG: u32 = 1;
const OP_BIND_VAO: u32 = 2;
const OP_BIND_TEX_2D: u32 = 3;
const OP_BIND_TEX_3D: u32 = 4;
const OP_BIND_BUF_BASE: u32 = 5;
const OP_BIND_BUF_RANGE: u32 = 6;
const OP_BUF_SUB_DATA: u32 = 7;
const OP_BUF_ORPHAN_SUB: u32 = 8;
const OP_ENABLE: u32 = 9;
const OP_DISABLE: u32 = 10;
const OP_CULL_FACE: u32 = 11;
const OP_DEPTH_MASK: u32 = 12;
const OP_DEPTH_FUNC: u32 = 13;
const OP_COLOR_MASK: u32 = 14;
const OP_BLEND_FUNC_SEP: u32 = 15;
const OP_BLEND_EQ_SEP: u32 = 16;
const OP_POLY_OFFSET: u32 = 17;
const OP_STENCIL_STATE: u32 = 18;
const OP_BIND_FBO: u32 = 19;
const OP_VIEWPORT: u32 = 20;
const OP_SCISSOR: u32 = 21;
const OP_CLEAR: u32 = 22;
const OP_CLEAR_COLOR: u32 = 23;
const OP_FRONT_FACE: u32 = 24;
const OP_UNIFORM_1F: u32 = 25;
const OP_UNIFORM_1I: u32 = 26;
const OP_UNIFORM_4I: u32 = 27;
const OP_UNIFORM_4FV: u32 = 28;
const OP_UNIFORM_MAT4: u32 = 29;
const OP_DRAW_ARRAYS: u32 = 30;
const OP_DRAW_ELEMS: u32 = 31;
const OP_DRAW_ELEMS_INST: u32 = 32;
const OP_BLIT_FBO: u32 = 35;
const OP_UNIFORM_2F: u32 = 36;
const OP_UNIFORM_3F: u32 = 37;
const OP_UNIFORM_4F: u32 = 38;
const OP_CLEAR_DEPTH: u32 = 41;
const OP_CLEAR_STENCIL: u32 = 42;
const OP_UNIFORM_1FV: u32 = 43;
const OP_UNIFORM_2FV: u32 = 44;
const OP_UNIFORM_3FV: u32 = 45;
const OP_UNIFORM_MAT3: u32 = 46;
const OP_UNIFORM_MAT4V: u32 = 47;

/// Flat binary WebGL2 command buffer owned by `GlState`.
pub(super) struct GlCmdBuf {
    ctx_id: u32,
    cmds: Vec<u32>,
    floats: Vec<f32>,
    bytes: Vec<u8>,
}

impl GlCmdBuf {
    pub(super) fn new(gl: &web_sys::WebGl2RenderingContext) -> Self {
        Self {
            ctx_id: komyo_gl_init(gl.as_ref()),
            cmds: Vec::with_capacity(2048),
            floats: Vec::with_capacity(512),
            bytes: Vec::with_capacity(65536),
        }
    }

    #[inline]
    pub(super) fn reg(&self, obj: &JsValue) -> u32 {
        komyo_gl_reg(self.ctx_id, obj)
    }

    #[inline]
    pub(super) fn ctx_state(&self, consume: u32) -> u32 {
        komyo_gl_ctx_state(self.ctx_id, consume)
    }

    #[inline]
    pub(super) fn flush(&mut self) {
        if !self.cmds.is_empty() {
            komyo_gl_flush(self.ctx_id, &self.cmds, &self.floats, &self.bytes);
            self.cmds.clear();
            self.floats.clear();
            self.bytes.clear();
        }
    }

    #[inline]
    pub(super) fn use_program(&mut self, prog_id: u32) {
        self.cmds.extend_from_slice(&[OP_USE_PROG, prog_id]);
    }

    #[inline]
    pub(super) fn bind_vao(&mut self, vao_id: u32) {
        self.cmds.extend_from_slice(&[OP_BIND_VAO, vao_id]);
    }

    #[inline]
    pub(super) fn bind_tex_2d(&mut self, unit: u32, tex_id: u32) {
        self.cmds.extend_from_slice(&[OP_BIND_TEX_2D, unit, tex_id]);
    }

    #[inline]
    pub(super) fn bind_tex_3d(&mut self, unit: u32, tex_id: u32) {
        self.cmds.extend_from_slice(&[OP_BIND_TEX_3D, unit, tex_id]);
    }

    #[inline]
    pub(super) fn bind_buffer_base(&mut self, target: u32, index: u32, buf_id: u32) {
        self.cmds
            .extend_from_slice(&[OP_BIND_BUF_BASE, target, index, buf_id]);
    }

    #[inline]
    pub(super) fn bind_buffer_range(
        &mut self,
        target: u32,
        index: u32,
        buf_id: u32,
        offset: u32,
        size: u32,
    ) {
        self.cmds
            .extend_from_slice(&[OP_BIND_BUF_RANGE, target, index, buf_id, offset, size]);
    }

    #[inline]
    pub(super) fn buffer_sub_data(&mut self, target: u32, buf_id: u32, dst_off: u32, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let Ok(src_off) = u32::try_from(self.bytes.len()) else {
            return;
        };
        let Ok(len) = u32::try_from(data.len()) else {
            return;
        };
        self.bytes.extend_from_slice(data);
        self.cmds
            .extend_from_slice(&[OP_BUF_SUB_DATA, target, buf_id, dst_off, src_off, len]);
    }

    #[inline]
    pub(super) fn buffer_orphan_sub_data(
        &mut self,
        target: u32,
        buf_id: u32,
        total_bytes: u32,
        usage: u32,
        dst_off: u32,
        data: &[u8],
    ) {
        let Ok(src_off) = u32::try_from(self.bytes.len()) else {
            return;
        };
        let Ok(len) = u32::try_from(data.len()) else {
            return;
        };
        self.bytes.extend_from_slice(data);
        self.cmds.extend_from_slice(&[
            OP_BUF_ORPHAN_SUB,
            target,
            buf_id,
            total_bytes,
            usage,
            dst_off,
            src_off,
            len,
        ]);
    }

    #[inline]
    pub(super) fn enable(&mut self, cap: u32) {
        self.cmds.extend_from_slice(&[OP_ENABLE, cap]);
    }

    #[inline]
    pub(super) fn disable(&mut self, cap: u32) {
        self.cmds.extend_from_slice(&[OP_DISABLE, cap]);
    }

    #[inline]
    pub(super) fn cull_face(&mut self, mode: u32) {
        self.cmds.extend_from_slice(&[OP_CULL_FACE, mode]);
    }

    #[inline]
    pub(super) fn depth_mask(&mut self, enabled: bool) {
        self.cmds
            .extend_from_slice(&[OP_DEPTH_MASK, u32::from(enabled)]);
    }

    #[inline]
    pub(super) fn depth_func(&mut self, func: u32) {
        self.cmds.extend_from_slice(&[OP_DEPTH_FUNC, func]);
    }

    #[inline]
    pub(super) fn color_mask(&mut self, enabled: bool) {
        self.cmds
            .extend_from_slice(&[OP_COLOR_MASK, u32::from(enabled)]);
    }

    #[inline]
    pub(super) fn blend_func_separate(&mut self, sr: u32, dr: u32, sa: u32, da: u32) {
        self.cmds
            .extend_from_slice(&[OP_BLEND_FUNC_SEP, sr, dr, sa, da]);
    }

    #[inline]
    pub(super) fn blend_equation_separate(&mut self, er: u32, ea: u32) {
        self.cmds.extend_from_slice(&[OP_BLEND_EQ_SEP, er, ea]);
    }

    #[inline]
    pub(super) fn polygon_offset(&mut self, factor: f32, units: f32) {
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.extend_from_slice(&[factor, units]);
        self.cmds.extend_from_slice(&[OP_POLY_OFFSET, f_idx]);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stencil_state(
        &mut self,
        func: u32,
        reference: i32,
        read_mask: u32,
        write_mask: u32,
        sfail: u32,
        dpfail: u32,
        dppass: u32,
    ) {
        self.cmds.extend_from_slice(&[
            OP_STENCIL_STATE,
            func,
            reference.cast_unsigned(),
            read_mask,
            write_mask,
            sfail,
            dpfail,
            dppass,
        ]);
    }

    #[inline]
    pub(super) fn bind_framebuffer(&mut self, target: u32, fbo_id: u32) {
        self.cmds.extend_from_slice(&[OP_BIND_FBO, target, fbo_id]);
    }

    #[inline]
    pub(super) fn viewport(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.cmds.extend_from_slice(&[
            OP_VIEWPORT,
            x.cast_unsigned(),
            y.cast_unsigned(),
            w.cast_unsigned(),
            h.cast_unsigned(),
        ]);
    }

    #[inline]
    pub(super) fn scissor(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.cmds.extend_from_slice(&[
            OP_SCISSOR,
            x.cast_unsigned(),
            y.cast_unsigned(),
            w.cast_unsigned(),
            h.cast_unsigned(),
        ]);
    }

    #[inline]
    pub(super) fn clear(&mut self, mask: u32) {
        self.cmds.extend_from_slice(&[OP_CLEAR, mask]);
    }

    #[inline]
    pub(super) fn clear_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.extend_from_slice(&[r, g, b, a]);
        self.cmds.extend_from_slice(&[OP_CLEAR_COLOR, f_idx]);
    }

    #[inline]
    pub(super) fn clear_depth(&mut self, d: f32) {
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.push(d);
        self.cmds.extend_from_slice(&[OP_CLEAR_DEPTH, f_idx]);
    }

    #[inline]
    pub(super) fn clear_stencil(&mut self, s: i32) {
        self.cmds
            .extend_from_slice(&[OP_CLEAR_STENCIL, s.cast_unsigned()]);
    }

    #[inline]
    pub(super) fn front_face(&mut self, mode: u32) {
        self.cmds.extend_from_slice(&[OP_FRONT_FACE, mode]);
    }

    #[inline]
    pub(super) fn uniform_1f(&mut self, loc_id: u32, v: f32) {
        if loc_id == 0 {
            return;
        }
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.push(v);
        self.cmds.extend_from_slice(&[OP_UNIFORM_1F, loc_id, f_idx]);
    }

    #[inline]
    pub(super) fn uniform_2f(&mut self, loc_id: u32, a: f32, b: f32) {
        if loc_id == 0 {
            return;
        }
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.extend_from_slice(&[a, b]);
        self.cmds.extend_from_slice(&[OP_UNIFORM_2F, loc_id, f_idx]);
    }

    #[inline]
    pub(super) fn uniform_3f(&mut self, loc_id: u32, a: f32, b: f32, c: f32) {
        if loc_id == 0 {
            return;
        }
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.extend_from_slice(&[a, b, c]);
        self.cmds.extend_from_slice(&[OP_UNIFORM_3F, loc_id, f_idx]);
    }

    #[inline]
    pub(super) fn uniform_4f(&mut self, loc_id: u32, v: [f32; 4]) {
        if loc_id == 0 {
            return;
        }
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.extend_from_slice(&v);
        self.cmds.extend_from_slice(&[OP_UNIFORM_4F, loc_id, f_idx]);
    }

    #[inline]
    pub(super) fn uniform_1i(&mut self, loc_id: u32, v: i32) {
        if loc_id == 0 {
            return;
        }
        self.cmds
            .extend_from_slice(&[OP_UNIFORM_1I, loc_id, v.cast_unsigned()]);
    }

    #[inline]
    pub(super) fn uniform_4i(&mut self, loc_id: u32, a: i32, b: i32, c: i32, d: i32) {
        if loc_id == 0 {
            return;
        }
        self.cmds.extend_from_slice(&[
            OP_UNIFORM_4I,
            loc_id,
            a.cast_unsigned(),
            b.cast_unsigned(),
            c.cast_unsigned(),
            d.cast_unsigned(),
        ]);
    }

    fn push_uniform_arr(&mut self, op: u32, loc_id: u32, vals: &[f32]) {
        if loc_id == 0 || vals.is_empty() {
            return;
        }
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        let Ok(cnt) = u32::try_from(vals.len()) else {
            return;
        };
        self.floats.extend_from_slice(vals);
        self.cmds.extend_from_slice(&[op, loc_id, f_idx, cnt]);
    }

    #[inline]
    pub(super) fn uniform_1fv(&mut self, loc_id: u32, vals: &[f32]) {
        self.push_uniform_arr(OP_UNIFORM_1FV, loc_id, vals);
    }

    #[inline]
    pub(super) fn uniform_2fv(&mut self, loc_id: u32, vals: &[f32]) {
        self.push_uniform_arr(OP_UNIFORM_2FV, loc_id, vals);
    }

    #[inline]
    pub(super) fn uniform_3fv(&mut self, loc_id: u32, vals: &[f32]) {
        self.push_uniform_arr(OP_UNIFORM_3FV, loc_id, vals);
    }

    #[inline]
    pub(super) fn uniform_4fv(&mut self, loc_id: u32, vals: &[f32]) {
        self.push_uniform_arr(OP_UNIFORM_4FV, loc_id, vals);
    }

    #[inline]
    pub(super) fn uniform_mat3(&mut self, loc_id: u32, m: &[f32; 9]) {
        self.push_uniform_arr(OP_UNIFORM_MAT3, loc_id, m);
    }

    #[inline]
    pub(super) fn uniform_mat4(&mut self, loc_id: u32, m: &[f32; 16]) {
        if loc_id == 0 {
            return;
        }
        let Ok(f_idx) = u32::try_from(self.floats.len()) else {
            return;
        };
        self.floats.extend_from_slice(m);
        self.cmds
            .extend_from_slice(&[OP_UNIFORM_MAT4, loc_id, f_idx]);
    }

    #[inline]
    pub(super) fn uniform_mat4v(&mut self, loc_id: u32, vals: &[f32]) {
        self.push_uniform_arr(OP_UNIFORM_MAT4V, loc_id, vals);
    }

    #[inline]
    pub(super) fn draw_arrays(&mut self, mode: u32, first: i32, count: i32) {
        self.cmds.extend_from_slice(&[
            OP_DRAW_ARRAYS,
            mode,
            first.cast_unsigned(),
            count.cast_unsigned(),
        ]);
    }

    #[inline]
    pub(super) fn draw_elements(&mut self, mode: u32, count: i32, index_type: u32, offset: i32) {
        self.cmds.extend_from_slice(&[
            OP_DRAW_ELEMS,
            mode,
            count.cast_unsigned(),
            index_type,
            offset.cast_unsigned(),
        ]);
    }

    #[inline]
    pub(super) fn draw_elements_instanced(
        &mut self,
        mode: u32,
        count: i32,
        index_type: u32,
        offset: i32,
        instances: i32,
    ) {
        self.cmds.extend_from_slice(&[
            OP_DRAW_ELEMS_INST,
            mode,
            count.cast_unsigned(),
            index_type,
            offset.cast_unsigned(),
            instances.cast_unsigned(),
        ]);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn blit_framebuffer(
        &mut self,
        src_fbo: u32,
        dst_fbo: u32,
        sx0: i32,
        sy0: i32,
        sx1: i32,
        sy1: i32,
        dx0: i32,
        dy0: i32,
        dx1: i32,
        dy1: i32,
        mask: u32,
        filter: u32,
    ) {
        self.cmds.extend_from_slice(&[
            OP_BLIT_FBO,
            src_fbo,
            dst_fbo,
            sx0.cast_unsigned(),
            sy0.cast_unsigned(),
            sx1.cast_unsigned(),
            sy1.cast_unsigned(),
            dx0.cast_unsigned(),
            dy0.cast_unsigned(),
            dx1.cast_unsigned(),
            dy1.cast_unsigned(),
            mask,
            filter,
        ]);
    }
}

impl Drop for GlCmdBuf {
    fn drop(&mut self) {
        komyo_gl_drop(self.ctx_id);
    }
}
