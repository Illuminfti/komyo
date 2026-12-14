//! Declarative `Komyo-Pipe` DSL for compact agent-first 3D staging.
//!
//! Coordinates follow `Komyo`'s right-handed convention (`+Y` up, `+Z` toward
//! viewer, counterclockwise outward faces). Rotations in `rot(rx, ry, rz)` use
//! `YXZ` Euler degrees by default; pass `unit="rad"` or `radians=true` for
//! radians.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::ksl::{KslGraph, KslKind, preset_graph};
use crate::mesh_ops::{self, CsgOp, TopologyReport};
use crate::primitives::MaterialPreset;
use crate::stage::{
    CameraSpec, ColorSpec, CustomMaterialSpec, EntitySpec, MaterialSpec, ScaleSpec, ShapeSpec,
    SheenSpec, Stage, StageError, StageOp, area_light_basis, parse_stylized_mode,
    stylized_mode_name,
};
use crate::textures::ProceduralTexture;
use crate::{
    FogMode, IBL_NIGHT, IBL_SKY, IBL_STUDIO, IBL_SUNSET, MAX_CUSTOM_SHADERS, SceneLight, SkyMode,
    TonemapMode,
};

const DEFAULT_VIEWPORT: [u32; 2] = [1024, 768];
const DEFAULT_FOV_DEG: f32 = 38.0;
const DEFAULT_FRAME_FILL: f32 = 0.62;
const DEFAULT_FRAME_AZ: f32 = 32.0;
const DEFAULT_FRAME_EL: f32 = 20.0;
const MAX_INSTANCING_COUNT: usize = 10_000;

const COMPACT_SPEC: &str = r#"# Komyo-Pipe DSL (RH, +Y up, +Z viewer, CCW, YXZ deg; `;`/nl stmts; `#`/`//` comments; `id = head | verb`)
Heads:
- box(w,h,d) rounded_box(w,h,d,r) sphere(r,segs,rings) capsule(r,h) cylinder(r,h|rt,rb,h) cone(r,h) octahedron(r) icosahedron(r)
- torus(major,minor) torus_knot(p,q,r,tube) plane(w,d) grid(size,divs) ring(in,out) tube(pts,r,closed) lathe(pts,segs) extrude(pts,d,bevel) terrain(size,divs,h,seed)
- text3d("KOMYO",height=1,depth=0.2,bevel=0.02) decal(target,pos,normal,size) load("f.glb|obj|stl|ply") clone(id) id

Placement:
- place(x,y,z) rot(rx,ry,rz,unit="deg|rad") scale(s|x,y,z) look_at(x,y,z|id) align_y0() place_on(id) snap_to(id,side="top|bottom|left|right|front|back",gap)
- parent(id) visible(bool) lod(dist,ratio) array(nx,ny,nz,step) scatter(count,r,seed)
- subdivide(n) simplify(ratio) smooth(iters,lambda) csg_union/csg_subtract/csg_intersect(other,res) weld(eps) recompute_normals() center() normalize_scale(s) check_manifold() play(clip,speed)

Materials & Shaders:
- mat("preset"): brushed_titanium matte_clay anodized_dark gold chrome glass obsidian ceramic neon_cyan neon_amber car_paint velvet crystal holographic
- mat(color,metal,rough,emissive,alpha,clearcoat,sheen,transmission,ior,iridescence,anisotropy,specular,thickness,attenuation,attenuation_dist,style="pbr|toon|hologram|water|dissolve",style_param,time,shader="plasma|energy_shield|lava"|slot,params=(...),tex,tex_scale,double_sided,unlit)
- tex: carbon_fiber wood brick marble brushed_metal hex_grid concrete checker

Env, FX & Asserts:
- light("studio|sunset|moon|ink") dir_light(dir,color,int) point_light(x,y,z,color,int,range) spot_light(pos,dir,color,int,range,in,out) area_light(pos,dir,width,height,color,intensity)
- sky("atmospheric|sunset|night|solid|studio",color) fog("linear|exp2|none",color,near,far,density,height_falloff) ibl("studio|sky|sunset|night",int) hdr_studio(int,rot)
- bloom(int,thresh,r) tonemap("agx|aces|neutral|reinhard",exp,vig,chrom) ssao(int,r) ssr(intensity=0.6) oit(true) dof(focus,ap,blur) grade(sat,con,temp) fxaa(true) post_shader("retro_crt")
- shadow_softness(1.5) shadow_size(2048) shadow_cascades(3) point_shadow(0) clip_plane(nx,ny,nz,d) axes(size) grid_lines(size,divs) settle_physics(steps=60)
- viewport(w,h) camera(fov=38,eye,target) frame(target,fill=0.62,az=32,el=20)
- assert(...): in_view clipped grounded watertight manifold healthy() coverage triangles min_y max_y height raycast_hits(origin,dir,id); ops: == != >= <= > < !
"#;

/// Summary returned after evaluating a `Komyo-Pipe` script against a [`Stage`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipeReport {
    pub entities_created: Vec<String>,
    pub assertions_passed: usize,
    pub lighting: Option<String>,
    pub camera_framed: bool,
    pub warnings: Vec<String>,
    pub topology: Vec<(String, TopologyReport)>,
}

/// Compact ~500-token `Komyo-Pipe` specification for LLM system prompts.
#[must_use]
pub const fn pipe_spec_compact() -> &'static str {
    COMPACT_SPEC
}

/// Parse and evaluate a `Komyo-Pipe` DSL script transactionally on `stage`.
///
/// All statements execute on a staged clone and commit atomically on success;
/// any syntax error, invalid argument, or failed inline `assert(...)` leaves
/// `stage` untouched and returns a structured [`StageError`] with `pipe:line:col`
/// location and fix hint.
///
/// # Errors
/// Returns a [`StageError`] on lexical, syntactic, semantic, validation, or
/// inline assertion failures.
pub fn eval_pipe(stage: &mut Stage, source: &str) -> Result<PipeReport, StageError> {
    let tokens = tokenize(source)?;
    let stmts = Parser::new(tokens).parse_program()?;

    let mut working = stage.clone();
    let mut ctx = EvalContext::new();
    for stmt in &stmts {
        ctx.exec_stmt(&mut working, stmt)?;
    }

    *stage = working;
    Ok(ctx.report)
}

// ---------------------------------------------------------------------------
// Source locations and numeric helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    line: usize,
    col: usize,
}

fn pipe_err(
    code: &'static str,
    span: Span,
    message: impl Into<String>,
    hint: impl Into<String>,
) -> StageError {
    StageError::new(
        code,
        format!("pipe:{}:{}", span.line, span.col),
        message,
        hint,
    )
}

fn attach_span(mut err: StageError, span: Span) -> StageError {
    if !err.path.starts_with("pipe:") {
        err.path = format!("pipe:{}:{} ({})", span.line, span.col, err.path);
    }
    err
}

#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_u32(v: f64, span: Span, label: &str) -> Result<u32, StageError> {
    if !v.is_finite() || v < 0.0 || v > f64::from(u32::MAX) || (v - v.trunc()).abs() > 1e-6 {
        return Err(pipe_err(
            "INVALID_ARGUMENT",
            span,
            format!("{label} expects a non-negative integer, got {v}"),
            format!("pass a non-negative integer for {label}"),
        ));
    }
    Ok(v.round() as u32)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_u64(v: f64, span: Span, label: &str) -> Result<u64, StageError> {
    if !v.is_finite()
        || !(0.0..=9_007_199_254_740_991.0).contains(&v)
        || (v - v.trunc()).abs() > 1e-6
    {
        return Err(pipe_err(
            "INVALID_ARGUMENT",
            span,
            format!("{label} expects a non-negative integer, got {v}"),
            format!("pass a non-negative integer for {label}"),
        ));
    }
    Ok(v.round() as u64)
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Ident(String),
    Number(f64),
    Str(String),
    HexColor(String),
    Bool(bool),
    Pipe,
    Eq,
    EqEq,
    NotEq,
    Ge,
    Le,
    Gt,
    Lt,
    Bang,
    AndAnd,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Newline,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    span: Span,
}

const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

const fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    i: usize,
    line: usize,
    col: usize,
    depth: usize,
}

impl<'a> Lexer<'a> {
    const fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            i: 0,
            line: 1,
            col: 1,
            depth: 0,
        }
    }

    const fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
        }
    }

    fn skip_line_comment(&mut self) {
        while self.i < self.bytes.len() && self.bytes[self.i] != b'\n' {
            self.i += 1;
            self.col += 1;
        }
    }

    fn lex_hash(&mut self) -> Option<Token> {
        let span = self.span();
        if self.depth > 0 {
            let hex_start = self.i + 1;
            let mut hex_end = hex_start;
            while hex_end < self.bytes.len() && self.bytes[hex_end].is_ascii_hexdigit() {
                hex_end += 1;
            }
            let hex_len = hex_end - hex_start;
            let boundary_ok =
                hex_end == self.bytes.len() || !is_ident_continue(self.bytes[hex_end]);
            if matches!(hex_len, 3 | 6 | 8) && boundary_ok {
                let raw = self.source[self.i..hex_end].to_owned();
                self.col += hex_end - self.i;
                self.i = hex_end;
                return Some(Token {
                    kind: TokenKind::HexColor(raw),
                    span,
                });
            }
        }
        self.skip_line_comment();
        None
    }

    fn lex_string(&mut self) -> Result<Token, StageError> {
        let span = self.span();
        let quote = self.bytes[self.i];
        self.i += 1;
        self.col += 1;
        let mut out = String::new();
        while self.i < self.bytes.len() {
            let c = self.bytes[self.i];
            if c == b'\n' {
                break;
            }
            if c == b'\\' {
                self.i += 1;
                self.col += 1;
                if self.i >= self.bytes.len() {
                    break;
                }
                let esc = match self.bytes[self.i] {
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'\\' => '\\',
                    b'"' => '"',
                    b'\'' => '\'',
                    other => {
                        return Err(pipe_err(
                            "PIPE_SYNTAX",
                            self.span(),
                            format!("unsupported escape sequence '\\{}'", char::from(other)),
                            "use \\\", \\', \\\\, \\n, \\r, or \\t inside string literals",
                        ));
                    }
                };
                out.push(esc);
                self.i += 1;
                self.col += 1;
                continue;
            }
            if c == quote {
                self.i += 1;
                self.col += 1;
                return Ok(Token {
                    kind: TokenKind::Str(out),
                    span,
                });
            }
            let Some(ch) = self.source[self.i..].chars().next() else {
                break;
            };
            out.push(ch);
            self.i += ch.len_utf8();
            self.col += 1;
        }
        Err(pipe_err(
            "PIPE_SYNTAX",
            span,
            "unterminated string literal",
            "close the string literal with a matching quote before end of line",
        ))
    }

    fn lex_number(&mut self) -> Result<Token, StageError> {
        let span = self.span();
        let start = self.i;
        let len = self.bytes.len();
        if self.bytes[self.i] == b'-' || self.bytes[self.i] == b'+' {
            self.i += 1;
        }
        while self.i < len && self.bytes[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i < len && self.bytes[self.i] == b'.' {
            self.i += 1;
            while self.i < len && self.bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < len && (self.bytes[self.i] == b'e' || self.bytes[self.i] == b'E') {
            self.i += 1;
            if self.i < len && (self.bytes[self.i] == b'+' || self.bytes[self.i] == b'-') {
                self.i += 1;
            }
            let exp_start = self.i;
            while self.i < len && self.bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == exp_start {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    span,
                    format!(
                        "malformed exponent in number '{}'",
                        &self.source[start..self.i]
                    ),
                    "provide digits after exponent marker, e.g. 1e-5",
                ));
            }
        }
        let raw = &self.source[start..self.i];
        let val: f64 = raw.parse().map_err(|_| {
            pipe_err(
                "PIPE_SYNTAX",
                span,
                format!("invalid numeric literal '{raw}'"),
                "use standard decimal or scientific notation such as -1.5 or 1e-5",
            )
        })?;
        if !val.is_finite() {
            return Err(pipe_err(
                "PIPE_SYNTAX",
                span,
                format!("numeric literal '{raw}' overflows finite range"),
                "use a finite floating-point number",
            ));
        }
        self.col += self.i - start;
        Ok(Token {
            kind: TokenKind::Number(val),
            span,
        })
    }

    fn lex_ident(&mut self) -> Token {
        let span = self.span();
        let start = self.i;
        while self.i < self.bytes.len() && is_ident_continue(self.bytes[self.i]) {
            self.i += 1;
        }
        let word = &self.source[start..self.i];
        let kind = match word {
            "true" => TokenKind::Bool(true),
            "false" => TokenKind::Bool(false),
            _ => TokenKind::Ident(word.to_owned()),
        };
        self.col += self.i - start;
        Token { kind, span }
    }

    fn starts_number(&self) -> bool {
        let b = self.bytes[self.i];
        let len = self.bytes.len();
        b.is_ascii_digit()
            || (b == b'.' && self.i + 1 < len && self.bytes[self.i + 1].is_ascii_digit())
            || ((b == b'-' || b == b'+')
                && self.i + 1 < len
                && (self.bytes[self.i + 1].is_ascii_digit()
                    || (self.bytes[self.i + 1] == b'.'
                        && self.i + 2 < len
                        && self.bytes[self.i + 2].is_ascii_digit())))
    }

    fn tokenize_all(&mut self) -> Result<Vec<Token>, StageError> {
        let len = self.bytes.len();
        let mut tokens = Vec::with_capacity(len / 4 + 8);

        while self.i < len {
            let b = self.bytes[self.i];
            let span = self.span();

            if matches!(b, b' ' | b'\t' | b'\r') {
                self.i += 1;
                self.col += 1;
                continue;
            }
            if b == b'\n' {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    span,
                });
                self.i += 1;
                self.line += 1;
                self.col = 1;
                continue;
            }
            if b == b'/' && self.i + 1 < len && self.bytes[self.i + 1] == b'/' {
                self.skip_line_comment();
                continue;
            }
            if b == b'#' {
                if let Some(tok) = self.lex_hash() {
                    tokens.push(tok);
                }
                continue;
            }
            if b == b'"' || b == b'\'' {
                tokens.push(self.lex_string()?);
                continue;
            }
            if self.starts_number() {
                tokens.push(self.lex_number()?);
                continue;
            }
            if is_ident_start(b) {
                tokens.push(self.lex_ident());
                continue;
            }
            if let Some(tok) = self.lex_operator(span) {
                tokens.push(tok);
                continue;
            }

            let bad = self.source[self.i..].chars().next().unwrap_or('?');
            return Err(pipe_err(
                "PIPE_SYNTAX",
                span,
                format!("unexpected character '{bad}'"),
                "remove the stray character or quote strings with \"...\"",
            ));
        }

        tokens.push(Token {
            kind: TokenKind::Eof,
            span: self.span(),
        });
        Ok(tokens)
    }

    fn lex_operator(&mut self, span: Span) -> Option<Token> {
        let b = self.bytes[self.i];
        if self.i + 1 < self.bytes.len() {
            let two = match (b, self.bytes[self.i + 1]) {
                (b'=', b'=') => Some(TokenKind::EqEq),
                (b'!', b'=') => Some(TokenKind::NotEq),
                (b'>', b'=') => Some(TokenKind::Ge),
                (b'<', b'=') => Some(TokenKind::Le),
                (b'&', b'&') => Some(TokenKind::AndAnd),
                _ => None,
            };
            if let Some(kind) = two {
                self.i += 2;
                self.col += 2;
                return Some(Token { kind, span });
            }
        }
        let kind = match b {
            b'|' => TokenKind::Pipe,
            b'=' => TokenKind::Eq,
            b'>' => TokenKind::Gt,
            b'<' => TokenKind::Lt,
            b'!' => TokenKind::Bang,
            b'(' => {
                self.depth += 1;
                TokenKind::LParen
            }
            b')' => {
                self.depth = self.depth.saturating_sub(1);
                TokenKind::RParen
            }
            b'[' => {
                self.depth += 1;
                TokenKind::LBracket
            }
            b']' => {
                self.depth = self.depth.saturating_sub(1);
                TokenKind::RBracket
            }
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            _ => return None,
        };
        self.i += 1;
        self.col += 1;
        Some(Token { kind, span })
    }
}

fn tokenize(source: &str) -> Result<Vec<Token>, StageError> {
    Lexer::new(source).tokenize_all()
}

// ---------------------------------------------------------------------------
// AST and Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Expr {
    Number(f64, Span),
    Str(String, Span),
    HexColor(String, Span),
    Bool(bool, Span),
    Ident(String, Span),
    Tuple(Vec<Expr>, Span),
}

impl Expr {
    const fn span(&self) -> Span {
        match self {
            Self::Number(_, s)
            | Self::Str(_, s)
            | Self::HexColor(_, s)
            | Self::Bool(_, s)
            | Self::Ident(_, s)
            | Self::Tuple(_, s) => *s,
        }
    }
}

#[derive(Debug, Clone)]
struct Arg {
    name: Option<String>,
    value: Expr,
    span: Span,
}

#[derive(Debug, Clone)]
struct Call {
    name: String,
    args: Vec<Arg>,
    span: Span,
}

#[derive(Debug, Clone)]
enum PipeStage {
    Call(Call),
    Ident(String, Span),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompOp {
    Eq,
    Ne,
    Ge,
    Le,
    Gt,
    Lt,
}

impl CompOp {
    const fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Ge => ">=",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Lt => "<",
        }
    }
}

#[derive(Debug, Clone)]
enum AssertRhs {
    Bool(bool),
    Number(f64),
    Call(Call),
}

#[derive(Debug, Clone)]
enum AssertItem {
    Truthy {
        call: Call,
        negated: bool,
        span: Span,
    },
    Compare {
        lhs: Call,
        op: CompOp,
        rhs: AssertRhs,
        span: Span,
    },
}

#[derive(Debug, Clone)]
enum Stmt {
    Binding {
        name: String,
        stages: Vec<PipeStage>,
        span: Span,
    },
    Pipeline {
        stages: Vec<PipeStage>,
        span: Span,
    },
    Assert {
        items: Vec<AssertItem>,
    },
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    const fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline) {
            self.bump();
        }
    }

    fn skip_separators(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Semi) {
            self.bump();
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, StageError> {
        let mut stmts = Vec::new();
        self.skip_separators();
        while !matches!(self.peek().kind, TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
            match self.peek().kind {
                TokenKind::Newline | TokenKind::Semi | TokenKind::Eof => self.skip_separators(),
                _ => {
                    let tok = self.peek();
                    return Err(pipe_err(
                        "PIPE_SYNTAX",
                        tok.span,
                        format!("unexpected token {:?} after statement", tok.kind),
                        "separate statements with a newline or ';', or chain verbs with '|'",
                    ));
                }
            }
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, StageError> {
        let start_span = self.peek().span;
        if let TokenKind::Ident(ref name) = self.peek().kind {
            if name == "assert" && matches!(self.peek_at(1).kind, TokenKind::LParen) {
                return self.parse_assert_stmt();
            }
            if matches!(self.peek_at(1).kind, TokenKind::Eq) {
                let binding_name = name.clone();
                self.bump();
                self.bump();
                self.skip_newlines();
                let stages = self.parse_pipeline()?;
                return Ok(Stmt::Binding {
                    name: binding_name,
                    stages,
                    span: start_span,
                });
            }
        }
        let stages = self.parse_pipeline()?;
        Ok(Stmt::Pipeline {
            stages,
            span: start_span,
        })
    }

    fn parse_pipeline(&mut self) -> Result<Vec<PipeStage>, StageError> {
        let mut stages = vec![self.parse_pipe_stage()?];
        loop {
            let mut look = 0_usize;
            while matches!(self.peek_at(look).kind, TokenKind::Newline) {
                look += 1;
            }
            if matches!(self.peek_at(look).kind, TokenKind::Pipe) {
                self.pos += look + 1;
                self.skip_newlines();
                stages.push(self.parse_pipe_stage()?);
            } else {
                break;
            }
        }
        Ok(stages)
    }

    fn parse_pipe_stage(&mut self) -> Result<PipeStage, StageError> {
        let tok = self.bump();
        let TokenKind::Ident(name) = tok.kind else {
            return Err(pipe_err(
                "PIPE_SYNTAX",
                tok.span,
                format!("expected verb or entity identifier, got {:?}", tok.kind),
                "start each pipe stage with a verb like box(1, 2, 1), mat(\"gold\"), or an entity name",
            ));
        };
        if matches!(self.peek().kind, TokenKind::LParen) {
            let args = self.parse_call_args()?;
            Ok(PipeStage::Call(Call {
                name,
                args,
                span: tok.span,
            }))
        } else {
            Ok(PipeStage::Ident(name, tok.span))
        }
    }

    fn parse_call(&mut self) -> Result<Call, StageError> {
        let tok = self.bump();
        let TokenKind::Ident(name) = tok.kind else {
            return Err(pipe_err(
                "PIPE_SYNTAX",
                tok.span,
                format!("expected function call, got {:?}", tok.kind),
                "write a predicate call such as in_view(hero) or coverage(hero)",
            ));
        };
        if !matches!(self.peek().kind, TokenKind::LParen) {
            return Err(pipe_err(
                "PIPE_SYNTAX",
                self.peek().span,
                format!("expected '(' after '{name}'"),
                format!("call '{name}(...)' with parentheses"),
            ));
        }
        let args = self.parse_call_args()?;
        Ok(Call {
            name,
            args,
            span: tok.span,
        })
    }

    fn parse_call_args(&mut self) -> Result<Vec<Arg>, StageError> {
        let open = self.bump();
        debug_assert!(matches!(open.kind, TokenKind::LParen));
        self.skip_newlines();
        let mut args = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            if matches!(self.peek().kind, TokenKind::Eof) {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    open.span,
                    "unclosed '(' in argument list",
                    "add a matching ')' to close the call arguments",
                ));
            }
            let arg_span = self.peek().span;
            if let TokenKind::Ident(ref key) = self.peek().kind
                && matches!(self.peek_at(1).kind, TokenKind::Eq)
            {
                let key_name = key.clone();
                self.bump();
                self.bump();
                self.skip_newlines();
                let value = self.parse_expr()?;
                args.push(Arg {
                    name: Some(key_name),
                    value,
                    span: arg_span,
                });
            } else {
                let value = self.parse_expr()?;
                args.push(Arg {
                    name: None,
                    value,
                    span: arg_span,
                });
            }
            self.skip_newlines();
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
                self.skip_newlines();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    self.peek().span,
                    format!(
                        "expected ',' or ')' in argument list, got {:?}",
                        self.peek().kind
                    ),
                    "separate call arguments with commas",
                ));
            }
        }
        self.bump();
        Ok(args)
    }

    fn parse_expr(&mut self) -> Result<Expr, StageError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Number(n) => Ok(Expr::Number(n, tok.span)),
            TokenKind::Str(s) => Ok(Expr::Str(s, tok.span)),
            TokenKind::HexColor(h) => Ok(Expr::HexColor(h, tok.span)),
            TokenKind::Bool(b) => Ok(Expr::Bool(b, tok.span)),
            TokenKind::Ident(id) => Ok(Expr::Ident(id, tok.span)),
            TokenKind::LParen => self.parse_seq(&TokenKind::RParen, tok.span),
            TokenKind::LBracket => self.parse_seq(&TokenKind::RBracket, tok.span),
            other => Err(pipe_err(
                "PIPE_SYNTAX",
                tok.span,
                format!("expected value expression, got {other:?}"),
                "provide a number, string, #rrggbb hex color, bool, identifier, or (x, y, z) tuple",
            )),
        }
    }

    fn parse_seq(&mut self, close: &TokenKind, open_span: Span) -> Result<Expr, StageError> {
        self.skip_newlines();
        let mut items = Vec::new();
        while &self.peek().kind != close {
            if matches!(self.peek().kind, TokenKind::Eof) {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    open_span,
                    "unclosed tuple or array literal",
                    "add the matching closing ')' or ']'",
                ));
            }
            items.push(self.parse_expr()?);
            self.skip_newlines();
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
                self.skip_newlines();
            } else if &self.peek().kind != close {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    self.peek().span,
                    format!(
                        "expected ',' or closing delimiter, got {:?}",
                        self.peek().kind
                    ),
                    "separate tuple elements with commas, e.g. (1, 0, 2)",
                ));
            }
        }
        self.bump();
        Ok(Expr::Tuple(items, open_span))
    }

    fn parse_assert_stmt(&mut self) -> Result<Stmt, StageError> {
        let head = self.bump();
        let open = self.bump();
        debug_assert!(matches!(open.kind, TokenKind::LParen));
        self.skip_newlines();

        let mut items = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            if matches!(self.peek().kind, TokenKind::Eof) {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    open.span,
                    "unclosed '(' in assert(...)",
                    "close the assert(...) call with ')'",
                ));
            }
            items.push(self.parse_assert_item()?);
            self.skip_newlines();
            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::AndAnd) {
                self.bump();
                self.skip_newlines();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    self.peek().span,
                    format!(
                        "expected ',' or ')' in assert(...), got {:?}",
                        self.peek().kind
                    ),
                    "separate assertion expressions with commas, e.g. assert(in_view(hero), grounded(hero))",
                ));
            }
        }
        self.bump();
        if items.is_empty() {
            return Err(pipe_err(
                "PIPE_SYNTAX",
                head.span,
                "assert() requires at least one check expression",
                "pass checks such as assert(in_view(hero), grounded(hero))",
            ));
        }
        Ok(Stmt::Assert { items })
    }

    fn parse_assert_item(&mut self) -> Result<AssertItem, StageError> {
        let start_span = self.peek().span;
        if matches!(self.peek().kind, TokenKind::Bang) {
            self.bump();
            self.skip_newlines();
            let call = self.parse_call()?;
            return Ok(AssertItem::Truthy {
                call,
                negated: true,
                span: start_span,
            });
        }
        let lhs = self.parse_call()?;
        let op = match self.peek().kind {
            TokenKind::EqEq => Some(CompOp::Eq),
            TokenKind::NotEq => Some(CompOp::Ne),
            TokenKind::Ge => Some(CompOp::Ge),
            TokenKind::Le => Some(CompOp::Le),
            TokenKind::Gt => Some(CompOp::Gt),
            TokenKind::Lt => Some(CompOp::Lt),
            _ => None,
        };
        let Some(op) = op else {
            return Ok(AssertItem::Truthy {
                call: lhs,
                negated: false,
                span: start_span,
            });
        };
        self.bump();
        self.skip_newlines();
        let rhs = match self.peek().kind {
            TokenKind::Bool(b) => {
                self.bump();
                AssertRhs::Bool(b)
            }
            TokenKind::Number(n) => {
                self.bump();
                AssertRhs::Number(n)
            }
            TokenKind::Ident(_) => AssertRhs::Call(self.parse_call()?),
            _ => {
                let tok = self.peek();
                return Err(pipe_err(
                    "PIPE_SYNTAX",
                    tok.span,
                    format!(
                        "expected bool, number, or predicate on right-hand side of '{}', got {:?}",
                        op.symbol(),
                        tok.kind
                    ),
                    "compare against a boolean, number, or predicate, e.g. coverage(hero) >= 0.15",
                ));
            }
        };
        Ok(AssertItem::Compare {
            lhs,
            op,
            rhs,
            span: start_span,
        })
    }
}

// ---------------------------------------------------------------------------
// Argument extraction helpers
// ---------------------------------------------------------------------------

struct ArgView<'a> {
    verb: &'a str,
    positional: Vec<&'a Arg>,
    named: HashMap<&'a str, &'a Arg>,
    used_pos: usize,
    used_named: HashSet<&'a str>,
}

impl<'a> ArgView<'a> {
    fn new(call: &'a Call) -> Result<Self, StageError> {
        let mut positional = Vec::new();
        let mut named = HashMap::new();
        for arg in &call.args {
            if let Some(key) = arg.name.as_deref() {
                if named.insert(key, arg).is_some() {
                    return Err(pipe_err(
                        "INVALID_ARGUMENT",
                        arg.span,
                        format!("duplicate named argument '{key}' in '{}()'", call.name),
                        format!("specify '{key}' at most once"),
                    ));
                }
            } else {
                positional.push(arg);
            }
        }
        Ok(Self {
            verb: &call.name,
            positional,
            named,
            used_pos: 0,
            used_named: HashSet::new(),
        })
    }

    fn take_named(&mut self, names: &[&str]) -> Option<&'a Arg> {
        for &name in names {
            if let Some((&key, &arg)) = self.named.get_key_value(name) {
                self.used_named.insert(key);
                return Some(arg);
            }
        }
        None
    }

    fn take_arg(&mut self, pos: Option<usize>, names: &[&str]) -> Option<&'a Arg> {
        if let Some(arg) = self.take_named(names) {
            return Some(arg);
        }
        if let Some(idx) = pos
            && let Some(&arg) = self.positional.get(idx)
        {
            self.used_pos = self.used_pos.max(idx + 1);
            return Some(arg);
        }
        None
    }

    fn f32_opt(&mut self, pos: Option<usize>, names: &[&str]) -> Result<Option<f32>, StageError> {
        let Some(arg) = self.take_arg(pos, names) else {
            return Ok(None);
        };
        expr_as_f32(&arg.value, self.verb).map(Some)
    }

    fn u32_opt(&mut self, pos: Option<usize>, names: &[&str]) -> Result<Option<u32>, StageError> {
        let Some(arg) = self.take_arg(pos, names) else {
            return Ok(None);
        };
        let Expr::Number(n, s) = arg.value else {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                arg.span,
                format!("expected integer argument in '{}()'", self.verb),
                "pass a non-negative integer value",
            ));
        };
        f64_to_u32(n, s, self.verb).map(Some)
    }

    fn u64_opt(&mut self, pos: Option<usize>, names: &[&str]) -> Result<Option<u64>, StageError> {
        let Some(arg) = self.take_arg(pos, names) else {
            return Ok(None);
        };
        let Expr::Number(n, s) = arg.value else {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                arg.span,
                format!("expected integer argument in '{}()'", self.verb),
                "pass a non-negative integer value",
            ));
        };
        f64_to_u64(n, s, self.verb).map(Some)
    }

    fn bool_opt(&mut self, pos: Option<usize>, names: &[&str]) -> Result<Option<bool>, StageError> {
        let Some(arg) = self.take_arg(pos, names) else {
            return Ok(None);
        };
        match arg.value {
            Expr::Bool(b, _) => Ok(Some(b)),
            _ => Err(pipe_err(
                "INVALID_ARGUMENT",
                arg.span,
                format!("expected boolean (true or false) in '{}()'", self.verb),
                "pass true or false",
            )),
        }
    }

    fn str_or_ident_opt(
        &mut self,
        pos: Option<usize>,
        names: &[&str],
    ) -> Result<Option<String>, StageError> {
        let Some(arg) = self.take_arg(pos, names) else {
            return Ok(None);
        };
        match &arg.value {
            Expr::Str(s, _) | Expr::Ident(s, _) => Ok(Some(s.clone())),
            _ => Err(pipe_err(
                "INVALID_ARGUMENT",
                arg.span,
                format!("expected string or identifier in '{}()'", self.verb),
                "pass a quoted string or identifier",
            )),
        }
    }

    fn vec3_named(&mut self, names: &[&str]) -> Result<Option<[f32; 3]>, StageError> {
        let Some(arg) = self.take_named(names) else {
            return Ok(None);
        };
        expr_as_vec3(&arg.value, self.verb).map(Some)
    }

    fn finish(&self, allowed_named: &[&str]) -> Result<(), StageError> {
        if self.positional.len() > self.used_pos {
            let extra = self.positional[self.used_pos];
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                extra.span,
                format!(
                    "too many positional arguments for '{}()' (got {}, expected at most {})",
                    self.verb,
                    self.positional.len(),
                    self.used_pos
                ),
                format!("check argument list for '{}()'", self.verb),
            ));
        }
        for (&key, arg) in &self.named {
            if !self.used_named.contains(key) {
                let valid = if allowed_named.is_empty() {
                    "no named arguments".to_owned()
                } else {
                    format!("valid named arguments: {}", allowed_named.join(", "))
                };
                return Err(pipe_err(
                    "UNKNOWN_ARGUMENT",
                    arg.span,
                    format!("unknown named argument '{key}' in '{}()'", self.verb),
                    valid,
                ));
            }
        }
        Ok(())
    }
}

fn expr_as_f32(expr: &Expr, verb: &str) -> Result<f32, StageError> {
    match *expr {
        Expr::Number(n, s) => {
            let v = f64_to_f32(n);
            if !v.is_finite() {
                return Err(pipe_err(
                    "INVALID_ARGUMENT",
                    s,
                    format!("numeric argument overflows f32 in '{verb}()'"),
                    "provide a finite f32 value",
                ));
            }
            Ok(v)
        }
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected number in '{verb}()'"),
            "provide a numeric literal",
        )),
    }
}

fn expr_as_vec2(expr: &Expr, verb: &str) -> Result<[f32; 2], StageError> {
    match expr {
        Expr::Tuple(items, _) if items.len() == 2 => {
            Ok([expr_as_f32(&items[0], verb)?, expr_as_f32(&items[1], verb)?])
        }
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected 2-component tuple (x, y) in '{verb}()'"),
            "pass a 2-number tuple such as (0.5, 1.0)",
        )),
    }
}

fn expr_as_vec2_list(expr: &Expr, verb: &str) -> Result<Vec<[f32; 2]>, StageError> {
    match expr {
        Expr::Tuple(items, _) => items.iter().map(|item| expr_as_vec2(item, verb)).collect(),
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected list of 2D points [(x, y), ...] in '{verb}()'"),
            "pass a list of 2D tuples such as [(0, 0), (1, 0), (1, 1), (0, 1)]",
        )),
    }
}

fn expr_as_vec3_exact(expr: &Expr, verb: &str) -> Result<[f32; 3], StageError> {
    match expr {
        Expr::Tuple(items, _) if items.len() == 3 => Ok([
            expr_as_f32(&items[0], verb)?,
            expr_as_f32(&items[1], verb)?,
            expr_as_f32(&items[2], verb)?,
        ]),
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected 3-component tuple (x, y, z) in '{verb}()'"),
            "pass a 3-number tuple such as (1, 0, 2)",
        )),
    }
}

fn expr_as_vec4_exact(expr: &Expr, verb: &str) -> Result<[f32; 4], StageError> {
    match expr {
        Expr::Tuple(items, _) if items.len() == 4 => Ok([
            expr_as_f32(&items[0], verb)?,
            expr_as_f32(&items[1], verb)?,
            expr_as_f32(&items[2], verb)?,
            expr_as_f32(&items[3], verb)?,
        ]),
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected 4-component tuple (nx, ny, nz, d) in '{verb}()'"),
            "pass a 4-number tuple such as (0, -1, 0, 0)",
        )),
    }
}

fn expr_as_vec3_list(expr: &Expr, verb: &str) -> Result<Vec<[f32; 3]>, StageError> {
    match expr {
        Expr::Tuple(items, _) => items
            .iter()
            .map(|item| expr_as_vec3_exact(item, verb))
            .collect(),
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected list of 3D points [(x, y, z), ...] in '{verb}()'"),
            "pass a list of 3D tuples such as [(0, 0, 0), (1, 1, 0), (2, 0, 0)]",
        )),
    }
}

fn expr_as_linear_rgb(expr: &Expr, verb: &str) -> Result<[f32; 3], StageError> {
    let rgba = expr_as_linear_rgba(expr, verb)?;
    Ok([rgba[0], rgba[1], rgba[2]])
}

fn expr_as_vec3(expr: &Expr, verb: &str) -> Result<[f32; 3], StageError> {
    match expr {
        Expr::Number(n, _) => {
            let s = f64_to_f32(*n);
            Ok([s, s, s])
        }
        Expr::Tuple(items, _) if items.len() == 3 => Ok([
            expr_as_f32(&items[0], verb)?,
            expr_as_f32(&items[1], verb)?,
            expr_as_f32(&items[2], verb)?,
        ]),
        _ => Err(pipe_err(
            "INVALID_ARGUMENT",
            expr.span(),
            format!("expected 3-component tuple (x, y, z) in '{verb}()'"),
            "pass a 3-number tuple such as (1, 0, 2)",
        )),
    }
}

fn expr_as_linear_rgba(expr: &Expr, verb: &str) -> Result<[f32; 4], StageError> {
    match expr {
        Expr::HexColor(raw, span) | Expr::Str(raw, span) => parse_hex_linear(raw, *span),
        Expr::Tuple(items, span) if items.len() == 3 || items.len() == 4 => {
            let r = expr_as_f32(&items[0], verb)?;
            let g = expr_as_f32(&items[1], verb)?;
            let b = expr_as_f32(&items[2], verb)?;
            let a = if items.len() == 4 {
                expr_as_f32(&items[3], verb)?
            } else {
                1.0
            };
            if ![r, g, b, a].into_iter().all(|c| c.is_finite() && c >= 0.0) {
                return Err(pipe_err(
                    "INVALID_MATERIAL",
                    *span,
                    "color components must be finite and non-negative",
                    "use #rrggbb hex or non-negative linear (r, g, b) values",
                ));
            }
            Ok([r, g, b, a])
        }
        _ => Err(pipe_err(
            "INVALID_MATERIAL",
            expr.span(),
            format!("invalid color value in '{verb}()'"),
            "use #rrggbb hex (e.g. #ff6633) or linear tuple (r, g, b)",
        )),
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn parse_hex_linear(raw: &str, span: Span) -> Result<[f32; 4], StageError> {
    let trimmed = raw.strip_prefix('#').unwrap_or(raw);
    let parse_byte = |slice: &str| {
        u8::from_str_radix(slice, 16).map_err(|_| {
            pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("invalid hex color '{raw}'"),
                "use #rgb, #rrggbb, or #rrggbbaa hex syntax, e.g. #ff6633",
            )
        })
    };
    let (r, g, b, a) = match trimmed.len() {
        3 => (
            parse_byte(&trimmed[0..1])? * 17,
            parse_byte(&trimmed[1..2])? * 17,
            parse_byte(&trimmed[2..3])? * 17,
            255_u8,
        ),
        6 => (
            parse_byte(&trimmed[0..2])?,
            parse_byte(&trimmed[2..4])?,
            parse_byte(&trimmed[4..6])?,
            255_u8,
        ),
        8 => (
            parse_byte(&trimmed[0..2])?,
            parse_byte(&trimmed[2..4])?,
            parse_byte(&trimmed[4..6])?,
            parse_byte(&trimmed[6..8])?,
        ),
        _ => {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("invalid hex color length in '{raw}'"),
                "use #rgb, #rrggbb, or #rrggbbaa hex syntax, e.g. #ff6633",
            ));
        }
    };
    Ok([
        srgb_to_linear(f32::from(r) / 255.0),
        srgb_to_linear(f32::from(g) / 255.0),
        srgb_to_linear(f32::from(b) / 255.0),
        f32::from(a) / 255.0,
    ])
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG for scatter()
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / 16_777_216.0
    }
}

// ---------------------------------------------------------------------------
// Framing helper (matches Stage::inspect WebGPU [0, 1] projection)
// ---------------------------------------------------------------------------

fn aabb_corners(min: Vec3, max: Vec3) -> [Vec3; 8] {
    [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ]
}

fn solve_frame_distance(
    rel_corners: [(f32, f32, f32); 8],
    lo_init: f32,
    hi_init: f32,
    tan_half_x: f32,
    tan_half_y: f32,
    fill: f32,
) -> f32 {
    let fits = |d: f32| -> bool {
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for (rx, ry, rz) in rel_corners {
            let depth = d + rz;
            if depth <= 1e-5 {
                return false;
            }
            let nx = rx / (depth * tan_half_x);
            let ny = ry / (depth * tan_half_y);
            min_x = min_x.min(nx);
            max_x = max_x.max(nx);
            min_y = min_y.min(ny);
            max_y = max_y.max(ny);
        }
        let span_x = (max_x - min_x) * 0.5;
        let span_y = (max_y - min_y) * 0.5;
        let max_abs = min_x
            .abs()
            .max(max_x.abs())
            .max(min_y.abs())
            .max(max_y.abs());
        span_x <= fill && span_y <= fill && max_abs <= 0.98
    };

    let (mut lo, mut hi) = (lo_init, hi_init);
    while !fits(hi) {
        hi *= 2.0;
    }
    if fits(lo) {
        return lo;
    }
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

fn frame_aabb_eye_target(
    world_min: Vec3,
    world_max: Vec3,
    yaw_deg: f32,
    pitch_deg: f32,
    fill: f32,
    fov_deg: f32,
    aspect: f32,
) -> (Vec3, Vec3) {
    let target = (world_min + world_max) * 0.5;
    let radius = ((world_max - world_min) * 0.5).length().max(1e-3);

    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
    let direction = Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    )
    .normalize();

    let fwd = -direction;
    let up_ref = if fwd.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = fwd.cross(up_ref).normalize();
    let up = right.cross(fwd);

    let tan_half_y = (fov_deg.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let mut rel_corners = [(0.0_f32, 0.0_f32, 0.0_f32); 8];
    let mut lo = radius * 0.25;
    let mut hi = lo;
    for (slot, corner) in rel_corners
        .iter_mut()
        .zip(aabb_corners(world_min, world_max))
    {
        let rel = corner - target;
        let (rx, ry, rz) = (rel.dot(right), rel.dot(up), rel.dot(fwd));
        *slot = (rx, ry, rz);
        let clear = -rz + radius * 0.25;
        let bound_x = rx.abs() / (fill * tan_half_x) - rz;
        let bound_y = ry.abs() / (fill * tan_half_y) - rz;
        lo = lo.max(clear);
        hi = hi.max(clear).max(bound_x).max(bound_y);
    }

    let distance = solve_frame_distance(rel_corners, lo, hi, tan_half_x, tan_half_y, fill);
    (target + direction * distance, target)
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum PipeValue {
    Entities { anchor: String, ids: Vec<String> },
    Camera { fov_deg: f32 },
    Unit,
}

#[derive(Debug, Clone, Copy)]
enum PredValue {
    Bool(bool),
    Number(f64),
}

struct EvalContext {
    report: PipeReport,
    viewport: [u32; 2],
    anon_counter: usize,
    groups: HashMap<String, Vec<String>>,
}

impl EvalContext {
    fn new() -> Self {
        Self {
            report: PipeReport {
                entities_created: Vec::new(),
                assertions_passed: 0,
                lighting: None,
                camera_framed: false,
                warnings: Vec::new(),
                topology: Vec::new(),
            },
            viewport: DEFAULT_VIEWPORT,
            anon_counter: 0,
            groups: HashMap::new(),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn viewport_aspect(&self) -> f32 {
        self.viewport[0] as f32 / self.viewport[1] as f32
    }

    fn next_anon_id(&mut self) -> String {
        let id = format!("_pipe_{}", self.anon_counter);
        self.anon_counter += 1;
        id
    }

    fn resolve_group_ids(
        &self,
        stage: &Stage,
        name: &str,
        span: Span,
    ) -> Result<Vec<String>, StageError> {
        if let Some(ids) = self.groups.get(name) {
            return Ok(ids.clone());
        }
        if stage.has_entity(name) {
            return Ok(vec![name.to_owned()]);
        }
        let existing = stage.entity_ids();
        Err(pipe_err(
            "UNKNOWN_ENTITY",
            span,
            format!("no entity or group named '{name}'"),
            format!("use an existing entity id ({existing:?}) or bind '{name} = ...' first"),
        ))
    }

    fn exec_stmt(&mut self, stage: &mut Stage, stmt: &Stmt) -> Result<(), StageError> {
        match stmt {
            Stmt::Binding { name, stages, span } => {
                if stages.is_empty() {
                    return Err(pipe_err(
                        "PIPE_SYNTAX",
                        *span,
                        format!("empty pipeline for binding '{name}'"),
                        "provide a primitive, load(...), or clone(...) expression",
                    ));
                }
                let mut val = self.eval_head(stage, Some(name), &stages[0])?;
                for step in &stages[1..] {
                    val = self.eval_step(stage, val, step)?;
                }
                if let PipeValue::Entities { ids, .. } = val {
                    self.groups.insert(name.clone(), ids);
                }
                Ok(())
            }
            Stmt::Pipeline { stages, span } => {
                if stages.is_empty() {
                    return Err(pipe_err(
                        "PIPE_SYNTAX",
                        *span,
                        "empty pipeline statement",
                        "write a valid statement such as light(\"studio\") or box(1,1,1)",
                    ));
                }
                let mut val = self.eval_head(stage, None, &stages[0])?;
                for step in &stages[1..] {
                    val = self.eval_step(stage, val, step)?;
                }
                Ok(())
            }
            Stmt::Assert { items } => {
                for item in items {
                    self.eval_assert_item(stage, item)?;
                    self.report.assertions_passed += 1;
                }
                Ok(())
            }
        }
    }

    fn eval_head(
        &mut self,
        stage: &mut Stage,
        binding: Option<&str>,
        head: &PipeStage,
    ) -> Result<PipeValue, StageError> {
        match head {
            PipeStage::Ident(name, span) => {
                let ids = self.resolve_group_ids(stage, name, *span)?;
                if let Some(target_binding) = binding
                    && target_binding != name
                {
                    return self.spawn_clone(stage, target_binding, name, *span);
                }
                Ok(PipeValue::Entities {
                    anchor: ids[0].clone(),
                    ids,
                })
            }
            PipeStage::Call(call) => self.eval_head_call(stage, binding, call),
        }
    }

    fn eval_head_call(
        &mut self,
        stage: &mut Stage,
        binding: Option<&str>,
        call: &Call,
    ) -> Result<PipeValue, StageError> {
        match call.name.as_str() {
            "box" | "sphere" | "cylinder" | "capsule" | "cone" | "torus" | "plane" | "grid"
            | "ring" | "octahedron" | "icosahedron" | "rounded_box" | "torus_knot" | "tube"
            | "lathe" | "extrude" | "terrain" | "text3d" | "text_3d" => {
                let id = binding.map_or_else(|| self.next_anon_id(), ToOwned::to_owned);
                let shape = parse_primitive_shape(call)?;
                stage
                    .spawn(EntitySpec::new(id.as_str(), shape))
                    .map_err(|e| attach_span(e, call.span))?;
                self.report.entities_created.push(id.clone());
                Ok(PipeValue::Entities {
                    anchor: id.clone(),
                    ids: vec![id],
                })
            }
            "decal" => {
                let id = binding.map_or_else(|| self.next_anon_id(), ToOwned::to_owned);
                self.spawn_decal(stage, &id, call)
            }
            "load" => {
                let id = binding.map_or_else(|| self.next_anon_id(), ToOwned::to_owned);
                self.spawn_loaded_asset(stage, &id, call)
            }
            "clone" => {
                let id = binding.map_or_else(|| self.next_anon_id(), ToOwned::to_owned);
                let mut av = ArgView::new(call)?;
                let src = av
                    .str_or_ident_opt(Some(0), &["source", "from", "target", "name"])?
                    .ok_or_else(|| {
                        pipe_err(
                            "INVALID_ARGUMENT",
                            call.span,
                            "clone() requires a source entity id",
                            "pass an entity name such as clone(hero)",
                        )
                    })?;
                av.finish(&["source", "from", "target", "name"])?;
                self.spawn_clone(stage, &id, &src, call.span)
            }
            "light" => {
                require_unbound(
                    binding,
                    call,
                    "call light(\"studio\") as a standalone statement",
                )?;
                self.eval_light(stage, call)?;
                Ok(PipeValue::Unit)
            }
            "dir_light" | "point_light" | "spot_light" | "area_light" | "sky" | "fog" | "bloom"
            | "tonemap" | "ibl" | "ssao" | "ssr" | "oit" | "dof" | "grade" | "fxaa"
            | "shadow_softness" | "shadow_cascades" | "point_shadow" | "clip_plane"
            | "hdr_studio" | "shadow_size" | "post_shader" | "axes" | "grid_lines" => {
                require_unbound(
                    binding,
                    call,
                    "call lighting, environment, post-FX, and debug line verbs as standalone statements",
                )?;
                eval_environment_call(stage, call)?;
                Ok(PipeValue::Unit)
            }
            "settle_physics" => {
                require_unbound(
                    binding,
                    call,
                    "call settle_physics(steps=60) as a standalone statement",
                )?;
                eval_settle_physics(stage, call)?;
                Ok(PipeValue::Unit)
            }
            "camera" => {
                require_unbound(
                    binding,
                    call,
                    "call camera(fov=38) | frame(hero) as a standalone statement",
                )?;
                eval_camera(stage, call)
            }
            "frame" => {
                require_unbound(
                    binding,
                    call,
                    "call frame(hero, fill=0.62, az=32, el=20) as a standalone statement",
                )?;
                self.eval_frame(stage, call, DEFAULT_FOV_DEG)?;
                Ok(PipeValue::Unit)
            }
            "viewport" => {
                self.eval_viewport(call)?;
                Ok(PipeValue::Unit)
            }
            other => Err(pipe_err(
                "UNKNOWN_VERB",
                call.span,
                format!("unknown head verb '{other}()'"),
                "use a primitive (box, rounded_box, sphere, cylinder, capsule, cone, torus, torus_knot, tube, lathe, extrude, terrain, text3d, plane, grid, ring, octahedron, icosahedron), decal, load, clone, light, dir_light, point_light, spot_light, area_light, sky, fog, bloom, tonemap, ibl, ssao, ssr, oit, dof, grade, fxaa, post_shader, shadow_softness, shadow_cascades, point_shadow, clip_plane, hdr_studio, shadow_size, axes, grid_lines, settle_physics, camera, frame, or assert",
            )),
        }
    }

    fn eval_step(
        &mut self,
        stage: &mut Stage,
        input: PipeValue,
        step: &PipeStage,
    ) -> Result<PipeValue, StageError> {
        let PipeStage::Call(call) = step else {
            let PipeStage::Ident(name, span) = step else {
                unreachable!();
            };
            return Err(pipe_err(
                "PIPE_SYNTAX",
                *span,
                format!("pipe stage '{name}' must be a verb call with '()'"),
                format!("call '{name}()' with parentheses"),
            ));
        };

        match input {
            PipeValue::Camera { fov_deg } => {
                if call.name == "frame" {
                    self.eval_frame(stage, call, fov_deg)?;
                    return Ok(PipeValue::Camera { fov_deg });
                }
                Err(pipe_err(
                    "INVALID_PIPE",
                    call.span,
                    format!("cannot pipe camera() into '{}()'", call.name),
                    "chain camera(...) into frame(target, fill=0.62, az=32, el=20)",
                ))
            }
            PipeValue::Unit => Err(pipe_err(
                "INVALID_PIPE",
                call.span,
                format!("cannot pipe statement result into '{}()'", call.name),
                "place light(...) or viewport(...) on its own line",
            )),
            PipeValue::Entities { anchor, ids } => self.eval_entity_verb(stage, anchor, ids, call),
        }
    }

    // -----------------------------------------------------------------------
    // Asset loading and cloning
    // -----------------------------------------------------------------------

    fn spawn_decal(
        &mut self,
        stage: &mut Stage,
        id: &str,
        call: &Call,
    ) -> Result<PipeValue, StageError> {
        let mut av = ArgView::new(call)?;
        let target = av
            .str_or_ident_opt(Some(0), &["target", "on", "entity"])?
            .ok_or_else(|| {
                pipe_err(
                    "INVALID_ARGUMENT",
                    call.span,
                    "decal() requires a target entity id",
                    "call decal(wall, pos=(0, 1, 0.5), normal=(0, 0, 1), size=(0.8, 0.8, 0.2))",
                )
            })?;
        let center = if let Some(arg) = av.take_arg(Some(1), &["pos", "center", "at"]) {
            expr_as_vec3_exact(&arg.value, "decal")?
        } else {
            self.group_center(stage, &target, call.span)?
        };
        let normal = if let Some(arg) = av.take_arg(Some(2), &["normal", "n", "dir"]) {
            expr_as_vec3_exact(&arg.value, "decal")?
        } else {
            [0.0, 0.0, 1.0]
        };
        let size = if let Some(arg) = av.take_arg(Some(3), &["size", "scale"]) {
            expr_as_vec3(&arg.value, "decal")?
        } else {
            [1.0, 1.0, 1.0]
        };
        let up = if let Some(u) = av.vec3_named(&["up"])? {
            u
        } else if Vec3::from_array(normal).normalize_or_zero().y.abs() > 0.99 {
            [0.0, 0.0, -1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let offset = av
            .f32_opt(None, &["offset", "surface_offset", "bias"])?
            .unwrap_or(0.005);
        av.finish(&[
            "target",
            "on",
            "entity",
            "pos",
            "center",
            "at",
            "normal",
            "n",
            "dir",
            "size",
            "scale",
            "up",
            "offset",
            "surface_offset",
            "bias",
        ])?;
        stage
            .project_decal_entity(id, &target, center, normal, up, size, offset)
            .map_err(|e| attach_span(e, call.span))?;
        self.report.entities_created.push(id.to_owned());
        Ok(PipeValue::Entities {
            anchor: id.to_owned(),
            ids: vec![id.to_owned()],
        })
    }

    fn spawn_loaded_asset(
        &mut self,
        stage: &mut Stage,
        id: &str,
        call: &Call,
    ) -> Result<PipeValue, StageError> {
        let mut av = ArgView::new(call)?;
        let path = av
            .str_or_ident_opt(Some(0), &["path", "file", "src"])?
            .ok_or_else(|| {
                pipe_err(
                    "INVALID_ARGUMENT",
                    call.span,
                    "load() requires a 3D asset file path (.glb, .obj, .stl, or .ply)",
                    "pass a quoted path such as load(\"assets/hero.glb\") or load(\"part.obj\")",
                )
            })?;
        let fmt_override = av.str_or_ident_opt(None, &["format", "fmt", "type"])?;
        av.finish(&["path", "file", "src", "format", "fmt", "type"])?;

        #[cfg(target_arch = "wasm32")]
        {
            let _ = (self, stage, id, path, fmt_override);
            Err(pipe_err(
                "UNSUPPORTED_IN_WASM",
                call.span,
                "load() filesystem access is unavailable on wasm32",
                "preload the asset in JS via stage.addGlb(...) or stage.loadAsset(...) before invoking Pipe verbs",
            ))
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let bytes = std::fs::read(&path).map_err(|err| {
                pipe_err(
                    "LOAD_FAILED",
                    call.span,
                    format!("failed to read asset '{path}': {err}"),
                    "check that the file path exists and is readable",
                )
            })?;
            let ext = fmt_override
                .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                .or_else(|| {
                    std::path::Path::new(&path)
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(str::to_ascii_lowercase)
                });
            let format = match ext.as_deref() {
                Some(f @ ("glb" | "obj" | "stl" | "ply")) => f,
                _ if bytes.starts_with(b"glTF") => "glb",
                other => {
                    return Err(pipe_err(
                        "LOAD_FAILED",
                        call.span,
                        format!(
                            "unsupported asset extension '{}' for '{path}'",
                            other.unwrap_or("none")
                        ),
                        "load a .glb, .obj, .stl, or .ply file (or specify format=\"obj\"|\"stl\"|\"ply\"|\"glb\")",
                    ));
                }
            };
            if format == "obj"
                && let Some(mtl_bytes) = read_sibling_mtl(&path, &bytes)
            {
                let scene = crate::assets::load_obj(&bytes, Some(&mtl_bytes)).map_err(|err| {
                    pipe_err(
                        "LOAD_FAILED",
                        call.span,
                        format!("failed to parse OBJ '{path}': {err}"),
                        "verify the OBJ/MTL syntax is valid",
                    )
                })?;
                let (merged, mat_spec) = merge_scene_to_geometry(&scene, call.span)?;
                let mut entity = EntitySpec::new(id, ShapeSpec::cube(1.0));
                if let Some(m) = mat_spec {
                    entity.material = m;
                }
                stage
                    .spawn_mesh(entity, merged)
                    .map_err(|e| attach_span(e, call.span))?;
            } else {
                stage
                    .load_asset_bytes(id, &bytes, format)
                    .map_err(|e| attach_span(e, call.span))?;
            }
            self.report.entities_created.push(id.to_owned());
            Ok(PipeValue::Entities {
                anchor: id.to_owned(),
                ids: vec![id.to_owned()],
            })
        }
    }

    fn spawn_clone(
        &mut self,
        stage: &mut Stage,
        new_id: &str,
        src_id: &str,
        span: Span,
    ) -> Result<PipeValue, StageError> {
        stage
            .clone_entity(src_id, new_id)
            .map_err(|e| attach_span(e, span))?;
        self.report.entities_created.push(new_id.to_owned());
        Ok(PipeValue::Entities {
            anchor: new_id.to_owned(),
            ids: vec![new_id.to_owned()],
        })
    }

    // -----------------------------------------------------------------------
    // Entity pipeline verbs
    // -----------------------------------------------------------------------

    fn eval_entity_verb(
        &mut self,
        stage: &mut Stage,
        anchor: String,
        ids: Vec<String>,
        call: &Call,
    ) -> Result<PipeValue, StageError> {
        match call.name.as_str() {
            "mat" => {
                let mat_spec = parse_material_call(stage, call)?;
                let ops: Vec<StageOp> = ids
                    .iter()
                    .map(|id| StageOp::SetMaterial {
                        id: id.clone(),
                        material: mat_spec.clone(),
                    })
                    .collect();
                stage
                    .apply_ops(&ops)
                    .map_err(|e| attach_span(e, call.span))?;
            }
            "place" | "at" | "move" => eval_place(stage, &anchor, &ids, call)?,
            "rot" => eval_rot(stage, &ids, call)?,
            "scale" => {
                let scale_spec = parse_scale_call(call)?;
                let ops: Vec<StageOp> = ids
                    .iter()
                    .map(|id| StageOp::Scale {
                        id: id.clone(),
                        scale: scale_spec,
                    })
                    .collect();
                stage
                    .apply_ops(&ops)
                    .map_err(|e| attach_span(e, call.span))?;
            }
            "align_y0" => {
                ArgView::new(call)?.finish(&[])?;
                for id in &ids {
                    align_entity_y0(stage, id, call.span)?;
                }
            }
            "place_on" => eval_place_on(stage, &ids, call)?,
            "snap_to" => eval_snap_to(stage, &ids, call)?,
            "look_at" => {
                let target = self.parse_look_at_target(stage, call)?;
                let ops: Vec<StageOp> = ids
                    .iter()
                    .map(|id| StageOp::LookAt {
                        id: id.clone(),
                        target,
                    })
                    .collect();
                stage
                    .apply_ops(&ops)
                    .map_err(|e| attach_span(e, call.span))?;
            }
            "array" => return self.eval_array(stage, &anchor, call),
            "scatter" => return self.eval_scatter(stage, &anchor, call),
            "weld" | "recompute_normals" | "center" | "normalize_scale" | "check_manifold" => {
                self.eval_mesh_op(stage, &ids, call)?;
            }
            "subdivide" | "simplify" | "smooth" | "csg_union" | "csg_subtract"
            | "csg_intersect" => {
                eval_mesh_modifier_verb(stage, &ids, call)?;
            }
            "parent" => eval_parent(stage, &ids, call)?,
            "visible" => eval_visible(stage, &ids, call)?,
            "lod" => eval_lod(stage, &ids, call)?,
            "play" => self.eval_play(&anchor, call)?,
            other => {
                return Err(pipe_err(
                    "UNKNOWN_VERB",
                    call.span,
                    format!("unknown entity verb '{other}()'"),
                    "valid entity verbs: mat, place, rot, scale, align_y0, place_on, snap_to, look_at, parent, visible, lod, array, scatter, subdivide, simplify, smooth, csg_union, csg_subtract, csg_intersect, weld, recompute_normals, center, normalize_scale, check_manifold, play",
                ));
            }
        }
        Ok(PipeValue::Entities { anchor, ids })
    }

    fn eval_mesh_op(
        &mut self,
        stage: &mut Stage,
        ids: &[String],
        call: &Call,
    ) -> Result<(), StageError> {
        match call.name.as_str() {
            "weld" => {
                let mut av = ArgView::new(call)?;
                let eps = av
                    .f32_opt(Some(0), &["eps", "epsilon", "tol"])?
                    .unwrap_or(1e-5);
                av.finish(&["eps", "epsilon", "tol"])?;
                require_positive_f32(eps, call.span, "weld eps")?;
                for id in ids {
                    let mesh = stage
                        .entity_mesh(id)
                        .map_err(|e| attach_span(e, call.span))?;
                    let welded = mesh_ops::weld(&mesh, eps);
                    stage
                        .replace_entity_mesh(id, welded)
                        .map_err(|e| attach_span(e, call.span))?;
                }
            }
            "recompute_normals" => {
                ArgView::new(call)?.finish(&[])?;
                for id in ids {
                    let mesh = stage
                        .entity_mesh(id)
                        .map_err(|e| attach_span(e, call.span))?;
                    let smoothed = mesh_ops::recompute_normals(&mesh);
                    stage
                        .replace_entity_mesh(id, smoothed)
                        .map_err(|e| attach_span(e, call.span))?;
                }
            }
            "center" => {
                ArgView::new(call)?.finish(&[])?;
                for id in ids {
                    let mesh = stage
                        .entity_mesh(id)
                        .map_err(|e| attach_span(e, call.span))?;
                    let centered = mesh_ops::center_mesh(&mesh);
                    stage
                        .replace_entity_mesh(id, centered)
                        .map_err(|e| attach_span(e, call.span))?;
                }
            }
            "normalize_scale" => {
                let mut av = ArgView::new(call)?;
                let size = av
                    .f32_opt(Some(0), &["size", "extent", "target"])?
                    .unwrap_or(1.0);
                av.finish(&["size", "extent", "target"])?;
                require_positive_f32(size, call.span, "normalize_scale size")?;
                for id in ids {
                    let mesh = stage
                        .entity_mesh(id)
                        .map_err(|e| attach_span(e, call.span))?;
                    let scaled = mesh_ops::normalize_scale_mesh(&mesh, size);
                    stage
                        .replace_entity_mesh(id, scaled)
                        .map_err(|e| attach_span(e, call.span))?;
                }
            }
            "check_manifold" => {
                ArgView::new(call)?.finish(&[])?;
                for id in ids {
                    let mesh = stage
                        .entity_mesh(id)
                        .map_err(|e| attach_span(e, call.span))?;
                    let topo = mesh_ops::check_manifold(&mesh);
                    if !topo.watertight {
                        self.report.warnings.push(format!(
                            "entity '{id}' is not watertight (boundary_edges={}, non_manifold_edges={}, degenerate_triangles={})",
                            topo.boundary_edges, topo.non_manifold_edges, topo.degenerate_triangles
                        ));
                    }
                    self.report.topology.push((id.clone(), topo));
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn eval_play(&mut self, anchor: &str, call: &Call) -> Result<(), StageError> {
        let mut av = ArgView::new(call)?;
        let Some(clip_arg) = av.take_arg(Some(0), &["clip", "name"]) else {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "play() requires a clip name or index",
                "pass e.g. play(\"walk\", speed=1.0)",
            ));
        };
        let clip_name = match &clip_arg.value {
            Expr::Str(s, _) | Expr::Ident(s, _) => s.clone(),
            Expr::Number(n, s) => f64_to_u32(*n, *s, "play clip index")?.to_string(),
            _ => {
                return Err(pipe_err(
                    "INVALID_ARGUMENT",
                    clip_arg.span,
                    "play() clip must be a clip name string or integer index",
                    "pass e.g. play(\"idle\", speed=1.0)",
                ));
            }
        };
        let speed = av.f32_opt(Some(1), &["speed"])?.unwrap_or(1.0);
        let _ = av.bool_opt(None, &["loop", "repeat"])?;
        av.finish(&["clip", "name", "speed", "loop", "repeat"])?;
        if !speed.is_finite() {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "play() speed must be finite",
                "pass a finite playback rate such as speed=1.0",
            ));
        }
        self.report.warnings.push(format!(
            "play(clip='{clip_name}', speed={speed}) queued for '{anchor}' (runtime playback requires a rigged GLB player)"
        ));
        Ok(())
    }

    fn eval_array(
        &mut self,
        stage: &mut Stage,
        anchor: &str,
        call: &Call,
    ) -> Result<PipeValue, StageError> {
        let mut av = ArgView::new(call)?;
        let nx = av.u32_opt(Some(0), &["nx"])?.unwrap_or(1);
        let ny = av.u32_opt(Some(1), &["ny"])?.unwrap_or(1);
        let nz = av.u32_opt(Some(2), &["nz"])?.unwrap_or(1);
        let step = parse_array_step(&mut av)?;
        av.finish(&["nx", "ny", "nz", "step", "dx", "dy", "dz"])?;

        let total = usize::try_from(nx)
            .ok()
            .and_then(|a| a.checked_mul(usize::try_from(ny).ok()?))
            .and_then(|ab| ab.checked_mul(usize::try_from(nz).ok()?))
            .unwrap_or(usize::MAX);
        if total == 0 || total > MAX_INSTANCING_COUNT {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                format!("array({nx}, {ny}, {nz}) count must be in 1..={MAX_INSTANCING_COUNT}"),
                "use positive dimensions with total instances <= 10000",
            ));
        }

        let base_at = stage
            .entity(anchor)
            .ok_or_else(|| {
                pipe_err(
                    "UNKNOWN_ENTITY",
                    call.span,
                    format!("unknown array anchor '{anchor}'"),
                    "bind an entity before piping into array(...)",
                )
            })?
            .at;

        let mut all_ids = Vec::with_capacity(total);
        all_ids.push(anchor.to_owned());
        let mut move_ops = Vec::with_capacity(total.saturating_sub(1));
        let mut idx = 0_usize;

        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if idx == 0 {
                        idx += 1;
                        continue;
                    }
                    let id = format!("{anchor}_{idx}");
                    stage
                        .clone_entity(anchor, id.as_str())
                        .map_err(|e| attach_span(e, call.span))?;
                    #[allow(clippy::cast_precision_loss)]
                    let at = [
                        base_at[0] + (ix as f32) * step[0],
                        base_at[1] + (iy as f32) * step[1],
                        base_at[2] + (iz as f32) * step[2],
                    ];
                    move_ops.push(StageOp::Move { id: id.clone(), at });
                    self.report.entities_created.push(id.clone());
                    all_ids.push(id);
                    idx += 1;
                }
            }
        }
        if !move_ops.is_empty() {
            stage
                .apply_ops(&move_ops)
                .map_err(|e| attach_span(e, call.span))?;
        }

        Ok(PipeValue::Entities {
            anchor: anchor.to_owned(),
            ids: all_ids,
        })
    }

    fn eval_scatter(
        &mut self,
        stage: &mut Stage,
        anchor: &str,
        call: &Call,
    ) -> Result<PipeValue, StageError> {
        let mut av = ArgView::new(call)?;
        let count = av.u32_opt(Some(0), &["count", "n"])?.unwrap_or(8);
        let radius = av.f32_opt(Some(1), &["radius", "r"])?.unwrap_or(3.0);
        let seed = av.u64_opt(Some(2), &["seed"])?.unwrap_or(1);
        let yaw_jitter = av
            .bool_opt(None, &["yaw_jitter", "random_yaw"])?
            .unwrap_or(false);
        av.finish(&[
            "count",
            "n",
            "radius",
            "r",
            "seed",
            "yaw_jitter",
            "random_yaw",
        ])?;

        let count_usize = usize::try_from(count).unwrap_or(usize::MAX);
        if count_usize == 0 || count_usize > MAX_INSTANCING_COUNT {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                format!("scatter count must be in 1..={MAX_INSTANCING_COUNT}, got {count}"),
                "pass count between 1 and 10000",
            ));
        }
        require_positive_f32(radius, call.span, "scatter radius")?;

        let (base_at, base_rot) =
            stage
                .entity(anchor)
                .map(|e| (e.at, e.rot_deg))
                .ok_or_else(|| {
                    pipe_err(
                        "UNKNOWN_ENTITY",
                        call.span,
                        format!("unknown scatter anchor '{anchor}'"),
                        "bind an entity before piping into scatter(...)",
                    )
                })?;

        let mut rng = SplitMix64::new(seed);
        let mut all_ids = Vec::with_capacity(count_usize);
        let mut ops = Vec::with_capacity(count_usize * 2);

        for idx in 0..count_usize {
            let r = radius * rng.next_f32().sqrt();
            let (sin_t, cos_t) = (rng.next_f32() * TAU).sin_cos();
            let pos = [base_at[0] + r * cos_t, base_at[1], base_at[2] + r * sin_t];
            let mut rot = base_rot;
            if yaw_jitter {
                rot[1] += rng.next_f32() * 360.0;
            }
            let id = if idx == 0 {
                anchor.to_owned()
            } else {
                let clone_id = format!("{anchor}_{idx}");
                stage
                    .clone_entity(anchor, clone_id.as_str())
                    .map_err(|e| attach_span(e, call.span))?;
                self.report.entities_created.push(clone_id.clone());
                clone_id
            };
            ops.push(StageOp::Move {
                id: id.clone(),
                at: pos,
            });
            if yaw_jitter {
                ops.push(StageOp::RotateDeg {
                    id: id.clone(),
                    rot_deg: rot,
                });
            }
            all_ids.push(id);
        }
        stage
            .apply_ops(&ops)
            .map_err(|e| attach_span(e, call.span))?;

        Ok(PipeValue::Entities {
            anchor: anchor.to_owned(),
            ids: all_ids,
        })
    }

    fn parse_look_at_target(&self, stage: &Stage, call: &Call) -> Result<[f32; 3], StageError> {
        let mut av = ArgView::new(call)?;
        if let Some(target_arg) = av.take_named(&["target"]) {
            let out = match &target_arg.value {
                Expr::Ident(name, s) | Expr::Str(name, s) => self.group_center(stage, name, *s)?,
                Expr::Tuple(_, _) => expr_as_vec3(&target_arg.value, "look_at")?,
                _ => {
                    return Err(pipe_err(
                        "INVALID_ARGUMENT",
                        target_arg.span,
                        "look_at target must be an entity name or (x, y, z) tuple",
                        "call look_at(hero) or look_at(0, 1, 0)",
                    ));
                }
            };
            av.finish(&["target", "x", "y", "z"])?;
            return Ok(out);
        }
        if av.positional.len() == 1 && av.named.is_empty() {
            let arg = av.positional[0];
            av.used_pos = 1;
            match &arg.value {
                Expr::Ident(name, s) | Expr::Str(name, s) => {
                    av.finish(&["target", "x", "y", "z"])?;
                    return self.group_center(stage, name, *s);
                }
                Expr::Tuple(_, _) => {
                    let v = expr_as_vec3(&arg.value, "look_at")?;
                    av.finish(&["target", "x", "y", "z"])?;
                    return Ok(v);
                }
                _ => {}
            }
        }
        let x = av.f32_opt(Some(0), &["x"])?.unwrap_or(0.0);
        let y = av.f32_opt(Some(1), &["y"])?.unwrap_or(0.0);
        let z = av.f32_opt(Some(2), &["z"])?.unwrap_or(0.0);
        av.finish(&["target", "x", "y", "z"])?;
        Ok([x, y, z])
    }

    fn group_bounds(
        &self,
        stage: &Stage,
        name: &str,
        span: Span,
    ) -> Result<(Vec3, Vec3), StageError> {
        let ids = self.resolve_group_ids(stage, name, span)?;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for id in &ids {
            let (b_min, b_max) = stage
                .entity_world_bounds(id)
                .map_err(|e| attach_span(e, span))?;
            lo = lo.min(Vec3::from_array(b_min));
            hi = hi.max(Vec3::from_array(b_max));
        }
        Ok((lo, hi))
    }

    fn group_center(&self, stage: &Stage, name: &str, span: Span) -> Result<[f32; 3], StageError> {
        let (lo, hi) = self.group_bounds(stage, name, span)?;
        Ok(((lo + hi) * 0.5).to_array())
    }

    // -----------------------------------------------------------------------
    // Camera, lighting, and viewport verbs
    // -----------------------------------------------------------------------

    fn eval_light(&mut self, stage: &mut Stage, call: &Call) -> Result<(), StageError> {
        let mut av = ArgView::new(call)?;
        let preset_name = av
            .str_or_ident_opt(Some(0), &["preset", "name"])?
            .ok_or_else(|| {
                pipe_err(
                    "INVALID_ARGUMENT",
                    call.span,
                    "light() requires a lighting preset name",
                    "pass one of \"studio\", \"sunset\", \"moon\", or \"ink\"",
                )
            })?;
        av.finish(&["preset", "name"])?;
        stage
            .set_lighting_by_name(&preset_name)
            .map_err(|e| attach_span(e, call.span))?;
        self.report.lighting = Some(stage.lighting_name().to_owned());
        Ok(())
    }

    fn eval_viewport(&mut self, call: &Call) -> Result<(), StageError> {
        let mut av = ArgView::new(call)?;
        let w = av
            .u32_opt(Some(0), &["w", "width"])?
            .unwrap_or(DEFAULT_VIEWPORT[0]);
        let h = av
            .u32_opt(Some(1), &["h", "height"])?
            .unwrap_or(DEFAULT_VIEWPORT[1]);
        av.finish(&["w", "width", "h", "height"])?;
        if w == 0 || h == 0 {
            return Err(pipe_err(
                "CAMERA_DEGENERATE",
                call.span,
                format!("viewport dimensions must be non-zero, got ({w}, {h})"),
                "pass positive integer dimensions such as viewport(1280, 720)",
            ));
        }
        self.viewport = [w, h];
        Ok(())
    }

    fn eval_frame(
        &mut self,
        stage: &mut Stage,
        call: &Call,
        default_fov: f32,
    ) -> Result<(), StageError> {
        let mut av = ArgView::new(call)?;
        let target = av.str_or_ident_opt(Some(0), &["target", "entity"])?;
        let fill = av
            .f32_opt(Some(1), &["fill"])?
            .unwrap_or(DEFAULT_FRAME_FILL);
        let az = av
            .f32_opt(Some(2), &["az", "azimuth", "yaw", "yaw_deg"])?
            .unwrap_or(DEFAULT_FRAME_AZ);
        let el = av
            .f32_opt(Some(3), &["el", "elevation", "pitch", "pitch_deg"])?
            .unwrap_or(DEFAULT_FRAME_EL);
        let fov = av
            .f32_opt(None, &["fov", "fov_deg"])?
            .unwrap_or(default_fov);
        av.finish(&[
            "target",
            "entity",
            "fill",
            "az",
            "azimuth",
            "yaw",
            "yaw_deg",
            "el",
            "elevation",
            "pitch",
            "pitch_deg",
            "fov",
            "fov_deg",
        ])?;

        validate_frame_args(fill, az, el, fov, call.span)?;

        let aspect = self.viewport_aspect();
        let camera = match target.as_deref() {
            None | Some("all" | "scene") => {
                if stage.spec().entities.is_empty() {
                    CameraSpec::AutoFrame {
                        yaw_deg: az,
                        pitch_deg: el,
                        fill,
                    }
                } else {
                    let (lo, hi) = whole_stage_bounds(stage, call.span)?;
                    let (eye, tgt) = frame_aabb_eye_target(lo, hi, az, el, fill, fov, aspect);
                    CameraSpec::LookAt {
                        eye: eye.to_array(),
                        target: tgt.to_array(),
                        fov_deg: fov,
                    }
                }
            }
            Some(name) => {
                let (lo, hi) = self.group_bounds(stage, name, call.span)?;
                let (eye, tgt) = frame_aabb_eye_target(lo, hi, az, el, fill, fov, aspect);
                CameraSpec::LookAt {
                    eye: eye.to_array(),
                    target: tgt.to_array(),
                    fov_deg: fov,
                }
            }
        };

        stage
            .set_camera(camera)
            .map_err(|e| attach_span(e, call.span))?;
        self.report.camera_framed = true;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Inline assertions
    // -----------------------------------------------------------------------

    fn eval_assert_item(&self, stage: &Stage, item: &AssertItem) -> Result<(), StageError> {
        match item {
            AssertItem::Truthy {
                call,
                negated,
                span,
            } => {
                let (val, detail, hint) = self.eval_predicate(stage, call)?;
                let passed = match val {
                    PredValue::Bool(b) => {
                        if *negated {
                            !b
                        } else {
                            b
                        }
                    }
                    PredValue::Number(n) => {
                        return Err(pipe_err(
                            "PIPE_ASSERT_TYPE",
                            *span,
                            format!(
                                "numeric predicate '{}()' (value {n:.4}) requires a comparison operator",
                                call.name
                            ),
                            format!(
                                "compare with ==, !=, >=, <=, >, or <, e.g. {}(...) >= 0.15",
                                call.name
                            ),
                        ));
                    }
                };
                if !passed {
                    let prefix = if *negated { "!" } else { "" };
                    return Err(pipe_err(
                        "PIPE_ASSERT_FAILED",
                        *span,
                        format!("assertion failed: {prefix}{}(...) ({detail})", call.name),
                        hint,
                    ));
                }
                Ok(())
            }
            AssertItem::Compare { lhs, op, rhs, span } => {
                let (lhs_val, lhs_detail, lhs_hint) = self.eval_predicate(stage, lhs)?;
                let rhs_val = match rhs {
                    AssertRhs::Bool(b) => PredValue::Bool(*b),
                    AssertRhs::Number(n) => PredValue::Number(*n),
                    AssertRhs::Call(c) => self.eval_predicate(stage, c)?.0,
                };
                let passed = compare_pred_values(lhs_val, *op, rhs_val, &lhs.name, *span)?;
                if !passed {
                    return Err(pipe_err(
                        "PIPE_ASSERT_FAILED",
                        *span,
                        format!(
                            "assertion failed: {}(...) {} {rhs_val:?} ({lhs_detail})",
                            lhs.name,
                            op.symbol()
                        ),
                        lhs_hint,
                    ));
                }
                Ok(())
            }
        }
    }

    fn eval_predicate(
        &self,
        stage: &Stage,
        call: &Call,
    ) -> Result<(PredValue, String, String), StageError> {
        match call.name.as_str() {
            "healthy" | "entities" | "exists" => self.eval_stage_predicate(stage, call),
            "in_view" | "clipped" | "behind_camera" | "coverage" | "coverage_pct" | "distance" => {
                self.eval_view_predicate(stage, call)
            }
            "grounded" | "min_y" | "max_y" | "height" | "width" | "depth" => {
                self.eval_bounds_predicate(stage, call)
            }
            "watertight" | "manifold" | "triangles" | "vertices" | "boundary_edges"
            | "non_manifold_edges" | "volume" => self.eval_topology_predicate(stage, call),
            "raycast_hits" => self.eval_raycast_predicate(stage, call),
            other => Err(pipe_err(
                "UNKNOWN_PREDICATE",
                call.span,
                format!("unknown assertion predicate '{other}()'"),
                "valid predicates: in_view, clipped, behind_camera, grounded, watertight, manifold, exists, healthy, coverage, coverage_pct, triangles, vertices, boundary_edges, non_manifold_edges, min_y, max_y, height, width, depth, distance, volume, entities, raycast_hits",
            )),
        }
    }

    fn eval_raycast_predicate(
        &self,
        stage: &Stage,
        call: &Call,
    ) -> Result<(PredValue, String, String), StageError> {
        let mut av = ArgView::new(call)?;
        let origin_arg = av.take_arg(Some(0), &["origin", "from"]).ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "raycast_hits() requires ray origin (x, y, z)",
                "call raycast_hits((0, 1, 5), (0, 0, -1), hero)",
            )
        })?;
        let origin = expr_as_vec3_exact(&origin_arg.value, "raycast_hits")?;
        let dir_arg = av.take_arg(Some(1), &["dir", "direction"]).ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "raycast_hits() requires ray direction (dx, dy, dz)",
                "call raycast_hits((0, 1, 5), (0, 0, -1), hero)",
            )
        })?;
        let dir = expr_as_vec3_exact(&dir_arg.value, "raycast_hits")?;
        let entity = av.str_or_ident_opt(Some(2), &["entity", "target", "id"])?;
        av.finish(&[
            "origin",
            "from",
            "dir",
            "direction",
            "entity",
            "target",
            "id",
        ])?;

        let hit = stage
            .raycast(origin, dir)
            .map_err(|e| attach_span(e, call.span))?;

        if let Some(target_name) = entity {
            let ids = self.resolve_group_ids(stage, &target_name, call.span)?;
            let matched = hit.as_ref().is_some_and(|h| ids.contains(&h.entity));
            let actual = hit.as_ref().map_or_else(
                || "none".to_owned(),
                |h| format!("'{}' at d={:.4}", h.entity, h.distance),
            );
            Ok((
                PredValue::Bool(matched),
                format!("raycast_hits({target_name})={matched} (actual hit: {actual})"),
                format!(
                    "adjust ray origin/dir or placement of '{target_name}' so the ray intersects it first"
                ),
            ))
        } else {
            let matched = hit.is_some();
            let actual = hit.as_ref().map_or_else(
                || "none".to_owned(),
                |h| format!("'{}' at d={:.4}", h.entity, h.distance),
            );
            Ok((
                PredValue::Bool(matched),
                format!("raycast_hits={matched} (actual hit: {actual})"),
                "adjust ray origin/dir or entity placement so the ray intersects an entity"
                    .to_owned(),
            ))
        }
    }

    fn eval_stage_predicate(
        &self,
        stage: &Stage,
        call: &Call,
    ) -> Result<(PredValue, String, String), StageError> {
        let mut av = ArgView::new(call)?;
        match call.name.as_str() {
            "healthy" => {
                av.finish(&[])?;
                let rep = stage
                    .inspect(self.viewport)
                    .map_err(|e| attach_span(e, call.span))?;
                let ok = !rep.has_errors();
                let detail = if ok {
                    "0 errors".to_owned()
                } else {
                    let codes: Vec<&str> = rep.diagnostics.iter().map(|d| d.code).collect();
                    format!("diagnostics={codes:?}")
                };
                Ok((
                    PredValue::Bool(ok),
                    detail,
                    "fix stage framing or spawn at least one visible entity".to_owned(),
                ))
            }
            "entities" => {
                av.finish(&[])?;
                #[allow(clippy::cast_precision_loss)]
                let n = stage.spec().entities.len() as f64;
                Ok((
                    PredValue::Number(n),
                    format!("entity_count={n}"),
                    "spawn or remove entities to match expected entity count".to_owned(),
                ))
            }
            "exists" => {
                let target = required_target(&mut av, call)?;
                av.finish(&["target", "id"])?;
                let present = stage.has_entity(&target) || self.groups.contains_key(&target);
                Ok((
                    PredValue::Bool(present),
                    format!("exists({target})={present}"),
                    format!("bind '{target} = ...' before asserting it exists"),
                ))
            }
            _ => unreachable!(),
        }
    }

    fn eval_view_predicate(
        &self,
        stage: &Stage,
        call: &Call,
    ) -> Result<(PredValue, String, String), StageError> {
        let mut av = ArgView::new(call)?;
        let target = required_target(&mut av, call)?;
        av.finish(&["target", "id"])?;
        let ids = self.resolve_group_ids(stage, &target, call.span)?;
        let rep = stage
            .inspect(self.viewport)
            .map_err(|e| attach_span(e, call.span))?;
        let matched: Vec<_> = ids
            .iter()
            .filter_map(|id| rep.entities.iter().find(|e| e.id == *id))
            .collect();
        if matched.is_empty() {
            return Err(pipe_err(
                "UNKNOWN_ENTITY",
                call.span,
                format!("entity '{target}' missing from inspect report"),
                "ensure the entity exists before asserting camera visibility",
            ));
        }
        match call.name.as_str() {
            "in_view" => {
                let ok = matched.iter().all(|e| e.in_view);
                Ok((
                    PredValue::Bool(ok),
                    format!("in_view({target})={ok}"),
                    format!(
                        "frame '{target}' with camera(fov=38) | frame({target}, fill=0.62) or move it into view"
                    ),
                ))
            }
            "clipped" => {
                let any_clipped = matched.iter().any(|e| e.clipped);
                Ok((
                    PredValue::Bool(any_clipped),
                    format!("clipped({target})={any_clipped}"),
                    format!("pull the camera back or reduce fill in frame({target}, fill=0.62)"),
                ))
            }
            "behind_camera" => {
                let any_behind = matched.iter().any(|e| e.behind_camera);
                Ok((
                    PredValue::Bool(any_behind),
                    format!("behind_camera({target})={any_behind}"),
                    format!(
                        "re-frame '{target}' with frame({target}) so it lies in front of the camera"
                    ),
                ))
            }
            "coverage" => {
                let frac = f64::from(
                    matched
                        .iter()
                        .map(|e| e.coverage_pct)
                        .fold(0.0_f32, f32::max),
                ) / 100.0;
                Ok((
                    PredValue::Number(frac),
                    format!("coverage({target})={frac:.4}"),
                    format!(
                        "adjust fill in frame({target}, fill=...) or scale '{target}' to meet the target viewport fraction"
                    ),
                ))
            }
            "coverage_pct" => {
                let pct = f64::from(
                    matched
                        .iter()
                        .map(|e| e.coverage_pct)
                        .fold(0.0_f32, f32::max),
                );
                Ok((
                    PredValue::Number(pct),
                    format!("coverage_pct({target})={pct:.2}%"),
                    format!(
                        "adjust fill in frame({target}, fill=...) or scale '{target}' to meet the target viewport percentage"
                    ),
                ))
            }
            "distance" => {
                let dist = f64::from(matched[0].distance);
                Ok((
                    PredValue::Number(dist),
                    format!("distance({target})={dist:.4}"),
                    format!("reposition the camera or '{target}' to adjust distance"),
                ))
            }
            _ => unreachable!(),
        }
    }

    fn eval_bounds_predicate(
        &self,
        stage: &Stage,
        call: &Call,
    ) -> Result<(PredValue, String, String), StageError> {
        let mut av = ArgView::new(call)?;
        let target = required_target(&mut av, call)?;
        let tol = av.f32_opt(Some(1), &["tol", "eps"])?.unwrap_or(1e-3);
        av.finish(&["target", "id", "tol", "eps"])?;
        let (lo, hi) = self.group_bounds(stage, &target, call.span)?;
        match call.name.as_str() {
            "grounded" => {
                let ok = lo.y.abs() <= tol;
                Ok((
                    PredValue::Bool(ok),
                    format!("min_y({target})={:.6}, tol={tol}", lo.y),
                    format!("pipe '{target}' through align_y0() so its bottom rests at y=0"),
                ))
            }
            "min_y" => Ok((
                PredValue::Number(f64::from(lo.y)),
                format!("min_y({target})={:.6}", lo.y),
                format!("use align_y0() or place() to adjust '{target}' vertical minimum"),
            )),
            "max_y" => Ok((
                PredValue::Number(f64::from(hi.y)),
                format!("max_y({target})={:.6}", hi.y),
                format!("use scale() or place() to adjust '{target}' top elevation"),
            )),
            "height" => {
                let h = f64::from(hi.y - lo.y);
                Ok((
                    PredValue::Number(h),
                    format!("height({target})={h:.4}"),
                    format!("adjust '{target}' dimensions or scale() to reach desired height"),
                ))
            }
            "width" => {
                let w = f64::from(hi.x - lo.x);
                Ok((
                    PredValue::Number(w),
                    format!("width({target})={w:.4}"),
                    format!("adjust '{target}' dimensions or scale() to reach desired width"),
                ))
            }
            "depth" => {
                let d = f64::from(hi.z - lo.z);
                Ok((
                    PredValue::Number(d),
                    format!("depth({target})={d:.4}"),
                    format!("adjust '{target}' dimensions or scale() to reach desired depth"),
                ))
            }
            _ => unreachable!(),
        }
    }

    fn eval_topology_predicate(
        &self,
        stage: &Stage,
        call: &Call,
    ) -> Result<(PredValue, String, String), StageError> {
        let mut av = ArgView::new(call)?;
        let target = av.str_or_ident_opt(Some(0), &["target", "id"])?;
        av.finish(&["target", "id"])?;
        if call.name == "triangles" && target.is_none() {
            let rep = stage
                .inspect(self.viewport)
                .map_err(|e| attach_span(e, call.span))?;
            #[allow(clippy::cast_precision_loss)]
            let tris = rep.triangles as f64;
            return Ok((
                PredValue::Number(tris),
                format!("scene triangles={tris}"),
                "adjust mesh tessellation or entity count".to_owned(),
            ));
        }
        let target_name = target.ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                format!("{}() requires an entity name", call.name),
                format!("pass an entity name such as {}(ped)", call.name),
            )
        })?;
        let ids = self.resolve_group_ids(stage, &target_name, call.span)?;
        let mut reports = Vec::with_capacity(ids.len());
        for id in &ids {
            let mesh = stage
                .entity_mesh(id)
                .map_err(|e| attach_span(e, call.span))?;
            reports.push(mesh_ops::check_manifold(&mesh));
        }
        Ok(format_topology_predicate(
            &call.name,
            &target_name,
            &reports,
        ))
    }
}

// ---------------------------------------------------------------------------
// Standalone verb & validation helpers
// ---------------------------------------------------------------------------

fn require_unbound(binding: Option<&str>, call: &Call, hint: &str) -> Result<(), StageError> {
    if binding.is_some() {
        return Err(pipe_err(
            "PIPE_SYNTAX",
            call.span,
            format!("{}() cannot be bound to an entity name", call.name),
            hint,
        ));
    }
    Ok(())
}

fn required_target(av: &mut ArgView<'_>, call: &Call) -> Result<String, StageError> {
    av.str_or_ident_opt(Some(0), &["target", "id"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                format!("{}() requires an entity name", call.name),
                format!("pass an entity name such as {}(hero)", call.name),
            )
        })
}

fn require_positive_f32(val: f32, span: Span, label: &str) -> Result<(), StageError> {
    if val.is_finite() && val > 0.0 {
        Ok(())
    } else {
        Err(pipe_err(
            "INVALID_DIMENSION",
            span,
            format!("{label} must be finite and positive, got {val}"),
            format!("pass a positive number for {label}"),
        ))
    }
}

fn parse_box_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let (w, h, d) = if let Some(size) = av.vec3_named(&["size"])? {
        (size[0], size[1], size[2])
    } else if av.positional.len() == 1 && av.named.is_empty() {
        let s = av.f32_opt(Some(0), &["w", "width"])?.unwrap_or(1.0);
        (s, s, s)
    } else {
        let w = av.f32_opt(Some(0), &["w", "width"])?.unwrap_or(1.0);
        let h = av.f32_opt(Some(1), &["h", "height"])?.unwrap_or(1.0);
        let d = av.f32_opt(Some(2), &["d", "depth"])?.unwrap_or(1.0);
        (w, h, d)
    };
    av.finish(&["w", "width", "h", "height", "d", "depth", "size"])?;
    Ok(ShapeSpec::box_xyz(w, h, d))
}

fn parse_plane_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let (width, depth) = if let Some(s) = av.f32_opt(None, &["size"])? {
        (s, s)
    } else if av.positional.len() == 1 && av.named.is_empty() {
        let s = av.f32_opt(Some(0), &["w", "width"])?.unwrap_or(10.0);
        (s, s)
    } else {
        let w = av.f32_opt(Some(0), &["w", "width"])?.unwrap_or(10.0);
        let d = av.f32_opt(Some(1), &["d", "depth"])?.unwrap_or(10.0);
        (w, d)
    };
    av.finish(&["w", "width", "d", "depth", "size"])?;
    Ok(ShapeSpec::plane(width, depth))
}

fn parse_primitive_shape(call: &Call) -> Result<ShapeSpec, StageError> {
    let mut av = ArgView::new(call)?;
    match call.name.as_str() {
        "box" => parse_box_shape(&mut av),
        "rounded_box" => parse_rounded_box_shape(&mut av),
        "plane" => parse_plane_shape(&mut av),
        "cylinder" => parse_cylinder_shape(&mut av),
        "torus" => parse_torus_shape(&mut av),
        "torus_knot" => parse_torus_knot_shape(&mut av),
        "tube" => parse_tube_shape(&mut av, call.span),
        "lathe" => parse_lathe_shape(&mut av, call.span),
        "extrude" => parse_extrude_shape(&mut av, call.span),
        "terrain" => parse_terrain_shape(&mut av),
        "text3d" | "text_3d" => parse_text3d_shape(&mut av, call.span),
        "sphere" => {
            let radius = av.f32_opt(Some(0), &["r", "radius"])?.unwrap_or(0.5);
            let segments = av.u32_opt(Some(1), &["segments", "segs"])?.unwrap_or(32);
            let rings = av.u32_opt(Some(2), &["rings"])?.unwrap_or(16);
            av.finish(&["r", "radius", "segments", "segs", "rings"])?;
            Ok(ShapeSpec::Sphere {
                radius,
                segments,
                rings,
            })
        }
        "capsule" => {
            let radius = av.f32_opt(Some(0), &["r", "radius"])?.unwrap_or(0.35);
            let height = av.f32_opt(Some(1), &["h", "height"])?.unwrap_or(1.6);
            let segments = av.u32_opt(Some(2), &["segments", "segs"])?.unwrap_or(24);
            av.finish(&["r", "radius", "h", "height", "segments", "segs"])?;
            Ok(ShapeSpec::Capsule {
                radius,
                height,
                segments,
            })
        }
        "cone" => {
            let radius = av.f32_opt(Some(0), &["r", "radius"])?.unwrap_or(0.5);
            let height = av.f32_opt(Some(1), &["h", "height"])?.unwrap_or(1.0);
            let segments = av.u32_opt(Some(2), &["segments", "segs"])?.unwrap_or(32);
            av.finish(&["r", "radius", "h", "height", "segments", "segs"])?;
            Ok(ShapeSpec::Cone {
                radius,
                height,
                segments,
            })
        }
        "grid" => {
            let size = av
                .f32_opt(Some(0), &["size", "w", "width"])?
                .unwrap_or(10.0);
            let divisions = av
                .u32_opt(Some(1), &["divs", "divisions", "segments", "n"])?
                .unwrap_or(10);
            av.finish(&["size", "w", "width", "divs", "divisions", "segments", "n"])?;
            Ok(ShapeSpec::grid(size, divisions))
        }
        "ring" => {
            let inner_radius = av
                .f32_opt(Some(0), &["inner", "inner_radius"])?
                .unwrap_or(0.3);
            let outer_radius = av
                .f32_opt(Some(1), &["outer", "outer_radius"])?
                .unwrap_or(0.6);
            let segments = av.u32_opt(Some(2), &["segments", "segs"])?.unwrap_or(32);
            av.finish(&[
                "inner",
                "inner_radius",
                "outer",
                "outer_radius",
                "segments",
                "segs",
            ])?;
            Ok(ShapeSpec::Ring {
                inner_radius,
                outer_radius,
                segments,
            })
        }
        "octahedron" => {
            let radius = av.f32_opt(Some(0), &["r", "radius"])?.unwrap_or(0.5);
            av.finish(&["r", "radius"])?;
            Ok(ShapeSpec::octahedron(radius))
        }
        "icosahedron" => {
            let radius = av.f32_opt(Some(0), &["r", "radius"])?.unwrap_or(0.5);
            av.finish(&["r", "radius"])?;
            Ok(ShapeSpec::icosahedron(radius))
        }
        _ => unreachable!(),
    }
}

fn parse_cylinder_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let has_split_radii = av.named.contains_key("r_top")
        || av.named.contains_key("radius_top")
        || av.named.contains_key("r_bottom")
        || av.named.contains_key("radius_bottom")
        || av.named.contains_key("r_bot");
    let (radius_top, radius_bottom, height, segments) =
        if has_split_radii || av.positional.len() > 2 {
            let rt = av
                .f32_opt(Some(0), &["r_top", "radius_top", "r", "radius"])?
                .unwrap_or(0.5);
            let rb = av
                .f32_opt(Some(1), &["r_bottom", "radius_bottom", "r_bot"])?
                .unwrap_or(rt);
            let h = av.f32_opt(Some(2), &["h", "height"])?.unwrap_or(1.0);
            let segs = av.u32_opt(Some(3), &["segments", "segs"])?.unwrap_or(32);
            (rt, rb, h, segs)
        } else {
            let r = av.f32_opt(Some(0), &["r", "radius"])?.unwrap_or(0.5);
            let h = av.f32_opt(Some(1), &["h", "height"])?.unwrap_or(1.0);
            let segs = av.u32_opt(None, &["segments", "segs"])?.unwrap_or(32);
            (r, r, h, segs)
        };
    av.finish(&[
        "r",
        "radius",
        "r_top",
        "radius_top",
        "r_bottom",
        "radius_bottom",
        "r_bot",
        "h",
        "height",
        "segments",
        "segs",
    ])?;
    Ok(ShapeSpec::Cylinder {
        radius_top,
        radius_bottom,
        height,
        segments,
    })
}

fn parse_rounded_box_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let is_uniform = av.positional.len() == 1
        && !av.named.contains_key("h")
        && !av.named.contains_key("height")
        && !av.named.contains_key("d")
        && !av.named.contains_key("depth")
        && !av.named.contains_key("size");
    let (w, h, d, r_pos, seg_pos) = if let Some(size) = av.vec3_named(&["size"])? {
        (size[0], size[1], size[2], Some(0), Some(1))
    } else if is_uniform {
        let s = av.f32_opt(Some(0), &["w", "width"])?.unwrap_or(1.0);
        (s, s, s, None, None)
    } else {
        let w = av.f32_opt(Some(0), &["w", "width"])?.unwrap_or(1.0);
        let h = av.f32_opt(Some(1), &["h", "height"])?.unwrap_or(1.0);
        let d = av.f32_opt(Some(2), &["d", "depth"])?.unwrap_or(1.0);
        (w, h, d, Some(3), Some(4))
    };
    let radius = av.f32_opt(r_pos, &["r", "radius", "bevel"])?.unwrap_or(0.1);
    let segments = av.u32_opt(seg_pos, &["segments", "segs"])?.unwrap_or(4);
    av.finish(&[
        "w", "width", "h", "height", "d", "depth", "size", "r", "radius", "bevel", "segments",
        "segs",
    ])?;
    Ok(ShapeSpec::RoundedBox {
        size: [w, h, d],
        radius,
        segments,
    })
}

fn parse_torus_knot_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let p = av.u32_opt(Some(0), &["p"])?.unwrap_or(2);
    let q = av.u32_opt(Some(1), &["q"])?.unwrap_or(3);
    let radius = av.f32_opt(Some(2), &["r", "radius"])?.unwrap_or(0.8);
    let tube = av
        .f32_opt(Some(3), &["tube", "tube_radius"])?
        .unwrap_or(0.2);
    let tubular_segments = av
        .u32_opt(Some(4), &["tubular_segments", "segments", "segs"])?
        .unwrap_or(128);
    let radial_segments = av
        .u32_opt(Some(5), &["radial_segments", "radial"])?
        .unwrap_or(16);
    av.finish(&[
        "p",
        "q",
        "r",
        "radius",
        "tube",
        "tube_radius",
        "tubular_segments",
        "segments",
        "segs",
        "radial_segments",
        "radial",
    ])?;
    Ok(ShapeSpec::TorusKnot {
        p,
        q,
        radius,
        tube,
        tubular_segments,
        radial_segments,
    })
}

fn parse_tube_shape(av: &mut ArgView<'_>, span: Span) -> Result<ShapeSpec, StageError> {
    let pts_arg = av
        .take_arg(Some(0), &["pts", "points", "path"])
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                span,
                "tube() requires a list of 3D points [(x, y, z), ...]",
                "call tube([(0, 0, 0), (1, 1, 0), (2, 0, 0)], r=0.1)",
            )
        })?;
    let points = expr_as_vec3_list(&pts_arg.value, "tube")?;
    let radius = av.f32_opt(Some(1), &["r", "radius"])?.unwrap_or(0.1);
    let closed = av.bool_opt(Some(2), &["closed"])?.unwrap_or(false);
    let tubular_segments = av
        .u32_opt(Some(3), &["tubular_segments", "segments", "segs"])?
        .unwrap_or(64);
    let radial_segments = av
        .u32_opt(Some(4), &["radial_segments", "radial"])?
        .unwrap_or(16);
    av.finish(&[
        "pts",
        "points",
        "path",
        "r",
        "radius",
        "closed",
        "tubular_segments",
        "segments",
        "segs",
        "radial_segments",
        "radial",
    ])?;
    Ok(ShapeSpec::Tube {
        points,
        radius,
        tubular_segments,
        radial_segments,
        closed,
    })
}

fn parse_lathe_shape(av: &mut ArgView<'_>, span: Span) -> Result<ShapeSpec, StageError> {
    let pts_arg = av
        .take_arg(Some(0), &["pts", "points", "profile"])
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                span,
                "lathe() requires a list of 2D profile points [(r, y), ...]",
                "call lathe([(0, 0), (0.5, 0), (0.3, 1), (0, 1)], segs=32)",
            )
        })?;
    let points = expr_as_vec2_list(&pts_arg.value, "lathe")?;
    let segments = av.u32_opt(Some(1), &["segs", "segments"])?.unwrap_or(32);
    av.finish(&["pts", "points", "profile", "segs", "segments"])?;
    Ok(ShapeSpec::Lathe { points, segments })
}

fn parse_extrude_shape(av: &mut ArgView<'_>, span: Span) -> Result<ShapeSpec, StageError> {
    let pts_arg = av
        .take_arg(Some(0), &["pts", "points", "polygon"])
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                span,
                "extrude() requires a list of 2D polygon points [(x, y), ...]",
                "call extrude([(0, 0), (1, 0), (1, 1), (0, 1)], depth=0.4, bevel=0.05)",
            )
        })?;
    let points = expr_as_vec2_list(&pts_arg.value, "extrude")?;
    let depth = av.f32_opt(Some(1), &["depth", "d"])?.unwrap_or(0.4);
    let bevel = av
        .f32_opt(Some(2), &["bevel", "bevel_size"])?
        .unwrap_or(0.05);
    let bevel_segments = av
        .u32_opt(Some(3), &["bevel_segments", "bevel_segs"])?
        .unwrap_or(2);
    av.finish(&[
        "pts",
        "points",
        "polygon",
        "depth",
        "d",
        "bevel",
        "bevel_size",
        "bevel_segments",
        "bevel_segs",
    ])?;
    Ok(ShapeSpec::Extrude {
        points,
        depth,
        bevel,
        bevel_segments,
    })
}

fn parse_terrain_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let size = av
        .f32_opt(Some(0), &["size", "w", "width"])?
        .unwrap_or(20.0);
    let divisions = av
        .u32_opt(Some(1), &["divs", "divisions", "segments"])?
        .unwrap_or(64);
    let height = av
        .f32_opt(Some(2), &["height", "height_scale", "h"])?
        .unwrap_or(3.0);
    let seed = av.u64_opt(Some(3), &["seed"])?.unwrap_or(1);
    let octaves = av.u32_opt(Some(4), &["octaves"])?.unwrap_or(5);
    av.finish(&[
        "size",
        "w",
        "width",
        "divs",
        "divisions",
        "segments",
        "height",
        "height_scale",
        "h",
        "seed",
        "octaves",
    ])?;
    Ok(ShapeSpec::Terrain {
        size,
        divisions,
        height,
        seed,
        octaves,
    })
}

fn parse_text3d_shape(av: &mut ArgView<'_>, span: Span) -> Result<ShapeSpec, StageError> {
    let text = av
        .str_or_ident_opt(Some(0), &["text", "str", "label"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                span,
                "text3d() requires a text string",
                "call text3d(\"KOMYO\", height=1, depth=0.2, bevel=0.02)",
            )
        })?;
    let height = av.f32_opt(Some(1), &["height", "h"])?.unwrap_or(1.0);
    let depth = av.f32_opt(Some(2), &["depth", "d"])?.unwrap_or(0.2);
    let bevel = av.f32_opt(Some(3), &["bevel", "b"])?.unwrap_or(0.02);
    av.finish(&[
        "text", "str", "label", "height", "h", "depth", "d", "bevel", "b",
    ])?;
    Ok(ShapeSpec::Text3d {
        text,
        height,
        depth,
        bevel,
    })
}

fn parse_torus_shape(av: &mut ArgView<'_>) -> Result<ShapeSpec, StageError> {
    let major_radius = av
        .f32_opt(Some(0), &["major", "major_radius", "R"])?
        .unwrap_or(0.6);
    let minor_radius = av
        .f32_opt(Some(1), &["minor", "minor_radius", "r"])?
        .unwrap_or(0.2);
    let major_segments = av
        .u32_opt(Some(2), &["major_segments", "seg_major"])?
        .unwrap_or(36);
    let minor_segments = av
        .u32_opt(Some(3), &["minor_segments", "seg_minor"])?
        .unwrap_or(18);
    av.finish(&[
        "major",
        "major_radius",
        "R",
        "minor",
        "minor_radius",
        "r",
        "major_segments",
        "seg_major",
        "minor_segments",
        "seg_minor",
    ])?;
    Ok(ShapeSpec::Torus {
        major_radius,
        minor_radius,
        major_segments,
        minor_segments,
    })
}

fn parse_array_step(av: &mut ArgView<'_>) -> Result<[f32; 3], StageError> {
    if let Some(v) = av.vec3_named(&["step"])? {
        return Ok(v);
    }
    if let Some(&arg) = av.positional.get(3) {
        if matches!(arg.value, Expr::Tuple(_, _)) {
            av.used_pos = av.used_pos.max(4);
            return expr_as_vec3(&arg.value, "array");
        }
        let dx = av.f32_opt(Some(3), &["dx"])?.unwrap_or(1.0);
        let dy = av.f32_opt(Some(4), &["dy"])?.unwrap_or(1.0);
        let dz = av.f32_opt(Some(5), &["dz"])?.unwrap_or(1.0);
        return Ok([dx, dy, dz]);
    }
    let dx = av.f32_opt(None, &["dx"])?.unwrap_or(1.0);
    let dy = av.f32_opt(None, &["dy"])?.unwrap_or(1.0);
    let dz = av.f32_opt(None, &["dz"])?.unwrap_or(1.0);
    Ok([dx, dy, dz])
}

fn eval_place(
    stage: &mut Stage,
    anchor: &str,
    ids: &[String],
    call: &Call,
) -> Result<(), StageError> {
    let target = parse_xyz_call(call, &["pos", "at", "position"])?;
    if ids.len() == 1 {
        return stage
            .apply_ops(&[StageOp::Move {
                id: ids[0].clone(),
                at: target,
            }])
            .map_err(|e| attach_span(e, call.span));
    }
    let base = stage.entity(anchor).map_or([0.0; 3], |e| e.at);
    let delta = [
        target[0] - base[0],
        target[1] - base[1],
        target[2] - base[2],
    ];
    let mut ops = Vec::with_capacity(ids.len());
    for id in ids {
        let cur = stage.entity(id).map_or([0.0; 3], |e| e.at);
        ops.push(StageOp::Move {
            id: id.clone(),
            at: [cur[0] + delta[0], cur[1] + delta[1], cur[2] + delta[2]],
        });
    }
    stage.apply_ops(&ops).map_err(|e| attach_span(e, call.span))
}

fn eval_rot(stage: &mut Stage, ids: &[String], call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let (mut rx, mut ry, mut rz) = if let Some(v) = av.vec3_named(&["deg", "angles"])? {
        (v[0], v[1], v[2])
    } else {
        let rx = av.f32_opt(Some(0), &["rx", "x", "pitch"])?.unwrap_or(0.0);
        let ry = av.f32_opt(Some(1), &["ry", "y", "yaw"])?.unwrap_or(0.0);
        let rz = av.f32_opt(Some(2), &["rz", "z", "roll"])?.unwrap_or(0.0);
        (rx, ry, rz)
    };
    let unit = av.str_or_ident_opt(None, &["unit"])?;
    let rad_flag = av.bool_opt(None, &["radians", "rad"])?.unwrap_or(false);
    av.finish(&[
        "deg", "angles", "rx", "x", "pitch", "ry", "y", "yaw", "rz", "z", "roll", "unit",
        "radians", "rad",
    ])?;
    let is_rad = match unit.as_deref() {
        Some("rad" | "radians") => true,
        Some("deg" | "degrees") | None => rad_flag,
        Some(other) => {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                format!("unknown rot() unit '{other}'"),
                "use unit=\"deg\" (default) or unit=\"rad\"",
            ));
        }
    };
    if is_rad {
        rx = rx.to_degrees();
        ry = ry.to_degrees();
        rz = rz.to_degrees();
    }
    let ops: Vec<StageOp> = ids
        .iter()
        .map(|id| StageOp::RotateDeg {
            id: id.clone(),
            rot_deg: [rx, ry, rz],
        })
        .collect();
    stage.apply_ops(&ops).map_err(|e| attach_span(e, call.span))
}

fn eval_place_on(stage: &mut Stage, ids: &[String], call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let target = av
        .str_or_ident_opt(Some(0), &["target", "on", "to"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "place_on() requires a target entity id",
                "call place_on(\"target\")",
            )
        })?;
    av.finish(&["target", "on", "to"])?;
    for id in ids {
        stage
            .place_on(id, &target)
            .map_err(|e| attach_span(e, call.span))?;
    }
    Ok(())
}

fn eval_mesh_modifier_verb(
    stage: &mut Stage,
    ids: &[String],
    call: &Call,
) -> Result<(), StageError> {
    match call.name.as_str() {
        "subdivide" => {
            let mut av = ArgView::new(call)?;
            let levels = av.u32_opt(Some(0), &["levels", "level", "n"])?.unwrap_or(1);
            av.finish(&["levels", "level", "n"])?;
            for id in ids {
                stage
                    .subdivide(id, levels)
                    .map_err(|e| attach_span(e, call.span))?;
            }
        }
        "simplify" => {
            let mut av = ArgView::new(call)?;
            let ratio = av
                .f32_opt(Some(0), &["ratio", "target", "factor"])?
                .unwrap_or(0.5);
            av.finish(&["ratio", "target", "factor"])?;
            for id in ids {
                stage
                    .simplify(id, ratio)
                    .map_err(|e| attach_span(e, call.span))?;
            }
        }
        "smooth" => {
            let mut av = ArgView::new(call)?;
            let iters = av
                .u32_opt(Some(0), &["iters", "iterations", "steps"])?
                .unwrap_or(3);
            let lambda = av
                .f32_opt(Some(1), &["lambda", "factor", "strength"])?
                .unwrap_or(0.4);
            av.finish(&[
                "iters",
                "iterations",
                "steps",
                "lambda",
                "factor",
                "strength",
            ])?;
            for id in ids {
                stage
                    .smooth(id, iters, lambda)
                    .map_err(|e| attach_span(e, call.span))?;
            }
        }
        "csg_union" | "csg_subtract" | "csg_intersect" => {
            let op = match call.name.as_str() {
                "csg_union" => CsgOp::Union,
                "csg_subtract" => CsgOp::Subtract,
                "csg_intersect" => CsgOp::Intersect,
                _ => unreachable!(),
            };
            let mut av = ArgView::new(call)?;
            let other = av
                .str_or_ident_opt(Some(0), &["other", "target", "b", "with"])?
                .ok_or_else(|| {
                    pipe_err(
                        "INVALID_ARGUMENT",
                        call.span,
                        format!("{}() requires a second entity id", call.name),
                        format!("call {}(\"other\", res=36)", call.name),
                    )
                })?;
            let res = av.u32_opt(Some(1), &["res", "resolution"])?.unwrap_or(36);
            av.finish(&["other", "target", "b", "with", "res", "resolution"])?;
            for id in ids {
                stage
                    .csg(id, op, id, &other, res)
                    .map_err(|e| attach_span(e, call.span))?;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn eval_snap_to(stage: &mut Stage, ids: &[String], call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let target = av
        .str_or_ident_opt(Some(0), &["target", "to"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "snap_to() requires a target entity id",
                "call snap_to(ped, side=\"top\")",
            )
        })?;
    let side = av
        .str_or_ident_opt(Some(1), &["side"])?
        .unwrap_or_else(|| "top".to_owned());
    let gap = av.f32_opt(None, &["gap", "offset"])?.unwrap_or(0.0);
    av.finish(&["target", "to", "side", "gap", "offset"])?;
    if !gap.is_finite() {
        return Err(pipe_err(
            "INVALID_ARGUMENT",
            call.span,
            "snap_to() gap must be finite",
            "pass a finite numeric gap such as gap=0.05",
        ));
    }
    let side_lower = side.trim().to_ascii_lowercase();
    let gap_vec = match side_lower.as_str() {
        "top" => [0.0, gap, 0.0],
        "bottom" => [0.0, -gap, 0.0],
        "right" => [gap, 0.0, 0.0],
        "left" => [-gap, 0.0, 0.0],
        "front" => [0.0, 0.0, gap],
        "back" => [0.0, 0.0, -gap],
        _ => {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                format!("unknown snap_to side '{side}'"),
                "use side=\"top\"|\"bottom\"|\"left\"|\"right\"|\"front\"|\"back\"",
            ));
        }
    };
    for id in ids {
        stage
            .snap_to(id, &target, &side_lower)
            .map_err(|e| attach_span(e, call.span))?;
        if gap.abs() > 0.0
            && let Some(cur) = stage.entity(id).map(|e| e.at)
        {
            stage
                .apply_ops(&[StageOp::Move {
                    id: id.clone(),
                    at: [
                        cur[0] + gap_vec[0],
                        cur[1] + gap_vec[1],
                        cur[2] + gap_vec[2],
                    ],
                }])
                .map_err(|e| attach_span(e, call.span))?;
        }
    }
    Ok(())
}

fn parse_xyz_call(call: &Call, tuple_names: &[&str]) -> Result<[f32; 3], StageError> {
    let mut av = ArgView::new(call)?;
    let out = if let Some(v) = av.vec3_named(tuple_names)? {
        v
    } else if av.positional.len() == 1
        && av.named.is_empty()
        && matches!(av.positional[0].value, Expr::Tuple(_, _))
    {
        av.used_pos = 1;
        expr_as_vec3(&av.positional[0].value, &call.name)?
    } else {
        let x = av.f32_opt(Some(0), &["x"])?.unwrap_or(0.0);
        let y = av.f32_opt(Some(1), &["y"])?.unwrap_or(0.0);
        let z = av.f32_opt(Some(2), &["z"])?.unwrap_or(0.0);
        [x, y, z]
    };
    let mut allowed = Vec::with_capacity(tuple_names.len() + 3);
    allowed.extend_from_slice(tuple_names);
    allowed.extend_from_slice(&["x", "y", "z"]);
    av.finish(&allowed)?;
    Ok(out)
}

fn parse_scale_call(call: &Call) -> Result<ScaleSpec, StageError> {
    let mut av = ArgView::new(call)?;
    let spec = if let Some(v) = av.vec3_named(&["xyz", "scale"])? {
        ScaleSpec::Vec3(v)
    } else if let Some(s) = av.f32_opt(None, &["s", "uniform"])? {
        ScaleSpec::Uniform(s)
    } else if av.positional.len() == 1 && av.named.is_empty() {
        let arg = av.positional[0];
        av.used_pos = 1;
        match &arg.value {
            Expr::Tuple(_, _) => ScaleSpec::Vec3(expr_as_vec3(&arg.value, "scale")?),
            _ => ScaleSpec::Uniform(expr_as_f32(&arg.value, "scale")?),
        }
    } else {
        let sx = av.f32_opt(Some(0), &["sx", "x"])?.unwrap_or(1.0);
        let sy = av.f32_opt(Some(1), &["sy", "y"])?.unwrap_or(1.0);
        let sz = av.f32_opt(Some(2), &["sz", "z"])?.unwrap_or(1.0);
        ScaleSpec::Vec3([sx, sy, sz])
    };
    av.finish(&[
        "xyz", "scale", "s", "uniform", "sx", "x", "sy", "y", "sz", "z",
    ])?;
    Ok(spec)
}

struct MatOverrides<'a> {
    color: Option<&'a Arg>,
    metal: Option<f32>,
    rough: Option<f32>,
    emissive: Option<&'a Arg>,
    emissive_strength: f32,
    alpha: Option<f32>,
    double_sided: Option<bool>,
    unlit: Option<bool>,
    blend: Option<bool>,
    name: Option<String>,
    clearcoat: Option<f32>,
    clearcoat_roughness: Option<f32>,
    sheen: Option<&'a Arg>,
    sheen_roughness: Option<f32>,
    transmission: Option<f32>,
    ior: Option<f32>,
    iridescence: Option<f32>,
    anisotropy: Option<f32>,
    anisotropy_rotation: Option<f32>,
    specular: Option<f32>,
    specular_color: Option<&'a Arg>,
    thickness: Option<f32>,
    attenuation: Option<&'a Arg>,
    attenuation_dist: Option<f32>,
    style: Option<String>,
    style_param: Option<f32>,
    time: Option<f32>,
    tex: Option<String>,
    tex_scale: Option<f32>,
    shader: Option<&'a Arg>,
    params: Option<&'a Arg>,
}

const MAT_ALLOWED_NAMED: &[&str] = &[
    "preset",
    "color",
    "albedo",
    "base_color",
    "metal",
    "metallic",
    "rough",
    "roughness",
    "emissive",
    "strength",
    "emissive_strength",
    "alpha",
    "opacity",
    "double_sided",
    "unlit",
    "blend",
    "name",
    "clearcoat",
    "clearcoat_roughness",
    "clearcoat_rough",
    "sheen",
    "sheen_color",
    "sheen_roughness",
    "sheen_rough",
    "transmission",
    "ior",
    "iridescence",
    "anisotropy",
    "aniso",
    "anisotropy_rotation",
    "aniso_rot",
    "specular",
    "specular_intensity",
    "specular_color",
    "thickness",
    "attenuation",
    "attenuation_color",
    "attenuation_dist",
    "attenuation_distance",
    "style",
    "stylized_mode",
    "stylized",
    "style_param",
    "stylized_param",
    "time",
    "time_phase",
    "tex",
    "texture",
    "tex_scale",
    "texture_scale",
    "uv_scale",
    "shader",
    "custom_shader",
    "params",
    "custom_params",
];

impl MatOverrides<'_> {
    const fn is_empty(&self) -> bool {
        self.color.is_none()
            && self.metal.is_none()
            && self.rough.is_none()
            && self.emissive.is_none()
            && self.alpha.is_none()
            && self.double_sided.is_none()
            && self.unlit.is_none()
            && self.blend.is_none()
            && self.name.is_none()
            && self.clearcoat.is_none()
            && self.clearcoat_roughness.is_none()
            && self.sheen.is_none()
            && self.sheen_roughness.is_none()
            && self.transmission.is_none()
            && self.ior.is_none()
            && self.iridescence.is_none()
            && self.anisotropy.is_none()
            && self.anisotropy_rotation.is_none()
            && self.specular.is_none()
            && self.specular_color.is_none()
            && self.thickness.is_none()
            && self.attenuation.is_none()
            && self.attenuation_dist.is_none()
            && self.style.is_none()
            && self.style_param.is_none()
            && self.time.is_none()
            && self.tex.is_none()
            && self.tex_scale.is_none()
            && self.shader.is_none()
            && self.params.is_none()
    }
}

fn material_to_custom_spec(
    mat: &crate::Material,
    tex: Option<String>,
    tex_scale: Option<f32>,
) -> CustomMaterialSpec {
    CustomMaterialSpec {
        preset: None,
        name: (!mat.name.is_empty()).then(|| mat.name.clone()),
        color: Some(ColorSpec::Rgba(mat.base_color)),
        metallic: Some(mat.metallic),
        roughness: Some(mat.roughness),
        emissive: Some(mat.emissive),
        unlit: Some(mat.unlit),
        blend: Some(mat.blend),
        double_sided: Some(mat.double_sided),
        clearcoat: Some(mat.clearcoat),
        clearcoat_roughness: Some(mat.clearcoat_roughness),
        sheen: Some(SheenSpec::from(mat.sheen_color)),
        sheen_roughness: Some(mat.sheen_roughness),
        transmission: Some(mat.transmission),
        ior: Some(mat.ior),
        iridescence: Some(mat.iridescence),
        anisotropy: Some(mat.anisotropy),
        anisotropy_rotation: Some(mat.anisotropy_rotation),
        specular_intensity: Some(mat.specular_intensity),
        specular_color: Some(ColorSpec::Rgb(mat.specular_color)),
        thickness: Some(mat.thickness),
        attenuation_color: Some(ColorSpec::Rgb(mat.attenuation_color)),
        attenuation_distance: Some(mat.attenuation_distance),
        stylized_mode: Some(stylized_mode_name(mat.stylized_mode).to_owned()),
        stylized_param: Some(mat.stylized_param),
        time_phase: Some(mat.time_phase),
        texture: tex,
        texture_scale: tex_scale,
        custom_shader: mat.custom_shader,
        custom_params: mat
            .custom_params
            .iter()
            .any(|&v| v.abs() > 0.0)
            .then_some(mat.custom_params),
    }
}

fn apply_pbr_next_overrides(
    mat: &mut crate::Material,
    ov: &MatOverrides<'_>,
    span: Span,
) -> Result<(), StageError> {
    if let Some(aniso) = ov.anisotropy {
        require_unit_f32(aniso, span, "anisotropy", "0.0 and 1.0")?;
        mat.anisotropy = aniso;
    }
    if let Some(rot) = ov.anisotropy_rotation {
        if !rot.is_finite() {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat anisotropy_rotation must be finite, got {rot}"),
                "pass a finite angle in radians",
            ));
        }
        mat.anisotropy_rotation = rot;
    }
    if let Some(spec) = ov.specular {
        if !(spec.is_finite() && (0.0..=2.0).contains(&spec)) {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat specular must be in [0.0, 2.0], got {spec}"),
                "set specular between 0.0 and 2.0",
            ));
        }
        mat.specular_intensity = spec;
    }
    if let Some(arg) = ov.specular_color {
        mat.specular_color = expr_as_linear_rgb(&arg.value, "mat")?;
    }
    if let Some(thickness) = ov.thickness {
        if !(thickness.is_finite() && thickness >= 0.0) {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat thickness must be finite and >= 0.0, got {thickness}"),
                "set thickness >= 0.0, e.g. 0.5",
            ));
        }
        mat.thickness = thickness;
    }
    if let Some(arg) = ov.attenuation {
        let rgb = expr_as_linear_rgb(&arg.value, "mat")?;
        if !rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)) {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat attenuation color must be in [0.0, 1.0], got {rgb:?}"),
                "pass a #rrggbb hex color or linear RGB in 0.0..=1.0",
            ));
        }
        mat.attenuation_color = rgb;
    }
    if let Some(dist) = ov.attenuation_dist {
        if !(dist.is_finite() && dist >= 0.0) {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat attenuation_dist must be finite and >= 0.0, got {dist}"),
                "set attenuation_dist >= 0.0 (0.0 disables attenuation)",
            ));
        }
        mat.attenuation_distance = dist;
    }
    apply_stylized_overrides(mat, ov, span)
}

fn apply_stylized_overrides(
    mat: &mut crate::Material,
    ov: &MatOverrides<'_>,
    span: Span,
) -> Result<(), StageError> {
    if let Some(style_name) = &ov.style {
        let Some(mode) = parse_stylized_mode(style_name) else {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("unknown mat style '{style_name}'"),
                "use one of: \"pbr\", \"toon\", \"hologram\", \"water\", \"dissolve\"",
            ));
        };
        mat.stylized_mode = mode;
    }
    if let Some(param) = ov.style_param {
        if !param.is_finite() {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat style_param must be finite, got {param}"),
                "pass a finite float such as 0.5",
            ));
        }
        mat.stylized_param = param;
    }
    if let Some(phase) = ov.time {
        if !phase.is_finite() {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat time must be finite, got {phase}"),
                "pass a finite float time offset such as 0.0",
            ));
        }
        mat.time_phase = phase;
    }
    Ok(())
}

fn apply_physical_overrides(
    mat: &mut crate::Material,
    ov: &MatOverrides<'_>,
    span: Span,
) -> Result<(), StageError> {
    if let Some(cc) = ov.clearcoat {
        require_unit_f32(cc, span, "clearcoat", "0.0 and 1.0")?;
        mat.clearcoat = cc;
    }
    if let Some(ccr) = ov.clearcoat_roughness {
        require_unit_f32(ccr, span, "clearcoat_roughness", "0.04 and 1.0")?;
        mat.clearcoat_roughness = ccr.max(0.04);
    }
    if let Some(arg) = ov.sheen {
        mat.sheen_color = match arg.value {
            Expr::Number(n, s) => {
                let v = f64_to_f32(n);
                require_unit_f32(v, s, "sheen", "0.0 and 1.0 (or use a #rrggbb color)")?;
                [v, v, v]
            }
            _ => expr_as_linear_rgb(&arg.value, "mat")?,
        };
    }
    if let Some(sr) = ov.sheen_roughness {
        require_unit_f32(sr, span, "sheen_roughness", "0.04 and 1.0")?;
        mat.sheen_roughness = sr.max(0.04);
    }
    if let Some(tr) = ov.transmission {
        require_unit_f32(
            tr,
            span,
            "transmission",
            "0.0 (opaque) and 1.0 (transmissive)",
        )?;
        mat.transmission = tr;
    }
    if let Some(ior) = ov.ior {
        if !(ior.is_finite() && (1.0..=2.5).contains(&ior)) {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!("mat ior must be in [1.0, 2.5], got {ior}"),
                "set ior between 1.0 (air) and 2.5 (diamond), e.g. 1.5 for glass",
            ));
        }
        mat.ior = ior;
    }
    if let Some(irid) = ov.iridescence {
        require_unit_f32(irid, span, "iridescence", "0.0 and 1.0")?;
        mat.iridescence = irid;
    }
    apply_pbr_next_overrides(mat, ov, span)
}

fn validate_procedural_tex_override(ov: &MatOverrides<'_>, span: Span) -> Result<(), StageError> {
    if let Some(tex_name) = &ov.tex
        && ProceduralTexture::from_name(tex_name).is_none()
    {
        return Err(pipe_err(
            "INVALID_MATERIAL",
            span,
            format!("unknown procedural texture '{tex_name}'"),
            "use one of: carbon_fiber, wood, brick, marble, brushed_metal, hex_grid, concrete, checker",
        ));
    }
    if let Some(scale) = ov.tex_scale
        && !(scale.is_finite() && scale > 0.0)
    {
        return Err(pipe_err(
            "INVALID_MATERIAL",
            span,
            format!("mat tex_scale must be finite and positive, got {scale}"),
            "set tex_scale > 0.0, e.g. tex_scale=2.0",
        ));
    }
    Ok(())
}

fn apply_custom_shader_overrides(
    stage: &mut Stage,
    mat: &mut crate::Material,
    ov: &MatOverrides<'_>,
) -> Result<(), StageError> {
    if let Some(arg) = ov.shader {
        match &arg.value {
            Expr::Number(n, s) => {
                let slot = f64_to_u32(*n, *s, "mat shader slot")?;
                if slot >= MAX_CUSTOM_SHADERS {
                    return Err(pipe_err(
                        "INVALID_MATERIAL",
                        *s,
                        format!("mat shader slot must be in 0..{MAX_CUSTOM_SHADERS}, got {slot}"),
                        "use an integer shader slot in 0..15 or a preset name (\"plasma\", \"energy_shield\", \"lava\")",
                    ));
                }
                mat.custom_shader = Some(slot);
            }
            Expr::Str(raw, s) | Expr::Ident(raw, s) => {
                let key = raw.trim().to_ascii_lowercase();
                if matches!(key.as_str(), "none" | "off" | "clear") {
                    mat.custom_shader = None;
                } else {
                    let graph = preset_graph(&key).ok_or_else(|| {
                        pipe_err(
                            "INVALID_MATERIAL",
                            *s,
                            format!("unknown mat shader preset '{raw}'"),
                            "use \"plasma\", \"energy_shield\", \"lava\", or an integer slot 0..15",
                        )
                    })?;
                    if graph.kind != KslKind::Material {
                        return Err(pipe_err(
                            "INVALID_MATERIAL",
                            *s,
                            format!(
                                "shader preset '{raw}' is a post-process shader, not a material shader"
                            ),
                            "use post_shader(\"retro_crt\") for post-process shaders, or \"plasma\"|\"energy_shield\"|\"lava\" for mat()",
                        ));
                    }
                    let slot = stage
                        .register_custom_shader_auto(graph)
                        .map_err(|e| attach_span(e, *s))?;
                    mat.custom_shader = Some(slot);
                }
            }
            _ => {
                return Err(pipe_err(
                    "INVALID_MATERIAL",
                    arg.span,
                    "mat shader expects a preset name or integer slot (0..15)",
                    "pass shader=\"plasma\", shader=\"energy_shield\", shader=\"lava\", or shader=0",
                ));
            }
        }
    }
    if let Some(arg) = ov.params {
        let mut params = [0.0_f32; 8];
        match &arg.value {
            Expr::Number(_, _) => {
                params[0] = expr_as_f32(&arg.value, "mat")?;
            }
            Expr::Tuple(items, s) => {
                if items.len() > 8 {
                    return Err(pipe_err(
                        "INVALID_MATERIAL",
                        *s,
                        format!("mat params accepts at most 8 floats, got {}", items.len()),
                        "pass up to 8 floats in params=(p0, p1, ...)",
                    ));
                }
                for (slot, item) in params.iter_mut().zip(items) {
                    *slot = expr_as_f32(item, "mat")?;
                }
            }
            _ => {
                return Err(pipe_err(
                    "INVALID_MATERIAL",
                    arg.span,
                    "mat params expects a number or tuple of up to 8 floats",
                    "pass e.g. params=(1.5, 0.5, 0.0, 1.0)",
                ));
            }
        }
        mat.custom_params = params;
    }
    Ok(())
}

fn apply_material_overrides(
    stage: &mut Stage,
    mut mat: crate::Material,
    ov: &MatOverrides<'_>,
    span: Span,
) -> Result<MaterialSpec, StageError> {
    if let Some(name) = &ov.name {
        mat.name.clone_from(name);
    }
    if let Some(arg) = ov.color {
        let rgba = expr_as_linear_rgba(&arg.value, "mat")?;
        mat.base_color = rgba;
        if rgba[3] < 0.999 && ov.blend.is_none() {
            mat.blend = true;
        }
    }
    if let Some(m) = ov.metal {
        require_unit_f32(m, span, "metal", "0.0 (dielectric) and 1.0 (conductor)")?;
        mat.metallic = m;
    }
    if let Some(r) = ov.rough {
        require_unit_f32(r, span, "rough", "0.0 (mirror) and 1.0 (matte)")?;
        mat.roughness = r;
    }
    if let Some(arg) = ov.emissive {
        if !(ov.emissive_strength.is_finite() && ov.emissive_strength >= 0.0) {
            return Err(pipe_err(
                "INVALID_MATERIAL",
                span,
                format!(
                    "mat emissive strength must be finite and >= 0, got {}",
                    ov.emissive_strength
                ),
                "pass strength >= 0.0",
            ));
        }
        let rgba = expr_as_linear_rgba(&arg.value, "mat")?;
        mat.emissive = [
            rgba[0] * ov.emissive_strength,
            rgba[1] * ov.emissive_strength,
            rgba[2] * ov.emissive_strength,
        ];
    }
    if let Some(a) = ov.alpha {
        require_unit_f32(a, span, "alpha", "0.0 (transparent) and 1.0 (opaque)")?;
        mat.base_color[3] = a;
        if a < 0.999 && ov.blend.is_none() {
            mat.blend = true;
        }
    }
    if let Some(ds) = ov.double_sided {
        mat.double_sided = ds;
    }
    if let Some(u) = ov.unlit {
        mat.unlit = u;
    }
    if let Some(b) = ov.blend {
        mat.blend = b;
    }
    apply_physical_overrides(&mut mat, ov, span)?;
    apply_custom_shader_overrides(stage, &mut mat, ov)?;
    validate_procedural_tex_override(ov, span)?;
    Ok(MaterialSpec::Custom(material_to_custom_spec(
        &mat,
        ov.tex.clone(),
        ov.tex_scale,
    )))
}

fn parse_material_call(stage: &mut Stage, call: &Call) -> Result<MaterialSpec, StageError> {
    let mut av = ArgView::new(call)?;
    let preset_name = av.str_or_ident_opt(Some(0), &["preset"])?;
    let ov = MatOverrides {
        color: av.take_named(&["color", "albedo", "base_color"]),
        metal: av.f32_opt(None, &["metal", "metallic"])?,
        rough: av.f32_opt(None, &["rough", "roughness"])?,
        emissive: av.take_named(&["emissive"]),
        emissive_strength: av
            .f32_opt(None, &["strength", "emissive_strength"])?
            .unwrap_or(1.0),
        alpha: av.f32_opt(None, &["alpha", "opacity"])?,
        double_sided: av.bool_opt(None, &["double_sided"])?,
        unlit: av.bool_opt(None, &["unlit"])?,
        blend: av.bool_opt(None, &["blend"])?,
        name: av.str_or_ident_opt(None, &["name"])?,
        clearcoat: av.f32_opt(None, &["clearcoat"])?,
        clearcoat_roughness: av.f32_opt(None, &["clearcoat_roughness", "clearcoat_rough"])?,
        sheen: av.take_named(&["sheen", "sheen_color"]),
        sheen_roughness: av.f32_opt(None, &["sheen_roughness", "sheen_rough"])?,
        transmission: av.f32_opt(None, &["transmission"])?,
        ior: av.f32_opt(None, &["ior"])?,
        iridescence: av.f32_opt(None, &["iridescence"])?,
        anisotropy: av.f32_opt(None, &["anisotropy", "aniso"])?,
        anisotropy_rotation: av.f32_opt(None, &["anisotropy_rotation", "aniso_rot"])?,
        specular: av.f32_opt(None, &["specular", "specular_intensity"])?,
        specular_color: av.take_named(&["specular_color"]),
        thickness: av.f32_opt(None, &["thickness"])?,
        attenuation: av.take_named(&["attenuation", "attenuation_color"]),
        attenuation_dist: av.f32_opt(None, &["attenuation_dist", "attenuation_distance"])?,
        style: av.str_or_ident_opt(None, &["style", "stylized_mode", "stylized"])?,
        style_param: av.f32_opt(None, &["style_param", "stylized_param"])?,
        time: av.f32_opt(None, &["time", "time_phase"])?,
        tex: av.str_or_ident_opt(None, &["tex", "texture"])?,
        tex_scale: av.f32_opt(None, &["tex_scale", "texture_scale", "uv_scale"])?,
        shader: av.take_named(&["shader", "custom_shader"]),
        params: av.take_named(&["params", "custom_params"]),
    };
    av.finish(MAT_ALLOWED_NAMED)?;

    let base_mat = if let Some(ref p_name) = preset_name {
        let resolved = MaterialPreset::from_name(p_name).ok_or_else(|| {
            pipe_err(
                "INVALID_MATERIAL",
                call.span,
                format!("unknown material preset '{p_name}'"),
                "use one of: brushed_titanium, matte_clay, anodized_dark, gold, chrome, glass, obsidian, ceramic, neon_cyan, neon_amber, car_paint, velvet, crystal, holographic (or matte, metal, clay, unlit, emissive)",
            )
        })?;
        if ov.is_empty() {
            return Ok(MaterialSpec::named(p_name.trim().to_ascii_lowercase()));
        }
        resolved
    } else if ov.tex.is_some() {
        crate::Material {
            metallic: 1.0,
            roughness: 1.0,
            ..crate::Material::default()
        }
    } else {
        crate::Material::default()
    };

    apply_material_overrides(stage, base_mat, &ov, call.span)
}

fn require_unit_f32(val: f32, span: Span, field: &str, range_desc: &str) -> Result<(), StageError> {
    if val.is_finite() && (0.0..=1.0).contains(&val) {
        Ok(())
    } else {
        Err(pipe_err(
            "INVALID_MATERIAL",
            span,
            format!("mat {field} must be in [0.0, 1.0], got {val}"),
            format!("set {field} between {range_desc}"),
        ))
    }
}

fn eval_parent(stage: &mut Stage, ids: &[String], call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let target = av.str_or_ident_opt(Some(0), &["target", "parent", "to"])?;
    av.finish(&["target", "parent", "to"])?;
    let unparent = target.as_deref().is_none_or(|t| {
        let trimmed = t.trim();
        trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("null")
    });
    for id in ids {
        if unparent {
            stage.unparent(id).map_err(|e| attach_span(e, call.span))?;
        } else if let Some(parent_id) = target.as_deref() {
            stage
                .parent(id, parent_id)
                .map_err(|e| attach_span(e, call.span))?;
        }
    }
    Ok(())
}

fn eval_visible(stage: &mut Stage, ids: &[String], call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let vis = av
        .bool_opt(Some(0), &["visible", "on", "show"])?
        .unwrap_or(true);
    av.finish(&["visible", "on", "show"])?;
    for id in ids {
        stage
            .set_visible(id, vis)
            .map_err(|e| attach_span(e, call.span))?;
    }
    Ok(())
}

fn eval_lod(stage: &mut Stage, ids: &[String], call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let dist = av
        .f32_opt(Some(0), &["dist", "distance", "d"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "lod() requires a positive distance threshold",
                "pass lod(dist=10.0, ratio=0.4)",
            )
        })?;
    let ratio = av.f32_opt(Some(1), &["ratio", "r"])?.unwrap_or(0.5);
    av.finish(&["dist", "distance", "d", "ratio", "r"])?;
    for id in ids {
        let mut levels = stage
            .entity(id)
            .map_or_else(Vec::new, |e| e.lod_distances.clone());
        levels.push((dist, ratio));
        stage
            .set_lod(id, levels)
            .map_err(|e| attach_span(e, call.span))?;
    }
    Ok(())
}

fn eval_environment_call(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    match call.name.as_str() {
        "dir_light" => eval_dir_light(stage, call),
        "point_light" => eval_point_light(stage, call),
        "spot_light" => eval_spot_light(stage, call),
        "area_light" => eval_area_light(stage, call),
        "sky" => eval_sky(stage, call),
        "fog" => eval_fog(stage, call),
        "bloom" => eval_bloom(stage, call),
        "tonemap" => eval_tonemap(stage, call),
        "ibl" => eval_ibl(stage, call),
        "ssao" => eval_ssao(stage, call),
        "ssr" => eval_ssr(stage, call),
        "oit" => eval_oit(stage, call),
        "dof" => eval_dof(stage, call),
        "grade" => eval_grade(stage, call),
        "fxaa" => eval_fxaa(stage, call),
        "shadow_softness" => eval_shadow_softness(stage, call),
        "shadow_cascades" => eval_shadow_cascades(stage, call),
        "point_shadow" => eval_point_shadow(stage, call),
        "clip_plane" => eval_clip_plane(stage, call),
        "hdr_studio" => eval_hdr_studio(stage, call),
        "shadow_size" => eval_shadow_size(stage, call),
        "post_shader" => eval_post_shader(stage, call),
        "axes" => eval_axes(stage, call),
        "grid_lines" => eval_grid_lines(stage, call),
        _ => unreachable!(),
    }
}

fn eval_area_light(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let pos = if let Some(arg) = av.take_arg(Some(0), &["pos", "position", "at"]) {
        expr_as_vec3_exact(&arg.value, "area_light")?
    } else {
        [0.0, 3.0, 0.0]
    };
    let dir = if let Some(arg) = av.take_arg(Some(1), &["dir", "direction"]) {
        expr_as_vec3_exact(&arg.value, "area_light")?
    } else {
        [0.0, -1.0, 0.0]
    };
    let width = av.f32_opt(Some(2), &["width", "w"])?.unwrap_or(2.0);
    let height = av.f32_opt(Some(3), &["height", "h"])?.unwrap_or(1.0);
    let color = if let Some(arg) = av.take_arg(Some(4), &["color"]) {
        expr_as_linear_rgb(&arg.value, "area_light")?
    } else {
        [1.0, 1.0, 1.0]
    };
    let intensity = av
        .f32_opt(Some(5), &["intensity", "strength"])?
        .unwrap_or(5.0);
    let right_opt = av.vec3_named(&["right", "area_right"])?;
    let up_opt = av.vec3_named(&["up", "area_up"])?;
    av.finish(&[
        "pos",
        "position",
        "at",
        "dir",
        "direction",
        "width",
        "w",
        "height",
        "h",
        "color",
        "intensity",
        "strength",
        "right",
        "area_right",
        "up",
        "area_up",
    ])?;
    let (right, up) = area_light_basis(dir, right_opt, up_opt);
    stage
        .add_area_light(pos, dir, right, up, width, height, color, intensity)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_shadow_cascades(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let count_u32 = av
        .u32_opt(Some(0), &["count", "cascades", "n"])?
        .unwrap_or(3);
    av.finish(&["count", "cascades", "n"])?;
    let count = u8::try_from(count_u32).map_err(|_| {
        pipe_err(
            "INVALID_ENVIRONMENT",
            call.span,
            format!("shadow_cascades must be 1 or 3, got {count_u32}"),
            "pass shadow_cascades(1) or shadow_cascades(3)",
        )
    })?;
    stage
        .set_shadow_cascades(count)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_point_shadow(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let index = if let Some(arg) = av.take_arg(Some(0), &["index", "light", "idx"]) {
        match &arg.value {
            Expr::Number(n, s) => Some(f64_to_u32(*n, *s, "point_shadow")?),
            Expr::Bool(false, _) => None,
            Expr::Str(raw, _) | Expr::Ident(raw, _)
                if matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "none" | "off" | "null"
                ) =>
            {
                None
            }
            _ => {
                return Err(pipe_err(
                    "INVALID_ARGUMENT",
                    arg.span,
                    "point_shadow() expects a non-negative light index (0..127) or \"none\"",
                    "pass e.g. point_shadow(0) or point_shadow(\"none\")",
                ));
            }
        }
    } else {
        None
    };
    av.finish(&["index", "light", "idx"])?;
    stage
        .set_point_shadow(index)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_ssr(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let intensity = av
        .f32_opt(Some(0), &["intensity", "strength"])?
        .unwrap_or(0.6);
    let max_steps = av.u32_opt(Some(1), &["max_steps", "steps"])?;
    av.finish(&["intensity", "strength", "max_steps", "steps"])?;
    stage
        .set_ssr(intensity, max_steps)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_oit(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let enabled = av.bool_opt(Some(0), &["enabled", "on"])?.unwrap_or(true);
    av.finish(&["enabled", "on"])?;
    stage.set_oit(enabled);
    Ok(())
}

fn eval_post_shader(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let arg = av.take_arg(Some(0), &["preset", "name", "shader", "graph"]);
    av.finish(&["preset", "name", "shader", "graph"])?;
    let Some(arg) = arg else {
        stage
            .set_post_shader(None)
            .map_err(|e| attach_span(e, call.span))?;
        return Ok(());
    };
    let graph = match &arg.value {
        Expr::Bool(false, _) => None,
        Expr::Str(raw, s) | Expr::Ident(raw, s) => {
            let trimmed = raw.trim();
            let lower = trimmed.to_ascii_lowercase();
            if matches!(lower.as_str(), "none" | "off" | "clear" | "null") || trimmed.is_empty() {
                None
            } else if trimmed.starts_with('{') {
                let parsed = KslGraph::from_json(trimmed)
                    .map_err(|err| pipe_err("INVALID_SHADER", *s, err.message, err.hint))?;
                Some(parsed)
            } else {
                let g = preset_graph(&lower).ok_or_else(|| {
                    pipe_err(
                        "INVALID_SHADER",
                        *s,
                        format!("unknown post_shader preset '{raw}'"),
                        "use post_shader(\"retro_crt\"), post_shader(\"none\"), or a KSL post JSON string",
                    )
                })?;
                Some(g)
            }
        }
        _ => {
            return Err(pipe_err(
                "INVALID_ARGUMENT",
                arg.span,
                "post_shader() expects a preset name (\"retro_crt\"), KSL JSON string, or \"none\"",
                "call post_shader(\"retro_crt\") or post_shader(\"none\")",
            ));
        }
    };
    stage
        .set_post_shader(graph)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_clip_plane(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let plane = if let Some(arg) = av.take_named(&["plane"]) {
        expr_as_vec4_exact(&arg.value, "clip_plane")?
    } else if let Some(arg) = av.take_named(&["normal", "n"]) {
        let normal = expr_as_vec3_exact(&arg.value, "clip_plane")?;
        let d = av
            .f32_opt(Some(0), &["d", "w", "offset", "dist"])?
            .unwrap_or(0.0);
        [normal[0], normal[1], normal[2], d]
    } else {
        let nx = av.f32_opt(Some(0), &["nx", "x"])?.ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "clip_plane() requires (nx, ny, nz, d)",
                "pass clip_plane(0, -1, 0, 0)",
            )
        })?;
        let ny = av.f32_opt(Some(1), &["ny", "y"])?.ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "clip_plane() requires ny component",
                "pass clip_plane(0, -1, 0, 0)",
            )
        })?;
        let nz = av.f32_opt(Some(2), &["nz", "z"])?.ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "clip_plane() requires nz component",
                "pass clip_plane(0, -1, 0, 0)",
            )
        })?;
        let d = av
            .f32_opt(Some(3), &["d", "w", "offset", "dist"])?
            .unwrap_or(0.0);
        [nx, ny, nz, d]
    };
    av.finish(&[
        "plane", "normal", "n", "nx", "x", "ny", "y", "nz", "z", "d", "w", "offset", "dist",
    ])?;
    let n_len_sq = plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2];
    if !(n_len_sq.is_finite() && n_len_sq > 1e-12 && plane[3].is_finite()) {
        return Err(pipe_err(
            "INVALID_ARGUMENT",
            call.span,
            format!("clip_plane normal must be finite and non-zero, got {plane:?}"),
            "pass a non-zero normal such as clip_plane(0, -1, 0, 0)",
        ));
    }
    stage
        .add_clip_plane(plane)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_hdr_studio(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let intensity = av
        .f32_opt(Some(0), &["intensity", "strength"])?
        .unwrap_or(1.0);
    let rot = av.f32_opt(Some(1), &["rot", "rotation"])?.unwrap_or(0.0);
    av.finish(&["intensity", "strength", "rot", "rotation"])?;
    stage
        .set_studio_hdr(intensity, rot)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_shadow_size(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let size = av
        .u32_opt(Some(0), &["size", "res", "resolution"])?
        .unwrap_or(1024);
    av.finish(&["size", "res", "resolution"])?;
    stage
        .set_shadow_map_size(size)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_axes(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let size = av.f32_opt(Some(0), &["size", "s", "scale"])?.unwrap_or(1.0);
    av.finish(&["size", "s", "scale"])?;
    require_positive_f32(size, call.span, "axes size")?;
    stage.add_axes(size);
    Ok(())
}

fn eval_grid_lines(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let size = av.f32_opt(Some(0), &["size", "s"])?.unwrap_or(10.0);
    let divs = av.u32_opt(Some(1), &["divs", "divisions"])?.unwrap_or(10);
    av.finish(&["size", "s", "divs", "divisions"])?;
    require_positive_f32(size, call.span, "grid_lines size")?;
    if !(1..=256).contains(&divs) {
        return Err(pipe_err(
            "INVALID_ARGUMENT",
            call.span,
            format!("grid_lines divs must be in 1..=256, got {divs}"),
            "pass divs between 1 and 256, e.g. grid_lines(size=10, divs=10)",
        ));
    }
    stage.add_grid_lines(size, divs);
    Ok(())
}

fn eval_ssao(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let intensity = av
        .f32_opt(Some(0), &["intensity", "strength"])?
        .unwrap_or(0.7);
    let radius = av.f32_opt(Some(1), &["radius", "r"])?.unwrap_or(0.5);
    av.finish(&["intensity", "strength", "radius", "r"])?;
    stage
        .set_ssao(intensity, radius)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_dof(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let focus = av
        .f32_opt(Some(0), &["focus", "focus_dist", "distance"])?
        .unwrap_or(5.0);
    let aperture = av.f32_opt(Some(1), &["aperture"])?.unwrap_or(0.25);
    let max_blur = av.f32_opt(Some(2), &["max_blur", "blur"])?.unwrap_or(4.0);
    av.finish(&[
        "focus",
        "focus_dist",
        "distance",
        "aperture",
        "max_blur",
        "blur",
    ])?;
    stage
        .set_dof(focus, aperture, max_blur)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_grade(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let (cur_sat, cur_con, cur_temp) = {
        let env = stage.environment();
        (env.saturation, env.contrast, env.temperature)
    };
    let saturation = av
        .f32_opt(Some(0), &["saturation", "sat"])?
        .unwrap_or(cur_sat);
    let contrast = av.f32_opt(Some(1), &["contrast"])?.unwrap_or(cur_con);
    let temperature = av
        .f32_opt(Some(2), &["temperature", "temp"])?
        .unwrap_or(cur_temp);
    av.finish(&["saturation", "sat", "contrast", "temperature", "temp"])?;
    stage
        .set_color_grade(saturation, contrast, temperature)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_fxaa(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let enabled = av.bool_opt(Some(0), &["enabled", "on"])?.unwrap_or(true);
    av.finish(&["enabled", "on"])?;
    stage.set_fxaa(enabled);
    Ok(())
}

fn eval_shadow_softness(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let softness = av
        .f32_opt(Some(0), &["softness", "radius", "blur"])?
        .unwrap_or(1.5);
    av.finish(&["softness", "radius", "blur"])?;
    stage
        .set_shadow_softness(softness)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_settle_physics(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let steps_u32 = av
        .u32_opt(Some(0), &["steps", "iters", "iterations"])?
        .unwrap_or(60);
    let dt = av.f32_opt(Some(1), &["dt", "step"])?.unwrap_or(1.0 / 60.0);
    av.finish(&["steps", "iters", "iterations", "dt", "step"])?;
    let steps = usize::try_from(steps_u32).map_err(|_| {
        pipe_err(
            "INVALID_ARGUMENT",
            call.span,
            format!("settle_physics steps out of range: {steps_u32}"),
            "pass a reasonable step count such as steps=60",
        )
    })?;
    stage
        .settle_physics(steps, dt)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_dir_light(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let dir = if let Some(arg) = av.take_arg(Some(0), &["dir", "direction"]) {
        expr_as_vec3_exact(&arg.value, "dir_light")?
    } else {
        [0.0, -1.0, 0.0]
    };
    let color = if let Some(arg) = av.take_arg(Some(1), &["color"]) {
        expr_as_linear_rgb(&arg.value, "dir_light")?
    } else {
        [1.0, 1.0, 1.0]
    };
    let intensity = av
        .f32_opt(Some(2), &["intensity", "strength"])?
        .unwrap_or(1.0);
    av.finish(&["dir", "direction", "color", "intensity", "strength"])?;
    stage
        .add_light(SceneLight::directional(dir, color, intensity))
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_point_light(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let (pos, next_pos) = if let Some(v) = av.vec3_named(&["pos", "position", "at"])? {
        (v, 0)
    } else if av
        .positional
        .first()
        .is_some_and(|a| matches!(a.value, Expr::Tuple(_, _)))
    {
        av.used_pos = av.used_pos.max(1);
        (
            expr_as_vec3_exact(&av.positional[0].value, "point_light")?,
            1,
        )
    } else {
        let x = av.f32_opt(Some(0), &["x"])?.unwrap_or(0.0);
        let y = av.f32_opt(Some(1), &["y"])?.unwrap_or(0.0);
        let z = av.f32_opt(Some(2), &["z"])?.unwrap_or(0.0);
        ([x, y, z], 3)
    };
    let color = if let Some(arg) = av.take_arg(Some(next_pos), &["color"]) {
        expr_as_linear_rgb(&arg.value, "point_light")?
    } else {
        [1.0, 1.0, 1.0]
    };
    let intensity = av
        .f32_opt(Some(next_pos + 1), &["intensity", "strength"])?
        .unwrap_or(1.0);
    let range = av.f32_opt(Some(next_pos + 2), &["range"])?.unwrap_or(10.0);
    av.finish(&[
        "pos",
        "position",
        "at",
        "x",
        "y",
        "z",
        "color",
        "intensity",
        "strength",
        "range",
    ])?;
    stage
        .add_light(SceneLight::point(pos, color, intensity, range))
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_spot_light(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let pos = if let Some(arg) = av.take_arg(Some(0), &["pos", "position", "at"]) {
        expr_as_vec3_exact(&arg.value, "spot_light")?
    } else {
        [0.0, 5.0, 0.0]
    };
    let dir = if let Some(arg) = av.take_arg(Some(1), &["dir", "direction"]) {
        expr_as_vec3_exact(&arg.value, "spot_light")?
    } else {
        [0.0, -1.0, 0.0]
    };
    let color = if let Some(arg) = av.take_arg(Some(2), &["color"]) {
        expr_as_linear_rgb(&arg.value, "spot_light")?
    } else {
        [1.0, 1.0, 1.0]
    };
    let intensity = av
        .f32_opt(Some(3), &["intensity", "strength"])?
        .unwrap_or(1.0);
    let range = av.f32_opt(Some(4), &["range"])?.unwrap_or(15.0);
    let inner = av
        .f32_opt(Some(5), &["inner", "inner_cone"])?
        .unwrap_or(0.35);
    let outer = av
        .f32_opt(Some(6), &["outer", "outer_cone"])?
        .unwrap_or(0.55);
    av.finish(&[
        "pos",
        "position",
        "at",
        "dir",
        "direction",
        "color",
        "intensity",
        "strength",
        "range",
        "inner",
        "inner_cone",
        "outer",
        "outer_cone",
    ])?;
    stage
        .add_light(SceneLight::spot(
            pos, dir, color, intensity, range, inner, outer,
        ))
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_sky(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let mode_raw = av
        .str_or_ident_opt(Some(0), &["mode", "preset"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "sky() requires a sky mode",
                "use \"atmospheric\", \"sunset\", \"night\", \"solid\", or \"studio\"",
            )
        })?;
    let mode = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "atmospheric" => SkyMode::Atmospheric,
        "sunset" => SkyMode::Sunset,
        "night" | "night_stars" => SkyMode::NightStars,
        "solid" => SkyMode::Solid,
        "studio" | "backdrop" => SkyMode::Backdrop,
        _ => {
            return Err(pipe_err(
                "INVALID_ENVIRONMENT",
                call.span,
                format!("unknown sky mode '{mode_raw}'"),
                "use one of: \"atmospheric\", \"sunset\", \"night\", \"solid\", \"studio\"",
            ));
        }
    };
    let color = if let Some(arg) = av.take_arg(Some(1), &["color"]) {
        Some(expr_as_linear_rgb(&arg.value, "sky")?)
    } else {
        None
    };
    let sun = av.vec3_named(&["sun", "sun_dir", "sun_direction"])?;
    av.finish(&["mode", "preset", "color", "sun", "sun_dir", "sun_direction"])?;
    let mut env = stage.environment().clone();
    env.sky_mode = mode;
    if let Some(c) = color {
        env.sky_color = c;
    }
    if let Some(s) = sun {
        env.sun_direction = s;
    }
    stage
        .set_environment(env)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_fog(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let mode_raw = av.str_or_ident_opt(Some(0), &["mode"])?.ok_or_else(|| {
        pipe_err(
            "INVALID_ARGUMENT",
            call.span,
            "fog() requires a fog mode",
            "use \"linear\", \"exp2\", or \"none\"",
        )
    })?;
    let mode = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "linear" => FogMode::Linear,
        "exp2" => FogMode::Exp2,
        "none" => FogMode::None,
        _ => {
            return Err(pipe_err(
                "INVALID_ENVIRONMENT",
                call.span,
                format!("unknown fog mode '{mode_raw}'"),
                "use one of: \"linear\", \"exp2\", \"none\"",
            ));
        }
    };
    let color = if let Some(arg) = av.take_named(&["color"]) {
        Some(expr_as_linear_rgb(&arg.value, "fog")?)
    } else {
        None
    };
    let near = av.f32_opt(None, &["near", "fog_near"])?;
    let far = av.f32_opt(None, &["far", "fog_far"])?;
    let density = av.f32_opt(None, &["density", "fog_density"])?;
    let height_falloff = av.f32_opt(None, &["height_falloff", "fog_height_falloff", "falloff"])?;
    av.finish(&[
        "mode",
        "color",
        "near",
        "fog_near",
        "far",
        "fog_far",
        "density",
        "fog_density",
        "height_falloff",
        "fog_height_falloff",
        "falloff",
    ])?;
    stage
        .set_fog(mode, color, near, far, density, height_falloff)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_bloom(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let intensity = av
        .f32_opt(Some(0), &["intensity", "strength"])?
        .unwrap_or(0.6);
    let threshold = av.f32_opt(Some(1), &["threshold"])?.unwrap_or(1.0);
    let radius = av.f32_opt(Some(2), &["radius"])?.unwrap_or(1.0);
    let mips = av.u32_opt(None, &["mips", "mip_levels", "levels"])?;
    av.finish(&[
        "intensity",
        "strength",
        "threshold",
        "radius",
        "mips",
        "mip_levels",
        "levels",
    ])?;
    stage
        .set_bloom(intensity, threshold, radius)
        .map_err(|e| attach_span(e, call.span))?;
    if let Some(m) = mips {
        let m_u8 = u8::try_from(m).map_err(|_| {
            pipe_err(
                "INVALID_ENVIRONMENT",
                call.span,
                format!("bloom mips must be in 1..=5, got {m}"),
                "pass mips between 1 and 5",
            )
        })?;
        stage
            .set_bloom_mip_levels(m_u8)
            .map_err(|e| attach_span(e, call.span))?;
    }
    Ok(())
}

fn eval_tonemap(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let mode_raw = av.str_or_ident_opt(Some(0), &["mode", "curve"])?;
    let mode = match mode_raw.as_deref() {
        None => stage.environment().tonemap,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "agx" | "ag_x" => TonemapMode::AgX,
            "aces" => TonemapMode::Aces,
            "neutral" | "pbr_neutral" => TonemapMode::Neutral,
            "reinhard" => TonemapMode::Reinhard,
            "none" | "linear" | "passthrough" => TonemapMode::None,
            _ => {
                return Err(pipe_err(
                    "INVALID_ENVIRONMENT",
                    call.span,
                    format!("unknown tonemap mode '{raw}'"),
                    "use one of: \"agx\", \"aces\", \"neutral\", \"reinhard\"",
                ));
            }
        },
    };
    let exposure = av.f32_opt(Some(1), &["exposure"])?.unwrap_or(1.0);
    let vignette = av.f32_opt(Some(2), &["vignette"])?.unwrap_or(0.0);
    let chromatic = av
        .f32_opt(Some(3), &["chromatic", "chromatic_aberration"])?
        .unwrap_or(0.0);
    av.finish(&[
        "mode",
        "curve",
        "exposure",
        "vignette",
        "chromatic",
        "chromatic_aberration",
    ])?;
    stage
        .set_tonemap(mode, exposure, vignette, chromatic)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_ibl(stage: &mut Stage, call: &Call) -> Result<(), StageError> {
    let mut av = ArgView::new(call)?;
    let preset_raw = av
        .str_or_ident_opt(Some(0), &["preset", "mode"])?
        .ok_or_else(|| {
            pipe_err(
                "INVALID_ARGUMENT",
                call.span,
                "ibl() requires a preset name",
                "use \"studio\", \"sky\", \"sunset\", or \"night\"",
            )
        })?;
    let preset = match preset_raw.trim().to_ascii_lowercase().as_str() {
        "studio" => IBL_STUDIO,
        "sky" => IBL_SKY,
        "sunset" => IBL_SUNSET,
        "night" => IBL_NIGHT,
        _ => {
            return Err(pipe_err(
                "INVALID_ENVIRONMENT",
                call.span,
                format!("unknown IBL preset '{preset_raw}'"),
                "use one of: \"studio\", \"sky\", \"sunset\", \"night\"",
            ));
        }
    };
    let intensity = av
        .f32_opt(Some(1), &["intensity", "strength"])?
        .unwrap_or(1.0);
    av.finish(&["preset", "mode", "intensity", "strength"])?;
    stage
        .set_ibl(preset, intensity)
        .map_err(|e| attach_span(e, call.span))?;
    Ok(())
}

fn eval_camera(stage: &mut Stage, call: &Call) -> Result<PipeValue, StageError> {
    let mut av = ArgView::new(call)?;
    let fov = av
        .f32_opt(Some(0), &["fov", "fov_deg"])?
        .unwrap_or(DEFAULT_FOV_DEG);
    let near = av.f32_opt(None, &["near"])?;
    let far = av.f32_opt(None, &["far"])?;
    let eye = av.vec3_named(&["eye", "pos"])?;
    let target = av.vec3_named(&["target", "look_at"])?;
    let yaw = av.f32_opt(None, &["az", "yaw", "yaw_deg"])?;
    let pitch = av.f32_opt(None, &["el", "pitch", "pitch_deg"])?;
    let fill = av.f32_opt(None, &["fill"])?;
    let distance = av.f32_opt(None, &["distance", "dist"])?;
    av.finish(&[
        "fov",
        "fov_deg",
        "near",
        "far",
        "eye",
        "pos",
        "target",
        "look_at",
        "az",
        "yaw",
        "yaw_deg",
        "el",
        "pitch",
        "pitch_deg",
        "fill",
        "distance",
        "dist",
    ])?;

    validate_camera_planes(fov, near, far, call.span)?;

    if let Some(eye_pos) = eye {
        stage
            .set_camera(CameraSpec::LookAt {
                eye: eye_pos,
                target: target.unwrap_or([0.0, 0.0, 0.0]),
                fov_deg: fov,
            })
            .map_err(|e| attach_span(e, call.span))?;
    } else if let Some(dist) = distance {
        stage
            .set_camera(CameraSpec::Orbit {
                yaw_deg: yaw.unwrap_or(18.0),
                pitch_deg: pitch.unwrap_or(11.0),
                distance: dist,
            })
            .map_err(|e| attach_span(e, call.span))?;
    } else if yaw.is_some() || pitch.is_some() || fill.is_some() {
        stage
            .set_camera(CameraSpec::AutoFrame {
                yaw_deg: yaw.unwrap_or(DEFAULT_FRAME_AZ),
                pitch_deg: pitch.unwrap_or(DEFAULT_FRAME_EL),
                fill: fill.unwrap_or(DEFAULT_FRAME_FILL),
            })
            .map_err(|e| attach_span(e, call.span))?;
    } else if let CameraSpec::LookAt { eye, target, .. } = stage.camera_state() {
        stage
            .set_camera(CameraSpec::LookAt {
                eye,
                target,
                fov_deg: fov,
            })
            .map_err(|e| attach_span(e, call.span))?;
    }

    Ok(PipeValue::Camera { fov_deg: fov })
}

fn validate_camera_planes(
    fov: f32,
    near: Option<f32>,
    far: Option<f32>,
    span: Span,
) -> Result<(), StageError> {
    if !(fov.is_finite() && fov > 1.0 && fov < 179.0) {
        return Err(pipe_err(
            "CAMERA_DEGENERATE",
            span,
            format!("camera fov must be in (1.0, 179.0), got {fov}"),
            "use a standard vertical FOV such as fov=38 or fov=45",
        ));
    }
    if let Some(n) = near
        && !(n.is_finite() && n > 0.0)
    {
        return Err(pipe_err(
            "CAMERA_DEGENERATE",
            span,
            format!("camera near plane must be finite and > 0, got {n}"),
            "pass a positive near plane such as near=0.05",
        ));
    }
    if let Some(f) = far {
        let min_far = near.unwrap_or(0.0);
        if !(f.is_finite() && f > min_far) {
            return Err(pipe_err(
                "CAMERA_DEGENERATE",
                span,
                format!("camera far plane ({f}) must be finite and > near ({min_far})"),
                "pass a far plane greater than near, e.g. far=500",
            ));
        }
    }
    Ok(())
}

fn validate_frame_args(
    fill: f32,
    az: f32,
    el: f32,
    fov: f32,
    span: Span,
) -> Result<(), StageError> {
    if !(fill.is_finite() && (0.05..=0.98).contains(&fill)) {
        return Err(pipe_err(
            "CAMERA_DEGENERATE",
            span,
            format!("frame fill must be in [0.05, 0.98], got {fill}"),
            "use a framing fill such as fill=0.62",
        ));
    }
    if !(az.is_finite() && el.is_finite() && (-89.5..=89.5).contains(&el)) {
        return Err(pipe_err(
            "CAMERA_DEGENERATE",
            span,
            format!("frame angles must be finite with el in [-89.5, 89.5], got az={az}, el={el}"),
            "keep az finite and el between -89 and 89 degrees",
        ));
    }
    if !(fov.is_finite() && fov > 1.0 && fov < 179.0) {
        return Err(pipe_err(
            "CAMERA_DEGENERATE",
            span,
            format!("frame fov must be in (1.0, 179.0), got {fov}"),
            "pass fov between 1 and 179 degrees, e.g. fov=38",
        ));
    }
    Ok(())
}

fn whole_stage_bounds(stage: &Stage, span: Span) -> Result<(Vec3, Vec3), StageError> {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for e in &stage.spec().entities {
        let (b_min, b_max) = stage
            .entity_world_bounds(&e.id)
            .map_err(|err| attach_span(err, span))?;
        lo = lo.min(Vec3::from_array(b_min));
        hi = hi.max(Vec3::from_array(b_max));
    }
    Ok((lo, hi))
}

fn compare_pred_values(
    lhs: PredValue,
    op: CompOp,
    rhs: PredValue,
    lhs_name: &str,
    span: Span,
) -> Result<bool, StageError> {
    match (lhs, rhs) {
        (PredValue::Bool(a), PredValue::Bool(b)) => match op {
            CompOp::Eq => Ok(a == b),
            CompOp::Ne => Ok(a != b),
            _ => Err(pipe_err(
                "PIPE_ASSERT_TYPE",
                span,
                format!("operator '{}' cannot compare booleans", op.symbol()),
                "use '==' or '!=' for boolean predicates",
            )),
        },
        (PredValue::Number(a), PredValue::Number(b)) => Ok(match op {
            CompOp::Eq => (a - b).abs() <= 1e-6,
            CompOp::Ne => (a - b).abs() > 1e-6,
            CompOp::Ge => a >= b - 1e-6,
            CompOp::Le => a <= b + 1e-6,
            CompOp::Gt => a > b,
            CompOp::Lt => a < b,
        }),
        _ => Err(pipe_err(
            "PIPE_ASSERT_TYPE",
            span,
            format!("type mismatch in '{lhs_name}()' {} ...", op.symbol()),
            "compare boolean predicates with true/false and numeric metrics with numbers",
        )),
    }
}

fn format_topology_predicate(
    pred: &str,
    target_name: &str,
    reports: &[TopologyReport],
) -> (PredValue, String, String) {
    match pred {
        "watertight" => {
            let ok = reports.iter().all(|r| r.watertight);
            let b: usize = reports.iter().map(|r| r.boundary_edges).sum();
            let nm: usize = reports.iter().map(|r| r.non_manifold_edges).sum();
            (
                PredValue::Bool(ok),
                format!(
                    "watertight({target_name})={ok} (boundary_edges={b}, non_manifold_edges={nm})"
                ),
                format!(
                    "use a closed primitive or pipe '{target_name}' through weld(eps=1e-5); open surfaces like plane/grid/ring are not watertight"
                ),
            )
        }
        "manifold" => {
            let ok = reports
                .iter()
                .all(|r| r.non_manifold_edges == 0 && r.triangles > 0);
            let nm: usize = reports.iter().map(|r| r.non_manifold_edges).sum();
            (
                PredValue::Bool(ok),
                format!("manifold({target_name})={ok} (non_manifold_edges={nm})"),
                format!(
                    "pipe '{target_name}' through weld(eps=1e-5) to remove duplicate or degenerate edges"
                ),
            )
        }
        "triangles" => {
            #[allow(clippy::cast_precision_loss)]
            let sum = reports.iter().map(|r| r.triangles).sum::<usize>() as f64;
            (
                PredValue::Number(sum),
                format!("triangles({target_name})={sum}"),
                format!("adjust tessellation segments on '{target_name}'"),
            )
        }
        "vertices" => {
            #[allow(clippy::cast_precision_loss)]
            let sum = reports.iter().map(|r| r.vertices).sum::<usize>() as f64;
            (
                PredValue::Number(sum),
                format!("vertices({target_name})={sum}"),
                format!("pipe '{target_name}' through weld(eps=1e-5) or adjust tessellation"),
            )
        }
        "boundary_edges" => {
            #[allow(clippy::cast_precision_loss)]
            let sum = reports.iter().map(|r| r.boundary_edges).sum::<usize>() as f64;
            (
                PredValue::Number(sum),
                format!("boundary_edges({target_name})={sum}"),
                format!("close open seams on '{target_name}' or use a closed solid primitive"),
            )
        }
        "non_manifold_edges" => {
            #[allow(clippy::cast_precision_loss)]
            let sum = reports.iter().map(|r| r.non_manifold_edges).sum::<usize>() as f64;
            (
                PredValue::Number(sum),
                format!("non_manifold_edges({target_name})={sum}"),
                format!("pipe '{target_name}' through weld(eps=1e-5) to repair topology"),
            )
        }
        "volume" => {
            let sum: f64 = reports.iter().map(|r| f64::from(r.signed_volume)).sum();
            (
                PredValue::Number(sum),
                format!("volume({target_name})={sum:.4}"),
                format!("check winding or dimensions of '{target_name}'"),
            )
        }
        _ => unreachable!(),
    }
}

fn align_entity_y0(stage: &mut Stage, id: &str, span: Span) -> Result<(), StageError> {
    let is_unrotated = stage.entity(id).is_some_and(|e| {
        e.look_at.is_none()
            && e.rot_deg.iter().all(|&r| r.abs() <= 1e-7)
            && e.scale.as_vec3().y > 0.0
    });
    if is_unrotated {
        let mesh = stage.entity_mesh(id).map_err(|e| attach_span(e, span))?;
        let shifted = mesh_ops::align_y0_mesh(&mesh);
        stage
            .replace_entity_mesh(id, shifted)
            .map_err(|e| attach_span(e, span))?;
        if let Some(cur) = stage.entity(id).map(|e| e.at)
            && cur[1].abs() > 0.0
        {
            stage
                .apply_ops(&[StageOp::Move {
                    id: id.to_owned(),
                    at: [cur[0], 0.0, cur[2]],
                }])
                .map_err(|e| attach_span(e, span))?;
        }
        return Ok(());
    }
    let _ = stage.align_y0(id).map_err(|e| attach_span(e, span))?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_sibling_mtl(obj_path: &str, obj_bytes: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(obj_bytes).ok()?;
    let parent = std::path::Path::new(obj_path).parent()?;
    for line in text.lines() {
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = trimmed.strip_prefix("mtllib") {
            let name = rest.trim();
            if !name.is_empty() {
                let mtl_path = parent.join(name);
                if let Ok(bytes) = std::fs::read(mtl_path) {
                    return Some(bytes);
                }
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn merge_scene_to_geometry(
    scene: &crate::Scene,
    span: Span,
) -> Result<(crate::Geometry, Option<MaterialSpec>), StageError> {
    use crate::{Geometry, Vertex};
    use glam::Mat3;

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut first_mat: Option<MaterialSpec> = None;

    for inst in &scene.instances {
        let Some(geom) = scene.geometries.get(inst.geometry) else {
            continue;
        };
        if first_mat.is_none()
            && let Some(m) = scene.materials.get(inst.material)
        {
            first_mat = Some(MaterialSpec::Custom(material_to_custom_spec(m, None, None)));
        }

        let base = u32::try_from(vertices.len()).map_err(|_| {
            pipe_err(
                "LOAD_FAILED",
                span,
                "GLB vertex count exceeds u32 index range",
                "decimate the GLB mesh before loading",
            )
        })?;
        let linear = Mat3::from_mat4(inst.transform);
        let det = linear.determinant();
        let normal_mat = if det.abs() > 1e-12 {
            linear.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        let flip_winding = det < 0.0;

        for v in &geom.vertices {
            let pos = inst
                .transform
                .transform_point3(Vec3::from_array(v.position));
            let n_raw = normal_mat * Vec3::from_array(v.normal);
            let normal = if n_raw.length_squared() > 1e-12 {
                n_raw.normalize()
            } else {
                Vec3::Y
            };
            vertices.push(Vertex {
                position: pos.to_array(),
                normal: normal.to_array(),
                uv: v.uv,
                color: v.color,
            });
        }
        for tri in geom.indices.chunks_exact(3) {
            if flip_winding {
                indices.extend([base + tri[0], base + tri[2], base + tri[1]]);
            } else {
                indices.extend([base + tri[0], base + tri[1], base + tri[2]]);
            }
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(pipe_err(
            "LOAD_FAILED",
            span,
            "loaded GLB contains no mesh triangles",
            "verify the GLB asset contains at least one triangle primitive",
        ));
    }

    Ok((Geometry { vertices, indices }, first_mat))
}

// ---------------------------------------------------------------------------
// Unit tests (20 tests covering syntax, primitives, materials, grounding,
// instancing, mesh ops, framing, assertions, rollback, GLB load, and errors)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_spec_is_concise_and_free_of_em_dashes() {
        let spec = pipe_spec_compact();
        assert!(
            !spec.contains('\u{2014}'),
            "spec must contain zero em-dashes"
        );
        assert!(
            (1400..=2500).contains(&spec.len()),
            "expected concise compact spec (1400..=2500 chars), got {}",
            spec.len()
        );
        for keyword in [
            "brushed_titanium",
            "matte_clay",
            "anodized_dark",
            "obsidian",
            "ceramic",
            "neon_cyan",
            "neon_amber",
            "align_y0",
            "place_on",
            "snap_to",
            "check_manifold",
            "rounded_box",
            "torus_knot",
            "terrain",
            "text3d",
            "decal",
            "car_paint",
            "holographic",
            "dir_light",
            "point_light",
            "spot_light",
            "area_light",
            "tonemap",
            "raycast_hits",
            "subdivide",
            "simplify",
            "smooth",
            "csg_union",
            "csg_subtract",
            "csg_intersect",
            "carbon_fiber",
            "tex_scale",
            "shader=",
            "params=",
            "ssao",
            "ssr",
            "oit",
            "dof",
            "grade",
            "fxaa",
            "post_shader",
            "shadow_softness",
            "shadow_cascades",
            "point_shadow",
            "settle_physics",
            "parent(",
            "visible(",
            "lod(",
            "anisotropy",
            "attenuation_dist",
            "clip_plane",
            "hdr_studio",
            "shadow_size",
            "axes(",
            "grid_lines(",
            "assert(",
        ] {
            assert!(
                spec.contains(keyword),
                "missing '{keyword}' in compact spec"
            );
        }
    }

    #[test]
    fn hero_pedestal_showcase_with_inline_assertions_passes() {
        let mut stage = Stage::new();
        let script = r#"
            # Studio hero showcase
            light("studio")
            ped = cylinder(1.2, 0.4) | mat("anodized_dark") | align_y0() | check_manifold()
            hero = box(1, 2, 1) | mat("brushed_titanium") | align_y0() | place(0, 0, 0)
            camera(fov=38) | frame(hero, fill=0.62, az=32, el=20)
            assert(in_view(hero), clipped(hero) == false, coverage(hero) >= 0.15, grounded(hero), watertight(ped))
        "#;
        let report = eval_pipe(&mut stage, script).expect("showcase script should succeed");
        assert_eq!(report.entities_created, vec!["ped", "hero"]);
        assert_eq!(report.assertions_passed, 5);
        assert_eq!(report.lighting.as_deref(), Some("studio"));
        assert!(report.camera_framed);
        assert_eq!(report.topology.len(), 1);
        assert!(report.topology[0].1.watertight);
        let scene = stage.to_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
    }

    #[test]
    fn semicolon_and_multiline_pipes_and_comments_parse_cleanly() {
        let mut stage = Stage::new();
        let script = r#"
            // C-style comment
            light("sunset"); a = box(1, 1, 1) | mat("gold") | align_y0();
            b = sphere(0.5)
              | mat("chrome")
              | align_y0()
              | place(2, 0, 0)
            # Hash comment
            camera(fov=40)
              | frame(a, fill=0.6, az=25, el=15)
            assert(in_view(a), grounded(a), grounded(b))
        "#;
        let report = eval_pipe(&mut stage, script).expect("multiline script should succeed");
        assert_eq!(report.entities_created, vec!["a", "b"]);
        assert_eq!(report.assertions_passed, 3);
        assert_eq!(report.lighting.as_deref(), Some("sunset"));
    }

    #[test]
    fn all_eleven_primitives_support_positional_and_named_args() {
        let mut stage = Stage::new();
        let script = "
            p_box = box(w=1.2, h=0.8, d=0.6)
            p_sphere = sphere(r=0.45, segments=24, rings=12)
            p_cyl = cylinder(r=0.3, h=1.2)
            p_cap = capsule(r=0.25, h=1.4)
            p_cone = cone(r=0.5, h=1.0)
            p_torus = torus(major=0.7, minor=0.18)
            p_plane = plane(w=8, d=8)
            p_grid = grid(size=6, divs=6)
            p_ring = ring(inner=0.3, outer=0.7)
            p_oct = octahedron(r=0.6)
            p_ico = icosahedron(r=0.55)
            assert(
                watertight(p_box),
                watertight(p_sphere),
                watertight(p_cyl),
                watertight(p_cap),
                watertight(p_cone),
                watertight(p_torus),
                watertight(p_oct),
                watertight(p_ico),
                watertight(p_plane) == false,
                watertight(p_grid) == false,
                watertight(p_ring) == false,
                entities() == 11
            )
        ";
        let report = eval_pipe(&mut stage, script).expect("all 11 primitives should succeed");
        assert_eq!(report.entities_created.len(), 11);
        assert_eq!(report.assertions_passed, 12);
        let scene = stage.to_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
    }

    #[test]
    fn all_ten_named_pbr_presets_and_custom_hex_overrides_work() {
        let mut stage = Stage::new();
        let script = r#"
            m0 = box(1) | mat("brushed_titanium")
            m1 = box(1) | mat("matte_clay")
            m2 = box(1) | mat("anodized_dark")
            m3 = box(1) | mat("gold")
            m4 = box(1) | mat("chrome")
            m5 = box(1) | mat("glass")
            m6 = box(1) | mat("obsidian")
            m7 = box(1) | mat("ceramic")
            m8 = box(1) | mat("neon_cyan")
            m9 = box(1) | mat("neon_amber")
            custom = sphere(0.5) | mat(color=#ff6633, metal=0.8, rough=0.25, emissive=#00ccff, alpha=0.6, double_sided=true, unlit=false)
        "#;
        let report = eval_pipe(&mut stage, script).expect("all presets and custom mat should work");
        assert_eq!(report.entities_created.len(), 11);
        let scene = stage.to_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
        let custom_mat = &scene.materials[scene.instances[10].material];
        assert!((custom_mat.metallic - 0.8).abs() < 1e-5);
        assert!((custom_mat.roughness - 0.25).abs() < 1e-5);
        assert!((custom_mat.base_color[3] - 0.6).abs() < 1e-5);
        assert!(custom_mat.blend);
        assert!(custom_mat.double_sided);
        assert!(!custom_mat.unlit);
        assert!(custom_mat.emissive[2] > 0.5);
    }

    #[test]
    fn snap_to_places_entities_flush_on_all_six_sides() {
        let mut stage = Stage::new();
        let script = r#"
            base = box(2, 2, 2) | align_y0() | place(0, 0, 0)
            on_top = box(1, 1, 1) | snap_to(base, side="top")
            on_right = box(1, 1, 1) | snap_to(base, side="right")
            on_left = box(1, 1, 1) | snap_to(base, side="left")
            on_front = box(1, 1, 1) | snap_to(base, side="front")
            on_back = box(1, 1, 1) | snap_to(base, side="back")
            on_bottom = box(1, 1, 1) | snap_to(base, side="bottom")
            assert(
                grounded(base),
                min_y(on_top) == 2.0,
                max_y(on_bottom) == 0.0
            )
        "#;
        let report = eval_pipe(&mut stage, script).expect("snap_to should succeed");
        assert_eq!(report.assertions_passed, 3);
        let (r_min, _) = stage.entity_world_bounds("on_right").expect("right bounds");
        let (_, l_max) = stage.entity_world_bounds("on_left").expect("left bounds");
        let (f_min, _) = stage.entity_world_bounds("on_front").expect("front bounds");
        let (_, b_max) = stage.entity_world_bounds("on_back").expect("back bounds");
        assert!((r_min[0] - 1.0).abs() < 1e-4);
        assert!((l_max[0] + 1.0).abs() < 1e-4);
        assert!((f_min[2] - 1.0).abs() < 1e-4);
        assert!((b_max[2] + 1.0).abs() < 1e-4);
    }

    #[test]
    fn array_and_scatter_are_deterministic_and_grounded() {
        let mut stage_a = Stage::new();
        let mut stage_b = Stage::new();
        let script = r#"
            cols = cylinder(0.2, 2.0) | align_y0() | array(3, 1, 2, step=(2.0, 0.0, 2.0)) | mat("ceramic")
            rocks = icosahedron(0.3) | align_y0() | scatter(count=6, radius=4.0, seed=42)
            assert(entities() == 12, grounded(cols), grounded(rocks))
        "#;
        let rep_a = eval_pipe(&mut stage_a, script).expect("stage_a");
        let rep_b = eval_pipe(&mut stage_b, script).expect("stage_b");
        assert_eq!(rep_a.entities_created.len(), 12);
        assert_eq!(rep_a.entities_created, rep_b.entities_created);
        assert_eq!(stage_a.spec().entities, stage_b.spec().entities);
    }

    #[test]
    fn clone_and_look_at_work_with_entity_target_and_coordinates() {
        let mut stage = Stage::new();
        let script = "
            target = sphere(0.4) | place(0, 1, 0)
            a = cone(0.3, 1.0) | place(3, 1, 0) | look_at(target)
            b = clone(a) | place(-3, 1, 2) | look_at(0, 1, 0)
            assert(exists(a), exists(b), entities() == 3)
        ";
        let report = eval_pipe(&mut stage, script).expect("clone and look_at");
        assert_eq!(report.assertions_passed, 3);
        assert!(stage.entity("a").expect("a").look_at.is_some());
        assert_eq!(stage.entity("b").expect("b").look_at, Some([0.0, 1.0, 0.0]));
    }

    #[test]
    fn rot_defaults_to_degrees_and_supports_radians() {
        let mut stage = Stage::new();
        let script = r#"
            deg_box = box(1, 2, 1) | rot(0, 90, 0)
            rad_box = box(1, 2, 1) | rot(0, 1.5707963, 0, unit="rad")
        "#;
        eval_pipe(&mut stage, script).expect("rot units");
        let d = stage.entity("deg_box").expect("deg_box").rot_deg;
        let r = stage.entity("rad_box").expect("rad_box").rot_deg;
        assert!((d[1] - 90.0).abs() < 1e-4);
        assert!((r[1] - 90.0).abs() < 1e-3);
    }

    #[test]
    fn rotated_entity_align_y0_grounds_rotated_bounds() {
        let mut stage = Stage::new();
        let script = "
            tilted = box(1, 2, 1) | rot(0, 0, 45) | align_y0()
            assert(grounded(tilted))
        ";
        let rep = eval_pipe(&mut stage, script).expect("rotated align_y0");
        assert_eq!(rep.assertions_passed, 1);
    }

    #[test]
    fn mesh_conditioning_verbs_modify_geometry_cleanly() {
        let mut stage = Stage::new();
        let script = "
            cube = box(2, 4, 2)
                | weld(eps=1e-5)
                | recompute_normals()
                | center()
                | normalize_scale(size=1.0)
                | align_y0()
                | check_manifold()
            assert(watertight(cube), grounded(cube), height(cube) == 1.0, vertices(cube) == 8)
        ";
        let report = eval_pipe(&mut stage, script).expect("mesh conditioning");
        assert_eq!(report.assertions_passed, 4);
        assert_eq!(report.topology.len(), 1);
        assert!(report.topology[0].1.watertight);
        assert_eq!(report.topology[0].1.vertices, 8);
    }

    #[test]
    fn check_manifold_warns_on_open_surface_without_aborting() {
        let mut stage = Stage::new();
        let script = r#"floor = plane(10, 10) | mat("matte_clay") | check_manifold()"#;
        let report = eval_pipe(&mut stage, script).expect("check_manifold should warn, not fail");
        assert_eq!(report.topology.len(), 1);
        assert!(!report.topology[0].1.watertight);
        assert!(!report.warnings.is_empty());
    }

    #[test]
    fn play_verb_validates_args_and_records_note() {
        let mut stage = Stage::new();
        let script = r#"actor = capsule(0.35, 1.8) | align_y0() | play("idle", speed=1.25)"#;
        let report = eval_pipe(&mut stage, script).expect("play should succeed");
        assert!(report.warnings.iter().any(|w| w.contains("idle")));
    }

    #[test]
    fn failed_assert_rolls_back_stage_with_line_col_and_hint() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("existing", ShapeSpec::cube(1.0)))
            .expect("initial");
        let snapshot = stage.clone();

        let script = "hero = box(1, 2, 1) | place(0, 0, 0)\nassert(grounded(hero))";
        let err = eval_pipe(&mut stage, script).expect_err("ungrounded hero must fail assert");
        assert_eq!(err.code, "PIPE_ASSERT_FAILED");
        assert!(err.path.starts_with("pipe:2:"), "path={}", err.path);
        assert!(err.hint.contains("align_y0"));
        assert_eq!(
            stage, snapshot,
            "stage must roll back atomically on assert failure"
        );
    }

    #[test]
    fn syntax_error_reports_exact_line_and_column() {
        let mut stage = Stage::new();
        let script = "light(\"studio\")\nhero = box(1, 2, ) | @@@";
        let err = eval_pipe(&mut stage, script).expect_err("invalid character must fail");
        assert_eq!(err.code, "PIPE_SYNTAX");
        assert!(err.path.starts_with("pipe:2:"), "path={}", err.path);
        assert!(!err.hint.is_empty());
    }

    #[test]
    fn unknown_keyword_argument_is_rejected_with_valid_options() {
        let mut stage = Stage::new();
        let script = "hero = box(1, 1, 1) | mat(roughnes=0.2)";
        let err = eval_pipe(&mut stage, script).expect_err("misspelled kwarg must fail");
        assert_eq!(err.code, "UNKNOWN_ARGUMENT");
        assert!(err.message.contains("roughnes"));
        assert!(err.hint.contains("rough"));
    }

    #[test]
    fn hash_comments_and_unquoted_hex_colors_coexist_cleanly() {
        let mut stage = Stage::new();
        let script = "
            # #ff0000 inside comment must be ignored
            orb = sphere(0.5) | mat(color=#112233, emissive=#abc) # trailing comment
            assert(exists(orb))
        ";
        let report = eval_pipe(&mut stage, script).expect("hex color + comments");
        assert_eq!(report.assertions_passed, 1);
    }

    #[test]
    fn scale_supports_uniform_and_non_uniform_and_rejects_zero() {
        let mut stage = Stage::new();
        eval_pipe(
            &mut stage,
            "a = box(1, 1, 1) | scale(2)\nb = box(1, 1, 1) | scale(1, 3, 0.5)\nassert(height(a) == 2.0, height(b) == 3.0)",
        )
        .expect("valid scales");

        let err = eval_pipe(&mut stage, "bad = box(1, 1, 1) | scale(0)")
            .expect_err("zero scale must fail");
        assert_eq!(err.code, "INVALID_SCALE");
    }

    #[test]
    fn lighting_presets_all_four_and_invalid_rejected() {
        for preset in ["studio", "sunset", "moon", "ink"] {
            let mut stage = Stage::new();
            let rep =
                eval_pipe(&mut stage, &format!("light(\"{preset}\")")).expect("valid light preset");
            assert_eq!(rep.lighting.as_deref(), Some(preset));
        }
        let mut stage = Stage::new();
        let err = eval_pipe(&mut stage, "light(\"disco\")").expect_err("invalid light");
        assert_eq!(err.code, "INVALID_LIGHT");
        assert!(err.hint.contains("studio"));
    }

    #[test]
    fn negation_and_offscreen_assertion_catch_misframed_entity() {
        let mut stage = Stage::new();
        let script = "
            hero = box(1, 1, 1) | place(0, 0.5, 0)
            far = box(1, 1, 1) | place(50, 0.5, -50)
            camera(eye=(0, 1.5, 5), target=(0, 0.5, 0), fov=38)
            assert(in_view(hero), !clipped(hero), !in_view(far))
        ";
        let rep = eval_pipe(&mut stage, script).expect("offscreen check");
        assert_eq!(rep.assertions_passed, 3);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn load_glb_roundtrips_exported_scene_and_reports_missing_file() {
        let mut src_stage = Stage::new();
        eval_pipe(
            &mut src_stage,
            r#"box_a = box(1, 2, 1) | mat("gold") | align_y0()"#,
        )
        .expect("source stage");
        let glb = crate::export_glb::export_scene_glb(&src_stage.to_scene().expect("scene"))
            .expect("export glb");
        let tmp_path =
            std::env::temp_dir().join(format!("komyo_pipe_load_test_{}.glb", std::process::id()));
        std::fs::write(&tmp_path, &glb).expect("write temp glb");

        let mut dst_stage = Stage::new();
        let path_str = tmp_path.to_string_lossy().replace('\\', "/");
        let script = format!(
            "loaded = load(\"{path_str}\") | align_y0() | check_manifold()\nassert(watertight(loaded), grounded(loaded), height(loaded) == 2.0)"
        );
        let result = eval_pipe(&mut dst_stage, &script);
        let _ = std::fs::remove_file(&tmp_path);
        let rep = result.expect("load glb pipe should succeed");
        assert_eq!(rep.assertions_passed, 3);
        assert!(rep.topology[0].1.watertight);

        let err = eval_pipe(
            &mut dst_stage,
            "missing = load(\"/nonexistent/komyo_missing.glb\")",
        )
        .expect_err("missing file must fail");
        assert_eq!(err.code, "LOAD_FAILED");
    }

    #[test]
    fn wave6_procedural_shapes_physical_pbr_env_and_raycast_assert_work() {
        let mut stage = Stage::new();
        let script = r#"
            sky("atmospheric")
            fog("exp2", color=#aabbcc, density=0.015, height_falloff=0.05)
            bloom(intensity=0.6, threshold=1.0, radius=1.0)
            tonemap("agx", exposure=1.15, vignette=0.1, chromatic=0.002)
            ibl("sky", intensity=0.9)
            dir_light(dir=(-0.5, -1.0, -0.4), color=#fff4e0, intensity=2.5)
            point_light(2.0, 3.0, 2.0, color=#33ccff, intensity=6.0, range=12.0)
            spot_light(pos=(0, 5, 3), dir=(0, -1, -0.5), color=#ff8833, intensity=8.0, range=15.0, inner=0.25, outer=0.5)

            rb = rounded_box(1.2, 1.0, 1.2, r=0.12) | mat("car-paint") | align_y0() | place(0, 0, 0)
            tk = torus_knot(p=2, q=3, r=0.6, tube=0.14) | mat("holographic") | align_y0() | place(3, 0, 0)
            tb = tube([(0, 0.2, -3), (1, 1.0, -3), (2, 0.2, -3)], r=0.1, closed=false) | mat("velvet")
            lt = lathe([(0, 0), (0.4, 0), (0.25, 0.9), (0, 0.9)], segs=24) | mat("crystal") | place(-3, 0, 0)
            ex = extrude([(0, 0), (1, 0), (1, 0.4), (0.4, 0.4), (0.4, 1), (0, 1)], depth=0.4, bevel=0.04)
                | mat(color=#2255dd, clearcoat=0.9, clearcoat_roughness=0.06, sheen=#88bbff, sheen_roughness=0.3, transmission=0.4, ior=1.48, iridescence=0.7)
                | place(0, 2.2, -2)
            tr = terrain(size=16, divs=16, height=2.0, seed=42) | place(0, -3, 0)

            assert(
                watertight(rb),
                watertight(tk),
                watertight(tb),
                watertight(lt),
                watertight(ex),
                watertight(tr) == false,
                raycast_hits((0, 0.5, 5), (0, 0, -1), rb),
                !raycast_hits((0, 50, 5), (0, 0, -1), rb)
            )
        "#;
        let rep = eval_pipe(&mut stage, script).expect("wave6 pipe script should pass");
        assert_eq!(rep.entities_created.len(), 6);
        assert_eq!(rep.assertions_passed, 8);
        assert_eq!(stage.environment().lights.len(), 3);
        assert_eq!(stage.environment().sky_mode, SkyMode::Atmospheric);
        assert_eq!(stage.environment().fog_mode, FogMode::Exp2);
        assert_eq!(stage.environment().tonemap, TonemapMode::AgX);
        assert_eq!(stage.environment().ibl_preset, IBL_SKY);
        assert!((stage.environment().bloom_intensity - 0.6).abs() < 1e-5);

        let scene = stage.to_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
        let ex_mat = &scene.materials[scene.instances[4].material];
        assert!((ex_mat.clearcoat - 0.9).abs() < 1e-5);
        assert!((ex_mat.transmission - 0.4).abs() < 1e-5);
        assert!((ex_mat.ior - 1.48).abs() < 1e-5);
        assert!((ex_mat.iridescence - 0.7).abs() < 1e-5);

        let snapshot = stage.clone();
        let err = eval_pipe(
            &mut stage,
            "assert(raycast_hits((0, 0.5, 5), (0, 0, -1), tk))",
        )
        .expect_err("wrong raycast entity must fail");
        assert_eq!(err.code, "PIPE_ASSERT_FAILED");
        assert_eq!(stage, snapshot);
    }

    #[test]
    fn wave8_csg_modifiers_textures_postfx_place_on_and_settle_physics_work() {
        let mut stage = Stage::new();
        let script = r#"
            ssao(intensity=0.7, radius=0.5)
            dof(focus=5.0, aperture=0.25, max_blur=4.0)
            grade(saturation=1.1, contrast=1.05, temperature=0.05)
            fxaa(true)
            shadow_softness(1.5)

            cutter = sphere(0.65) | place(0.25, 0.25, 0.25)
            carved = box(1.2, 1.2, 1.2)
                | csg_subtract("cutter", res=24)
                | mat(tex="carbon_fiber", tex_scale=2.0)
                | place(-3.0, 0.0, 0.0)
                | align_y0()
            sub = box(1.0, 1.0, 1.0)
                | subdivide(levels=1)
                | smooth(iters=2, lambda=0.4)
                | mat(tex="wood", tex_scale=1.5)
                | place_on("carved")
            lod = sphere(0.5, segments=24, rings=12)
                | simplify(ratio=0.4)
                | mat(tex="brick")
                | place(3.0, 1.6, 0.0)

            settle_physics(steps=90)

            assert(
                watertight(carved),
                watertight(sub),
                triangles(sub) == 48,
                triangles(lod) < 400,
                grounded(carved, tol=0.05),
                grounded(lod, tol=0.05)
            )
        "#;
        let rep = eval_pipe(&mut stage, script).expect("wave8 pipe script should succeed");
        assert_eq!(rep.entities_created.len(), 4);
        assert_eq!(rep.assertions_passed, 6);
        assert!((stage.environment().ssao_intensity - 0.7).abs() < 1e-6);
        assert!((stage.environment().dof_focus - 5.0).abs() < 1e-6);
        assert!((stage.environment().dof_aperture - 0.25).abs() < 1e-6);
        assert!((stage.environment().dof_max_blur - 4.0).abs() < 1e-6);
        assert!((stage.environment().saturation - 1.1).abs() < 1e-6);
        assert!((stage.environment().contrast - 1.05).abs() < 1e-6);
        assert!((stage.environment().temperature - 0.05).abs() < 1e-6);
        assert!(stage.environment().fxaa);
        assert!((stage.environment().shadow_softness - 1.5).abs() < 1e-6);

        let scene = stage.to_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
        assert_eq!(
            scene.textures.len(),
            9,
            "3 procedural textures x 3 PBR maps"
        );

        // Test csg_union, csg_intersect, and invalid procedural texture error path.
        let mut csg_stage = Stage::new();
        eval_pipe(
            &mut csg_stage,
            r#"
                a = box(1.2, 1.2, 1.2)
                b = sphere(0.75) | place(0.3, 0.0, 0.0)
                u = clone(a) | csg_union("b", res=24) | mat(tex="hex_grid")
                i = clone(a) | csg_intersect("b", res=24)
                assert(watertight(u), watertight(i))
            "#,
        )
        .expect("csg_union and csg_intersect should be watertight");

        let bad_tex = eval_pipe(&mut csg_stage, "x = box(1) | mat(tex=\"unknown_tex\")")
            .expect_err("unknown procedural texture must fail");
        assert_eq!(bad_tex.code, "INVALID_MATERIAL");
    }

    #[test]
    fn wave9_hierarchy_visibility_lod_hdr_clip_lines_and_pbr_next_pipe_work() {
        let mut stage = Stage::new();
        let script = r#"
            hdr_studio(intensity=1.25, rot=0.5)
            clip_plane(0, -1, 0, 0)
            shadow_size(2048)
            axes(size=1.5)
            grid_lines(size=8, divs=4)

            root = box(1, 1, 1)
                | place(2, 0.5, 0)
                | mat(color=#cccccc, anisotropy=0.8, specular=1.4, style="toon", style_param=0.4, time=1.2)
            child = sphere(0.4, segs=24, rings=12)
                | place(0, 1.2, 0)
                | parent("root")
                | lod(dist=10.0, ratio=0.4)
                | mat(transmission=0.9, ior=1.5, thickness=0.6, attenuation=#22cc88, attenuation_dist=2.0)
            ghost = box(1, 1, 1) | place(-3, 0.5, 0) | visible(false)
            holo = cylinder(0.3, 1.0) | place(-1.5, 0.5, 0) | mat(style="hologram", style_param=0.65, time=0.5)
            water = plane(4, 4) | mat(style="water", time=2.0)
            diss = octahedron(0.4) | place(0, 0.5, -2) | mat(style="dissolve", style_param=0.35)
        "#;
        let rep = eval_pipe(&mut stage, script).expect("wave9 pipe script should succeed");
        assert_eq!(rep.entities_created.len(), 6);
        assert_eq!(stage.environment().hdr_env_texture, Some(0));
        assert!((stage.environment().hdr_env_intensity - 1.25).abs() < 1e-5);
        assert!((stage.environment().hdr_env_rotation - 0.5).abs() < 1e-5);
        assert_eq!(stage.environment().clip_planes.len(), 1);
        assert!((stage.environment().clip_planes[0][1] + 1.0).abs() < 1e-5);
        assert_eq!(stage.environment().shadow_map_size, 2048);
        assert_eq!(stage.lines.len(), 6 + 20);

        let (child_min, child_max) = stage.entity_world_bounds("child").expect("child bounds");
        let child_center = [
            (child_min[0] + child_max[0]) * 0.5,
            (child_min[1] + child_max[1]) * 0.5,
            (child_min[2] + child_max[2]) * 0.5,
        ];
        assert!((child_center[0] - 2.0).abs() < 1e-4);
        assert!((child_center[1] - 1.7).abs() < 1e-4);
        let lods = &stage.entity("child").expect("child").lod_distances;
        assert_eq!(lods.len(), 1);
        assert!((lods[0].0 - 10.0).abs() < 1e-5 && (lods[0].1 - 0.4).abs() < 1e-5);

        let scene = stage.to_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
        assert_eq!(scene.instances.len(), 5, "hidden ghost must be omitted");
        assert!(scene.texture_sampler(0).is_hdr_rgbm);

        let root_mat = &scene.materials[scene.instances[0].material];
        assert!((root_mat.anisotropy - 0.8).abs() < 1e-5);
        assert!((root_mat.specular_intensity - 1.4).abs() < 1e-5);
        assert_eq!(root_mat.stylized_mode, crate::STYLIZED_TOON);
        assert!((root_mat.stylized_param - 0.4).abs() < 1e-5);
        assert!((root_mat.time_phase - 1.2).abs() < 1e-5);

        let orb_mat = &scene.materials[scene.instances[1].material];
        assert!((orb_mat.thickness - 0.6).abs() < 1e-5);
        assert!((orb_mat.attenuation_distance - 2.0).abs() < 1e-5);
        assert!(orb_mat.attenuation_color[1] > orb_mat.attenuation_color[0]);

        let holo_mat = &scene.materials[scene.instances[2].material];
        let water_mat = &scene.materials[scene.instances[3].material];
        let diss_mat = &scene.materials[scene.instances[4].material];
        assert_eq!(holo_mat.stylized_mode, crate::STYLIZED_HOLOGRAM);
        assert_eq!(water_mat.stylized_mode, crate::STYLIZED_WATER);
        assert_eq!(diss_mat.stylized_mode, crate::STYLIZED_DISSOLVE);

        // Cycle rejection rolls back atomically.
        let snap = stage.clone();
        let err = eval_pipe(&mut stage, "root | parent(\"child\")")
            .expect_err("parent cycle must be rejected");
        assert_eq!(err.code, "CYCLE_DETECTED");
        assert_eq!(stage, snap);
    }

    #[test]
    fn apex_v1_text3d_decal_shaders_area_light_and_env_verbs_work() {
        let mut stage = Stage::new();
        let script = r#"
            area_light(pos=(0, 4, 2), dir=(0, -1, 0), width=3, height=1.5, color=#fff8e8, intensity=6)
            point_light(2, 3, 2, color=#ffaa44, intensity=4, range=12)
            shadow_cascades(3)
            point_shadow(1)
            ssr(intensity=0.6, max_steps=32)
            oit(true)
            bloom(intensity=0.5, threshold=1.0, radius=1.0, mips=4)
            post_shader("retro_crt")

            wall = box(2, 2, 0.5) | place(0, 1, 0) | mat("matte_clay")
            badge = decal(wall, pos=(0, 1, 0.25), normal=(0, 0, 1), size=(0.8, 0.8, 0.2)) | mat(color=#ff3366)
            title = text3d("KOMYO", height=1, depth=0.2, bevel=0.02) | mat(shader="plasma", params=(1.5, 0.4)) | place(0, 0, 1.5)
            shield = sphere(0.5) | mat(shader="energy_shield", params=(2.0)) | place(2.5, 0.5, 0)
            rock = octahedron(0.4) | mat(shader="lava") | place(-2.5, 0.5, 0)
            assert(watertight(title), grounded(title), entities() == 5)
        "#;
        let rep = eval_pipe(&mut stage, script).expect("apex v1 pipe script should pass");
        assert_eq!(rep.entities_created.len(), 5);
        assert_eq!(rep.assertions_passed, 3);
        assert_eq!(stage.environment().lights.len(), 2);
        assert_eq!(stage.environment().lights[0].kind, crate::LightKind::Area);
        assert_eq!(stage.environment().shadow_cascades, 3);
        assert_eq!(stage.environment().point_shadow_index, Some(1));
        assert!((stage.environment().ssr_intensity - 0.6).abs() < 1e-5);
        assert_eq!(stage.environment().ssr_max_steps, 32);
        assert!(stage.environment().oit_enabled);
        assert_eq!(stage.environment().bloom_mip_levels, 4);
        assert_eq!(stage.custom_shaders().len(), 3);
        assert!(stage.post_shader().is_some());

        let scene = stage.build_scene().expect("scene compiles");
        scene.validate().expect("scene validates");
        assert!(
            scene
                .materials
                .iter()
                .any(|m| m.custom_shader == Some(0) && (m.custom_params[0] - 1.5).abs() < 1e-5)
        );

        // Post shader preset rejected on material shader= kwarg.
        let err = eval_pipe(&mut stage, "bad = box(1) | mat(shader=\"retro_crt\")")
            .expect_err("post shader on mat() must fail");
        assert_eq!(err.code, "INVALID_MATERIAL");

        // Clearing post shader and point shadow works cleanly.
        eval_pipe(&mut stage, "post_shader(\"none\")\npoint_shadow(\"none\")")
            .expect("clear post_shader and point_shadow");
        assert!(stage.post_shader().is_none());
        assert_eq!(stage.environment().point_shadow_index, None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn load_verb_supports_obj_stl_and_ply_assets() {
        let pid = std::process::id();
        let tmp_dir = std::env::temp_dir();
        let obj_path = tmp_dir.join(format!("komyo_pipe_load_{pid}.obj"));
        let stl_path = tmp_dir.join(format!("komyo_pipe_load_{pid}.stl"));
        let ply_path = tmp_dir.join(format!("komyo_pipe_load_{pid}.ply"));

        std::fs::write(&obj_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").expect("write obj");
        std::fs::write(
            &stl_path,
            "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n",
        )
        .expect("write stl");
        std::fs::write(
            &ply_path,
            "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
        )
        .expect("write ply");

        let script = format!(
            "a = load(\"{}\")\nb = load(\"{}\")\nc = load(\"{}\")\nassert(entities() == 3)",
            obj_path.to_string_lossy().replace('\\', "/"),
            stl_path.to_string_lossy().replace('\\', "/"),
            ply_path.to_string_lossy().replace('\\', "/"),
        );
        let mut stage = Stage::new();
        let result = eval_pipe(&mut stage, &script);
        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&stl_path);
        let _ = std::fs::remove_file(&ply_path);
        let rep = result.expect("load obj/stl/ply should succeed");
        assert_eq!(rep.entities_created, vec!["a", "b", "c"]);
        stage.build_scene().expect("scene compiles");
    }
}
