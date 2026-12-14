//! Zero-dependency, zero-monomorphization JSON parser and compact writer.
//!
//! Used by `core-webgl` (`--no-default-features --features core-webgl`) to eliminate `serde` and
//! `serde_json` generic instantiation bloat (~560 KiB unopt code / ~220 KiB gzipped) while keeping
//! full RFC 8259 parsing and `deny_unknown_fields` validation semantics.

#![allow(dead_code)]

use anyhow::{Context, Result, bail, ensure};

#[inline(never)]
pub(crate) fn json_err(prefix: &'static str, ctx: &str) -> anyhow::Error {
    let mut s = String::with_capacity(prefix.len() + ctx.len());
    s.push_str(prefix);
    s.push_str(ctx);
    anyhow::Error::msg(s)
}

const MAX_DEPTH: usize = 128;

/// Lightweight owned JSON value parsed without generic trait monomorphization.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

/// Parse a UTF-8 JSON string into a [`JsonVal`].
///
/// # Errors
/// Rejects malformed JSON, trailing non-whitespace tokens, or nesting deeper than 128.
pub fn parse(input: &str) -> Result<JsonVal> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    ensure!(p.pos == p.bytes.len(), "trailing characters in JSON");
    Ok(val)
}

/// Parse UTF-8 JSON bytes into a [`JsonVal`].
///
/// # Errors
/// Rejects invalid UTF-8 or malformed JSON.
pub fn parse_slice(bytes: &[u8]) -> Result<JsonVal> {
    let s = std::str::from_utf8(bytes).context("JSON is not valid UTF-8")?;
    parse(s)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal> {
        ensure!(depth < MAX_DEPTH, "JSON nesting exceeds maximum depth");
        self.skip_ws();
        let b = self.peek().context("unexpected EOF in JSON")?;
        match b {
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => Ok(JsonVal::Num(self.parse_num()?)),
            _ => bail!("unexpected byte in JSON"),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<()> {
        let end = self.pos + lit.len();
        ensure!(
            self.bytes.get(self.pos..end) == Some(lit),
            "invalid JSON literal"
        );
        self.pos = end;
        Ok(())
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JsonVal> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            ensure!(
                self.peek() == Some(b'"'),
                "expected string key in JSON object"
            );
            let key = self.parse_str()?;
            self.skip_ws();
            ensure!(self.peek() == Some(b':'), "expected ':' after JSON key");
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => bail!("expected ',' or '}}' in JSON object"),
            }
        }
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JsonVal> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => bail!("expected ',' or ']' in JSON array"),
            }
        }
    }

    fn parse_str(&mut self) -> Result<String> {
        self.pos += 1; // '"'
        let start = self.pos;
        // Fast path: unescaped ASCII/UTF-8 string slice.
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .context("invalid UTF-8 in JSON string")?
                    .to_string();
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            self.pos += 1;
        }
        let mut out = std::str::from_utf8(&self.bytes[start..self.pos])
            .context("invalid UTF-8 in JSON string")?
            .to_string();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().context("unterminated escape in JSON string")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            ensure!(
                                self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u"),
                                "missing low surrogate in JSON string"
                            );
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            ensure!(
                                (0xDC00..=0xDFFF).contains(&low),
                                "invalid low surrogate in JSON string"
                            );
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            char::from_u32(cp).context("invalid unicode scalar")?
                        } else {
                            char::from_u32(u32::from(code)).context("invalid unicode escape")?
                        };
                        out.push(ch);
                    }
                    _ => bail!("invalid escape sequence in JSON string"),
                }
            } else {
                ensure!(b >= 0x20, "unescaped control character in JSON string");
                let seg_start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let seg = std::str::from_utf8(&self.bytes[seg_start..self.pos])
                    .context("invalid UTF-8 in JSON string")?;
                out.push_str(seg);
            }
        }
        bail!("unterminated JSON string")
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .context("truncated \\u escape")?;
        self.pos += 4;
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => bail!("invalid hex digit in \\u escape"),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        clippy::items_after_statements
    )]
    fn parse_num(&mut self) -> Result<f64> {
        let neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut mant: u64 = 0;
        let mut sig_digits: u32 = 0;
        let mut exp10: i32 = 0;
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while let Some(b @ b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                    if sig_digits < 19 {
                        mant = mant * 10 + u64::from(b - b'0');
                        sig_digits += 1;
                    } else {
                        exp10 = exp10.saturating_add(1);
                    }
                }
            }
            _ => bail!("invalid JSON number"),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            ensure!(
                matches!(self.peek(), Some(b'0'..=b'9')),
                "expected digit after '.' in JSON number"
            );
            while let Some(b @ b'0'..=b'9') = self.peek() {
                self.pos += 1;
                if mant == 0 && b == b'0' {
                    exp10 = exp10.saturating_sub(1);
                } else if sig_digits < 19 {
                    mant = mant * 10 + u64::from(b - b'0');
                    sig_digits += 1;
                    exp10 = exp10.saturating_sub(1);
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            let exp_neg = match self.peek() {
                Some(b'-') => {
                    self.pos += 1;
                    true
                }
                Some(b'+') => {
                    self.pos += 1;
                    false
                }
                _ => false,
            };
            ensure!(
                matches!(self.peek(), Some(b'0'..=b'9')),
                "expected digit in JSON exponent"
            );
            let mut e: i32 = 0;
            while let Some(b @ b'0'..=b'9') = self.peek() {
                self.pos += 1;
                if e < 10_000 {
                    e = e * 10 + i32::from(b - b'0');
                }
            }
            exp10 = if exp_neg {
                exp10.saturating_sub(e)
            } else {
                exp10.saturating_add(e)
            };
        }
        if mant == 0 {
            return Ok(if neg { -0.0 } else { 0.0 });
        }
        // Scale by 10^exp10 using exact f64 powers up to 1e22 + binary squaring (avoids std dec2flt 14 KiB table).
        const SMALL_POW10: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
        ];
        let mut val = mant as f64;
        if exp10 > 0 {
            let mut e = exp10;
            if e > 310 {
                bail!("JSON number out of finite f64 range");
            }
            if e <= 22 {
                val *= SMALL_POW10[usize::try_from(e).unwrap_or(0)];
            } else {
                let mut base = 10.0_f64;
                while e > 0 {
                    if (e & 1) != 0 {
                        val *= base;
                    }
                    e >>= 1;
                    if e > 0 {
                        base *= base;
                    }
                }
            }
        } else if exp10 < 0 {
            let mut e = -exp10;
            if e > 340 {
                val = 0.0;
            } else if e <= 22 {
                val /= SMALL_POW10[usize::try_from(e).unwrap_or(0)];
            } else {
                // Split at 1e22 to avoid intermediate overflow past 1e308 for subnormals.
                while e > 22 {
                    val /= 1e22;
                    e -= 22;
                }
                val /= SMALL_POW10[usize::try_from(e).unwrap_or(0)];
            }
        }
        ensure!(val.is_finite(), "JSON number out of finite f64 range");
        Ok(if neg { -val } else { val })
    }
}

impl JsonVal {
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[must_use]
    pub fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            Self::Obj(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    #[inline(never)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn as_f32(&self) -> Option<f32> {
        let f = self.as_f64()? as f32;
        f.is_finite().then_some(f)
    }

    #[inline(never)]
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
            return None;
        }
        Some(n as usize)
    }

    #[inline(never)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > f64::from(u32::MAX) {
            return None;
        }
        Some(n as u32)
    }

    #[inline(never)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn as_i32(&self) -> Option<i32> {
        let n = self.as_f64()?;
        if !n.is_finite() || n.fract() != 0.0 || n < f64::from(i32::MIN) || n > f64::from(i32::MAX)
        {
            return None;
        }
        Some(n as i32)
    }

    #[inline(never)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn as_i64(&self) -> Option<i64> {
        let n = self.as_f64()?;
        if !n.is_finite()
            || n.fract() != 0.0
            || !(-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&n)
        {
            return None;
        }
        Some(n as i64)
    }

    #[inline(never)]
    pub fn req_i64(&self, ctx: &str) -> Result<i64> {
        self.as_i64()
            .ok_or_else(|| json_err("expected integer for ", ctx))
    }

    #[inline(never)]
    pub fn bounded_arr(&self, max: usize, ctx: &str) -> Result<&[JsonVal]> {
        let a = self.req_arr(ctx)?;
        if a.len() > max {
            let mut msg = String::with_capacity(ctx.len() + 32);
            msg.push_str(ctx);
            msg.push_str(": expected at most ");
            write_u64(&mut msg, max as u64);
            msg.push_str(" items");
            return Err(anyhow::Error::msg(msg));
        }
        Ok(a)
    }

    #[inline(never)]
    pub fn opt_bounded_arr(&self, key: &str, max: usize) -> Result<&[JsonVal]> {
        match self.get(key) {
            None | Some(JsonVal::Null) => Ok(&[]),
            Some(v) => v.bounded_arr(max, key),
        }
    }

    #[inline(never)]
    pub fn req_bounded_arr(&self, key: &str, max: usize) -> Result<&[JsonVal]> {
        let v = self
            .get(key)
            .ok_or_else(|| json_err("missing field ", key))?;
        v.bounded_arr(max, key)
    }

    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn as_u8(&self) -> Option<u8> {
        let n = self.as_f64()?;
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > f64::from(u8::MAX) {
            return None;
        }
        Some(n as u8)
    }

    /// Look up the last matching key in a JSON object (matches `serde_json` duplicate-key rule).
    #[inline(never)]
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        let entries = self.as_obj()?;
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Look up `key` returning `None` for missing or explicit `null` values.
    #[inline(never)]
    #[must_use]
    pub fn opt(&self, key: &str) -> Option<&JsonVal> {
        self.get(key).filter(|x| !x.is_null())
    }

    #[inline(never)]
    #[must_use]
    pub fn u_or0(&self, key: &str) -> usize {
        self.get(key).and_then(JsonVal::as_usize).unwrap_or(0)
    }

    #[inline(never)]
    #[must_use]
    pub fn u32_or0(&self, key: &str) -> u32 {
        self.get(key).and_then(JsonVal::as_u32).unwrap_or(0)
    }

    #[inline(never)]
    pub fn req_obj(&self, ctx: &str) -> Result<&[(String, JsonVal)]> {
        self.as_obj()
            .ok_or_else(|| json_err("expected object for ", ctx))
    }

    #[inline(never)]
    pub fn req_arr(&self, ctx: &str) -> Result<&[JsonVal]> {
        self.as_arr()
            .ok_or_else(|| json_err("expected array for ", ctx))
    }

    #[inline(never)]
    pub fn req_str(&self, ctx: &str) -> Result<&str> {
        self.as_str()
            .ok_or_else(|| json_err("expected string for ", ctx))
    }

    #[inline(never)]
    pub fn req_bool(&self, ctx: &str) -> Result<bool> {
        self.as_bool()
            .ok_or_else(|| json_err("expected bool for ", ctx))
    }

    #[inline(never)]
    pub fn req_f32(&self, ctx: &str) -> Result<f32> {
        self.as_f32()
            .ok_or_else(|| json_err("expected number for ", ctx))
    }

    #[inline(never)]
    pub fn req_usize(&self, ctx: &str) -> Result<usize> {
        self.as_usize()
            .ok_or_else(|| json_err("expected uint for ", ctx))
    }

    #[inline(never)]
    pub fn req_u32(&self, ctx: &str) -> Result<u32> {
        self.as_u32()
            .ok_or_else(|| json_err("expected u32 for ", ctx))
    }

    #[inline(never)]
    pub fn req_i32(&self, ctx: &str) -> Result<i32> {
        self.as_i32()
            .ok_or_else(|| json_err("expected i32 for ", ctx))
    }

    #[inline(never)]
    pub fn req_u8(&self, ctx: &str) -> Result<u8> {
        self.as_u8()
            .ok_or_else(|| json_err("expected u8 for ", ctx))
    }

    #[inline(never)]
    fn fill_f32_arr(&self, out: &mut [f32], ctx: &str) -> Result<()> {
        let arr = self.req_arr(ctx)?;
        if arr.len() != out.len() {
            return Err(json_err("bad array len for ", ctx));
        }
        for (dst, item) in out.iter_mut().zip(arr) {
            *dst = item.req_f32(ctx)?;
        }
        Ok(())
    }

    #[inline]
    pub fn req_f32_arr<const N: usize>(&self, ctx: &str) -> Result<[f32; N]> {
        let mut out = [0.0_f32; N];
        self.fill_f32_arr(&mut out, ctx)?;
        Ok(out)
    }

    #[inline(never)]
    pub fn field(&self, key: &str) -> Result<&JsonVal> {
        self.get(key).ok_or_else(|| json_err("missing field ", key))
    }

    #[inline(never)]
    pub fn f_usize(&self, key: &str) -> Result<usize> {
        self.field(key)?.req_usize(key)
    }

    #[inline(never)]
    pub fn f_u32(&self, key: &str) -> Result<u32> {
        self.field(key)?.req_u32(key)
    }

    #[inline(never)]
    pub fn f_bool(&self, key: &str) -> Result<bool> {
        self.field(key)?.req_bool(key)
    }

    #[inline(never)]
    pub fn set_f32(&self, key: &str, dst: &mut f32) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            *dst = x.req_f32(key)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_u32(&self, key: &str, dst: &mut u32) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            *dst = x.req_u32(key)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_i32(&self, key: &str, dst: &mut i32) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            *dst = x.req_i32(key)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_usize(&self, key: &str, dst: &mut usize) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            *dst = x.req_usize(key)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_bool(&self, key: &str, dst: &mut bool) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            *dst = x.req_bool(key)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_str(&self, key: &str, dst: &mut String) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            x.req_str(key)?.clone_into(dst);
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_f32s(&self, key: &str, dst: &mut [f32]) -> Result<()> {
        if let Some(x) = self.get(key).filter(|x| !x.is_null()) {
            x.fill_f32_arr(dst, key)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_opt_usize(&self, key: &str, dst: &mut Option<usize>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                Some(x.req_usize(key)?)
            };
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_opt_u32(&self, key: &str, dst: &mut Option<u32>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                Some(x.req_u32(key)?)
            };
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_opt_i32(&self, key: &str, dst: &mut Option<i32>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                Some(x.req_i32(key)?)
            };
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_opt_f32(&self, key: &str, dst: &mut Option<f32>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                Some(x.req_f32(key)?)
            };
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_opt_bool(&self, key: &str, dst: &mut Option<bool>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                Some(x.req_bool(key)?)
            };
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_opt_str(&self, key: &str, dst: &mut Option<String>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                Some(x.req_str(key)?.to_owned())
            };
        }
        Ok(())
    }

    #[inline(never)]
    fn fill_opt_f32_arr(&self, key: &str, out: &mut [f32]) -> Result<Option<bool>> {
        let Some(x) = self.get(key) else {
            return Ok(None);
        };
        if x.is_null() {
            return Ok(Some(false));
        }
        x.fill_f32_arr(out, key)?;
        Ok(Some(true))
    }

    #[inline]
    pub fn opt_f32_arr<const N: usize>(&self, key: &str, dst: &mut Option<[f32; N]>) -> Result<()> {
        let mut arr = [0.0_f32; N];
        match self.fill_opt_f32_arr(key, &mut arr)? {
            Some(true) => *dst = Some(arr),
            Some(false) => *dst = None,
            None => {}
        }
        Ok(())
    }

    #[inline(never)]
    pub fn opt_u32_arr4(&self, key: &str, dst: &mut Option<[u32; 4]>) -> Result<()> {
        if let Some(x) = self.get(key) {
            *dst = if x.is_null() {
                None
            } else {
                let arr = x.req_arr(key)?;
                if arr.len() != 4 {
                    return Err(json_err("bad u32[4] len for ", key));
                }
                Some([
                    arr[0].req_u32(key)?,
                    arr[1].req_u32(key)?,
                    arr[2].req_u32(key)?,
                    arr[3].req_u32(key)?,
                ])
            };
        }
        Ok(())
    }

    #[inline(never)]
    pub fn req_vec_f32(&self, ctx: &str) -> Result<Vec<f32>> {
        let arr = self.req_arr(ctx)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.req_f32(ctx)?);
        }
        Ok(out)
    }

    pub fn req_vec_usize(&self, ctx: &str) -> Result<Vec<usize>> {
        let arr = self.req_arr(ctx)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.req_usize(ctx)?);
        }
        Ok(out)
    }

    pub fn req_vec_u32(&self, ctx: &str) -> Result<Vec<u32>> {
        let arr = self.req_arr(ctx)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.req_u32(ctx)?);
        }
        Ok(out)
    }

    pub fn req_vec_string(&self, ctx: &str) -> Result<Vec<String>> {
        let arr = self.req_arr(ctx)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.req_str(ctx)?.to_string());
        }
        Ok(out)
    }

    #[inline(never)]
    pub fn reject_unknown(&self, allowed: &[&str], ctx: &str) -> Result<()> {
        for (k, _) in self.req_obj(ctx)? {
            if !allowed.contains(&k.as_str()) {
                return Err(json_err("unknown field in ", ctx));
            }
        }
        Ok(())
    }
}

/// Compact, zero-monomorphization JSON writer that avoids `core::fmt::float` (`dragon`).
pub struct JsonOut {
    buf: String,
    need_comma: Vec<bool>,
}

impl Default for JsonOut {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonOut {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(256),
            need_comma: Vec::with_capacity(8),
        }
    }

    fn before_item(&mut self) {
        if let Some(flag) = self.need_comma.last_mut() {
            if *flag {
                self.buf.push(',');
            }
            *flag = true;
        }
    }

    pub fn begin_obj(&mut self) {
        self.before_item();
        self.buf.push('{');
        self.need_comma.push(false);
    }

    pub fn end_obj(&mut self) {
        self.need_comma.pop();
        self.buf.push('}');
    }

    pub fn begin_arr(&mut self) {
        self.before_item();
        self.buf.push('[');
        self.need_comma.push(false);
    }

    pub fn end_arr(&mut self) {
        self.need_comma.pop();
        self.buf.push(']');
    }

    pub fn key(&mut self, k: &str) {
        self.before_item();
        write_escaped_str(&mut self.buf, k);
        self.buf.push(':');
        if let Some(flag) = self.need_comma.last_mut() {
            *flag = false;
        }
    }

    pub fn usize_key(&mut self, n: usize) {
        self.before_item();
        self.buf.push('"');
        write_u64(&mut self.buf, n as u64);
        self.buf.push_str("\":");
        if let Some(flag) = self.need_comma.last_mut() {
            *flag = false;
        }
    }

    pub fn null_val(&mut self) {
        self.before_item();
        self.buf.push_str("null");
    }

    pub fn bool_val(&mut self, b: bool) {
        self.before_item();
        self.buf.push_str(if b { "true" } else { "false" });
    }

    pub fn usize_val(&mut self, n: usize) {
        self.before_item();
        write_u64(&mut self.buf, n as u64);
    }

    pub fn u32_val(&mut self, n: u32) {
        self.before_item();
        write_u64(&mut self.buf, u64::from(n));
    }

    pub fn u8_val(&mut self, n: u8) {
        self.before_item();
        write_u64(&mut self.buf, u64::from(n));
    }

    pub fn f32_val(&mut self, v: f32) {
        self.before_item();
        write_f32_compact(&mut self.buf, v);
    }

    pub fn str_val(&mut self, s: &str) {
        self.before_item();
        write_escaped_str(&mut self.buf, s);
    }

    #[inline(never)]
    pub fn kv_str(&mut self, k: &str, s: &str) {
        self.key(k);
        self.str_val(s);
    }

    #[inline(never)]
    pub fn kv_usize(&mut self, k: &str, n: usize) {
        self.key(k);
        self.usize_val(n);
    }

    #[inline(never)]
    pub fn kv_f32(&mut self, k: &str, v: f32) {
        self.key(k);
        self.f32_val(v);
    }

    #[inline(never)]
    pub fn kv_bool(&mut self, k: &str, b: bool) {
        self.key(k);
        self.bool_val(b);
    }

    #[inline(never)]
    pub fn kv_opt_str(&mut self, k: &str, s: Option<&str>) {
        if let Some(val) = s {
            self.kv_str(k, val);
        }
    }

    #[inline(never)]
    pub fn kv_opt_usize(&mut self, k: &str, n: Option<usize>) {
        if let Some(val) = n {
            self.kv_usize(k, val);
        }
    }

    #[inline(never)]
    pub fn usize_arr(&mut self, items: &[usize]) {
        self.begin_arr();
        for &n in items {
            self.usize_val(n);
        }
        self.end_arr();
    }

    #[inline(never)]
    pub fn f32_arr(&mut self, items: &[f32]) {
        self.begin_arr();
        for &v in items {
            self.f32_val(v);
        }
        self.end_arr();
    }

    #[inline(never)]
    pub fn str_arr(&mut self, items: &[String]) {
        self.begin_arr();
        for s in items {
            self.str_val(s);
        }
        self.end_arr();
    }

    #[must_use]
    pub fn finish(self) -> String {
        self.buf
    }
}

fn write_u64(buf: &mut String, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = 20usize;
    if n == 0 {
        buf.push('0');
        return;
    }
    while n > 0 {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if let Ok(s) = std::str::from_utf8(&tmp[i..]) {
        buf.push_str(s);
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn write_f32_compact(buf: &mut String, v: f32) {
    if !v.is_finite() {
        buf.push_str("null");
        return;
    }
    if v == 0.0 {
        buf.push('0');
        return;
    }
    let neg = v < 0.0;
    let abs = f64::from(v.abs());
    if neg {
        buf.push('-');
    }
    // Exact integer fast path
    if abs < 1e15 && abs.fract() == 0.0 {
        write_u64(buf, abs as u64);
        return;
    }
    // Fixed 6-decimal rounding for normal ranges (avoids pulling core::fmt::float dragon tables).
    if (1e-5..1e11).contains(&abs) {
        let scaled = (abs * 1_000_000.0 + 0.5) as u64;
        let whole = scaled / 1_000_000;
        let mut frac = scaled % 1_000_000;
        write_u64(buf, whole);
        if frac > 0 {
            buf.push('.');
            let mut digits = [b'0'; 6];
            for i in (0..6).rev() {
                digits[i] = b'0' + (frac % 10) as u8;
                frac /= 10;
            }
            let mut end = 6;
            while end > 1 && digits[end - 1] == b'0' {
                end -= 1;
            }
            if let Ok(s) = std::str::from_utf8(&digits[..end]) {
                buf.push_str(s);
            }
        }
        return;
    }
    // Scientific notation fallback for very small/large values.
    let mut exp = 0i32;
    let mut m = abs;
    while m >= 10.0 {
        m *= 0.1;
        exp += 1;
    }
    while m < 1.0 && exp > -45 {
        m *= 10.0;
        exp -= 1;
    }
    let scaled = (m * 100_000.0 + 0.5) as u64;
    let whole = scaled / 100_000;
    let mut frac = scaled % 100_000;
    write_u64(buf, whole);
    if frac > 0 {
        buf.push('.');
        let mut digits = [b'0'; 5];
        for i in (0..5).rev() {
            digits[i] = b'0' + (frac % 10) as u8;
            frac /= 10;
        }
        let mut end = 5;
        while end > 1 && digits[end - 1] == b'0' {
            end -= 1;
        }
        if let Ok(s) = std::str::from_utf8(&digits[..end]) {
            buf.push_str(s);
        }
    }
    buf.push('e');
    if exp < 0 {
        buf.push('-');
        write_u64(buf, exp.unsigned_abs().into());
    } else {
        write_u64(buf, exp.unsigned_abs().into());
    }
}

fn write_escaped_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let b = c as u32;
                let hex = b"0123456789abcdef";
                buf.push_str("\\u00");
                buf.push(hex[((b >> 4) & 0xF) as usize] as char);
                buf.push(hex[(b & 0xF) as usize] as char);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_objects_arrays_escapes_surrogates_and_numbers() {
        let v =
            parse(r#"{"a":1,"b":-2.5e1,"c":[true,false,null,"hi\n\u0041\uD83D\uDE00"]}"#).unwrap();
        assert_eq!(v.get("a").and_then(JsonVal::as_usize), Some(1));
        assert!((v.get("b").and_then(JsonVal::as_f32).unwrap() + 25.0).abs() < 1e-6);
        let arr = v.get("c").and_then(JsonVal::as_arr).unwrap();
        assert_eq!(arr[0].as_bool(), Some(true));
        assert_eq!(arr[1].as_bool(), Some(false));
        assert!(arr[2].is_null());
        assert_eq!(arr[3].as_str(), Some("hi\nA\u{1F600}"));
        assert!(parse(r#"{"a":1} extra"#).is_err());
    }

    #[test]
    fn writes_compact_json_and_floats() {
        let mut w = JsonOut::new();
        w.begin_obj();
        w.key("ok");
        w.bool_val(true);
        w.key("nums");
        w.begin_arr();
        w.f32_val(0.0);
        w.f32_val(1.5);
        w.f32_val(-0.25);
        w.f32_val(42.0);
        w.end_arr();
        w.key("s");
        w.str_val("a\"b\nc");
        w.end_obj();
        let s = w.finish();
        assert_eq!(s, r#"{"ok":true,"nums":[0,1.5,-0.25,42],"s":"a\"b\nc"}"#);
    }
}
