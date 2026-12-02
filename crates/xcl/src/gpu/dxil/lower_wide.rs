//! VALU lowering of 16-bit, 64-bit and packed operations and relative moves
//! (port of `recomp/emit.rs` `valu16` / `valu64` / `valu_pk` / `movrel`).

use super::lower::{err, Dst, LResult, Lw, Mods, VAR_VGPR};
use super::lower_valu::Src;
use super::module::{BinOp, CastOp, Pred, Value};
use super::ops::{Binary, FUnary, Tertiary};
use super::ops_core::op;
use super::shader::Feature;
use crate::gpu::rdna2::{self, Decoded, Operand, Variant};

impl Lw {
    fn hsel(&mut self, s: Value, hi: bool) -> Value {
        if hi {
            self.lshrc(s, 16)
        } else {
            self.andc(s, 0xFFFF)
        }
    }
    /// sign-extended 16-bit value
    pub fn sx16(&mut self, h: Value) -> Value {
        let x = self.shlc(h, 16);
        self.ashrc(x, 16)
    }

    pub fn valu_pk(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        if d.variant != Variant::Plain {
            return err(d, "VOP3P SDWA/DPP");
        }
        let (outs, ins) = Self::ops(d);
        let vop3p = d.enc.name == "ENC_VOP3P";
        let fv = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (sel, sel_hi) = if vop3p { (fv("OP_SEL"), fv("OP_SEL_HI") | fv("OP_SEL_HI_2") << 2) } else { (0, 0b111) };
        let (neg, neg_hi) = if vop3p { (fv("NEG"), fv("NEG_HI")) } else { (0, 0) };
        let clamp = vop3p && fv("CLAMP") == 1;
        let mut u: Vec<Value> = self.sources(d, &ins, name.ends_with("_f16"))?.into_iter().map(Src::w).collect();
        if name == "v_dot2_f32_f16" {
            // SRC2 is the f32 accumulator: an inline float constant there is binary32
            if let Some(o) = ins.get(2) {
                u[2] = self.read(d, o, false).ok_or_else(|| format!("{}: op", rdna2::format(d)))?;
            }
        }
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let z = self.c(0);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => z,
        };
        let src = |i: usize| u.get(i).copied().unwrap_or(z);
        let h = |s: &mut Self, i: usize, hi: bool| -> Value {
            let x = src(i);
            let pick = (if hi { sel_hi } else { sel }) >> i & 1 == 1;
            s.hsel(x, pick)
        };
        let fh = |s: &mut Self, i: usize, hi: bool| -> Value {
            let x = h(s, i, hi);
            let v = s.s.f16_to_f32(x);
            if (if hi { neg_hi } else { neg }) >> i & 1 == 1 {
                s.fneg(v)
            } else {
                v
            }
        };
        let si = |s: &mut Self, i: usize, hi: bool| {
            let x = h(s, i, hi);
            s.sx16(x)
        };
        let fr = |s: &mut Self, e: Value| {
            let e = if clamp { s.un(op::SATURATE, e) } else { e };
            // The product of two binary16 operands fits exactly in binary32.
            if name == "v_pk_mul_f16" {
                s.to_f16_rounded(e)
            } else {
                s.to_f16(e)
            }
        };
        let dot: Option<Value> = match name {
            "v_dot2_f32_f16" | "v_dot2c_f32_f16" => {
                let c = if name == "v_dot2_f32_f16" {
                    let c = self.f(src(2));
                    // SRC2 is f32: its NEG_HI bit is ABS (applied before NEG), as in v_fma_mix*
                    let c = if neg_hi >> 2 & 1 == 1 { self.fabs(c) } else { c };
                    if neg >> 2 & 1 == 1 {
                        self.fneg(c)
                    } else {
                        c
                    }
                } else {
                    self.f(cur)
                };
                let (a0, b0) = (fh(self, 0, false), fh(self, 1, false));
                let inner = self.fmad(a0, b0, c);
                let (a1, b1) = (fh(self, 0, true), fh(self, 1, true));
                let e = self.fmad(a1, b1, inner);
                let e = if clamp && name == "v_dot2_f32_f16" { self.un(op::SATURATE, e) } else { e };
                Some(self.bits(e))
            }
            "v_dot4c_i32_i8" => Some(self.dot_n(src(0), src(1), cur, 8, true, false)),
            "v_dot2_i32_i16" => {
                let (a0, b0, a1, b1) = (si(self, 0, false), si(self, 1, false), si(self, 0, true), si(self, 1, true));
                let p = self.mul(a0, b0);
                let q = self.mul(a1, b1);
                Some(self.dot_sum(&[p, q], src(2), true, clamp))
            }
            "v_dot2_u32_u16" => {
                let (a0, b0, a1, b1) = (h(self, 0, false), h(self, 1, false), h(self, 0, true), h(self, 1, true));
                let p = self.mul(a0, b0);
                let q = self.mul(a1, b1);
                Some(self.dot_sum(&[p, q], src(2), false, clamp))
            }
            "v_dot4_u32_u8" => Some(self.dot_n(src(0), src(1), src(2), 8, false, clamp)),
            "v_dot4_i32_i8" => Some(self.dot_n(src(0), src(1), src(2), 8, true, clamp)),
            "v_dot8_u32_u4" if !clamp => {
                let (a, b, c) = (src(0), src(1), src(2));
                let a_lo = self.andc(a, 0x0F0F_0F0F);
                let b_lo = self.andc(b, 0x0F0F_0F0F);
                let a_hi = self.lshrc(a, 4);
                let a_hi = self.andc(a_hi, 0x0F0F_0F0F);
                let b_hi = self.lshrc(b, 4);
                let b_hi = self.andc(b_hi, 0x0F0F_0F0F);
                let t = self.s.dot4_add_u8_packed(c, a_lo, b_lo);
                Some(self.s.dot4_add_u8_packed(t, a_hi, b_hi))
            }
            "v_dot8_u32_u4" => Some(self.dot_n(src(0), src(1), src(2), 4, false, clamp)),
            "v_dot8_i32_i4" => Some(self.dot_n(src(0), src(1), src(2), 4, true, clamp)),
            _ => None,
        };
        if let Some(e) = dot {
            self.write32(&dst, e);
            return Ok(());
        }
        let mut halves = [z, z];
        for (k, hi) in [false, true].into_iter().enumerate() {
            let (a, b, c) = (h(self, 0, hi), h(self, 1, hi), h(self, 2, hi));
            let v = match name {
                "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_min_f16" | "v_pk_max_f16" => {
                    let (x, y) = (fh(self, 0, hi), fh(self, 1, hi));
                    let e = match name {
                        "v_pk_add_f16" => self.fadd(x, y),
                        "v_pk_mul_f16" => self.fmul(x, y),
                        "v_pk_min_f16" => self.fmin(x, y),
                        _ => self.fmax(x, y),
                    };
                    fr(self, e)
                }
                "v_pk_fma_f16" => {
                    let (x, y, w) = (fh(self, 0, hi), fh(self, 1, hi), fh(self, 2, hi));
                    let e = self.fmad(x, y, w);
                    fr(self, e)
                }
                "v_pk_fmac_f16" => {
                    let (x, y) = (fh(self, 0, hi), fh(self, 1, hi));
                    let ch = self.hsel(cur, hi);
                    let w = self.s.f16_to_f32(ch);
                    let e = self.fmad(x, y, w);
                    fr(self, e)
                }
                // clamp: saturate to the 16-bit range (computed exactly in 32 bits)
                "v_pk_add_u16" | "v_pk_sub_u16" | "v_pk_mad_u16" if clamp => {
                    let t = match name {
                        "v_pk_add_u16" => self.add(a, b),
                        "v_pk_sub_u16" => self.sub(a, b),
                        _ => {
                            let t = self.mul(a, b);
                            self.add(t, c)
                        }
                    };
                    let t = if name == "v_pk_sub_u16" {
                        let under = self.cmp(Pred::ULt, a, b);
                        self.selc(under, 0, t)
                    } else {
                        t
                    };
                    let k = self.c(0xFFFF);
                    self.umin(t, k)
                }
                "v_pk_add_i16" | "v_pk_sub_i16" | "v_pk_mad_i16" if clamp => {
                    let (x, y) = (si(self, 0, hi), si(self, 1, hi));
                    let t = match name {
                        "v_pk_add_i16" => self.add(x, y),
                        "v_pk_sub_i16" => self.sub(x, y),
                        _ => {
                            let w = si(self, 2, hi);
                            let t = self.mul(x, y);
                            self.add(t, w)
                        }
                    };
                    // Select between 16-bit patterns instead of masking `IMax(IMin(t, 0x7FFF), -32768)`:
                    // NVIDIA Ampere drivers (610.88 / 616.56) drop the `& 0xFFFF` after `IMax(IMin(...))`,
                    // leaving a sign-extended negative low half (`0xFFFF_xxxx`) that clobbers bits [31:16].
                    let gt = self.cmpc(Pred::SGt, t, 0x7FFF);
                    let lt = self.cmpc(Pred::SLt, t, 0xFFFF_8000);
                    let low = self.andc(t, 0xFFFF);
                    let r = self.selc(gt, 0x7FFF, low);
                    self.selc(lt, 0x8000, r)
                }
                "v_pk_add_u16" | "v_pk_add_i16" => {
                    let t = self.add(a, b);
                    self.andc(t, 0xFFFF)
                }
                "v_pk_sub_u16" | "v_pk_sub_i16" => {
                    let t = self.sub(a, b);
                    self.andc(t, 0xFFFF)
                }
                "v_pk_mul_lo_u16" => {
                    let t = self.mul(a, b);
                    self.andc(t, 0xFFFF)
                }
                "v_pk_mad_u16" | "v_pk_mad_i16" => {
                    let t = self.mul(a, b);
                    let t = self.add(t, c);
                    self.andc(t, 0xFFFF)
                }
                "v_pk_lshlrev_b16" => {
                    let s = self.andc(a, 15);
                    let t = self.bin(BinOp::Shl, b, s);
                    self.andc(t, 0xFFFF)
                }
                "v_pk_lshrrev_b16" => {
                    let s = self.andc(a, 15);
                    self.bin(BinOp::LShr, b, s)
                }
                "v_pk_ashrrev_i16" => {
                    let x = si(self, 1, hi);
                    let s = self.andc(a, 15);
                    let t = self.bin(BinOp::AShr, x, s);
                    self.andc(t, 0xFFFF)
                }
                "v_pk_max_u16" => self.umax(a, b),
                "v_pk_min_u16" => self.umin(a, b),
                "v_pk_max_i16" | "v_pk_min_i16" => {
                    let (x, y) = (si(self, 0, hi), si(self, 1, hi));
                    let t = if name == "v_pk_max_i16" { self.imax(x, y) } else { self.imin(x, y) };
                    self.andc(t, 0xFFFF)
                }
                _ => return err(d, "VOP3P"),
            };
            halves[k] = v;
        }
        let hi = self.shlc(halves[1], 16);
        let r = self.or(halves[0], hi);
        self.write32(&dst, r);
        Ok(())
    }

    /// dot4_u8 / dot4_i8 / dot8_u4 / dot8_i4: c + Σ a[i]·b[i] over `bits`-wide fields.
    /// `clamp`: the sum saturates to the 32-bit range.
    fn dot_n(&mut self, a: Value, b: Value, c: Value, bits: u32, signed: bool, clamp: bool) -> Value {
        let mut prods = Vec::new();
        let mut i = 0;
        while i < 32 {
            let (x, y) = if signed {
                let x = self.shlc(a, 32 - bits - i);
                let x = self.ashrc(x, 32 - bits);
                let y = self.shlc(b, 32 - bits - i);
                let y = self.ashrc(y, 32 - bits);
                (x, y)
            } else {
                let x = self.lshrc(a, i);
                let x = self.andc(x, (1 << bits) - 1);
                let y = self.lshrc(b, i);
                let y = self.andc(y, (1 << bits) - 1);
                (x, y)
            };
            prods.push(self.mul(x, y));
            i += bits;
        }
        self.dot_sum(&prods, c, signed, clamp)
    }

    /// c + Σ products (each exact in 32 bits); `clamp`: in 64 bits, saturated to 32.
    fn dot_sum(&mut self, prods: &[Value], c: Value, signed: bool, clamp: bool) -> Value {
        if !clamp {
            return prods.iter().fold(c, |r, &p| self.add(r, p));
        }
        let ext = |s: &mut Self, v: Value| if signed { s.sext64(v) } else { s.zext64(v) };
        let mut r = ext(self, c);
        for &p in prods {
            let p = ext(self, p);
            r = self.add(r, p);
        }
        if signed {
            self.sat_i32(r)
        } else {
            let k = self.c64(0xFFFF_FFFF);
            let r = self.umin(r, k);
            self.trunc32(r)
        }
    }

    /// The highest VGPR the program names (relative moves index up to it).
    fn top_vgpr(&self) -> u64 {
        let touched = self.init.touched.iter().filter(|&&v| (VAR_VGPR..VAR_VGPR + 256).contains(&v)).map(|&v| (v - VAR_VGPR) as u64).max().unwrap_or(0);
        touched.max(self.max_vgpr)
    }

    pub fn movrel(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        if d.variant != Variant::Plain {
            return err(d, "movrel SDWA/DPP");
        }
        let src_code = Self::fv(d, "SRC0");
        let vdst = Self::fv(d, "VDST");
        let m0 = self.sreg(124);
        let m0_lo = self.andc(m0, 0xFF);
        let top = self.top_vgpr().max(vdst).max(src_code.saturating_sub(256));
        let (rd_idx, wr_idx) = match name {
            "v_movrels_b32" => (Some(self.andc(m0, 0xFF)), None),
            "v_movreld_b32" => (None, Some(self.andc(m0, 0xFF))),
            "v_movrelsd_b32" => {
                let m = self.andc(m0, 0xFF);
                (Some(m), Some(m))
            }
            "v_movrelsd_2_b32" => {
                let w = self.lshrc(m0, 16);
                let w = self.andc(w, 0xFF);
                (Some(m0_lo), Some(w))
            }
            _ => return err(d, "movrel"),
        };
        let value = match rd_idx {
            Some(idx) => {
                if src_code < 256 {
                    return err(d, "movrels: the source is not a VGPR");
                }
                let base = src_code - 256;
                if let Some(k) = self.s.m.const_u64(idx) {
                    if base + k <= top {
                        self.vreg(base + k)
                    } else {
                        self.c(0)
                    }
                } else {
                    let lim = top.saturating_sub(base).min(self.value_upper_bound(idx) as u64);
                    let mut v = self.c(0);
                    for k in 0..=lim {
                        let r = self.vreg(base + k);
                        let is = self.cmpc(Pred::Eq, idx, k as u32);
                        v = self.sel(is, r, v);
                    }
                    v
                }
            }
            None => self.code32(src_code, d.literal, false).ok_or_else(|| format!("{}: op", rdna2::format(d)))?,
        };
        let a = self.act();
        match wr_idx {
            Some(idx) => {
                if let Some(k) = self.s.m.const_u64(idx) {
                    if vdst + k <= top {
                        let old = self.vreg(vdst + k);
                        let v = self.sel(a, value, old);
                        self.wr(VAR_VGPR + (vdst + k) as u32, v);
                    }
                } else {
                    let lim = top.saturating_sub(vdst).min(self.value_upper_bound(idx) as u64);
                    for k in 0..=lim {
                        let is = self.cmpc(Pred::Eq, idx, k as u32);
                        let c = self.land(a, is);
                        let old = self.vreg(vdst + k);
                        let v = self.sel(c, value, old);
                        self.wr(VAR_VGPR + (vdst + k) as u32, v);
                    }
                }
            }
            None => {
                let old = self.vreg(vdst);
                let v = self.sel(a, value, old);
                self.wr(VAR_VGPR + vdst as u32, v);
            }
        }
        Ok(())
    }

    pub fn swaprel(&mut self, d: &Decoded) -> LResult<()> {
        if d.variant != Variant::Plain {
            return err(d, "swaprel SDWA/DPP");
        }
        let vdst = Self::fv(d, "VDST");
        let src_code = Self::fv(d, "SRC0");
        if src_code < 256 {
            return err(d, "swaprel: the source is not a VGPR");
        }
        let base = src_code - 256;
        let top = self.top_vgpr().max(vdst).max(base);
        let m0 = self.sreg(124);
        let m0_lo = self.andc(m0, 0xFF);
        let a = self.act();
        let td = self.vreg(vdst);
        if let Some(k) = self.s.m.const_u64(m0_lo) {
            let ts = if base + k <= top { self.vreg(base + k) } else { self.c(0) };
            let nv = self.sel(a, ts, td);
            self.wr(VAR_VGPR + vdst as u32, nv);
            if base + k <= top {
                let old = self.vreg(base + k);
                let v = self.sel(a, td, old);
                self.wr(VAR_VGPR + (base + k) as u32, v);
            }
            return Ok(());
        }
        let lim = top.saturating_sub(base).min(self.value_upper_bound(m0_lo) as u64);
        let mut ts = self.c(0);
        for k in 0..=lim {
            let r = self.vreg(base + k);
            let is = self.cmpc(Pred::Eq, m0_lo, k as u32);
            ts = self.sel(is, r, ts);
        }
        let nv = self.sel(a, ts, td);
        self.wr(VAR_VGPR + vdst as u32, nv);
        for k in 0..=lim {
            let is = self.cmpc(Pred::Eq, m0_lo, k as u32);
            let c = self.land(a, is);
            let old = self.vreg(base + k);
            let v = self.sel(c, td, old);
            self.wr(VAR_VGPR + (base + k) as u32, v);
        }
        Ok(())
    }

    pub fn valu16(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let (outs, ins) = Self::ops(d);
        let m = Self::mods(d);
        let src_f16 = name.contains("f16") && !matches!(name, "v_cvt_f16_u16" | "v_cvt_f16_i16");
        let u: Vec<Value> = self.sources(d, &ins, src_f16)?.into_iter().map(Src::w).collect();
        let plain = d.variant == Variant::Plain;
        let z = self.c(0);
        let half = |s: &mut Self, i: usize| -> Value {
            let x = u.get(i).copied().unwrap_or(z);
            s.hsel(x, plain && m.opsel >> i & 1 == 1)
        };
        let fh = |s: &mut Self, i: usize| -> Value {
            let x = half(s, i);
            let mut v = s.s.f16_to_f32(x);
            if m.abs[i.min(2)] {
                v = s.fabs(v);
            }
            if m.neg[i.min(2)] {
                v = s.fneg(v);
            }
            v
        };
        let hb = |s: &mut Self, i: usize| -> Value {
            let mut x = half(s, i);
            if m.abs[i.min(2)] {
                x = s.andc(x, 0x7FFF);
            }
            if m.neg[i.min(2)] {
                let k = s.c(0x8000);
                x = s.xor(x, k);
            }
            x
        };
        let si = |s: &mut Self, i: usize| {
            let x = half(s, i);
            s.sx16(x)
        };
        let fr = |s: &mut Self, e: Value| -> Value {
            let mut v = match m.omod {
                1 => {
                    let k = s.fc(2.0);
                    s.fmul(e, k)
                }
                2 => {
                    let k = s.fc(4.0);
                    s.fmul(e, k)
                }
                3 => {
                    let k = s.fc(0.5);
                    s.fmul(e, k)
                }
                _ => e,
            };
            if m.clamp {
                v = s.un(op::SATURATE, v);
            }
            if name == "v_mul_f16" {
                s.to_f16_rounded(v)
            } else {
                s.to_f16(v)
            }
        };
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => z,
        };
        let curh = self.hsel(cur, plain && m.opsel >> 3 & 1 == 1);
        let (a, b, c) = (half(self, 0), half(self, 1), half(self, 2));
        macro_rules! f1 {
            ($f:expr) => {{
                let x = fh(self, 0);
                let e = $f(self, x);
                fr(self, e)
            }};
        }
        macro_rules! f2 {
            ($f:expr) => {{
                let x = fh(self, 0);
                let y = fh(self, 1);
                let e = $f(self, x, y);
                fr(self, e)
            }};
        }
        macro_rules! f3 {
            ($f:expr) => {{
                let x = fh(self, 0);
                let y = fh(self, 1);
                let w = fh(self, 2);
                let e = $f(self, x, y, w);
                fr(self, e)
            }};
        }
        let r: Value = match name {
            "v_add_f16" => f2!(|s: &mut Self, x, y| s.fadd(x, y)),
            "v_sub_f16" => f2!(|s: &mut Self, x, y| s.fsub(x, y)),
            "v_subrev_f16" => f2!(|s: &mut Self, x, y| s.fsub(y, x)),
            "v_mul_f16" => f2!(|s: &mut Self, x, y| s.fmul(x, y)),
            "v_min_f16" => f2!(|s: &mut Self, x, y| s.fmin(x, y)),
            "v_max_f16" => f2!(|s: &mut Self, x, y| s.fmax(x, y)),
            "v_fma_f16" => f3!(|s: &mut Self, x, y, w| s.fmad(x, y, w)),
            "v_med3_f16" => f3!(|s: &mut Self, x, y, w| s.med3f(x, y, w)),
            "v_div_fixup_f16" => f3!(|s: &mut Self, x, y, w| s.div_fixup(x, y, w)),
            "v_min3_f16" => f3!(|s: &mut Self, x, y, w| {
                let t = s.fmin(x, y);
                s.fmin(t, w)
            }),
            "v_max3_f16" => f3!(|s: &mut Self, x, y, w| {
                let t = s.fmax(x, y);
                s.fmax(t, w)
            }),
            "v_med3_u16" => {
                let (x, y) = (self.umin(a, b), self.umax(a, b));
                let y = self.umin(y, c);
                self.umax(x, y)
            }
            "v_min3_u16" => {
                let t = self.umin(a, b);
                self.umin(t, c)
            }
            "v_max3_u16" => {
                let t = self.umax(a, b);
                self.umax(t, c)
            }
            "v_med3_i16" | "v_min3_i16" | "v_max3_i16" => {
                let (x, y, w) = (si(self, 0), si(self, 1), si(self, 2));
                let t = match name {
                    "v_med3_i16" => {
                        let (p, q) = (self.imin(x, y), self.imax(x, y));
                        let q = self.imin(q, w);
                        self.imax(p, q)
                    }
                    "v_min3_i16" => {
                        let t = self.imin(x, y);
                        self.imin(t, w)
                    }
                    _ => {
                        let t = self.imax(x, y);
                        self.imax(t, w)
                    }
                };
                self.andc(t, 0xFFFF)
            }
            "v_frexp_mant_f16" => f1!(|s: &mut Self, x| s.frexp_mant(x)),
            "v_frexp_exp_i16_f16" => {
                let x = fh(self, 0);
                let e = self.frexp_exp(x);
                self.andc(e, 0xFFFF)
            }
            "v_mad_f16" => {
                let (x, y, w) = (fh(self, 0), fh(self, 1), fh(self, 2));
                let p = self.fmul(x, y);
                let ph = self.to_f16_rounded(p);
                let p16 = self.s.f16_to_f32(ph);
                let e = self.fadd(p16, w);
                fr(self, e)
            }
            "v_fmac_f16" => {
                let (x, y) = (fh(self, 0), fh(self, 1));
                let w = self.s.f16_to_f32(curh);
                let e = self.fmad(x, y, w);
                fr(self, e)
            }
            "v_fmamk_f16" => {
                let (x, w) = (fh(self, 0), fh(self, 2));
                let k = self.andc(u[1], 0xFFFF);
                let k = self.s.f16_to_f32(k);
                let e = self.fmad(x, k, w);
                fr(self, e)
            }
            "v_fmaak_f16" => {
                let (x, y) = (fh(self, 0), fh(self, 1));
                let k = self.andc(u[2], 0xFFFF);
                let k = self.s.f16_to_f32(k);
                let e = self.fmad(x, y, k);
                fr(self, e)
            }
            "v_ldexp_f16" => {
                // exact on the bits, like v_ldexp_f32: x * exp2(n) gives NaN for 0 * inf and inf * 0
                let x = fh(self, 0);
                let n = si(self, 1);
                let e = self.ldexp_f(x, n);
                fr(self, e)
            }
            "v_rcp_f16" => f1!(|s: &mut Self, x| {
                let one = s.fc(1.0);
                s.fdiv(one, x)
            }),
            "v_rsq_f16" => f1!(|s: &mut Self, x| s.un(op::RSQRT, x)),
            "v_sqrt_f16" => f1!(|s: &mut Self, x| s.un(op::SQRT, x)),
            "v_log_f16" => f1!(|s: &mut Self, x| s.un(op::LOG, x)),
            "v_exp_f16" => f1!(|s: &mut Self, x| s.un(op::EXP, x)),
            "v_sin_f16" | "v_cos_f16" => {
                let x = fh(self, 0);
                let k = self.fc(6.283_185_3);
                let x = self.fmul(x, k);
                let e = self.un(if name == "v_sin_f16" { op::SIN } else { op::COS }, x);
                fr(self, e)
            }
            // fract_f clamps below 1.0 in binary32, but 1 - 2^-24 narrows to 1.0 in binary16 by
            // nearest even: keep the binary16 result below 1.0 too (0x3BFF), as `recomp/emit.rs`
            // does (#655)
            "v_fract_f16" if m.omod == 0 => {
                let h = f1!(|s: &mut Self, x| s.fract_f(x));
                let one = self.cmpc(Pred::Eq, h, 0x3C00);
                self.selc(one, 0x3BFF, h)
            }
            "v_fract_f16" => f1!(|s: &mut Self, x| s.fract_f(x)),
            "v_floor_f16" => f1!(|s: &mut Self, x| s.un(op::ROUND_NI, x)),
            "v_ceil_f16" => f1!(|s: &mut Self, x| s.un(op::ROUND_PI, x)),
            "v_trunc_f16" => f1!(|s: &mut Self, x| s.un(op::ROUND_Z, x)),
            "v_rndne_f16" => f1!(|s: &mut Self, x| s.un(op::ROUND_NE, x)),
            "v_cvt_f16_u16" => {
                let e = self.uitof(a);
                fr(self, e)
            }
            "v_cvt_f16_i16" => {
                let x = si(self, 0);
                let e = self.sitof(x);
                fr(self, e)
            }
            "v_cvt_u16_f16" => {
                let x = fh(self, 0);
                let v = self.cvt_u32(x);
                let big = self.cmpc(Pred::UGt, v, 0xFFFF);
                self.selc(big, 0xFFFF, v)
            }
            "v_cvt_i16_f16" => {
                let x = fh(self, 0);
                let v = self.cvt_i32(x);
                let lo = self.c(-32768i32 as u32);
                let hi = self.c(32767);
                let v = self.imax(v, lo);
                let v = self.imin(v, hi);
                self.andc(v, 0xFFFF)
            }
            "v_cvt_norm_u16_f16" => {
                let x = hb(self, 0);
                self.cvt_norm_u16_f16(x)
            }
            "v_cvt_norm_i16_f16" => {
                let x = hb(self, 0);
                self.cvt_norm_i16_f16(x)
            }
            // clamp: saturate to the 16-bit range (computed exactly in 32 bits)
            "v_add_nc_u16" | "v_add_u16" | "v_sub_nc_u16" | "v_sub_u16" | "v_subrev_nc_u16" | "v_subrev_u16" | "v_mad_u16" if m.clamp => {
                match name {
                    "v_sub_nc_u16" | "v_sub_u16" => { let (t, u) = (self.sub(a, b), self.cmp(Pred::ULt, a, b)); self.selc(u, 0, t) }
                    "v_subrev_nc_u16" | "v_subrev_u16" => { let (t, u) = (self.sub(b, a), self.cmp(Pred::ULt, b, a)); self.selc(u, 0, t) }
                    _ => {
                        let t = if name == "v_mad_u16" { let p = self.mul(a, b); self.add(p, c) } else { self.add(a, b) };
                        let k = self.c(0xFFFF);
                        self.umin(t, k)
                    }
                }
            }
            "v_add_nc_i16" | "v_sub_nc_i16" | "v_mad_i16" if m.clamp => {
                let (x, y) = (si(self, 0), si(self, 1));
                let t = match name {
                    "v_add_nc_i16" => self.add(x, y),
                    "v_sub_nc_i16" => self.sub(x, y),
                    _ => { let w = si(self, 2); let p = self.mul(x, y); self.add(p, w) }
                };
                // Avoid `IMax(IMin(t, 0x7FFF), -32768) & 0xFFFF`: older NVIDIA Ampere drivers
                // miscompile the post-clamp mask and leak `0xFFFF` into bits [31:16] on negative
                // results when OR'd into the preserved high half.
                let hi = self.cmpc(Pred::SGt, t, 0x7FFF);
                let lo = self.cmpc(Pred::SLt, t, 0xFFFF_8000);
                let low = self.andc(t, 0xFFFF);
                let r = self.selc(hi, 0x7FFF, low);
                self.selc(lo, 0x8000, r)
            }
            "v_add_nc_u16" | "v_add_u16" | "v_add_nc_i16" => {
                let t = self.add(a, b);
                self.andc(t, 0xFFFF)
            }
            "v_sub_nc_u16" | "v_sub_u16" | "v_sub_nc_i16" => {
                let t = self.sub(a, b);
                self.andc(t, 0xFFFF)
            }
            "v_subrev_nc_u16" | "v_subrev_u16" => {
                let t = self.sub(b, a);
                self.andc(t, 0xFFFF)
            }
            "v_mul_lo_u16" => {
                let t = self.mul(a, b);
                self.andc(t, 0xFFFF)
            }
            "v_lshlrev_b16" => {
                let s = self.andc(a, 15);
                let t = self.bin(BinOp::Shl, b, s);
                self.andc(t, 0xFFFF)
            }
            "v_lshrrev_b16" => {
                let s = self.andc(a, 15);
                self.bin(BinOp::LShr, b, s)
            }
            "v_ashrrev_i16" => {
                let x = si(self, 1);
                let s = self.andc(a, 15);
                let t = self.bin(BinOp::AShr, x, s);
                self.andc(t, 0xFFFF)
            }
            "v_max_u16" => self.umax(a, b),
            "v_min_u16" => self.umin(a, b),
            "v_max_i16" | "v_min_i16" => {
                let (x, y) = (si(self, 0), si(self, 1));
                let t = if name == "v_max_i16" { self.imax(x, y) } else { self.imin(x, y) };
                self.andc(t, 0xFFFF)
            }
            "v_mad_u16" | "v_mad_i16" => {
                let t = self.mul(a, b);
                let t = self.add(t, c);
                self.andc(t, 0xFFFF)
            }
            _ => return err(d, "VALU 16-bit"),
        };
        if d.variant == Variant::Sdwa {
            self.vwrite(d, &dst, r);
        } else {
            let merged = if m.opsel >> 3 & 1 == 1 {
                let l = self.andc(cur, 0xFFFF);
                let h = self.shlc(r, 16);
                self.or(l, h)
            } else {
                let h = self.andc(cur, 0xFFFF_0000);
                self.or(h, r)
            };
            self.vwrite(d, &dst, merged);
        }
        Ok(())
    }

    /// `f32_to_f16_rm(f, 0)`: binary32 → binary16, round to nearest even (software).
    pub fn f32_to_f16_rne(&mut self, f: Value) -> Value {
        let x = self.bits(f);
        let ax = self.andc(x, 0x7fff_ffff);
        let sign = self.lshrc(x, 16);
        let sign = self.andc(sign, 0x8000);

        // At 0.5, adjacent binary32 values are one binary16 subnormal
        // apart (2^-24). A single round-to-nearest add supplies the
        // subnormal significand, including ties at zero and min normal.
        let magnitude = self.f(ax);
        let bias = self.fc(0.5);
        let biased = self.fadd(magnitude, bias);
        let biased = self.bits(biased);
        let subnormal = self.addc(biased, 0u32.wrapping_sub(0x3f00_0000));

        // Drop 13 significand bits. Adding half an ulp minus one, plus the
        // retained low bit, rounds a tie to even. Rebase the exponent in
        // the same add; a rounded significand carry reaches the exponent.
        let retained = self.lshrc(ax, 13);
        let odd = self.andc(retained, 1);
        let rounded = self.addc(ax, 0xc800_0fff);
        let rounded = self.add(rounded, odd);
        let normal = self.lshrc(rounded, 13);
        let small = self.cmpc(Pred::ULt, ax, 0x3880_0000);
        let finite = self.sel(small, subnormal, normal);

        let nan = self.cmpc(Pred::UGt, ax, 0x7f80_0000);
        let payload = self.andc(retained, 0x01ff);
        let quiet_nan = self.orc(payload, 0x7e00);
        let infinity = self.c(0x7c00);
        let overflow = self.sel(nan, quiet_nan, infinity);
        let large = self.cmpc(Pred::UGe, ax, 0x4780_0000);
        let magnitude = self.sel(large, overflow, finite);
        self.or(sign, magnitude)
    }

    /// `f32_to_f16_rm`: binary32 → binary16 under MODE[3:2] `rm` (0 RNE, 1 +inf, 2 -inf, 3 RTZ).
    pub fn f32_to_f16_rm(&mut self, f: Value, rm: Value) -> Value {
        let nearest = self.f32_to_f16_rne(f);
        if self.s.m.const_u64(rm) == Some(0) {
            return nearest;
        }
        // A directed result is the nearest result or one adjacent binary16 value.
        // Compare unsigned magnitude bits so a flushed binary32 subnormal still
        // rounds to the smallest half when directed away from zero.
        let x = self.bits(f);
        let ax = self.andc(x, 0x7fff_ffff);
        let magnitude = self.andc(nearest, 0x7fff);
        let back = self.s.f16_to_f32(magnitude);
        let back = self.bits(back);
        let low = self.cmp(Pred::ULt, back, ax);
        let high = self.cmp(Pred::UGt, back, ax);
        let negative = self.cmpc(Pred::SLt, x, 0);
        let one = self.c(1);
        let away_mode = self.selc(negative, 2, one);
        let away = self.cmp(Pred::Eq, rm, away_mode);
        let plus = self.u(low);
        let minus = self.u(high);
        let zero = self.c(0);
        let minus = self.sub(zero, minus);
        let step = self.sel(away, plus, minus);
        let finite = self.cmpc(Pred::ULt, ax, 0x7f80_0000);
        let directed = self.nz(rm);
        let adjust = self.land(finite, directed);
        let step = self.sel(adjust, step, zero);
        self.add(nearest, step)
    }

    // ------------------------------------------------------------ 64-bit

    pub fn f64ty(&mut self) -> super::module::Ty {
        self.s.require(Feature::Doubles);
        self.s.m.f64()
    }
    pub fn dc(&mut self, x: f64) -> Value {
        let t = self.f64ty();
        self.s.m.const_float(t, x.to_bits())
    }
    pub fn dbits(&mut self, lo: u32, hi: u32) -> Value {
        let t = self.f64ty();
        self.s.m.const_float(t, (hi as u64) << 32 | lo as u64)
    }
    pub fn mkd(&mut self, lo: Value, hi: Value) -> Value {
        self.s.make_double(lo, hi)
    }

    /// 64-bit integer comparison lowered as 32-bit high/low dword comparisons.
    /// Avoids 64-bit `icmp` instructions, which AMD's D3D12 compiler miscompiles on
    /// RDNA when the two 64-bit operands share a register/dword (e.g. `v[1:2]` vs `v[2:3]`),
    /// and avoids requiring `Feature::Int64Ops` for comparisons alone.
    pub fn cmp64(&mut self, opn: &str, signed: bool, (al, ah): (Value, Value), (bl, bh): (Value, Value)) -> Option<Value> {
        Some(match opn {
            "f" => self.b(false),
            "t" | "tru" => self.b(true),
            "eq" => {
                let he = self.cmp(Pred::Eq, ah, bh);
                let le = self.cmp(Pred::Eq, al, bl);
                self.land(he, le)
            }
            "ne" | "lg" => {
                let hn = self.cmp(Pred::Ne, ah, bh);
                let ln = self.cmp(Pred::Ne, al, bl);
                self.lor(hn, ln)
            }
            "lt" | "le" => {
                let hi = self.cmp(if signed { Pred::SLt } else { Pred::ULt }, ah, bh);
                let he = self.cmp(Pred::Eq, ah, bh);
                let lo = self.cmp(if opn == "lt" { Pred::ULt } else { Pred::ULe }, al, bl);
                let eq_lo = self.land(he, lo);
                self.lor(hi, eq_lo)
            }
            "gt" | "ge" => {
                let hi = self.cmp(if signed { Pred::SGt } else { Pred::UGt }, ah, bh);
                let he = self.cmp(Pred::Eq, ah, bh);
                let lo = self.cmp(if opn == "gt" { Pred::UGt } else { Pred::UGe }, al, bl);
                let eq_lo = self.land(he, lo);
                self.lor(hi, eq_lo)
            }
            _ => return None,
        })
    }

    fn f64_pair(&mut self, pair: (Value, Value), m: &Mods, i: usize) -> Value {
        let mut hi = pair.1;
        if m.abs[i.min(2)] {
            hi = self.andc(hi, 0x7FFF_FFFF);
        }
        if m.neg[i.min(2)] {
            let k = self.c(0x8000_0000);
            hi = self.xor(hi, k);
        }
        self.mkd(pair.0, hi)
    }

    fn vopc64_cond(&mut self, d: &Decoded, opn: &str, ty: &str, a: (Value, Value), b: (Value, Value), m: &Mods) -> LResult<Value> {
        if opn == "class" && ty == "f64" {
            let x = self.f64_pair(a, m, 0);
            let cls = self.fclass64(x);
            let s = self.bin(BinOp::LShr, b.0, cls);
            let s = self.andc(s, 1);
            return Ok(self.nz(s));
        }
        match ty {
            "f64" => {
                let (fa, fb) = (self.f64_pair(a, m, 0), self.f64_pair(b, m, 1));
                self.float_compare(opn, fa, fb).ok_or_else(|| format!("{}: VOPC 64", rdna2::format(d)))
            }
            "u64" | "i64" => self.cmp64(opn, ty == "i64", a, b).ok_or_else(|| format!("{}: VOPC 64", rdna2::format(d))),
            _ => err(d, "VOPC 64"),
        }
    }

    pub fn valu64(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let (outs, ins) = Self::ops(d);
        let m = Self::mods(d);
        if d.variant != Variant::Plain {
            return err(d, "64-bit SDWA/DPP");
        }
        let src_f64 = name.ends_with("_f64");
        let mut lh: Vec<(Value, Value)> = Vec::new();
        for o in &ins {
            if o.size == 64 {
                lh.push(self.read64(d, o, src_f64).ok_or_else(|| format!("{}: op", rdna2::format(d)))?);
            } else {
                let v = self.read(d, o, false).ok_or_else(|| format!("{}: op", rdna2::format(d)))?;
                let z = self.c(0);
                lh.push((v, z));
            }
        }
        let u64v = |s: &mut Self, i: usize| s.pack64(lh[i].0, lh[i].1);
        let f64v = |s: &mut Self, i: usize| s.f64_pair(lh[i], &m, i);
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            let (opn, ty) = rest.rsplit_once('_').ok_or_else(|| format!("{}: VOPC", rdna2::format(d)))?;
            if lh.len() < 2 {
                return err(d, "VOPC 64");
            }
            let dst = if name.starts_with("v_cmpx_") { Dst::S(126) } else { dst };
            // Pixel shaders (#134): quad-read the compare's VGPR operands rather than its
            // predicate result (AMD RDNA2/3/4 amdxc64 crashes on quadOp of values derived
            // from WaveReadLaneAt, e.g. 64-bit v_readfirstlane waterfall loops with v_cmp_eq_u64).
            if self.is_pixel() && self.guard_override.is_none() && opn != "f" {
                if matches!(dst, Dst::Null) && matches!(ty, "f64" | "i64" | "u64") {
                    return Ok(());
                }
                let is_vgpr = |o: &Operand| match o.field {
                    Some("LITERAL") | None => false,
                    Some(f) => {
                        (o.ty.starts_with("OPR_VGPR") && d.enc.field_width(f) <= 8)
                            || (!matches!(o.ty, "OPR_SIMM16" | "OPR_SIMM32") && Self::field(d, f) >= 256)
                    }
                };
                let (a_vgpr, b_vgpr) = if matches!(opn, "t" | "tru") {
                    (false, false)
                } else {
                    (ins.first().is_some_and(|o| is_vgpr(o)), ins.get(1).is_some_and(|o| is_vgpr(o)))
                };
                let (el, eh) = self.exec_mask();
                let qbase = self.andc(self.lane, !3);
                let mut q = self.c(0);
                for p in 0..4u32 {
                    let kp = self.c(p);
                    let qa = if a_vgpr {
                        (self.s.quad_read_lane_at(lh[0].0, kp), self.s.quad_read_lane_at(lh[0].1, kp))
                    } else {
                        lh[0]
                    };
                    let qb = if b_vgpr {
                        if opn == "class" {
                            (self.s.quad_read_lane_at(lh[1].0, kp), lh[1].1)
                        } else if lh[1] == lh[0] && a_vgpr {
                            qa
                        } else {
                            (self.s.quad_read_lane_at(lh[1].0, kp), self.s.quad_read_lane_at(lh[1].1, kp))
                        }
                    } else {
                        lh[1]
                    };
                    let cp = self.vopc64_cond(d, opn, ty, qa, qb, &m)?;
                    let lp = self.or(qbase, kp);
                    let ap = self.lanebit_at(el, eh, lp);
                    let bp = self.land(ap, cp);
                    let up = self.u(bp);
                    let sh = self.shlc(up, p);
                    q = self.or(q, sh);
                }
                let (lo, hi) = self.ballot_ps_quad(q, None);
                if self.wave64 {
                    self.write64(&dst, lo, hi);
                } else {
                    self.write32(&dst, lo);
                }
                return Ok(());
            }
            let cond = self.vopc64_cond(d, opn, ty, lh[0], lh[1], &m)?;
            self.write_mask(&dst, cond);
            return Ok(());
        }
        let r64: Value = match name {
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let v = u64v(self, 1);
                let s = self.andc(lh[0].0, 63);
                let s = self.zext64(s);
                match name {
                    "v_lshlrev_b64" => self.bin(BinOp::Shl, v, s),
                    "v_lshrrev_b64" => self.bin(BinOp::LShr, v, s),
                    _ => self.bin(BinOp::AShr, v, s),
                }
            }
            "v_trig_preop_f64" => {
                if m.omod != 0 || m.clamp {
                    return err(d, "v_trig_preop_f64 with an output modifier");
                }
                // only the exponent of S0 is read, so ABS / NEG do not matter
                self.trig_preop(lh[0].1, lh[1].0)
            }
            "v_mad_u64_u32" | "v_mad_i64_i32" => {
                let p = if name == "v_mad_u64_u32" {
                    let (x, y) = (self.zext64(lh[0].0), self.zext64(lh[1].0));
                    self.mul(x, y)
                } else {
                    let (x, y) = (self.sext64(lh[0].0), self.sext64(lh[1].0));
                    self.mul(x, y)
                };
                let c = u64v(self, 2);
                let w = self.add(p, c);
                let (lo, hi) = self.unpack64(w);
                let carry = self.cmp64("lt", false, (lo, hi), lh[2]).expect("lt");
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
                self.write_mask(&sdst, carry);
                self.write64(&dst, lo, hi);
                return Ok(());
            }
            _ => {
                let e = match name {
                    "v_add_f64" | "v_mul_f64" | "v_min_f64" | "v_max_f64" => {
                        let (a, b) = (f64v(self, 0), f64v(self, 1));
                        match name {
                            "v_add_f64" => self.fadd(a, b),
                            "v_mul_f64" => self.fmul(a, b),
                            "v_min_f64" => self.s.binary(Binary::FMin, a, b),
                            _ => self.s.binary(Binary::FMax, a, b),
                        }
                    }
                    "v_fma_f64" | "v_div_fmas_f64" => {
                        let (a, b, c) = (f64v(self, 0), f64v(self, 1), f64v(self, 2));
                        self.s.tertiary(Tertiary::Fma, a, b, c)
                    }
                    "v_div_fixup_f64" => {
                        let (q, dd, n) = (f64v(self, 0), f64v(self, 1), f64v(self, 2));
                        self.div_fixup_d(q, dd, n)
                    }
                    // as v_div_scale_f32: no scaling, VCC 0; v_div_fixup_f64 takes the ranges where it matters
                    "v_div_scale_f64" => {
                        let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                        let f = self.b(false);
                        self.write_mask(&sdst, f);
                        f64v(self, 0)
                    }
                    "v_rcp_f64" => {
                        let a = f64v(self, 0);
                        self.rcp_d(a)
                    }
                    "v_cvt_f64_f32" => {
                        let t = self.f64ty();
                        let x = self.f(lh[0].0);
                        self.s.m.cast(CastOp::FPExt, x, t)
                    }
                    "v_cvt_f64_i32" => {
                        self.s.require(Feature::DoubleExtensions);
                        let t = self.f64ty();
                        self.s.m.cast(CastOp::SIToFP, lh[0].0, t)
                    }
                    "v_cvt_f64_u32" => {
                        self.s.require(Feature::DoubleExtensions);
                        let t = self.f64ty();
                        self.s.m.cast(CastOp::UIToFP, lh[0].0, t)
                    }
                    "v_floor_f64" => {
                        let a = f64v(self, 0);
                        self.floor_d(a)
                    }
                    "v_ceil_f64" => {
                        let a = f64v(self, 0);
                        self.ceil_d(a)
                    }
                    "v_fract_f64" => {
                        let a = f64v(self, 0);
                        self.fract_d(a)
                    }
                    "v_rndne_f64" => {
                        let a = f64v(self, 0);
                        self.round_ne_d(a)
                    }
                    "v_frexp_mant_f64" => {
                        let a = f64v(self, 0);
                        self.frexp_mant_d(a)
                    }
                    "v_sqrt_f64" => {
                        let a = f64v(self, 0);
                        self.sqrt_d(a)
                    }
                    "v_rsq_f64" => {
                        let a = f64v(self, 0);
                        let r = self.sqrt_d(a);
                        self.rcp_d(r)
                    }
                    "v_trunc_f64" => {
                        let a = f64v(self, 0);
                        self.trunc_d(a)
                    }
                    "v_ldexp_f64" => {
                        let a = f64v(self, 0);
                        self.ldexp_d(a, lh[1].0)
                    }
                    "v_cvt_f32_f64" => {
                        let a = f64v(self, 0);
                        let t = self.s.m.f32();
                        let f = self.s.m.cast(CastOp::FPTrunc, a, t);
                        let f = self.rm_cvt_f64(a, f);
                        let f = match m.omod {
                            1..=3 => {
                                let k = self.fc([2.0, 4.0, 0.5][m.omod as usize - 1]);
                                self.fmul(f, k)
                            }
                            _ => f,
                        };
                        let f = if m.clamp { self.s.funary(FUnary::Saturate, f) } else { f };
                        let b = self.bits(f);
                        self.write32(&dst, b);
                        return Ok(());
                    }
                    "v_cvt_i32_f64" | "v_cvt_u32_f64" => {
                        let a = f64v(self, 0);
                        let n = self.isnan_d(a);
                        let (lo, hi) = if name == "v_cvt_i32_f64" { (self.dc(-2147483648.0), self.dc(2147483647.0)) } else { (self.dc(0.0), self.dc(4294967295.0)) };
                        let x = self.s.binary(Binary::FMax, a, lo);
                        let x = self.s.binary(Binary::FMin, x, hi);
                        let i32 = self.s.m.i32();
                        self.s.require(Feature::DoubleExtensions);
                        let v = self.s.m.cast(if name == "v_cvt_i32_f64" { CastOp::FPToSI } else { CastOp::FPToUI }, x, i32);
                        let r = self.selc(n, 0, v);
                        self.write32(&dst, r);
                        return Ok(());
                    }
                    "v_frexp_exp_i32_f64" => {
                        let a = f64v(self, 0);
                        let r = self.frexp_exp_d(a);
                        self.write32(&dst, r);
                        return Ok(());
                    }
                    _ => return err(d, "VALU 64-bit"),
                };
                // output modifier, then clamp (as the f32 path)
                let e = match m.omod {
                    1..=3 => {
                        let k = self.dc([2.0, 4.0, 0.5][m.omod as usize - 1]);
                        self.fmul(e, k)
                    }
                    _ => e,
                };
                let e = if m.clamp { self.s.funary(FUnary::Saturate, e) } else { e };
                let (lo, hi) = self.s.split_double(e);
                self.write64(&dst, lo, hi);
                return Ok(());
            }
        };
        let (lo, hi) = self.unpack64(r64);
        self.write64(&dst, lo, hi);
        Ok(())
    }

    /// Quad-byte SAD (`v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, `v_mqsad_u32_u8`), as the HLSL
    /// backend's `valu_qsad` (recomp/emit.rs): the 4-byte pattern in SRC1 against bytes 0..3,
    /// 1..4, 2..5 and 3..6 of the 64-bit SRC0 (`mqsad` skips SRC1's zero bytes), each SAD added
    /// to its element of SRC2 (16-bit elements for `_pk_u16`, 32-bit for `_u32`), saturating
    /// per element with CLAMP.
    pub fn valu_qsad(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        if d.variant != Variant::Plain {
            return err(d, "quad-SAD SDWA/DPP");
        }
        let (outs, ins) = Self::ops(d);
        let clamp = Self::mods(d).clamp;
        let masked = name.starts_with("v_mqsad");
        let wide = name == "v_mqsad_u32_u8";
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let limit = if wide { 252 } else { 254 };
        if matches!(dst, Dst::V(n) if n > limit) {
            return err(d, "quad-SAD VDST out of range");
        }
        let bad = || format!("{}: op", rdna2::format(d));
        let (l, h) = self.read64(d, ins.first().ok_or_else(bad)?, false).ok_or_else(bad)?;
        let r = self.read(d, ins.get(1).ok_or_else(bad)?, false).ok_or_else(bad)?;
        let s2 = ins.get(2).ok_or_else(bad)?;
        // the four 4-byte windows of SRC0
        let mut wins = vec![l];
        for k in [8u32, 16, 24] {
            let a = self.lshrc(l, k);
            let b = self.shlc(h, 32 - k);
            wins.push(self.or(a, b));
        }
        let sads: Vec<Value> = wins.iter().map(|&w| if masked { self.msad_u8(w, r) } else { self.sad_u8(w, r) }).collect();
        if wide {
            let f = s2.field.ok_or_else(bad)?;
            let code = Self::field(d, f);
            if !(256..=508).contains(&code) {
                return err(d, "quad-SAD SRC2 not a 4-VGPR range");
            }
            let base = code - 256;
            let mut res = Vec::new();
            for (i, &sad) in sads.iter().enumerate() {
                let acc = self.vreg(base + i as u64);
                let sum = self.add(sad, acc);
                let sum = if clamp {
                    // the SAD is at most 1020, so the add overflowed iff the sum is below it
                    let ovf = self.cmp(Pred::ULt, sum, sad);
                    self.selc(ovf, u32::MAX, sum)
                } else {
                    sum
                };
                res.push(sum);
            }
            if let Dst::V(dn) = dst {
                for (i, v) in res.into_iter().enumerate() {
                    self.write32(&Dst::V(dn + i as u64), v);
                }
            }
        } else {
            let (al, ah) = self.read64(d, s2, false).ok_or_else(bad)?;
            let half = |s: &mut Self, sad: Value, acc: Value, k: u32| {
                let a = s.lshrc(acc, k);
                let a = s.andc(a, 0xFFFF);
                let t = s.add(a, sad);
                let t = if clamp { let m = s.c(0xFFFF); s.umin(t, m) } else { s.andc(t, 0xFFFF) };
                s.shlc(t, k)
            };
            let x0 = half(self, sads[0], al, 0);
            let x1 = half(self, sads[1], al, 16);
            let lo = self.or(x0, x1);
            let y0 = half(self, sads[2], ah, 0);
            let y1 = half(self, sads[3], ah, 16);
            let hi = self.or(y0, y1);
            self.write64(&dst, lo, hi);
        }
        Ok(())
    }

    /// `v_trig_preop_f64` as the HLSL backend's `trig_preop` (recomp/emit.rs): the 53 bits of
    /// 2/pi below b(1200 - shift), scaled; exact, so built from integers. The table is read
    /// through a chain of selects (37 words).
    pub fn trig_preop(&mut self, s0_hi: Value, s1: Value) -> Value {
        use crate::gpu::recomp::emit::TRIG_PREOP_2_OVER_PI as T;
        let e = self.lshrc(s0_hi, 20);
        let e = self.andc(e, 0x7FF);
        let big = self.cmpc(Pred::UGt, e, 1077);
        let ex = self.addc(e, (-1077i32) as u32);
        let z0 = self.c(0);
        let ex = self.sel(big, ex, z0);
        let s1 = self.andc(s1, 31);
        let k53 = self.c(53);
        let sh = self.mul(s1, k53);
        let sh = self.add(sh, ex);
        let huge = self.cmpc(Pred::UGe, e, 1968);
        let base = self.c(75);
        let neg = self.c((-53i32) as u32);
        let base = self.sel(huge, base, neg);
        let sc = self.sub(base, sh);
        let w = self.lshrc(sh, 5);
        let b = self.andc(sh, 31);
        let (mut t0, mut t1, mut t2) = (self.c(0), self.c(0), self.c(0));
        for k in 0..T.len() {
            let at = self.cmpc(Pred::Eq, w, k as u32);
            let v0 = self.c(T[k]);
            let v1 = self.c(T.get(k + 1).copied().unwrap_or(0));
            let v2 = self.c(T.get(k + 2).copied().unwrap_or(0));
            t0 = self.sel(at, v0, t0);
            t1 = self.sel(at, v1, t1);
            t2 = self.sel(at, v2, t2);
        }
        // (x << b) | ((y >> 1) >> (31 - b)): no shift by 32 when b is 0
        let k31 = self.c(31);
        let nb = self.sub(k31, b);
        let join = |s: &mut Self, x: Value, y: Value| {
            let hi = s.shl(x, b);
            let y1 = s.lshrc(y, 1);
            let lo = s.lshr(y1, nb);
            s.or(hi, lo)
        };
        let a = join(self, t0, t1);
        let c = join(self, t1, t2);
        let vh = self.lshrc(a, 11);
        let al = self.shlc(a, 21);
        let ch = self.lshrc(c, 11);
        let vl = self.or(al, ch);
        let v = self.pack64(vl, vh);
        let fh = self.firstbithigh(vh);
        let fh = self.addc(fh, 32);
        let fl = self.firstbithigh(vl);
        let hz = self.nz(vh);
        let n = self.sel(hz, fh, fl);
        let e2 = self.add(n, sc);
        let normal = self.cmpc(Pred::SGe, e2, (-1022i32) as u32);
        let k52 = self.c(52);
        let kn = self.sub(k52, n);
        let kd = self.addc(sc, 1074);
        let k = self.sel(normal, kn, kd);
        let ku = self.zext64(k);
        let l = self.shl(v, ku);
        let z = self.c(0);
        let nk = self.sub(z, k);
        let nku = self.zext64(nk);
        let r = self.lshr(v, nku);
        let z64 = self.c64(0);
        let small = self.cmpc(Pred::SLt, nk, 64);
        let r = self.sel(small, r, z64);
        let kpos = self.cmpc(Pred::SGe, k, 0);
        let mm = self.sel(kpos, l, r);
        let mask = self.c64((1u64 << 52) - 1);
        let mant = self.and(mm, mask);
        let be = self.addc(e2, 1023);
        let be = self.zext64(be);
        let s52 = self.c64(52);
        let be = self.bin(BinOp::Shl, be, s52);
        let nbits = self.or(be, mant);
        // a zero window (shift >= 1184) has e2 < -1022 and comes out of the denormal form as 0
        self.sel(normal, nbits, mm)
    }

    /// Double division (D3D11.1 double extensions).
    pub fn ddiv(&mut self, a: Value, b: Value) -> Value {
        self.s.require(Feature::DoubleExtensions);
        self.fdiv(a, b)
    }

    pub fn trunc_d(&mut self, x: Value) -> Value {
        let (l, h) = self.s.split_double(x);
        let e = self.lshrc(h, 20);
        let e = self.andc(e, 0x7FF);
        let big = self.cmpc(Pred::UGe, e, 1075);
        let small = self.cmpc(Pred::ULt, e, 1023);
        let sgn = self.andc(h, 0x8000_0000);
        let z = self.c(0);
        let zero = self.mkd(z, sgn);
        let k = self.c(1075);
        let s = self.sub(k, e);
        let s = self.andc(s, 63);
        let s64 = self.zext64(s);
        let one = self.c64(1);
        let m = self.bin(BinOp::Shl, one, s64);
        let m = self.sub(m, one);
        let m = self.not(m);
        let bits = self.pack64(l, h);
        let bits = self.and(bits, m);
        let (bl, bh) = self.unpack64(bits);
        let r = self.mkd(bl, bh);
        let r = self.sel(small, zero, r);
        self.sel(big, x, r)
    }
    pub fn floor_d(&mut self, x: Value) -> Value {
        let t = self.trunc_d(x);
        let gt = self.fcmp(Pred::FOGt, t, x);
        let one = self.dc(1.0);
        let t1 = self.fsub(t, one);
        self.sel(gt, t1, t)
    }
    pub fn ceil_d(&mut self, x: Value) -> Value {
        let t = self.trunc_d(x);
        let lt = self.fcmp(Pred::FOLt, t, x);
        let one = self.dc(1.0);
        let t1 = self.fadd(t, one);
        self.sel(lt, t1, t)
    }
    pub fn fract_d(&mut self, x: Value) -> Value {
        let n = self.isnan_d(x);
        let i = self.isinf_d(x);
        let fl = self.floor_d(x);
        let f = self.fsub(x, fl);
        let z = self.dc(0.0);
        let iz = self.fcmp(Pred::FOEq, f, z);
        let lim = self.dbits(0xFFFF_FFFF, 0x3FEF_FFFF);
        let mn = self.s.binary(Binary::FMin, f, lim);
        let r = self.sel(iz, z, mn);
        let qnan = self.dbits(0, 0x7FF8_0000);
        let r = self.sel(i, qnan, r);
        self.sel(n, x, r)
    }
    pub fn round_ne_d(&mut self, x: Value) -> Value {
        let (l, h) = self.s.split_double(x);
        let sign = self.andc(h, 0x8000_0000);
        let e = self.lshrc(h, 20);
        let e = self.andc(e, 0x7FF);
        let hm = self.andc(h, 0x7FFF_FFFF);
        let mag = self.pack64(l, hm);
        let keep = {
            let a = self.cmpc(Pred::Eq, e, 0x7FF);
            let b = self.cmpc(Pred::UGe, e, 1075);
            self.lor(a, b)
        };
        let z = self.c(0);
        let szero = self.mkd(z, sign);
        let tiny = self.cmpc(Pred::ULt, e, 1022);
        let is1022 = self.cmpc(Pred::Eq, e, 1022);
        let fm = self.c64(0x000F_FFFF_FFFF_FFFF);
        let fr = self.and(mag, fm);
        let z64 = self.c64(0);
        let above = self.cmp(Pred::Ne, fr, z64);
        let so = self.orc(sign, 0x3FF0_0000);
        let sone = self.mkd(z, so);
        let half_r = self.sel(above, sone, szero);
        let k = self.c(1075);
        let sh = self.sub(k, e);
        let sh = self.andc(sh, 63);
        let sh64 = self.zext64(sh);
        let one = self.c64(1);
        let unit = self.bin(BinOp::Shl, one, sh64);
        let mask = self.sub(unit, one);
        let k1 = self.c(1);
        let shm = self.sub(sh, k1);
        let shm = self.andc(shm, 63);
        let shm64 = self.zext64(shm);
        let half = self.bin(BinOp::Shl, one, shm64);
        let fraction = self.and(mag, mask);
        let nmask = self.not(mask);
        let whole = self.and(mag, nmask);
        let gt = self.cmp(Pred::UGt, fraction, half);
        let eq = self.cmp(Pred::Eq, fraction, half);
        let wb = self.bin(BinOp::LShr, whole, sh64);
        let wb = self.and(wb, one);
        let odd = self.cmp(Pred::Ne, wb, z64);
        let tie = self.land(eq, odd);
        let up = self.lor(gt, tie);
        let wu = self.add(whole, unit);
        let whole = self.sel(up, wu, whole);
        let (wl, wh) = self.unpack64(whole);
        let wh = self.or(sign, wh);
        let r = self.mkd(wl, wh);
        let r = self.sel(is1022, half_r, r);
        let r = self.sel(tiny, szero, r);
        self.sel(keep, x, r)
    }
    /// position of the top set bit of the 52-bit fraction (m:l)
    fn top52(&mut self, m: Value, l: Value) -> Value {
        let a = self.firstbithigh(m);
        let a = self.addc(a, 32);
        let b = self.firstbithigh(l);
        let mnz = self.nz(m);
        self.sel(mnz, a, b)
    }
    pub fn frexp_mant_d(&mut self, x: Value) -> Value {
        let (l, h) = self.s.split_double(x);
        let e = self.lshrc(h, 20);
        let e = self.andc(e, 0x7FF);
        let m = self.andc(h, 0xF_FFFF);
        let s = self.andc(h, 0x8000_0000);
        let special = self.cmpc(Pred::Eq, e, 0x7FF);
        let ez = self.cmpc(Pred::Eq, e, 0);
        let ml = self.or(m, l);
        let mz = self.cmpc(Pred::Eq, ml, 0);
        let zero = self.land(ez, mz);
        let keep = self.lor(special, zero);
        let nh = self.or(s, m);
        let nh = self.orc(nh, 0x3FE0_0000);
        let normal = self.mkd(l, nh);
        let top = self.top52(m, l);
        let f = self.pack64(l, m);
        let k = self.c(52);
        let sh = self.sub(k, top);
        let sh = self.andc(sh, 63);
        let sh = self.zext64(sh);
        let ff = self.bin(BinOp::Shl, f, sh);
        let fm = self.c64(0x000F_FFFF_FFFF_FFFF);
        let ff = self.and(ff, fm);
        let (fl, fh) = self.unpack64(ff);
        let dh = self.orc(s, 0x3FE0_0000);
        let dh = self.or(dh, fh);
        let den = self.mkd(fl, dh);
        let r = self.sel(ez, den, normal);
        self.sel(keep, x, r)
    }
    pub fn frexp_exp_d(&mut self, x: Value) -> Value {
        let (l, h) = self.s.split_double(x);
        let e = self.lshrc(h, 20);
        let e = self.andc(e, 0x7FF);
        let m = self.andc(h, 0xF_FFFF);
        let special = self.cmpc(Pred::Eq, e, 0x7FF);
        let ez = self.cmpc(Pred::Eq, e, 0);
        let ml = self.or(m, l);
        let mz = self.cmpc(Pred::Eq, ml, 0);
        let zero = self.land(ez, mz);
        let keep = self.lor(special, zero);
        let k = self.c(1022);
        let norm = self.sub(e, k);
        let top = self.top52(m, l);
        let k = self.c(1073);
        let den = self.sub(top, k);
        let r = self.sel(ez, den, norm);
        self.selc(keep, 0, r)
    }
    /// `ldexp_d`: x · 2^n rounded once (scaling steps that stay normal).
    pub fn ldexp_d(&mut self, x: Value, n: Value) -> Value {
        let n0 = self.isnan_d(x);
        let i0 = self.isinf_d(x);
        let z = self.dc(0.0);
        let x0 = self.fcmp(Pred::FOEq, x, z);
        let keep = self.lor(n0, i0);
        let keep = self.lor(keep, x0);
        let lo = self.c(-2200i32 as u32);
        let hi = self.c(2200);
        let n = self.imax(n, lo);
        let n = self.imin(n, hi);
        let up = self.dbits(0, 0x7FE0_0000);
        let down = self.dbits(0, 0x0360_0000);
        let k1023 = self.c(1023);
        let k969 = self.c(969);
        // first step
        let big = self.cmpc(Pred::SGt, n, 1023);
        let small = self.cmpc(Pred::SLt, n, -1022i32 as u32);
        let ru = self.fmul(x, up);
        let rd = self.fmul(x, down);
        let r1 = self.sel(small, rd, x);
        let r1 = self.sel(big, ru, r1);
        let nu = self.sub(n, k1023);
        let nd = self.add(n, k969);
        let n1 = self.sel(small, nd, n);
        let n1 = self.sel(big, nu, n1);
        // second step
        let big2 = self.cmpc(Pred::SGt, n1, 1023);
        let small2 = self.cmpc(Pred::SLt, n1, -1022i32 as u32);
        let big2 = self.land(big, big2);
        let small2 = self.land(small, small2);
        let ru2 = self.fmul(r1, up);
        let rd2 = self.fmul(r1, down);
        let r2 = self.sel(small2, rd2, r1);
        let r2 = self.sel(big2, ru2, r2);
        let nu2 = self.sub(n1, k1023);
        let nu2 = self.imin(nu2, k1023);
        let nd2 = self.add(n1, k969);
        let km = self.c(-1022i32 as u32);
        let nd2 = self.imax(nd2, km);
        let n2 = self.sel(small2, nd2, n1);
        let n2 = self.sel(big2, nu2, n2);
        // last step
        let e = self.add(n2, k1023);
        let e = self.shlc(e, 20);
        let zz = self.c(0);
        let p = self.mkd(zz, e);
        let r = self.fmul(r2, p);
        self.sel(keep, x, r)
    }
    /// `sqrt_d`: f32 root refined by two Newton steps in f64.
    pub fn sqrt_d(&mut self, x: Value) -> Value {
        let n = self.isnan_d(x);
        let z = self.dc(0.0);
        let zero = self.fcmp(Pred::FOEq, x, z);
        let inf = self.isinf_d(x);
        let pos = self.fcmp(Pred::FOGt, x, z);
        let pinf = self.land(inf, pos);
        let keep = self.lor(n, zero);
        let keep = self.lor(keep, pinf);
        let neg = self.fcmp(Pred::FOLt, x, z);
        let fe = self.frexp_exp_d(x);
        let k = self.ashrc(fe, 1);
        let zz = self.c(0);
        let k2 = self.sub(zz, k);
        let k2 = self.shlc(k2, 1);
        let s = self.ldexp_d(x, k2);
        let f32 = self.s.m.f32();
        let sf = self.s.m.cast(CastOp::FPTrunc, s, f32);
        let rf = self.un(op::SQRT, sf);
        let f64 = self.f64ty();
        let y = self.s.m.cast(CastOp::FPExt, rf, f64);
        // y = y + (s - y*y) / (y + y)
        let yy = self.fmul(y, y);
        let num = self.fsub(s, yy);
        let den = self.fadd(y, y);
        let q = self.ddiv(num, den);
        let y = self.fadd(y, q);
        // y = y + fma(-y, y, s) / (y + y)
        let ny = self.fneg(y);
        let res = self.s.tertiary(Tertiary::Fma, ny, y, s);
        let den = self.fadd(y, y);
        let q = self.ddiv(res, den);
        let y = self.fadd(y, q);
        let r = self.ldexp_d(y, k);
        let qnan = self.dbits(0, 0x7FF8_0000);
        let r = self.sel(neg, qnan, r);
        self.sel(keep, x, r)
    }
    /// `rcp_d`: 1/x with NaN, ±0 and ±inf handled explicitly and finite operands scaled into
    /// [0.5, 1) before dividing so denormal results (e.g. 1/DBL_MAX) are not flushed to 0.
    pub fn rcp_d(&mut self, x: Value) -> Value {
        let (_, h) = self.s.split_double(x);
        let sgn = self.andc(h, 0x8000_0000);
        let is_nan = self.isnan_d(x);
        let is_inf = self.isinf_d(x);
        let z = self.dc(0.0);
        let is_zero = self.fcmp(Pred::FOEq, x, z);
        let special = self.lor(is_nan, is_zero);
        let special = self.lor(special, is_inf);
        let one = self.dc(1.0);
        let safe_x = self.sel(special, one, x);
        let e = self.frexp_exp_d(safe_x);
        let zz = self.c(0);
        let neg_e = self.sub(zz, e);
        let scaled = self.ldexp_d(safe_x, neg_e);
        let r = self.ddiv(one, scaled);
        let fin = self.ldexp_d(r, neg_e);
        let zero = self.mkd(zz, sgn);
        let inf_hi = self.orc(sgn, 0x7FF0_0000);
        let inf = self.mkd(zz, inf_hi);
        let res = self.sel(is_inf, zero, fin);
        let res = self.sel(is_zero, inf, res);
        self.sel(is_nan, x, res)
    }
    /// n / d for finite, nonzero n and d, correctly rounded, denormal quotients included: the
    /// mantissas are divided and the quotient scaled back, a quotient below 2^-1022 rounded once
    /// from its 53 bits and the sign of the exact remainder (the HLSL path's `div_d`).
    pub fn div_d(&mut self, n: Value, d: Value) -> Value {
        let (_, nh) = self.s.split_double(n);
        let (_, dh) = self.s.split_double(d);
        let sign = self.xor(nh, dh);
        let sign = self.andc(sign, 0x8000_0000);
        let en = self.frexp_exp_d(n);
        let ed = self.frexp_exp_d(d);
        let z = self.c(0);
        let abs = |lw: &mut Self, x: Value| {
            let (l, h) = lw.s.split_double(x);
            let h = lw.andc(h, 0x7FFF_FFFF);
            lw.mkd(l, h)
        };
        let nen = self.sub(z, en);
        let mn = self.ldexp_d(n, nen);
        let mn = abs(self, mn);
        let ned = self.sub(z, ed);
        let md = self.ldexp_d(d, ned);
        let md = abs(self, md);
        let nmd = self.fneg(md);
        let r = self.ddiv(mn, md);
        let rem = self.s.tertiary(Tertiary::Fma, nmd, r, mn);
        let one = self.dc(1.0);
        let rcp = self.ddiv(one, md);
        let r = self.s.tertiary(Tertiary::Fma, rem, rcp, r);
        let rem = self.s.tertiary(Tertiary::Fma, nmd, r, mn);
        let (ulp, half_ulp) = (self.dbits(0, 0x3CB0_0000), self.dbits(0, 0x3CA0_0000));
        let ge1 = self.fcmp(Pred::FOGe, r, one);
        let gt1 = self.fcmp(Pred::FOGt, r, one);
        let u_up = self.sel(ge1, ulp, half_ulp);
        let u_dn = self.sel(gt1, ulp, half_ulp);
        let (rl0, _) = self.s.split_double(r);
        let odd = self.andc(rl0, 1);
        let odd = self.nz(odd);
        let zd = self.dc(0.0);
        let hk = self.dc(0.5);
        let past = |lw: &mut Self, x: Value, u: Value| {
            let h = lw.fmul(hk, u);
            let h = lw.fmul(md, h);
            let gt = lw.fcmp(Pred::FOGt, x, h);
            let eq = lw.fcmp(Pred::FOEq, x, h);
            let tie = lw.land(eq, odd);
            lw.lor(gt, tie)
        };
        let pos = self.fcmp(Pred::FOGt, rem, zd);
        let c_up = past(self, rem, u_up);
        let c_up = self.land(pos, c_up);
        let neg = self.fcmp(Pred::FOLt, rem, zd);
        let nrem = self.fneg(rem);
        let c_dn = past(self, nrem, u_dn);
        let c_dn = self.land(neg, c_dn);
        let r_up = self.fadd(r, u_up);
        let r_dn = self.fsub(r, u_dn);
        let r = self.sel(c_dn, r_dn, r);
        let r = self.sel(c_up, r_up, r);
        let rem = self.s.tertiary(Tertiary::Fma, nmd, r, mn);
        let k = self.sub(en, ed);
        let er = self.frexp_exp_d(r);
        let ek = self.add(er, k);
        let normal = self.cmpc(Pred::SGe, ek, -1021i32 as u32);
        let q = self.ldexp_d(r, k);
        let (ql, qh) = self.s.split_double(q);
        let qh = self.or(qh, sign);
        let q = self.mkd(ql, qh);
        // below 2^-1022: shift the 53-bit mantissa right by s and round to nearest even
        let k1021 = self.c(-1021i32 as u32);
        let sh = self.sub(k1021, ek);
        let gone = self.cmpc(Pred::SGe, sh, 55);
        let one32 = self.c(1);
        let k63 = self.c(63);
        let sh = self.imax(sh, one32);
        let sh = self.imin(sh, k63);
        let (rl, rh) = self.s.split_double(r);
        let mh = self.andc(rh, 0xF_FFFF);
        let mh = self.orc(mh, 0x10_0000);
        let m = self.pack64(rl, mh);
        let sh64 = self.zext64(sh);
        let t = self.bin(BinOp::LShr, m, sh64);
        let one64 = self.c64(1);
        let bit = self.bin(BinOp::Shl, one64, sh64);
        let lowmask = self.sub(bit, one64);
        let low = self.and(m, lowmask);
        let hb = self.bin(BinOp::LShr, bit, one64);
        let (low2, hb2) = (self.unpack64(low), self.unpack64(hb));
        let above = self.cmp64("gt", false, low2, hb2).expect("gt");
        let at = self.cmp64("eq", false, low2, hb2).expect("eq");
        let rpos = self.fcmp(Pred::FOGt, rem, zd);
        let rz = self.fcmp(Pred::FOEq, rem, zd);
        let (tl, _) = self.unpack64(t);
        let todd = self.andc(tl, 1);
        let todd = self.nz(todd);
        let even = self.land(rz, todd);
        let tie = self.lor(rpos, even);
        let tie = self.land(at, tie);
        let up = self.lor(above, tie);
        let t1 = self.add(t, one64);
        let t = self.sel(up, t1, t);
        let (tl2, th2) = self.unpack64(t);
        let th2 = self.or(th2, sign);
        let den = self.mkd(tl2, th2);
        let zero = self.mkd(z, sign);
        let den = self.sel(gone, zero, den);
        self.sel(normal, q, den)
    }
    /// `v_div_fixup_f64(q, d, n)`: the IEEE special cases of n / d, else q with the sign of
    /// n / d; where v_div_scale_f64's scaling would matter, `div_d`'s quotient instead.
    pub fn div_fixup_d(&mut self, q: Value, d: Value, n: Value) -> Value {
        let (nl, nh) = self.s.split_double(n);
        let (dl, dh) = self.s.split_double(d);
        let (ql, qh) = self.s.split_double(q);
        let sign = self.xor(nh, dh);
        let sign = self.andc(sign, 0x8000_0000);
        let z = self.c(0);
        let n_nan = self.isnan_d(n);
        let d_nan = self.isnan_d(d);
        let nq = self.orc(nh, 0x8_0000);
        let n_q = self.mkd(nl, nq);
        let dq = self.orc(dh, 0x8_0000);
        let d_q = self.mkd(dl, dq);
        let zero_of = |lw: &mut Self, l: Value, h: Value| {
            let h = lw.andc(h, 0x7FFF_FFFF);
            let o = lw.or(h, l);
            lw.cmpc(Pred::Eq, o, 0)
        };
        let n0 = zero_of(self, nl, nh);
        let d0 = zero_of(self, dl, dh);
        let n_inf = self.isinf_d(n);
        let d_inf = self.isinf_d(d);
        let both0 = self.land(n0, d0);
        let both_inf = self.land(n_inf, d_inf);
        let invalid = self.lor(both0, both_inf);
        let to_inf = self.lor(d0, n_inf);
        let to_zero = self.lor(n0, d_inf);
        let qnan = self.dbits(0, 0x7FF8_0000);
        let inf_h = self.orc(sign, 0x7FF0_0000);
        let inf = self.mkd(z, inf_h);
        let zero = self.mkd(z, sign);
        let exp = |lw: &mut Self, h: Value| {
            let e = lw.lshrc(h, 20);
            lw.andc(e, 0x7FF)
        };
        let (e_n, e_d, e_q) = (exp(self, nh), exp(self, dh), exp(self, qh));
        let mut ok = self.cmpc(Pred::UGe, e_n, 55);
        for (e, lo, hi) in [(e_d, 3, 2042), (e_q, 3, 2045)] {
            let a = self.cmpc(Pred::UGe, e, lo);
            let b = self.cmpc(Pred::ULe, e, hi);
            let c = self.land(a, b);
            ok = self.land(ok, c);
        }
        let qm = self.andc(qh, 0x7FFF_FFFF);
        let qm = self.or(qm, sign);
        let q_signed = self.mkd(ql, qm);
        let one = self.dc(1.0);
        let special = self.lor(n_nan, d_nan);
        let special = self.lor(special, invalid);
        let special = self.lor(special, to_inf);
        let special = self.lor(special, to_zero);
        let safe_n = self.sel(special, one, n);
        let safe_d = self.sel(special, one, d);
        let exact = self.div_d(safe_n, safe_d);
        let r = self.sel(ok, q_signed, exact);
        let r = self.sel(to_zero, zero, r);
        let r = self.sel(to_inf, inf, r);
        let r = self.sel(invalid, qnan, r);
        let r = self.sel(d_nan, d_q, r);
        self.sel(n_nan, n_q, r)
    }
    pub fn fclass64(&mut self, f: Value) -> Value {
        let (l, h) = self.s.split_double(f);
        let e = self.lshrc(h, 20);
        let e = self.andc(e, 0x7FF);
        let m = self.andc(h, 0xF_FFFF);
        let m = self.or(m, l);
        let n = self.lshrc(h, 31);
        let q = self.andc(h, 0x8_0000);
        let qn = self.nz(q);
        let mnz = self.nz(m);
        let nn = self.nz(n);
        self.fclass_bits(e, 0x7FF, mnz, qn, nn)
    }
}

#[cfg(test)]
mod cmp64_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp;

    fn asm(list: &[(&str, &str, &[(&str, u64)])]) -> Vec<u8> {
        let mut code = Vec::new();
        for &(name, enc, fields) in list {
            code.extend(rdna2::encode(name, enc, fields, None).unwrap_or_else(|e| panic!("encode {name}: {e}")));
        }
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    }

    /// 64-bit integer comparisons (`v_cmp_*_{i64,u64}` including shared-dword operands
    /// `v[1:2]` vs `v[2:3]`) must lower via 32-bit high/low dword comparisons in both
    /// Direct DXIL and HLSL so AMD's D3D12 compiler never sees `icmp i64`.
    #[test]
    fn cmp64_uses_32bit_dwords_no_i64_icmp() {
        const V: u64 = 256;
        // Overlapping 64-bit pairs: SRC0 = v[1:2], VSRC1 = v[2:3] (shared v2)
        let mut ops = Vec::new();
        for ty in ["U64", "I64"] {
            for op in ["F", "LT", "EQ", "LE", "GT", "NE", "GE", "T"] {
                let name: &'static str = Box::leak(format!("V_CMP_{op}_{ty}").into_boxed_str());
                ops.push((name, "ENC_VOPC", vec![("SRC0", V + 1), ("VSRC1", 2)]));
            }
        }
        let refs: Vec<(&str, &str, &[(&str, u64)])> = ops.iter().map(|(a, b, c)| (*a, *b, c.as_slice())).collect();
        let code = asm(&refs);

        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(!dis.contains("64-bit integers"), "64-bit integer compares should not require Int64Ops:\n{dis}");
        let body = dis.split("define void @main()").nth(1).unwrap_or(&dis).split("\n}\n").next().unwrap_or(&dis);
        assert!(!body.contains(" i64 "), "64-bit integer compares should not emit i64 ops in @main:\n{body}");

        let hlsl = recomp::translate(&code, &recomp::Options::default()).expect("hlsl translate");
        assert!(hlsl.complete(), "hlsl unsupported: {:?}", hlsl.unsupported);
        let main = hlsl.hlsl.split("void main(").nth(1).unwrap_or(&hlsl.hlsl);
        assert!(!main.contains("uint64_t") && !main.contains("int64_t"), "HLSL 64-bit compares should not use 64-bit types:\n{main}");
    }

    /// `v_mad_u64_u32` carry and `s_addc_u32`/`s_subb_u32`/`s_lshl1_add_u32` carry/borrow
    /// also avoid `icmp i64` in Direct DXIL.
    #[test]
    fn carry_ops_avoid_i64_icmp() {
        const V: u64 = 256;
        let code = asm(&[
            ("S_ADDC_U32", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 0), ("SSRC1", 1)]),
            ("S_SUBB_U32", "ENC_SOP2", &[("SDST", 3), ("SSRC0", 2), ("SSRC1", 1)]),
            ("S_LSHL1_ADD_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 3), ("SSRC1", 1)]),
            ("V_MAD_U64_U32", "VOP3_SDST_ENC", &[("VDST", 4), ("SDST", 106), ("SRC0", V + 0), ("SRC1", V + 1), ("SRC2", V + 2)]),
        ]);
        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(!dis.lines().any(|l| l.contains("icmp ") && l.contains(" i64 ")), "found i64 icmp in carry ops:\n{dis}");
    }

    fn ps_target0() -> recomp::PsInterface {
        recomp::PsInterface {
            inputs: Vec::new(),
            outputs: vec![crate::gpu::dxbc::SigElement {
                name: "SV_Target".into(),
                index: 0,
                system_value: 64,
                component_type: 3,
                register: 0,
                mask: 0xF,
                rw_mask: 0xF,
                stream: 0,
            }],
            input_ena: 3 << 8, // POS_X_FLOAT -> v0, POS_Y_FLOAT -> v1
            attrs: None,
        }
    }

    fn ps_cmp64_waterfall_code(wave64: bool) -> Vec<u8> {
        const V: u64 = 256;
        let mut code = Vec::new();
        fn emit(code: &mut Vec<u8>, name: &str, enc: &str, fields: &[(&str, u64)], lit: Option<u32>) {
            code.extend(rdna2::encode(name, enc, fields, lit).unwrap_or_else(|e| panic!("encode {name}: {e}")));
        }
        // v2 = uint(SV_Position.x), v3 = uint(SV_Position.y)
        emit(&mut code, "V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 0)], None);
        emit(&mut code, "V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 3), ("SRC0", V + 1)], None);
        // Save EXEC into s4 (wave32) or s[4:5] (wave64)
        if wave64 {
            emit(&mut code, "S_MOV_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 126)], None);
        } else {
            emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 126)], None);
        }
        // Waterfall loop over 64-bit (v2, v3) via v_readfirstlane_b32 + v_cmp_eq_u64
        let loop_at = code.len();
        emit(&mut code, "V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 2)], None);
        emit(&mut code, "V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 3)], None);
        emit(&mut code, "V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 0), ("VSRC1", 2)], None);
        if wave64 {
            emit(&mut code, "S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)], None);
        } else {
            emit(&mut code, "S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)], None);
        }
        // v4 = float(s0 + (s1 << 4))
        emit(&mut code, "S_LSHL_B32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 1), ("SSRC1", 128 + 4)], None);
        emit(&mut code, "S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 0)], None);
        emit(&mut code, "V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 12)], None);
        if wave64 {
            emit(&mut code, "S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 10)], None);
        } else {
            emit(&mut code, "S_XOR_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 10)], None);
        }
        let back_dwords = ((code.len() - loop_at) / 4 + 1) as i16;
        emit(&mut code, "S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (-back_dwords) as u16 as u64)], None);
        // Restore EXEC
        if wave64 {
            emit(&mut code, "S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)], None);
        } else {
            emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)], None);
        }
        // v8 = 1.0f
        emit(&mut code, "V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 242)], None);
        // v5 = ((4, 2) >_i64 (v2, v3)) ? 1.0 : 0.0  (i.e. y < 2 || (y == 2 && x < 4))
        emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 128 + 4)], None);
        emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 128 + 2)], None);
        emit(&mut code, "V_CMP_GT_I64", "ENC_VOPC", &[("SRC0", 6), ("VSRC1", 2)], None);
        emit(&mut code, "V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 128), ("VSRC1", 8)], None);
        // v[10:11] = f64(x), v[12:13] = f64(y); v6 = (x < y) ? 1.0 : 0.0
        emit(&mut code, "V_CVT_F64_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 0)], None);
        emit(&mut code, "V_CVT_F64_F32", "ENC_VOP1", &[("VDST", 12), ("SRC0", V + 1)], None);
        emit(&mut code, "V_CMP_LT_F64", "ENC_VOPC", &[("SRC0", V + 10), ("VSRC1", 12)], None);
        emit(&mut code, "V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 128), ("VSRC1", 8)], None);
        // v7 = class_f64(f64(x), POSITIVE_NORMAL = 1 << 8) ? 1.0 : 0.0
        emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 255)], Some(1 << 8));
        emit(&mut code, "V_CMP_CLASS_F64", "ENC_VOP3", &[("VDST", 106), ("SRC0", V + 10), ("SRC1", 8)], None);
        emit(&mut code, "V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 128), ("VSRC1", 8)], None);
        // Also exercise V_CMP_CLASS_F64 with a VGPR class mask (ENC_VOPC) and Dst::Null short-circuit
        emit(&mut code, "V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 8)], None);
        emit(&mut code, "V_CMP_CLASS_F64", "ENC_VOPC", &[("SRC0", V + 10), ("VSRC1", 9)], None);
        emit(&mut code, "V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 125), ("SRC0", 0), ("SRC1", V + 2)], None);
        // Also exercise V_CMPX_NE_U64 (EXEC destination) with a guaranteed-true predicate (v[2:3] != (0xFFFF_FFFF, 0xFFFF_FFFF))
        emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 193)], None); // -1
        emit(&mut code, "S_MOV_B32", "ENC_SOP1", &[("SDST", 15), ("SSRC0", 193)], None); // -1
        emit(&mut code, "V_CMPX_NE_U64", "ENC_VOPC", &[("SRC0", 14), ("VSRC1", 2)], None);
        // Export MRT0 = (v4, v5, v6, v7)
        emit(&mut code, "EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("DONE", 1), ("VM", 1), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7)], None);
        emit(&mut code, "S_ENDPGM", "ENC_SOPP", &[], None);
        code
    }

    /// 64-bit pixel-shader compares (`v_cmp_*` / `v_cmpx_*` for `u64`, `i64`, `f64`, and
    /// `class_f64`) must quad-read VGPR operands with `quadReadLaneAt` + `ballot_ps_quad`
    /// rather than applying `dx.op.quadOp` to the compare predicate, so 64-bit
    /// `v_readfirstlane` waterfall loops never emit `quadOp` on `WaveReadLaneAt`-derived values.
    #[test]
    fn ps_cmp64_uses_quad_operand_reads_without_quad_op() {
        let ps = ps_target0();
        for wave64 in [false, true] {
            let code = ps_cmp64_waterfall_code(wave64);
            let k = kernel::translate_entry_rodata(
                &code,
                kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 },
                kernel::Entry::Pixel(ps.clone()),
                &[],
            )
            .unwrap_or_else(|e| panic!("translate wave64={wave64}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("validate wave64={wave64}: {e}"));
            let dis = validate::disassemble(&k.dxil).expect("disassemble");
            assert!(
                !dis.contains("dx.op.quadOp"),
                "64-bit PS compares (wave64={wave64}) must not emit dx.op.quadOp:\n{dis}"
            );
            assert!(
                dis.contains("dx.op.quadReadLaneAt"),
                "64-bit PS compares (wave64={wave64}) must quad-read VGPR operands via dx.op.quadReadLaneAt:\n{dis}"
            );
        }
    }

    /// End-to-end GPU verification of Direct DXIL 64-bit pixel-shader compares (`v_cmp_eq_u64`
    /// waterfall loop with `v_readfirstlane_b32`, `v_cmp_gt_i64`, `v_cmp_lt_f64`, `v_cmp_class_f64`,
    /// and `v_cmpx_ne_u64`) including edge quads containing helper lanes.
    #[test]
    fn gpu_ps_cmp64_waterfall_and_class_f64() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::graphics::{CompType, GraphicsIo, SemKind, SigElement, StageInfo};
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::recomp::runner;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;

        if !matches!(runner::wave32_supported(), Ok(true)) {
            return runner::skip_test("no wave32 GPU");
        }
        // Minimal pass-through VS outputting SV_Position from 2D POSITION.
        let mut s = Shader::new(Stage::Vertex, (6, 6));
        let mut io = GraphicsIo::new(Stage::Vertex);
        let pos = io.input(SigElement::user("POSITION", 0, CompType::F32, 2));
        let opos = io.output(SigElement::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
        let x = io.load_input(&mut s, pos, 0, 0);
        let y = io.load_input(&mut s, pos, 0, 1);
        let z = s.m.f32c(0.0f32.to_bits());
        let w = s.m.f32c(1.0f32.to_bits());
        for (c, v) in [x, y, z, w].into_iter().enumerate() {
            io.store_output(&mut s, opos, 0, c as u8, v);
        }
        let vs = s.finish_graphics(io, StageInfo::Vertex);
        validate::validate(&vs).expect("validate vs");

        let ps_code = ps_cmp64_waterfall_code(false);
        let ps = kernel::translate_entry_rodata(
            &ps_code,
            kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 },
            kernel::Entry::Pixel(ps_target0()),
            &[],
        )
        .expect("translate ps")
        .dxil;
        validate::validate(&ps).expect("validate ps");

        const SIZE: u32 = 8;
        const CLEAR: [f32; 4] = [-1.0, -1.0, -1.0, -1.0];
        let verts: [f32; 6] = [-1.0, -1.0, -1.0, 1.1, 1.1, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let px = match runner::draw(&vs, &ps, &layout, &verts, 8, &[], &[0; 4], SIZE, CLEAR) {
            Ok(p) => p,
            Err(e) if e.contains("no D3D12") || e.contains("adapter") => return runner::skip_test(&e),
            Err(e) => panic!("draw: {e}"),
        };
        for y in 0..SIZE as usize {
            for x in 0..SIZE as usize {
                let want = if x <= y {
                    [
                        (x + y * 16) as f32,
                        if y < 2 || (y == 2 && x < 4) { 1.0 } else { 0.0 },
                        if x < y { 1.0 } else { 0.0 },
                        1.0,
                    ]
                } else {
                    CLEAR
                };
                assert_eq!(px[y * SIZE as usize + x], want, "pixel ({x}, {y})");
            }
        }
    }
}

#[cfg(test)]
mod i16_clamp_mask_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp::runner;

    fn sat16(v: i32) -> u32 {
        v.clamp(-32768, 32767) as u32 & 0xFFFF
    }

    fn pk(lo: i16, hi: i16) -> u32 {
        (lo as u16 as u32) | ((hi as u16 as u32) << 16)
    }

    /// Direct DXIL `v_pk_add_i16`, `v_pk_sub_i16`, and `v_pk_mad_i16` with `CLAMP=1` must saturate
    /// via 32-bit signed comparisons and `select` over 16-bit masked values without `IMin`/`IMax`
    /// or `Int64Ops`.
    #[test]
    fn v_pk_i16_clamp_uses_masked_select_without_imin_imax() {
        const V: u64 = 256;
        let pk2 = |dst: u64| [("VDST", dst), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL_HI", 3), ("CLAMP", 1)];
        let mut code = rdna2::encode("V_PK_ADD_I16", "ENC_VOP3P", &pk2(4), None).unwrap();
        code.extend(rdna2::encode("V_PK_SUB_I16", "ENC_VOP3P", &pk2(5), None).unwrap());
        code.extend(
            rdna2::encode(
                "V_PK_MAD_I16",
                "ENC_VOP3P",
                &[("VDST", 6), ("SRC0", V), ("SRC1", V + 1), ("SRC2", V + 2), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("CLAMP", 1)],
                None,
            )
            .unwrap(),
        );
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("direct translate");
        if !validate::validator_supported() {
            validate::skip_validation();
            return;
        }
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(!dis.contains("64-bit integers"), "v_pk_*_i16 CLAMP must not require Int64Ops:\n{dis}");
        assert!(!dis.contains("@dx.op.binary.i32(i32 37,"), "v_pk_*_i16 CLAMP must not emit IMax:\n{dis}");
        assert!(!dis.contains("@dx.op.binary.i32(i32 38,"), "v_pk_*_i16 CLAMP must not emit IMin:\n{dis}");
        assert!(dis.contains("icmp sgt i32"), "v_pk_*_i16 CLAMP must compare against upper i16 bound:\n{dis}");
        assert!(dis.contains("icmp slt i32"), "v_pk_*_i16 CLAMP must compare against lower i16 bound:\n{dis}");
        assert!(dis.contains("select i1"), "v_pk_*_i16 CLAMP must saturate via select:\n{dis}");
    }

    /// Direct DXIL `v_pk_add_i16` / `v_pk_sub_i16` / `v_pk_mad_i16` with `CLAMP=1` (distinct source
    /// registers), plus `v_cvt_pk_i16_i32` and `v_cvt_i16_f16` controls across the saturation edges
    /// on the GPU: a negative saturated low half must not spill into bits [31:16]. With
    /// `IMax(IMin(t, 0x7FFF), -0x8000) & 0xFFFF`, NVIDIA Ampere (RTX 3070 616.56 / RTX 3060 610.88)
    /// returned e.g. `0xFFFF_FFFE` for `[-1, 1] - [1, 1]` instead of `0x0000_FFFE`.
    #[test]
    fn gpu_i16_clamp_negative_low_half_keeps_high_half() {
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        const V: u64 = 256;
        let pk2 = |dst: u64| [("VDST", dst), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL_HI", 3), ("CLAMP", 1)];
        let mut code = rdna2::encode("V_PK_ADD_I16", "ENC_VOP3P", &pk2(4), None).unwrap();
        code.extend(rdna2::encode("V_PK_SUB_I16", "ENC_VOP3P", &pk2(5), None).unwrap());
        code.extend(
            rdna2::encode(
                "V_PK_MAD_I16",
                "ENC_VOP3P",
                &[("VDST", 6), ("SRC0", V), ("SRC1", V + 1), ("SRC2", V + 9), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("CLAMP", 1)],
                None,
            )
            .unwrap(),
        );
        code.extend(rdna2::encode("V_CVT_PK_I16_I32", "ENC_VOP3", &[("VDST", 7), ("SRC0", V + 2), ("SRC1", V + 3)], None).unwrap());
        code.extend(rdna2::encode("V_CVT_I16_F16", "ENC_VOP1", &[("VDST", 8), ("SRC0", V + 10)], None).unwrap());
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("direct translate");

        // [a_lo, a_hi] and [b_lo, b_hi]; the remaining lanes take pseudo-random halves
        let pairs: [[i16; 4]; 16] = [
            [-1, 1, 1, 1],
            [-32768, 100, 1, -7],
            [-2, 3, -32768, 4],
            [5, 1, 1, 1],
            [32767, -32768, 1, -1],
            [-32768, 32767, -1, 1],
            [-32768, -32768, -32768, -32768],
            [32767, 32767, 32767, 32767],
            [-23, 0, 0, 0],
            [-100, 200, -100, 200],
            [0, 0, 0, 0],
            [-16384, 16384, -16385, 16384],
            [-1, -1, -1, -1],
            [100, -100, 200, 50],
            [-32767, 5, 2, 6],
            [1, -1, -32768, 32767],
        ];
        // [c_lo, c_hi] addends for `v_pk_mad_i16` (`sat16(a * b + c)`), exercising negative
        // in-range low halves, positive/negative saturation, and 32-bit intermediate cancellation.
        let mad_c: [[i16; 2]; 16] = [
            [-1, 0],
            [-1, 10],
            [0, 1],
            [-10, 0],
            [1, -1],
            [-32768, 1],
            [-32768, 32767],
            [32767, -32768],
            [-23, 5],
            [-20000, -32768],
            [0, 0],
            [0, 0],
            [-32768, -32768],
            [-32768, 1000],
            [-10, 7],
            [-1, 1],
        ];
        let cvt_pk: [(i32, i32); 8] =
            [(-1, 1), (-40000, 1), (40000, -40000), (-32768, 32767), (-32769, 32768), (5, 7), (i32::MIN, i32::MAX), (-23, -23)];
        // binary16 bits and the truncated, saturated result
        let cvt_h: [(u32, i16); 8] = [
            (0xBC00, -1),     // -1.0
            (0xCDC0, -23),    // -23.0
            (0xF8E2, -32768), // -40000.0
            (0x78E2, 32767),  // 40000.0
            (0xF800, -32768), // -32768.0
            (0xFBFF, -32768), // -65504.0
            (0x3C00, 1),      // 1.0
            (0x0000, 0),      // +0.0
        ];
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        let mut st = runner::KernelState::default();
        let mut want = Vec::new();
        for (lane, r) in st.vgpr.iter_mut().take(32).enumerate() {
            let (p, mc) = if lane < pairs.len() {
                (pairs[lane], mad_c[lane])
            } else {
                let (x, y, z) = (rnd(), rnd(), rnd());
                ([x as i16, (x >> 16) as i16, y as i16, (y >> 16) as i16], [z as i16, (z >> 16) as i16])
            };
            let (c0, c1) = if lane < cvt_pk.len() {
                cvt_pk[lane]
            } else {
                (rnd() as i32 >> (lane % 16), rnd() as i32 >> (lane % 13))
            };
            let (h, hv) = cvt_h[lane % cvt_h.len()];
            (r[0], r[1], r[2], r[3], r[9], r[10]) = (pk(p[0], p[1]), pk(p[2], p[3]), c0 as u32, c1 as u32, pk(mc[0], mc[1]), h);
            let (a, b, c) = ([p[0] as i32, p[1] as i32], [p[2] as i32, p[3] as i32], [mc[0] as i32, mc[1] as i32]);
            want.push([
                sat16(a[0] + b[0]) | (sat16(a[1] + b[1]) << 16),
                sat16(a[0] - b[0]) | (sat16(a[1] - b[1]) << 16),
                sat16(a[0] * b[0] + c[0]) | (sat16(a[1] * b[1] + c[1]) << 16),
                sat16(c0) | (sat16(c1) << 16),
                hv as u16 as u32,
            ]);
        }
        let res = runner::run(&dxil, &st, &[]).expect("GPU run");
        let names = ["v_pk_add_i16 clamp", "v_pk_sub_i16 clamp", "v_pk_mad_i16 clamp", "v_cvt_pk_i16_i32", "v_cvt_i16_f16"];
        let mut bad = Vec::new();
        for (lane, w) in want.iter().enumerate() {
            for (k, &e) in w.iter().enumerate() {
                let got = res.vgpr[lane][4 + k];
                if got != e {
                    bad.push(format!("lane {lane} {}: got {got:#010X}, want {e:#010X}", names[k]));
                }
            }
        }
        assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
    }
}

#[cfg(test)]
mod rcp_d_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp::runner;

    fn asm(list: &[(&str, &str, &[(&str, u64)])]) -> Vec<u8> {
        let mut code = Vec::new();
        for &(name, enc, fields) in list {
            code.extend(rdna2::encode(name, enc, fields, None).unwrap_or_else(|e| panic!("encode {name}: {e}")));
        }
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    }

    /// Direct DXIL `v_rcp_f64` and `v_rsq_f64` must guard NaN / ±0 / ±inf and scale finite
    /// operands via `frexp_exp_d` + `ldexp_d` before dividing (`rcp_d`, parity with HLSL #530).
    #[test]
    fn v_rcp_f64_and_v_rsq_f64_use_guarded_scaled_rcp_d() {
        const V: u64 = 256;
        let rcp_code = asm(&[("V_RCP_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)])]);
        let rsq_code = asm(&[("V_RSQ_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)])]);
        for wave64 in [false, true] {
            let ko = kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let rcp_dxil = kernel::translate(&rcp_code, ko).expect("translate v_rcp_f64");
            let rsq_dxil = kernel::translate(&rsq_code, ko).expect("translate v_rsq_f64");
            if !validate::validator_supported() {
                validate::skip_validation();
                return;
            }
            validate::validate(&rcp_dxil).expect("validate v_rcp_f64");
            validate::validate(&rsq_dxil).expect("validate v_rsq_f64");
            let dis = validate::disassemble(&rcp_dxil).expect("disassemble v_rcp_f64");
            assert!(dis.contains("fcmp oeq double"), "v_rcp_f64 must guard ±0 before dividing:\n{dis}");
            assert!(dis.contains("@dx.op.unaryBits.i32(i32 33"), "v_rcp_f64 must scale finite operands via frexp_exp_d:\n{dis}");
            assert!(dis.contains("fdiv double 1.000000e+00,"), "v_rcp_f64 must emit IEEE double division:\n{dis}");
            let rsq_dis = validate::disassemble(&rsq_dxil).expect("disassemble v_rsq_f64");
            let after_div = rsq_dis.split("fdiv double 1.000000e+00,").nth(1).unwrap_or("");
            assert!(after_div.contains("fmul double"), "v_rsq_f64 must rescale reciprocal via rcp_d:\n{rsq_dis}");
            assert!(after_div.contains("select i1"), "v_rsq_f64 must guard NaN/±0/±inf after dividing:\n{rsq_dis}");
        }
    }

    #[test]
    fn v_div_scale_fmas_fixup_f64_translate() {
        const V: u64 = 256;
        let code = asm(&[
            ("V_DIV_SCALE_F64", "VOP3_SDST_ENC", &[("VDST", 4), ("SDST", 106), ("SRC0", V + 2), ("SRC1", V + 2), ("SRC2", V)]),
            ("V_DIV_FMAS_F64", "ENC_VOP3", &[("VDST", 6), ("SRC0", V + 4), ("SRC1", V + 2), ("SRC2", V)]),
            ("V_DIV_FIXUP_F64", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 6), ("SRC1", V + 2), ("SRC2", V)]),
        ]);
        for wave64 in [false, true] {
            let ko = kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let dxil = kernel::translate(&code, ko).expect("translate the f64 division ops");
            if !validate::validator_supported() {
                validate::skip_validation();
                return;
            }
            validate::validate(&dxil).expect("validate the f64 division ops");
        }
    }

    /// Direct DXIL `v_rcp_f64` and `v_rsq_f64` on the GPU across special values (±0, ±inf, ±NaN,
    /// negatives), extremes (`±f64::MAX`, `±f64::MIN_POSITIVE`, subnormals) and finite normals.
    #[test]
    fn gpu_direct_rcp_f64_and_rsq_f64_edges() {
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        const V: u64 = 256;
        let code = asm(&[
            ("V_RCP_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)]),
            ("V_RSQ_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)]),
        ]);
        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        const INPUTS: [u64; 32] = [
            0x0000_0000_0000_0000, // +0.0
            0x8000_0000_0000_0000, // -0.0
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            0x7FF8_0000_0000_1234, // +qNaN with payload
            0xFFF8_0000_0000_5678, // -qNaN with payload
            (-1.0f64).to_bits(),
            (-4.0f64).to_bits(),
            f64::MAX.to_bits(),
            (-f64::MAX).to_bits(),
            f64::MIN_POSITIVE.to_bits(),
            (-f64::MIN_POSITIVE).to_bits(),
            0x0000_0000_0000_0001, // smallest +denormal
            0x8000_0000_0000_0001, // smallest -denormal
            0x000F_FFFF_FFFF_FFFF, // largest +denormal
            0x800F_FFFF_FFFF_FFFF, // largest -denormal
            0.25f64.to_bits(),
            0.5f64.to_bits(),
            (-0.5f64).to_bits(),
            1.0f64.to_bits(),
            2.5f64.to_bits(),
            (-1.5f64).to_bits(),
            3.0f64.to_bits(),
            4.0f64.to_bits(),
            9.0f64.to_bits(),
            123456789.75f64.to_bits(),
            (-4503599627370495.5f64).to_bits(),
            9223372036854775808.0f64.to_bits(),
            (-18446744073709551616.0f64).to_bits(),
            1e300f64.to_bits(),
            (-1e300f64).to_bits(),
            1e-300f64.to_bits(),
        ];
        let mut st = runner::KernelState::default();
        for (l, r) in st.vgpr.iter_mut().take(32).enumerate() {
            let bits = INPUTS[l];
            (r[0], r[1]) = (bits as u32, (bits >> 32) as u32);
        }
        let res = runner::run(&dxil, &st, &[]).expect("GPU run");
        let ulps = |got: f64, want: f64| -> u64 {
            if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
                0
            } else if got.is_nan() || want.is_nan() || got.is_sign_negative() != want.is_sign_negative() {
                u64::MAX
            } else {
                got.to_bits().abs_diff(want.to_bits())
            }
        };
        let mut bad = Vec::new();
        for (l, &bits) in INPUTS.iter().enumerate() {
            let x = f64::from_bits(bits);
            let v = &res.vgpr[l];
            let got_rcp = f64::from_bits(v[2] as u64 | (v[3] as u64) << 32);
            let got_rsq = f64::from_bits(v[4] as u64 | (v[5] as u64) << 32);
            if x.is_nan() && got_rcp.to_bits() != bits {
                bad.push(format!("lane {l} v_rcp_f64({bits:#018x}) = {:#018x}, want exact NaN payload", got_rcp.to_bits()));
            }
            if ulps(got_rcp, 1.0 / x) > 1 {
                bad.push(format!("lane {l} v_rcp_f64({x:e}) = {got_rcp:e} ({:#018x}), want {:e} ({:#018x})", got_rcp.to_bits(), 1.0 / x, (1.0 / x).to_bits()));
            }
            if ulps(got_rsq, 1.0 / x.sqrt()) > 2 {
                bad.push(format!("lane {l} v_rsq_f64({x:e}) = {got_rsq:e} ({:#018x}), want {:e} ({:#018x})", got_rsq.to_bits(), 1.0 / x.sqrt(), (1.0 / x.sqrt()).to_bits()));
            }
        }
        assert!(bad.is_empty(), "direct DXIL rcp_d edge failures:\n{}", bad.join("\n"));
    }
}

#[cfg(test)]
mod valu16_clamp_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp::runner;

    fn build_program(clamp: u64, opsel: u64) -> Vec<u8> {
        const V: u64 = 256;
        let ops: [(&str, u64, bool); 6] = [
            ("V_ADD_NC_U16", 4, false), ("V_SUB_NC_U16", 5, false),
            ("V_ADD_NC_I16", 6, false), ("V_SUB_NC_I16", 7, false),
            ("V_MAD_U16", 8, true), ("V_MAD_I16", 9, true),
        ];
        let mut code = Vec::new();
        for (name, dst, has_src2) in ops {
            let mut f = vec![("VDST", dst), ("SRC0", V), ("SRC1", V + 1), ("CLAMP", clamp), ("OP_SEL", opsel)];
            if has_src2 { f.push(("SRC2", V + 2)); }
            code.extend(rdna2::encode(name, "ENC_VOP3", &f, None).unwrap_or_else(|e| panic!("encode {name}: {e}")));
        }
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    }

    /// Direct DXIL `valu16` integer `CLAMP=1` must lower to 32-bit saturating clamps without
    /// `Int64Ops` and emit no clamps when `CLAMP=0`.
    #[test]
    fn valu16_int_clamp_emits_32bit_saturation_without_i64() {
        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let unclamped = kernel::translate(&build_program(0, 0), ko).expect("translate CLAMP=0");
        let clamped = kernel::translate(&build_program(1, 0b1011), ko).expect("translate CLAMP=1");
        if !validate::validator_supported() { return validate::skip_validation(); }
        validate::validate(&unclamped).expect("validate CLAMP=0");
        validate::validate(&clamped).expect("validate CLAMP=1");
        let dis0 = validate::disassemble(&unclamped).expect("disassemble CLAMP=0");
        let dis1 = validate::disassemble(&clamped).expect("disassemble CLAMP=1");
        for (tag, dis) in [("CLAMP=0", &dis0), ("CLAMP=1", &dis1)] {
            assert!(!dis.contains("64-bit integers"), "{tag} must not require Int64Ops:\n{dis}");
            let body = dis.split("define void @main()").nth(1).unwrap_or(dis).split("\n}\n").next().unwrap_or(dis);
            assert!(!body.contains(" i64 "), "{tag} must not emit i64 ops in @main:\n{body}");
        }
        for pat in ["@dx.op.binary.i32(i32 40,", "icmp ult i32", "icmp sgt i32", "icmp slt i32"] {
            assert!(!dis0.contains(pat), "CLAMP=0 should not emit {pat}:\n{dis0}");
            assert!(dis1.contains(pat), "CLAMP=1 must emit {pat}:\n{dis1}");
        }
        for pat in ["@dx.op.binary.i32(i32 37,", "@dx.op.binary.i32(i32 38,"] {
            assert!(!dis1.contains(pat), "CLAMP=1 should use icmp+select instead of IMax/IMin:\n{dis1}");
        }
    }

    /// GPU execution check across overflow/underflow/boundary inputs and `OP_SEL` half
    /// preservation for all 6 VOP3 16-bit integer ops (`CLAMP=0` and `CLAMP=1`).
    #[test]
    fn gpu_valu16_int_clamp_matches_reference() {
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        const CASES: [(u16, u16, u16); 8] = [
            (0xFFFF, 1, 0), (0, 1, 0xFFFF), (0xFFFF, 0xFFFF, 0xFFFF), (0x7FFF, 1, 0x7FFF),
            (0x8000, 0xFFFF, 0x8000), (0x8000, 1, 0x8000), (0x8000, 0x8000, 0x7FFF), (200, 200, (-8000i16) as u16),
        ];
        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        for (clamp, opsel) in [(0u64, 0u64), (1, 0), (1, 0b1011)] {
            let dxil = kernel::translate(&build_program(clamp, opsel), ko).expect("translate");
            let mut st = runner::KernelState::default();
            for (l, &(a, b, c)) in CASES.iter().enumerate() {
                let (v0, v1, v2) = if opsel == 0 {
                    (0x1111_0000 | a as u32, 0x2222_0000 | b as u32, 0x3333_0000 | c as u32)
                } else {
                    ((a as u32) << 16 | 0x1111, (b as u32) << 16 | 0x2222, 0x3333_0000 | c as u32)
                };
                (st.vgpr[l][0], st.vgpr[l][1], st.vgpr[l][2]) = (v0, v1, v2);
                for d in 4..10 { st.vgpr[l][d] = 0xBEEF_A55A; }
            }
            let res = runner::run(&dxil, &st, &[]).expect("GPU run");
            for (l, &(a, b, c)) in CASES.iter().enumerate() {
                let (ai, bi, ci) = (a as i16 as i32, b as i16 as i32, c as i16 as i32);
                let (au, bu, cu) = (a as u32, b as u32, c as u32);
                let want_h: [u16; 6] = if clamp == 1 {
                    [
                        a.saturating_add(b), a.saturating_sub(b),
                        (ai + bi).clamp(-32768, 32767) as i16 as u16, (ai - bi).clamp(-32768, 32767) as i16 as u16,
                        (au * bu + cu).min(0xFFFF) as u16, (ai * bi + ci).clamp(-32768, 32767) as i16 as u16,
                    ]
                } else {
                    [
                        a.wrapping_add(b), a.wrapping_sub(b), a.wrapping_add(b), a.wrapping_sub(b),
                        a.wrapping_mul(b).wrapping_add(c), a.wrapping_mul(b).wrapping_add(c),
                    ]
                };
                for (i, w) in want_h.into_iter().enumerate() {
                    let want = if opsel >> 3 & 1 == 1 { (w as u32) << 16 | 0xA55A } else { 0xBEEF_0000 | w as u32 };
                    assert_eq!(res.vgpr[l][4 + i], want, "clamp={clamp} opsel={opsel:#b} lane={l} op={i}");
                }
            }
        }
    }
}
