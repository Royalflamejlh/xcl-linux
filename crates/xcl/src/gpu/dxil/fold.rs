//! Console wave64 compute programs on GPUs of 32-lane waves without halves: each host lane
//! runs two console lanes (`docs/wave64-on-wave32.md`, "The folded form").
//!
//! [`fold`] rewrites a wave64 compute program into a wave32 program of the same effects,
//! which the translator then takes as any other wave32 program:
//!
//! - Host lane t of a host wave runs console lanes t and t + 32 of one console wave. VGPR v
//!   of console lane t + 32 is VGPR v + N of host lane t (N: the program's VGPR count).
//! - The console's EXEC lives in a spare SGPR pair, E. Each run of vector instructions runs
//!   twice: under EXEC = E.lo on the registers as they are, then under EXEC = E.hi on the
//!   twins. The second copy of an instruction with an implicit VCC is its VOP3 form naming
//!   VCC's upper dword; where there is none (DPP, SDWA, `v_div_fmas`) VCC's dwords trade
//!   places around it.
//! - A lane mask stays a 64-bit value in its register pair: the low dword is the first
//!   copy's ballot, the high dword the second's. Scalar code is the console's, EXEC renamed.
//! - Branches are the console's; a test of a 64-bit mask tests both dwords.
//! - `v_readlane`, `v_writelane` and `v_readfirstlane` go to the twin that holds the lane;
//!   `v_mbcnt` counts the whole low dword for the upper half.
//!
//! The entry ([`init`]) gives both lanes their thread ids and E its two words. A program the
//! rewrite does not cover (the reasons `fold` returns) keeps the split form.
//!
//! Ported from VIctory-NVIDIA (https://github.com/trustno1-coder/VIctory-NVIDIA, commit
//! 5fabb46e, GPL-3.0-or-later), `crates/victory-shader/src/fold.rs`; changed 2026-11-30 for
//! XCL's decoder, register numbering and entry.

use std::collections::{HashMap, HashSet};

use super::kernel::{inside_limits, ComputeStart};
use super::lower::Lw;
use super::module::{BinOp, Pred, Value};
use crate::gpu::rdna2::{self, field_value, Decoded, Variant};
use crate::gpu::recomp::CsInterface;

type Why = &'static str;

const VCC_LO: u8 = 106;
const VCC_HI: u8 = 107;
const NULL: u8 = 125;
const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
/// SCC among the register codes of [`Side`] (no SGPR has this code).
const SCC: u8 = 253;
/// Registers a thread of an NVIDIA GPU has: a host lane holds both console lanes' VGPRs.
const HOST_REGISTERS: u32 = 255;

/// Whether a wave64 compute program takes the folded form where the GPU has 32-lane waves
/// only: yes unless `XCL_WAVE64_FOLD=0` (the translated cache keys on it).
pub fn enabled() -> bool {
    #[cfg(test)]
    return ON_IN_TEST.with(|c| c.get());
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("XCL_WAVE64_FOLD").map_or(true, |v| v.trim() != "0"))
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static ON_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A folded program's console side, for its entry.
#[derive(Debug, Clone)]
pub struct Twins {
    /// VGPR v of console lane t + 32 is VGPR v + `base` of host lane t
    pub base: u32,
    pub cs: CsInterface,
    /// the upper copies of buffer accesses whose lane counts (ADD_TID): byte offsets
    pub upper_tid: Vec<u64>,
}

pub struct Folded {
    pub code: Vec<u8>,
    /// the host's group: one 32-lane wave for each console wave
    pub cs: CsInterface,
    pub twins: Twins,
}

/// The entry of a folded program, after `compute_init`: both console lanes' thread ids
/// (v0..v2 and their twins) and their EXEC words (in EXEC's two dwords, which the program's
/// first instructions move to E).
pub fn init(lw: &mut Lw, t: &Twins, st: &ComputeStart, tid: Value) {
    let [x, y, _] = t.cs.threads;
    let total: u32 = t.cs.threads.iter().product();
    let wave = lw.lshrc(tid, 5);
    let base = lw.shlc(wave, 6);
    lw.lane_plus_32 = t.upper_tid.clone();
    let lane = lw.lane;
    for half in 0..2u32 {
        let l = lw.addc(lane, 32 * half);
        let c = lw.add(base, l);
        let (kx, ky, kxy) = (lw.c(x), lw.c(y), lw.c(x * y));
        let gx = lw.bin(BinOp::URem, c, kx);
        let q = lw.bin(BinOp::UDiv, c, kx);
        let gy = lw.bin(BinOp::URem, q, ky);
        let gz = lw.bin(BinOp::UDiv, c, kxy);
        let inside = inside_limits(lw, t.cs.threads, st.groups, st.last, [gx, gy, gz]);
        let there = lw.cmpc(Pred::ULt, c, total);
        let on = lw.land(inside, there);
        let word = lw.s.wave_ballot(on)[0];
        let ci = lw.init.compute.as_mut().expect("the compute entry");
        ci.sgpr.insert(u32::from(EXEC_LO) + half, word);
        for (k, g) in [gx, gy, gz].into_iter().enumerate() {
            if k == 0 || t.cs.tid_components as usize > k {
                ci.vgpr.insert(half * t.base + k as u32, g);
            }
        }
    }
}

/// Which console half a copy of a vector instruction runs for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Half {
    /// lanes 0..31: the registers as they are
    A,
    /// lanes 32..63: the twins, VCC's upper dword named where the console's instruction names VCC
    B,
    /// lanes 32..63 with VCC's dwords swapped around the copy
    BSwap,
}

/// What [`valu_copy`] stops with when the upper half needs [`Half::BSwap`].
const NEEDS_SWAP: Why = "an implicit VCC only a swap names";

/// A source operand to assemble: a 9-bit operand code or a literal.
#[derive(Debug, Clone, Copy)]
enum Src {
    Code(u16),
    Lit(u32),
}

fn sgpr(c: u8) -> Src {
    Src::Code(u16::from(c))
}

fn vgpr(v: u32) -> Src {
    Src::Code(256 + v as u16)
}

fn int(k: i32) -> Src {
    match k {
        0..=64 => Src::Code(128 + k as u16),
        -16..=-1 => Src::Code((192 - k) as u16),
        _ => Src::Lit(k as u32),
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Machine code being written, with the branches still to resolve.
#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    /// (word of a branch, the console pc it goes to, the console pc of its instruction)
    branches: Vec<(usize, u64, u64)>,
    /// far jumps: (word of the `s_getpc_b64`, the console pc it goes to)
    far: Vec<(usize, u64)>,
}

impl Asm {
    fn put(&mut self, name: &str, enc: &str, fields: &[(&str, Src)]) {
        let mut lit = None;
        let f: Vec<(&str, u64)> = fields
            .iter()
            .map(|&(n, s)| match s {
                Src::Code(c) => (n, u64::from(c)),
                Src::Lit(l) => {
                    lit = Some(l);
                    (n, 255)
                }
            })
            .collect();
        let b = rdna2::encode(name, enc, &f, lit).unwrap_or_else(|e| panic!("{name}: {e}"));
        self.words.extend(words(&b));
    }

    fn sop1(&mut self, name: &str, d: u8, s: Src) {
        self.put(name, "ENC_SOP1", &[("SDST", sgpr(d)), ("SSRC0", s)]);
    }

    fn sop2(&mut self, name: &str, d: u8, a: Src, b: Src) {
        self.put(name, "ENC_SOP2", &[("SDST", sgpr(d)), ("SSRC0", a), ("SSRC1", b)]);
    }

    fn sopc(&mut self, name: &str, a: Src, b: Src) {
        self.put(name, "ENC_SOPC", &[("SSRC0", a), ("SSRC1", b)]);
    }

    fn sopp(&mut self, name: &str, imm: u16) {
        self.put(name, "ENC_SOPP", &[("SIMM16", Src::Code(imm))]);
    }

    fn mov(&mut self, d: u8, s: u8) {
        self.sop1("S_MOV_B32", d, sgpr(s));
    }

    fn branch(&mut self, name: &str, to: u64, origin: u64) {
        self.branches.push((self.words.len(), to, origin));
        self.sopp(name, 0);
    }

    /// The compiler's far jump through `p`, `p + 1` (five words, `rdna2::resolve_far_jumps`).
    fn far_jump(&mut self, p: u8, to: u64) {
        self.far.push((self.words.len(), to));
        self.sop1("S_GETPC_B64", p, int(0));
        self.sop2("S_ADD_U32", p, sgpr(p), Src::Lit(0));
        self.sop2("S_ADDC_U32", p + 1, sgpr(p + 1), int(0));
        self.sop1("S_SETPC_B64", 0, sgpr(p));
    }

    fn vop1(&mut self, name: &str, d: u32, s: Src) {
        self.put(name, "ENC_VOP1", &[("VDST", Src::Code(d as u16)), ("SRC0", s)]);
    }

    fn vop3(&mut self, name: &str, d: u32, a: Src, b: Src) {
        self.put(name, "ENC_VOP3", &[("VDST", Src::Code(d as u16)), ("SRC0", a), ("SRC1", b)]);
    }
}

/// What one copy of a vector instruction reads and writes of the console's scalar registers
/// (by console register code), for ordering the copies.
#[derive(Debug, Default, Clone)]
struct Side {
    words: Vec<u32>,
    reads: Vec<u8>,
    writes: Vec<u8>,
}

/// A vector instruction's two copies.
#[derive(Debug, Default, Clone)]
struct Twin {
    a: Side,
    b: Side,
    /// writes EXEC: the last of its run
    exec: bool,
    /// its upper copy is [`Half::BSwap`]'s
    vcc: bool,
    /// a run of its own: it writes memory, or swaps VCC
    store: bool,
    /// a run of its own whose upper copy goes first: the lower copy writes a scalar the
    /// upper one reads (`v_cmp_eq_i32 s[0:1], s0, v0`)
    upper_first: bool,
    /// a buffer access whose address can count the lane (ADD_TID)
    tid: bool,
}

fn meets(a: &[u8], b: &[u8]) -> bool {
    a.iter().any(|r| b.contains(r))
}

impl Twin {
    fn ordered(mut self) -> Result<Self, Why> {
        if meets(&self.a.writes, &self.b.reads) {
            if meets(&self.b.writes, &self.a.reads) {
                return Err("a vector instruction whose halves each write what the other reads");
            }
            self.upper_first = true;
        }
        Ok(self)
    }
}

/// Spare registers of the rewrite.
#[derive(Debug, Clone, Copy)]
struct Spare {
    /// VGPR offset of the twins
    n: u32,
    /// the console's EXEC (low dword; the high one follows)
    e: u8,
    /// SCC kept across a rewrite that changes it
    save: u8,
    /// VCC's dwords trading places
    swap: u8,
    t: [u8; 3],
    /// a pair for far jumps
    jp: u8,
}

/// The console's 1-dword scalar operand `c` in a vector instruction's copy for `half`.
fn data(c: u8, half: Half, x: &Spare) -> u8 {
    match (half, c) {
        (Half::A, EXEC_HI) => x.e + 1,
        (Half::B | Half::BSwap, EXEC_LO) => x.e,
        (Half::B | Half::BSwap, EXEC_HI) => EXEC_LO,
        (Half::BSwap, VCC_LO) => VCC_HI,
        (Half::BSwap, VCC_HI) => VCC_LO,
        _ => c,
    }
}

/// The dword of the console's lane mask at `c` that the copy for `half` reads or writes.
fn mask(c: u8, half: Half, x: &Spare) -> u8 {
    match half {
        _ if c == NULL => NULL,
        Half::A => data(c, half, x),
        Half::B | Half::BSwap => data(c + 1, half, x),
    }
}

/// The console code of the mask dword a copy for `half` uses (for ordering).
fn mask_console(c: u8, half: Half) -> u8 {
    match half {
        Half::A => c,
        Half::B | Half::BSwap => c + 1,
    }
}

/// A scalar operand code between runs of vector instructions: the console's EXEC is E.
fn scalar(c: u8, x: &Spare) -> u8 {
    match c {
        EXEC_LO => x.e,
        EXEC_HI => x.e + 1,
        _ => c,
    }
}

fn twin(v: u32, half: Half, x: &Spare) -> Result<u32, Why> {
    match half {
        Half::A => Ok(v),
        _ if v < x.n => Ok(v + x.n),
        _ => Err("a VGPR past the program's count"),
    }
}

/// A 9-bit source field of a vector instruction's copy; `dwords` of data.
fn source9(code: u32, dwords: u8, half: Half, x: &Spare, side: &mut Side) -> Result<u32, Why> {
    match code {
        0..=127 => {
            let c = code as u8;
            if c == NULL {
                return Ok(code);
            }
            if dwords == 1 {
                side.reads.push(c);
                return Ok(u32::from(data(c, half, x)));
            }
            side.reads.extend((0..dwords).map(|i| c + i));
            match c {
                EXEC_LO => Ok(u32::from(x.e)),
                VCC_LO if half == Half::BSwap => Err("VCC as 64-bit data of a vector instruction"),
                _ => Ok(code),
            }
        }
        251 | 252 | 254 => Err("vccz, execz or lds_direct as an operand"),
        253 => {
            side.reads.push(SCC);
            Ok(code)
        }
        128..=255 => Ok(code),
        _ => Ok(256 + twin(code - 256, half, x)?),
    }
}

/// A mask source field (carry-in, `v_cndmask_b32`'s selector).
fn mask9(code: u32, half: Half, x: &Spare, side: &mut Side) -> Result<u32, Why> {
    let upper = half != Half::A;
    match code {
        0..=127 => {
            let c = code as u8;
            if c != NULL {
                side.reads.push(mask_console(c, half));
            }
            Ok(u32::from(mask(c, half, x)))
        }
        // an inline integer sign-extends to 64 bits, a literal zero-extends
        128 => Ok(code),
        129..=192 | 255 if upper => Ok(128),
        129..=192 | 255 => Ok(code),
        193..=208 if upper => Ok(193),
        193..=208 => Ok(code),
        _ => Err("a float or special constant as a lane mask"),
    }
}

fn dwords(d: &Decoded, field: &str) -> u8 {
    d.ienc.operands.iter().find(|o| o.field == Some(field)).map_or(1, |o| o.size.div_ceil(32).max(1) as u8)
}

fn has(d: &Decoded, field: &str) -> bool {
    d.ienc.operands.iter().any(|o| o.field == Some(field))
}

/// The copy of VALU instruction `d` for `half`.
fn valu_copy(d: &Decoded, half: Half, x: &Spare, t: &mut Twin) -> Result<Side, Why> {
    let name = d.inst.name;
    let mut side = Side::default();
    let mut w = d.words.clone();
    let co_ci = name.ends_with("_CO_CI_U32");
    let carry_in = co_ci || name == "V_CNDMASK_B32";
    let cmpx = name.starts_with("V_CMPX");
    let vopc = d.enc.name == "ENC_VOPC";
    match d.enc.name {
        "ENC_VOP1" | "ENC_VOP2" | "ENC_VOPC" => {
            let src0 = w[0] & 0x1FF;
            let mut vsrc1_sgpr = false;
            match src0 {
                0xF9 => {
                    let mut ext = w[1];
                    let c0 = ext & 0xFF;
                    let c0 = if ext >> 23 & 1 == 1 { source9(c0, dwords(d, "SRC0"), half, x, &mut side)? & 0xFF } else { twin(c0, half, x)? };
                    ext = ext & !0xFF | c0;
                    vsrc1_sgpr = ext >> 31 & 1 == 1;
                    if vopc && cmpx {
                        if ext >> 15 & 1 == 1 {
                            return Err("an SDWA v_cmpx with a scalar destination");
                        }
                        t.exec = true;
                    } else if vopc {
                        if ext >> 15 & 1 == 1 {
                            let sd = (ext >> 8 & 0x7F) as u8;
                            if sd != NULL {
                                side.writes.push(mask_console(sd, half));
                            }
                            ext = ext & !(0x7F << 8) | u32::from(mask(sd, half, x)) << 8;
                        } else {
                            side.writes.push(mask_console(VCC_LO, half));
                            if half == Half::B {
                                ext = ext & !(0xFF << 8) | (1 << 15 | u32::from(VCC_HI) << 8);
                            }
                        }
                    }
                    w[1] = ext;
                }
                0xFA | 0xE9 | 0xEA => w[1] = w[1] & !0xFF | twin(w[1] & 0xFF, half, x)?,
                _ => w[0] = w[0] & !0x1FF | source9(src0, dwords(d, "SRC0"), half, x, &mut side)?,
            }
            if d.enc.name != "ENC_VOP1" {
                let c1 = w[0] >> 9 & 0xFF;
                let c1 = if vsrc1_sgpr { source9(c1, dwords(d, "VSRC1"), half, x, &mut side)? & 0xFF } else { twin(c1, half, x)? };
                w[0] = w[0] & !(0xFF << 9) | c1 << 9;
            }
            if !vopc {
                w[0] = w[0] & !(0xFF << 17) | twin(w[0] >> 17 & 0xFF, half, x)? << 17;
            } else if src0 != 0xF9 {
                if cmpx {
                    t.exec = true;
                } else {
                    side.writes.push(mask_console(VCC_LO, half));
                }
            }
            if d.enc.name == "ENC_VOP2" && carry_in {
                side.reads.push(mask_console(VCC_LO, half));
                if co_ci {
                    side.writes.push(mask_console(VCC_LO, half));
                }
            }
        }
        _ => {
            let vop3 = d.enc.name != "ENC_VOP3P";
            let dst = w[0] & 0xFF;
            if vop3 && name.starts_with("V_CMP") {
                let dst = dst as u8;
                if cmpx && dst != EXEC_LO {
                    return Err("a VOP3 v_cmpx with another destination");
                }
                if dst == EXEC_LO {
                    t.exec = true;
                } else if dst != NULL {
                    side.writes.push(mask_console(dst, half));
                }
                w[0] = w[0] & !0xFF | u32::from(mask(dst, half, x));
            } else {
                w[0] = w[0] & !0xFF | twin(dst, half, x)?;
            }
            if d.enc.name == "VOP3_SDST_ENC" {
                let s = (w[0] >> 8 & 0x7F) as u8;
                if s == EXEC_LO {
                    return Err("a carry into EXEC");
                }
                if s != NULL {
                    side.writes.push(mask_console(s, half));
                }
                w[0] = w[0] & !(0x7F << 8) | u32::from(mask(s, half, x)) << 8;
            }
            let mut w1 = w[1];
            for (i, field) in ["SRC0", "SRC1", "SRC2"].into_iter().enumerate().filter(|(_, f)| has(d, f)) {
                let f = w1 >> (9 * i) & 0x1FF;
                let g = if vop3 && i == 2 && carry_in { mask9(f, half, x, &mut side)? } else { source9(f, dwords(d, field), half, x, &mut side)? };
                w1 = w1 & !(0x1FF << (9 * i)) | g << (9 * i);
            }
            w[1] = w1;
            // a literal mask operand became an inline 0: the literal goes with it
            if w.len() == 3 && !(0..3).any(|i| w1 >> (9 * i) & 0x1FF == 255) {
                w.truncate(2);
            }
        }
    }
    if name.starts_with("V_DIV_FMAS") {
        if half == Half::B {
            return Err(NEEDS_SWAP);
        }
        side.reads.push(mask_console(VCC_LO, half));
    }
    // the upper half of an implicit VCC: the VOP3 form, which names VCC's upper dword
    let implicit = if vopc { !cmpx && w[0] & 0x1FF != 0xF9 } else { d.enc.name == "ENC_VOP2" && carry_in };
    if half == Half::B && implicit {
        let src0 = w[0] & 0x1FF;
        if matches!(src0, 0xF9 | 0xFA | 0xE9 | 0xEA) {
            return Err(NEEDS_SWAP);
        }
        let (src0, src1, dst) = (u64::from(src0), u64::from(256 + (w[0] >> 9 & 0xFF)), u64::from(w[0] >> 17 & 0xFF));
        let hi = u64::from(VCC_HI);
        let lit = (src0 == 255).then(|| w[1]);
        let b = if vopc {
            rdna2::encode(name, "ENC_VOP3", &[("VDST", hi), ("SRC0", src0), ("SRC1", src1)], lit)
        } else if co_ci {
            rdna2::encode(name, "VOP3_SDST_ENC", &[("VDST", dst), ("SDST", hi), ("SRC0", src0), ("SRC1", src1), ("SRC2", hi)], lit)
        } else {
            rdna2::encode(name, "ENC_VOP3", &[("VDST", dst), ("SRC0", src0), ("SRC1", src1), ("SRC2", hi)], lit)
        };
        w = words(&b.map_err(|_| "an opcode without a VOP3 form")?);
    }
    if t.exec {
        side.writes.push(mask_console(EXEC_LO, half));
    }
    side.words = w;
    Ok(side)
}

/// `v_mbcnt_lo/hi_u32_b32 d, mask, add`: lane t's count of the mask's bits below it. Lanes
/// 0..31 count the low dword's and nothing of the high; lanes 32..63 all of the low dword
/// (`v_bcnt_u32_b32`) and the high dword's below t (a low count of it).
fn mbcnt(d: &Decoded, x: &Spare) -> Result<Twin, Why> {
    let mut t = Twin::default();
    let src = |code: u32| if code == 255 { Src::Lit(d.literal.unwrap_or(0)) } else { Src::Code(code as u16) };
    let (f0, f1) = (d.words[1] & 0x1FF, d.words[1] >> 9 & 0x1FF);
    let hi = d.inst.name == "V_MBCNT_HI_U32_B32";
    for half in [Half::A, Half::B] {
        let mut side = Side::default();
        let s0 = src(source9(f0, 1, half, x, &mut side)?);
        let s1 = src(source9(f1, 1, half, x, &mut side)?);
        let vd = twin(d.words[0] & 0xFF, half, x)?;
        let mut a = Asm::default();
        match (half, hi) {
            (Half::A, false) => a.vop3("V_MBCNT_LO_U32_B32", vd, s0, s1),
            (Half::A, true) => a.vop1("V_MOV_B32", vd, s1),
            (_, false) => a.vop3("V_BCNT_U32_B32", vd, s0, s1),
            (_, true) => a.vop3("V_MBCNT_LO_U32_B32", vd, s0, s1),
        }
        side.words = a.words;
        match half {
            Half::A => t.a = side,
            _ => t.b = side,
        }
    }
    Ok(t)
}

fn writes_memory(d: &Decoded) -> bool {
    let name = d.inst.name;
    match d.enc.name {
        "ENC_DS" => !(name.starts_with("DS_READ") || name.starts_with("DS_SWIZZLE")),
        "ENC_MIMG" => !["IMAGE_LOAD", "IMAGE_SAMPLE", "IMAGE_GATHER", "IMAGE_GET_", "IMAGE_BVH"].iter().any(|p| name.starts_with(p)),
        _ => !name.contains("_LOAD_"),
    }
}

/// The copy of vector memory instruction `d` for `half`: its VGPRs moved to the twins for
/// the upper half.
fn memory_copy(d: &Decoded, half: Half, x: &Spare) -> Result<Side, Why> {
    let name = d.inst.name;
    let f = |n: &str| field_value(d.enc, &d.words, n) == Some(1);
    let refused = match d.enc.name {
        "ENC_DS" if f("GDS") || name.contains("ADDTID") || name.starts_with("DS_GWS") || matches!(name, "DS_APPEND" | "DS_CONSUME" | "DS_ORDERED_COUNT") => {
            Some("an LDS operation on the wave's lanes or the GDS")
        }
        "ENC_DS" if name.contains("PERMUTE") => Some("ds_(b)permute"),
        "ENC_MUBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL" if f("LDS") => Some("a load into LDS"),
        "ENC_FLAT_SCRATCH" => Some("scratch"),
        _ => None,
    };
    if let Some(why) = refused {
        return Err(why);
    }
    let (reads, _) = rdna2::sgpr_uses(d);
    if reads.iter().any(|&r| matches!(r as u8, VCC_LO | VCC_HI | EXEC_LO | EXEC_HI)) {
        return Err("EXEC or VCC as a memory instruction's operand");
    }
    let mut w = d.words.clone();
    let mut byte = |i: usize, shift: u32| -> Result<(), Why> {
        w[i] = w[i] & !(0xFF << shift) | twin(w[i] >> shift & 0xFF, half, x)? << shift;
        Ok(())
    };
    match d.enc.name {
        "ENC_MIMG" => {
            byte(1, 0)?;
            byte(1, 8)?;
            for i in 2..d.words.len() {
                for shift in [0, 8, 16, 24] {
                    byte(i, shift)?;
                }
            }
        }
        "ENC_MUBUF" | "ENC_MTBUF" => {
            if f("OFFEN") || f("IDXEN") {
                byte(1, 0)?;
            }
            byte(1, 8)?;
        }
        _ => {
            for (field, shift) in [("ADDR", 0), ("DATA0", 8), ("DATA", 8), ("DATA1", 16), ("VDST", 24)] {
                if has(d, field) {
                    byte(1, shift)?;
                }
            }
        }
    }
    Ok(Side { words: w, reads: reads.into_iter().map(|r| r as u8).collect(), writes: Vec::new() })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    Stop,
    Jump(u64),
    Branch(u64),
}

fn flow(d: &Decoded) -> Result<Flow, Why> {
    let name = d.inst.name;
    if matches!(name, "S_CALL_B64" | "S_SWAPPC_B64" | "S_RFE_B64") || name == "S_SETPC_B64" && d.far_target.is_none() {
        return Err("a call or an indirect jump");
    }
    if name.starts_with("S_SUBVECTOR_LOOP") {
        return Err("s_subvector_loop");
    }
    Ok(match rdna2::branch_target(d) {
        Some(t) if name == "S_BRANCH" || d.far_target.is_some() => Flow::Jump(t),
        Some(t) => Flow::Branch(t),
        None if name.starts_with("S_ENDPGM") => Flow::Stop,
        None => Flow::Next,
    })
}

fn scc_use(d: &Decoded) -> (bool, bool) {
    let op = |input: bool| d.ienc.operands.iter().any(|o| o.ty == "OPR_SSRC_SPECIAL_SCC" && if input { o.input } else { o.output });
    let named = ["SRC0", "SRC1", "SRC2", "SSRC0", "SSRC1"].iter().any(|f| has(d, f) && field_value(d.enc, &d.words, f) == Some(253))
        || d.variant == Variant::Sdwa && d.words[1] & 0xFF == 253;
    (op(true) || named, op(false))
}

/// Whether SCC is live after each instruction of `list`.
fn scc_live(list: &[Decoded], succs: &[Vec<usize>]) -> Vec<bool> {
    let n = list.len();
    let uses: Vec<(bool, bool)> = list.iter().map(scc_use).collect();
    let (mut live_in, mut live_out) = (vec![false; n], vec![false; n]);
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let out = succs[i].iter().any(|&s| live_in[s]);
            let inn = uses[i].0 || out && !uses[i].1;
            if out != live_out[i] || inn != live_in[i] {
                live_out[i] = out;
                live_in[i] = inn;
                changed = true;
            }
        }
    }
    live_out
}

/// The rewrite's state: the code so far and the run of vector instructions not yet written.
struct Fold<'a> {
    x: Spare,
    out: Asm,
    run: Vec<Twin>,
    /// console instructions whose branches are far jumps
    far: &'a HashSet<u64>,
    /// where the upper copies of `Twin::tid` accesses start (words)
    tids: Vec<usize>,
}

impl Fold<'_> {
    /// A branch of the console instruction at `origin` to `to`; a far jump where `origin` is
    /// in `far` (SCC must then be free after it).
    fn jump(&mut self, name: &str, to: u64, origin: u64, scc_live: bool) -> Result<(), Why> {
        if !self.far.contains(&origin) {
            self.out.branch(name, to, origin);
            return Ok(());
        }
        if scc_live {
            return Err("a far branch where SCC is live");
        }
        if name != "S_BRANCH" {
            let not = match name {
                "S_CBRANCH_SCC0" => "S_CBRANCH_SCC1",
                "S_CBRANCH_SCC1" => "S_CBRANCH_SCC0",
                "S_CBRANCH_EXECZ" => "S_CBRANCH_EXECNZ",
                _ => "S_CBRANCH_EXECZ",
            };
            self.out.sopp(not, 5);
        }
        self.out.far_jump(self.x.jp, to);
        Ok(())
    }

    fn save(&mut self, live: bool) {
        if live {
            self.out.sop2("S_CSELECT_B32", self.x.save, int(1), int(0));
        }
    }

    fn restore(&mut self, live: bool) {
        if live {
            self.out.sopc("S_CMP_LG_U32", sgpr(self.x.save), int(0));
        }
    }

    fn swap_vcc(&mut self) {
        let s = self.x.swap;
        self.out.mov(s, VCC_LO);
        self.out.mov(VCC_LO, VCC_HI);
        self.out.mov(VCC_HI, s);
    }

    /// Whether `t` can join the run without reordering what the console orders.
    fn joins(&self, t: &Twin) -> bool {
        if t.store || t.upper_first || self.run.iter().any(|j| j.store || j.exec || j.upper_first) {
            return self.run.is_empty();
        }
        self.run.iter().all(|j| !meets(&t.a.writes, &j.b.reads) && !meets(&t.a.writes, &j.b.writes) && !meets(&j.b.writes, &t.a.reads))
    }

    fn push(&mut self, t: Twin) {
        if !self.joins(&t) {
            self.flush();
        }
        let last = t.exec || t.store || t.upper_first;
        self.run.push(t);
        if last {
            self.flush();
        }
    }

    /// Writes the run: lanes 0..31, then 32..63.
    fn flush(&mut self) {
        let run = std::mem::take(&mut self.run);
        if run.is_empty() {
            return;
        }
        let exec = run.iter().any(|t| t.exec);
        let vcc = run.iter().any(|t| t.vcc);
        if run.iter().any(|t| t.upper_first) {
            self.upper_copies(&run, exec, vcc);
            self.lower_copies(&run, exec);
        } else {
            self.lower_copies(&run, exec);
            self.upper_copies(&run, exec, vcc);
        }
    }

    fn lower_copies(&mut self, run: &[Twin], exec: bool) {
        let e = self.x.e;
        self.out.mov(EXEC_LO, e);
        for t in run {
            self.out.words.extend(&t.a.words);
        }
        if exec {
            self.out.mov(e, EXEC_LO);
        }
    }

    fn upper_copies(&mut self, run: &[Twin], exec: bool, vcc: bool) {
        let e = self.x.e;
        if vcc {
            self.swap_vcc();
        }
        self.out.mov(EXEC_LO, e + 1);
        for t in run {
            if t.tid {
                self.tids.push(self.out.words.len());
            }
            self.out.words.extend(&t.b.words);
        }
        if exec {
            self.out.mov(e + 1, EXEC_LO);
        }
        if vcc {
            self.swap_vcc();
        }
    }

    /// Lane reads and writes: each half's lane is in its own twin.
    fn lanes(&mut self, d: &Decoded, live: bool) -> Result<(), Why> {
        let x = self.x;
        let (n, e) = (x.n, x.e);
        let [t0, t1, t2] = x.t;
        let f = |name: &str| field_value(d.enc, &d.words, name).unwrap_or(0) as u32;
        let src = |code: u32| -> Result<Src, Why> {
            match code {
                0..=127 => Ok(sgpr(scalar(code as u8, &x))),
                255 => Ok(Src::Lit(d.literal.unwrap_or(0))),
                128..=208 | 240..=248 => Ok(Src::Code(code as u16)),
                _ => Err("an operand a lane instruction cannot have"),
            }
        };
        // the lane's half (1: the twins) and number there, for a constant lane
        let fixed = |code: u32| (128..=192).contains(&code).then(|| ((code - 128) >> 5 & 1, (code - 128 & 31) as i32));
        let (s0, lane) = (f("SRC0"), f("SRC1"));
        match d.inst.name {
            "V_WRITELANE_B32" => {
                let reg = f("VDST");
                twin(reg, Half::B, &x)?;
                let s = src(s0)?;
                if let Some((half, k)) = fixed(lane) {
                    self.out.vop3("V_WRITELANE_B32", reg + half * n, s, int(k));
                } else if lane < 128 {
                    let l = scalar(lane as u8, &x);
                    self.save(live);
                    self.out.sop2("S_AND_B32", t2, sgpr(l), int(31));
                    self.out.vop3("V_READLANE_B32", u32::from(t0), vgpr(reg), sgpr(t2));
                    self.out.vop3("V_READLANE_B32", u32::from(t1), vgpr(reg + n), sgpr(t2));
                    self.out.sopc("S_BITCMP1_B32", sgpr(l), int(5));
                    self.out.sop2("S_CSELECT_B32", t0, sgpr(t0), s);
                    self.out.sop2("S_CSELECT_B32", t1, s, sgpr(t1));
                    self.out.vop3("V_WRITELANE_B32", reg, sgpr(t0), sgpr(t2));
                    self.out.vop3("V_WRITELANE_B32", reg + n, sgpr(t1), sgpr(t2));
                    self.restore(live);
                } else {
                    return Err("a lane write to a lane given otherwise");
                }
            }
            name => {
                let dst = scalar(f("VDST") as u8, &x);
                if s0 < 256 {
                    self.out.sop1("S_MOV_B32", dst, src(s0)?);
                    return Ok(());
                }
                let reg = s0 - 256;
                twin(reg, Half::B, &x)?;
                if name == "V_READFIRSTLANE_B32" {
                    self.out.mov(EXEC_LO, e);
                    self.out.vop1("V_READFIRSTLANE_B32", u32::from(t0), vgpr(reg));
                    self.out.mov(EXEC_LO, e + 1);
                    self.out.vop1("V_READFIRSTLANE_B32", u32::from(t1), vgpr(reg + n));
                    self.save(live);
                    // the upper half's only where no lane of the lower half is active
                    self.out.sopc("S_CMP_LG_U32", sgpr(e), int(0));
                    self.out.sop2("S_CSELECT_B32", t1, sgpr(t0), sgpr(t1));
                    self.out.sopc("S_CMP_LG_U32", sgpr(e + 1), int(0));
                    self.out.sop2("S_CSELECT_B32", dst, sgpr(t1), sgpr(t0));
                    self.restore(live);
                } else if let Some((half, k)) = fixed(lane) {
                    self.out.vop3("V_READLANE_B32", u32::from(dst), vgpr(reg + half * n), int(k));
                } else if lane < 128 {
                    let l = scalar(lane as u8, &x);
                    self.save(live);
                    self.out.sop2("S_AND_B32", t2, sgpr(l), int(31));
                    self.out.vop3("V_READLANE_B32", u32::from(t0), vgpr(reg), sgpr(t2));
                    self.out.vop3("V_READLANE_B32", u32::from(t1), vgpr(reg + n), sgpr(t2));
                    self.out.sopc("S_BITCMP1_B32", sgpr(l), int(5));
                    self.out.sop2("S_CSELECT_B32", dst, sgpr(t1), sgpr(t0));
                    self.restore(live);
                } else {
                    return Err("a lane read of a lane given otherwise");
                }
            }
        }
        Ok(())
    }

    /// A scalar instruction (the console's EXEC renamed to E).
    fn scalar_inst(&mut self, d: &Decoded, live: bool, flow: Flow) -> Result<(), Why> {
        let name = d.inst.name;
        let x = self.x;
        let e = x.e;
        let [t0, t1, t2] = x.t;
        let next = d.pc + d.len as u64;
        match (d.enc.name, flow) {
            ("ENC_SOPP", Flow::Jump(t)) => return self.jump("S_BRANCH", t, d.pc, live),
            ("ENC_SOPP", Flow::Branch(t)) => {
                let (lo, hi) = match name {
                    "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => return self.jump(name, t, d.pc, live),
                    "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => (e, e + 1),
                    "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => (VCC_LO, VCC_HI),
                    _ => return Err("a debug branch"),
                };
                let (zb, nzb) = ("S_CBRANCH_EXECZ", "S_CBRANCH_EXECNZ");
                let on_zero = if name.ends_with("NZ") { nzb } else { zb };
                if !live {
                    self.out.sop2("S_OR_B32", EXEC_LO, sgpr(lo), sgpr(hi));
                    return self.jump(on_zero, t, d.pc, live);
                }
                // SCC stays the console's: one dword at a time
                self.out.mov(EXEC_LO, lo);
                if on_zero == zb {
                    self.out.branch(nzb, next, d.pc);
                } else {
                    self.jump(nzb, t, d.pc, live)?;
                }
                self.out.mov(EXEC_LO, hi);
                return self.jump(on_zero, t, d.pc, live);
            }
            ("ENC_SOPP", _) => {
                self.out.words.extend(&d.words);
                return Ok(());
            }
            ("ENC_SMEM", _) => {
                let (r, w) = rdna2::sgpr_uses(d);
                if r.iter().chain(&w).any(|&c| matches!(c as u8, EXEC_LO | EXEC_HI)) {
                    return Err("EXEC as a scalar memory operand");
                }
                self.out.words.extend(&d.words);
                return Ok(());
            }
            ("ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK", _) => {}
            _ => return Err("an unexpected scalar encoding"),
        }
        let f = |name: &str| field_value(d.enc, &d.words, name).unwrap_or(0) as u32;
        if name == "S_GETPC_B64" {
            // the console's address, which its constant data is found from
            let dst = scalar(f("SDST") as u8, &x);
            let delta = next as i64 - 4 * (self.out.words.len() as i64 + 1);
            self.out.sop1("S_GETPC_B64", dst, int(0));
            self.save(live);
            self.out.sop2("S_ADD_U32", dst, sgpr(dst), Src::Lit(delta as u32));
            self.out.sop2("S_ADDC_U32", dst + 1, sgpr(dst + 1), int(if delta < 0 { -1 } else { 0 }));
            self.restore(live);
            return Ok(());
        }
        if let Flow::Jump(t) = flow {
            return self.jump("S_BRANCH", t, d.pc, live);
        }
        if name.starts_with("S_MOVREL") {
            return Err("a relative register move");
        }
        if name.ends_with("EXEC_B32") {
            return Err("a wave32 EXEC operation in a wave64 program");
        }
        if let Some(stem) = name.strip_suffix("_SAVEEXEC_B64").or_else(|| name.strip_suffix("_WREXEC_B64")) {
            let (lo, hi) = match f("SSRC0") {
                c @ 0..=127 if c as u8 == NULL => (sgpr(NULL), sgpr(NULL)),
                c @ 0..=127 => (sgpr(scalar(c as u8, &x)), sgpr(scalar(c as u8, &x) + 1)),
                c @ 128..=192 => (Src::Code(c as u16), int(0)),
                c @ 193..=208 => (Src::Code(c as u16), int(-1)),
                255 => (Src::Lit(d.literal.unwrap_or(0)), int(0)),
                _ => return Err("a float or special constant as a 64-bit scalar operand"),
            };
            // (operation, whether EXEC is its first operand)
            let (op, exec_first) = match stem {
                "S_AND" => ("S_AND_B32", false),
                "S_OR" => ("S_OR_B32", false),
                "S_XOR" => ("S_XOR_B32", false),
                "S_ANDN2" => ("S_ANDN2_B32", false),
                "S_ORN2" => ("S_ORN2_B32", false),
                "S_NAND" => ("S_NAND_B32", false),
                "S_NOR" => ("S_NOR_B32", false),
                "S_XNOR" => ("S_XNOR_B32", false),
                "S_ANDN1" => ("S_ANDN2_B32", true),
                "S_ORN1" => ("S_ORN2_B32", true),
                _ => return Err("an EXEC operation the rewrite does not know"),
            };
            for (k, (t, s)) in [(t0, lo), (t1, hi)].into_iter().enumerate() {
                let ek = sgpr(e + k as u8);
                if exec_first {
                    self.out.sop2(op, t, ek, s);
                } else {
                    self.out.sop2(op, t, s, ek);
                }
            }
            let dst = f("SDST") as u8;
            let old = name.contains("SAVEEXEC");
            if old && dst != NULL {
                self.out.mov(scalar(dst, &x), e);
                self.out.mov(scalar(dst, &x) + 1, e + 1);
            }
            self.out.mov(e, t0);
            self.out.mov(e + 1, t1);
            if !old && dst != NULL {
                self.out.mov(scalar(dst, &x), t0);
                self.out.mov(scalar(dst, &x) + 1, t1);
            }
            if live {
                self.out.sop2("S_OR_B32", t2, sgpr(t0), sgpr(t1));
            }
            return Ok(());
        }
        let mut w = d.words.clone();
        let mut rename = |shift: u32, bits: u32| -> Result<(), Why> {
            let m = (1 << bits) - 1;
            let c = w[0] >> shift & m;
            let c = match c {
                251 | 252 | 254 if bits == 8 => return Err("vccz, execz or lds_direct as an operand"),
                0..=127 => u32::from(scalar(c as u8, &x)),
                _ => c,
            };
            w[0] = w[0] & !(m << shift) | c << shift;
            Ok(())
        };
        if d.enc.name != "ENC_SOPC" {
            rename(16, 7)?;
        }
        if d.enc.name != "ENC_SOPK" {
            rename(0, 8)?;
        }
        if matches!(d.enc.name, "ENC_SOP2" | "ENC_SOPC") {
            rename(8, 8)?;
        }
        self.out.words.extend(&w);
        Ok(())
    }
}

/// Seven scalar registers no instruction of the program names: two pairs, five single ones.
fn spare_sgprs(list: &[Decoded]) -> Result<([u8; 2], [u8; 5]), Why> {
    let mut used = [false; 128];
    for d in list {
        let (r, w) = rdna2::sgpr_uses(d);
        for c in r.into_iter().chain(w) {
            used[c as usize] = true;
        }
        // an SDWA instruction's scalar operands, which `sgpr_uses` does not list (pairs at most)
        if d.variant == Variant::Sdwa {
            let ext = d.words[1];
            let sd = d.enc.name == "ENC_VOPC" && ext >> 15 & 1 == 1;
            for (on, c) in [(ext >> 23 & 1 == 1, ext & 0xFF), (ext >> 31 & 1 == 1, d.words[0] >> 9 & 0xFF), (sd, ext >> 8 & 0x7F)] {
                if on && c < 127 {
                    used[c as usize..c as usize + 2].fill(true);
                }
            }
        }
    }
    let mut free = (0..=105u8).rev().filter(|&c| !used[usize::from(c)]);
    let mut pairs = [0u8; 2];
    let mut rest = Vec::new();
    let mut k = 0;
    while k < 2 || rest.len() < 5 {
        let c = free.next().ok_or("no spare scalar registers")?;
        if k < 2 && c % 2 == 1 && c > 0 && !used[usize::from(c - 1)] {
            free.next();
            pairs[k] = c - 1;
            k += 1;
        } else {
            rest.push(c);
        }
    }
    Ok((pairs, [rest[0], rest[1], rest[2], rest[3], rest[4]]))
}

/// The program's VGPR count: one past the highest it names.
fn vgprs(list: &[Decoded]) -> u32 {
    list.iter()
        .flat_map(|d| {
            let (r, w) = rdna2::vgpr_uses(d);
            let tfe = u64::from(field_value(d.enc, &d.words, "TFE") == Some(1) || field_value(d.enc, &d.words, "LWE") == Some(1));
            r.into_iter().chain(w.into_iter().map(move |v| v + tfe))
        })
        .max()
        .map_or(0, |v| v as u32 + 1)
}

fn emit(list: &[Decoded], flows: &[Flow], leaders: &HashSet<u64>, live: &[bool], x: Spare, far: &HashSet<u64>) -> Result<(Vec<u32>, Vec<u64>, Vec<usize>), Why> {
    let mut f = Fold { x, out: Asm::default(), run: Vec::new(), far, tids: Vec::new() };
    f.out.mov(x.e, EXEC_LO);
    f.out.mov(x.e + 1, EXEC_HI);
    let mut at: HashMap<u64, usize> = HashMap::new();
    for (i, d) in list.iter().enumerate() {
        if leaders.contains(&d.pc) {
            f.flush();
        }
        at.insert(d.pc, f.out.words.len());
        let name = d.inst.name;
        if matches!(name, "S_NOP" | "S_INST_PREFETCH" | "S_CLAUSE" | "V_NOP" | "V_PIPEFLUSH" | "V_CLREXCP") || name.starts_with("S_WAITCNT") {
            continue;
        }
        match d.enc.name {
            "ENC_VOP1" | "ENC_VOP2" | "ENC_VOPC" | "ENC_VOP3" | "ENC_VOP3P" | "VOP3_SDST_ENC" => match name {
                "V_READLANE_B32" | "V_WRITELANE_B32" | "V_READFIRSTLANE_B32" => {
                    f.flush();
                    f.lanes(d, live[i])?;
                }
                "V_MBCNT_LO_U32_B32" | "V_MBCNT_HI_U32_B32" => f.push(mbcnt(d, &x)?),
                _ if name.starts_with("V_INTERP") || name.starts_with("V_MOVREL") || name == "V_SWAPREL_B32" => {
                    return Err("an interpolation or a relative register move");
                }
                _ => {
                    let mut t = Twin::default();
                    t.a = valu_copy(d, Half::A, &x, &mut t)?;
                    t.b = match valu_copy(d, Half::B, &x, &mut t) {
                        Err(NEEDS_SWAP) => {
                            t.vcc = true;
                            t.store = true;
                            valu_copy(d, Half::BSwap, &x, &mut t)?
                        }
                        b => b?,
                    };
                    f.push(t.ordered()?);
                }
            },
            "ENC_DS" | "ENC_MUBUF" | "ENC_MTBUF" | "ENC_MIMG" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH" => {
                let idxen = field_value(d.enc, &d.words, "IDXEN") == Some(1);
                let tid = matches!(d.enc.name, "ENC_MUBUF" | "ENC_MTBUF") && !idxen || name.contains("ADDTID");
                let t = Twin { a: memory_copy(d, Half::A, &x)?, b: memory_copy(d, Half::B, &x)?, store: writes_memory(d), tid, ..Twin::default() };
                f.push(t);
            }
            "ENC_VINTRP" | "ENC_EXP" => return Err("an interpolation or export"),
            _ => {
                f.flush();
                f.scalar_inst(d, live[i], flows[i])?;
            }
        }
    }
    f.flush();
    // branches; the console instructions whose branches do not reach
    let mut words = f.out.words;
    let mut short = Vec::new();
    for &(w, to, origin) in &f.out.branches {
        let to = *at.get(&to).ok_or("a branch into an instruction")?;
        match i16::try_from(to as i64 - (w as i64 + 1)) {
            Ok(delta) => words[w] = words[w] & 0xFFFF_0000 | u32::from(delta as u16),
            Err(_) => short.push(origin),
        }
    }
    for &(w, to) in &f.out.far {
        let to = *at.get(&to).ok_or("a branch into an instruction")?;
        // from the address `s_getpc_b64` gives, the next instruction's
        let delta = 4 * (to as i64 - (w as i64 + 1));
        words[w + 2] = delta as u32;
        words[w + 3] = words[w + 3] & !0xFF00 | if delta < 0 { 193 } else { 128 } << 8;
    }
    Ok((words, short, f.tids))
}

/// `code` (a console wave64 compute program of interface `cs`) as a wave32 program of the
/// same effects (see the module), or what the rewrite does not cover.
pub fn fold(code: &[u8], cs: &CsInterface) -> Result<Folded, Why> {
    let mut list = Vec::new();
    let mut off = 0;
    while off + 4 <= code.len() {
        let d = rdna2::decode(&code[off..], off as u64).map_err(|_| "code that does not decode")?;
        off += d.len;
        list.push(d);
    }
    rdna2::resolve_far_jumps(&mut list);
    let n = vgprs(&list).max(cs.tid_components);
    if 2 * n > HOST_REGISTERS {
        return Err("too many VGPRs for two lanes per host lane");
    }
    let index: HashMap<u64, usize> = list.iter().enumerate().map(|(i, d)| (d.pc, i)).collect();
    let mut flows = Vec::with_capacity(list.len());
    let mut succs = Vec::with_capacity(list.len());
    let mut leaders = HashSet::new();
    for (i, d) in list.iter().enumerate() {
        let fl = flow(d)?;
        let next = (i + 1 < list.len()).then_some(i + 1);
        let to = |t: u64| index.get(&t).copied().ok_or("a branch into an instruction");
        succs.push(match fl {
            Flow::Next => next.into_iter().collect(),
            Flow::Stop => vec![],
            Flow::Jump(t) => vec![to(t)?],
            Flow::Branch(t) => std::iter::once(to(t)?).chain(next).collect(),
        });
        if let Flow::Jump(t) | Flow::Branch(t) = fl {
            leaders.insert(t);
        }
        if fl != Flow::Next {
            leaders.insert(d.pc + d.len as u64);
        }
        flows.push(fl);
    }
    let live = scc_live(&list, &succs);
    let ([e, jp], rest) = spare_sgprs(&list)?;
    let x = Spare { n, e, save: rest[0], swap: rest[1], t: [rest[2], rest[3], rest[4]], jp };
    let mut far = HashSet::new();
    let (words, tids) = loop {
        let (words, short, tids) = emit(&list, &flows, &leaders, &live, x, &far)?;
        if short.is_empty() {
            break (words, tids);
        }
        far.extend(short);
    };
    let total: u32 = cs.threads.iter().product();
    Ok(Folded {
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        cs: CsInterface { threads: [total.div_ceil(64) * 32, 1, 1], tid_components: 1, ..cs.clone() },
        twins: Twins { base: n, cs: cs.clone(), upper_tid: tids.iter().map(|&w| 4 * w as u64).collect() },
    })
}

#[cfg(test)]
#[path = "fold_tests.rs"]
mod tests;
