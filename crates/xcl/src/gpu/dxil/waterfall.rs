//! De-scalarize RDNA2 waterfall loops into single-pass SM 6.6 non-uniform
//! descriptor-heap lookups (`ResourceDescriptorHeap[NonUniformResourceIndex(...)]` /
//! `SamplerDescriptorHeap[NonUniformResourceIndex(...)]`).
//!
//! RDNA2 hardware requires `SRSRC` / `SSAMP` on `ENC_MIMG` / `ENC_MUBUF` and SMEM
//! offsets to be wave-uniform, so console shaders wrap per-lane descriptors or bindless
//! table offsets in waterfall loops:
//!
//! 1. **4-dword `S#` sampler waterfall:**
//! ```text
//! loop:
//!   v_readfirstlane_b32 s[sb+0..sb+3], v[vb+0..vb+3]
//!   v_cmp_eq_u64        vcc, s[sb+0:sb+1], v[vb+0:vb+1]
//!   v_cmp_eq_u64        s[tmp], s[sb+2:sb+3], v[vb+2:vb+3]
//!   s_and_b64           s[tmp], vcc, s[tmp]
//!   s_and_saveexec_b64  s[iter], s[tmp]
//!   ... (uniform s_load* + image_sample* using s[sb..sb+3] as SSAMP) ...
//!   s_xor_b64           exec, exec, s[iter]
//!   s_cbranch_execnz    loop
//! fallthrough:
//!   s_mov_b64           exec, s[save]
//! ```
//!
//! 2. **1-dword bindless index waterfall (single or nested outer/inner pairs, wave32 or wave64):**
//! ```text
//!   s_mov_b64           s[rem], exec
//!   s_mov_b64           s[save], exec
//! loop:
//!   v_readfirstlane_b32 s_key, v_key
//!   v_cmpx_eq_u32       s_key, v_key
//!   s_load_dwordx8      s[t0..t7], s[base], s_key
//!   image_sample*       v_dst, v_uv, s[t0..t7], s[s0..s3]
//!   s_andn2_wrexec_b64  s[rem], s[rem]
//!   s_cbranch_execnz    loop
//! fallthrough:
//!   s_mov_b64           exec, s[save]
//! ```
//!
//! Because XCL's Direct DXIL backend already represents every SGPR as a per-lane SSA
//! value and lowers dynamic `SRSRC`/`SSAMP` via `NonUniformResourceIndex` heap handles,
//! pure waterfall loops (no side effects, no loop-carried scalar state, no live-out
//! waterfall temporaries) collapse cleanly into straight-line single-pass execution.
//! Nested pairs (e.g. outer sampler offset + inner texture offset) collapse bottom-up
//! via a fixpoint pass.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::gpu::rdna2::{self, Decoded, Variant};

use super::cfg::{Cfg, Term};

const VCC_LO: u64 = 106;
const M0_REG: u64 = 124;
const EXEC_LO: u64 = 126;
const SCC_REG: u64 = 200;

/// Zero-allocation bitset of scalar regs `0..=127` (`s0..s105`, `VCC`, `M0`, `EXEC`) + `SCC`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ScalarSet {
    regs: u128,
    scc: bool,
}

impl ScalarSet {
    #[inline]
    fn insert(&mut self, r: u64) {
        if r < 128 {
            self.regs |= 1u128 << r;
        } else if r == SCC_REG {
            self.scc = true;
        }
    }

    #[inline]
    fn contains(&self, r: u64) -> bool {
        if r < 128 {
            (self.regs >> r) & 1 != 0
        } else if r == SCC_REG {
            self.scc
        } else {
            false
        }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            regs: self.regs | other.regs,
            scc: self.scc | other.scc,
        }
    }

    #[inline]
    fn diff(self, other: Self) -> Self {
        Self {
            regs: self.regs & !other.regs,
            scc: self.scc && !other.scc,
        }
    }

    #[inline]
    fn is_disjoint(self, other: Self) -> bool {
        (self.regs & other.regs) == 0 && !(self.scc && other.scc)
    }
}

/// Result of waterfall loop collapse.
#[derive(Default, Debug, Clone)]
pub struct Collapsed {
    /// 4-dword sampler (`S#`) waterfall: `mimg_pc -> vgpr_index_of_s3`.
    pub ssamp_vgpr: BTreeMap<u64, u64>,
    /// 1-dword bindless waterfall: `v_readfirstlane_b32` PCs lowered as per-lane `dst = src`.
    pub rfl_per_lane: BTreeSet<u64>,
}

fn field(d: &Decoded, name: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, name)
}

fn is_noop(name: &str) -> bool {
    matches!(
        name,
        "S_NOP" | "V_NOP" | "S_WAITCNT" | "S_WAITCNT_VSCNT" | "S_WAITCNT_DEPCTR" | "S_CLAUSE"
    )
}

/// Scalar registers + VCC (106/107) + EXEC (126/127) + SCC (200) read and written by `d`.
fn scalar_uses_defs(d: &Decoded) -> (Vec<u64>, Vec<u64>) {
    let (mut r, mut w) = rdna2::sgpr_uses(d);
    for o in d.ienc.operands {
        if !o.implicit {
            continue;
        }
        if o.ty.contains("VCC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(VCC_LO);
            dst.push(VCC_LO + 1);
        } else if o.ty.contains("SCC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(SCC_REG);
        } else if o.ty.contains("EXEC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(EXEC_LO);
            dst.push(EXEC_LO + 1);
        }
    }
    if d.enc.name == "ENC_VOPC" {
        if d.inst.name.starts_with("V_CMPX_") {
            r.push(EXEC_LO);
            r.push(EXEC_LO + 1);
            w.push(EXEC_LO);
            w.push(EXEC_LO + 1);
        } else {
            w.push(VCC_LO);
            w.push(VCC_LO + 1);
        }
    } else if d.inst.name.starts_with("V_CMPX_") {
        r.push(EXEC_LO);
        r.push(EXEC_LO + 1);
        w.push(EXEC_LO);
        w.push(EXEC_LO + 1);
    }
    match d.inst.name {
        "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => {
            r.push(VCC_LO);
            r.push(VCC_LO + 1);
        }
        "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => r.push(SCC_REG),
        "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => {
            r.push(EXEC_LO);
            r.push(EXEC_LO + 1);
        }
        _ => {}
    }
    (r, w)
}

/// Backward dataflow liveness of scalar regs (0..128) + SCC (200) at each block's entry.
fn scalar_live_in(cfg: &Cfg) -> Vec<ScalarSet> {
    let n = cfg.blocks.len();
    let mut use_b = vec![ScalarSet::default(); n];
    let mut def_b = vec![ScalarSet::default(); n];
    for &b in &cfg.rpo {
        let blk = &cfg.blocks[b];
        let mut iter = blk.insts.iter().copied().collect::<Vec<_>>();
        if let Term::Cond(br, _, _) = blk.term {
            iter.push(br);
        }
        for idx in iter {
            let (uses, defs) = scalar_uses_defs(&cfg.insts[idx]);
            for u in uses {
                if !def_b[b].contains(u) {
                    use_b[b].insert(u);
                }
            }
            for df in defs {
                def_b[b].insert(df);
            }
        }
    }
    let mut live_in = vec![ScalarSet::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let out = match cfg.blocks[b].term {
                Term::Jump(t) => live_in[t],
                Term::Cond(_, t, f) => live_in[t].union(live_in[f]),
                Term::End => ScalarSet::default(),
            };
            let new_in = use_b[b].union(out.diff(def_b[b]));
            if new_in != live_in[b] {
                live_in[b] = new_in;
                changed = true;
            }
        }
    }
    live_in
}

/// Match `v_cmp_eq_u64` comparing 64-bit SGPR pair `s_base` and 64-bit VGPR pair `v_base`.
/// Returns the destination scalar pair register (106 for VOPC implicit VCC, or SDST for VOP3).
fn match_vcmp_eq_u64(d: &Decoded, s_base: u64, v_base: u64) -> Option<u64> {
    if d.inst.name != "V_CMP_EQ_U64" || d.variant != Variant::Plain {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let s1 = if is_vopc {
        field(d, "VSRC1")?
    } else {
        field(d, "SRC1")?
    };
    let pair_matches = (s0 == s_base && s1 == 256 + v_base) || (s1 == s_base && s0 == 256 + v_base);
    // In VOPC, VSRC1 is a raw VGPR index (0..255), whereas in VOP3 VGPRs are 256..511.
    let vopc_matches = is_vopc && s0 == s_base && s1 == v_base;
    if !pair_matches && !vopc_matches {
        return None;
    }
    if is_vopc {
        Some(VCC_LO)
    } else {
        field(d, "VDST").or_else(|| field(d, "SDST"))
    }
}

/// Match `v_cmpx_eq_u32` / `v_cmpx_eq_i32` comparing SGPR `s_key` and VGPR `v_key` (0..255).
fn match_vcmpx_eq_u32(d: &Decoded, s_key: u64, v_key: u64) -> bool {
    if !matches!(d.inst.name, "V_CMPX_EQ_U32" | "V_CMPX_EQ_I32") || d.variant != Variant::Plain {
        return false;
    }
    let Some(s0) = field(d, "SRC0") else {
        return false;
    };
    if d.enc.name == "ENC_VOPC" {
        s0 == s_key && field(d, "VSRC1") == Some(v_key)
    } else {
        let Some(s1) = field(d, "SRC1") else {
            return false;
        };
        (s0 == s_key && s1 == 256 + v_key) || (s1 == s_key && s0 == 256 + v_key)
    }
}

/// Match `v_cmp_eq_u32` / `v_cmp_eq_i32` comparing SGPR `s_key` and VGPR `v_key` (0..255).
/// Returns the destination scalar mask register (VCC_LO or SDST).
fn match_vcmp_eq_u32(d: &Decoded, s_key: u64, v_key: u64) -> Option<u64> {
    if !matches!(d.inst.name, "V_CMP_EQ_U32" | "V_CMP_EQ_I32") || d.variant != Variant::Plain {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let matched = if is_vopc {
        s0 == s_key && field(d, "VSRC1") == Some(v_key)
    } else {
        let s1 = field(d, "SRC1")?;
        (s0 == s_key && s1 == 256 + v_key) || (s1 == s_key && s0 == 256 + v_key)
    };
    if !matched {
        return None;
    }
    if is_vopc {
        Some(VCC_LO)
    } else {
        field(d, "VDST").or_else(|| field(d, "SDST"))
    }
}

/// Match `s_mov_b64/b32 dst, src` of width `w` (2 for B64, 1 for B32).
fn is_s_mov_width(d: &Decoded, w: u64) -> Option<(u64, u64)> {
    let want = if w == 2 { "S_MOV_B64" } else { "S_MOV_B32" };
    if d.inst.name != want {
        return None;
    }
    Some((field(d, "SDST")?, field(d, "SSRC0")?))
}

/// How `fallthrough` handles `EXEC` on loop exit.
#[derive(Clone, Copy, Debug)]
enum FallExec {
    /// Immediate `s_mov_b64/b32 exec, s[save]` in block `blk` at instruction position `pos`.
    Restores { blk: usize, pos: usize, save_reg: u64 },
    /// Reaches `Term::End` with no non-noop instructions (EXEC is dead).
    Ends,
}

/// Check that `fallthrough` restores `EXEC` via `S_MOV_B64`/`S_MOV_B32` (matching `width`),
/// following up to 4 empty noop-only `Term::Jump` hops, or terminates at `Term::End`.
fn find_fallthrough_exec_restore(cfg: &Cfg, start: usize, width: u64) -> Option<FallExec> {
    let mut cur = start;
    for _ in 0..5 {
        let blk = &cfg.blocks[cur];
        if let Some((pos, &idx)) = blk
            .insts
            .iter()
            .enumerate()
            .find(|(_, &i)| !is_noop(cfg.insts[i].inst.name))
        {
            let d = &cfg.insts[idx];
            let (dst, src) = is_s_mov_width(d, width)?;
            if dst != EXEC_LO {
                return None;
            }
            if src + width > 106 || (width == 2 && src % 2 != 0) {
                return None;
            }
            return Some(FallExec::Restores {
                blk: cur,
                pos,
                save_reg: src,
            });
        }
        match blk.term {
            Term::Jump(next) if next != cur => cur = next,
            Term::End => return Some(FallExec::Ends),
            _ => return None,
        }
    }
    None
}

/// Verify that on every path entering `loop_blk` from outside the loop (non-backedge preds),
/// `reg..reg+width` was initialized via `S_MOV_B64/B32 reg, exec` with no subsequent write
/// to `EXEC` or `reg..reg+width`.
fn preheader_inits_reg_from_exec(cfg: &Cfg, loop_blk: usize, reg: u64, width: u64) -> bool {
    fn check_block(
        cfg: &Cfg,
        blk: usize,
        reg: u64,
        width: u64,
        depth: usize,
        visiting: &mut HashSet<usize>,
    ) -> bool {
        if depth == 0 || !visiting.insert(blk) {
            return false;
        }
        let overlaps_reg = |r: u64| r >= reg && r < reg + width;
        let overlaps_exec = |r: u64| r == EXEC_LO || (width == 2 && r == EXEC_LO + 1);
        for &idx in cfg.blocks[blk].insts.iter().rev() {
            let d = &cfg.insts[idx];
            if let Some((dst, src)) = is_s_mov_width(d, width) {
                if dst == reg {
                    visiting.remove(&blk);
                    return src == EXEC_LO;
                }
            }
            let (_, sdefs) = scalar_uses_defs(d);
            if sdefs.iter().any(|&r| overlaps_reg(r) || overlaps_exec(r)) {
                visiting.remove(&blk);
                return false;
            }
        }
        let preds = &cfg.blocks[blk].preds;
        if preds.is_empty() {
            visiting.remove(&blk);
            return false;
        }
        let ok = preds
            .iter()
            .all(|&p| check_block(cfg, p, reg, width, depth - 1, visiting));
        visiting.remove(&blk);
        ok
    }

    let non_back: Vec<usize> = cfg.blocks[loop_blk]
        .preds
        .iter()
        .copied()
        .filter(|&p| p != loop_blk)
        .collect();
    if non_back.is_empty() {
        return false;
    }
    let mut visiting = HashSet::new();
    non_back
        .into_iter()
        .all(|p| check_block(cfg, p, reg, width, 4, &mut visiting))
}

/// Find the position in `blk.insts` of a trailing `s_mov_b64/b32 reg, exec` with no
/// subsequent write to `EXEC` or `reg..reg+width` in `blk`.
fn find_tail_save_from_exec(cfg: &Cfg, blk: usize, reg: u64, width: u64) -> Option<usize> {
    let overlaps_reg = |r: u64| r >= reg && r < reg + width;
    let overlaps_exec = |r: u64| r == EXEC_LO || (width == 2 && r == EXEC_LO + 1);
    for (pos, &idx) in cfg.blocks[blk].insts.iter().enumerate().rev() {
        let d = &cfg.insts[idx];
        if let Some((dst, src)) = is_s_mov_width(d, width) {
            if dst == reg {
                return (src == EXEC_LO).then_some(pos);
            }
        }
        let (_, sdefs) = scalar_uses_defs(d);
        if sdefs.iter().any(|&r| overlaps_reg(r) || overlaps_exec(r)) {
            return None;
        }
    }
    None
}

/// Pure loop-invariant scalar move allowed immediately before `v_readfirstlane_b32` in a
/// 1-dword waterfall block (e.g. `s_mov_b32 sN, imm`).
fn is_pure_prefix_scalar(d: &Decoded) -> bool {
    if !matches!(d.inst.name, "S_MOV_B32" | "S_MOVK_I32") {
        return false;
    }
    let (suses, sdefs) = scalar_uses_defs(d);
    let touches_special = |r: u64| r >= 106;
    !suses.iter().any(|&r| touches_special(r)) && !sdefs.iter().any(|&r| touches_special(r))
}

/// Strict whitelist of instructions that are semantically identical when executed once
/// per-lane (with per-lane SGPR values) vs iterated per-value in a waterfall loop.
fn is_pure_waterfall_body_inst(d: &Decoded, rfl_per_lane: &BTreeSet<u64>) -> bool {
    let n = d.inst.name;
    if is_noop(n) {
        return true;
    }
    if n == "V_READFIRSTLANE_B32" && d.variant == Variant::Plain && rfl_per_lane.contains(&d.pc) {
        return true;
    }
    match d.enc.name {
        "ENC_SMEM" => n.starts_with("S_LOAD_DWORD") || n.starts_with("S_BUFFER_LOAD_DWORD"),
        "ENC_MIMG" => {
            (n.starts_with("IMAGE_SAMPLE")
                || n.starts_with("IMAGE_GATHER")
                || n.starts_with("IMAGE_LOAD")
                || matches!(n, "IMAGE_GET_RESINFO" | "IMAGE_GET_LOD"))
                && field(d, "TFE").unwrap_or(0) == 0
                && field(d, "LWE").unwrap_or(0) == 0
        }
        "ENC_MUBUF" | "ENC_MTBUF" => {
            (n.starts_with("BUFFER_LOAD_") || n.starts_with("TBUFFER_LOAD_"))
                && field(d, "LDS").unwrap_or(0) == 0
                && field(d, "TFE").unwrap_or(0) == 0
        }
        "ENC_FLAT" => {
            (n.starts_with("GLOBAL_LOAD_") || n.starts_with("FLAT_LOAD_"))
                && field(d, "LDS").unwrap_or(0) == 0
        }
        "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPK" | "ENC_SOPC" => {
            if n.contains("EXEC")
                || n.contains("WQM")
                || n.contains("MOVREL")
                || n.contains("PC")
                || n.contains("CALL")
                || n.contains("REG")
                || n.contains("SENDMSG")
                || n.contains("TRAP")
                || n.contains("WAIT")
                || n.contains("BARRIER")
            {
                return false;
            }
            let (suses, sdefs) = scalar_uses_defs(d);
            let bad = |r: u64| matches!(r, M0_REG | EXEC_LO | 127);
            !suses.iter().any(|&r| bad(r)) && !sdefs.iter().any(|&r| bad(r))
        }
        "ENC_VOP1" | "ENC_VOP2" | "ENC_VOP3" | "ENC_VOP3P" => {
            if d.variant != Variant::Plain {
                return false;
            }
            if n.starts_with("V_CMP")
                || n.starts_with("V_READFIRSTLANE")
                || n.starts_with("V_READLANE")
                || n.starts_with("V_WRITELANE")
                || n.starts_with("V_PERMLANE")
                || n.starts_with("V_MBCNT")
                || n.starts_with("V_MOVREL")
                || n.starts_with("V_SWAPREL")
                || n == "V_CLREXCP"
            {
                return false;
            }
            let (_, sdefs) = scalar_uses_defs(d);
            sdefs.is_empty()
        }
        _ => false,
    }
}

/// Try collapsing a 4-dword sampler (`S#`) waterfall self-loop in block `b`.
fn try_collapse_4dword_sampler(
    cfg: &Cfg,
    fallthrough: usize,
    active: &[usize],
    live_in: &[ScalarSet],
) -> Option<(Vec<(u64, u64)>, Vec<usize>)> {
    // Need at least: 4 readfirstlane + 2 v_cmp_eq_u64 + 1 s_and + 1 s_and_saveexec + 1 mimg + 1 s_xor = 10.
    if active.len() < 10 {
        return None;
    }
    let fall_exec = find_fallthrough_exec_restore(cfg, fallthrough, 2)?;

    // 1. Prefix: 4× `V_READFIRSTLANE_B32 s[sb+k], v[vb+k]` (consecutive aligned SGPRs, any 4 VGPRs).
    let mut rfl = [(0u64, 0u64); 4];
    for k in 0..4 {
        let d = &cfg.insts[active[k]];
        if d.inst.name != "V_READFIRSTLANE_B32" || d.variant != Variant::Plain {
            return None;
        }
        let (sd, src) = (field(d, "VDST")?, field(d, "SRC0")?);
        if sd >= 104 || src < 256 {
            return None;
        }
        rfl[k] = (sd, src - 256);
    }
    let sb = rfl[0].0;
    let vb = rfl[0].1;
    if sb % 4 != 0
        || rfl[1] != (sb + 1, vb + 1)
        || rfl[2] != (sb + 2, vb + 2)
        || rfl[3] != (sb + 3, vb + 3)
    {
        return None;
    }

    // 2. Two `V_CMP_EQ_U64` comparing (sb..sb+1, vb..vb+1) and (sb+2..sb+3, vb+2..vb+3).
    let c0 = match_vcmp_eq_u64(&cfg.insts[active[4]], sb, vb)?;
    let c1 = match_vcmp_eq_u64(&cfg.insts[active[5]], sb + 2, vb + 2)?;

    // 3. `S_AND_B64` combining `c0` and `c1` into `mask_reg`.
    let and_d = &cfg.insts[active[6]];
    if and_d.inst.name != "S_AND_B64" {
        return None;
    }
    let (mask_reg, a0, a1) = (field(and_d, "SDST")?, field(and_d, "SSRC0")?, field(and_d, "SSRC1")?);
    if !((a0 == c0 && a1 == c1) || (a0 == c1 && a1 == c0)) {
        return None;
    }

    // 4. `S_AND_SAVEEXEC_B64 s[iter], mask_reg`.
    let save_d = &cfg.insts[active[7]];
    if save_d.inst.name != "S_AND_SAVEEXEC_B64" || field(save_d, "SSRC0") != Some(mask_reg) {
        return None;
    }
    let iter_reg = field(save_d, "SDST")?;

    // 5. Footer: `S_XOR_B64 exec, exec, s[iter]`.
    let xor_d = &cfg.insts[*active.last()?];
    if xor_d.inst.name != "S_XOR_B64" || field(xor_d, "SDST") != Some(EXEC_LO) {
        return None;
    }
    let (x0, x1) = (field(xor_d, "SSRC0")?, field(xor_d, "SSRC1")?);
    if !((x0 == EXEC_LO && x1 == iter_reg) || (x1 == EXEC_LO && x0 == iter_reg)) {
        return None;
    }

    // 6. Validate body instructions `active[8..active.len()-1]`.
    let body = &active[8..active.len() - 1];
    if body.is_empty() {
        return None;
    }
    let mut mimg_pcs = Vec::new();
    let mut body_sdefs = ScalarSet::default();
    let mut body_upward_suses = ScalarSet::default();
    for &idx in body {
        let d = &cfg.insts[idx];
        if d.enc.name == "ENC_MIMG" {
            if d.inst.name.starts_with("IMAGE_BVH")
                || d.inst.name.starts_with("IMAGE_ATOMIC")
                || d.inst.name.starts_with("IMAGE_STORE")
            {
                return None;
            }
            let ssamp = field(d, "SSAMP")?;
            if ssamp * 4 != sb {
                return None;
            }
            if let Some(srsrc) = field(d, "SRSRC") {
                let sr = srsrc * 4;
                if sr < sb + 4 && sr + 8 > sb {
                    return None;
                }
            }
            let (_, vdefs) = rdna2::vgpr_uses(d);
            if vdefs.iter().any(|&v| v >= vb && v < vb + 4) {
                return None;
            }
            let (suses, _) = scalar_uses_defs(d);
            for u in suses {
                if !(u >= sb && u < sb + 4) && !body_sdefs.contains(u) {
                    body_upward_suses.insert(u);
                }
            }
            mimg_pcs.push((d.pc, vb + 3));
        } else if d.enc.name == "ENC_SMEM" && (d.inst.name.starts_with("S_LOAD_DWORD") || d.inst.name.starts_with("S_BUFFER_LOAD_DWORD")) {
            let (suses, sdefs) = scalar_uses_defs(d);
            if suses
                .iter()
                .any(|&s| (s >= sb && s < sb + 4) || (s >= iter_reg && s < iter_reg + 2))
                || sdefs.iter().any(|&s| {
                    (s >= sb && s < sb + 4)
                        || (s >= iter_reg && s < iter_reg + 2)
                        || s == EXEC_LO
                        || s == EXEC_LO + 1
                })
            {
                return None;
            }
            for u in suses {
                if !body_sdefs.contains(u) {
                    body_upward_suses.insert(u);
                }
            }
            for df in sdefs {
                body_sdefs.insert(df);
            }
        } else {
            return None;
        }
    }
    if mimg_pcs.is_empty() || !body_upward_suses.is_disjoint(body_sdefs) {
        return None;
    }

    // 7. None of the waterfall's scalar temporaries may be live into `fallthrough` or clobber `save_reg`.
    let out_live = live_in[fallthrough];
    let mut clobbered = body_sdefs;
    for r in [
        sb,
        sb + 1,
        sb + 2,
        sb + 3,
        c0,
        c0 + 1,
        c1,
        c1 + 1,
        mask_reg,
        mask_reg + 1,
        iter_reg,
        iter_reg + 1,
        SCC_REG,
    ] {
        clobbered.insert(r);
    }
    if !clobbered.is_disjoint(out_live) {
        return None;
    }
    if let FallExec::Restores { save_reg, .. } = fall_exec {
        if clobbered.contains(save_reg) || clobbered.contains(save_reg + 1) {
            return None;
        }
    }

    Some((mimg_pcs, body.to_vec()))
}

struct OneDwordMatch {
    rfl_pc: u64,
    new_insts: Vec<usize>,
    width: u64,
    rem_reg: Option<u64>,
    fall_exec: FallExec,
}

/// Try collapsing a 1-dword bindless waterfall self-loop in block `b`.
fn try_collapse_1dword_bindless(
    cfg: &Cfg,
    b: usize,
    fallthrough: usize,
    active: &[usize],
    live_in: &[ScalarSet],
    rfl_per_lane: &BTreeSet<u64>,
) -> Option<OneDwordMatch> {
    // Need at least: rfl + cmpx + 1 body inst + footer = 4.
    if active.len() < 4 {
        return None;
    }

    // Allow 0..=4 pure loop-invariant `s_mov_b32`/`s_movk_i32` before `v_readfirstlane_b32`.
    let mut rfl_pos = 0usize;
    while rfl_pos < active.len().min(4) {
        let d = &cfg.insts[active[rfl_pos]];
        if d.inst.name == "V_READFIRSTLANE_B32" {
            break;
        }
        if !is_pure_prefix_scalar(d) {
            return None;
        }
        rfl_pos += 1;
    }
    if rfl_pos + 4 > active.len() {
        return None;
    }

    // 1. `V_READFIRSTLANE_B32 s_key, v_key`
    let rfl_idx = active[rfl_pos];
    let rfl_d = &cfg.insts[rfl_idx];
    if rfl_d.inst.name != "V_READFIRSTLANE_B32"
        || rfl_d.variant != Variant::Plain
        || rfl_per_lane.contains(&rfl_d.pc)
    {
        return None;
    }
    let (s_key, src0) = (field(rfl_d, "VDST")?, field(rfl_d, "SRC0")?);
    if s_key >= 106 || src0 < 256 {
        return None;
    }
    let v_key = src0 - 256;

    // 2. Match either Style 1 (`V_CMPX_EQ_U32` + `S_ANDN2_WREXEC_B64/B32`)
    //    or Style 2 (`V_CMP_EQ_U32` + `S_AND_SAVEEXEC_B64/B32` + `S_XOR_B64/B32`).
    let last_d = &cfg.insts[*active.last()?];
    let (body_start, width, rem_reg, extra_clobbered): (usize, u64, Option<u64>, Vec<u64>) =
        if matches!(last_d.inst.name, "S_ANDN2_WREXEC_B64" | "S_ANDN2_WREXEC_B32") {
            let w = if last_d.inst.name == "S_ANDN2_WREXEC_B64" { 2 } else { 1 };
            if !match_vcmpx_eq_u32(&cfg.insts[active[rfl_pos + 1]], s_key, v_key) {
                return None;
            }
            let (dst, src) = (field(last_d, "SDST")?, field(last_d, "SSRC0")?);
            if dst != src || dst + w > 106 || (w == 2 && dst % 2 != 0) {
                return None;
            }
            if !preheader_inits_reg_from_exec(cfg, b, dst, w) {
                return None;
            }
            let mut clob = vec![dst, SCC_REG];
            if w == 2 {
                clob.push(dst + 1);
            }
            (rfl_pos + 2, w, Some(dst), clob)
        } else if matches!(last_d.inst.name, "S_XOR_B64" | "S_XOR_B32") {
            let w = if last_d.inst.name == "S_XOR_B64" { 2 } else { 1 };
            if rfl_pos + 5 > active.len() {
                return None;
            }
            let mask_reg = match_vcmp_eq_u32(&cfg.insts[active[rfl_pos + 1]], s_key, v_key)?;
            let save_d = &cfg.insts[active[rfl_pos + 2]];
            let want_save = if w == 2 { "S_AND_SAVEEXEC_B64" } else { "S_AND_SAVEEXEC_B32" };
            if save_d.inst.name != want_save || field(save_d, "SSRC0") != Some(mask_reg) {
                return None;
            }
            let iter_reg = field(save_d, "SDST")?;
            if field(last_d, "SDST") != Some(EXEC_LO) {
                return None;
            }
            let (x0, x1) = (field(last_d, "SSRC0")?, field(last_d, "SSRC1")?);
            if !((x0 == EXEC_LO && x1 == iter_reg) || (x1 == EXEC_LO && x0 == iter_reg)) {
                return None;
            }
            let mut clob = vec![mask_reg, iter_reg, SCC_REG];
            if w == 2 {
                clob.push(mask_reg + 1);
                clob.push(iter_reg + 1);
            }
            (rfl_pos + 3, w, None, clob)
        } else {
            return None;
        };

    // 3. Fallthrough must restore EXEC (or end program).
    let fall_exec = find_fallthrough_exec_restore(cfg, fallthrough, width)?;

    // 4. Body must be non-empty, pure, and free of loop-carried scalar dependencies.
    let prefix = &active[..rfl_pos];
    let body = &active[body_start..active.len() - 1];
    if body.is_empty() {
        return None;
    }

    let is_forbidden_reg = |r: u64| {
        r == EXEC_LO
            || (width == 2 && r == EXEC_LO + 1)
            || rem_reg.is_some_and(|rem| r >= rem && r < rem + width)
    };

    let mut defined_scalars = ScalarSet::default();
    let mut upward_used_scalars = ScalarSet::default();

    for &idx in prefix {
        let (suses, sdefs) = scalar_uses_defs(&cfg.insts[idx]);
        if suses.iter().any(|&r| is_forbidden_reg(r)) || sdefs.iter().any(|&r| is_forbidden_reg(r)) {
            return None;
        }
        for u in suses {
            if !defined_scalars.contains(u) {
                upward_used_scalars.insert(u);
            }
        }
        for df in sdefs {
            defined_scalars.insert(df);
        }
    }

    // `v_readfirstlane_b32 s_key, v_key` reads VGPR `v_key` and defines SGPR `s_key`.
    if is_forbidden_reg(s_key) {
        return None;
    }
    defined_scalars.insert(s_key);

    for &idx in body {
        let d = &cfg.insts[idx];
        if !is_pure_waterfall_body_inst(d, rfl_per_lane) {
            return None;
        }
        let (suses, sdefs) = scalar_uses_defs(d);
        if suses.iter().any(|&r| is_forbidden_reg(r)) || sdefs.iter().any(|&r| is_forbidden_reg(r)) {
            return None;
        }
        for u in suses {
            if !defined_scalars.contains(u) {
                upward_used_scalars.insert(u);
            }
        }
        for df in sdefs {
            defined_scalars.insert(df);
        }
    }

    if !upward_used_scalars.is_disjoint(defined_scalars) {
        return None;
    }

    // 5. No clobbered scalar register may be live into `fallthrough`, nor clobber `save_reg`.
    let out_live = live_in[fallthrough];
    let mut clobbered = defined_scalars;
    for r in extra_clobbered {
        clobbered.insert(r);
    }
    if !clobbered.is_disjoint(out_live) {
        return None;
    }
    if let FallExec::Restores { save_reg, .. } = fall_exec {
        for r in save_reg..save_reg + width {
            if clobbered.contains(r) {
                return None;
            }
        }
    }

    let mut new_insts = Vec::with_capacity(prefix.len() + 1 + body.len());
    new_insts.extend_from_slice(prefix);
    new_insts.push(rfl_idx);
    new_insts.extend_from_slice(body);

    Some(OneDwordMatch {
        rfl_pc: rfl_d.pc,
        new_insts,
        width,
        rem_reg,
        fall_exec,
    })
}

/// If collapsed block `b` sat inside an outer loop `pre -> b -> fall` (where `pre` is a
/// loop header, `pre.term == Jump(b)`, `b.preds == [pre]`, `fall.preds == [b]`), strip
/// the now-redundant inner `EXEC` save/restore pair and merge `pre + b + fall` into `pre`
/// so the next fixpoint pass sees the outer loop as a self-loop.
fn try_merge_into_outer_header(
    cfg: &mut Cfg,
    b: usize,
    fallthrough: usize,
    width: u64,
    rem_reg: Option<u64>,
    fall_exec: FallExec,
) {
    let FallExec::Restores {
        blk: rest_blk,
        pos: rest_pos,
        save_reg,
    } = fall_exec
    else {
        return;
    };
    if rest_blk != fallthrough {
        return;
    }
    if cfg.blocks[b].preds.len() != 1 || cfg.blocks[fallthrough].preds.as_slice() != [b] {
        return;
    }
    let pre = cfg.blocks[b].preds[0];
    if pre == b || pre == fallthrough || !cfg.headers.contains(&pre) || cfg.headers.contains(&fallthrough) {
        return;
    }
    if cfg.blocks[pre].term != Term::Jump(b) {
        return;
    }

    // Confirm `pre` saved `save_reg = exec` with no intervening EXEC/save_reg writes.
    let Some(save_pos) = find_tail_save_from_exec(cfg, pre, save_reg, width) else {
        return;
    };

    // Since `b` no longer touches EXEC, `s_mov exec, save_reg` at `rest_pos` in `fallthrough`
    // is an identity on EXEC; remove it.
    cfg.blocks[fallthrough].insts.remove(rest_pos);

    // Check whether `save_reg` and `rem_reg` are dead after `pre` (not read in `b` or `fallthrough`
    // or after `fallthrough`), and strip their dead `s_mov s[..], exec` saves in `pre`.
    let post_live = scalar_live_in(cfg);
    let mut dead_positions = Vec::new();
    let is_dead_after_pre = |reg: u64| -> bool {
        for r in reg..reg + width {
            if post_live[b].contains(r) {
                return false;
            }
        }
        true
    };
    if is_dead_after_pre(save_reg) {
        dead_positions.push(save_pos);
    }
    if let Some(rem) = rem_reg {
        if rem != save_reg && is_dead_after_pre(rem) {
            if let Some(rem_pos) = find_tail_save_from_exec(cfg, pre, rem, width) {
                dead_positions.push(rem_pos);
            }
        }
    }
    dead_positions.sort_unstable();
    dead_positions.dedup();
    for pos in dead_positions.into_iter().rev() {
        cfg.blocks[pre].insts.remove(pos);
    }

    // Merge `b` and `fallthrough` into `pre`.
    let b_insts = std::mem::take(&mut cfg.blocks[b].insts);
    let f_insts = std::mem::take(&mut cfg.blocks[fallthrough].insts);
    let f_term = std::mem::replace(&mut cfg.blocks[fallthrough].term, Term::End);
    cfg.blocks[b].term = Term::End;
    cfg.blocks[b].preds.clear();
    cfg.blocks[fallthrough].preds.clear();

    cfg.blocks[pre].insts.extend(b_insts);
    cfg.blocks[pre].insts.extend(f_insts);
    cfg.blocks[pre].term = f_term.clone();

    let succs: [Option<usize>; 2] = match f_term {
        Term::Jump(t) => [Some(t), None],
        Term::Cond(_, t, f) => [Some(t), Some(f)],
        Term::End => [None, None],
    };
    for s in succs.into_iter().flatten() {
        for p in &mut cfg.blocks[s].preds {
            if *p == fallthrough {
                *p = pre;
            }
        }
    }
    cfg.rpo.retain(|&x| x != b && x != fallthrough);
}

#[cfg(test)]
std::thread_local! {
    static TEST_DISABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Collapse 4-dword sampler (`S#`) and 1-dword bindless waterfall loops (including nested
/// outer/inner pairs) in `cfg`.
pub fn collapse(cfg: &mut Cfg) -> Collapsed {
    #[cfg(test)]
    if TEST_DISABLE.with(std::cell::Cell::get) {
        return Collapsed::default();
    }
    if std::env::var("XCL_WATERFALL_COLLAPSE").is_ok_and(|v| v.trim() == "0") {
        return Collapsed::default();
    }
    let mut out = Collapsed::default();

    loop {
        let mut live_in: Option<Vec<ScalarSet>> = None;
        let mut progress = false;

        let blocks: Vec<usize> = cfg.rpo.clone();
        for b in blocks {
            if !cfg.headers.contains(&b) {
                continue;
            }
            let Term::Cond(br_idx, taken, fallthrough) = cfg.blocks[b].term else {
                continue;
            };
            if taken != b || fallthrough == b {
                continue;
            }
            if cfg.insts[br_idx].inst.name != "S_CBRANCH_EXECNZ" {
                continue;
            }

            let active: Vec<usize> = cfg.blocks[b]
                .insts
                .iter()
                .copied()
                .filter(|&i| !is_noop(cfg.insts[i].inst.name))
                .collect();

            let live = live_in.get_or_insert_with(|| scalar_live_in(cfg));

            if let Some((mimg_pcs, new_insts)) =
                try_collapse_4dword_sampler(cfg, fallthrough, &active, live)
            {
                for (pc, vgpr) in mimg_pcs {
                    out.ssamp_vgpr.insert(pc, vgpr);
                }
                cfg.blocks[b].insts = new_insts;
                cfg.blocks[b].term = Term::Jump(fallthrough);
                cfg.blocks[b].preds.retain(|&p| p != b);
                cfg.headers.remove(&b);
                progress = true;
                break;
            }

            if let Some(m) =
                try_collapse_1dword_bindless(cfg, b, fallthrough, &active, live, &out.rfl_per_lane)
            {
                out.rfl_per_lane.insert(m.rfl_pc);
                cfg.blocks[b].insts = m.new_insts;
                cfg.blocks[b].term = Term::Jump(fallthrough);
                cfg.blocks[b].preds.retain(|&p| p != b);
                cfg.headers.remove(&b);
                try_merge_into_outer_header(cfg, b, fallthrough, m.width, m.rem_reg, m.fall_exec);
                progress = true;
                break;
            }
        }

        if !progress {
            break;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::rdna2;

    fn enc(name: &str, enc_name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, enc_name, fields, None).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    #[test]
    fn collapses_sampler_waterfall_self_loop_and_preserves_s3_vgpr() {
        let mut code = Vec::new();
        // s_mov_b64 s[32:33], exec
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        // 4x v_readfirstlane_b32 s[8..11], v[85..88]
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        // v_cmp_eq_u64 vcc, s[8:9], v[85:86]
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        // v_cmp_eq_u64 s[0:1], s[10:11], v[87:88]
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        // s_and_b64 s[0:1], vcc, s[0:1]
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        // s_and_saveexec_b64 s[34:35], s[0:1]
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        let mimg_pc = code.len() as u64;
        // image_sample_lz v[97:98], v[94:95], s[0:7], s[8:11] dmask:0x3 dim:1
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 0), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        // s_xor_b64 exec, exec, s[34:35]
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        // s_cbranch_execnz loop_pc
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        // fallthrough: s_mov_b64 exec, s[32:33]; s_endpgm
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert!(!cfg.headers.is_empty(), "self-loop should be a header before collapse");
        let res = collapse(&mut cfg);
        assert_eq!(res.ssamp_vgpr.get(&mimg_pc), Some(&88), "mimg should read s3 from v88");
        assert!(cfg.headers.is_empty(), "self-loop header should be removed");
    }

    #[test]
    fn refuses_collapse_when_waterfall_sgpr_is_live_out() {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 0), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        // fallthrough restores exec, then reads s8 (waterfall temp) -> must NOT collapse!
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 8)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let res = collapse(&mut cfg);
        assert!(res.ssamp_vgpr.is_empty(), "must refuse collapse when s8 is live out of loop");
        assert!(!cfg.headers.is_empty(), "loop header must remain");
    }

    #[test]
    fn collapsed_waterfall_translates_and_validates_direct_dxil() {
        use super::super::{kernel, validate};
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 10 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 10)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 12)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("direct translate with waterfall collapse");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(dis.contains("createHandleFromHeap"), "expected sampler heap handle:\n{dis}");
        assert!(!dis.contains("waveReadLaneFirst"), "collapsed waterfall should not emit waveReadLaneFirst:\n{dis}");
        assert!(!dis.contains("waveActiveBallot"), "collapsed waterfall should not emit waveActiveBallot:\n{dis}");

        // Also validate under split-wave64 (no waveActiveBallot from waterfall comparisons).
        let ko_split = kernel::KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let dxil_split = kernel::translate(&code, ko_split).expect("split-wave64 direct translate");
        validate::validate(&dxil_split).expect("split-wave64 dxil validate");
        let dis_split = validate::disassemble(&dxil_split).expect("split-wave64 disassemble");
        assert!(dis_split.contains("createHandleFromHeap"), "expected sampler heap handle in split-wave64:\n{dis_split}");
        assert!(!dis_split.contains("waveActiveBallot"), "collapsed split-wave64 waterfall should not emit waveActiveBallot:\n{dis_split}");
    }

    #[test]
    fn collapses_nested_1dword_bindless_waterfall_pair() {
        use super::super::{kernel, validate};
        let mut code = Vec::new();
        // Preheader: save exec to s[32:33] and s[34:35]
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        // Outer loop header (sampler offset in v10)
        let outer_pc = code.len();
        let outer_rfl_pc = code.len() as u64;
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 256 + 10)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 20), ("VSRC1", 10)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 28), ("SBASE", 8), ("SOFFSET", 20), ("OFFSET", 0)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 36), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 126)]));
        // Inner loop header (texture offset in v11)
        let inner_pc = code.len();
        let inner_rfl_pc = code.len() as u64;
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 46), ("SRC0", 256 + 11)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 46), ("VSRC1", 11)]));
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 4), ("SOFFSET", 46), ("OFFSET", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 12), ("VADDR", 0), ("SRSRC", 5), ("SSAMP", 7), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 38)]));
        let inner_br = code.len();
        let rel_in = ((inner_pc as isize) - ((inner_br + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        // Outer latch: restore inner exec, advance outer rem
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 36)]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
        let outer_br = code.len();
        let rel_out = ((outer_pc as isize) - ((outer_br + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        // Outer fallthrough
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert_eq!(cfg.headers.len(), 2, "expected 2 nested loop headers before collapse");
        let res = collapse(&mut cfg);
        assert!(cfg.headers.is_empty(), "both nested waterfall loops should collapse: {:?}", cfg.headers);
        assert!(res.rfl_per_lane.contains(&inner_rfl_pc), "inner rfl should be per-lane");
        assert!(res.rfl_per_lane.contains(&outer_rfl_pc), "outer rfl should be per-lane");

        // Must translate & validate cleanly in both non-split and split-wave64 with 0 ballots/readFirst!
        for split in [false, true] {
            let ko = kernel::KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
            let dxil = kernel::translate(&code, ko).expect("translate nested bindless waterfall");
            validate::validate(&dxil).expect("validate nested bindless waterfall");
            let dis = validate::disassemble(&dxil).expect("disassemble");
            if !split {
                assert!(!dis.contains("waveReadLaneFirst"), "split=false: unexpected waveReadLaneFirst:\n{dis}");
            }
            assert!(!dis.contains("waveActiveBallot"), "split={split}: unexpected waveActiveBallot:\n{dis}");
        }
    }

    #[test]
    fn refuses_1dword_collapse_on_loop_carried_accumulator_or_live_out_sgpr() {
        // Loop-carried accumulator `s8 = s8 + 1` (like helper_lane_masks_ps_code) must NEVER collapse.
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256 + 2)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 4), ("VSRC1", 2)]));
        code.extend(enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let res = collapse(&mut cfg);
        assert!(res.rfl_per_lane.is_empty(), "must refuse loop-carried accumulator");
        assert!(!cfg.headers.is_empty());
    }

    #[test]
    fn gpu_nested_1dword_bindless_waterfall_matches_uncollapsed() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::{self, runner};
        use crate::gpu::dxbc;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        // Full-screen triangle VS matching `runner::draw_views` (POSITION.xy -> SV_Position).
        let vs_code = {
            use super::super::container::Stage;
            use super::super::graphics::{CompType, GraphicsIo, SemKind, SigElement as GSig, StageInfo};
            use super::super::shader::Shader;
            let mut s = Shader::new(Stage::Vertex, (6, 6));
            let mut io = GraphicsIo::new(Stage::Vertex);
            let pos = io.input(GSig::user("POSITION", 0, CompType::F32, 2));
            let out = io.output(GSig::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
            let x = io.load_input(&mut s, pos, 0, 0);
            let y = io.load_input(&mut s, pos, 0, 1);
            let z = s.m.f32c(0.0f32.to_bits());
            let o = s.m.f32c(1.0f32.to_bits());
            for (c, &v) in [x, y, z, o].iter().enumerate() {
                io.store_output(&mut s, out, 0, c as u8, v);
            }
            s.finish_graphics(io, StageInfo::Vertex)
        };

        // RDNA2 PS:
        //   input_ena = POS_X | POS_Y -> vx = SV_Position.x, vy = SV_Position.y
        //   s[4:5] = texture descriptor table byte base (0x0000_0000_0000_0100)
        //   s[6:7] = sampler descriptor table byte base (0x0000_0000_0000_0300)
        //   v10 = (u32(vy) & 1) << 4  -> sampler byte offset (0 or 16)
        //   v11 = (u32(vx) & 7) << 5  -> texture byte offset (0, 32, ..., 224)
        //   v14 = 1.25f32, v15 = 0.5f32 -> UV (CLAMP picks right texel, WRAP picks left texel!)
        //   Nested outer-sampler / inner-texture 1-dword bindless waterfall + image_sample_lz -> EXP MRT0.
        let input_ena = (1u32 << 8) | (1u32 << 9);
        let vx = recomp::ps_input_vgpr(input_ena, 8).expect("POS_X vgpr") as u64;
        let vy = recomp::ps_input_vgpr(input_ena, 9).expect("POS_Y vgpr") as u64;
        let mut ps_code = Vec::new();
        let lit = |name: &str, enc_name: &str, fields: &[(&str, u64)], l: u32| {
            rdna2::encode(name, enc_name, fields, Some(l)).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        // v10 = (u32(vy) & 1) << 4
        ps_code.extend(enc("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256 + vy)]));
        ps_code.extend(enc("V_AND_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 129), ("VSRC1", 10)]));
        ps_code.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 132), ("VSRC1", 10)]));
        // v11 = (u32(vx) & 7) << 5
        ps_code.extend(enc("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 256 + vx)]));
        ps_code.extend(enc("V_AND_B32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 135), ("VSRC1", 11)]));
        ps_code.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 133), ("VSRC1", 11)]));
        // v14 = 1.25f, v15 = 0.5f
        ps_code.extend(lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], 1.25f32.to_bits()));
        ps_code.extend(lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 255)], 0.5f32.to_bits()));
        // Outer preheader
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        // Outer loop header (sampler offset in v10)
        let outer_pc = ps_code.len();
        ps_code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 256 + 10)]));
        ps_code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 20), ("VSRC1", 10)]));
        ps_code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 28), ("SBASE", 3), ("SOFFSET", 20), ("OFFSET", 0)]));
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 36), ("SSRC0", 126)]));
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 126)]));
        // Inner loop header (texture offset in v11)
        let inner_pc = ps_code.len();
        ps_code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 46), ("SRC0", 256 + 11)]));
        ps_code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 46), ("VSRC1", 11)]));
        ps_code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 2), ("SOFFSET", 46), ("OFFSET", 0)]));
        ps_code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 14), ("SRSRC", 5), ("SSAMP", 7), ("DMASK", 0xF), ("DIM", 1),
        ]));
        ps_code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 38)]));
        let inner_br = ps_code.len();
        let rel_in = ((inner_pc as isize) - ((inner_br + 4) as isize)) / 4;
        ps_code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        // Outer latch
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 36)]));
        ps_code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
        let outer_br = ps_code.len();
        let rel_out = ((outer_pc as isize) - ((outer_br + 4) as isize)) / 4;
        ps_code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        // Outer fallthrough + MRT0 export
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        ps_code.extend(enc("EXP", "ENC_EXP", &[
            ("TGT", 0), ("EN", 0xF), ("VSRC0", 20), ("VSRC1", 21), ("VSRC2", 22), ("VSRC3", 23), ("DONE", 1), ("VM", 1),
        ]));
        ps_code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ps_iface = recomp::PsInterface {
            inputs: vec![],
            outputs: vec![dxbc::SigElement {
                name: "SV_Target".into(),
                index: 0,
                system_value: 64,
                component_type: 3,
                register: 0,
                mask: 0xF,
                rw_mask: 0xF,
                stream: 0,
            }],
            input_ena,
            attrs: None,
        };
        let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };

        // Translate collapsed (default)
        let k_col = kernel::translate_pixel(&ps_code, ko, &ps_iface).expect("translate collapsed PS");
        validate::validate(&k_col.dxil).expect("validate collapsed PS");
        let dis_col = validate::disassemble(&k_col.dxil).expect("disasm collapsed PS");
        assert!(!dis_col.contains("waveActiveBit"), "collapsed PS should emit 0 ballots:\n{dis_col}");
        assert!(!dis_col.contains("quadReadLaneAt"), "collapsed PS should emit 0 quadReads:\n{dis_col}");

        // Translate uncollapsed (thread-local disable so parallel tests never race)
        TEST_DISABLE.with(|f| f.set(true));
        let k_raw = kernel::translate_pixel(&ps_code, ko, &ps_iface);
        TEST_DISABLE.with(|f| f.set(false));
        let k_raw = k_raw.expect("translate uncollapsed PS");
        validate::validate(&k_raw.dxil).expect("validate uncollapsed PS");

        // Build 8 distinct 2x1 RGBA32F textures: left=(i+1, 10, 100, 1), right=(i+1, 20, 200, 1)
        let textures: Vec<runner::ViewTexture> = (0..8u32)
            .map(|i| {
                let mut data = Vec::new();
                for v in [(i + 1) as f32, 10.0, 100.0, 1.0, (i + 1) as f32, 20.0, 200.0, 1.0] {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                runner::ViewTexture {
                    res: D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    srv: D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    },
                    data,
                    row_bytes: 32,
                }
            })
            .collect();
        // Sampler 0 = CLAMP (u=1.25 -> right texel 20/200), Sampler 1 = WRAP (u=1.25 -> left texel 10/100)
        let samplers = [
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ..Default::default()
            },
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MaxLOD: f32::MAX,
                ..Default::default()
            },
        ];

        // UMA window 0 descriptor tables:
        //   0x100 (dword 64): 8x T# (8 dwords each); SRV index = 2*i, valid_tsharp requires w3[31:28]>=8 & w1[7:0]==0
        //   0x300 (dword 192): 2x S# (4 dwords each); sampler index in w3[11:0] = j
        let mut mem = vec![0u32; 256];
        for i in 0..8usize {
            let base = 64 + i * 8;
            mem[base] = (2 * i) as u32;
            mem[base + 3] = 9u32 << 28;
        }
        for j in 0..2usize {
            let base = 192 + j * 4;
            mem[base + 3] = j as u32;
        }
        // s[4:5] = 0x100 (T# base), s[6:7] = 0x300 (S# base)
        let mut sgprs = vec![0u32; 16];
        sgprs[4] = 0x100;
        sgprs[6] = 0x300;

        let layout = [runner::VertexElement {
            semantic: "POSITION",
            index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            offset: 0,
        }];
        let verts: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let clear = [-1.0; 4];

        let px_col = match runner::draw_views(&vs_code, &k_col.dxil, &layout, &verts, 8, &sgprs, &mem, &textures, &samplers, 8, clear) {
            Ok(px) => px,
            Err(e) => return runner::skip_test(&e),
        };
        let px_raw = runner::draw_views(&vs_code, &k_raw.dxil, &layout, &verts, 8, &sgprs, &mem, &textures, &samplers, 8, clear)
            .expect("draw uncollapsed PS");

        assert_eq!(px_col.len(), 64);
        assert_eq!(px_col, px_raw, "collapsed GPU output must match uncollapsed bit-for-bit");
        for y in 0..8usize {
            for x in 0..8usize {
                let want = [
                    ((x & 7) + 1) as f32,
                    if y & 1 == 0 { 20.0 } else { 10.0 },
                    if y & 1 == 0 { 200.0 } else { 100.0 },
                    1.0,
                ];
                assert_eq!(px_col[y * 8 + x], want, "pixel ({x},{y}) mismatch");
            }
        }
    }
}
