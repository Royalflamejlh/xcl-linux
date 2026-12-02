//! Memory window selection and the windows taken from the descriptor heap: the direct
//! translator's form of the HLSL kernel's `window_read` / `window_write` and of its
//! `xcl_m*` accessors with `Options::heap_windows` (`recomp::emit::mem_accessors`).

use super::lower::{Lw, VAR_WIN};
use super::module::{CastOp, Pred, Value};
use super::ops::AtomicOp;
use super::shader::RawUav;
use crate::gpu::rdna2::Decoded;

/// The shader memory statistics buffer (`recomp::MEM_STATS`), in dwords: `STAT_FAULTS` slots
/// that take the 64 KiB page number (+ 1) of an access outside every window, by a hash of the
/// page; then a (reads, writes) pair for each 64 KiB page of the windows, and a last pair for
/// the accesses outside them; then the same pages' last `STAT_SLOTS` writers (`program_id`),
/// newest first; last, per fault slot, the program that filled it.
pub const STAT_FAULTS: u32 = 4096;
pub const STAT_PAGES: u32 = (crate::gpu::uma::MAX_HEAP_WINDOWS as u32) << 16;
pub const STAT_SLOTS: u32 = 4;
pub const STAT_WRITERS: u32 = STAT_FAULTS + 2 * (STAT_PAGES + 1);
pub const STAT_FAULT_PROGRAMS: u32 = STAT_WRITERS + STAT_SLOTS * (STAT_PAGES + 1);
pub const STAT_DWORDS: u32 = STAT_FAULT_PROGRAMS + STAT_FAULTS;

/// The number a program counting its accesses (`recomp::MEM_STATS`) writes in a page's writers:
/// of its console code; never 0, an empty slot.
pub fn program_id(code: &[u8]) -> u32 {
    (crate::gpu::shader::fnv64(code) as u32).max(1)
}

/// A term of a 64-bit effective address (`window_at`).
#[derive(Clone, Copy)]
pub enum Ea {
    /// a 32-bit value, zero-extended
    U(Value),
    /// a 32-bit constant, zero-extended
    K(u32),
    /// a 32-bit value, sign-extended
    S(Value),
    /// the 64-bit product of two 32-bit values
    Mul(Value, Value),
}

impl Lw {
    /// The program may address several memory windows.
    pub fn windowed(&self) -> bool {
        self.mems.len() > 1
    }

    /// The high dword of the UMA base (`IO_UMA_BASE_HI` of the io buffer, `xcl_uma_base`),
    /// hoisted to the entry block so multi-window shaders load it once rather than on every
    /// memory operation.
    pub(super) fn uma_base(&mut self) -> Value {
        if let Some(v) = self.uma_base_val {
            return v;
        }
        let io = self.init.io.expect("io");
        let off = self.c(crate::gpu::recomp::IO_UMA_BASE_HI as u32 * 4);
        let cur = self.cur();
        let entry = self.init.entry;
        let v = if cur == entry {
            self.s.raw_load(io, off, 1)[0]
        } else {
            let prev = self.s.m.set_insert_before_term(true);
            self.s.m.set_block(entry);
            let v = self.s.raw_load(io, off, 1)[0];
            self.s.m.set_block(cur);
            self.s.m.set_insert_before_term(prev);
            v
        };
        self.uma_base_val = Some(v);
        v
    }

    /// Selects the window of an access whose 64-bit effective address is `hi:lo` plus
    /// `adds` (carry / borrow into the high dword), as the HLSL kernel: a read with
    /// `hi == 0` (32-bit console descriptor table pointers) goes to window 0; any other
    /// high dword outside `[uma_base, uma_base + windows)` selects no window (reads 0,
    /// stores and atomics are dropped). Several windows only.
    pub fn window_at(&mut self, hi: Value, lo: Value, adds: &[Ea], write: bool) {
        if !self.windowed() {
            return;
        }
        let non_zero = |t: &Ea| match *t {
            Ea::K(0) => false,
            Ea::U(v) | Ea::S(v) => self.s.m.const_u64(v) != Some(0),
            Ea::Mul(a, b) => self.s.m.const_u64(a) != Some(0) && self.s.m.const_u64(b) != Some(0),
            Ea::K(_) => true,
        };
        let terms: Vec<Ea> = adds.iter().copied().filter(non_zero).collect();
        let (mut lo, mut hi) = (lo, hi);
        let uadd = |lw: &mut Self, lo: &mut Value, hi: &mut Value, add_lo: Value, add_hi: Option<Value>| {
            if let Some(ah) = add_hi {
                *hi = lw.add(*hi, ah);
            }
            if lw.s.m.const_u64(*lo) == Some(0) {
                *lo = add_lo;
            } else {
                let sum = lw.add(*lo, add_lo);
                let carry = lw.cmp(Pred::ULt, sum, *lo);
                *lo = sum;
                let i32 = lw.s.m.i32();
                let c32 = lw.s.m.cast(CastOp::ZExt, carry, i32);
                *hi = lw.add(*hi, c32);
            }
        };
        for (idx, t) in terms.iter().copied().enumerate() {
            let has_more = idx + 1 < terms.len();
            match t {
                Ea::K(k) => {
                    let kv = self.c(k);
                    uadd(self, &mut lo, &mut hi, kv, None);
                }
                Ea::U(v) => uadd(self, &mut lo, &mut hi, v, None),
                Ea::S(v) => match self.s.m.const_u64(v) {
                    Some(k) if (k as i32) < 0 => {
                        let neg_k = (k as u32).wrapping_neg();
                        if self.s.m.const_u64(lo) == Some(0) {
                            lo = v;
                            hi = self.addc(hi, u32::MAX);
                        } else {
                            let borrow = self.cmpc(Pred::ULt, lo, neg_k);
                            if has_more || self.mem_stats {
                                lo = self.add(lo, v);
                            }
                            let i32 = self.s.m.i32();
                            let b32 = self.s.m.cast(CastOp::ZExt, borrow, i32);
                            hi = self.sub(hi, b32);
                        }
                    }
                    Some(_) => uadd(self, &mut lo, &mut hi, v, None),
                    None => {
                        let sign = self.ashrc(v, 31);
                        uadd(self, &mut lo, &mut hi, v, Some(sign));
                    }
                },
                Ea::Mul(a, b) => match (self.s.m.const_u64(a), self.s.m.const_u64(b)) {
                    (Some(1), _) => uadd(self, &mut lo, &mut hi, b, None),
                    (_, Some(1)) => uadd(self, &mut lo, &mut hi, a, None),
                    (Some(ka), Some(kb)) => {
                        let prod = (ka as u32 as u64) * (kb as u32 as u64);
                        let (plo, phi) = (prod as u32, (prod >> 32) as u32);
                        if phi != 0 {
                            hi = self.addc(hi, phi);
                        }
                        if plo != 0 {
                            let plov = self.c(plo);
                            uadd(self, &mut lo, &mut hi, plov, None);
                        }
                    }
                    _ => {
                        let (phi, plo) = self.s.umul_wide(a, b);
                        uadd(self, &mut lo, &mut hi, plo, Some(phi));
                    }
                },
            }
        }
        self.window_hi(hi, write);
        if self.mem_stats {
            let w = self.rd(VAR_WIN);
            self.stat_at = Some((self.pc, w, hi, lo, write, None));
        }
    }

    /// The access `window_at` set up reaches memory only where `ok` holds (a buffer's range
    /// check, applied to the loaded values): `count_access` counts it there only.
    pub(crate) fn count_in_range(&mut self, ok: Value) {
        if let Some(s) = self.stat_at.as_mut() {
            s.5 = Some(ok);
        }
    }

    /// The statistics buffer (`STAT_FAULTS`), taken from the heap in the entry block.
    fn stats_uav(&mut self) -> RawUav {
        if let Some(u) = self.stats_uav {
            return u;
        }
        let i = self.c(crate::gpu::recomp::MEM_STATS_SLOT);
        let cur = self.cur();
        let entry = self.init.entry;
        let u = if cur == entry {
            self.s.heap_raw_buffer(i, true, false)
        } else {
            let prev = self.s.m.set_insert_before_term(true);
            self.s.m.set_block(entry);
            let u = self.s.heap_raw_buffer(i, true, false);
            self.s.m.set_block(cur);
            self.s.m.set_insert_before_term(prev);
            u
        };
        self.stats_uav = Some(u);
        u
    }

    /// `recomp::MEM_STATS`: counts the access `window_at` set up, which runs where `guard` holds
    /// (None: everywhere). Outside every window (and not the code's constant data) its 64 KiB
    /// page goes in its fault slot and the program in the slot's twin; in console lane 0 the
    /// reads or writes of its page, or of those outside the windows, go up by one.
    pub(crate) fn count_access(&mut self, guard: Option<Value>) {
        let Some((pc, w, hi, lo, write, in_range)) = self.stat_at.take() else { return };
        if pc != self.pc {
            return;
        }
        let stats = self.stats_uav();
        let on = match (guard, in_range) {
            (Some(g), Some(r)) => self.land(g, r),
            (Some(g), None) | (None, Some(g)) => g,
            (None, None) => self.b(true),
        };
        let outside = self.cmpc(Pred::UGe, w, self.mems.len() as u32);
        let data = self.cmpc(Pred::Ne, hi, crate::gpu::recomp::CODE_ADDRESS_HI);
        let fault = self.land(on, outside);
        let fault = self.land(fault, data);
        let h16 = self.shlc(hi, 16);
        let l16 = self.lshrc(lo, 16);
        let page = self.or(h16, l16);
        let _ = self.guarded(fault, &mut |lw| {
            let k = lw.c(0x9E37_79B1);
            let mixed = lw.mul(page, k);
            let slot = lw.lshrc(mixed, 20);
            let at = lw.shlc(slot, 2);
            let v = lw.addc(page, 1);
            lw.s.raw_store(stats, at, &[v]);
            let at = lw.addc(at, 4 * STAT_FAULT_PROGRAMS);
            let id = lw.c(lw.program);
            lw.s.raw_store(stats, at, &[id]);
            Ok(())
        });
        let lane = self.lane;
        let first = self.cmpc(Pred::Eq, lane, 0);
        let sample = self.land(on, first);
        let _ = self.guarded(sample, &mut |lw| {
            let w16 = lw.shlc(w, 16);
            let inside = lw.or(w16, l16);
            let past = lw.c(STAT_PAGES);
            let p = lw.sel(outside, past, inside);
            let p2 = lw.shlc(p, 1);
            let i = lw.addc(p2, STAT_FAULTS + write as u32);
            let at = lw.shlc(i, 2);
            let one = lw.c(1);
            lw.s.raw_atomic(stats, AtomicOp::Add, at, one);
            if write && lw.program != 0 {
                let p4 = lw.shlc(p, 2);
                let i = lw.addc(p4, STAT_WRITERS);
                let at = lw.shlc(i, 2);
                let id = lw.c(lw.program);
                lw.note_writer(stats, at, id, STAT_SLOTS - 1);
            }
            Ok(())
        });
    }

    /// Puts `v` in the writer slot at `at` and moves what was there one slot on, as far as the
    /// slot that held this program (or none), `left` slots more.
    fn note_writer(&mut self, stats: RawUav, at: Value, v: Value, left: u32) {
        let old = self.s.raw_atomic(stats, AtomicOp::Exchange, at, v);
        if left == 0 {
            return;
        }
        let other = self.cmpc(Pred::Ne, old, self.program);
        let some = self.cmpc(Pred::Ne, old, 0);
        let go = self.land(other, some);
        let next = self.addc(at, 4);
        let _ = self.guarded(go, &mut |lw| {
            lw.note_writer(stats, next, old, left - 1);
            Ok(())
        });
    }

    /// `window_at` of a high dword already computed (`window_read` / `window_write`).
    pub fn window_hi(&mut self, hi: Value, write: bool) {
        if !self.windowed() {
            return;
        }
        let base = self.uma_base();
        let w = if write {
            self.sub(hi, base)
        } else {
            let carried = if self.heap_flat { self.s.m.carried_read_window(hi, base) } else { None };
            carried.unwrap_or_else(|| {
                let distance = self.sub(hi, base);
                let is_zero = self.cmpc(Pred::Eq, hi, 0);
                let zero = self.c(0);
                self.sel(is_zero, zero, distance)
            })
        };
        self.flat_read_high = (self.heap_flat && !write).then_some((w, hi));
        self.wr(VAR_WIN, w);
    }

    /// Descriptor-table reads whose 32-bit address overflowed have high dword one.
    /// Its unsigned distance from the runtime UMA base, validity and safe heap slot
    /// are dispatch invariants. Without overflow the read always uses window zero.
    pub(super) fn high_one_slot(&mut self) -> (Value, Value) {
        if let Some(pair) = self.high_one_slot { return pair; }
        let heap_base = crate::gpu::recomp::MEM_HEAP_BASE;
        let base = self.uma_base();
        let block = self.cur();
        let prev = self.s.m.set_insert_before_term(true);
        self.s.m.set_block(self.init.entry);
        let one = self.c(1);
        let w1 = self.sub(one, base);
        let valid = self.cmpc(Pred::ULt, w1, self.mems.len() as u32);
        let slot = self.addc(w1, heap_base);
        let zero_slot = self.c(heap_base);
        let safe = self.sel(valid, slot, zero_slot);
        self.s.m.set_block(block);
        self.s.m.set_insert_before_term(prev);
        self.high_one_slot = Some((valid, safe));
        (valid, safe)
    }

    /// `Lw::rodata` (the HLSL kernel's `xcl_cload` / `xcl_gload`): the dwords `vals` the load
    /// at `pc` read from memory at `a`, `a + 4`.. (`a` dword-aligned), with those at a code
    /// address inside one of the program's constant data blocks replaced by the block's dword
    /// (`Lw::code_loads`). A load whose address comes from `s_getpc_b64` on every path takes
    /// the block's dwords (0 outside the blocks); one whose address may come from it tells a
    /// code address by the high dword `CODE_ADDRESS_HI`: with several windows by the window of
    /// the access, just selected (`VAR_WIN`), with one by `hi`, the raw high dword of the
    /// address (the memory at the same low dword is read otherwise). `vals` as they are for the
    /// other loads and without data.
    pub(crate) fn rodata_loads(&mut self, pc: u64, hi: Value, a: Value, vals: Vec<Value>) -> Vec<Value> {
        let total: usize = self.rodata.iter().map(|b| b.1.len()).sum();
        let Some(&kind) = self.code_loads.get(&pc) else { return vals };
        if total == 0 {
            return vals;
        }
        let only_code = kind == crate::gpu::recomp::code_loads::CodeLoad::Code;
        let table = match self.rodata_table {
            Some(g) => g,
            None => {
                let words: Vec<u32> = self.rodata.iter().flat_map(|b| b.1.iter().copied()).collect();
                let words: Vec<Value> = words.into_iter().map(|w| self.s.m.i32c(w)).collect();
                let i32 = self.s.m.i32();
                let at = self.s.m.array(total as u64, i32);
                let init = self.s.m.aggregate(at, &words);
                let g = self.s.m.global("xcl_rodata", at, 0, Some(init), true, 4);
                self.rodata_table = Some(g);
                g
            }
        };
        let code = if only_code {
            None
        } else if self.windowed() {
            let w = self.rd(VAR_WIN);
            let base = self.uma_base();
            let hi = self.c(crate::gpu::recomp::CODE_ADDRESS_HI);
            let cw = self.sub(hi, base);
            Some(self.cmp(Pred::Eq, w, cw))
        } else {
            Some(self.cmpc(Pred::Eq, hi, crate::gpu::recomp::CODE_ADDRESS_HI))
        };
        // per block: `a`'s offset in it, its dword's index in the table, the block's bytes
        let mut first = 0u32;
        let mut blocks = Vec::new();
        for (at, len) in self.rodata.iter().map(|b| (b.0, b.1.len() as u32)).filter(|b| b.1 > 0).collect::<Vec<_>>() {
            let k = self.c(at);
            let off = self.sub(a, k);
            let q = self.lshrc(off, 2);
            let q = self.addc(q, first);
            blocks.push((off, q, 4 * len));
            first += len;
        }
        let z = self.c(0);
        vals.into_iter()
            .enumerate()
            .map(|(i, v)| {
                let i = i as u32;
                let (mut inside, mut idx) = (None, z);
                for &(off, q, bytes) in &blocks {
                    let (o, q) = if i == 0 { (off, q) } else { (self.addc(off, 4 * i), self.addc(q, i)) };
                    let c = self.cmpc(Pred::ULt, o, bytes);
                    idx = self.sel(c, q, idx);
                    inside = Some(match inside {
                        Some(x) => self.or(x, c),
                        None => c,
                    });
                }
                let mut inside = inside.expect("a block");
                if let Some(cw) = code {
                    inside = self.and(inside, cw);
                }
                let p = self.s.m.gep(table, &[z, idx]);
                let t = self.s.m.load(p, 4);
                self.sel(inside, t, if only_code { z } else { v })
            })
            .collect()
    }

    /// The window of a buffer access: V# base `d1[15:0]:d0` plus `adds` (the stride bits
    /// `d1[29:16]` are not part of the address).
    pub fn buffer_window(&mut self, d0: Value, d1: Value, adds: &[Ea], write: bool) {
        if self.windowed() {
            let hi = self.andc(d1, 0xFFFF);
            self.window_at(hi, d0, adds, write);
        }
    }

    /// The raw high dword of a FLAT / global access's address (`flat_window`, `addtid_window`):
    /// SADDR's, the VGPR pair's or 0.
    pub fn flat_hi(&mut self, d: &Decoded, addtid: bool) -> Value {
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = Self::fv(d, "SADDR");
        if (addtid || global) && saddr != 0x7D && saddr != 0x7F {
            self.sreg(saddr + 1)
        } else if addtid {
            self.c(0)
        } else {
            self.vreg(Self::fv(d, "ADDR") + 1)
        }
    }

    /// The window of a FLAT / global access: SADDR pair + VGPR offset, or the 64-bit VGPR
    /// address, plus the instruction offset (signed for global).
    pub fn flat_window(&mut self, d: &Decoded, write: bool) {
        if !self.windowed() {
            return;
        }
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = Self::fv(d, "SADDR");
        let addr = Self::fv(d, "ADDR");
        let raw = Self::fv(d, "OFFSET") as u32;
        let off = if global {
            Ea::S(self.c((((raw << 20) as i32) >> 20) as u32))
        } else {
            Ea::U(self.c(raw))
        };
        if global && saddr != 0x7D && saddr != 0x7F {
            let (lo, hi, v) = (self.sreg(saddr), self.sreg(saddr + 1), self.vreg(addr));
            self.window_at(hi, lo, &[Ea::U(v), off], write);
        } else {
            let (lo, hi) = (self.vreg(addr), self.vreg(addr + 1));
            self.window_at(hi, lo, &[off], write);
        }
    }

    /// The window of a `global_*_addtid` access: SADDR pair (or 0) + 4 × lane + offset.
    pub fn addtid_window(&mut self, d: &Decoded, write: bool) {
        if !self.windowed() {
            return;
        }
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = Self::fv(d, "SADDR");
        let raw = Self::fv(d, "OFFSET") as u32;
        let off = if global {
            Ea::S(self.c((((raw << 20) as i32) >> 20) as u32))
        } else {
            Ea::U(self.c(raw))
        };
        let lane = self.lane;
        let l4 = self.shlc(lane, 2);
        let (lo, hi) = match saddr {
            0x7D | 0x7F => (self.c(0), self.c(0)),
            _ => (self.sreg(saddr), self.sreg(saddr + 1)),
        };
        self.window_at(hi, lo, &[Ea::U(l4), off], write);
    }
}
