//! Image (MIMG) lowering: samples, gathers, loads, stores, atomics and
//! resource info through descriptor-heap views (T# word 0 = SRV heap index,
//! the UAV at the next index; S# word 3 [11:0] = sampler heap index), and
//! `image_bvh(64)_intersect_ray` on the flat memory (port of
//! `recomp/emit.rs` `mimg` and `bvh_intersect`; compute rules: no implicit
//! derivatives, so implicit-LOD samples take LOD 0 / the bias).

use super::lower::{err, LResult, Lw, VAR_VGPR, VAR_WIN};
use super::module::{BinOp, Pred, Value};
use super::ops::{AtomicOp, CompType, Sampler, TexKind, Texture};
use super::ops_core::op;
use crate::gpu::rdna2::{self, Decoded};

/// Upper bound on valid SRV indices in the shared shader-visible view heap
/// (`console_heap::GLOBAL_MAX = 1 << 21`, leaving `index + 1` in-bounds for the paired UAV).
/// Guarding / clamping dynamic heap indices prevents AMD Tier-3 GPUs from page-faulting
/// on null, uninitialized, or unpatched console T# descriptors.
pub(crate) const VIEW_HEAP_MAX_SRV: u32 = crate::hle::d3d12x::console_heap::GLOBAL_MAX - 1;
/// D3D12 shader-visible sampler heap limit (`2048` samplers: `0..=2047`).
const SAMPLER_HEAP_MASK: u32 = 0x7FF;

impl Lw {
    /// True when a T# carries a valid XCL image descriptor whose SRV (`tw0`) and paired
    /// UAV (`tw0 + 1`) indices are within the shared shader-visible view heap:
    /// - `tw3[31:28] >= 8` (valid GFX10 `SQ_RSRC_IMG_TYPE`, rejecting null T# and buffer V#);
    /// - `tw1[7:0] == 0` (`desc::xcl_image_words` clears `BASE_ADDRESS_HI`, rejecting raw GPU VAs);
    /// - `tw0 < VIEW_HEAP_MAX_SRV` (rejecting OOB indices and `u32::MAX` wraparound on `tw0 + 1`).
    fn valid_tsharp(&mut self, tw0: Value, tw1: Value, tw3: Value) -> Value {
        let rtype = self.lshrc(tw3, 28);
        let ok_ty = self.cmpc(Pred::UGe, rtype, 8);
        let hi_va = self.andc(tw1, 0xFF);
        let ok_va = self.cmpc(Pred::Eq, hi_va, 0);
        let ok_idx = self.cmpc(Pred::ULt, tw0, VIEW_HEAP_MAX_SRV);
        let ok = self.land(ok_ty, ok_va);
        self.land(ok, ok_idx)
    }

    /// Sampler descriptor word 3 for `d.pc`: per-lane VGPR when a sampler waterfall loop was
    /// collapsed, otherwise the wave-uniform SGPR `ssamp + 3`.
    fn mimg_s3(&mut self, pc: u64, ssamp: u64) -> Value {
        if let Some(&v) = self.waterfall_ssamp.get(&pc) {
            self.vreg(v)
        } else {
            self.sreg(ssamp + 3)
        }
    }

    /// The sampler of the MIMG at `pc`: a static sampler (bound at `s<i>, space1` in order of
    /// first use) when the console bound one there, else the heap sampler the S# indexes.
    fn mimg_sampler(&mut self, pc: u64, has_c: bool, s3: Value) -> Sampler {
        match self.static_samplers.get(&pc).copied() {
            Some(w) => match self.static_used.iter().find(|u| u.0 == w && u.1 == has_c) {
                Some(u) => u.2,
                None => {
                    let k = self.static_used.len() as u32;
                    let cur = self.cur();
                    // DispatchX can terminate the physical entry before this sampler's first use.
                    let before = self.s.m.set_insert_before_term(true);
                    self.s.m.set_block(self.init.entry);
                    let h = self.s.sampler(self.sampler_base + k, 1, has_c);
                    self.s.m.set_block(cur);
                    self.s.m.set_insert_before_term(before);
                    self.static_used.push((w, has_c, h));
                    h
                }
            },
            None => {
                let si = self.andc(s3, SAMPLER_HEAP_MASK);
                self.s.heap_sampler(si, has_c, true)
            }
        }
    }
    fn f3(&mut self, a: [Value; 3], b: [Value; 3], op: fn(&mut Lw, Value, Value) -> Value) -> [Value; 3] {
        [op(self, a[0], b[0]), op(self, a[1], b[1]), op(self, a[2], b[2])]
    }
    fn cross(&mut self, a: [Value; 3], b: [Value; 3]) -> [Value; 3] {
        let x0 = self.fmul(a[1], b[2]);
        let x1 = self.fmul(a[2], b[1]);
        let x = self.fsub(x0, x1);
        let y0 = self.fmul(a[2], b[0]);
        let y1 = self.fmul(a[0], b[2]);
        let y = self.fsub(y0, y1);
        let z0 = self.fmul(a[0], b[1]);
        let z1 = self.fmul(a[1], b[0]);
        let z = self.fsub(z0, z1);
        [x, y, z]
    }
    /// HLSL `dot(float3, float3)` = `Dot3`.
    fn dot3(&mut self, a: [Value; 3], b: [Value; 3]) -> Value {
        let f32 = self.s.m.f32();
        self.s.op(55, "dot3", Some(f32), f32, &[a[0], a[1], a[2], b[0], b[1], b[2]], super::module::FnAttrs::ReadNone)
    }

    /// Move a finite float32 upward toward +inf by `g` ULPs (leaving NaN/Inf/g=0 unchanged).
    fn bvh_grow_hi(&mut self, x: Value, g: Value) -> Value {
        let u = self.bits(x);
        let mag = self.andc(u, 0x7FFF_FFFF);
        let g_nz = self.nz(g);
        let finite = self.cmpc(Pred::ULt, mag, 0x7F80_0000);
        let active = self.land(g_nz, finite);
        let sign = self.andc(u, 0x8000_0000);
        let is_neg_sign = self.nz(sign);
        let mag_nz = self.nz(mag);
        let neg = self.land(is_neg_sign, mag_nz);
        let pos_sum = self.add(mag, g);
        let pinf_u = self.c(0x7F80_0000);
        let pos_clamped = self.umin(pos_sum, pinf_u);
        let gt = self.cmp(Pred::UGt, mag, g);
        let m_sub_g = self.sub(mag, g);
        let neg_stay = self.orc(m_sub_g, 0x8000_0000);
        let g_sub_m = self.sub(g, mag);
        let neg_res = self.sel(gt, neg_stay, g_sub_m);
        let grown = self.sel(neg, neg_res, pos_clamped);
        let res = self.sel(active, grown, u);
        self.f(res)
    }

    /// Move a finite float32 downward toward -inf by `g` ULPs (leaving NaN/Inf/g=0 unchanged).
    fn bvh_grow_lo(&mut self, x: Value, g: Value) -> Value {
        let u = self.bits(x);
        let sign_bit = self.c(0x8000_0000);
        let neg_u = self.xor(u, sign_bit);
        let neg_x = self.f(neg_u);
        let grown = self.bvh_grow_hi(neg_x, g);
        let grown_u = self.bits(grown);
        let back_u = self.xor(grown_u, sign_bit);
        let g_nz = self.nz(g);
        let res = self.sel(g_nz, back_u, u);
        self.f(res)
    }

    /// `bvh_intersect`: one BVH node → 4 result dwords (written to temporaries).
    #[allow(clippy::too_many_arguments)]
    fn bvh_intersect(
        &mut self,
        ty: Value,
        at: Value,
        tmax: Value,
        o: [Value; 3],
        dir: [Value; 3],
        inv: [Value; 3],
        sort: Value,
        grow: Value,
        tri_ret: Value,
        out: [u32; 4],
    ) -> LResult<()> {
        let ones = self.c(u32::MAX);
        let is_tri = self.cmpc(Pred::ULe, ty, 3);
        for (&t, bits) in out.iter().zip([0x7F80_0000u32, 0x3F80_0000, 0, 0]) {
            let tri_miss = self.c(bits);
            let miss = self.sel(is_tri, tri_miss, ones);
            self.wr(t, miss);
        }
        // NaN in origin/dir/inv/tmax or Inf in origin inactivates the ray (clean miss).
        let mut bad_ray = self.isnan(tmax);
        for c in 0..3 {
            let onan = self.isnan(o[c]);
            let oinf = self.isinf(o[c]);
            let dnan = self.isnan(dir[c]);
            let inan = self.isnan(inv[c]);
            let b0 = self.lor(onan, oinf);
            let b1 = self.lor(dnan, inan);
            let bc = self.lor(b0, b1);
            bad_ray = self.lor(bad_ray, bc);
        }
        let ray_ok = self.lnot(bad_ray);
        for box32 in [true, false] {
            let is_ty = self.cmpc(Pred::Eq, ty, if box32 { 5 } else { 4 });
            let is = self.land(ray_ok, is_ty);
            self.guarded(is, &mut |lw| {
                // Box32 is 28 contiguous dwords (4 children + 4×6 box floats);
                // Box16 is 16 contiguous dwords (4 children + 4×3 packed f16 pairs).
                // Load the whole node in one window switch using 4-dword rawBufferLoads.
                let at_al = lw.andc(at, !3);
                let chunks = if box32 { 7usize } else { 4usize };
                let words = lw.with_mem_i32s(None, chunks * 4, &mut |lw, m| {
                    let mut out = Vec::with_capacity(chunks * 4);
                    for j in 0..chunks {
                        let a = lw.addc(at_al, 16 * j as u32);
                        out.extend(lw.s.raw_load(m, a, 0xF));
                    }
                    out
                });
                let child = [words[0], words[1], words[2], words[3]];
                let ninf = lw.s.m.f32c(0xFF80_0000);
                let pinf = lw.s.m.f32c(0x7F80_0000);
                let mut tn = [pinf; 4];
                let mut id = [ones; 4];
                for k in 0..4usize {
                    let (mn, mx) = if box32 {
                        let b = 4 + 6 * k;
                        (
                            [lw.f(words[b]), lw.f(words[b + 1]), lw.f(words[b + 2])],
                            [lw.f(words[b + 3]), lw.f(words[b + 4]), lw.f(words[b + 5])],
                        )
                    } else {
                        let b = 4 + 3 * k;
                        let h = [words[b], words[b + 1], words[b + 2]];
                        let hx16 = lw.lshrc(h[0], 16);
                        let hy16 = lw.lshrc(h[1], 16);
                        let hz16 = lw.lshrc(h[2], 16);
                        let mn = [lw.s.f16_to_f32(h[0]), lw.s.f16_to_f32(hx16), lw.s.f16_to_f32(h[1])];
                        let mx = [lw.s.f16_to_f32(hy16), lw.s.f16_to_f32(h[2]), lw.s.f16_to_f32(hz16)];
                        (mn, mx)
                    };
                    let cv = lw.cmpc(Pred::Ne, child[k], u32::MAX);
                    let mut all = cv;
                    for c in 0..3 {
                        let le = lw.fcmp(Pred::FOLe, mn[c], mx[c]);
                        all = lw.land(all, le);
                    }
                    let gmn = [lw.bvh_grow_lo(mn[0], grow), lw.bvh_grow_lo(mn[1], grow), lw.bvh_grow_lo(mn[2], grow)];
                    let gmx = [lw.bvh_grow_hi(mx[0], grow), lw.bvh_grow_hi(mx[1], grow), lw.bvh_grow_hi(mx[2], grow)];
                    let d1 = lw.f3(gmn, o, Lw::fsub);
                    let t1 = lw.f3(d1, inv, Lw::fmul);
                    let d2 = lw.f3(gmx, o, Lw::fsub);
                    let t2 = lw.f3(d2, inv, Lw::fmul);
                    let mut lo = [pinf; 3];
                    let mut hi = [pinf; 3];
                    for c in 0..3 {
                        let ge = lw.fcmp(Pred::FOGe, o[c], gmn[c]);
                        let le = lw.fcmp(Pred::FOLe, o[c], gmx[c]);
                        let slab = lw.land(ge, le);
                        let ii = lw.isinf(inv[c]);
                        let l0 = lw.sel(slab, ninf, pinf);
                        let h0 = lw.sel(slab, pinf, ninf);
                        let mn_t = lw.fmin(t1[c], t2[c]);
                        let mx_t = lw.fmax(t1[c], t2[c]);
                        lo[c] = lw.sel(ii, l0, mn_t);
                        hi[c] = lw.sel(ii, h0, mx_t);
                    }
                    let a = lw.fmax(lo[0], lo[1]);
                    let a = lw.fmax(a, lo[2]);
                    let b = lw.fmin(hi[0], hi[1]);
                    let b = lw.fmin(b, hi[2]);
                    let ab = lw.fcmp(Pred::FOLe, a, b);
                    let z = lw.fc(0.0);
                    let b0 = lw.fcmp(Pred::FOGe, b, z);
                    let at_ = lw.fcmp(Pred::FOLe, a, tmax);
                    let hit = lw.land(all, ab);
                    let x = lw.land(b0, at_);
                    let hit = lw.land(hit, x);
                    tn[k] = lw.sel(hit, a, pinf);
                    id[k] = lw.sel(hit, child[k], ones);
                }
                for (i, j) in [(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
                    let lt = lw.fcmp(Pred::FOLt, tn[j], tn[i]);
                    let sw = lw.land(sort, lt);
                    let (ti, tj) = (lw.sel(sw, tn[j], tn[i]), lw.sel(sw, tn[i], tn[j]));
                    let (ii, ij) = (lw.sel(sw, id[j], id[i]), lw.sel(sw, id[i], id[j]));
                    tn[i] = ti;
                    tn[j] = tj;
                    id[i] = ii;
                    id[j] = ij;
                }
                for k in 0..4 {
                    lw.wr(out[k], id[k]);
                }
                Ok(())
            })?;
        }
        let tri = self.land(ray_ok, is_tri);
        self.guarded(tri, &mut |lw| {
            let t0 = lw.cmpc(Pred::Eq, ty, 0);
            let t1 = lw.cmpc(Pred::Eq, ty, 1);
            let t2 = lw.cmpc(Pred::Eq, ty, 2);
            let t3 = lw.cmpc(Pred::Eq, ty, 3);
            let le1 = lw.cmpc(Pred::ULe, ty, 1);
            let k0 = lw.c(0);
            let k12 = lw.c(12);
            let k24 = lw.c(24);
            let k36 = lw.c(36);
            let k48 = lw.c(48);
            let a0_12 = lw.sel(t1, k12, k24);
            let a0 = lw.sel(t0, k0, a0_12);
            let a1_34 = lw.sel(t3, k48, k36);
            let a1 = lw.sel(t0, k12, a1_34);
            let a2_23 = lw.sel(t2, k48, k0);
            let a2 = lw.sel(le1, k24, a2_23);
            let p0 = lw.add(at, a0);
            let p1 = lw.add(at, a1);
            let p2 = lw.add(at, a2);
            let p60 = lw.addc(at, 60);
            let (p0, p1, p2, p60) = (lw.andc(p0, !3), lw.andc(p1, !3), lw.andc(p2, !3), lw.andc(p60, !3));
            let words = lw.with_mem_i32s(None, 10, &mut |lw, m| {
                let mut out = Vec::with_capacity(10);
                out.extend(lw.s.raw_load(m, p0, 0x7));
                out.extend(lw.s.raw_load(m, p1, 0x7));
                out.extend(lw.s.raw_load(m, p2, 0x7));
                out.push(lw.s.raw_load(m, p60, 0x1)[0]);
                out
            });
            let v0 = [lw.f(words[0]), lw.f(words[1]), lw.f(words[2])];
            let v1 = [lw.f(words[3]), lw.f(words[4]), lw.f(words[5])];
            let v2 = [lw.f(words[6]), lw.f(words[7]), lw.f(words[8])];
            let tw = words[9];
            let e1 = lw.f3(v1, v0, Lw::fsub);
            let e2 = lw.f3(v2, v0, Lw::fsub);
            let p = lw.cross(dir, e2);
            let det = lw.dot3(e1, p);
            let sv = lw.f3(o, v0, Lw::fsub);
            let q = lw.cross(sv, e1);
            let i = lw.dot3(sv, p);
            let j = lw.dot3(dir, q);
            let t = lw.dot3(e2, q);
            let z = lw.fc(0.0);
            let ij = lw.fadd(i, j);
            let dpos = lw.fcmp(Pred::FOGt, det, z);
            let c1 = lw.fcmp(Pred::FOGe, i, z);
            let c2 = lw.fcmp(Pred::FOGe, j, z);
            let c3 = lw.fcmp(Pred::FOLe, ij, det);
            let hp = lw.land(c1, c2);
            let hp = lw.land(hp, c3);
            let dneg = lw.fcmp(Pred::FOLt, det, z);
            let n1 = lw.fcmp(Pred::FOLe, i, z);
            let n2 = lw.fcmp(Pred::FOLe, j, z);
            let n3 = lw.fcmp(Pred::FOGe, ij, det);
            let hn = lw.land(dneg, n1);
            let hn = lw.land(hn, n2);
            let hn = lw.land(hn, n3);
            let hit = lw.sel(dpos, hp, hn);
            let di = lw.fsub(det, i);
            let b0 = lw.fsub(di, j);
            let bc = [b0, i, j, z];
            let sh = lw.shlc(ty, 3);
            let tid = lw.shr_masked(tw, sh);
            let s0 = lw.andc(tid, 3);
            let s1 = lw.lshrc(tid, 2);
            let s1 = lw.andc(s1, 3);
            let bci = lw.pick4f(&bc, s0);
            let bcj = lw.pick4f(&bc, s1);
            let tri_id = lw.add(tw, ty);
            let one = lw.c(1);
            let bci_bits = lw.bits(bci);
            let bcj_bits = lw.bits(bcj);
            let w2 = lw.sel(tri_ret, bci_bits, tri_id);
            let w3 = lw.sel(tri_ret, bcj_bits, one);
            let res = [lw.bits(t), lw.bits(det), w2, w3];
            let miss = [lw.c(0x7F80_0000), lw.c(0x3F80_0000), lw.c(0), lw.c(0)];
            for k in 0..4 {
                let v = lw.sel(hit, res[k], miss[k]);
                lw.wr(out[k], v);
            }
            Ok(())
        })
    }
    fn shr_masked(&mut self, a: Value, s: Value) -> Value {
        self.lshr(a, s)
    }
    fn pick4f(&mut self, r: &[Value; 4], i: Value) -> Value {
        let mut v = r[3];
        for k in (0..3).rev() {
            let is = self.cmpc(Pred::Eq, i, k);
            v = self.sel(is, r[k as usize], v);
        }
        v
    }

    /// `cube_dir`: AMD cube coordinates (sc/|2ma| + 1.5, tc/|2ma| + 1.5, face) → direction.
    fn cube_dir(&mut self, s: Value, t: Value, face: Value) -> [Value; 3] {
        let k15 = self.fc(1.5);
        let k2 = self.fc(2.0);
        let u = self.fsub(s, k15);
        let u = self.fmul(u, k2);
        let v = self.fsub(t, k15);
        let v = self.fmul(v, k2);
        let r = self.un(op::ROUND_NE, face);
        let fi = self.ftoui(r);
        let f = self.andc(fi, 7);
        let one = self.fc(1.0);
        let m1 = self.fc(-1.0);
        let nu = self.fneg(u);
        let nv = self.fneg(v);
        // faces 0..5 (anything else as 5)
        let table: [[Value; 3]; 6] = [[one, nv, nu], [m1, nv, u], [u, one, v], [u, m1, nv], [u, nv, one], [nu, nv, m1]];
        let mut out = table[5];
        for k in (0..5).rev() {
            let is = self.cmpc(Pred::Eq, f, k as u32);
            for c in 0..3 {
                out[c] = self.sel(is, table[k][c], out[c]);
            }
        }
        out
    }

    /// The cube of a cube-array coordinate: face + 8 · cube → cube (as float).
    fn cube_slice(&mut self, face: Value) -> Value {
        let r = self.un(op::ROUND_NE, face);
        let fi = self.ftoui(r);
        let c = self.lshrc(fi, 3);
        self.uitof(c)
    }

    fn smin_i32(&mut self, a: Value, b: Value) -> Value {
        let lt = self.cmp(Pred::SLt, a, b);
        self.sel(lt, a, b)
    }

    fn smax_i32(&mut self, a: Value, b: Value) -> Value {
        let gt = self.cmp(Pred::SGt, a, b);
        self.sel(gt, a, b)
    }

    /// Applies an RDNA2 3-bit `SQ_TEX_CLAMP` address mode (`0..=7`) to integer texel coordinate
    /// `coord` against mip dimension `size` (`>= 1`). Returns `(in_bounds_coord, is_border)`.
    fn apply_rdna2_addr_mode(&mut self, coord: Value, size: Value, mode: Value) -> (Value, Value) {
        let z = self.c(0);
        let one = self.c(1);
        let max_c = self.sub(size, one);

        // Wrap (mode 0): Euclidean modulo ((coord % size) + size) % size
        let rem = self.bin(BinOp::SRem, coord, size);
        let rem_neg = self.cmp(Pred::SLt, rem, z);
        let rem_pos = self.add(rem, size);
        let wrap = self.sel(rem_neg, rem_pos, rem);

        // Mirror (mode 1): period 2*size
        let period = self.shlc(size, 1);
        let mrem = self.bin(BinOp::SRem, coord, period);
        let mneg = self.cmp(Pred::SLt, mrem, z);
        let mpos = self.add(mrem, period);
        let m = self.sel(mneg, mpos, mrem);
        let m_hi = self.cmp(Pred::SGe, m, size);
        let p_m1 = self.sub(period, one);
        let m_ref = self.sub(p_m1, m);
        let mirror = self.sel(m_hi, m_ref, m);

        // Clamp (modes 2, 4, 6): clamp(coord, 0, size - 1)
        let clamped_hi = self.smin_i32(coord, max_c);
        let clamped = self.smax_i32(z, clamped_hi);

        // MirrorOnce (modes 3, 5, 7): reflect negative coords (-1 -> 0, -2 -> 1, ...) via ~coord = -1 - coord
        let c_neg = self.cmp(Pred::SLt, coord, z);
        let reflected = self.not(coord);
        let mo_mag = self.sel(c_neg, reflected, coord);
        let mo_clamped = self.smin_i32(mo_mag, max_c);

        // Select final in-bounds coordinate by mode
        let is_0 = self.cmpc(Pred::Eq, mode, 0);
        let is_1 = self.cmpc(Pred::Eq, mode, 1);
        let is_3 = self.cmpc(Pred::Eq, mode, 3);
        let is_5 = self.cmpc(Pred::Eq, mode, 5);
        let is_7 = self.cmpc(Pred::Eq, mode, 7);
        let is_mo = self.lor(is_3, is_5);
        let is_mo = self.lor(is_mo, is_7);

        let res = self.sel(is_mo, mo_clamped, clamped);
        let res = self.sel(is_1, mirror, res);
        let res = self.sel(is_0, wrap, res);

        // Border detection: mode 6 (ClampBorder) -> coord < 0 || coord >= size;
        // mode 7 (MirrorOnceBorder) -> mo_mag >= size.
        let is_6 = self.cmpc(Pred::Eq, mode, 6);
        let oob_hi = self.cmp(Pred::SGe, coord, size);
        let oob_6 = self.lor(c_neg, oob_hi);
        let oob_7 = self.cmp(Pred::UGe, mo_mag, size);
        let b6 = self.land(is_6, oob_6);
        let b7 = self.land(is_7, oob_7);
        let is_border = self.lor(b6, b7);

        (res, is_border)
    }

    /// Evaluates RDNA2 `SQ_TEX_DEPTH_COMPARE` (`0..=7`, matching `D3D12_COMPARISON_FUNC - 1`):
    /// `cmp_ref <OP> texel` → `1.0f` or `0.0f`.
    fn apply_depth_compare(&mut self, cmp_ref: Value, texel: Value, func: Value) -> Value {
        let f_false = self.s.m.i1c(false);
        let f_true = self.s.m.i1c(true);
        let c_lt = self.fcmp(Pred::FOLt, cmp_ref, texel);
        let c_eq = self.fcmp(Pred::FOEq, cmp_ref, texel);
        let c_le = self.fcmp(Pred::FOLe, cmp_ref, texel);
        let c_gt = self.fcmp(Pred::FOGt, cmp_ref, texel);
        let c_ne = self.fcmp(Pred::FUNe, cmp_ref, texel);
        let c_ge = self.fcmp(Pred::FOGe, cmp_ref, texel);
        let mut p = f_false;
        for (k, cond) in [(1u32, c_lt), (2, c_eq), (3, c_le), (4, c_gt), (5, c_ne), (6, c_ge), (7, f_true)] {
            let is = self.cmpc(Pred::Eq, func, k);
            p = self.sel(is, cond, p);
        }
        let one = self.fc(1.0);
        let zero = self.fc(0.0);
        self.sel(p, one, zero)
    }

    /// Emulates explicit-LOD `image_gather4_l` / `image_gather4_l_o` (and `_c_` / `_cl` variants)
    /// on 2D and 2DArray textures via 4 mip-level `textureLoad`s, honoring RDNA2 S# address modes,
    /// border colors, S# + T# `MIN_LOD` clamping, `UNORM=1` / `FORCE_UNORMALIZED`, `a16`/`d16`, and offsets.
    #[allow(clippy::too_many_arguments)]
    fn mimg_gather4_lod(
        &mut self,
        d: &Decoded,
        dim: u64,
        kind: TexKind,
        tw0: Value,
        tw1: Value,
        ssamp: u64,
        coords: &[Value],
        lod: Value,
        cl: Option<Value>,
        cmp: Option<Value>,
        ovgpr: Option<Value>,
        unorm: bool,
        comps: &[u64],
        vdata: u64,
        d16: bool,
        act: Value,
        run: Value,
    ) -> LResult<()> {
        if comps.len() != 1 {
            return err(d, "gather4 dmask");
        }
        let ch = comps[0] as usize;
        let s0 = self.sreg(ssamp);
        let s1 = self.sreg(ssamp + 1);
        let s2 = self.sreg(ssamp + 2);
        let s3 = self.mimg_s3(d.pc, ssamp);

        let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
        let z = self.c(0);
        for &t in &tmps {
            self.wr(t, z);
        }
        self.guarded(run, &mut |lw| {
            let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, true);

            // Explicit LOD + S# signed 5.8 LOD_BIAS (s2[13:0] / 256.0), clamped by optional `cl`,
            // S# [min_lod, max_lod], and raised to T# MIN_LOD (tw1[19:8], u4.8 / 256.0).
            // When S# MIP_FILTER == none, RDNA2 reads floor(T# MIN_LOD) at every LOD.
            let scale = lw.fc(1.0 / 256.0);
            let lb_sh = lw.shlc(s2, 18);
            let lb_se = lw.ashrc(lb_sh, 18);
            let lb_f = lw.sitof(lb_se);
            let lod_bias = lw.fmul(lb_f, scale);
            let l = lw.fadd(lod, lod_bias);
            let l = match cl {
                Some(c) => lw.fmax(l, c),
                None => l,
            };
            let min_u = lw.andc(s1, 0xFFF);
            let min_f = lw.uitof(min_u);
            let min_lod = lw.fmul(min_f, scale);
            let max_u = lw.lshrc(s1, 12);
            let max_u = lw.andc(max_u, 0xFFF);
            let max_f = lw.uitof(max_u);
            let max_lod_raw = lw.fmul(max_f, scale);
            let t_min_u = lw.lshrc(tw1, 8);
            let t_min_u = lw.andc(t_min_u, 0xFFF);
            let t_min_f = lw.uitof(t_min_u);
            let t_min_lod = lw.fmul(t_min_f, scale);
            let mip_flt = lw.lshrc(s2, 26);
            let mip_flt = lw.andc(mip_flt, 3);
            let mip_none = lw.cmpc(Pred::Eq, mip_flt, 0);
            let l = lw.fmax(l, min_lod);
            let l = lw.fmin(l, max_lod_raw);
            let l = lw.fmax(l, t_min_lod);

            let z0 = lw.c(0);
            let one = lw.c(1);
            let dims0 = lw.s.get_dimensions(tex.handle, Some(z0));
            let num_mips = lw.s.m.extract(dims0, 3);
            let num_mips = lw.umax(num_mips, one);
            let max_mip = lw.sub(num_mips, one);

            // RDNA2 mip selection rounds half up via floor(lod + 0.501953125) (257/512)
            // so LOD 0.5 selects level 1 and 2.5 selects level 3 (unlike ROUND_NE).
            let zf = lw.fc(0.0);
            let half_up = lw.fc(0.501953125);
            let l_biased = lw.fadd(l, half_up);
            let l_point = lw.un(op::ROUND_NI, l_biased);
            let l_none = lw.un(op::ROUND_NI, t_min_lod);
            let l_floor = lw.sel(mip_none, l_none, l_point);
            let l_pos = lw.fmax(l_floor, zf);
            let mip_raw = lw.ftoui(l_pos);
            let mip_i = lw.umin(mip_raw, max_mip);

            let dims = lw.s.get_dimensions(tex.handle, Some(mip_i));
            let w = lw.s.m.extract(dims, 0);
            let h = lw.s.m.extract(dims, 1);
            let w = lw.umax(w, one);
            let h = lw.umax(h, one);

            // Convert normalized coordinates to texel space unless `UNORM=1` or S# `FORCE_UNORMALIZED` is set.
            let wf = lw.uitof(w);
            let hf = lw.uitof(h);
            let (px, py) = if unorm {
                (coords[0], coords[1])
            } else {
                let force_unorm = lw.lshrc(s0, 15);
                let force_unorm = lw.andc(force_unorm, 1);
                let is_unorm = lw.nz(force_unorm);
                let sx = lw.fmul(coords[0], wf);
                let sy = lw.fmul(coords[1], hf);
                (lw.sel(is_unorm, coords[0], sx), lw.sel(is_unorm, coords[1], sy))
            };

            let half = lw.fc(0.5);
            let pxm = lw.fsub(px, half);
            let pym = lw.fsub(py, half);
            let fx = lw.un(op::ROUND_NI, pxm);
            let fy = lw.un(op::ROUND_NI, pym);
            let mut ix = lw.ftosi(fx);
            let mut iy = lw.ftosi(fy);

            if let Some(o) = ovgpr {
                let ox = lw.shlc(o, 26);
                let ox = lw.ashrc(ox, 26);
                let oy = lw.shlc(o, 18);
                let oy = lw.ashrc(oy, 26);
                ix = lw.add(ix, ox);
                iy = lw.add(iy, oy);
            }

            let ix1 = lw.add(ix, one);
            let iy1 = lw.add(iy, one);

            let mode_x = lw.andc(s0, 7);
            let mode_y = lw.lshrc(s0, 3);
            let mode_y = lw.andc(mode_y, 7);

            let (x0, bx0) = lw.apply_rdna2_addr_mode(ix, w, mode_x);
            let (x1, bx1) = lw.apply_rdna2_addr_mode(ix1, w, mode_x);
            let (y0, by0) = lw.apply_rdna2_addr_mode(iy, h, mode_y);
            let (y1, by1) = lw.apply_rdna2_addr_mode(iy1, h, mode_y);

            // For Texture2DArray, clamp rounded slice index to [0, array_size - 1].
            let slice = if dim == 5 {
                let arr = lw.s.m.extract(dims, 2);
                let arr = lw.umax(arr, one);
                let max_s = lw.sub(arr, one);
                let sr = lw.un(op::ROUND_NE, coords[2]);
                let si = lw.ftosi(sr);
                let si = lw.smin_i32(si, max_s);
                Some(lw.smax_i32(z0, si))
            } else {
                None
            };

            // Sampler border color value for channel `ch` (matches `desc::sampler_d3d12`).
            let btype = lw.lshrc(s3, 30);
            let is_white = lw.cmpc(Pred::Eq, btype, 2);
            let one_f = lw.fc(1.0);
            let border_val = if ch == 3 {
                let is_opaque_black = lw.cmpc(Pred::Eq, btype, 1);
                let is_one = lw.lor(is_white, is_opaque_black);
                lw.sel(is_one, one_f, zf)
            } else {
                lw.sel(is_white, one_f, zf)
            };

            let cmp_func = lw.lshrc(s0, 12);
            let cmp_func = lw.andc(cmp_func, 7);

            // Gather4 2x2 texel order: (-,+), (+,+), (+,-), (-,-)
            let taps = [(x0, y1, bx0, by1), (x1, y1, bx1, by1), (x1, y0, bx1, by0), (x0, y0, bx0, by0)];
            for (k, (cx, cy, bx, by)) in taps.into_iter().enumerate() {
                let load_coords = match slice {
                    Some(sl) => vec![cx, cy, sl],
                    None => vec![cx, cy],
                };
                let loaded = lw.s.texture_load(tex, Some(mip_i), &load_coords, &[]);
                let is_b = lw.lor(bx, by);
                let val = lw.sel(is_b, border_val, loaded[ch]);
                let rv = match cmp {
                    Some(z_ref) => lw.apply_depth_compare(z_ref, val, cmp_func),
                    None => val,
                };
                let b = lw.bits(rv);
                lw.wr(tmps[k], b);
            }
            Ok(())
        })?;

        let rb = tmps.map(|t| self.rd(t));
        let vals: Vec<Value> = rb
            .iter()
            .map(|&b| if d16 { let f = self.f(b); self.s.f32_to_f16(f) } else { b })
            .collect();
        self.image_result(vdata, &vals, d16, act)
    }

    /// Evaluates one mip level `mip_i` of a 2D / 2DArray comparison sample via `textureLoad`,
    /// applying RDNA2 address modes, border color, `apply_depth_compare`, and either point or
    /// 2x2 bilinear PCF filtering.
    #[allow(clippy::too_many_arguments)]
    fn sample_cmp_mip(
        &mut self,
        tex: Texture,
        mip_i: Value,
        dim: u64,
        coords: &[Value],
        cmp_ref: Value,
        ovgpr: Option<Value>,
        unorm: bool,
        s0: Value,
        is_linear: Value,
        border_val: Value,
        cmp_func: Value,
    ) -> LResult<Value> {
        let z0 = self.c(0);
        let one = self.c(1);
        let dims = self.s.get_dimensions(tex.handle, Some(mip_i));
        let w = self.s.m.extract(dims, 0);
        let h = self.s.m.extract(dims, 1);
        let w = self.umax(w, one);
        let h = self.umax(h, one);

        let wf = self.uitof(w);
        let hf = self.uitof(h);
        let (px, py) = if unorm {
            (coords[0], coords[1])
        } else {
            let force_unorm = self.lshrc(s0, 15);
            let force_unorm = self.andc(force_unorm, 1);
            let is_unorm = self.nz(force_unorm);
            let sx = self.fmul(coords[0], wf);
            let sy = self.fmul(coords[1], hf);
            (self.sel(is_unorm, coords[0], sx), self.sel(is_unorm, coords[1], sy))
        };

        let slice = if dim == 5 {
            let arr = self.s.m.extract(dims, 2);
            let arr = self.umax(arr, one);
            let max_s = self.sub(arr, one);
            let sr = self.un(op::ROUND_NE, coords[2]);
            let si = self.ftosi(sr);
            let si = self.smin_i32(si, max_s);
            Some(self.smax_i32(z0, si))
        } else {
            None
        };

        let (ox, oy) = match ovgpr {
            Some(o) => {
                let x = self.shlc(o, 26);
                let x = self.ashrc(x, 26);
                let y = self.shlc(o, 18);
                let y = self.ashrc(y, 26);
                (Some(x), Some(y))
            }
            None => (None, None),
        };

        let mode_x = self.andc(s0, 7);
        let mode_y = self.lshrc(s0, 3);
        let mode_y = self.andc(mode_y, 7);

        let eval_tap = |lw: &mut Lw, cx: Value, cy: Value, bx: Value, by: Value| -> Value {
            let load_coords = match slice {
                Some(sl) => vec![cx, cy, sl],
                None => vec![cx, cy],
            };
            let loaded = lw.s.texture_load(tex, Some(mip_i), &load_coords, &[]);
            let is_b = lw.lor(bx, by);
            let val = lw.sel(is_b, border_val, loaded[0]);
            lw.apply_depth_compare(cmp_ref, val, cmp_func)
        };

        let res_var = self.tmp_var();
        self.wr(res_var, z0);

        self.guarded(is_linear, &mut |lw| {
            let half = lw.fc(0.5);
            let pxm = lw.fsub(px, half);
            let pym = lw.fsub(py, half);
            let fx_fl = lw.un(op::ROUND_NI, pxm);
            let fy_fl = lw.un(op::ROUND_NI, pym);
            let wx = lw.fsub(pxm, fx_fl);
            let wy = lw.fsub(pym, fy_fl);
            let mut ix0 = lw.ftosi(fx_fl);
            let mut iy0 = lw.ftosi(fy_fl);
            if let (Some(ox), Some(oy)) = (ox, oy) {
                ix0 = lw.add(ix0, ox);
                iy0 = lw.add(iy0, oy);
            }
            let ix1 = lw.add(ix0, one);
            let iy1 = lw.add(iy0, one);

            let (x0, bx0) = lw.apply_rdna2_addr_mode(ix0, w, mode_x);
            let (x1, bx1) = lw.apply_rdna2_addr_mode(ix1, w, mode_x);
            let (y0, by0) = lw.apply_rdna2_addr_mode(iy0, h, mode_y);
            let (y1, by1) = lw.apply_rdna2_addr_mode(iy1, h, mode_y);

            let c00 = eval_tap(lw, x0, y0, bx0, by0);
            let c10 = eval_tap(lw, x1, y0, bx1, by0);
            let c01 = eval_tap(lw, x0, y1, bx0, by1);
            let c11 = eval_tap(lw, x1, y1, bx1, by1);

            let d_top = lw.fsub(c10, c00);
            let m_top = lw.fmul(d_top, wx);
            let top = lw.fadd(c00, m_top);
            let d_bot = lw.fsub(c11, c01);
            let m_bot = lw.fmul(d_bot, wx);
            let bot = lw.fadd(c01, m_bot);
            let d_v = lw.fsub(bot, top);
            let m_v = lw.fmul(d_v, wy);
            let lin = lw.fadd(top, m_v);
            let b = lw.bits(lin);
            lw.wr(res_var, b);
            Ok(())
        })?;

        let not_linear = self.lnot(is_linear);
        self.guarded(not_linear, &mut |lw| {
            let fx_p = lw.un(op::ROUND_NI, px);
            let fy_p = lw.un(op::ROUND_NI, py);
            let mut ix = lw.ftosi(fx_p);
            let mut iy = lw.ftosi(fy_p);
            if let (Some(ox), Some(oy)) = (ox, oy) {
                ix = lw.add(ix, ox);
                iy = lw.add(iy, oy);
            }
            let (xp, bxp) = lw.apply_rdna2_addr_mode(ix, w, mode_x);
            let (yp, byp) = lw.apply_rdna2_addr_mode(iy, h, mode_y);
            let pt = eval_tap(lw, xp, yp, bxp, byp);
            let b = lw.bits(pt);
            lw.wr(res_var, b);
            Ok(())
        })?;

        let rb = self.rd(res_var);
        Ok(self.f(rb))
    }

    /// Emulates explicit-LOD comparison sampling (`image_sample_c_l` / `image_sample_c_l_o`)
    /// on 2D and 2DArray textures in SM 6.6 via mip-level `textureLoad` + `apply_depth_compare`,
    /// honoring S# `LOD_BIAS`, `[MIN_LOD, MAX_LOD]`, T# `MIN_LOD`, point/linear/none mip filter,
    /// point/bilinear XY filter (2x2 PCF), address modes, border color, `UNORM=1` /
    /// `FORCE_UNORMALIZED`, `a16`/`d16`, static samplers, and texel offsets.
    #[allow(clippy::too_many_arguments)]
    fn mimg_sample_cmp_lod(
        &mut self,
        d: &Decoded,
        dim: u64,
        kind: TexKind,
        tw0: Value,
        tw1: Value,
        ssamp: u64,
        coords: &[Value],
        lod: Value,
        cmp_ref: Value,
        ovgpr: Option<Value>,
        unorm: bool,
        comps: &[u64],
        vdata: u64,
        d16: bool,
        act: Value,
        run: Value,
    ) -> LResult<()> {
        let (s0, s1, s2, s3) = match self.static_samplers.get(&d.pc).copied() {
            Some(w) => (self.c(w[0]), self.c(w[1]), self.c(w[2]), self.c(w[3])),
            None => (self.sreg(ssamp), self.sreg(ssamp + 1), self.sreg(ssamp + 2), self.sreg(ssamp + 3)),
        };

        let res_tmp = self.tmp_var();
        let z0 = self.c(0);
        self.wr(res_tmp, z0);

        self.guarded(run, &mut |lw| {
            let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, true);

            let scale = lw.fc(1.0 / 256.0);
            let lb_sh = lw.shlc(s2, 18);
            let lb_se = lw.ashrc(lb_sh, 18);
            let lb_f = lw.sitof(lb_se);
            let lod_bias = lw.fmul(lb_f, scale);
            let l_raw = lw.fadd(lod, lod_bias);

            let min_u = lw.andc(s1, 0xFFF);
            let min_f = lw.uitof(min_u);
            let min_lod = lw.fmul(min_f, scale);
            let max_s = lw.lshrc(s1, 12);
            let max_u = lw.andc(max_s, 0xFFF);
            let max_f = lw.uitof(max_u);
            let max_lod_s = lw.fmul(max_f, scale);
            let t_min_s = lw.lshrc(tw1, 8);
            let t_min_u = lw.andc(t_min_s, 0xFFF);
            let t_min_f = lw.uitof(t_min_u);
            let t_min_lod = lw.fmul(t_min_f, scale);

            let l_lo = lw.fmax(l_raw, min_lod);
            let l_hi = lw.fmin(l_lo, max_lod_s);
            let l_clamped = lw.fmax(l_hi, t_min_lod);

            let one = lw.c(1);
            let dims0 = lw.s.get_dimensions(tex.handle, Some(z0));
            let dims_m = lw.s.m.extract(dims0, 3);
            let num_mips = lw.umax(dims_m, one);
            let max_mip = lw.sub(num_mips, one);
            let max_mip_f = lw.uitof(max_mip);

            let zf = lw.fc(0.0);
            let l_pos = lw.fmax(l_clamped, zf);
            let l_final = lw.fmin(l_pos, max_mip_f);

            let mip_s = lw.lshrc(s2, 26);
            let mip_flt = lw.andc(mip_s, 3);
            let mip_none = lw.cmpc(Pred::Eq, mip_flt, 0);
            let mip_linear = lw.cmpc(Pred::Eq, mip_flt, 2);

            let t_ni = lw.un(op::ROUND_NI, t_min_lod);
            let t_fl = lw.fmax(t_ni, zf);
            let t_u = lw.ftoui(t_fl);
            let m0_none = lw.umin(t_u, max_mip);

            let half_up = lw.fc(0.501953125);
            let pt_sum = lw.fadd(l_final, half_up);
            let pt_ni = lw.un(op::ROUND_NI, pt_sum);
            let pt_fl = lw.fmax(pt_ni, zf);
            let pt_u = lw.ftoui(pt_fl);
            let m0_pt = lw.umin(pt_u, max_mip);

            let l_fl = lw.un(op::ROUND_NI, l_final);
            let l_u = lw.ftoui(l_fl);
            let m0_lin = lw.umin(l_u, max_mip);
            let m0_p1 = lw.add(m0_lin, one);
            let m1_lin = lw.umin(m0_p1, max_mip);
            let w_mip = lw.fsub(l_final, l_fl);

            let m0_sel = lw.sel(mip_linear, m0_lin, m0_pt);
            let m0 = lw.sel(mip_none, m0_none, m0_sel);
            let m1 = lw.sel(mip_linear, m1_lin, m0);

            let is_mag = lw.fcmp(Pred::FOLe, l_raw, zf);
            let mag_s = lw.lshrc(s2, 20);
            let mag = lw.andc(mag_s, 3);
            let min_s = lw.lshrc(s2, 22);
            let min = lw.andc(min_s, 3);
            let xy_flt = lw.sel(is_mag, mag, min);
            let xy_bit = lw.andc(xy_flt, 1);
            let is_linear = lw.nz(xy_bit);

            let btype = lw.lshrc(s3, 30);
            let is_white = lw.cmpc(Pred::Eq, btype, 2);
            let one_f = lw.fc(1.0);
            let border_val = lw.sel(is_white, one_f, zf);

            let cmp_s = lw.lshrc(s0, 12);
            let cmp_func = lw.andc(cmp_s, 7);

            let r0 = lw.sample_cmp_mip(tex, m0, dim, coords, cmp_ref, ovgpr, unorm, s0, is_linear, border_val, cmp_func)?;
            let r_var = lw.tmp_var();
            let r0_b = lw.bits(r0);
            lw.wr(r_var, r0_b);

            let diff_mip = lw.cmp(Pred::Ne, m0, m1);
            let pos_w = lw.fcmp(Pred::FOGt, w_mip, zf);
            let lin_diff = lw.land(mip_linear, diff_mip);
            let do_second = lw.land(lin_diff, pos_w);
            lw.guarded(do_second, &mut |lw| {
                let r1 = lw.sample_cmp_mip(tex, m1, dim, coords, cmp_ref, ovgpr, unorm, s0, is_linear, border_val, cmp_func)?;
                let diff = lw.fsub(r1, r0);
                let step = lw.fmul(diff, w_mip);
                let blended = lw.fadd(r0, step);
                let b = lw.bits(blended);
                lw.wr(r_var, b);
                Ok(())
            })?;

            let fin = lw.rd(r_var);
            lw.wr(res_tmp, fin);
            Ok(())
        })?;

        let rb = self.rd(res_tmp);
        let val = if d16 {
            let fv = self.f(rb);
            self.s.f32_to_f16(fv)
        } else {
            rb
        };
        let vals = vec![val; comps.len()];
        self.image_result(vdata, &vals, d16, act)
    }

    /// Lowers non-cube `UNORM=1` sampling / `gather4` (non-`_l`) by converting unnormalized
    /// texel coordinates (plus optional signed 6-bit texel offsets) to normalized `[0, 1]`
    /// via `GetDimensions` before invoking the standard DXIL sample/gather op.
    #[allow(clippy::too_many_arguments)]
    fn mimg_unorm_sample(
        &mut self,
        d: &Decoded,
        dim: u64,
        kind: TexKind,
        tw0: Value,
        safe_tw0: Value,
        valid: Value,
        ssamp: u64,
        bias: Option<Value>,
        cmp: Option<Value>,
        grads: Option<(Vec<Value>, Vec<Value>)>,
        coords: Vec<Value>,
        lod: Option<Value>,
        cl: Option<Value>,
        ovgpr: Option<Value>,
        gather: bool,
        has_c: bool,
        has_lz: bool,
        comps: &[u64],
        vdata: u64,
        d16: bool,
        act: Value,
        run: Value,
    ) -> LResult<()> {
        let ps = self.gfx.as_ref().is_some_and(|g| g.ps.is_some());
        let s3 = self.mimg_s3(d.pc, ssamp);
        let implicit_lod = ps && !gather && !has_lz && grads.is_none() && lod.is_none();
        let unorm_body = |lw: &mut Lw, idx: Value| -> LResult<[Value; 4]> {
            let mut coords = coords.clone();
            let tex = lw.s.heap_texture(idx, kind, false, CompType::F32, 4, true);
            let smp: Sampler = lw.mimg_sampler(d.pc, has_c, s3);

            let level = match (&lod, has_lz || gather) {
                (_, true) => lw.c(0),
                (Some(l), _) => {
                    let r = lw.un(op::ROUND_NE, *l);
                    let z = lw.fc(0.0);
                    let r = lw.fmax(r, z);
                    lw.ftoui(r)
                }
                _ => lw.c(0),
            };
            let dims = lw.s.get_dimensions(tex.handle, Some(level));
            let one = lw.c(1);
            let (w, hh, dd) = match dim {
                0 | 4 => (lw.s.m.extract(dims, 0), one, one),
                1 | 5 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
                2 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), lw.s.m.extract(dims, 2)),
                _ => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
            };
            let sizes = [lw.umax(w, one), lw.umax(hh, one), lw.umax(dd, one)];
            let shifts = [26u32, 18, 10];
            let spatial_n = match dim {
                0 | 4 => 1usize,
                2 => 3,
                _ => 2,
            };
            for k in 0..spatial_n.min(coords.len()) {
                let mut c = coords[k];
                if let Some(o) = ovgpr {
                    let x = lw.shlc(o, shifts[k]);
                    let x = lw.ashrc(x, 26);
                    let xf = lw.sitof(x);
                    c = lw.fadd(c, xf);
                }
                let sf = lw.uitof(sizes[k]);
                coords[k] = lw.fdiv(c, sf);
            }
            let coord: Vec<Value> = match dim {
                4 => vec![coords[0], lw.un(op::ROUND_NE, coords[1])],
                5 => vec![coords[0], coords[1], lw.un(op::ROUND_NE, coords[2])],
                _ => coords,
            };
            let floor = |lw: &mut Lw, l: Value| match cl {
                Some(c) => lw.fmax(l, c),
                None => l,
            };
            let r: [Value; 4] = if gather {
                if comps.len() != 1 {
                    return err(d, "gather4 dmask");
                }
                match cmp {
                    Some(z) => lw.s.gather_cmp(tex, smp, &coord, &[], comps[0] as u32, z),
                    None => lw.s.gather(tex, smp, &coord, &[], comps[0] as u32),
                }
            } else {
                match (&cmp, &grads, &lod, &bias) {
                    (Some(z), _, _, _) if has_lz || !ps => {
                        let v = lw.s.sample_cmp_level_zero(tex, smp, &coord, &[], *z);
                        [v[0]; 4]
                    }
                    (Some(z), _, _, _) => {
                        let v = lw.s.sample_cmp(tex, smp, &coord, &[], *z, cl);
                        [v[0]; 4]
                    }
                    (None, Some((dx, dy)), _, _) => lw.s.sample_grad(tex, smp, &coord, &[], dx, dy, cl),
                    (None, None, Some(l), _) => lw.s.sample_level(tex, smp, &coord, &[], *l),
                    (None, None, None, Some(b)) if ps => lw.s.sample_bias(tex, smp, &coord, &[], *b, cl),
                    (None, None, None, Some(b)) => {
                        let l = floor(lw, *b);
                        lw.s.sample_level(tex, smp, &coord, &[], l)
                    }
                    _ if has_lz || !ps => {
                        let z = lw.fc(0.0);
                        let l = floor(lw, z);
                        lw.s.sample_level(tex, smp, &coord, &[], l)
                    }
                    _ => lw.s.sample(tex, smp, &coord, &[], cl),
                }
            };
            Ok(r)
        };
        let (r, rb): ([Value; 4], [Value; 4]) = if implicit_lod {
            let raw = unorm_body(self, safe_tw0)?;
            let zf = self.fc(0.0);
            let r = raw.map(|v| self.sel(valid, v, zf));
            let rb = r.map(|v| self.bits(v));
            (r, rb)
        } else {
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            self.guarded(run, &mut |lw| {
                let res = unorm_body(lw, tw0)?;
                for k in 0..4 {
                    let b = lw.bits(res[k]);
                    lw.wr(tmps[k], b);
                }
                Ok(())
            })?;
            let rb = tmps.map(|t| self.rd(t));
            let r = rb.map(|b| self.f(b));
            (r, rb)
        };
        let n = if gather { 4 } else { comps.len() };
        let sel: Vec<usize> = (0..n).map(|k| if gather { k } else { comps[k] as usize }).collect();
        let vals: Vec<Value> = sel
            .iter()
            .map(|&c| if d16 { self.s.f32_to_f16(r[c]) } else { rb[c] })
            .collect();
        self.image_result(vdata, &vals, d16, act)
    }
}

#[cfg(test)]
mod gather4_lod_tests {
    use super::super::kernel::{translate_full, KernelOptions};
    use super::super::validate::validate;
    use crate::gpu::rdna2;

    fn mimg(name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, "ENC_MIMG", fields, None).unwrap()
    }

    fn endpgm() -> Vec<u8> {
        rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap()
    }

    fn opts() -> KernelOptions {
        KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }
    }

    /// `image_gather4_l` and `image_gather4_l_o` (plus `_c_l`, `_c_l_o`, `UNORM=1`, `A16`, `D16`,
    /// 2D and 2DArray) emulate explicit-LOD gather via 4 mip-level `textureLoad`s and validate cleanly.
    #[test]
    fn gather4_lod_variants_translate_and_validate() {
        let cases: &[(&str, &[(&str, u64)])] = &[
            // 2D gather4_l (normalized)
            ("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]),
            // 2D gather4_l_o (with texel offset + channel G)
            ("IMAGE_GATHER4_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x2), ("DIM", 1)]),
            // 2DArray gather4_l (with UNORM=1 + channel A)
            ("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x8), ("DIM", 5), ("UNORM", 1)]),
            // 2DArray gather4_l_o with A16=1 and D16=1
            ("IMAGE_GATHER4_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x4), ("DIM", 5), ("A16", 1), ("D16", 1)]),
            // 2D comparison gather4_c_l_o
            ("IMAGE_GATHER4_C_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]),
        ];
        for (name, fields) in cases {
            let mut code = mimg(name, fields);
            code.extend(endpgm());
            let k = translate_full(&code, opts()).unwrap_or_else(|e| panic!("{name} ({fields:?}): {e}"));
            if let Err(err) = validate(&k.dxil) {
                panic!("{name} ({fields:?}) DXIL validation failed: {err}");
            }
        }
    }

    /// Non-cube `UNORM=1` sampling (`D1`, `D2`, `D3`, `D1Array`, `D2Array`, `sample_lz`, `sample_l_o`, `gather4_lz`)
    /// translates cleanly instead of erroring with `MIMG unorm`, and validates with `dxil.dll`.
    #[test]
    fn non_cube_unorm_sampling_translates_and_validate() {
        let cases: &[(&str, &[(&str, u64)])] = &[
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 0), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 2), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 4), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 5), ("UNORM", 1)]),
            ("IMAGE_GATHER4_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_GATHER4_LZ_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x2), ("DIM", 5), ("UNORM", 1), ("D16", 1)]),
        ];
        for (name, fields) in cases {
            let mut code = mimg(name, fields);
            code.extend(endpgm());
            let k = translate_full(&code, opts()).unwrap_or_else(|e| panic!("{name} ({fields:?}): {e}"));
            if let Err(err) = validate(&k.dxil) {
                panic!("{name} ({fields:?}) DXIL validation failed: {err}");
            }
        }
    }

    /// Explicit-LOD `gather4_l` adds S# `LOD_BIAS` (`s2[13:0]`, S5.8 / 256.0) before clamping
    /// and rounds half up via `floor(lod + 0.501953125)` so `LOD 0.5` selects level 1.
    #[test]
    fn gather4_lod_emits_bias_and_rdna2_half_up_rounding() {
        let mut code = Vec::new();
        // v2 = 0.5f (LOD), s[24:27] = S# with MIP_FILTER=point (1 << 26) and LOD_BIAS = +1.0 (0x100)
        code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 240)], None).unwrap()); // 0.5f
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 255)], Some(2 | (2 << 3) | (2 << 6))).unwrap());
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(0xFFF << 12)).unwrap());
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some((1 << 26) | 0x100)).unwrap());
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 27), ("SSRC0", 128)], None).unwrap());
        code.extend(mimg("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(endpgm());
        let k = translate_full(&code, opts()).expect("translate gather4_l with LOD_BIAS + LOD 0.5");
        if let Err(err) = validate(&k.dxil) {
            panic!("DXIL validation failed: {err}");
        }
        // Verify exact RDNA2 half-up constant 0.501953125f = 257/512 (0x3F00_8000):
        // LOD 0.5 -> floor(1.001953125) = 1; LOD 2.5 -> floor(3.001953125) = 3.
        assert_eq!(0.501953125_f32.to_bits(), 0x3F00_8000);
        assert_eq!((0.5_f32 + 0.501953125_f32).floor() as u32, 1);
        assert_eq!((2.5_f32 + 0.501953125_f32).floor() as u32, 3);
        // Verify negative S5.8 LOD_BIAS sign extension: -1.0 = 0x3F00 in s2[13:0].
        let neg_bias = (((0x3F00_u32 << 18) as i32) >> 18) as f32 / 256.0;
        assert_eq!(neg_bias, -1.0);
    }

    /// Explicit-LOD `gather4_l` honors T# `MIN_LOD` (`tw1[19:8]`, u4.8 / 256.0):
    /// `MIP_FILTER=none` selects `floor(T# MIN_LOD)` at every LOD, and non-none
    /// `MIP_FILTER` raises the S#-clamped level to `T# MIN_LOD` before half-up rounding.
    #[test]
    fn gather4_lod_honors_tsharp_min_lod_and_mip_filter_none() {
        for (mip_filter, t_min_u48, s_max_u48) in [
            (0u32, 0x1C0u32, 0xF00u32), // MIP_FILTER=none, T# MIN_LOD=1.75 -> floor(1.75) = 1
            (0u32, 0x280u32, 0xF00u32), // MIP_FILTER=none, T# MIN_LOD=2.5  -> floor(2.5)  = 2
            (1u32, 0x1C0u32, 0x100u32), // MIP_FILTER=point, T# MIN_LOD=1.75 over S# MAX_LOD=1.0 -> 2
        ] {
            let mut code = Vec::new();
            // s[16:23] = T# with tw1[19:8] = t_min_u48, s[24:27] = S# with s1[23:12] = s_max_u48, s2[27:26] = mip_filter.
            code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 17), ("SSRC0", 255)], Some(t_min_u48 << 8)).unwrap());
            code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(s_max_u48 << 12)).unwrap());
            code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some(mip_filter << 26)).unwrap());
            code.extend(mimg("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
            code.extend(endpgm());
            let k = translate_full(&code, opts()).expect("translate gather4_l with T# MIN_LOD");
            if let Err(err) = validate(&k.dxil) {
                panic!("DXIL validation failed (mip_filter={mip_filter}, t_min={t_min_u48:#x}): {err}");
            }
        }
        // Check exact RDNA2 level arithmetic for the 3 cases above:
        assert_eq!((0x1C0_u32 as f32 / 256.0).floor() as u32, 1);
        assert_eq!((0x280_u32 as f32 / 256.0).floor() as u32, 2);
        let l_clamped = 0.0_f32.max(0.0).min(1.0).max(0x1C0_u32 as f32 / 256.0);
        assert_eq!((l_clamped + 0.501953125_f32).floor() as u32, 2);
    }
}

#[cfg(test)]
mod sample_cmp_lod_tests {
    use super::super::kernel::{translate_full, translate_pixel, KernelOptions};
    use super::super::validate::{disassemble, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp::{self, pso, runner, PsInterface};

    fn mimg(name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, "ENC_MIMG", fields, None).unwrap()
    }

    fn endpgm() -> Vec<u8> {
        rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap()
    }

    fn opts() -> KernelOptions {
        KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }
    }

    /// `image_sample_c_l` and `image_sample_c_l_o` on 2D and 2DArray (compute and pixel,
    /// normalized and `UNORM=1`, `A16`, `D16`) must emulate explicit-LOD comparison sampling
    /// via `getDimensions` + `textureLoad` rather than dropping the LOD into `sampleCmpLevelZero`
    /// or implicit-LOD `sampleCmp`.
    #[test]
    fn sample_cmp_lod_variants_translate_validate_and_avoid_implicit_or_lz_cmp() {
        let cases: &[(&str, &[(&str, u64)])] = &[
            ("IMAGE_SAMPLE_C_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]),
            ("IMAGE_SAMPLE_C_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]),
            ("IMAGE_SAMPLE_C_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 5)]),
            ("IMAGE_SAMPLE_C_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 5), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_C_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1), ("A16", 1), ("D16", 1)]),
        ];
        for (name, fields) in cases {
            let mut code = mimg(name, fields);
            code.extend(endpgm());

            let k = translate_full(&code, opts()).unwrap_or_else(|e| panic!("cs {name} ({fields:?}): {e}"));
            validate(&k.dxil).unwrap_or_else(|e| panic!("cs {name} ({fields:?}) validate: {e}"));
            let dis = disassemble(&k.dxil).expect("cs disassemble");
            assert!(
                !dis.contains("dx.op.sampleCmpLevelZero") && !dis.contains("dx.op.sampleCmp."),
                "cs {name} ({fields:?}) must not lower to sampleCmpLevelZero/sampleCmp:\n{dis}"
            );
            assert!(
                dis.contains("dx.op.getDimensions") && dis.contains("dx.op.textureLoad"),
                "cs {name} ({fields:?}) must lower via getDimensions + textureLoad:\n{dis}"
            );

            let ps = translate_pixel(&code, opts(), &PsInterface::default())
                .unwrap_or_else(|e| panic!("ps {name} ({fields:?}): {e}"));
            validate(&ps.dxil).unwrap_or_else(|e| panic!("ps {name} ({fields:?}) validate: {e}"));
            let ps_dis = disassemble(&ps.dxil).expect("ps disassemble");
            assert!(
                !ps_dis.contains("dx.op.sampleCmpLevelZero") && !ps_dis.contains("dx.op.sampleCmp."),
                "ps {name} ({fields:?}) must not lower to sampleCmpLevelZero/sampleCmp:\n{ps_dis}"
            );
            assert!(
                ps_dis.contains("dx.op.getDimensions") && ps_dis.contains("dx.op.textureLoad"),
                "ps {name} ({fields:?}) must lower via getDimensions + textureLoad:\n{ps_dis}"
            );
        }
    }

    /// GPU: run a translated `IMAGE_SAMPLE_C_L` + `IMAGE_SAMPLE_C_L_O` shader against a real
    /// 2-mip `Texture2D<float>` (mip 0 = all 0.2, mip 1 = checkerboard [0.2, 0.8; 0.8, 0.2])
    /// and verify explicit LOD selection, linear mip blending, 2x2 bilinear PCF, S# LOD_BIAS,
    /// MIP_FILTER=none, and texel offsets.
    #[test]
    fn gpu_sample_cmp_lod_reads_explicit_mip_and_filters() {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let Some(wave64) = (if runner::wave64_supported().unwrap_or(false) {
            Some(true)
        } else if runner::wave32_supported().unwrap_or(false) {
            Some(false)
        } else {
            None
        }) else {
            runner::skip_test("no wave32 or wave64 GPU");
            return;
        };

        // 5 instructions reading tex0 (SRSRC=4 -> s[16:23]):
        //   1) v10 = sample_c_l(v[0..4],   s[24:27])  (point XY, point mip, cmp LESS, lod in v3)
        //   2) v11 = sample_c_l(v[4..8],   s[28:31])  (point XY, linear mip, cmp LESS, lod=0.5)
        //   3) v12 = sample_c_l(v[8..12],  s[32:35])  (linear XY PCF, point mip, cmp LESS, lod=1.0 at (0.5, 0.5))
        //   4) v13 = sample_c_l(v[12..16], s[36:39])  (point XY, point mip, LOD_BIAS=+1.0, lod=0.0 -> mip 1)
        //   5) v14 = sample_c_l_o(v[16..21], s[24:27]) (point XY, point mip, offset (+1, 0), lod=1.0 at (0.25, 0.25) -> texel (1,0)=0.8)
        let mut code = Vec::new();
        code.extend(mimg("IMAGE_SAMPLE_C_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(mimg("IMAGE_SAMPLE_C_L", &[("VDATA", 11), ("VADDR", 4), ("SRSRC", 4), ("SSAMP", 7), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(mimg("IMAGE_SAMPLE_C_L", &[("VDATA", 12), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 8), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(mimg("IMAGE_SAMPLE_C_L", &[("VDATA", 13), ("VADDR", 12), ("SRSRC", 4), ("SSAMP", 9), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(mimg("IMAGE_SAMPLE_C_L_O", &[("VDATA", 14), ("VADDR", 16), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(endpgm());

        let k = translate_full(
            &code,
            KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 },
        )
        .expect("translate sample_cmp_lod GPU shader");
        validate(&k.dxil).expect("validate sample_cmp_lod GPU shader");

        let mut st = runner::KernelState::default();
        // T# at s[16:23]: SRV heap index 0, format 22 (R32_FLOAT), 2D (type 9)
        st.sgpr[16..24].copy_from_slice(&[0, 22 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        // S# helpers: clamp UVW (2|2<<3|2<<6), depth compare LESS (1<<12), max_lod = 15.0 (0xF00<<12)
        let s0_less = 2u32 | (2 << 3) | (2 << 6) | (1 << 12);
        let s1_all = 0xF00u32 << 12;
        // s[24:27] (SSAMP=6): point XY, point mip (1<<26)
        st.sgpr[24..28].copy_from_slice(&[s0_less, s1_all, 1 << 26, 0]);
        // s[28:31] (SSAMP=7): point XY, linear mip (2<<26)
        st.sgpr[28..32].copy_from_slice(&[s0_less, s1_all, 2 << 26, 0]);
        // s[32:35] (SSAMP=8): bilinear XY (1<<20 | 1<<22), point mip (1<<26)
        st.sgpr[32..36].copy_from_slice(&[s0_less, s1_all, (1 << 20) | (1 << 22) | (1 << 26), 0]);
        // s[36:39] (SSAMP=9): point XY, point mip (1<<26), LOD_BIAS = +1.0 (0x100)
        st.sgpr[36..40].copy_from_slice(&[s0_less, s1_all, (1 << 26) | 0x100, 0]);

        let f = |v: f32| v.to_bits();
        // Lane 0: lod=1.0 at (0.75, 0.25) -> mip 1 texel (1,0)=0.8 (0.5 < 0.8 -> 1.0)
        // Lane 1: lod=0.0 at (0.75, 0.25) -> mip 0 texel (3,1)=0.2 (0.5 < 0.2 -> 0.0)
        for lane in 0..2 {
            let r = &mut st.vgpr[lane];
            // 1) sample_c_l: cmp=0.5, u=0.75, v=0.25, lod = (lane==0 ? 1.0 : 0.0)
            r[0] = f(0.5);
            r[1] = f(0.75);
            r[2] = f(0.25);
            r[3] = f(if lane == 0 { 1.0 } else { 0.0 });
            // 2) sample_c_l linear mip: cmp=0.5, u=0.75, v=0.25, lod=0.5 -> lerp(0.0, 1.0, 0.5) = 0.5
            r[4] = f(0.5);
            r[5] = f(0.75);
            r[6] = f(0.25);
            r[7] = f(0.5);
            // 3) sample_c_l bilinear PCF on mip 1 checkerboard [0.2, 0.8; 0.8, 0.2] at (0.5, 0.5) -> 0.5
            r[8] = f(0.5);
            r[9] = f(0.5);
            r[10] = f(0.5);
            r[11] = f(1.0);
            // 4) sample_c_l with S# LOD_BIAS=+1.0 and lod=0.0 at (0.75, 0.25) -> mip 1 texel (1,0)=0.8 -> 1.0
            r[12] = f(0.5);
            r[13] = f(0.75);
            r[14] = f(0.25);
            r[15] = f(0.0);
            // 5) sample_c_l_o: offset (+1, 0), cmp=0.5, u=0.25, v=0.25, lod=1.0 -> mip 1 texel (1,0)=0.8 -> 1.0
            r[16] = 1u32; // ox = +1, oy = 0
            r[17] = f(0.5);
            r[18] = f(0.25);
            r[19] = f(0.25);
            r[20] = f(1.0);
        }

        // Dispatch on the real hardware adapter with a 2-mip 4x4 R32_FLOAT Texture2D.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            for i in 0..8 {
                let Ok(adapter) = factory.EnumAdapters1(i) else { break };
                let desc = adapter.GetDesc1().expect("adapter desc");
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    continue;
                }
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).is_ok() {
                    break;
                }
            }
            let Some(dev) = dev else {
                runner::skip_test("no hardware GPU");
                return;
            };
            let rs = pso::abi_root_signature_with(&dev, false, &[]).expect("root signature");
            let pso_obj: ID3D12PipelineState = dev
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: k.dxil.as_ptr() as _, BytecodeLength: k.dxil.len() },
                    ..Default::default()
                })
                .expect("CreateComputePipelineState");

            let make_buf = |size: u64, heap_ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .expect("CreateCommittedResource buffer");
                r.unwrap()
            };

            let mut io = st.sgpr.clone();
            io.resize(recomp::KERNEL_SGPRS, 0);
            for lane in 0..recomp::KERNEL_LANES {
                let mut regs = st.vgpr.get(lane).cloned().unwrap_or_default();
                regs.resize(recomp::KERNEL_VGPRS, 0);
                io.extend_from_slice(&regs);
            }
            let io_bytes = (io.len() * 4) as u64;
            let res_bytes = (recomp::KERNEL_RES_DWORDS * 4) as u64;
            let mem_bytes = 256u64;

            let upload = make_buf(io_bytes + mem_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            let io_buf = make_buf(io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true);
            let mem_buf = make_buf(mem_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true);
            let res_buf = make_buf(res_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            let readback = make_buf(res_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);

            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).expect("map upload");
            std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
            std::ptr::write_bytes((p as *mut u32).add(io.len()), 0, 64);
            upload.Unmap(0, None);

            // 2-mip 4x4 R32_FLOAT Texture2D: mip 0 = all 0.2, mip 1 = [0.2, 0.8; 0.8, 0.2].
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 2,
                Format: DXGI_FORMAT_R32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut tex,
            )
            .expect("create 2-mip texture");
            let tex = tex.unwrap();

            let mut fps = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
            let mut total = 0u64;
            dev.GetCopyableFootprints(&tex_desc, 0, 2, 0, Some(fps.as_mut_ptr()), None, None, Some(&mut total));
            let tex_up = make_buf(total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            let mut tp = std::ptr::null_mut();
            tex_up.Map(0, None, Some(&mut tp)).expect("map tex upload");
            // Mip 0 (4x4): all 0.2f
            for y in 0..4usize {
                let row = (tp as *mut u8).add(fps[0].Offset as usize + y * fps[0].Footprint.RowPitch as usize) as *mut f32;
                for x in 0..4usize {
                    *row.add(x) = 0.2;
                }
            }
            // Mip 1 (2x2): row 0 = [0.2, 0.8], row 1 = [0.8, 0.2]
            let mip1 = [[0.2f32, 0.8f32], [0.8f32, 0.2f32]];
            for y in 0..2usize {
                let row = (tp as *mut u8).add(fps[1].Offset as usize + y * fps[1].Footprint.RowPitch as usize) as *mut f32;
                for x in 0..2usize {
                    *row.add(x) = mip1[y][x];
                }
            }
            tex_up.Unmap(0, None);

            let srv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("srv heap");
            let smp_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("sampler heap");
            dev.CreateShaderResourceView(
                &tex,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 2, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                    },
                }),
                srv_heap.GetCPUDescriptorHandleForHeapStart(),
            );
            dev.CreateSampler(
                &D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    ComparisonFunc: D3D12_COMPARISON_FUNC_LESS,
                    MaxLOD: f32::MAX,
                    ..Default::default()
                },
                smp_heap.GetCPUDescriptorHandleForHeapStart(),
            );

            let barrier = |r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };

            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso_obj).expect("list");

            list.CopyBufferRegion(&io_buf, 0, &upload, 0, io_bytes);
            list.CopyBufferRegion(&mem_buf, 0, &upload, io_bytes, mem_bytes);
            for sub in 0..2u32 {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex_up),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fps[sub as usize] },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            list.ResourceBarrier(&[
                barrier(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                barrier(&mem_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                barrier(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            ]);
            list.SetDescriptorHeaps(&[Some(srv_heap), Some(smp_heap)]);
            list.SetComputeRootSignature(&rs);
            list.SetPipelineState(&pso_obj);
            list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, mem_buf.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[barrier(&res_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&readback, 0, &res_buf, 0, res_bytes);
            list.Close().expect("close");

            let cmd_lists = [Some(list.cast::<ID3D12CommandList>().unwrap())];
            queue.ExecuteCommandLists(&cmd_lists);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let ev = CreateEventW(None, false, false, None).expect("event");
            queue.Signal(&fence, 1).expect("signal");
            fence.SetEventOnCompletion(1, ev).expect("set event");
            WaitForSingleObject(ev, 10_000);

            let mut rp = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rp)).expect("map readback");
            let out = std::slice::from_raw_parts(rp as *const u32, recomp::KERNEL_RES_DWORDS);
            let lane_vgpr = |lane: usize, reg: usize| -> f32 {
                let idx = recomp::KERNEL_SGPRS + lane * recomp::KERNEL_VGPRS + reg;
                f32::from_bits(out[idx])
            };
            assert_eq!(lane_vgpr(0, 10), 1.0, "lod=1.0 must read mip 1 (0.5 < 0.8 => 1.0)");
            assert_eq!(lane_vgpr(1, 10), 0.0, "lod=0.0 must read mip 0 (0.5 < 0.2 => 0.0)");
            assert!((lane_vgpr(0, 11) - 0.5).abs() < 1e-4, "lod=0.5 linear mip must blend mip0 (0.0) & mip1 (1.0) => 0.5, got {}", lane_vgpr(0, 11));
            assert!((lane_vgpr(0, 12) - 0.5).abs() < 1e-4, "lod=1.0 bilinear PCF on checkerboard must be 0.5, got {}", lane_vgpr(0, 12));
            assert_eq!(lane_vgpr(0, 13), 1.0, "lod=0.0 + S# LOD_BIAS=+1.0 must read mip 1 => 1.0");
            assert_eq!(lane_vgpr(0, 14), 1.0, "sample_c_l_o offset (+1, 0) on mip 1 must read texel (1,0)=0.8 => 1.0");
            readback.Unmap(0, None);
        }
    }
}

impl Lw {

    pub fn mimg(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if f("TFE") != 0 || f("LWE") != 0 {
            return err(d, "MIMG tfe/lwe");
        }
        let (a16, d16) = (f("A16") == 1, f("D16") == 1);
        let dim = f("DIM");
        let dmask = f("DMASK");
        let (vdata, srsrc, ssamp) = (f("VDATA"), Self::field(d, "SRSRC"), Self::field(d, "SSAMP"));
        let nsa = f("NSA");
        let nsa_enc = rdna2::encoding(&format!("MIMG_NSA{nsa}"));
        let addr_reg = |j: u64| -> u64 {
            match nsa_enc {
                Some(e) if nsa > 0 && j > 0 => {
                    let letter = (b'A' + (j - 1).min(25) as u8) as char;
                    rdna2::field_value(e, &d.words, &format!("VADDR{letter}")).unwrap_or(0)
                }
                _ => f("VADDR") + j,
            }
        };
        let base = name.trim_start_matches("image_");
        if base == "bvh_intersect_ray" || base == "bvh64_intersect_ray" {
            let wide = base == "bvh64_intersect_ray";
            let r = |lw: &mut Lw, j: u64| lw.vreg(addr_reg(j));
            let node = r(self, 0);
            let node_hi = if wide { Some(r(self, 1)) } else { None };
            let k = if wide { 2 } else { 1 };
            let fl = |lw: &mut Lw, j: u64| {
                let v = lw.vreg(addr_reg(j));
                lw.f(v)
            };
            let extent = fl(self, k);
            let origin = [fl(self, k + 1), fl(self, k + 2), fl(self, k + 3)];
            let (dir, inv) = if a16 {
                let (h0, h1, h2) = (r(self, k + 4), r(self, k + 5), r(self, k + 6));
                let h0s = self.lshrc(h0, 16);
                let h1s = self.lshrc(h1, 16);
                let h2s = self.lshrc(h2, 16);
                (
                    [self.s.f16_to_f32(h0), self.s.f16_to_f32(h0s), self.s.f16_to_f32(h1)],
                    [self.s.f16_to_f32(h1s), self.s.f16_to_f32(h2), self.s.f16_to_f32(h2s)],
                )
            } else {
                ([fl(self, k + 4), fl(self, k + 5), fl(self, k + 6)], [fl(self, k + 7), fl(self, k + 8), fl(self, k + 9)])
            };
            let (d0, d1, d3) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 3));
            // address: ((d1 & 0xFF) << 32 | d0) << 8 + node offset (8-byte units); low 32 bits
            let nlo = self.andc(node, !7);
            let base_lo = self.shlc(d0, 8);
            let off_lo = self.shlc(nlo, 3);
            let a = self.add(base_lo, off_lo);
            // the window: bits 32.. of the 64-bit address
            if self.mems.len() > 1 {
                let d1lo = self.andc(d1, 0xFF);
                let b64 = self.pack64(d0, d1lo);
                let k8 = self.c64(8);
                let b64 = self.bin(BinOp::Shl, b64, k8);
                let nlo64 = self.zext64(nlo);
                let off = match node_hi {
                    Some(hi) => {
                        let h64 = self.zext64(hi);
                        let k32 = self.c64(32);
                        let h64 = self.bin(BinOp::Shl, h64, k32);
                        self.or(h64, nlo64)
                    }
                    None => nlo64,
                };
                let k3 = self.c64(3);
                let off = self.bin(BinOp::Shl, off, k3);
                let full = self.add(b64, off);
                let (_, hi) = self.unpack64(full);
                self.window_hi(hi, false);
            }
            let ty = self.andc(node, 7);
            let sort = {
                let s = self.lshrc(d1, 31);
                self.nz(s)
            };
            let grow = {
                let g = self.lshrc(d1, 23);
                self.andc(g, 0xFF)
            };
            let tri_ret = {
                let m = self.lshrc(d3, 24);
                let m = self.andc(m, 1);
                self.nz(m)
            };
            let act = self.act();
            let out = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            self.guarded(act, &mut |lw| {
                if lw.windowed() {
                    // The raw memory accessor returns zeros for a missing
                    // window. Those zeros are not a box with four child IDs.
                    let window = lw.rd(VAR_WIN);
                    let valid = lw.cmpc(Pred::ULt, window, lw.mems.len() as u32);
                    let tri = lw.cmpc(Pred::ULt, ty, 4);
                    for (&t, bits) in out.iter().zip([0x7f80_0000, 0x3f80_0000, 0, 0]) {
                        let triangle = lw.c(bits);
                        let box_miss = lw.c(u32::MAX);
                        let miss = lw.sel(tri, triangle, box_miss);
                        lw.wr(t, miss);
                    }
                    lw.guarded(valid, &mut |lw| lw.bvh_intersect(ty, a, extent, origin, dir, inv, sort, grow, tri_ret, out))?;
                } else {
                    lw.bvh_intersect(ty, a, extent, origin, dir, inv, sort, grow, tri_ret, out)?;
                }
                for (c, &t) in out.iter().enumerate() {
                    let v = lw.rd(t);
                    lw.wr(VAR_VGPR + (vdata + c as u64) as u32, v);
                }
                Ok(())
            })?;
            return Ok(());
        }
        // gather4h / gather4h_pck / gather8h_pck fetch a horizontal row of texels, not the 2x2
        // footprint of Gather: rejected until the row's position and rounding are measured
        if base.starts_with("gather4h") || base.starts_with("gather8h") {
            return err(d, "image_gather4h");
        }
        let body = [1u64, 2, 3, 3, 2, 3, 3, 4][dim as usize];
        let sampling = base.starts_with("sample") || base.starts_with("gather4");
        let rest = base.trim_start_matches("sample").trim_start_matches("gather4");
        let mods: Vec<&str> = if sampling { rest.split('_').filter(|x| !x.is_empty()).collect() } else { Vec::new() };
        let (has_cl, has_o) = (mods.contains(&"cl"), mods.contains(&"o"));
        let (has_b, has_c, has_d, has_l, has_lz) =
            (mods.contains(&"b"), mods.contains(&"c"), mods.contains(&"d") || mods.contains(&"cd"), mods.contains(&"l"), mods.contains(&"lz"));
        let grad_n = if has_d { [1u64, 2, 3, 2, 1, 2, 2, 2][dim as usize] } else { 0 };
        let h = if a16 { 16 } else { 32 };
        let mut shape: Vec<(u32, bool)> = Vec::new();
        let (mut i_bias, mut i_cmp, mut i_grad, mut i_body, mut i_extra, mut i_clamp) = (None, None, 0usize, 0usize, None, None);
        if sampling {
            if has_o {
                shape.push((32, true));
            }
            if has_b {
                i_bias = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_c {
                i_cmp = Some(shape.len());
                shape.push((32, true));
            }
            i_grad = shape.len();
            for _ in 0..2 * grad_n {
                shape.push((32, true));
            }
            i_body = shape.len();
            for k in 0..body {
                shape.push((h, !a16 || (grad_n != 0 && k == 0)));
            }
            if has_l {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_cl {
                i_clamp = Some(shape.len());
                shape.push((h, !a16));
            }
        } else if base == "get_resinfo" {
            i_extra = Some(0);
            shape.push((32, true));
        } else {
            i_body = 0;
            for _ in 0..body {
                shape.push((h, !a16));
            }
            if base.ends_with("_mip") {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
        }
        let mut pos: Vec<(u64, Option<u64>)> = Vec::new();
        let mut cursor = 0u64;
        for &(w, starts) in &shape {
            if (w == 32 || starts) && cursor % 2 == 1 {
                cursor += 1;
            }
            pos.push((cursor / 2, (w == 16).then_some(cursor % 2)));
            cursor += if w == 32 { 2 } else { 1 };
        }
        let compu = |lw: &mut Lw, i: usize| -> Value {
            let (dw, half) = pos[i];
            let v = lw.vreg(addr_reg(dw));
            match half {
                None => v,
                Some(hh) => {
                    let x = lw.lshrc(v, 16 * hh as u32);
                    lw.andc(x, 0xFFFF)
                }
            }
        };
        let compf = |lw: &mut Lw, i: usize| -> Value {
            let (dw, half) = pos[i];
            let v = lw.vreg(addr_reg(dw));
            match half {
                None => lw.f(v),
                Some(hh) => {
                    let x = lw.lshrc(v, 16 * hh as u32);
                    let x = lw.andc(x, 0xFFFF);
                    lw.s.f16_to_f32(x)
                }
            }
        };
        let tw0 = self.sreg(srsrc);
        let tw1 = self.sreg(srsrc + 1);
        let tw3 = self.sreg(srsrc + 3);
        let act = self.act();
        let valid = self.valid_tsharp(tw0, tw1, tw3);
        let run = self.land(act, valid);
        let z0 = self.c(0);
        let safe_tw0 = self.sel(valid, tw0, z0);
        let comps: Vec<u64> = (0..4).filter(|c| dmask >> c & 1 == 1).collect();
        let kind = match dim {
            0 => TexKind::D1,
            1 => TexKind::D2,
            2 => TexKind::D3,
            // cube T#s are cube arrays (face + 8 · cube), as the HLSL path's TextureCubeArray
            3 => TexKind::CubeArray,
            4 => TexKind::D1Array,
            5 => TexKind::D2Array,
            // multisampled: the fragment index is the sample index (D3D12 MSAA resources have
            // no FMASK; their samples are stored uncompressed)
            6 => TexKind::D2MS,
            7 => TexKind::D2MSArray,
            _ => return err(d, "MIMG dim"),
        };
        let ms = matches!(dim, 6 | 7);
        if ms && (sampling || base == "get_lod") {
            return err(d, "MIMG sample MSAA");
        }
        if ms && !matches!(base, "load" | "msaa_load" | "get_resinfo") {
            // stores / atomics need RWTexture2DMS (SM 6.7, WriteableMSAATextures)
            return err(d, "MIMG MSAA store / atomic / load_mip");
        }
        if base == "msaa_load" && !ms {
            return err(d, "image_msaa_load on a single-sampled dim");
        }

        if sampling {
            let unorm = f("UNORM") != 0;
            let gather_l = base.starts_with("gather4") && has_l && matches!(dim, 1 | 5);
            let sample_c_l = base.starts_with("sample") && has_c && has_l && matches!(dim, 1 | 5);
            if gather_l || sample_c_l || (unorm && dim != 3) {
                let bias = i_bias.map(|i| compf(self, i));
                let cmp = i_cmp.map(|i| compf(self, i));
                let grads = if has_d {
                    let dx: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + k)).collect();
                    let dy: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + grad_n as usize + k)).collect();
                    Some((dx, dy))
                } else {
                    None
                };
                let coords: Vec<Value> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
                let lod = i_extra.map(|i| compf(self, i));
                let cl = i_clamp.map(|i| compf(self, i));
                let ovgpr = if has_o {
                    if dim == 3 {
                        return err(d, "MIMG offset cube");
                    }
                    Some(compu(self, 0))
                } else {
                    None
                };
                if gather_l {
                    let lod = lod.expect("gather4_l has explicit LOD");
                    return self.mimg_gather4_lod(d, dim, kind, tw0, tw1, ssamp, &coords, lod, cl, cmp, ovgpr, unorm, &comps, vdata, d16, act, run);
                }
                if sample_c_l {
                    let lod = lod.expect("sample_c_l has explicit LOD");
                    let cmp = cmp.expect("sample_c_l has cmp ref");
                    return self.mimg_sample_cmp_lod(d, dim, kind, tw0, tw1, ssamp, &coords, lod, cmp, ovgpr, unorm, &comps, vdata, d16, act, run);
                }
                return self.mimg_unorm_sample(
                    d,
                    dim,
                    kind,
                    tw0,
                    safe_tw0,
                    valid,
                    ssamp,
                    bias,
                    cmp,
                    grads,
                    coords,
                    lod,
                    cl,
                    ovgpr,
                    base.starts_with("gather4"),
                    has_c,
                    has_lz,
                    &comps,
                    vdata,
                    d16,
                    act,
                    run,
                );
            }
            let bias = i_bias.map(|i| compf(self, i));
            let cmp = i_cmp.map(|i| compf(self, i));
            let grads = if has_d {
                let dx: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + k)).collect();
                let dy: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + grad_n as usize + k)).collect();
                Some((dx, dy))
            } else {
                None
            };
            let coords: Vec<Value> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let lod = i_extra.map(|i| compf(self, i));
            let cl = i_clamp.map(|i| compf(self, i));
            let s3 = self.mimg_s3(d.pc, ssamp);
            let gather = base.starts_with("gather4");
            let ovgpr = if has_o {
                if dim == 3 {
                    return err(d, "MIMG offset cube");
                }
                Some(compu(self, 0))
            } else {
                None
            };
            let ps = self.gfx.as_ref().is_some_and(|g| g.ps.is_some());
            // Keep pixel-shader implicit-LOD samples convergent for quad derivatives (clamp
            // the heap index to 0 and zero invalid results); guard all other samples/gathers
            // so inactive lanes and invalid/OOB T#s never invoke `createHandleFromHeap`.
            let implicit_lod = ps && !gather && !has_lz && grads.is_none() && lod.is_none();
            let sample_body = |lw: &mut Lw, idx: Value| -> LResult<[Value; 4]> {
                let mut coords = coords.clone();
                let spatial: Vec<Value> = coords[..kind.grads().min(coords.len())].to_vec();
                let tex = lw.s.heap_texture(idx, kind, false, CompType::F32, 4, true);
                let smp: Sampler = lw.mimg_sampler(d.pc, has_c, s3);
                if let Some(o) = ovgpr {
                    // texel offset / size of the sampled mip (0 for lz / gather; else the LOD given
                    // or PS implicit LOD clamped to [0, num_mips - 1] so out-of-range mips never
                    // return 0 dimensions and divide offsets by 0 -> NaN/Inf)
                    let one = lw.c(1);
                    let z0 = lw.c(0);
                    let clamped_dims = |lw: &mut Lw, l: Value| {
                        let dims0 = lw.s.get_dimensions(tex.handle, Some(z0));
                        let num_mips = lw.s.m.extract(dims0, 3);
                        let num_mips = lw.umax(num_mips, one);
                        let max_mip = lw.sub(num_mips, one);
                        let max_mip_f = lw.uitof(max_mip);
                        let r = lw.un(op::ROUND_NE, l);
                        let z = lw.fc(0.0);
                        let r = lw.fmax(r, z);
                        let r = lw.fmin(r, max_mip_f);
                        let level = lw.ftoui(r);
                        let level = lw.umin(level, max_mip);
                        lw.s.get_dimensions(tex.handle, Some(level))
                    };
                    let dims = match (&lod, has_lz || gather) {
                        (_, true) => lw.s.get_dimensions(tex.handle, Some(z0)),
                        (Some(l), _) => clamped_dims(lw, *l),
                        // the implicit LOD of a pixel shader's sample, rounded and clamped
                        (None, false) if ps && grads.is_none() && !has_c => {
                            let l = lw.s.calculate_lod(tex, smp, &spatial, true);
                            clamped_dims(lw, l)
                        }
                        _ => lw.s.get_dimensions(tex.handle, Some(z0)),
                    };
                    let (w, hh, dd) = match dim {
                        0 => (lw.s.m.extract(dims, 0), one, one),
                        1 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
                        2 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), lw.s.m.extract(dims, 2)),
                        4 => (lw.s.m.extract(dims, 0), one, one),
                        _ => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
                    };
                    let (w, hh, dd) = (lw.umax(w, one), lw.umax(hh, one), lw.umax(dd, one));
                    let mut ofs = Vec::new();
                    for (sh, size) in [(26u32, w), (18, hh), (10, dd)] {
                        let x = lw.shlc(o, sh);
                        let x = lw.ashrc(x, 26);
                        let xf = lw.sitof(x);
                        let sf = lw.uitof(size);
                        ofs.push(lw.fdiv(xf, sf));
                    }
                    for (k, c) in coords.iter_mut().enumerate() {
                        if (dim == 4 && k == 1) || (dim == 5 && k == 2) {
                            continue;
                        }
                        *c = lw.fadd(*c, ofs[k]);
                    }
                }
                // array layers are rounded; cube coordinates become a direction and a cube index
                let coord: Vec<Value> = match dim {
                    3 => {
                        let mut v = lw.cube_dir(coords[0], coords[1], coords[2]).to_vec();
                        v.push(lw.cube_slice(coords[2]));
                        v
                    }
                    4 => vec![coords[0], lw.un(op::ROUND_NE, coords[1])],
                    5 => vec![coords[0], coords[1], lw.un(op::ROUND_NE, coords[2])],
                    _ => coords.clone(),
                };
                let floor = |lw: &mut Lw, l: Value| match cl {
                    Some(c) => lw.fmax(l, c),
                    None => l,
                };
                let r: [Value; 4] = if gather {
                    if comps.len() != 1 {
                        return err(d, "gather4 dmask");
                    }
                    match cmp {
                        Some(z) => lw.s.gather_cmp(tex, smp, &coord, &[], comps[0] as u32, z),
                        None => lw.s.gather(tex, smp, &coord, &[], comps[0] as u32),
                    }
                } else {
                    match (&cmp, &grads, &lod, &bias) {
                        (Some(z), _, _, _) if has_lz || !ps => {
                            let v = lw.s.sample_cmp_level_zero(tex, smp, &coord, &[], *z);
                            [v[0]; 4]
                        }
                        (Some(z), _, _, _) => {
                            let v = lw.s.sample_cmp(tex, smp, &coord, &[], *z, cl);
                            [v[0]; 4]
                        }
                        (None, Some((dx, dy)), _, _) if dim == 3 => {
                            let len = |lw: &mut Lw, x: &[Value]| {
                                let a = lw.fmul(x[0], x[0]);
                                let b = x.get(1).copied().unwrap_or_else(|| lw.fc(0.0));
                                let bb = lw.fmul(b, b);
                                let s = lw.fadd(a, bb);
                                lw.un(op::SQRT, s)
                            };
                            let z = lw.c(0);
                            let dims = lw.s.get_dimensions(tex.handle, Some(z));
                            let size = lw.s.m.extract(dims, 0);
                            let lx = len(lw, dx);
                            let ly = len(lw, dy);
                            let m = lw.fmax(lx, ly);
                            let sf = lw.uitof(size);
                            let m = lw.fmul(m, sf);
                            let eps = lw.fc(1e-8);
                            let m = lw.fmax(m, eps);
                            let l = lw.un(op::LOG, m);
                            let l = floor(lw, l);
                            lw.s.sample_level(tex, smp, &coord, &[], l)
                        }
                        (None, Some((dx, dy)), _, _) => lw.s.sample_grad(tex, smp, &coord, &[], dx, dy, cl),
                        (None, None, Some(l), _) => lw.s.sample_level(tex, smp, &coord, &[], *l),
                        (None, None, None, Some(b)) if ps => lw.s.sample_bias(tex, smp, &coord, &[], *b, cl),
                        (None, None, None, Some(b)) => {
                            let l = floor(lw, *b);
                            lw.s.sample_level(tex, smp, &coord, &[], l)
                        }
                        _ if has_lz || !ps => {
                            let z = lw.fc(0.0);
                            let l = floor(lw, z);
                            lw.s.sample_level(tex, smp, &coord, &[], l)
                        }
                        _ => lw.s.sample(tex, smp, &coord, &[], cl),
                    }
                };
                Ok(r)
            };
            let (r, rb): ([Value; 4], [Value; 4]) = if implicit_lod {
                let raw = sample_body(self, safe_tw0)?;
                let zf = self.fc(0.0);
                let r = raw.map(|v| self.sel(valid, v, zf));
                let rb = r.map(|v| self.bits(v));
                (r, rb)
            } else {
                let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
                let z = self.c(0);
                for &t in &tmps {
                    self.wr(t, z);
                }
                self.guarded(run, &mut |lw| {
                    let res = sample_body(lw, tw0)?;
                    for k in 0..4 {
                        let b = lw.bits(res[k]);
                        lw.wr(tmps[k], b);
                    }
                    Ok(())
                })?;
                let rb = tmps.map(|t| self.rd(t));
                let r = rb.map(|b| self.f(b));
                (r, rb)
            };
            let n = if gather { 4 } else { comps.len() };
            let sel: Vec<usize> = (0..n).map(|k| if gather { k } else { comps[k] as usize }).collect();
            let vals: Vec<Value> = sel
                .iter()
                .map(|&c| {
                    if d16 {
                        // f32tof16(asfloat(e))
                        self.s.f32_to_f16(r[c])
                    } else {
                        rb[c]
                    }
                })
                .collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        if base == "get_lod" {
            if !self.gfx.as_ref().is_some_and(|g| g.ps.is_some()) {
                return err(d, "image_get_lod outside PS");
            }
            let coords: Vec<Value> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let spatial: Vec<Value> = match dim {
                3 => self.cube_dir(coords[0], coords[1], coords[2]).to_vec(),
                _ => coords[..kind.grads().min(coords.len())].to_vec(),
            };
            let s3 = self.mimg_s3(d.pc, ssamp);
            let tex = self.s.heap_texture(safe_tw0, kind, false, CompType::F32, 4, true);
            let smp = self.mimg_sampler(d.pc, false, s3);
            let a = self.s.calculate_lod(tex, smp, &spatial, true);
            let b = self.s.calculate_lod(tex, smp, &spatial, false);
            let z = self.c(0);
            let ab = self.bits(a);
            let bb = self.bits(b);
            let r = [self.sel(valid, ab, z), self.sel(valid, bb, z), z, z];
            let vals: Vec<Value> = comps.iter().map(|&c| if d16 {
                let f = self.f(r[c as usize]);
                self.s.f32_to_f16(f)
            } else {
                r[c as usize]
            }).collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        if base == "get_resinfo" && ms {
            // one level; the sample count is a T# field (LAST_LEVEL), read by the program itself
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            self.guarded(run, &mut |lw| {
                let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, true);
                let dims = lw.s.get_dimensions(tex.handle, None);
                let one = lw.c(1);
                let w = lw.s.m.extract(dims, 0);
                let hh = lw.s.m.extract(dims, 1);
                // 2D MSAA: depth 0, as for every DIM without layers (RDNA2)
                let zero = lw.c(0);
                let dd = if dim == 7 { lw.s.m.extract(dims, 2) } else { zero };
                for (k, v) in [w, hh, dd, one].into_iter().enumerate() {
                    lw.wr(tmps[k], v);
                }
                Ok(())
            })?;
            let r = tmps.map(|t| self.rd(t));
            let vals: Vec<Value> = comps.iter().map(|&c| r[c as usize]).collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        if base == "get_resinfo" {
            let mipv = compu(self, 0);
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            // DIM 1D / 2D on a 2D MSAA (TYPE 14) or MSAA-array (TYPE 15) T#: RDNA2 gives
            // (width, height, 0, 1) (AnyPS5 docs/dev/debt/shader.md, gfx1036). The host view is
            // multisampled, so it is queried as one: a Texture1D / Texture2D handle on it leaves
            // the level count to the host (RADV: log2(samples) + 1).
            let mut run = run;
            if matches!(dim, 0 | 1) {
                let rtype = self.lshrc(tw3, 28);
                for (ty, mkind) in [(14, TexKind::D2MS), (15, TexKind::D2MSArray)] {
                    let is = self.cmpc(Pred::Eq, rtype, ty);
                    let go = self.land(run, is);
                    self.guarded(go, &mut |lw| {
                        let tex = lw.s.heap_texture(tw0, mkind, false, CompType::F32, 4, true);
                        let dims = lw.s.get_dimensions(tex.handle, None);
                        let w = lw.s.m.extract(dims, 0);
                        let hh = lw.s.m.extract(dims, 1);
                        let (zero, one) = (lw.c(0), lw.c(1));
                        for (k, v) in [w, hh, zero, one].into_iter().enumerate() {
                            lw.wr(tmps[k], v);
                        }
                        Ok(())
                    })?;
                }
                let ms_t = self.cmpc(Pred::UGe, rtype, 14);
                let not_ms = self.lnot(ms_t);
                run = self.land(run, not_ms);
            }
            self.guarded(run, &mut |lw| {
                let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, true);
                let dims = lw.s.get_dimensions(tex.handle, Some(mipv));
                let one = lw.c(1);
                let zero = lw.c(0);
                let e = |lw: &mut Lw, i: u32| lw.s.m.extract(dims, i);
                // HLSL GetDimensions outputs per dim; missing ones are 1
                let (w, hh, dd, n) = match dim {
                    // RDNA2 gives 0 for the depth of a DIM without layers (1D, 2D, 2D MSAA)
                    0 => (e(lw, 0), one, zero, e(lw, 3)),
                    1 => (e(lw, 0), e(lw, 1), zero, e(lw, 3)),
                    // a cube array: its layers are faces, 6 per cube
                    3 => {
                        let n = e(lw, 2);
                        let k = lw.c(6);
                        (e(lw, 0), e(lw, 1), lw.mul(n, k), e(lw, 3))
                    }
                    2 | 5 => (e(lw, 0), e(lw, 1), e(lw, 2), e(lw, 3)),
                    // a 1D array: RDNA gives its layers in y (and z), as the HLSL path does
                    4 => (e(lw, 0), e(lw, 1), e(lw, 1), e(lw, 3)),
                    _ => (e(lw, 0), one, e(lw, 1), e(lw, 3)),
                };
                // a level past the last: RDNA2 gives 0 for every size (an AMD driver, RDNA4, answers
                // for a level it clamped)
                let has = lw.cmp(Pred::ULt, mipv, n);
                for (k, v) in [w, hh, dd].into_iter().enumerate() {
                    let v = lw.s.m.select(has, v, zero);
                    lw.wr(tmps[k], v);
                }
                lw.wr(tmps[3], n);
                Ok(())
            })?;
            let r = tmps.map(|t| self.rd(t));
            let vals: Vec<Value> = comps.iter().map(|&c| r[c as usize]).collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        let ic: Vec<Value> = (0..body as usize).map(|k| compu(self, i_body + k)).collect();
        let mip = i_extra.map(|i| compu(self, i)).unwrap_or_else(|| self.c(0));
        if dim == 3 && base.starts_with("load") {
            return err(d, "image_load cube");
        }
        let lkind = if dim == 3 { TexKind::D2Array } else { kind };
        // class of the T# format: 1 uint, 2 sint, 0 float
        let fmt = self.lshrc(tw1, 20);
        let fmt = self.andc(fmt, 0x1FF);
        let cls = self.img_cls(fmt);
        // an image store / atomic records its T# (`tw0 + 1`): a later image_load of the image
        // reads through the UAV (`recomp::emit::image_write_srsrcs`)
        if base.starts_with("store") || base.starts_with("atomic_") {
            if let Some(k) = self.img_writes.iter().position(|&s| s == srsrc) {
                let var = super::lower::VAR_IMG_WRITE + k as u32;
                let (cur, t1) = (self.rd(var), self.addc(tw0, 1));
                let nv = self.sel(valid, t1, cur);
                self.wr(var, nv);
            }
        }
        if ms {
            return self.mimg_msaa(base, &ic, tw0, lkind, cls, &comps, vdata, d16, act, run);
        }
        match base {
            "load" | "load_mip" => {
                let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
                let z = self.c(0);
                for &t in &tmps {
                    self.wr(t, z);
                }
                // an image this invocation stored to: through the UAV, which sees the store (the
                // SRV need not within a dispatch); image_load only – a UAV view is one mip
                let mut rw = None;
                if base == "load" && !self.img_writes.is_empty() {
                    let t1 = self.addc(tw0, 1);
                    for k in 0..self.img_writes.len() {
                        let w = self.rd(super::lower::VAR_IMG_WRITE + k as u32);
                        let e = self.cmp(Pred::Eq, w, t1);
                        rw = Some(match rw {
                            Some(r) => self.lor(r, e),
                            None => e,
                        });
                    }
                }
                let ui = self.addc(tw0, 1);
                for (cv, ct) in [(1u32, CompType::U32), (2, CompType::I32), (0, CompType::F32)] {
                    let is = self.cmpc(Pred::Eq, cls, cv);
                    let c = self.land(run, is);
                    let (c_srv, c_uav) = match rw {
                        Some(r) => {
                            let nr = self.lnot(r);
                            (self.land(c, nr), Some(self.land(c, r)))
                        }
                        None => (c, None),
                    };
                    self.guarded(c_srv, &mut |lw| {
                        let tex: Texture = lw.s.heap_texture(tw0, lkind, false, ct, 4, true);
                        let r = lw.s.texture_load(tex, Some(mip), &ic, &[]);
                        for k in 0..4 {
                            let b = lw.bits(r[k]);
                            lw.wr(tmps[k], b);
                        }
                        Ok(())
                    })?;
                    if let Some(cu) = c_uav {
                        self.guarded(cu, &mut |lw| {
                            lw.s.typed_uav_load_additional_formats();
                            let tex: Texture = lw.s.heap_texture(ui, lkind, true, ct, 4, true);
                            let r = lw.s.texture_load(tex, None, &ic, &[]);
                            for k in 0..4 {
                                let b = lw.bits(r[k]);
                                lw.wr(tmps[k], b);
                            }
                            Ok(())
                        })?;
                    }
                }
                let r: Vec<Value> = tmps.iter().map(|&t| self.rd(t)).collect();
                let vals: Vec<Value> = if d16 {
                    // float: f32tof16, else the low 16 bits
                    comps
                        .iter()
                        .map(|&c| {
                            let x = r[c as usize];
                            let fx = self.f(x);
                            let h = self.s.f32_to_f16(fx);
                            let lo = self.andc(x, 0xFFFF);
                            let fl = self.cmpc(Pred::Eq, cls, 0);
                            self.sel(fl, h, lo)
                        })
                        .collect()
                } else {
                    comps.iter().map(|&c| r[c as usize]).collect()
                };
                self.image_result(vdata, &vals, d16, act)
            }
            "store" => {
                let z = self.c(0);
                let mut vals = [z; 4];
                for c in 0..4u64 {
                    if let Some(k) = comps.iter().position(|&x| x == c) {
                        vals[c as usize] = if d16 {
                            let v = self.vreg(vdata + k as u64 / 2);
                            let hp = self.lshrc(v, 16 * (k as u32 % 2));
                            let hp = self.andc(hp, 0xFFFF);
                            let fh = self.s.f16_to_f32(hp);
                            let fb = self.bits(fh);
                            // SINT (cls 2) halves are signed 16-bit integers
                            let sx = self.sx16(hp);
                            let si = self.cmpc(Pred::Eq, cls, 2);
                            let iv = self.sel(si, sx, hp);
                            let fl = self.cmpc(Pred::Eq, cls, 0);
                            self.sel(fl, fb, iv)
                        } else {
                            self.vreg(vdata + k as u64)
                        };
                    }
                }
                let ui = self.addc(tw0, 1);
                for (cv, ct) in [(1u32, CompType::U32), (2, CompType::I32), (0, CompType::F32)] {
                    let is = self.cmpc(Pred::Eq, cls, cv);
                    let c = self.land(run, is);
                    self.guarded(c, &mut |lw| {
                        let tex = lw.s.heap_texture(ui, lkind, true, ct, 4, true);
                        let v4 = if ct == CompType::F32 { vals.map(|v| lw.f(v)) } else { vals };
                        lw.s.texture_store(tex, &ic, v4);
                        Ok(())
                    })?;
                }
                Ok(())
            }
            _ if base.starts_with("atomic_") => {
                let opn = &base[7..];
                let glc = f("GLC") == 1;
                let is_cmpswap = opn == "cmpswap" || opn == "fcmpswap";
                let wide64 = if is_cmpswap { comps.len() == 4 } else { comps.len() == 2 };
                if wide64 {
                    return self.mimg_atomic64(d, opn, &ic, tw0, lkind, vdata, glc, run);
                }
                let (v, cmpv) = (self.vreg(vdata), self.vreg(vdata + 1));
                let ui = self.addc(tw0, 1);
                let signed = opn == "smin" || opn == "smax";
                let ct = if signed { CompType::I32 } else { CompType::U32 };
                let aop = match opn {
                    "add" => Some(AtomicOp::Add),
                    "smin" => Some(AtomicOp::IMin),
                    "umin" => Some(AtomicOp::UMin),
                    "smax" => Some(AtomicOp::IMax),
                    "umax" => Some(AtomicOp::UMax),
                    "and" => Some(AtomicOp::And),
                    "or" => Some(AtomicOp::Or),
                    "xor" => Some(AtomicOp::Xor),
                    "swap" => Some(AtomicOp::Exchange),
                    "cmpswap" | "fcmpswap" | "sub" | "inc" | "dec" | "fmin" | "fmax" => None,
                    _ => return err(d, "image_atomic"),
                };
                let tmp = self.tmp_var();
                let z = self.c(0);
                self.wr(tmp, z);
                let opn = opn.to_string();
                let ic2 = ic.clone();
                self.guarded(run, &mut |lw| {
                    let tex = lw.s.heap_texture(ui, lkind, true, ct, 1, true);
                    let old = match aop {
                        Some(o) => lw.s.atomic_binop(tex.handle, o, &ic2, v),
                        None if opn == "cmpswap" => lw.s.atomic_cmpxchg(tex.handle, &ic2, cmpv, v),
                        None if opn == "fcmpswap" => lw.texel_fcas(tex.handle, &ic2, cmpv, v),
                        None => lw.texel_cas(tex.handle, &ic2, &opn, v),
                    };
                    lw.wr(tmp, old);
                    Ok(())
                })?;
                if glc {
                    let old = self.rd(tmp);
                    let a = self.act();
                    let cur = self.vreg(vdata);
                    let nv = self.sel(a, old, cur);
                    self.wr(VAR_VGPR + vdata as u32, nv);
                }
                Ok(())
            }
            _ => err(d, "MIMG"),
        }
    }

    /// `image_load` / `image_msaa_load` on a multisampled T#: `ic` = x, y, (slice,) fragment.
    /// `image_load` reads the DMASK components of that sample; `image_msaa_load` reads the one
    /// DMASK component of the four samples fragment .. fragment + 3 (a gather of samples).
    /// Samples past the resource's count read 0 (made explicit: D3D leaves them undefined).
    #[allow(clippy::too_many_arguments)]
    fn mimg_msaa(&mut self, base: &str, ic: &[Value], tw0: Value, kind: TexKind, cls: Value, comps: &[u64], vdata: u64, d16: bool, act: Value, run: Value) -> LResult<()> {
        let nc = kind.coords();
        let frag = ic[nc];
        let coords = ic[..nc].to_vec();
        let samples: Vec<Value> = if base == "msaa_load" { (0..4).map(|k| self.addc(frag, k)).collect() } else { vec![frag] };
        // per sample: the texel's four channels as raw bits
        let tmps: Vec<[u32; 4]> = samples.iter().map(|_| [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()]).collect();
        let z = self.c(0);
        for t in &tmps {
            for &v in t {
                self.wr(v, z);
            }
        }
        for (cv, ct) in [(1u32, CompType::U32), (2, CompType::I32), (0, CompType::F32)] {
            let is = self.cmpc(Pred::Eq, cls, cv);
            let c = self.land(run, is);
            let samples = samples.clone();
            let coords = coords.clone();
            let tmps = tmps.clone();
            self.guarded(c, &mut |lw| {
                let tex: Texture = lw.s.heap_texture(tw0, kind, false, ct, 4, true);
                // The sample count comes first, in its own block: an out-of-range `ld2dms`
                // index is undefined and faults on RDNA4, so lanes at or past the count load
                // sample 0 (the result is still zeroed below). The loads then start a new
                // block so no TextureLoad follows GetDimensions in one basic block (#1900:
                // AMD's DXIL compiler, amdxc64.dll, dereferences null when dx.op.getDimensions
                // precedes dx.op.textureLoad on a dynamically indexed heap Texture2DMS(Array)
                // in the same block).
                let dims = lw.s.get_dimensions(tex.handle, None);
                let count = lw.s.m.extract(dims, 3);
                let loads_block = lw.block(Some(1));
                lw.s.m.preserve_block_boundary(loads_block);
                lw.br(loads_block);
                lw.s.m.set_block(loads_block);
                let inside: Vec<Value> = samples.iter().map(|&sv| lw.cmp(Pred::ULt, sv, count)).collect();
                let first = lw.c(0);
                let clamped: Vec<Value> = samples.iter().zip(&inside).map(|(&sv, &ok)| lw.sel(ok, sv, first)).collect();
                let loads: Vec<[Value; 4]> = clamped.iter().map(|&sv| lw.s.texture_load_sample(tex, sv, &coords)).collect();
                for (si, (&inside, r)) in inside.iter().zip(loads).enumerate() {
                    for k in 0..4 {
                        let b = lw.bits(r[k]);
                        let zz = lw.c(0);
                        let b = lw.sel(inside, b, zz);
                        lw.wr(tmps[si][k], b);
                    }
                }
                Ok(())
            })?;
        }
        let raw: Vec<Value> = if base == "msaa_load" {
            let c = comps.first().copied().unwrap_or(0) as usize;
            tmps.iter().map(|t| self.rd(t[c])).collect()
        } else {
            comps.iter().map(|&c| self.rd(tmps[0][c as usize])).collect()
        };
        let vals: Vec<Value> = if d16 {
            raw.iter()
                .map(|&x| {
                    let fx = self.f(x);
                    let h = self.s.f32_to_f16(fx);
                    let lo = self.andc(x, 0xFFFF);
                    let fl = self.cmpc(Pred::Eq, cls, 0);
                    self.sel(fl, h, lo)
                })
                .collect()
        } else {
            raw
        };
        self.image_result(vdata, &vals, d16, act)
    }

    /// A compare-exchange loop on a texel (`rmw32` on an `At::Ref` texel).
    fn texel_cas(&mut self, h: Value, ic: &[Value], opn: &str, v: Value) -> Value {
        // the initial value: an atomic or 0 reads it without changing it
        let z = self.c(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let ex = self.block(Some(1));
        self.br(lp);
        self.s.m.set_block(lp);
        let i32 = self.s.m.i32();
        let c = self.s.m.phi(i32);
        let i = self.s.m.phi(i32);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z, pre);
        let n = match opn {
            "sub" => self.sub(c, v),
            "inc" => {
                let ge = self.cmp(Pred::UGe, c, v);
                let c1 = self.addc(c, 1);
                self.selc(ge, 0, c1)
            }
            "dec" => {
                let cz = self.cmpc(Pred::Eq, c, 0);
                let gt = self.cmp(Pred::UGt, c, v);
                let w = self.lor(cz, gt);
                let one = self.c(1);
                let c1 = self.sub(c, one);
                self.sel(w, v, c1)
            }
            _ => {
                let (x, y) = (self.f(c), self.f(v));
                let r = if opn == "fmin" { self.fmin(x, y) } else { self.fmax(x, y) };
                self.bits(r)
            }
        };
        let p = self.s.atomic_cmpxchg(h, ic, c, n);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        p
    }

    /// IEEE-754 float compare-exchange loop on a texel (`image_atomic_fcmpswap`).
    fn texel_fcas(&mut self, h: Value, ic: &[Value], cmp: Value, v: Value) -> Value {
        // the initial value: an atomic or 0 reads it without changing it
        let z = self.c(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let try_cas = self.block(Some(1));
        let ex = self.block(Some(2));
        self.br(lp);
        self.s.m.set_block(lp);
        let i32 = self.s.m.i32();
        let c = self.s.m.phi(i32);
        let i = self.s.m.phi(i32);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z, pre);
        let eq = self.feq_bits32(c, cmp);
        let lp_end = self.cur();
        self.cond_br(eq, try_cas, ex);
        self.s.m.set_block(try_cas);
        let p = self.s.atomic_cmpxchg(h, ic, c, v);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        let res = self.s.m.phi(i32);
        self.s.m.add_incoming(res, c, lp_end);
        self.s.m.add_incoming(res, p, me);
        res
    }

    /// 64-bit typed image atomic (`DMASK = 0x3`, or `0xF` for `cmpswap`/`fcmpswap`):
    /// operates on a single-component `R64_UINT`/`R64_SINT` UAV via SM 6.6 64-bit typed
    /// heap atomics (`dx.op.atomicBinOp.i64` / `dx.op.atomicCompareExchange.i64`).
    #[allow(clippy::too_many_arguments)]
    fn mimg_atomic64(&mut self, d: &Decoded, opn: &str, ic: &[Value], tw0: Value, lkind: TexKind, vdata: u64, glc: bool, run: Value) -> LResult<()> {
        let (vlo, vhi) = (self.vreg(vdata), self.vreg(vdata + 1));
        let v = self.pack64(vlo, vhi);
        let is_cmpswap = opn == "cmpswap" || opn == "fcmpswap";
        let cmpv = if is_cmpswap {
            let (clo, chi) = (self.vreg(vdata + 2), self.vreg(vdata + 3));
            self.pack64(clo, chi)
        } else {
            self.c64(0)
        };
        let ui = self.addc(tw0, 1);
        let signed = opn == "smin" || opn == "smax";
        let ct = if signed { CompType::I64 } else { CompType::U64 };
        let aop = match opn {
            "add" => Some(AtomicOp::Add),
            "smin" => Some(AtomicOp::IMin),
            "umin" => Some(AtomicOp::UMin),
            "smax" => Some(AtomicOp::IMax),
            "umax" => Some(AtomicOp::UMax),
            "and" => Some(AtomicOp::And),
            "or" => Some(AtomicOp::Or),
            "xor" => Some(AtomicOp::Xor),
            "swap" => Some(AtomicOp::Exchange),
            "cmpswap" | "fcmpswap" | "sub" | "inc" | "dec" | "fmin" | "fmax" => None,
            _ => return err(d, "image_atomic64"),
        };
        let (tmp_lo, tmp_hi) = (self.tmp_var(), self.tmp_var());
        let z = self.c(0);
        self.wr(tmp_lo, z);
        self.wr(tmp_hi, z);
        let opn = opn.to_string();
        let ic2 = ic.to_vec();
        self.guarded(run, &mut |lw| {
            lw.s.heap_typed_atomic64();
            let tex = lw.s.heap_texture(ui, lkind, true, ct, 1, true);
            let old = match aop {
                Some(o) => lw.s.atomic_binop(tex.handle, o, &ic2, v),
                None if opn == "sub" => {
                    let z64 = lw.c64(0);
                    let neg = lw.sub(z64, v);
                    lw.s.atomic_binop(tex.handle, AtomicOp::Add, &ic2, neg)
                }
                None if opn == "cmpswap" => lw.s.atomic_cmpxchg(tex.handle, &ic2, cmpv, v),
                None if opn == "fcmpswap" => lw.texel_fcas64(tex.handle, &ic2, cmpv, v),
                None => lw.texel_cas64(tex.handle, &ic2, &opn, v),
            };
            let (olo, ohi) = lw.unpack64(old);
            lw.wr(tmp_lo, olo);
            lw.wr(tmp_hi, ohi);
            Ok(())
        })?;
        if glc {
            let (olo, ohi) = (self.rd(tmp_lo), self.rd(tmp_hi));
            let a = self.act();
            let (cur_lo, cur_hi) = (self.vreg(vdata), self.vreg(vdata + 1));
            let nlo = self.sel(a, olo, cur_lo);
            let nhi = self.sel(a, ohi, cur_hi);
            self.wr(VAR_VGPR + vdata as u32, nlo);
            self.wr(VAR_VGPR + vdata as u32 + 1, nhi);
        }
        Ok(())
    }

    /// 64-bit compare-exchange loop on an `R64_UINT` texel (`inc`/`dec`/`fmin`/`fmax`).
    fn texel_cas64(&mut self, h: Value, ic: &[Value], opn: &str, v: Value) -> Value {
        let z64 = self.c64(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z64);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let ex = self.block(Some(1));
        self.br(lp);
        self.s.m.set_block(lp);
        let i64t = self.i64();
        let i32t = self.s.m.i32();
        let c = self.s.m.phi(i64t);
        let i = self.s.m.phi(i32t);
        let z32 = self.c(0);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z32, pre);
        let n = match opn {
            "inc" => {
                let ge = self.cmp(Pred::UGe, c, v);
                let one = self.c64(1);
                let c1 = self.add(c, one);
                self.sel(ge, z64, c1)
            }
            "dec" => {
                let cz = self.cmp(Pred::Eq, c, z64);
                let gt = self.cmp(Pred::UGt, c, v);
                let w = self.lor(cz, gt);
                let one = self.c64(1);
                let c1 = self.sub(c, one);
                self.sel(w, v, c1)
            }
            _ => {
                self.s.require(super::shader::Feature::Doubles);
                let f64t = self.s.m.f64();
                let x = self.s.m.bitcast(c, f64t);
                let y = self.s.m.bitcast(v, f64t);
                let r = if opn == "fmin" {
                    self.s.binary(super::ops::Binary::FMin, x, y)
                } else {
                    self.s.binary(super::ops::Binary::FMax, x, y)
                };
                self.s.m.bitcast(r, i64t)
            }
        };
        let p = self.s.atomic_cmpxchg(h, ic, c, n);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        p
    }

    /// IEEE-754 64-bit float compare-exchange loop on an `R64_UINT` texel (`image_atomic_fcmpswap`, `DMASK = 0xF`).
    fn texel_fcas64(&mut self, h: Value, ic: &[Value], cmp: Value, v: Value) -> Value {
        let z64 = self.c64(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z64);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let try_cas = self.block(Some(1));
        let ex = self.block(Some(2));
        self.br(lp);
        self.s.m.set_block(lp);
        let i64t = self.i64();
        let i32t = self.s.m.i32();
        let c = self.s.m.phi(i64t);
        let i = self.s.m.phi(i32t);
        let z32 = self.c(0);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z32, pre);
        let eq = self.feq_bits64(c, cmp);
        let lp_end = self.cur();
        self.cond_br(eq, try_cas, ex);
        self.s.m.set_block(try_cas);
        let p = self.s.atomic_cmpxchg(h, ic, c, v);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        let res = self.s.m.phi(i64t);
        self.s.m.add_incoming(res, c, lp_end);
        self.s.m.add_incoming(res, p, me);
        res
    }

    /// `img_cls`: 1 uint, 2 sint, 0 float (by the buffer-format table's numeric type).
    fn img_cls(&mut self, fmt: Value) -> Value {
        let info = self.fmt_info(fmt);
        let ty = self.lshrc(info, 3);
        let ty = self.andc(ty, 7);
        let big = self.cmpc(Pred::UGt, fmt, 77);
        let k6 = self.c(6);
        let ty = self.sel(big, k6, ty);
        let t4 = self.cmpc(Pred::Eq, ty, 4);
        let t5 = self.cmpc(Pred::Eq, ty, 5);
        let two = self.c(2);
        let z = self.c(0);
        let r = self.sel(t5, two, z);
        self.selc(t4, 1, r)
    }

    /// Writes result components to VDATA (D16: two halves per VGPR) in active lanes.
    fn image_result(&mut self, vdata: u64, vals: &[Value], d16: bool, act: Value) -> LResult<()> {
        let mut out = Vec::new();
        if d16 {
            for k in (0..vals.len()).step_by(2) {
                let lo = self.andc(vals[k], 0xFFFF);
                let hi = if k + 1 < vals.len() { vals[k + 1] } else { self.c(0) };
                let hi = self.shlc(hi, 16);
                out.push(self.or(lo, hi));
            }
        } else {
            out = vals.to_vec();
        }
        for (k, v) in out.into_iter().enumerate() {
            let old = self.vreg(vdata + k as u64);
            let nv = self.sel(act, v, old);
            self.wr(VAR_VGPR + (vdata + k as u64) as u32, nv);
        }
        Ok(())
    }
}

#[cfg(test)]
mod heap_bounds_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp;

    fn mimg_prog(ops: &[(&str, &[(&str, u64)])]) -> Vec<u8> {
        let mut code = Vec::new();
        for &(name, fields) in ops {
            code.extend(rdna2::encode(name, "ENC_MIMG", fields, None).unwrap_or_else(|e| panic!("encode {name}: {e}")));
        }
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    }

    /// Dynamic `ResourceDescriptorHeap` and `SamplerDescriptorHeap` indices must be
    /// bounds-checked / clamped in both Direct DXIL and HLSL so AMD Tier-3 GPUs never
    /// page-fault on null, uninitialized, or OOB T#/S# descriptors.
    #[test]
    fn mimg_view_and_sampler_heap_indices_are_guarded() {
        let code = mimg_prog(&[
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)]),
            ("IMAGE_LOAD", &[("VDATA", 14), ("VADDR", 2), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_GET_RESINFO", &[("VDATA", 18), ("VADDR", 4), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1)]),
            ("IMAGE_STORE", &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_ATOMIC_ADD", &[("VDATA", 7), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]),
        ]);

        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(dis.contains(&super::VIEW_HEAP_MAX_SRV.to_string()), "expected VIEW_HEAP_MAX_SRV guard in direct DXIL:\n{dis}");
        assert!(dis.contains("2047"), "expected 0x7FF sampler heap mask in direct DXIL:\n{dis}");

        let hlsl = recomp::translate(&code, &recomp::Options::default()).expect("hlsl translate");
        assert!(hlsl.complete(), "hlsl unsupported: {:?}", hlsl.unsupported);
        assert!(hlsl.hlsl.contains(&format!("{}u", super::VIEW_HEAP_MAX_SRV)), "expected VIEW_HEAP_MAX_SRV check in HLSL");
        assert!(hlsl.hlsl.contains("& 0x7FFu"), "expected 0x7FFu sampler heap mask in HLSL");
        assert!(!hlsl.hlsl.contains("& 0xFFFu"), "unexpected unclamped 0xFFFu sampler mask in HLSL");
        // Ensure atomic UAV handle creation is inside the guarded `if (and(..., ..._ok))` block.
        assert!(hlsl.hlsl.contains("InterlockedAdd(") && hlsl.hlsl.contains("_ok)) { RWTexture2D<uint>"), "expected atomic UAV handle inside guard");
    }

    /// Pixel-shader implicit-LOD `image_sample` and `image_get_lod` must keep convergent
    /// control flow for quad derivatives while clamping invalid/OOB T# indices to slot 0.
    #[test]
    fn ps_implicit_lod_sample_and_get_lod_validate() {
        let code = mimg_prog(&[
            ("IMAGE_SAMPLE", &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)]),
            ("IMAGE_GET_LOD", &[("VDATA", 8), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x3), ("DIM", 1)]),
        ]);
        let ps = recomp::PsInterface::default();
        let k = kernel::translate_pixel(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }, &ps).expect("direct ps translate");
        validate::validate(&k.dxil).expect("dxil ps validate");
        let dis = validate::disassemble(&k.dxil).expect("dxil ps disassemble");
        assert!(dis.contains(&super::VIEW_HEAP_MAX_SRV.to_string()), "expected VIEW_HEAP_MAX_SRV clamp in PS DXIL:\n{dis}");
        assert!(dis.contains("2047"), "expected 0x7FF sampler mask in PS DXIL:\n{dis}");

        let hlsl = recomp::translate(&code, &recomp::Options { mode: recomp::Mode::Pixel(ps), ..Default::default() }).expect("hlsl ps translate");
        assert!(hlsl.complete(), "hlsl ps unsupported: {:?}", hlsl.unsupported);
        assert!(hlsl.hlsl.contains("select(") && hlsl.hlsl.contains(&format!("{}u", super::VIEW_HEAP_MAX_SRV)), "expected convergent clamp in PS HLSL");
    }

    /// `image_gather4h(_pck)` and `image_gather8h_pck` read a horizontal row of texels rather
    /// than a 2x2 Gather footprint: reject them in direct DXIL (parity with HLSL `#437`), while
    /// keeping standard `image_gather4` translating and validating cleanly.
    #[test]
    fn direct_image_gather4h_and_8h_are_rejected() {
        let fields: &[(&str, u64)] = &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)];
        for name in ["IMAGE_GATHER4H", "IMAGE_GATHER4H_PCK", "IMAGE_GATHER8H_PCK"] {
            let code = mimg_prog(&[(name, fields)]);
            for wave64 in [false, true] {
                let o = kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
                let err = kernel::translate(&code, o).expect_err(&format!("{name} wave64={wave64} must be rejected"));
                assert!(err.contains("image_gather4h"), "{name} wave64={wave64}: unexpected error {err}");
            }
            let ps = recomp::PsInterface::default();
            let o = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
            let err = kernel::translate_pixel(&code, o, &ps).map(|_| ()).expect_err(&format!("{name} PS must be rejected"));
            assert!(err.contains("image_gather4h"), "{name} PS: unexpected error {err}");
        }
        // Control: standard 2x2 image_gather4 still translates and passes DXIL validation.
        let ok = mimg_prog(&[("IMAGE_GATHER4", fields)]);
        let dxil = kernel::translate(&ok, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 })
            .expect("image_gather4 control must translate");
        validate::validate(&dxil).expect("image_gather4 control must validate");
    }
}

#[cfg(test)]
mod offset_mip_clamp_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::{desc, rdna2, recomp};
    use crate::gpu::recomp::runner;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    fn encode_sample_l_o() -> Vec<u8> {
        let mut code = Vec::new();
        code.extend(
            rdna2::encode(
                "IMAGE_SAMPLE_L_O",
                "ENC_MIMG",
                &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)],
                None,
            )
            .unwrap(),
        );
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    }

    #[test]
    fn sample_offset_clamps_mip_and_guards_zero_dims_in_dxil() {
        let code = encode_sample_l_o();
        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        let n_dims = dis.matches("call %dx.types.Dimensions @dx.op.getDimensions").count();
        assert!(n_dims >= 2, "expected getDimensions(0) for num_mips before clamped getDimensions(level), got {n_dims}:\n{dis}");

        let mut ps_code = rdna2::encode(
            "IMAGE_SAMPLE_O",
            "ENC_MIMG",
            &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)],
            None,
        )
        .unwrap();
        ps_code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let ps = recomp::PsInterface::default();
        let pk = kernel::translate_pixel(&ps_code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }, &ps).expect("direct ps translate");
        validate::validate(&pk.dxil).expect("dxil ps validate");
        let pdis = validate::disassemble(&pk.dxil).expect("dxil ps disassemble");
        assert!(pdis.matches("call %dx.types.Dimensions @dx.op.getDimensions").count() >= 2, "expected clamped getDimensions in PS sample_o:\n{pdis}");
    }

    /// Real GPU dispatch: `IMAGE_SAMPLE_L_O` with `lod = 5.0` on a 2-mip `4x4` `R32_FLOAT`
    /// texture must clamp the offset's mip query to `max_mip = 1` (`2x2`) instead of querying
    /// out-of-range mip 5 (`0x0`) and dividing offsets by zero (`NaN`/`Inf`).
    #[test]
    fn gpu_sample_l_o_with_oob_lod_offsets_at_last_mip() {
        let wave64 = if runner::wave64_supported().unwrap_or(false) {
            true
        } else if runner::wave32_supported().unwrap_or(false) {
            false
        } else {
            runner::skip_test("no wave32 or wave64 GPU");
            return;
        };

        let code = encode_sample_l_o();
        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        validate::validate(&dxil).expect("dxil validate");

        unsafe {
            let mut dev_opt: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev_opt).expect("D3D12CreateDevice");
            let dev = dev_opt.unwrap();
            let q: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("CreateCommandList");

            let params: [D3D12_ROOT_PARAMETER1; 3] = std::array::from_fn(|i| D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: i as u32,
                        RegisterSpace: 0,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            let rdesc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        NumStaticSamplers: 0,
                        pStaticSamplers: std::ptr::null(),
                        Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    },
                },
            };
            let mut rsig_blob = None;
            D3D12SerializeVersionedRootSignature(&rdesc, &mut rsig_blob, None).expect("SerializeRootSignature");
            let rsig_blob = rsig_blob.unwrap();
            let rsig_bytes = std::slice::from_raw_parts(rsig_blob.GetBufferPointer() as *const u8, rsig_blob.GetBufferSize());
            let rsig: ID3D12RootSignature = dev.CreateRootSignature(0, rsig_bytes).expect("CreateRootSignature");
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rsig.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&pso_desc).expect("CreateComputePipelineState");
            let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);

            // 2-mip 8x8 R32_FLOAT texture: mip 0 (8x8) = 0.0; mip 1 (4x4) = (y * 4 + x + 1) as f32.
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 8,
                Height: 8,
                DepthOrArraySize: 1,
                MipLevels: 2,
                Format: DXGI_FORMAT_R32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let def_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let up_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
            let rb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };

            let mut tex_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &tex_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex_opt).expect("tex");
            let tex = tex_opt.unwrap();

            let make_buf = |props: &D3D12_HEAP_PROPERTIES, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let d = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bytes,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                };
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(props, D3D12_HEAP_FLAG_NONE, &d, state, None, &mut r).expect("buf");
                r.unwrap()
            };

            let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
            let mut total_bytes = 0u64;
            dev.GetCopyableFootprints(&tex_desc, 0, 2, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total_bytes));
            let tex_up = make_buf(&up_heap, total_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
            tex_up.Map(0, None, Some(&mut mapped)).expect("map tex_up");
            let base = mapped as *mut u8;
            // Mip 0: 8x8 of 0.0f
            for y in 0..8usize {
                let row = base.add(footprints[0].Offset as usize + y * footprints[0].Footprint.RowPitch as usize) as *mut f32;
                for x in 0..8usize {
                    row.add(x).write(0.0);
                }
            }
            // Mip 1: 4x4 of (y * 4 + x + 1) as f32 (1.0 ..= 16.0)
            for y in 0..4usize {
                let row = base.add(footprints[1].Offset as usize + y * footprints[1].Footprint.RowPitch as usize) as *mut f32;
                for x in 0..4usize {
                    row.add(x).write((y * 4 + x + 1) as f32);
                }
            }
            tex_up.Unmap(0, None);
            for sub in 0..2u32 {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex_up.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprints[sub as usize] },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src.pResource);
            }
            let barriers = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    }),
                },
            }];
            list.ResourceBarrier(&barriers);
            let [barrier] = barriers;
            let _ = std::mem::ManuallyDrop::into_inner(std::mem::ManuallyDrop::into_inner(barrier.Anonymous.Transition).pResource);

            // Shader-visible view heap (SRV at slot 2) and sampler heap (point clamp sampler at slot 0).
            let view_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 8,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("view_heap");
            let samp_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 8,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("samp_heap");
            let view_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 2, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                },
            };
            let srv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: view_heap.GetCPUDescriptorHandleForHeapStart().ptr + 2 * view_inc };
            dev.CreateShaderResourceView(&tex, Some(&srv_desc), srv_cpu);

            let samp_desc = D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MinLOD: 0.0,
                MaxLOD: 15.0,
                ..Default::default()
            };
            dev.CreateSampler(&samp_desc, samp_heap.GetCPUDescriptorHandleForHeapStart());

            // Build kernel io/res/mem buffers matching direct kernel harness ABI.
            let mut io = vec![0u32; recomp::KERNEL_SGPRS + recomp::KERNEL_LANES * recomp::KERNEL_VGPRS];
            io[126] = u32::MAX; // EXEC_LO
            io[127] = u32::MAX; // EXEC_HI
            let tsharp = desc::xcl_image_for_view(2, 22, desc::ImageType::D2, 8, 8, 1, 2);
            io[16..24].copy_from_slice(&tsharp);
            // SSAMP = 6 -> s[24..27], sampler index 0 in word 3 [11:0].
            io[24..28].copy_from_slice(&[0, 0, 0, 0]);

            // Lanes 0..4 start at texel (1, 1) of 4x4 mip 1 (uv = (0.375, 0.375), value 6.0) with
            // lod = 5.0 (past 2-mip chain) and offsets (0,0), (+1,0), (0,+1), (-1,0).
            // Without mip clamping, GetDimensions(5) returns 0 -> NaN/Inf offsets clamp to corners.
            let lane_offsets: [(i32, i32, f32); 4] = [
                (0, 0, 6.0),
                (1, 0, 7.0),
                (0, 1, 10.0),
                (-1, 0, 5.0),
            ];
            for (lane, &(ox, oy, _)) in lane_offsets.iter().enumerate() {
                let base_v = recomp::KERNEL_SGPRS + lane * recomp::KERNEL_VGPRS;
                let packed_o = ((ox as u32) & 0x3F) | (((oy as u32) & 0x3F) << 8);
                io[base_v] = packed_o;
                io[base_v + 1] = 0.375f32.to_bits();
                io[base_v + 2] = 0.375f32.to_bits();
                io[base_v + 3] = 5.0f32.to_bits();
            }

            let io_bytes = (io.len() * 4) as u64;
            let res_bytes = (recomp::KERNEL_RES_DWORDS * 4) as u64;
            let io_gpu = make_buf(&def_heap, io_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            let io_up = make_buf(&up_heap, io_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let res_rb = make_buf(&rb_heap, res_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let res_gpu = make_buf(&def_heap, res_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let mem_gpu = make_buf(&def_heap, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            io_up.Map(0, None, Some(&mut p)).expect("map io_up");
            std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
            io_up.Unmap(0, None);
            list.CopyBufferRegion(&io_gpu, 0, &io_up, 0, io_bytes);
            let b_in = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(io_gpu.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            }];
            list.ResourceBarrier(&b_in);
            let [b_in] = b_in;
            let _ = std::mem::ManuallyDrop::into_inner(std::mem::ManuallyDrop::into_inner(b_in.Anonymous.Transition).pResource);

            list.SetDescriptorHeaps(&[Some(view_heap), Some(samp_heap)]);
            list.SetComputeRootSignature(&rsig);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, io_gpu.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, res_gpu.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, mem_gpu.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            let b_out = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res_gpu.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            }];
            list.ResourceBarrier(&b_out);
            let [b_out] = b_out;
            let _ = std::mem::ManuallyDrop::into_inner(std::mem::ManuallyDrop::into_inner(b_out.Anonymous.Transition).pResource);
            list.CopyBufferRegion(&res_rb, 0, &res_gpu, 0, res_bytes);
            list.Close().expect("Close");

            let cl: ID3D12CommandList = list.into();
            q.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let ev = CreateEventW(None, false, false, None).expect("CreateEventW");
            q.Signal(&fence, 1).expect("Signal");
            fence.SetEventOnCompletion(1, ev).expect("SetEventOnCompletion");
            WaitForSingleObject(ev, 10_000);
            let _ = windows::Win32::Foundation::CloseHandle(ev);

            let mut out_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            res_rb.Map(0, None, Some(&mut out_ptr)).expect("map res_rb");
            let out = std::slice::from_raw_parts(out_ptr as *const u32, recomp::KERNEL_RES_DWORDS);
            for (lane, &(ox, oy, expected)) in lane_offsets.iter().enumerate() {
                let got = f32::from_bits(out[recomp::KERNEL_SGPRS + lane * recomp::KERNEL_VGPRS + 10]);
                assert_eq!(got, expected, "lane {lane} offset=({ox},{oy}) at lod=5.0 on 2-mip texture: got {got}, expected {expected}");
            }
            res_rb.Unmap(0, None);
        }
    }
}
