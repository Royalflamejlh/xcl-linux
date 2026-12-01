//! The folded form against the console's semantics: `Machine` runs a program as a wave of 64
//! or of 32 lanes does, on the CPU. A console program run in waves of 64 is the reference for
//! its folded code run in waves of 32 (the rewrite) and for the folded DXIL on the GPU.

use std::collections::HashMap;

use super::super::kernel::{self, KernelOptions};
use super::*;
use crate::gpu::rdna2::encode;
use crate::gpu::recomp::runner;

const V: u64 = 256;
/// A branch's target: the index of an instruction of the list (`asm`).
const TO: &str = "TO";
/// Dwords a thread stores (`store`).
const SLOT: usize = 16;

type I = (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>);

fn i(name: &'static str, enc: &'static str, fields: &[(&'static str, u64)]) -> I {
    (name, enc, fields.to_vec(), None)
}

fn lit(name: &'static str, enc: &'static str, fields: &[(&'static str, u64)], l: u32) -> I {
    (name, enc, fields.to_vec(), Some(l))
}

fn asm(list: &[I]) -> Vec<u8> {
    let len = |x: &I| 1 + u64::from(x.3.is_some()) + u64::from(x.1 != "ENC_SOPP" && !x.1.starts_with("ENC_SOP") && !matches!(x.1, "ENC_VOP1" | "ENC_VOP2" | "ENC_VOPC"));
    let at: Vec<u64> = list.iter().scan(0, |pc, x| Some(std::mem::replace(pc, *pc + len(x)))).collect();
    let mut v = Vec::new();
    for (k, (n, e, f, l)) in list.iter().enumerate() {
        let f: Vec<(&str, u64)> = f.iter().map(|&(name, x)| if name == TO { ("SIMM16", at[x as usize].wrapping_sub(at[k] + 1) & 0xFFFF) } else { (name, x) }).collect();
        v.extend(encode(n, e, &f, *l).unwrap_or_else(|x| panic!("{n}: {x}")));
    }
    v
}

/// What every test program starts with: v23 = the thread's index in its group (s1 = x,
/// s2 = x · y), v22 = its lane, v20:v21 = the address of its dwords, s[16:17] = EXEC.
fn head() -> Vec<I> {
    vec![
        i("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 23), ("SRC0", V + 1), ("SRC1", 1), ("SRC2", V)]),
        i("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 23), ("SRC0", V + 2), ("SRC1", 2), ("SRC2", V + 23)]),
        i("V_AND_B32", "ENC_VOP2", &[("VDST", 22), ("SRC0", 128 + 63), ("VSRC1", 23)]),
        i("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 20), ("SRC0", 128 + 6), ("VSRC1", 23)]),
        i("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 128)]),
        i("S_MOV_B64", "ENC_SOP1", &[("SDST", 16), ("SSRC0", 126)]),
    ]
}

fn all_lanes() -> I {
    i("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 16)])
}

/// Every thread stores `regs` (a VGPR, or an SGPR below 256) to its dwords, and the end.
fn store(regs: &[u64]) -> Vec<I> {
    let mut list = vec![all_lanes()];
    for (k, &r) in regs.iter().enumerate() {
        list.push(i("V_MOV_B32", "ENC_VOP1", &[("VDST", 24), ("SRC0", r)]));
        list.push(i("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 20), ("DATA", 24), ("SADDR", 0x7D), ("OFFSET", 4 * k as u64)]));
    }
    list.push(i("S_ENDPGM", "ENC_SOPP", &[]));
    list
}

fn program(body: Vec<I>, regs: &[u64]) -> Vec<u8> {
    let h = head();
    let n = h.len() as u64;
    let body = body.into_iter().map(|(name, e, f, l)| (name, e, f.into_iter().map(|(k, x)| if k == TO { (k, x + n) } else { (k, x) }).collect(), l));
    asm(&h.into_iter().chain(body).chain(store(regs)).collect::<Vec<_>>())
}

/// Masks over both halves counted, scanned and branched on; lane reads and counts.
fn cross_half() -> Vec<u8> {
    program(
        vec![
            lit("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 22)], 40),
            i("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),
            i("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 23), ("SRC1", 3)]),
            i("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 23), ("SRC1", 128 + 45)]),
            i("V_READLANE_B32", "ENC_VOP3", &[("VDST", 9), ("SRC0", V + 23), ("SRC1", 128 + 9)]),
            i("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 106), ("SRC1", 128)]),
            i("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 107), ("SRC1", V + 5)]),
            i("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 128 + 7), ("VSRC1", 23)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)]),
            lit("S_AND_B32", "ENC_SOP2", &[("SDST", 127), ("SSRC0", 17), ("SSRC1", 255)], 0xFFFF_0000),
            i("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", V + 23)]),
            i("S_FF1_I32_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 126)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 13)]),
            i("S_CBRANCH_EXECZ", "ENC_SOPP", &[(TO, 15)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 15), ("SSRC0", 129)]),
            all_lanes(),
            lit("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 22)], 50),
            i("S_CBRANCH_VCCZ", "ENC_SOPP", &[(TO, 19)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 18), ("SSRC0", 129)]),
            i("S_AND_B64", "ENC_SOP2", &[("SDST", 30), ("SSRC0", 126), ("SSRC1", 106)]),
            i("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 19), ("SSRC0", 129), ("SSRC1", 130)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 128)]),
            i("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", V + 23)]),
        ],
        &[V + 5, V + 6, V + 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 30, 31],
    )
}

/// Nested `s_and_saveexec_b64` branches with an else side, and EXEC's dwords read as data.
fn saveexec() -> Vec<u8> {
    program(
        vec![
            i("V_AND_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 129), ("VSRC1", 22)]),
            i("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 129), ("VSRC1", 5)]),
            i("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),
            i("S_CBRANCH_EXECZ", "ENC_SOPP", &[(TO, 10)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 128 + 10)]),
            lit("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 22)], 40),
            i("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 106)]),
            i("S_CBRANCH_EXECZ", "ENC_SOPP", &[(TO, 9)]),
            lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 6)], 100),
            i("S_OR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 12)]),
            i("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 10), ("SSRC1", 126)]),
            i("S_CBRANCH_EXECZ", "ENC_SOPP", &[(TO, 14)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 128 + 7)]),
            i("S_ANDN1_WREXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 106)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128 + 3)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 126)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 127)]),
        ],
        &[V + 6, V + 7, V + 8, V + 9, 10, 11, 12, 13, 14, 15],
    )
}

/// Every lane clears the LDS dword of a lane of the other half and writes its own, the group
/// meets at the barrier, and each lane reads the dword it cleared: the other lane's value, or
/// 0 where a partial wave has no such lane (LDS nobody wrote holds anything).
fn lds_barrier() -> Vec<u8> {
    program(
        vec![
            i("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 130), ("VSRC1", 23)]),
            lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 23)], 1000),
            lit("V_XOR_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 255), ("VSRC1", 23)], 33),
            i("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 130), ("VSRC1", 7)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            i("DS_WRITE_B32", "ENC_DS", &[("ADDR", 7), ("DATA0", 9)]),
            i("DS_WRITE_B32", "ENC_DS", &[("ADDR", 5), ("DATA0", 6)]),
            i("S_BARRIER", "ENC_SOPP", &[]),
            i("DS_READ_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 7)]),
        ],
        &[V + 8],
    )
}

/// A loop each lane leaves after its own count of passes.
fn divergent_loop() -> Vec<u8> {
    program(
        vec![
            i("V_AND_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 128 + 7), ("VSRC1", 22)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 128)]),
            i("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", V + 5), ("VSRC1", 6)]),
            i("S_AND_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 106)]),
            i("S_CBRANCH_SCC0", "ENC_SOPP", &[(TO, 9)]),
            i("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 129), ("VSRC1", 6)]),
            i("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 9), ("SRC0", V + 22), ("VSRC1", 9)]),
            i("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)]),
            i("S_BRANCH", "ENC_SOPP", &[(TO, 2)]),
        ],
        &[V + 6, V + 9, 10],
    )
}

/// A compare into the SGPR it reads, lane writes, a carry chain over VCC, `v_cmpx`, and
/// conditional branches where SCC is live (the last ones on a mask of the upper half alone).
fn masks_and_lanes() -> Vec<u8> {
    program(
        vec![
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 128 + 35)]),
            i("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 5), ("SRC1", V + 22)]),
            i("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 7), ("SRC0", 128 + 21), ("SRC1", 128 + 40)]),
            i("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 7), ("SRC0", 128 + 22), ("SRC1", 128 + 3)]),
            i("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 7), ("SRC0", 3), ("SRC1", 3)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 193)]),
            i("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 9), ("SDST", 106), ("SRC0", V + 8), ("SRC1", V + 22)]),
            i("V_ADD_CO_CI_U32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 128), ("VSRC1", 22)]),
            i("S_MOV_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)]),
            i("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 3), ("SSRC1", 3)]),
            i("S_CBRANCH_VCCZ", "ENC_SOPP", &[(TO, 12)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 129)]),
            i("S_CBRANCH_EXECNZ", "ENC_SOPP", &[(TO, 14)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 130)]),
            i("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 128 + 4), ("SSRC1", 128 + 5)]),
            i("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 3), ("SSRC1", 3)]),
            i("S_CBRANCH_VCCNZ", "ENC_SOPP", &[(TO, 19)]),
            i("S_CBRANCH_EXECZ", "ENC_SOPP", &[(TO, 19)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 131)]),
            i("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 15), ("SSRC0", 128 + 4), ("SSRC1", 128 + 5)]),
            lit("V_CMPX_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 22)], 20),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128 + 5)]),
            i("S_MOV_B64", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 126)]),
            all_lanes(),
            lit("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 22)], 40),
            i("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 3), ("SSRC1", 3)]),
            i("S_CBRANCH_VCCNZ", "ENC_SOPP", &[(TO, 28)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 129)]),
            i("S_CBRANCH_VCCZ", "ENC_SOPP", &[(TO, 30)]),
            i("S_MOV_B32", "ENC_SOP1", &[("SDST", 29), ("SSRC0", 130)]),
            i("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 30), ("SSRC0", 128 + 4), ("SSRC1", 128 + 5)]),
        ],
        &[5, 6, V + 7, V + 9, V + 10, 8, V + 11, 12, 13, 14, 15, 26, 28, 29, 30],
    )
}

/// Reads of EXEC as data and as a mask in the run of a `v_cmpx` that changes it.
fn exec_read_then_cmpx() -> Vec<u8> {
    program(
        vec![
            i("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 126), ("SRC1", 128)]),
            i("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 127), ("SRC1", V + 5)]),
            i("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 126)]),
            i("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 7), ("SRC0", 129), ("SRC1", 130), ("SRC2", 126)]),
            i("V_CMPX_GT_U32", "ENC_VOPC", &[("SRC0", 128 + 16), ("VSRC1", 5)]),
            i("S_MOV_B64", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 126)]),
        ],
        &[V + 5, V + 6, V + 7, 26, 27],
    )
}

/// Negative inline integers as 64-bit masks: all ones in the upper half.
fn inline_masks() -> Vec<u8> {
    program(
        vec![
            i("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 129), ("SRC1", 130), ("SRC2", 194)]),
            i("V_ADD_CO_CI_U32", "VOP3_SDST_ENC", &[("VDST", 6), ("SDST", 8), ("SRC0", V + 22), ("SRC1", 128), ("SRC2", 195)]),
        ],
        &[V + 5, V + 6, 8, 9],
    )
}

fn programs() -> [(&'static str, Vec<u8>); 7] {
    [
        ("cross-half", cross_half()),
        ("saveexec", saveexec()),
        ("LDS and barrier", lds_barrier()),
        ("loop", divergent_loop()),
        ("masks and lanes", masks_and_lanes()),
        ("EXEC read, then v_cmpx", exec_read_then_cmpx()),
        ("inline masks", inline_masks()),
    ]
}

/// One wave of `lanes` lanes running RDNA2 code as the console does.
struct Machine {
    lanes: usize,
    s: [u32; 128],
    scc: bool,
    v: Vec<[u32; 256]>,
}

impl Machine {
    fn mask(&self, r: usize) -> u64 {
        if self.lanes == 64 { u64::from(self.s[r]) | u64::from(self.s[r + 1]) << 32 } else { u64::from(self.s[r]) }
    }

    fn set_mask(&mut self, r: usize, m: u64) {
        if r == 125 {
            return;
        }
        self.s[r] = m as u32;
        if self.lanes == 64 {
            self.s[r + 1] = (m >> 32) as u32;
        }
    }

    fn pair(&self, r: usize) -> u64 {
        u64::from(self.s[r]) | u64::from(self.s[r + 1]) << 32
    }

    fn set_pair(&mut self, r: usize, x: u64) {
        self.s[r] = x as u32;
        self.s[r + 1] = (x >> 32) as u32;
    }

    fn src(&self, d: &Decoded, code: u64, lane: usize) -> u32 {
        match code {
            125 => 0,
            0..=127 => self.s[code as usize],
            128..=192 => (code - 128) as u32,
            193..=208 => (192 - code as i64) as u32,
            255 => d.literal.expect("a literal"),
            256.. => self.v[lane][code as usize - 256],
            _ => panic!("operand {code}"),
        }
    }

    fn src64(&self, d: &Decoded, code: u64) -> u64 {
        match code {
            0..=127 => self.pair(code as usize),
            193..=208 => (192 - code as i64) as u64,
            _ => u64::from(self.src(d, code, 0)),
        }
    }

    fn run(&mut self, code: &[u8], lds: &mut HashMap<u32, u32>, mem: &mut [u32]) {
        let mut list = Vec::new();
        let mut off = 0;
        while off + 4 <= code.len() {
            let d = rdna2::decode(&code[off..], off as u64).unwrap();
            off += d.len;
            list.push(d);
        }
        rdna2::resolve_far_jumps(&mut list);
        let index: HashMap<u64, usize> = list.iter().enumerate().map(|(k, d)| (d.pc, k)).collect();
        let mut pc = 0;
        for _ in 0..100_000 {
            let d = &list[pc];
            pc += 1;
            let name = d.inst.name;
            let f = |n: &str| field_value(d.enc, &d.words, n).unwrap_or(0);
            let exec = self.mask(126);
            let on = |l: usize| exec >> l & 1 == 1;
            let jump = |pc: &mut usize| *pc = index[&rdna2::branch_target(d).unwrap()];
            let wave = self.lanes as u64 - 1;
            match d.enc.name {
                "ENC_SOPP" => match name {
                    "S_ENDPGM" => return,
                    "S_BRANCH" => jump(&mut pc),
                    "S_CBRANCH_SCC0" if !self.scc => jump(&mut pc),
                    "S_CBRANCH_SCC1" if self.scc => jump(&mut pc),
                    "S_CBRANCH_VCCZ" if self.mask(106) == 0 => jump(&mut pc),
                    "S_CBRANCH_VCCNZ" if self.mask(106) != 0 => jump(&mut pc),
                    "S_CBRANCH_EXECZ" if exec == 0 => jump(&mut pc),
                    "S_CBRANCH_EXECNZ" if exec != 0 => jump(&mut pc),
                    _ => {}
                },
                "ENC_SOPC" => {
                    let (a, b) = (self.src(d, f("SSRC0"), 0), self.src(d, f("SSRC1"), 0));
                    self.scc = match name {
                        "S_CMP_EQ_U32" => a == b,
                        "S_CMP_LG_U32" => a != b,
                        "S_BITCMP1_B32" => a >> (b & 31) & 1 == 1,
                        _ => panic!("{name}"),
                    };
                }
                "ENC_SOP1" | "ENC_SOP2" => {
                    let dst = f("SDST") as usize;
                    if name == "S_SETPC_B64" {
                        jump(&mut pc);
                        continue;
                    }
                    if name == "S_GETPC_B64" {
                        self.set_pair(dst, d.pc + 4);
                        continue;
                    }
                    if name.ends_with("EXEC_B64") {
                        assert_eq!(self.lanes, 64, "{name} in a wave32 program");
                        let (s, e) = (self.src64(d, f("SSRC0")), exec);
                        let new = match name {
                            "S_AND_SAVEEXEC_B64" => s & e,
                            "S_ANDN1_WREXEC_B64" => !s & e,
                            _ => panic!("{name}"),
                        };
                        self.set_pair(126, new);
                        self.set_pair(dst, if name.contains("WREXEC") { new } else { e });
                        self.scc = new != 0;
                        continue;
                    }
                    if name.ends_with("_B64") && name != "S_BCNT1_I32_B64" && name != "S_FF1_I32_B64" {
                        let (a, b) = (self.src64(d, f("SSRC0")), self.src64(d, f("SSRC1")));
                        let r = match name {
                            "S_MOV_B64" => a,
                            "S_AND_B64" => a & b,
                            "S_OR_B64" => a | b,
                            "S_ANDN2_B64" => a & !b,
                            _ => panic!("{name}"),
                        };
                        self.set_pair(dst, r);
                        if name != "S_MOV_B64" {
                            self.scc = r != 0;
                        }
                        continue;
                    }
                    let (a, b) = (self.src(d, f("SSRC0"), 0), self.src(d, f("SSRC1"), 0));
                    let (r, scc) = match name {
                        "S_MOV_B32" => (a, self.scc),
                        "S_BCNT1_I32_B64" => (self.src64(d, f("SSRC0")).count_ones(), self.src64(d, f("SSRC0")) != 0),
                        "S_BCNT1_I32_B32" => (a.count_ones(), a != 0),
                        "S_FF1_I32_B64" => (match self.src64(d, f("SSRC0")) { 0 => u32::MAX, x => x.trailing_zeros() }, self.scc),
                        "S_FF1_I32_B32" => (if a == 0 { u32::MAX } else { a.trailing_zeros() }, self.scc),
                        "S_AND_B32" => (a & b, a & b != 0),
                        "S_OR_B32" => (a | b, a | b != 0),
                        "S_ANDN2_B32" => (a & !b, a & !b != 0),
                        "S_ADD_U32" => (a.wrapping_add(b), a.checked_add(b).is_none()),
                        "S_ADDC_U32" => {
                            let r = u64::from(a) + u64::from(b) + u64::from(self.scc);
                            (r as u32, r >> 32 != 0)
                        }
                        "S_CSELECT_B32" => (if self.scc { a } else { b }, self.scc),
                        _ => panic!("{name}"),
                    };
                    self.s[dst] = r;
                    self.scc = scc;
                }
                "ENC_DS" => {
                    for l in (0..self.lanes).filter(|&l| on(l)) {
                        let at = self.v[l][f("ADDR") as usize] / 4;
                        match name {
                            "DS_WRITE_B32" => {
                                lds.insert(at, self.v[l][f("DATA0") as usize]);
                            }
                            "DS_READ_B32" => self.v[l][f("VDST") as usize] = *lds.get(&at).expect("LDS read that nobody wrote"),
                            _ => panic!("{name}"),
                        }
                    }
                }
                "ENC_FLAT_GLBL" => {
                    assert_eq!(name, "GLOBAL_STORE_DWORD");
                    for l in (0..self.lanes).filter(|&l| on(l)) {
                        let at = (self.v[l][f("ADDR") as usize] + f("OFFSET") as u32) / 4;
                        mem[at as usize] = self.v[l][f("DATA") as usize];
                    }
                }
                _ => {
                    let vop3 = d.enc.name.contains("VOP3");
                    let codes = if vop3 { [f("SRC0"), f("SRC1"), f("SRC2")] } else { [f("SRC0"), 256 + f("VSRC1"), 0] };
                    let dst = f("VDST") as usize;
                    let ops: Vec<[u32; 3]> = (0..self.lanes).map(|l| codes.map(|c| self.src(d, c, l))).collect();
                    let lane_of = |m: u64, l: usize| m >> l & 1 == 1;
                    match name {
                        "V_READLANE_B32" => self.s[dst] = self.v[(ops[0][1] as u64 & wave) as usize][codes[0] as usize - 256],
                        "V_WRITELANE_B32" => self.v[(ops[0][1] as u64 & wave) as usize][dst] = ops[0][0],
                        "V_READFIRSTLANE_B32" => self.s[dst] = ops[if exec == 0 { 0 } else { exec.trailing_zeros() as usize }][0],
                        _ if name.starts_with("V_CMP") => {
                            let m = (0..self.lanes).filter(|&l| on(l)).fold(0u64, |m, l| {
                                let [a, b, _] = ops[l];
                                let c = match name.trim_start_matches("V_CMPX_").trim_start_matches("V_CMP_") {
                                    "EQ_U32" => a == b,
                                    "GT_U32" => a > b,
                                    "LT_U32" => a < b,
                                    _ => panic!("{name}"),
                                };
                                m | u64::from(c) << l
                            });
                            let to = if name.starts_with("V_CMPX") { 126 } else if vop3 { dst } else { 106 };
                            self.set_mask(to, m);
                        }
                        _ => {
                            let vcc = self.mask(106);
                            let select = match codes[2] {
                                _ if !vop3 || !matches!(name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32") => vcc,
                                c @ 0..=127 => self.mask(c as usize),
                                c => self.src64(d, c),
                            };
                            let mut carry = 0u64;
                            for l in (0..self.lanes).filter(|&l| on(l)) {
                                let [a, b, c] = ops[l];
                                let before = (1u64 << l) - 1;
                                self.v[l][dst] = match name {
                                    "V_MOV_B32" => a,
                                    "V_AND_B32" => a & b,
                                    "V_XOR_B32" => a ^ b,
                                    "V_LSHLREV_B32" => b << (a & 31),
                                    "V_ADD_NC_U32" => a.wrapping_add(b),
                                    "V_MAD_U32_U24" => (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c),
                                    "V_BCNT_U32_B32" => a.count_ones() + b,
                                    "V_MBCNT_LO_U32_B32" => (a & before as u32).count_ones() + b,
                                    "V_MBCNT_HI_U32_B32" => (a & (before >> 32) as u32).count_ones() + b,
                                    "V_CNDMASK_B32" => if lane_of(select, l) { b } else { a },
                                    "V_ADD_CO_U32" | "V_ADD_CO_CI_U32" => {
                                        let cin = name == "V_ADD_CO_CI_U32" && lane_of(select, l);
                                        let r = u64::from(a) + u64::from(b) + u64::from(cin);
                                        carry |= (r >> 32) << l;
                                        r as u32
                                    }
                                    _ => panic!("{name}"),
                                };
                            }
                            if name.starts_with("V_ADD_CO") {
                                self.set_mask(if vop3 { f("SDST") as usize } else { 106 }, carry);
                            }
                        }
                    }
                }
            }
        }
        panic!("the program does not end");
    }
}

/// The memory after one group of `cs` ran `code`: in waves of 64 lanes, or its folded code
/// (`twins`) in waves of 32 lanes holding two console lanes each (`fold::init`).
fn run(code: &[u8], cs: &CsInterface, twins: Option<u32>, sgprs: &[u32]) -> Vec<u32> {
    let [x, y, _] = cs.threads;
    let total: u32 = cs.threads.iter().product();
    let waves = total.div_ceil(64);
    let mut mem = vec![0u32; waves as usize * 64 * SLOT];
    let mut lds = HashMap::new();
    for w in 0..waves {
        let lanes = if twins.is_some() { 32 } else { 64 };
        let mut m = Machine { lanes, s: [0; 128], scc: false, v: vec![[0; 256]; lanes] };
        m.s[..sgprs.len()].copy_from_slice(sgprs);
        for l in 0..64 {
            let c = w * 64 + l;
            let (lane, base) = match twins {
                Some(n) => (l as usize % 32, (l / 32 * n) as usize),
                None => (l as usize, 0),
            };
            m.v[lane][base..base + 3].copy_from_slice(&[c % x, c / x % y, c / (x * y)]);
            if c < total {
                m.s[126 + (l / 32) as usize] |= 1 << (l % 32);
            }
        }
        m.run(code, &mut lds, &mut mem);
    }
    mem
}

fn cases() -> Vec<(CsInterface, [u32; 4])> {
    [[64, 1, 1], [128, 1, 1], [8, 8, 1], [8, 8, 4], [40, 1, 1], [16, 6, 1]]
        .into_iter()
        .flat_map(|threads: [u32; 3]| {
            [37, 9].map(move |lane| (CsInterface { threads, user_sgprs: 4, tid_components: 3, ..Default::default() }, [0, threads[0], threads[0] * threads[1], lane]))
        })
        .collect()
}

#[test]
fn folded_code_in_waves_of_32_does_what_the_console_wave_of_64_does() {
    for (what, code) in programs() {
        for (cs, sgprs) in cases() {
            let f = fold(&code, &cs).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(f.cs.threads, [cs.threads.iter().product::<u32>().div_ceil(64) * 32, 1, 1]);
            let (want, got) = (run(&code, &cs, None, &sgprs), run(&f.code, &cs, Some(f.twins.base), &sgprs));
            for (k, (w, g)) in want.iter().zip(&got).enumerate() {
                assert_eq!(g, w, "{what}, {:?}, lane s3 = {}: thread {} dword {}", cs.threads, sgprs[3], k / SLOT, k % SLOT);
            }
            assert!(want.iter().any(|&x| x != 0), "{what}: nothing stored");
        }
    }
}

/// On the GPU: the folded DXIL of each program gives what the console's waves give.
#[test]
fn gpu_folded_wave64_matches_the_console_wave() {
    match runner::wave32_supported() {
        Ok(true) => {}
        Ok(false) => return runner::skip_test("no wave32"),
        Err(_) => return runner::skip_test("no GPU"),
    }
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    for (what, code) in programs() {
        for (cs, sgprs) in cases() {
            let k = kernel::translate_folded(&code, o, &cs, &[]).unwrap_or_else(|e| panic!("{what}: {e}"));
            let want = run(&code, &cs, None, &sgprs);
            let mut io = vec![0u32; 128];
            io[..4].copy_from_slice(&sgprs);
            let got = runner::dispatch(&k.dxil, [1; 3], &io, &vec![0; want.len()]).unwrap_or_else(|e| panic!("{what}: {e}"));
            for (k, (w, g)) in want.iter().zip(&got).enumerate() {
                assert_eq!(g, w, "{what}, {:?}, lane s3 = {}: thread {} dword {}", cs.threads, sgprs[3], k / SLOT, k % SLOT);
            }
            let split = kernel::translate_compute(&code, o, &cs).unwrap_or_else(|e| panic!("{what}: {e}"));
            let by_split = runner::dispatch(&split.dxil, [1; 3], &io, &vec![0; want.len()]).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(got == by_split, "{what}, {:?}, lane s3 = {}: the split form", cs.threads, sgprs[3]);
        }
    }
}

/// `global_store_dword_addtid` and a buffer store through an ADD_TID V# address by the
/// console lane in both halves.
#[test]
fn gpu_folded_wave64_counts_the_console_lane_in_add_tid_accesses() {
    match runner::wave32_supported() {
        Ok(true) => {}
        Ok(false) => return runner::skip_test("no wave32"),
        Err(_) => return runner::skip_test("no GPU"),
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let code = asm(&[
        i("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 128)]),
        i("S_MOV_B32", "ENC_SOP1", &[("SDST", 21), ("SSRC0", 128)]),
        i("GLOBAL_STORE_DWORD_ADDTID", "ENC_FLAT_GLBL", &[("DATA", 0), ("SADDR", 20)]),
        lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 255)], 0x100),
        lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], 4 << 16),
        i("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 128 + 64)]),
        lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 27), ("SSRC0", 255)], ident | 20 << 12 | 1 << 23),
        i("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 0), ("SRSRC", 6), ("SOFFSET", 128)]),
        i("S_ENDPGM", "ENC_SOPP", &[]),
    ]);
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let k = kernel::translate_folded(&code, o, &cs64(), &[]).unwrap();
    let got = runner::dispatch(&k.dxil, [1; 3], &[0; 128], &[0; 128]).unwrap();
    let want: Vec<u32> = (0..128).map(|t| t % 64).collect();
    assert_eq!(got[..128], want[..]);
}

/// A dispatch with thread limits: the lanes past a limit run nothing, in either half.
#[test]
fn gpu_folded_wave64_keeps_the_thread_limits() {
    use crate::gpu::recomp::IO_THREAD_LIMIT;
    match runner::wave32_supported() {
        Ok(true) => {}
        Ok(false) => return runner::skip_test("no wave32"),
        Err(_) => return runner::skip_test("no GPU"),
    }
    let code = program(vec![i("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 126)])], &[10, V + 23]);
    let cs = CsInterface { threads: [16, 8, 1], user_sgprs: 4, tid_components: 3, ..Default::default() };
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let k = kernel::translate_folded(&code, o, &cs, &[]).unwrap();
    let mut io = vec![0u32; 128];
    io[..4].copy_from_slice(&[0, 16, 128, 0]);
    io[IO_THREAD_LIMIT[0]..][..3].copy_from_slice(&[11, 7, 1]);
    let got = runner::dispatch(&k.dxil, [1; 3], &io, &vec![0xDEAD; 128 * SLOT]).unwrap();
    for t in 0..128usize {
        let inside = t % 16 < 11 && t / 16 < 7;
        // each console wave holds 4 rows of 16: 44 threads inside, 33 in the last one
        let want = if inside { [if t < 64 { 44 } else { 33 }, t as u32] } else { [0xDEAD; 2] };
        assert_eq!(got[t * SLOT..][..2], want, "thread {t}");
    }
}

fn text(code: &[u8]) -> Vec<String> {
    rdna2::disassemble(code, 0, false).iter().map(|l| l.text.clone()).collect()
}

fn cs64() -> CsInterface {
    CsInterface { threads: [64, 1, 1], user_sgprs: 4, tid_components: 1, ..Default::default() }
}

#[test]
fn a_run_is_written_for_each_half_with_masks_in_their_dwords() {
    let code = asm(&[
        lit("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], 40),
        i("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", V + 1), ("VSRC1", 2)]),
        i("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),
        i("S_CBRANCH_EXECZ", "ENC_SOPP", &[(TO, 6)]),
        i("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 3), ("SRC1", 128 + 37)]),
        i("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 1), ("VSRC1", 2)]),
        i("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 126)]),
        i("S_ENDPGM", "ENC_SOPP", &[]),
    ]);
    let f = fold(&code, &cs64()).unwrap();
    assert_eq!(f.twins.base, 5);
    assert_eq!(
        text(&f.code),
        [
            "s_mov_b32 s104, exec_lo",
            "s_mov_b32 s105, exec_hi",
            "s_mov_b32 exec_lo, s104",
            "v_cmp_gt_u32 0x28, v0",
            "v_add_nc_u32 v3, v1, v2",
            "s_mov_b32 exec_lo, s105",
            "v_cmp_gt_u32 vcc_hi, 0x28, v5",
            "v_add_nc_u32 v8, v6, v7",
            "s_and_b32 s99, vcc_lo, s104",
            "s_and_b32 s98, vcc_hi, s105",
            "s_mov_b32 s10, s104",
            "s_mov_b32 s11, s105",
            "s_mov_b32 s104, s99",
            "s_mov_b32 s105, s98",
            "s_or_b32 exec_lo, s104, s105",
            "s_cbranch_execz 0x68",
            "v_readlane_b32 s5, v8, 5",
            "s_mov_b32 exec_lo, s104",
            "v_cndmask_b32 v4, v1, v2",
            "s_mov_b32 exec_lo, s105",
            "v_cndmask_b32 v9, v6, v7, vcc_hi",
            "s_bcnt1_i32_b64 s6, s[104:105]",
            "s_endpgm",
        ]
    );
}

#[test]
fn a_compare_into_the_sgpr_it_reads_runs_its_upper_half_first() {
    let code = asm(&[i("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 5), ("SRC1", V)]), i("S_ENDPGM", "ENC_SOPP", &[])]);
    let t = text(&fold(&code, &cs64()).unwrap().code);
    assert_eq!(t[2..6], ["s_mov_b32 exec_lo, s105", "v_cmp_eq_u32 s[6:7], s5, v1", "s_mov_b32 exec_lo, s104", "v_cmp_eq_u32 s[5:6], s5, v0"]);
}

#[test]
fn what_the_rewrite_does_not_cover_is_refused_with_its_reason() {
    let refused = |list: &[I]| fold(&asm(list), &cs64()).err();
    assert_eq!(refused(&[i("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 4), ("DATA0", 1)])]), Some("ds_(b)permute"));
    assert_eq!(refused(&[i("V_MOV_B32", "ENC_VOP1", &[("VDST", 127), ("SRC0", 128)])]), Some("too many VGPRs for two lanes per host lane"));
    assert_eq!(refused(&[i("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 4)])]), Some("a call or an indirect jump"));
    assert_eq!(refused(&[i("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 252)])]), Some("vccz, execz or lds_direct as an operand"));
    assert!(refused(&[i("V_MOV_B32", "ENC_VOP1", &[("VDST", 126), ("SRC0", 128)])]).is_none());
    assert_eq!(refused(&[i("S_SUBVECTOR_LOOP_BEGIN", "ENC_SOPK", &[("SDST", 4), ("SIMM16", 0)])]), Some("s_subvector_loop"));
}

fn decoded(code: &[u8]) -> Vec<Decoded> {
    let mut list = Vec::new();
    let mut off = 0;
    while off < code.len() {
        let d = rdna2::decode(&code[off..], off as u64).unwrap();
        off += d.len;
        list.push(d);
    }
    list
}

#[test]
fn an_sgpr_named_only_by_an_sdwa_operand_is_not_spare() {
    let ext = 104 << 8 | 1 << 15 | 6 << 16 | 6 << 24;
    let list = decoded(&asm(&[lit("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 0xF9), ("VSRC1", 1)], ext), i("S_ENDPGM", "ENC_SOPP", &[])]));
    assert_eq!(list[0].variant, Variant::Sdwa);
    let (pairs, rest) = spare_sgprs(&list).unwrap();
    assert!(!pairs.iter().any(|&p| p == 104) && !rest.iter().any(|&r| r == 104 || r == 105), "{pairs:?} {rest:?}");
}

#[test]
fn an_image_load_with_lwe_counts_its_status_dword() {
    let list = decoded(&asm(&[i("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 1), ("DIM", 1), ("UNORM", 1), ("LWE", 1)])]));
    assert_eq!(vgprs(&list), 12);
}

/// A branch over more code than `s_branch` reaches becomes the compiler's far jump, and
/// `s_getpc_b64` still gives the console's address.
#[test]
fn far_branches_and_code_addresses_survive_the_longer_code() {
    let mut list = vec![i("S_CBRANCH_SCC1", "ENC_SOPP", &[(TO, 20_002)]), i("S_GETPC_B64", "ENC_SOP1", &[("SDST", 8)])];
    list.extend((0..20_000).map(|_| i("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)])));
    list.extend([i("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)]), i("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 3), ("DATA", 2), ("SADDR", 0x7D)])]);
    list.extend([i("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 8)]), i("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 0)])]);
    list.extend([i("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 3), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 4)]), i("S_ENDPGM", "ENC_SOPP", &[])]);
    let code = asm(&list);
    let f = fold(&code, &cs64()).unwrap();
    assert!(text(&f.code)[..8].iter().any(|l| l.starts_with("s_setpc_b64")), "{:?}", &text(&f.code)[..8]);
    for scc in [false, true] {
        let mem = |code: &[u8], lanes: usize| {
            let mut m = Machine { lanes, s: [0; 128], scc, v: vec![[0; 256]; lanes] };
            m.s[126..].fill(u32::MAX);
            let mut mem = vec![7u32; 2];
            m.run(code, &mut HashMap::new(), &mut mem);
            mem
        };
        assert_eq!(mem(&f.code, 32), mem(&code, 64), "scc {scc}");
        assert_eq!(mem(&code, 64), if scc { [0, 0] } else { [1, 8] });
    }
}

#[test]
fn a_folded_loop_has_the_passes_of_the_console_threads() {
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let cs = CsInterface { threads: [8, 12, 1], user_sgprs: 4, tid_components: 3, ..Default::default() };
    let dis = |dxil: &[u8]| super::super::validate::disassemble(dxil).expect("disassemble");
    let (split, folded) = (dis(&kernel::translate_compute(&divergent_loop(), o, &cs).unwrap().dxil), dis(&kernel::translate_folded(&divergent_loop(), o, &cs, &[]).unwrap().dxil));
    let slot = format!("i32 {}, i32 undef", crate::gpu::recomp::IO_LOOP_BUDGET * 4);
    for text in [&split, &folded] {
        let after = text.split_once(&slot).expect("the dispatch's loop budget").1;
        let share = after.lines().find(|l| l.contains(" = udiv i32 %")).expect("a thread's share");
        assert!(share.ends_with(", 96"), "{share}");
    }
}

#[test]
fn the_folded_form_is_taken_for_a_split_program_and_has_no_exchange() {
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let (code, cs) = (cross_half(), cases()[1].0.clone());
    let split = kernel::translate_compute(&code, o, &cs).unwrap().dxil;
    ON_IN_TEST.with(|c| c.set(true));
    let folded = kernel::translate_compute(&code, o, &cs).unwrap().dxil;
    let native = kernel::translate_compute(&code, KernelOptions { split: false, ..o }, &cs).unwrap().dxil;
    // what folding does not cover keeps the split form
    let bpermute = program(vec![i("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 22), ("DATA0", 23)])], &[V + 6]);
    let kept = kernel::translate_compute(&bpermute, o, &cs).unwrap().dxil;
    ON_IN_TEST.with(|c| c.set(false));
    assert!(folded == kernel::translate_folded(&code, o, &cs, &[]).unwrap().dxil && folded != split);
    assert!(native == kernel::translate_compute(&code, KernelOptions { split: false, ..o }, &cs).unwrap().dxil);
    assert!(kept == kernel::translate_compute(&bpermute, o, &cs).unwrap().dxil);
    let dis = |dxil: &[u8]| super::super::validate::disassemble(dxil).expect("disassemble");
    let (s, f) = (dis(&split), dis(&folded));
    assert!(s.contains("atomicrmw") && s.contains("addrspace(3)"), "the split form's counters");
    assert!(!f.contains("atomicrmw") && !f.contains("cmpxchg") && !f.contains("addrspace(3)"), "{f}");
    assert!(f.contains("i32 32, i32 1, i32 1"), "64 console threads in one host wave of 32");
    for (what, code) in programs() {
        let k = kernel::translate_folded(&code, o, &cs, &[]).unwrap_or_else(|e| panic!("{what}: {e}"));
        super::super::validate::validate(&k.dxil).unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}

#[test]
fn a_folded_program_whose_compact_tables_pass_their_limit_keeps_the_split_form() {
    const COPIES: u64 = 57_344;
    let mut body = Vec::new();
    for c in 0..COPIES {
        body.push(i("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 20), ("VDST", 1), ("SADDR", 0x7D)]));
        body.push(i("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)]));
        body.push(i("S_CBRANCH_SCC1", "ENC_SOPP", &[(TO, 3 * c + 3)]));
    }
    let code = program(body, &[V + 1, 0]);
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let cs = cs64();
    let tables_fit = |code: &[u8], o: KernelOptions, cs: &CsInterface| {
        let cfg = super::super::cfg::Cfg::build(code).unwrap();
        let leaders = cfg.blocks.iter().filter_map(|b| b.insts.first().map(|&i| cfg.insts[i].pc)).collect();
        let lw = Lw::new(&cfg.insts, &leaders, o, &kernel::Entry::Compute(cs.clone()));
        super::super::compact::wanted_plan(&cfg, &lw, o.split).map(|p| super::super::compact::fits(&p))
    };
    let f = fold(&code, &cs).unwrap();
    assert_eq!(tables_fit(&code, o, &cs), Some(true), "the split form's tables");
    assert_eq!(tables_fit(&f.code, KernelOptions { wave64: false, split: false, ..o }, &f.cs), Some(false), "the folded form's tables");
    let e = kernel::translate_folded(&code, o, &cs, &[]).err().expect("the folded form refused");
    assert!(e.contains("compact tables"), "{e}");
}

/// How a pack's wave64 compute programs fare (`XCL_SAMPLE_RPF`): folded, or left to the split
/// form by the rewrite's reason or by the translation's of the folded code. Programs, and
/// distinct code among them.
#[test]
#[ignore]
fn wave64_fold_census() {
    use crate::gpu::recomp::{fssm_wave64, interface, Mode};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let Ok(path) = std::env::var("XCL_SAMPLE_RPF") else { return };
    let data = std::fs::read(path).unwrap();
    let records = crate::gpu::pack::scan(&data, 0x40);
    let counts: Mutex<BTreeMap<String, (usize, BTreeSet<u64>)>> = Mutex::new(BTreeMap::new());
    let next = AtomicUsize::new(0);
    let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) {
            s.spawn(|| loop {
                let Some(r) = records.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                let Some(blob) = crate::gpu::pack::inflate(&data, r) else { continue };
                let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
                for f in &sh.fssm {
                    let (Some(Mode::Compute(cs)), Some(p)) = (interface(&blob, &sh, f), f.programs.first()) else { continue };
                    let code = &f.data[p.offset..p.offset + p.len];
                    if !fssm_wave64(f, code) {
                        continue;
                    }
                    let why = match fold(code, &cs) {
                        Err(e) => e.to_string(),
                        Ok(_) => match kernel::translate_folded(code, o, &cs, &f.rodata(p)) {
                            Ok(_) => "folded".to_string(),
                            Err(e) => format!("folded, not translated: {}", e.lines().next().unwrap_or("").rsplit(": ").next().unwrap_or("")),
                        },
                    };
                    let mut c = counts.lock().unwrap();
                    let e = c.entry(why).or_default();
                    e.0 += 1;
                    e.1.insert(crate::gpu::shader::fnv64(code));
                }
            });
        }
    });
    for (why, (n, distinct)) in counts.into_inner().unwrap() {
        println!("{n:7} {:7}  {why}", distinct.len());
    }
}
