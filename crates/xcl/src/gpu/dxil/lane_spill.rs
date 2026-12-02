//! SGPR spill slots: a lane of a VGPR that `v_writelane` filled with a scalar and `v_readlane`
//! reads back. Every thread holds the scalar, so the read needs no other lane (in the split
//! form: no exchange).
use std::collections::{BTreeMap, BTreeSet};

use super::cfg::Cfg;
use crate::gpu::rdna2::{self, Decoded, Variant};

/// (VGPR, lane)
pub(super) type Slot = (u64, u64);

#[derive(Default)]
pub(super) struct Plan {
    /// `v_readlane`s (by pc) that take their slot's scalar
    pub reads: BTreeMap<u64, Slot>,
    /// `v_writelane`s (by pc) that keep their scalar for such a read
    pub stores: BTreeMap<u64, Slot>,
}

/// `XCL_SPILL_FORWARD=0` leaves every `v_readlane` a lane read.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_SPILL_FORWARD").map_or(true, |v| v.trim() != "0"))
}

fn lane(d: &Decoded, wave64: bool) -> Option<u64> {
    let l = rdna2::field_value(d.enc, &d.words, "SRC1").filter(|l| (128..=192).contains(l))?;
    Some((l - 128) & if wave64 { 63 } else { 31 })
}

fn store(d: &Decoded, wave64: bool) -> Option<Slot> {
    if d.inst.name != "V_WRITELANE_B32" || d.variant != Variant::Plain {
        return None;
    }
    let src = rdna2::field_value(d.enc, &d.words, "SRC0")?;
    if !matches!(src, 0..=105 | 128..=208 | 240..=248 | 255) {
        return None;
    }
    Some((rdna2::field_value(d.enc, &d.words, "VDST")?, lane(d, wave64)?))
}

fn read(d: &Decoded, wave64: bool) -> Option<Slot> {
    if d.inst.name != "V_READLANE_B32" || d.variant != Variant::Plain {
        return None;
    }
    let v = rdna2::field_value(d.enc, &d.words, "SRC0").filter(|&v| v >= 256)?;
    Some((v - 256, lane(d, wave64)?))
}

fn step(slots: &mut BTreeSet<Slot>, d: &Decoded, wave64: bool) {
    if let Some(slot) = store(d, wave64) {
        slots.insert(slot);
    } else if d.inst.name.contains("MOVREL") {
        slots.clear();
    } else {
        let (_, written) = rdna2::vgpr_uses(d);
        slots.retain(|s| !written.contains(&s.0));
    }
}

pub(super) fn plan(cfg: &Cfg, wave64: bool) -> Plan {
    let mut out: Vec<Option<BTreeSet<Slot>>> = vec![None; cfg.blocks.len()];
    let Some(&entry) = cfg.rpo.first() else { return Plan::default() };
    let at_entry = |b: usize, out: &[Option<BTreeSet<Slot>>]| -> BTreeSet<Slot> {
        if b == entry {
            return BTreeSet::new();
        }
        let mut known = cfg.blocks[b].preds.iter().filter_map(|&p| out[p].as_ref());
        let Some(first) = known.next() else { return BTreeSet::new() };
        known.fold(first.clone(), |a, o| a.intersection(o).copied().collect())
    };
    loop {
        let mut changed = false;
        for &b in &cfg.rpo {
            let mut slots = at_entry(b, &out);
            for &i in &cfg.blocks[b].insts {
                step(&mut slots, &cfg.insts[i], wave64);
            }
            if out[b].as_ref() != Some(&slots) {
                out[b] = Some(slots);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // a guest block can have several copies: a read forwards when every copy can
    let mut reads: BTreeMap<u64, Option<Slot>> = BTreeMap::new();
    for &b in &cfg.rpo {
        let mut slots = at_entry(b, &out);
        for &i in &cfg.blocks[b].insts {
            let d = &cfg.insts[i];
            if let Some(slot) = read(d, wave64) {
                let known = slots.contains(&slot).then_some(slot);
                reads.entry(d.pc).and_modify(|r| *r = r.and(known)).or_insert(known);
            }
            step(&mut slots, d, wave64);
        }
    }
    let reads: BTreeMap<u64, Slot> = reads.into_iter().filter_map(|(pc, s)| Some((pc, s?))).collect();
    let used: BTreeSet<Slot> = reads.values().copied().collect();
    let stores = cfg.insts.iter().filter_map(|d| Some((d.pc, store(d, wave64).filter(|s| used.contains(s))?))).collect();
    Plan { reads, stores }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ins(n: &str, enc: &str, operands: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(n, enc, operands, None).unwrap()
    }
    fn writelane(v: u64, s: u64, lane: u64) -> Vec<u8> {
        ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", v), ("SRC0", s), ("SRC1", 128 + lane)])
    }
    fn readlane(s: u64, v: u64, lane: u64) -> Vec<u8> {
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", s), ("SRC0", 256 + v), ("SRC1", 128 + lane)])
    }
    fn vmov(v: u64, src: u64) -> Vec<u8> {
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", v), ("SRC0", src)])
    }
    fn program(body: &[Vec<u8>]) -> Cfg {
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        Cfg::build(&code).unwrap()
    }
    fn forwarded(body: &[Vec<u8>]) -> Vec<Slot> {
        plan(&program(body), true).reads.into_values().collect()
    }

    #[test]
    fn a_readlane_of_a_spilled_scalar_is_forwarded() {
        let p = plan(&program(&[writelane(84, 6, 40), writelane(84, 7, 3), vmov(5, 84 + 256), readlane(0, 84, 40)]), true);
        assert_eq!(p.reads.values().copied().collect::<Vec<_>>(), [(84, 40)]);
        assert_eq!(p.stores.values().copied().collect::<Vec<_>>(), [(84, 40)]);
    }

    #[test]
    fn a_readlane_of_anything_else_is_not() {
        assert!(forwarded(&[readlane(0, 84, 2)]).is_empty(), "never written");
        assert!(forwarded(&[writelane(84, 6, 2), readlane(0, 84, 3)]).is_empty(), "another lane");
        assert!(forwarded(&[writelane(84, 6, 2), vmov(84, 128), readlane(0, 84, 2)]).is_empty(), "overwritten");
        let write_s8 = ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 84), ("SRC0", 7), ("SRC1", 8)]);
        assert!(forwarded(&[writelane(84, 6, 2), write_s8, readlane(0, 84, 2)]).is_empty(), "a lane from a register written since");
        let read_s8 = ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 256 + 84), ("SRC1", 8)]);
        assert!(forwarded(&[writelane(84, 6, 2), read_s8]).is_empty(), "the lane from a register");
        assert!(forwarded(&[writelane(84, 256 + 1, 2), readlane(0, 84, 2)]).is_empty(), "a vector source");
        assert_eq!(forwarded(&[writelane(84, 6, 40), readlane(0, 84, 8)]), [], "wave64 lane 40 is not lane 8");
        assert_eq!(plan(&program(&[writelane(84, 6, 40), readlane(0, 84, 8)]), false).reads.len(), 1, "in wave32 it is");
    }

    #[test]
    fn a_spill_on_one_path_only_is_not_forwarded() {
        let skip = |words| ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", words)]);
        assert!(forwarded(&[skip(2), writelane(84, 6, 2), readlane(0, 84, 2)]).is_empty());
        assert_eq!(forwarded(&[writelane(84, 6, 2), skip(1), vmov(5, 128), readlane(0, 84, 2)]), [(84, 2)]);
        assert!(forwarded(&[writelane(84, 6, 2), skip(1), vmov(84, 128), readlane(0, 84, 2)]).is_empty());
    }

    /// s6 = 42 into lane 40 of v9, s6 = 0, lane 40 of v9 into s10, s10 to every lane's dword
    fn spill_code(read_lane: u64) -> Vec<u8> {
        [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 170)]),
            writelane(9, 6, 40),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 128)]),
            readlane(10, 9, read_lane),
            vmov(4, 10),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat()
    }

    #[test]
    fn a_forwarded_readlane_exchanges_nothing_in_the_split_form() {
        use super::super::kernel::{self, KernelOptions};
        let cs = crate::gpu::recomp::CsInterface { threads: [64, 1, 1], tid_components: 1, ..Default::default() };
        let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        super::super::idioms::IDIOMS_IN_TEST.with(|c| c.set(Some(false)));
        let exchanges = |read_lane| {
            let k = kernel::translate_compute(&spill_code(read_lane), o, &cs).unwrap();
            super::super::validate::validate(&k.dxil).expect("valid DXIL");
            super::super::validate::disassemble(&k.dxil).map(|dis| dis.matches("call i32 @xcl.spin.wait(").count())
        };
        if let (Ok(forwarded), Ok(read)) = (exchanges(40), exchanges(41)) {
            assert!(forwarded < read, "{forwarded} exchanges with the spill forwarded, {read} with a lane read");
        }
    }

    #[test]
    fn gpu_a_forwarded_readlane_gives_the_spilled_scalar() {
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        for (wave64, threads) in [(true, 64), (false, 32)] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64, split: wave64, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&spill_code(40), o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (lane, &v) in mem[..threads as usize].iter().enumerate() {
                assert_eq!(v, 42, "lane {lane} of {threads}");
            }
        }
    }
}
