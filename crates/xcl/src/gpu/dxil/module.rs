//! A DXIL module in memory (an LLVM 3.7 module restricted to what DXIL uses)
//! and its serialisation to bitcode.
//!
//! The module holds one defined function (the entry point) plus declarations
//! (`dx.op.*` intrinsics). Values are symbolic while the module is built
//! ([`Value`]) and numbered when written, in LLVM's order: global variables,
//! functions, module-level constants, then the entry's instruction results.
//! All constants live at module level, which LLVM permits and keeps function
//! bodies simple.
//!
//! Record layouts follow LLVM 3.7's `LLVMBitCodes.h` / `BitcodeWriter.cpp`
//! (University of Illinois/NCSA licence), checked against DXC's own output.

use std::collections::HashMap;

use super::bitstream::{signed, AbbrevOp, BitWriter};

mod opt;
#[cfg(test)]
pub(crate) use opt::NO_SELECT_FOLD;
pub(super) mod split;

// ---------------------------------------------------------------- types

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Label,
    Metadata,
    Half,
    Float,
    Double,
    Int(u32),
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u64, Ty),
    Func(Ty, Vec<Ty>),
}

// --------------------------------------------------------------- values

/// A value: global variable, function, module constant or instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Value {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstDef {
    /// Sign-extended to 64 bits from the type's width.
    Int(Ty, i64),
    /// Raw IEEE bits of the type's width.
    Float(Ty, u64),
    Undef(Ty),
    Null(Ty),
    Aggregate(Ty, Vec<Value>),
    /// Packed `i32` constant array (`CST_CODE_DATA = 22`), avoiding per-element `CST_CODE_INTEGER`
    /// interning for large lookup tables (e.g. `compact.rs`).
    DataI32(Ty, Vec<u32>),
}

#[derive(Clone)]
struct FuncDecl {
    name: String,
    ty: Ty,
    attrs: FnAttrs,
    defined: bool,
    helper_body: Option<Box<HelperBody>>,
}

const BARRIER_ARRIVE: &str = "xcl.barrier.arrive";
const SPIN_WAIT: &str = "xcl.spin.wait";

/// An internal function with instructions in block order and a final value return.
/// Its SSA numbers count arguments first, then non-void instructions.
#[derive(Clone)]
struct HelperBody {
    blocks: usize,
    args: u32,
    instructions: Vec<InstDef>,
    result: Value,
}

/// Function attribute sets DXIL intrinsics use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FnAttrs {
    None,
    /// `nounwind readnone`
    ReadNone,
    /// `nounwind readonly`
    ReadOnly,
    /// `nounwind`
    NoUnwind,
    /// `noduplicate nounwind` (barriers)
    NoDuplicate,
}

impl FnAttrs {
    /// Index into the PARAMATTR table (+1; 0 = none).
    fn index(self) -> u64 {
        match self {
            FnAttrs::None => 0,
            FnAttrs::ReadNone => 1,
            FnAttrs::ReadOnly => 2,
            FnAttrs::NoUnwind => 3,
            FnAttrs::NoDuplicate => 4,
        }
    }
}

#[derive(Clone)]
struct GlobalDef {
    name: String,
    /// Value type (the global itself is a pointer to it).
    ty: Ty,
    ptr: Ty,
    addrspace: u32,
    init: Option<Value>,
    constant: bool,
    align: u32,
}

// --------------------------------------------------------- instructions

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    SRem = 6,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CastOp {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FPToUI = 3,
    FPToSI = 4,
    UIToFP = 5,
    SIToFP = 6,
    FPTrunc = 7,
    FPExt = 8,
    BitCast = 11,
}

/// Comparison predicates (LLVM `CmpInst::Predicate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pred {
    FFalse = 0,
    FOEq = 1,
    FOGt = 2,
    FOGe = 3,
    FOLt = 4,
    FOLe = 5,
    FONe = 6,
    FOrd = 7,
    FUno = 8,
    FUEq = 9,
    FUGt = 10,
    FUGe = 11,
    FULt = 12,
    FULe = 13,
    FUNe = 14,
    FTrue = 15,
    Eq = 32,
    Ne = 33,
    UGt = 34,
    UGe = 35,
    ULt = 36,
    ULe = 37,
    SGt = 38,
    SGe = 39,
    SLt = 40,
    SLe = 41,
}

/// LLVM atomicrmw operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RmwOp {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Nand = 4,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Op {
    Bin(BinOp, Value, Value, u64),
    Cast(CastOp, Value, Ty),
    Cmp(Pred, Value, Value),
    Select(Value, Value, Value),
    Extract(Value, u32),
    Call(u32, Vec<Value>),
    Phi(Vec<(Value, Block)>),
    Load(Value, u32),
    Store(Value, Value, u32),
    Gep(Value, Vec<Value>),
    AtomicRmw(RmwOp, Value, Value),
    CmpXchg(Value, Value, Value),
    /// allocated type, array size (an i32 constant), alignment
    Alloca(Ty, Value, u32),
    Br(Block),
    CondBr(Value, Block, Block),
    Switch(Value, Block, Vec<(Value, Block)>),
    Ret,
    Unreachable,
}

#[derive(Clone)]
struct InstDef {
    op: Op,
    ty: Ty,
}

// ------------------------------------------------------------- metadata

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Md(u32);

enum MdDef {
    Str(String),
    Val(Ty, Value),
    Node(Vec<Option<Md>>),
}

// --------------------------------------------------------------- module

/// Fast-math flags (LLVM 3.7 bitcode encoding).
pub mod fmf {
    pub const NONE: u64 = 0;
    pub const UNSAFE_ALGEBRA: u64 = 1;
    pub const NO_NANS: u64 = 2;
    pub const NO_INFS: u64 = 4;
    pub const NO_SIGNED_ZEROS: u64 = 8;
    pub const ALLOW_RECIPROCAL: u64 = 16;
    /// HLSL's default (`fast`).
    pub const FAST: u64 = 31;
}

/// An unguarded flat-heap load. Only its bounds test and descriptor index
/// change if the optimizer proves that `hi` is a zero-extended bit.
pub(super) struct FlatRead {
    pub hi: Value,
    pub test: u32,
    pub slot: u32,
    pub valid1: Value,
    pub slot1: Value,
}

pub struct Module {
    pub(super) flat_reads: Vec<FlatRead>,
    types: Vec<TypeDef>,
    type_ids: HashMap<TypeDef, Ty>,
    consts: Vec<ConstDef>,
    const_ids: HashMap<ConstDef, u32>,
    funcs: Vec<FuncDecl>,
    func_ids: HashMap<String, u32>,
    globals: Vec<GlobalDef>,
    insts: Vec<InstDef>,
    def_block: Vec<Block>,
    blocks: Vec<Vec<u32>>,
    preserve_block_boundary: Vec<bool>,
    pub(super) has_spin_exchange: bool,
    cur: Block,
    insert_before_term: bool,
    md: Vec<MdDef>,
    named_md: Vec<(String, Vec<Md>)>,
    md_strings: HashMap<String, Md>,
    /// The first misuse of the builder (see [`Module::error`]); later ones are dropped.
    error: std::cell::RefCell<Option<String>>,
}

impl Default for Module {
    fn default() -> Self {
        Self::new()
    }
}


impl Module {
    pub fn new() -> Self {
        Module {
            types: Vec::new(),
            type_ids: HashMap::new(),
            consts: Vec::new(),
            const_ids: HashMap::new(),
            funcs: Vec::new(),
            func_ids: HashMap::new(),
            globals: Vec::new(),
            insts: Vec::new(),
            def_block: Vec::new(),
            blocks: vec![Vec::new()],
            preserve_block_boundary: vec![false],
            flat_reads: Vec::new(),
            has_spin_exchange: false,
            cur: Block(0),
            insert_before_term: false,
            md: Vec::new(),
            named_md: Vec::new(),
            md_strings: HashMap::new(),
            error: std::cell::RefCell::new(None),
        }
    }

    // ---- errors

    /// Records a misuse of the builder (the first one is kept). The builder carries on with a
    /// placeholder so callers need no error paths; [`Module::try_to_bitcode`] (and the
    /// `Shader::try_finish*` methods) then fail with this message instead of emitting.
    pub fn fail(&self, msg: impl Into<String>) {
        let mut e = self.error.borrow_mut();
        if e.is_none() {
            *e = Some(msg.into());
        }
    }
    /// The first recorded builder error, if any.
    pub fn error(&self) -> Option<String> {
        self.error.borrow().clone()
    }

    // ---- types

    fn ty(&mut self, t: TypeDef) -> Ty {
        if let Some(&id) = self.type_ids.get(&t) {
            return id;
        }
        let id = Ty(self.types.len() as u32);
        self.types.push(t.clone());
        self.type_ids.insert(t, id);
        id
    }
    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub fn label(&mut self) -> Ty {
        self.ty(TypeDef::Label)
    }
    pub fn metadata(&mut self) -> Ty {
        self.ty(TypeDef::Metadata)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn i1(&mut self) -> Ty {
        self.int(1)
    }
    pub fn i8(&mut self) -> Ty {
        self.int(8)
    }
    pub fn i32(&mut self) -> Ty {
        self.int(32)
    }
    pub fn i64(&mut self) -> Ty {
        self.int(64)
    }
    pub fn f16(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn f32(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn f64(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, pointee: Ty, addrspace: u32) -> Ty {
        self.ty(TypeDef::Ptr(pointee, addrspace))
    }
    pub fn array(&mut self, n: u64, elem: Ty) -> Ty {
        self.ty(TypeDef::Array(n, elem))
    }
    pub fn named_struct(&mut self, name: &str, elems: &[Ty]) -> Ty {
        self.ty(TypeDef::Struct(Some(name.to_string()), elems.to_vec()))
    }
    pub fn func_ty(&mut self, ret: Ty, params: &[Ty]) -> Ty {
        self.ty(TypeDef::Func(ret, params.to_vec()))
    }

    pub fn is_float(&self, t: Ty) -> bool {
        matches!(self.types[t.0 as usize], TypeDef::Half | TypeDef::Float | TypeDef::Double)
    }
    pub fn int_width(&self, t: Ty) -> Option<u32> {
        match self.types[t.0 as usize] {
            TypeDef::Int(w) => Some(w),
            _ => None,
        }
    }
    fn struct_elem(&mut self, t: Ty, i: u32) -> Ty {
        let r = match &self.types[t.0 as usize] {
            TypeDef::Struct(_, e) => e.get(i as usize).copied(),
            TypeDef::Array(_, e) => Some(*e),
            _ => None,
        };
        r.unwrap_or_else(|| {
            self.fail(format!("extractvalue {i} from {:?}", self.types[t.0 as usize]));
            self.i32()
        })
    }
    fn pointee_of(&self, t: Ty) -> Option<(Ty, u32)> {
        match self.types[t.0 as usize] {
            TypeDef::Ptr(p, a) => Some((p, a)),
            _ => None,
        }
    }
    fn pointee(&mut self, t: Ty) -> (Ty, u32) {
        self.pointee_of(t).unwrap_or_else(|| {
            self.fail(format!("not a pointer: {:?}", self.types[t.0 as usize]));
            (self.i32(), 0)
        })
    }

    // ---- constants

    fn constant(&mut self, c: ConstDef) -> Value {
        if let Some(&id) = self.const_ids.get(&c) {
            return Value::Const(id);
        }
        let id = self.consts.len() as u32;
        self.consts.push(c.clone());
        self.const_ids.insert(c, id);
        Value::Const(id)
    }
    /// An integer constant; `v` is truncated / sign-extended to the type's width.
    pub fn const_int(&mut self, ty: Ty, v: u64) -> Value {
        let w = self.int_width(ty).unwrap_or_else(|| {
            self.fail(format!("const_int of {:?}", self.types[ty.0 as usize]));
            64
        });
        let sext = if w >= 64 { v as i64 } else { ((v << (64 - w)) as i64) >> (64 - w) };
        self.constant(ConstDef::Int(ty, sext))
    }
    pub fn i32c(&mut self, v: u32) -> Value {
        let t = self.i32();
        self.const_int(t, v as u64)
    }
    pub fn i8c(&mut self, v: u8) -> Value {
        let t = self.i8();
        self.const_int(t, v as u64)
    }
    pub fn i1c(&mut self, v: bool) -> Value {
        let t = self.i1();
        self.const_int(t, v as u64)
    }
    pub fn f32c(&mut self, bits: u32) -> Value {
        let t = self.f32();
        self.constant(ConstDef::Float(t, bits as u64))
    }
    /// A floating-point constant of a half / float / double type from raw bits.
    /// Bits above the type's width are ignored (as LLVM's reader truncates
    /// them), so equal constants intern to one value.
    pub fn const_float(&mut self, ty: Ty, bits: u64) -> Value {
        let bits = match self.types[ty.0 as usize] {
            TypeDef::Half => bits & 0xFFFF,
            TypeDef::Float => bits & 0xFFFF_FFFF,
            TypeDef::Double => bits,
            ref other => {
                self.fail(format!("const_float of {other:?}"));
                bits
            }
        };
        self.constant(ConstDef::Float(ty, bits))
    }
    pub fn undef(&mut self, ty: Ty) -> Value {
        self.constant(ConstDef::Undef(ty))
    }
    pub fn null(&mut self, ty: Ty) -> Value {
        self.constant(ConstDef::Null(ty))
    }
    pub fn aggregate(&mut self, ty: Ty, elems: &[Value]) -> Value {
        self.constant(ConstDef::Aggregate(ty, elems.to_vec()))
    }

    /// Packed `[N x i32]` constant data array (`CST_CODE_DATA`), avoiding interning each element.
    pub fn const_data_i32(&mut self, words: &[u32]) -> Value {
        let i32 = self.i32();
        let at = self.array(words.len() as u64, i32);
        if words.is_empty() {
            return self.null(at);
        }
        self.constant(ConstDef::DataI32(at, words.to_vec()))
    }

    // ---- functions and globals

    /// Declares (or finds) a function by name.
    pub fn declare(&mut self, name: &str, ty: Ty, attrs: FnAttrs) -> u32 {
        if let Some(&f) = self.func_ids.get(name) {
            if self.funcs[f as usize].ty != ty {
                self.fail(format!("function {name} redeclared with another type"));
            }
            return f;
        }
        let f = self.funcs.len() as u32;
        self.funcs.push(FuncDecl { name: name.to_string(), ty, attrs, defined: false, helper_body: None });
        self.func_ids.insert(name.to_string(), f);
        f
    }

    /// Declares the entry point `void name()`; its body is built with the
    /// instruction methods.
    pub fn define_entry(&mut self, name: &str) -> u32 {
        let v = self.void();
        let ty = self.func_ty(v, &[]);
        let f = self.declare(name, ty, FnAttrs::None);
        if self.funcs.iter().any(|f| f.defined) {
            self.fail(format!("a second defined function ({name})"));
        }
        self.funcs[f as usize].defined = true;
        f
    }

    /// Participating lanes fence their exchange stores, elect one lane to signal and
    /// poll the partner, all of them going round the polling loop with it, and fence
    /// before loading the peer slots.
    /// Failure stays latched in the sign bit. Otherwise a missing partner returns zero and a successful exchange returns one.
    pub(super) fn spin_wait(&mut self, own: Value, other: Value, epoch: Value, partners: Value, prior: Value) -> Value {
        let f = if let Some(&f) = self.func_ids.get(SPIN_WAIT) {
            f
        } else {
            let ptr = self.type_of(own);
            let word = self.i32();
            let bit = self.i1();
            let void = self.void();
            let pair = self.ty(TypeDef::Struct(None, vec![word, bit]));
            let ty = self.func_ty(word, &[ptr, ptr, word, word, word]);
            let f = self.declare(SPIN_WAIT, ty, FnAttrs::NoDuplicate);
            let barrier_ty = self.func_ty(void, &[word, word]);
            let fence = self.declare("dx.op.barrier", barrier_ty, FnAttrs::NoDuplicate);
            let first_ty = self.func_ty(bit, &[word]);
            let first = self.declare("dx.op.waveIsFirstLane", first_ty, FnAttrs::NoUnwind);
            let ballot_ty = self.func_ty(word, &[word, bit]);
            let count = self.declare("dx.op.waveAllOp", ballot_ty, FnAttrs::NoUnwind);
            let read_ty = self.func_ty(word, &[word, word]);
            let read = self.declare("dx.op.waveReadLaneFirst.i32", read_ty, FnAttrs::NoUnwind);
            let fence_args = vec![self.i32c(80), self.i32c(super::ops::barrier::TGSM_FENCE)];
            let first_op = self.i32c(110);
            let count_op = self.i32c(135);
            let read_op = self.i32c(118);
            let yes = self.i1c(true);
            let [own, other, epoch, partners, prior] = [0, 1, 2, 3, 4].map(Value::Inst);
            // Every participating lane runs the polling loop and takes each branch together: the
            // values that decide one are read from the first lane (`waveReadLaneFirst`), and only
            // the arrival add, the counter load and the timeout CAS are that lane's alone. A form
            // in which the other lanes skip straight to the end counts on them waiting there for
            // the polling lane before they load the peer's slots; NVIDIA's compiler does not keep
            // that once the loop is written into the caller. The loop is a plain while loop (one
            // back edge, one exit; the outcome is selected, not branched to): dxil-spirv's
            // structurizer leaves a loop with several exits and selections inside spinning.
            let [outer, participating_lanes, signal, signalled, poll, load, loaded, cas, after, exit, end] =
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(Block);
            let zero = self.i32c(0);
            let one = self.i32c(1);
            let fail = self.i32c(0x8000_0000);
            let limit = self.i32c(1 << 20);
            let mut instructions = Vec::new();
            let mut next = 5;
            let mut emit = |ty, op| {
                let value = Value::Inst(next);
                if ty != void { next += 1; }
                instructions.push(InstDef { ty, op });
                value
            };
            let alive = emit(bit, Op::Cmp(Pred::SGe, prior, zero));
            let present = emit(bit, Op::Cmp(Pred::Ne, partners, zero));
            let participating = emit(bit, Op::Bin(BinOp::And, alive, present, 0));
            let skipped = emit(word, Op::Select(alive, zero, prior));
            emit(void, Op::CondBr(participating, participating_lanes, end));
            let need = emit(word, Op::Bin(BinOp::Mul, epoch, partners, 0));
            emit(void, Op::Call(fence, fence_args.clone()));
            let lanes = emit(word, Op::Call(count, vec![count_op, yes]));
            let first = emit(bit, Op::Call(first, vec![first_op]));
            emit(void, Op::CondBr(first, signal, signalled));

            // One lane signals the arrival of all.
            let added = emit(word, Op::AtomicRmw(RmwOp::Add, own, lanes));
            emit(void, Op::Br(signalled));
            let old = emit(word, Op::Phi(vec![(added, signal), (zero, participating_lanes)]));
            let old = emit(word, Op::Call(read, vec![read_op, old]));
            // Either counter reaching its high bit invalidates the exchange.
            let after_add = emit(word, Op::Bin(BinOp::Add, old, lanes, 0));
            let bounds = emit(word, Op::Bin(BinOp::Or, old, after_add, 0));
            let bounds = emit(word, Op::Bin(BinOp::Or, bounds, need, 0));
            let bad = emit(bit, Op::Cmp(Pred::SLt, bounds, zero));
            emit(void, Op::CondBr(bad, exit, poll));

            // Each pass: one lane loads the peer's counter, all read it.
            let n = emit(word, Op::Phi(Vec::new()));
            emit(void, Op::CondBr(first, load, loaded));
            let polled = emit(word, Op::AtomicRmw(RmwOp::Add, other, zero));
            emit(void, Op::Br(loaded));
            let seen = emit(word, Op::Phi(vec![(polled, load), (zero, poll)]));
            let c = emit(word, Op::Call(read, vec![read_op, seen]));
            let failed = emit(bit, Op::Cmp(Pred::SLt, c, zero));
            let done = emit(bit, Op::Cmp(Pred::UGe, c, need));
            let n1 = emit(word, Op::Bin(BinOp::Add, n, one, 0));
            let out = emit(bit, Op::Cmp(Pred::UGe, n1, limit));
            // Past the budget, publish failure only if the peer has not advanced (one lane's CAS).
            let settled = emit(bit, Op::Bin(BinOp::Or, failed, done, 0));
            let open = emit(bit, Op::Bin(BinOp::Xor, settled, yes, 0));
            let timed_out = emit(bit, Op::Bin(BinOp::And, out, open, 0));
            let mark = emit(bit, Op::Bin(BinOp::And, timed_out, first, 0));
            let failure = emit(word, Op::Bin(BinOp::Or, c, fail, 0));
            emit(void, Op::CondBr(mark, cas, after));
            let exchanged = emit(pair, Op::CmpXchg(other, c, failure));
            let swapped = emit(word, Op::Extract(exchanged, 0));
            emit(void, Op::Br(after));
            let actual = emit(word, Op::Phi(vec![(swapped, cas), (zero, loaded)]));
            let actual = emit(word, Op::Call(read, vec![read_op, actual]));
            let marked_partner = emit(bit, Op::Cmp(Pred::Eq, actual, c));
            let already_failed = emit(bit, Op::Cmp(Pred::SLt, actual, zero));
            let lost = emit(bit, Op::Bin(BinOp::Or, marked_partner, already_failed, 0));
            let raced_done = emit(bit, Op::Cmp(Pred::UGe, actual, need));
            let timeout_fail = emit(bit, Op::Bin(BinOp::And, timed_out, lost, 0));
            let won = emit(bit, Op::Bin(BinOp::Xor, lost, yes, 0));
            let timeout_ok = emit(bit, Op::Bin(BinOp::And, timed_out, won, 0));
            let timeout_ok = emit(bit, Op::Bin(BinOp::And, timeout_ok, raced_done, 0));
            let fails = emit(bit, Op::Bin(BinOp::Or, failed, timeout_fail, 0));
            // (a failed counter is negative, so also `>= need` unsigned: failure goes first)
            let intact = emit(bit, Op::Bin(BinOp::Xor, failed, yes, 0));
            let met = emit(bit, Op::Bin(BinOp::And, done, intact, 0));
            let succeeds = emit(bit, Op::Bin(BinOp::Or, met, timeout_ok, 0));
            let stop = emit(bit, Op::Bin(BinOp::Or, fails, succeeds, 0));
            let outcome = emit(word, Op::Select(succeeds, one, fail));
            emit(void, Op::CondBr(stop, exit, poll));

            let result = emit(word, Op::Phi(vec![(fail, signalled), (outcome, after)]));
            emit(void, Op::Call(fence, fence_args));
            emit(void, Op::Br(end));
            let result = emit(word, Op::Phi(vec![(skipped, outer), (result, exit)]));
            // Close the polling phi now that its back edge has an SSA number.
            let poll_count = instructions.iter_mut().find(|i| matches!(&i.op, Op::Phi(v) if v.is_empty())).unwrap();
            poll_count.op = Op::Phi(vec![(zero, signalled), (n1, after)]);
            self.funcs[f as usize].helper_body = Some(Box::new(HelperBody { args: 5, blocks: 11, instructions, result }));
            f
        };
        self.call(f, &[own, other, epoch, partners, prior])
    }

    /// Signal one hardware wave's arrival and wait for its barrier generation to advance.
    pub(super) fn barrier_arrive(&mut self, alive: Value, state: Value) -> Value {
        if let Some(&f) = self.func_ids.get(BARRIER_ARRIVE) { return self.call(f, &[alive, state]); }
        let word = self.i32();
        let ptr = self.ptr(word, 3);
        let bit = self.i1();
        let void = self.void();
        let pair = self.ty(TypeDef::Struct(None, vec![word, bit]));
        let ty = self.func_ty(word, &[ptr, ptr]);
        let f = self.declare(BARRIER_ARRIVE, ty, FnAttrs::NoDuplicate);
        let [zero, one, shift, arrived_mask, generation_step, limit, neg1] =
            [0, 1, 12, 0xfff, 0x1000, 1 << 20, u32::MAX].map(|v| self.i32c(v));
        let [entry, poll, check, release, retry, timeout, done] = [0, 1, 2, 3, 4, 5, 6].map(Block);
        let mut instructions = Vec::new();
        let mut next = 2;
        let mut emit = |ty, op| {
            let value = Value::Inst(next);
            if ty != void { next += 1; }
            instructions.push(InstDef { ty, op });
            value
        };
        let alive_ptr = Value::Inst(0);
        let state_ptr = Value::Inst(1);
        let old = emit(word, Op::AtomicRmw(RmwOp::Add, state_ptr, one));
        let gen = emit(word, Op::Bin(BinOp::LShr, old, shift, 0));
        let base = emit(word, Op::Bin(BinOp::Shl, gen, shift, 0));
        let new_state = emit(word, Op::Bin(BinOp::Add, base, generation_step, 0));
        emit(void, Op::Br(poll));

        let n = emit(word, Op::Phi(Vec::new()));
        let state_now = emit(word, Op::AtomicRmw(RmwOp::Add, state_ptr, zero));
        let now_gen = emit(word, Op::Bin(BinOp::LShr, state_now, shift, 0));
        let advanced = emit(bit, Op::Cmp(Pred::Ne, now_gen, gen));
        emit(void, Op::CondBr(advanced, done, check));

        let remaining = emit(word, Op::AtomicRmw(RmwOp::Add, alive_ptr, zero));
        let none = emit(bit, Op::Cmp(Pred::SLe, remaining, zero));
        let arrived = emit(word, Op::Bin(BinOp::And, state_now, arrived_mask, 0));
        let ready = emit(bit, Op::Cmp(Pred::UGe, arrived, remaining));
        let release_now = emit(bit, Op::Bin(BinOp::Or, none, ready, 0));
        emit(void, Op::CondBr(release_now, release, retry));

        let cas = emit(pair, Op::CmpXchg(state_ptr, state_now, new_state));
        let actual = emit(word, Op::Extract(cas, 0));
        let won = emit(bit, Op::Cmp(Pred::Eq, actual, state_now));
        emit(void, Op::CondBr(won, done, retry));

        let exhausted = emit(bit, Op::Cmp(Pred::UGe, n, limit));
        let n1 = emit(word, Op::Bin(BinOp::Add, n, one, 0));
        emit(void, Op::CondBr(exhausted, timeout, poll));

        emit(word, Op::AtomicRmw(RmwOp::Add, alive_ptr, neg1));
        emit(pair, Op::CmpXchg(state_ptr, state_now, new_state));
        emit(void, Op::Br(done));
        let result = emit(word, Op::Phi(vec![(one, poll), (one, release), (zero, timeout)]));
        let count = instructions.iter_mut().find(|i| matches!(&i.op, Op::Phi(v) if v.is_empty())).unwrap();
        count.op = Op::Phi(vec![(zero, entry), (n1, retry)]);
        self.funcs[f as usize].helper_body = Some(Box::new(HelperBody { args: 2, blocks: 7, instructions, result }));
        self.call(f, &[alive, state])
    }

    /// Copies the body of every helper (`xcl.spin.wait`, `xcl.barrier.arrive`) into its
    /// callers, so the written module has one function, as DXC writes a shader. Consumers of
    /// DXIL other than DXC's validator need not take calls to internal functions in a non-library
    /// shader: vkd3d-proton's dxil-spirv aborts the process on one (a compute PSO under Wine).
    /// Runs on the finished module, after optimisation and dispatch-chain planning, which count
    /// on a rendezvous being one indivisible call.
    pub(super) fn inline_helpers(&mut self) {
        // One pass over the blocks: a call cuts its block, and the rest of it (the new tail block,
        // appended) is scanned when the pass reaches it. The calls' results are replaced at the
        // end, in one walk (a later call may take an earlier one's result as an argument).
        let mut results = HashMap::new();
        let mut b = 0;
        while b < self.blocks.len() {
            let site = self.blocks[b].iter().position(|&i| matches!(&self.insts[i as usize].op,
                Op::Call(f, _) if self.funcs[*f as usize].helper_body.is_some()));
            if let Some(k) = site {
                let (call, result) = self.inline_call(b, k);
                results.insert(Value::Inst(call), result);
            }
            b += 1;
        }
        self.replace_uses(&results);
        for f in &mut self.funcs {
            f.helper_body = None;
        }
    }

    /// Inlines the helper call at `self.blocks[b][k]`: the block is cut there, the helper's
    /// blocks follow it, and the rest of the block goes on after the helper's last block.
    /// Returns the call and the value that replaces its result.
    fn inline_call(&mut self, b: usize, k: usize) -> (u32, Value) {
        let call = self.blocks[b][k];
        let Op::Call(f, args) = self.insts[call as usize].op.clone() else { unreachable!() };
        let body = (**self.funcs[f as usize].helper_body.as_ref().unwrap()).clone();
        let base = self.blocks.len() as u32;
        let tail = Block(base + body.blocks as u32);
        for _ in 0..=body.blocks {
            self.new_block();
        }
        // the helper's numbering (arguments, then non-void instructions in order) -> values here
        let mut local: Vec<Value> = args.clone();
        let first = self.insts.len() as u32;
        for (n, inst) in body.instructions.iter().enumerate() {
            if !self.is_void(inst.ty) {
                local.push(Value::Inst(first + n as u32));
            }
        }
        let map = |v: Value| match v {
            Value::Inst(i) => local[i as usize],
            v => v,
        };
        let block = |t: Block| Block(base + t.0);
        let mut cur = base;
        for inst in &body.instructions {
            let mut op = inst.op.clone();
            op.map_operands(map);
            match &mut op {
                Op::Br(t) => *t = block(*t),
                Op::CondBr(_, t, e) => {
                    *t = block(*t);
                    *e = block(*e);
                }
                Op::Switch(_, d, cases) => {
                    *d = block(*d);
                    cases.iter_mut().for_each(|c| c.1 = block(c.1));
                }
                Op::Phi(inc) => inc.iter_mut().for_each(|p| p.1 = block(p.1)),
                _ => {}
            }
            let terminates = matches!(op, Op::Br(_) | Op::CondBr(..) | Op::Switch(..) | Op::Ret | Op::Unreachable);
            let id = self.insts.len() as u32;
            self.insts.push(InstDef { op, ty: inst.ty });
            self.def_block.push(Block(cur));
            self.blocks[cur as usize].push(id);
            if terminates {
                cur += 1;
            }
        }
        // the helper's last block returns its result: here it goes on in `tail`
        debug_assert_eq!(cur, base + body.blocks as u32 - 1);
        let id = self.insts.len() as u32;
        let void = self.void();
        self.insts.push(InstDef { op: Op::Br(tail), ty: void });
        self.def_block.push(Block(cur));
        self.blocks[cur as usize].push(id);

        // the rest of the cut block, with its terminator, moves to `tail`
        let rest = self.blocks[b].split_off(k + 1);
        self.blocks[b].pop();
        for &i in &rest {
            self.def_block[i as usize] = tail;
        }
        self.blocks[tail.0 as usize] = rest;
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op: Op::Br(Block(base)), ty: void });
        self.def_block.push(Block(b as u32));
        self.blocks[b].push(id);
        // phis of the old block's successors now come from `tail`
        for s in self.successors(tail.0 as usize) {
            for &i in &self.blocks[s.0 as usize] {
                let Op::Phi(inc) = &mut self.insts[i as usize].op else { break };
                inc.iter_mut().filter(|p| p.1 == Block(b as u32)).for_each(|p| p.1 = tail);
            }
        }
        (call, map(body.result))
    }

    pub fn func_value(&self, f: u32) -> Value {
        Value::Func(f)
    }

    /// A global variable (e.g. thread-group shared memory in address space 3).
    pub fn global(&mut self, name: &str, ty: Ty, addrspace: u32, init: Option<Value>, constant: bool, align: u32) -> Value {
        let ptr = self.ptr(ty, addrspace);
        let id = self.globals.len() as u32;
        self.globals.push(GlobalDef { name: name.to_string(), ty, ptr, addrspace, init, constant, align });
        Value::Global(id)
    }

    pub fn type_of(&mut self, v: Value) -> Ty {
        match v {
            Value::Global(g) => self.globals[g as usize].ptr,
            Value::Func(f) => {
                let t = self.funcs[f as usize].ty;
                self.ptr(t, 0)
            }
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Int(t, _)
                | ConstDef::Float(t, _)
                | ConstDef::Undef(t)
                | ConstDef::Null(t)
                | ConstDef::Aggregate(t, _)
                | ConstDef::DataI32(t, _) => *t,
            },
            Value::Inst(i) => self.insts[i as usize].ty,
        }
    }

    // ---- blocks

    pub fn new_block(&mut self) -> Block {
        self.blocks.push(Vec::new());
        self.preserve_block_boundary.push(false);
        Block(self.blocks.len() as u32 - 1)
    }
    /// Prevents CFG simplification from merging this block into its predecessor.
    pub fn preserve_block_boundary(&mut self, b: Block) {
        self.preserve_block_boundary[b.0 as usize] = true;
    }
    pub fn entry_block(&self) -> Block {
        Block(0)
    }
    pub fn set_block(&mut self, b: Block) {
        self.cur = b;
    }
    pub fn current_block(&self) -> Block {
        self.cur
    }
    /// Block where `v` is defined (entry block for constants, globals and functions).
    pub fn def_block(&self, v: Value) -> Option<Block> {
        match v {
            Value::Inst(i) => {
                let b = self.def_block[i as usize];
                (b.0 < self.blocks.len() as u32).then_some(b)
            }
            _ => Some(Block(0)),
        }
    }
    /// When enabled, emitting into an already-terminated block inserts immediately
    /// before its terminator (used for hoisting pure computations to a value's
    /// defining block). Returns the previous setting.
    pub fn set_insert_before_term(&mut self, on: bool) -> bool {
        let prev = self.insert_before_term;
        self.insert_before_term = on;
        prev
    }
    /// Whether the current block already ends in a terminator.
    pub fn terminated(&self) -> bool {
        self.blocks[self.cur.0 as usize].last().is_some_and(|&i| {
            matches!(self.insts[i as usize].op, Op::Br(_) | Op::CondBr(..) | Op::Switch(..) | Op::Ret | Op::Unreachable)
        })
    }

    fn push(&mut self, op: Op, ty: Ty) -> Value {
        let terminated = self.terminated();
        if terminated && !self.insert_before_term {
            self.fail(format!("instruction after a terminator in block {:?}", self.cur));
        }
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op, ty });
        self.def_block.push(self.cur);
        let list = &mut self.blocks[self.cur.0 as usize];
        if terminated && self.insert_before_term {
            let at = list.len() - 1;
            list.insert(at, id);
        } else {
            list.push(id);
        }
        Value::Inst(id)
    }

    // ---- instructions

    pub fn bin(&mut self, op: BinOp, a: Value, b: Value) -> Value {
        let t = self.type_of(a);
        debug_assert_eq!(t, self.type_of(b), "binop operand types differ");
        self.push(Op::Bin(op, a, b, 0), t)
    }
    /// Floating-point binop (`Add` = fadd, `Sub` = fsub, `Mul` = fmul,
    /// `SDiv` = fdiv, `SRem` = frem — the bitcode reader rejects `UDiv` /
    /// `URem` on floats) with fast-math flags.
    pub fn fbin(&mut self, op: BinOp, a: Value, b: Value, flags: u64) -> Value {
        let t = self.type_of(a);
        debug_assert!(self.is_float(t));
        self.push(Op::Bin(op, a, b, flags), t)
    }
    /// Integer binop with `nuw` (1) / `nsw` (2) / `exact` (1) flags.
    pub fn bin_flags(&mut self, op: BinOp, a: Value, b: Value, flags: u64) -> Value {
        let t = self.type_of(a);
        self.push(Op::Bin(op, a, b, flags), t)
    }
    pub fn cast(&mut self, op: CastOp, v: Value, to: Ty) -> Value {
        let v = if op == CastOp::SExt
            && self.int_width(to) == Some(64)
            && self.type_ids.get(&TypeDef::Int(1)).copied().is_some_and(|i1| self.type_of(v) == i1)
        {
            // Direct i1 -> i64 sign extension loses the high word on the RX 6800M.
            let i32 = self.i32();
            self.push(Op::Cast(CastOp::SExt, v, i32), i32)
        } else {
            v
        };
        self.push(Op::Cast(op, v, to), to)
    }
    fn zero_extended_bit(&self, v: Value) -> Option<Value> {
        let Value::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Cast(CastOp::ZExt, bit, _) if self.int_width(self.value_ty(bit)) == Some(1) => Some(bit),
            _ => None,
        }
    }

    pub fn bitcast(&mut self, v: Value, to: Ty) -> Value {
        if self.type_of(v) == to {
            return v;
        }
        self.cast(CastOp::BitCast, v, to)
    }
    pub fn cmp(&mut self, p: Pred, a: Value, b: Value) -> Value {
        let t = self.i1();
        self.push(Op::Cmp(p, a, b), t)
    }
    pub fn select(&mut self, c: Value, t: Value, f: Value) -> Value {
        let ty = self.type_of(t);
        self.push(Op::Select(c, t, f), ty)
    }
    pub fn extract(&mut self, agg: Value, idx: u32) -> Value {
        let at = self.type_of(agg);
        let t = self.struct_elem(at, idx);
        self.push(Op::Extract(agg, idx), t)
    }
    pub fn call(&mut self, f: u32, args: &[Value]) -> Value {
        let ret = match &self.types[self.funcs[f as usize].ty.0 as usize] {
            TypeDef::Func(r, p) => {
                let r = *r;
                if p.len() != args.len() {
                    self.fail(format!("call to {} with {} arguments", self.funcs[f as usize].name, args.len()));
                }
                r
            }
            _ => {
                self.fail(format!("call to {}, not a function type", self.funcs[f as usize].name));
                self.void()
            }
        };
        self.push(Op::Call(f, args.to_vec()), ret)
    }
    /// A phi of type `ty`; incoming edges are added with [`Module::add_incoming`].
    pub fn phi(&mut self, ty: Ty) -> Value {
        // Phis must lead their block.
        debug_assert!(self.blocks[self.cur.0 as usize].iter().all(|&i| matches!(self.insts[i as usize].op, Op::Phi(_))));
        self.push(Op::Phi(Vec::new()), ty)
    }
    /// A phi of type `ty` placed after the existing phis of block `b`, whatever
    /// the current block is and whether `b` already holds other instructions
    /// (on-the-fly SSA construction creates phis in blocks already filled).
    pub fn phi_at(&mut self, b: Block, ty: Ty) -> Value {
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op: Op::Phi(Vec::new()), ty });
        self.def_block.push(b);
        let list = &mut self.blocks[b.0 as usize];
        let at = list.iter().position(|&i| !matches!(self.insts[i as usize].op, Op::Phi(_))).unwrap_or(list.len());
        list.insert(at, id);
        Value::Inst(id)
    }
    /// A phi of type `ty` not yet in any block (place it with [`Module::place_phi`];
    /// one never placed is simply not written).
    pub fn detached_phi(&mut self, ty: Ty) -> Value {
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op: Op::Phi(Vec::new()), ty });
        self.def_block.push(Block(u32::MAX));
        Value::Inst(id)
    }
    /// Puts a [`Module::detached_phi`] after the existing phis of block `b`.
    pub fn place_phi(&mut self, b: Block, phi: Value) {
        let Value::Inst(id) = phi else { panic!("not a phi") };
        self.def_block[id as usize] = b;
        let list = &mut self.blocks[b.0 as usize];
        let at = list.iter().position(|&i| !matches!(self.insts[i as usize].op, Op::Phi(_))).unwrap_or(list.len());
        list.insert(at, id);
    }
    /// Number of incoming edges a phi has so far.
    pub fn phi_incoming(&self, phi: Value) -> Vec<(Value, Block)> {
        let Value::Inst(i) = phi else { return Vec::new() };
        match &self.insts[i as usize].op {
            Op::Phi(list) => list.clone(),
            _ => Vec::new(),
        }
    }
    pub fn add_incoming(&mut self, phi: Value, v: Value, from: Block) {
        if let Value::Inst(i) = phi {
            if let Op::Phi(list) = &mut self.insts[i as usize].op {
                list.push((v, from));
                return;
            }
        }
        self.fail(format!("add_incoming to a non-phi {phi:?}"));
    }
    pub fn load(&mut self, ptr: Value, align: u32) -> Value {
        let pt = self.type_of(ptr);
        let (t, _) = self.pointee(pt);
        self.push(Op::Load(ptr, align), t)
    }
    pub fn store(&mut self, ptr: Value, v: Value, align: u32) {
        let t = self.void();
        self.push(Op::Store(ptr, v, align), t);
    }
    /// `getelementptr inbounds` with constant / variable indices.
    pub fn gep(&mut self, ptr: Value, idx: &[Value]) -> Value {
        let pt = self.type_of(ptr);
        let (mut t, space) = self.pointee(pt);
        for _ in 1..idx.len() {
            t = match &self.types[t.0 as usize] {
                TypeDef::Array(_, e) => *e,
                other => {
                    self.fail(format!("gep into {other:?}"));
                    break;
                }
            };
        }
        let rt = self.ptr(t, space);
        self.push(Op::Gep(ptr, idx.to_vec()), rt)
    }
    pub fn atomic_rmw(&mut self, op: RmwOp, ptr: Value, v: Value) -> Value {
        let t = self.type_of(v);
        self.push(Op::AtomicRmw(op, ptr, v), t)
    }
    /// `cmpxchg` returning the old value (`{ T, i1 }` extracted at index 0).
    pub fn cmpxchg(&mut self, ptr: Value, cmp: Value, new: Value) -> Value {
        let t = self.type_of(cmp);
        let b = self.i1();
        let st = self.ty(TypeDef::Struct(None, vec![t, b]));
        let pair = self.push(Op::CmpXchg(ptr, cmp, new), st);
        self.extract(pair, 0)
    }
    /// `alloca <ty>, align <align>` (a function-local variable, e.g. an indexable array;
    /// emit it in the entry block).
    pub fn alloca(&mut self, ty: Ty, align: u32) -> Value {
        let one = self.i32c(1);
        let p = self.ptr(ty, 0);
        self.push(Op::Alloca(ty, one, align), p)
    }
    pub fn br(&mut self, to: Block) {
        let t = self.void();
        self.push(Op::Br(to), t);
    }
    pub fn cond_br(&mut self, c: Value, t: Block, f: Block) {
        let v = self.void();
        self.push(Op::CondBr(c, t, f), v);
    }
    pub fn switch(&mut self, v: Value, default: Block, cases: &[(Value, Block)]) {
        let t = self.void();
        self.push(Op::Switch(v, default, cases.to_vec()), t);
    }
    pub fn ret(&mut self) {
        let t = self.void();
        self.push(Op::Ret, t);
    }
    pub fn unreachable(&mut self) {
        let t = self.void();
        self.push(Op::Unreachable, t);
    }

    // ---- metadata

    pub fn md_str(&mut self, s: &str) -> Md {
        if let Some(&m) = self.md_strings.get(s) {
            return m;
        }
        let m = Md(self.md.len() as u32);
        self.md.push(MdDef::Str(s.to_string()));
        self.md_strings.insert(s.to_string(), m);
        m
    }
    pub fn md_value(&mut self, v: Value) -> Md {
        let t = self.type_of(v);
        let m = Md(self.md.len() as u32);
        self.md.push(MdDef::Val(t, v));
        m
    }
    pub fn md_i32(&mut self, v: u32) -> Md {
        let c = self.i32c(v);
        self.md_value(c)
    }
    pub fn md_i64(&mut self, v: u64) -> Md {
        let t = self.i64();
        let c = self.const_int(t, v);
        self.md_value(c)
    }
    pub fn md_i1(&mut self, v: bool) -> Md {
        let c = self.i1c(v);
        self.md_value(c)
    }
    pub fn md_node(&mut self, elems: &[Option<Md>]) -> Md {
        let m = Md(self.md.len() as u32);
        self.md.push(MdDef::Node(elems.to_vec()));
        m
    }
    pub fn named_md(&mut self, name: &str, nodes: &[Md]) {
        self.named_md.push((name.to_string(), nodes.to_vec()));
    }

    // ---------------------------------------------------- serialisation

    /// [`Module::to_bitcode`], or the first builder error (recorded while building or
    /// found while writing, e.g. a forward reference outside a phi).
    pub fn try_to_bitcode(&mut self, triple: &str, datalayout: &str) -> Result<Vec<u8>, String> {
        if let Some(e) = self.error() {
            return Err(e);
        }
        self.inline_helpers();
        let b = self.write_bitcode(triple, datalayout);
        match self.error() {
            Some(e) => Err(e),
            None => Ok(b),
        }
    }

    /// The module as LLVM 3.7 bitcode (`BC\xC0\xDE` …). Panics on a builder error
    /// (recorded or found while writing); [`Module::try_to_bitcode`] reports it instead.
    pub fn to_bitcode(&mut self, triple: &str, datalayout: &str) -> Vec<u8> {
        self.try_to_bitcode(triple, datalayout).unwrap_or_else(|e| panic!("DXIL builder: {e}"))
    }

    /// Static resource ranges referenced by reachable `createHandleFromBinding`
    /// calls. A dynamic binding descriptor makes the result unknowable.
    pub(super) fn referenced_bindings(&self) -> Option<Vec<(u8, u32, u32, u32)>> {
        let (order, _) = self.block_layout();
        let mut refs = Vec::new();
        for &block in &order {
            for &inst in &self.blocks[block] {
                let Op::Call(func, args) = &self.insts[inst as usize].op else { continue };
                if self.funcs[*func as usize].name != "dx.op.createHandleFromBinding" {
                    continue;
                }
                let Some(&Value::Const(bind)) = args.get(1) else { return None };
                let ConstDef::Aggregate(_, fields) = &self.consts[bind as usize] else { return None };
                let [lower, upper, space, class] = fields.as_slice() else { return None };
                refs.push((
                    self.const_u64(*class)? as u8,
                    self.const_u64(*space)? as u32,
                    self.const_u64(*lower)? as u32,
                    self.const_u64(*upper)? as u32,
                ));
            }
        }
        Some(refs)
    }

    fn write_bitcode(&mut self, triple: &str, datalayout: &str) -> Vec<u8> {
        // Every type the writer references must exist before the type table:
        // pointers to the declared functions (call / metadata operands).
        for f in 0..self.funcs.len() {
            self.type_of(Value::Func(f as u32));
        }

        // Blocks are written in reverse post-order of the entry's CFG (entry
        // first), so a lowering may create blocks in any order; unreachable blocks
        // are dropped. Value numbering follows that order.
        let (order, pos) = self.block_layout();

        // Global variables, declarations, and module constants nothing references
        // are left out: the validator rejects unused internal declarations, and
        // pruning dead constants keeps BLOCK_CONSTANTS compact after `optimize`.
        let (gused, fused, cused) = self.live_values(&order, &pos);
        let mut gmap: Vec<Option<u64>> = vec![None; self.globals.len()];
        let mut n_globals = 0u64;
        for (g, used) in gused.iter().enumerate() {
            if *used {
                gmap[g] = Some(n_globals);
                n_globals += 1;
            }
        }
        let gmap = &gmap;
        let mut fmap: Vec<Option<u64>> = vec![None; self.funcs.len()];
        let mut n_funcs = 0u64;
        for (f, used) in fused.iter().enumerate() {
            if *used {
                fmap[f] = Some(n_funcs);
                n_funcs += 1;
            }
        }
        let fmap = &fmap;
        let (mut cmap, mut n_consts) = (vec![None; self.consts.len()], 0u64);
        for (c, &used) in cused.iter().enumerate() {
            if used { cmap[c] = Some(n_consts); n_consts += 1; }
        }
        let cmap = &cmap;
        let const_base = n_globals + n_funcs;
        let inst_base = const_base + n_consts;

        // Absolute value ids of instruction results.
        let mut inst_ids: Vec<Option<u64>> = vec![None; self.insts.len()];
        {
            let mut next = inst_base;
            for &b in &order {
                for &i in &self.blocks[b] {
                    if !self.is_void(self.insts[i as usize].ty) {
                        inst_ids[i as usize] = Some(next);
                        next += 1;
                    }
                }
            }
        }
        let abs = |v: Value| -> u64 {
            match v {
                Value::Global(g) => gmap[g as usize].expect("use of a dropped global"),
                Value::Func(f) => n_globals + fmap[f as usize].expect("use of a dropped function"),
                Value::Const(c) => const_base + cmap[c as usize].expect("use of a dropped constant"),
                Value::Inst(i) => inst_ids[i as usize].unwrap_or_else(|| {
                    self.fail(format!("use of a void instruction %{i}"));
                    0
                }),
            }
        };

        let mut w = BitWriter::new();
        for b in [b'B', b'C', 0xC0, 0xDE] {
            w.emit(b as u64, 8);
        }
        w.enter_block(BLOCK_MODULE);
        w.record(MODULE_CODE_VERSION, &[1]);

        // Attribute groups: 1 = nounwind readnone, 2 = nounwind readonly,
        // 3 = nounwind, 4 = noduplicate nounwind.
        w.enter_block(BLOCK_PARAMATTR_GROUP);
        const FN: u64 = 0xFFFF_FFFF;
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[1, FN, 0, ATTR_NOUNWIND, 0, ATTR_READNONE]);
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[2, FN, 0, ATTR_NOUNWIND, 0, ATTR_READONLY]);
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[3, FN, 0, ATTR_NOUNWIND]);
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[4, FN, 0, ATTR_NODUPLICATE, 0, ATTR_NOUNWIND]);
        w.end_block();
        w.enter_block(BLOCK_PARAMATTR);
        for g in 1..=4 {
            w.record(PARAMATTR_CODE_ENTRY, &[g]);
        }
        w.end_block();

        self.write_types(&mut w);
        w.record_str(MODULE_CODE_TRIPLE, &[], triple);
        w.record_str(MODULE_CODE_DATALAYOUT, &[], datalayout);

        for g in self.globals.iter().enumerate().filter(|(i, _)| gused[*i]).map(|x| x.1) {
            // [valty, addrspace<<2 | explicit_type<<1 | isconst, initid+1, linkage, align, section,
            //  visibility, tls, unnamed_addr, externally_initialized, dllstorage, comdat]
            let init = g.init.map_or(0, |v| abs(v) + 1);
            let linkage = if g.init.is_some() { LINKAGE_INTERNAL } else { LINKAGE_EXTERNAL };
            let align = if g.align == 0 { 0 } else { g.align.trailing_zeros() as u64 + 1 };
            w.record(
                MODULE_CODE_GLOBALVAR,
                &[g.ty.0 as u64, ((g.addrspace as u64) << 2) | 2 | g.constant as u64, init, linkage, align, 0, 0, 0, 0, 0, 0, 0],
            );
        }
        for f in self.funcs.iter().enumerate().filter(|(i, _)| fused[*i]).map(|x| x.1) {
            // [type, cc, isproto, linkage, paramattr, align, section, visibility,
            //  gc, unnamed_addr, prologue, dllstorage, comdat, prefix, personality]
            let proto = !f.defined && f.helper_body.is_none();
            let linkage = if f.helper_body.is_some() { LINKAGE_INTERNAL } else { LINKAGE_EXTERNAL };
            w.record(
                MODULE_CODE_FUNCTION,
                &[f.ty.0 as u64, 0, proto as u64, linkage, f.attrs.index(), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            );
        }

        // Module-level constants.
        if n_consts > 0 {
            const ABBREV_CST_INT: &[AbbrevOp] = &[AbbrevOp::Literal(CST_CODE_INTEGER as u64), AbbrevOp::Vbr(6)];
            const ABBREV_CST_F32: &[AbbrevOp] = &[AbbrevOp::Literal(CST_CODE_FLOAT as u64), AbbrevOp::Fixed(32)];
            const ABBREV_CST_DATA: &[AbbrevOp] = &[AbbrevOp::Literal(CST_CODE_DATA as u64), AbbrevOp::ArrayFixed(32)];
            w.enter_block(BLOCK_CONSTANTS);
            let ab_int = w.define_abbrev(ABBREV_CST_INT);
            let ab_f32 = w.define_abbrev(ABBREV_CST_F32);
            let ab_data = w.define_abbrev(ABBREV_CST_DATA);
            let mut cur_ty = None;
            for c in self.consts.iter().enumerate().filter(|(i, _)| cused[*i]).map(|x| x.1) {
                let t = match c {
                    ConstDef::Int(t, _)
                    | ConstDef::Float(t, _)
                    | ConstDef::Undef(t)
                    | ConstDef::Null(t)
                    | ConstDef::Aggregate(t, _)
                    | ConstDef::DataI32(t, _) => *t,
                };
                if cur_ty != Some(t) {
                    w.record(CST_CODE_SETTYPE, &[t.0 as u64]);
                    cur_ty = Some(t);
                }
                match c {
                    ConstDef::Int(_, v) => w.emit_abbrev(ab_int, ABBREV_CST_INT, &[signed(*v)]),
                    ConstDef::Float(_, bits) if *bits <= u32::MAX as u64 => w.emit_abbrev(ab_f32, ABBREV_CST_F32, &[*bits]),
                    ConstDef::Float(_, bits) => w.record(CST_CODE_FLOAT, &[*bits]),
                    ConstDef::Undef(_) => w.record(CST_CODE_UNDEF, &[]),
                    ConstDef::Null(_) => w.record(CST_CODE_NULL, &[]),
                    ConstDef::Aggregate(_, e) => {
                        let ops: Vec<u64> = e.iter().map(|&v| abs(v)).collect();
                        w.record(CST_CODE_AGGREGATE, &ops)
                    }
                    ConstDef::DataI32(_, words) => {
                        let ops: Vec<u64> = words.iter().map(|&x| x as u64).collect();
                        w.emit_abbrev(ab_data, ABBREV_CST_DATA, &ops);
                    }
                }
            }
            w.end_block();
        }

        // Metadata.
        if !self.md.is_empty() || !self.named_md.is_empty() {
            w.enter_block(BLOCK_METADATA);
            for m in &self.md {
                match m {
                    MdDef::Str(s) => w.record_str(METADATA_STRING, &[], s),
                    MdDef::Val(t, v) => w.record(METADATA_VALUE, &[t.0 as u64, abs(*v)]),
                    MdDef::Node(e) => {
                        let ops: Vec<u64> = e.iter().map(|m| m.map_or(0, |m| m.0 as u64 + 1)).collect();
                        w.record(METADATA_NODE, &ops)
                    }
                }
            }
            for (name, nodes) in &self.named_md {
                w.record_str(METADATA_NAME, &[], name);
                let ops: Vec<u64> = nodes.iter().map(|m| m.0 as u64).collect();
                w.record(METADATA_NAMED_NODE, &ops);
            }
            w.end_block();
        }

        // Module value symbol table: names of globals and functions.
        w.enter_block(BLOCK_VALUE_SYMTAB);
        for (i, g) in self.globals.iter().enumerate() {
            if let Some(k) = gmap[i] {
                w.record_str(VST_CODE_ENTRY, &[k], &g.name);
            }
        }
        for (i, f) in self.funcs.iter().enumerate() {
            if let Some(k) = fmap[i] {
                w.record_str(VST_CODE_ENTRY, &[n_globals + k], &f.name);
            }
        }
        w.end_block();

        // The entry's body (abbrev width 4 -> 12 user abbreviations for hot DXIL opcodes).
        w.enter_block_with_width(BLOCK_FUNCTION, 4);
        let ab = FuncAbbrevs::define(&mut w);
        w.record(FUNC_CODE_DECLAREBLOCKS, &[order.len() as u64]);
        let mut inst_id = inst_base;
        let mut operands = Vec::new();
        for &b in &order {
            for k in 0..self.blocks[b].len() {
                let i = self.blocks[b][k] as usize;
                self.write_inst(&mut w, &ab, &self.insts[i], inst_id, &abs, &pos, &mut operands);
                if !self.is_void(self.insts[i].ty) {
                    inst_id += 1;
                }
            }
        }
        w.end_block();

        // The entry is declared when the Shader is created, before any helper.
        for (f, used) in self.funcs.iter().zip(&fused) {
            if let (true, Some(body)) = (used, &f.helper_body) {
                let local_abs = |v| match v {
                    Value::Inst(i) => inst_base + u64::from(i),
                    v => abs(v),
                };
                w.enter_block_with_width(BLOCK_FUNCTION, 4);
                let ab = FuncAbbrevs::define(&mut w);
                let pos: Vec<_> = (0..body.blocks as u32).map(Some).collect();
                w.record(FUNC_CODE_DECLAREBLOCKS, &[body.blocks as u64]);
                let mut next = inst_base + u64::from(body.args);
                for inst in &body.instructions {
                    self.write_inst(&mut w, &ab, inst, next, &local_abs, &pos, &mut operands);
                    if !self.is_void(inst.ty) { next += 1; }
                }
                w.record(FUNC_CODE_INST_RET, &[next - local_abs(body.result)]);
                w.end_block();
            }
        }

        w.end_block(); // module
        w.finish()
    }

    fn is_void(&self, t: Ty) -> bool {
        matches!(self.types[t.0 as usize], TypeDef::Void)
    }

    /// `(gused, fused, cused)` liveness over reachable blocks (`order`) and metadata.
    fn live_values(&self, order: &[usize], pos: &[Option<u32>]) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
        let mut gused = vec![false; self.globals.len()];
        let mut fused: Vec<bool> = self.funcs.iter().map(|f| f.defined).collect();
        let mut cused = vec![false; self.consts.len()];
        let mut work = Vec::new();
        let mark = |v: Value, g: &mut [bool], f: &mut [bool], c: &mut [bool], w: &mut Vec<Value>| match v {
            Value::Global(i) if !g[i as usize] => { g[i as usize] = true; w.push(v); }
            Value::Func(i) if !f[i as usize] => { f[i as usize] = true; w.push(v); }
            Value::Const(i) if !c[i as usize] => { c[i as usize] = true; w.push(v); }
            _ => {}
        };
        for &b in order {
            for &i in &self.blocks[b] {
                match &self.insts[i as usize].op {
                    Op::Call(f, args) => {
                        mark(Value::Func(*f), &mut gused, &mut fused, &mut cused, &mut work);
                        args.iter().for_each(|&a| mark(a, &mut gused, &mut fused, &mut cused, &mut work));
                    }
                    Op::Phi(inc) => for &(v, pred) in inc {
                        if pos.get(pred.0 as usize).copied().flatten().is_some() {
                            mark(v, &mut gused, &mut fused, &mut cused, &mut work);
                        }
                    },
                    op => op.for_each_operand(|v| mark(v, &mut gused, &mut fused, &mut cused, &mut work)),
                }
            }
        }
        for m in &self.md {
            if let MdDef::Val(_, v) = m { mark(*v, &mut gused, &mut fused, &mut cused, &mut work); }
        }
        while let Some(v) = work.pop() {
            match v {
                Value::Func(f) => if let Some(body) = &self.funcs[f as usize].helper_body {
                    for inst in &body.instructions {
                        if let Op::Call(callee, _) = &inst.op {
                            mark(Value::Func(*callee), &mut gused, &mut fused, &mut cused, &mut work);
                        }
                        inst.op.for_each_operand(|v| mark(v, &mut gused, &mut fused, &mut cused, &mut work));
                    }
                    mark(body.result, &mut gused, &mut fused, &mut cused, &mut work);
                },
                Value::Global(g) => if let Some(init) = self.globals[g as usize].init {
                    mark(init, &mut gused, &mut fused, &mut cused, &mut work);
                },
                Value::Const(c) => if let ConstDef::Aggregate(_, elems) = &self.consts[c as usize] {
                    elems.iter().for_each(|&e| mark(e, &mut gused, &mut fused, &mut cused, &mut work));
                },
                _ => {}
            }
        }
        (gused, fused, cused)
    }

    fn write_types(&self, w: &mut BitWriter) {
        w.enter_block(BLOCK_TYPE);
        w.record(TYPE_CODE_NUMENTRY, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(TYPE_CODE_VOID, &[]),
                TypeDef::Label => w.record(TYPE_CODE_LABEL, &[]),
                TypeDef::Metadata => w.record(TYPE_CODE_METADATA, &[]),
                TypeDef::Half => w.record(TYPE_CODE_HALF, &[]),
                TypeDef::Float => w.record(TYPE_CODE_FLOAT, &[]),
                TypeDef::Double => w.record(TYPE_CODE_DOUBLE, &[]),
                TypeDef::Int(n) => w.record(TYPE_CODE_INTEGER, &[*n as u64]),
                TypeDef::Ptr(p, a) => w.record(TYPE_CODE_POINTER, &[p.0 as u64, *a as u64]),
                TypeDef::Array(n, e) => w.record(TYPE_CODE_ARRAY, &[*n, e.0 as u64]),
                TypeDef::Func(r, p) => {
                    let mut ops = vec![0, r.0 as u64];
                    ops.extend(p.iter().map(|t| t.0 as u64));
                    w.record(TYPE_CODE_FUNCTION, &ops)
                }
                TypeDef::Struct(name, e) => {
                    let mut ops = vec![0];
                    ops.extend(e.iter().map(|t| t.0 as u64));
                    match name {
                        Some(n) => {
                            w.record_str(TYPE_CODE_STRUCT_NAME, &[], n);
                            w.record(TYPE_CODE_STRUCT_NAMED, &ops)
                        }
                        None => w.record(TYPE_CODE_STRUCT_ANON, &ops),
                    }
                }
            }
        }
        w.end_block();
    }

    /// Successor blocks of block `b` (from its terminator, if any).
    fn successors_in<'a>(&self, b: usize, scratch: &'a mut Vec<Block>) -> &'a mut [Block] {
        scratch.clear();
        match self.blocks[b].last().map(|&i| &self.insts[i as usize].op) {
            Some(Op::Br(t)) => scratch.push(*t),
            Some(Op::CondBr(_, t, f)) => scratch.extend([*t, *f]),
            Some(Op::Switch(_, d, cases)) => {
                scratch.push(*d);
                scratch.extend(cases.iter().map(|c| c.1));
            }
            _ => {}
        }
        scratch
    }

    #[cfg(test)]
    fn successors(&self, b: usize) -> Vec<Block> {
        let mut edges = Vec::new();
        self.successors_in(b, &mut edges);
        edges
    }

    /// The written block order (reverse post-order from the entry block, which
    /// keeps the creation order where that is already a valid layout) and each
    /// block's position in it (`None`: unreachable, not written).
    fn block_layout(&self) -> (Vec<usize>, Vec<Option<u32>>) {
        let n = self.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        // Visit smaller block IDs first, as before. Mark on entry: an edge
        // pushed by an ancestor can also be reached from the current subtree.
        enum Step { Enter(usize), Leave(usize) }
        let mut stack = vec![Step::Enter(0)];
        let mut scratch = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Enter(b) if b < n && !seen[b] => {
                    seen[b] = true;
                    stack.push(Step::Leave(b));
                    let edges = self.successors_in(b, &mut scratch);
                    edges.sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
                    stack.extend(edges.iter().map(|t| Step::Enter(t.0 as usize)));
                }
                Step::Leave(b) => post.push(b),
                Step::Enter(_) => {}
            }
        }
        post.reverse();
        let mut pos = vec![None; n];
        for (k, &b) in post.iter().enumerate() {
            pos[b] = Some(k as u32);
        }
        (post, pos)
    }

    /// Replaces every use of `old` by `new` in the entry's instructions and in
    /// metadata (e.g. to drop a trivial phi). `old` itself stays in its block.
    pub fn replace_all_uses(&mut self, old: Value, new: Value) {
        self.replace_uses(&HashMap::from([(old, new)]));
    }

    /// `replace_all_uses` for every `old → new` of `map` in one pass over the module: a use
    /// becomes the end of its chain (`a → b`, `b → c`: a use of `a` becomes `c`), as the same
    /// calls one at a time in order would leave it.
    pub fn replace_uses(&mut self, map: &HashMap<Value, Value>) {
        if map.is_empty() {
            return;
        }
        let r = |v: &mut Value| {
            while let Some(&n) = map.get(v) {
                *v = n;
            }
        };
        for inst in &mut self.insts {
            match &mut inst.op {
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b, _) | Op::AtomicRmw(_, a, b) => {
                    r(a);
                    r(b)
                }
                Op::Cast(_, a, _) | Op::Extract(a, _) | Op::Load(a, _) | Op::CondBr(a, _, _) | Op::Alloca(_, a, _) => r(a),
                Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                    r(a);
                    r(b);
                    r(c)
                }
                Op::Call(_, args) => args.iter_mut().for_each(r),
                Op::Phi(inc) => inc.iter_mut().for_each(|(v, _)| r(v)),
                Op::Gep(p, idx) => {
                    r(p);
                    idx.iter_mut().for_each(r)
                }
                Op::Switch(v, _, cases) => {
                    r(v);
                    cases.iter_mut().for_each(|(c, _)| r(c))
                }
                Op::Br(_) | Op::Ret | Op::Unreachable => {}
            }
        }
        for m in &mut self.md {
            if let MdDef::Val(_, v) = m {
                r(v);
            }
        }
    }

    fn write_inst(
        &self,
        w: &mut BitWriter,
        ab: &FuncAbbrevs,
        inst: &InstDef,
        inst_id: u64,
        abs: &dyn Fn(Value) -> u64,
        pos: &[Option<u32>],
        ops: &mut Vec<u64>,
    ) {
        // Relative operand; forward references are only legal in phis.
        let rel = |v: Value| -> u64 {
            let a = abs(v);
            if a >= inst_id {
                self.fail(format!("forward reference to value {a} at instruction {inst_id} (blocks must be in dominance order)"));
                return 1;
            }
            inst_id - a
        };
        let bb = |b: Block| match pos.get(b.0 as usize).copied().flatten() {
            Some(p) => p as u64,
            None => {
                self.fail(format!("branch to missing block {}", b.0));
                0
            }
        };
        ops.clear();
        match &inst.op {
            Op::Bin(op, a, b, flags) => {
                if *flags == 0 {
                    w.emit_abbrev(ab.binop, ABBREV_BINOP, &[rel(*a), rel(*b), *op as u64]);
                } else {
                    ops.extend_from_slice(&[rel(*a), rel(*b), *op as u64, *flags]);
                    w.record(FUNC_CODE_INST_BINOP, ops);
                }
            }
            Op::Cast(op, v, t) => w.emit_abbrev(ab.cast, ABBREV_CAST, &[rel(*v), t.0 as u64, *op as u64]),
            Op::Cmp(p, a, b) => w.emit_abbrev(ab.cmp2, ABBREV_CMP2, &[rel(*a), rel(*b), *p as u64]),
            Op::Select(c, t, f) => w.emit_abbrev(ab.vselect, ABBREV_VSELECT, &[rel(*t), rel(*f), rel(*c)]),
            Op::Extract(a, idx) => w.emit_abbrev(ab.extract, ABBREV_EXTRACT, &[rel(*a), *idx as u64]),
            Op::Call(f, args) => {
                let fd = &self.funcs[*f as usize];
                ops.extend_from_slice(&[fd.ty.0 as u64, rel(Value::Func(*f))]);
                ops.extend(args.iter().map(|&a| rel(a)));
                w.emit_abbrev(ab.call, ABBREV_CALL, ops);
            }
            Op::Phi(inc) => {
                ops.push(inst.ty.0 as u64);
                // incoming edges from unreachable (unwritten) blocks are dropped
                for &(v, b) in inc.iter().filter(|(_, b)| pos.get(b.0 as usize).copied().flatten().is_some()) {
                    ops.push(signed(inst_id as i64 - abs(v) as i64));
                    ops.push(bb(b));
                }
                w.emit_abbrev(ab.phi, ABBREV_PHI, ops);
            }
            Op::Load(p, align) => {
                let a = if *align == 0 { 0 } else { align.trailing_zeros() as u64 + 1 };
                if a == 3 {
                    w.emit_abbrev(ab.load, ABBREV_LOAD, &[rel(*p), inst.ty.0 as u64]);
                } else {
                    w.record(FUNC_CODE_INST_LOAD, &[rel(*p), inst.ty.0 as u64, a, 0]);
                }
            }
            Op::Store(p, v, align) => {
                let a = if *align == 0 { 0 } else { align.trailing_zeros() as u64 + 1 };
                if a == 3 {
                    w.emit_abbrev(ab.store, ABBREV_STORE, &[rel(*p), rel(*v)]);
                } else {
                    w.record(FUNC_CODE_INST_STORE, &[rel(*p), rel(*v), a, 0]);
                }
            }
            Op::Gep(p, idx) => {
                let pt = self.value_ty(*p);
                let (src, _) = self.pointee_of(pt).unwrap_or((pt, 0));
                ops.extend_from_slice(&[src.0 as u64, rel(*p)]);
                ops.extend(idx.iter().map(|&v| rel(v)));
                w.emit_abbrev(ab.gep, ABBREV_GEP, ops);
            }
            Op::AtomicRmw(op, p, v) => {
                // [ptr, val, op, vol, ordering, synchscope (crossthread = 1)]
                w.record(FUNC_CODE_INST_ATOMICRMW, &[rel(*p), rel(*v), *op as u64, 0, ORDERING_SEQCST, 1])
            }
            Op::CmpXchg(p, c, n) => {
                // [ptr, cmp, new, vol, success ordering, synchscope, failure ordering, weak]
                w.record(FUNC_CODE_INST_CMPXCHG, &[rel(*p), rel(*c), rel(*n), 0, ORDERING_SEQCST, 1, ORDERING_SEQCST, 0])
            }
            Op::Alloca(t, n, align) => {
                // [instty, opty, size (absolute value id), align record (log2 + 1 | explicit type)]
                let i32t = self.value_ty(*n);
                let a = align.trailing_zeros() as u64 + 1;
                w.record(FUNC_CODE_INST_ALLOCA, &[t.0 as u64, i32t.0 as u64, abs(*n), a | 1 << 6])
            }
            Op::Br(b) => w.emit_abbrev(ab.br, ABBREV_BR, &[bb(*b)]),
            Op::CondBr(c, t, f) => w.emit_abbrev(ab.condbr, ABBREV_CONDBR, &[bb(*t), bb(*f), rel(*c)]),
            Op::Switch(v, d, cases) => {
                ops.extend_from_slice(&[self.value_ty(*v).0 as u64, rel(*v), bb(*d)]);
                for &(c, b) in cases {
                    ops.push(abs(c));
                    ops.push(bb(b));
                }
                w.record(FUNC_CODE_INST_SWITCH, ops)
            }
            Op::Ret => w.record(FUNC_CODE_INST_RET, &[]),
            Op::Unreachable => w.record(FUNC_CODE_INST_UNREACHABLE, &[]),
        }
    }

    /// `type_of` without interning (writer side; pointer types already exist).
    fn value_ty(&self, v: Value) -> Ty {
        match v {
            Value::Global(g) => self.globals[g as usize].ptr,
            Value::Func(f) => self.type_ids[&TypeDef::Ptr(self.funcs[f as usize].ty, 0)],
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Int(t, _)
                | ConstDef::Float(t, _)
                | ConstDef::Undef(t)
                | ConstDef::Null(t)
                | ConstDef::Aggregate(t, _)
                | ConstDef::DataI32(t, _) => *t,
            },
            Value::Inst(i) => self.insts[i as usize].ty,
        }
    }
}

// LLVMBitCodes.h (3.7)
const BLOCK_MODULE: u32 = 8;
const BLOCK_PARAMATTR: u32 = 9;
const BLOCK_PARAMATTR_GROUP: u32 = 10;
const BLOCK_CONSTANTS: u32 = 11;
const BLOCK_FUNCTION: u32 = 12;
const BLOCK_VALUE_SYMTAB: u32 = 14;
const BLOCK_METADATA: u32 = 15;
const BLOCK_TYPE: u32 = 17;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_TRIPLE: u32 = 2;
const MODULE_CODE_DATALAYOUT: u32 = 3;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;

const PARAMATTR_CODE_ENTRY: u32 = 2;
const PARAMATTR_GRP_CODE_ENTRY: u32 = 3;
const ATTR_NODUPLICATE: u64 = 12;
const ATTR_NOUNWIND: u64 = 18;
const ATTR_READNONE: u64 = 20;
const ATTR_READONLY: u64 = 21;

/// `bitc::ORDERING_SEQCST`: the bitcode code, not the in-memory
/// `AtomicOrdering::SequentiallyConsistent` (7), which LLVM's reader only
/// accepts because it maps unknown codes to seq_cst.
const ORDERING_SEQCST: u64 = 6;

const LINKAGE_EXTERNAL: u64 = 0;
const LINKAGE_INTERNAL: u64 = 3;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_LABEL: u32 = 5;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_ARRAY: u32 = 11;
const TYPE_CODE_METADATA: u32 = 16;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;
const CST_CODE_DATA: u32 = 22;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const VST_CODE_ENTRY: u32 = 1;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_SWITCH: u32 = 12;
const FUNC_CODE_INST_UNREACHABLE: u32 = 15;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_ATOMICRMW: u32 = 38;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const FUNC_CODE_INST_CMPXCHG: u32 = 46;

const ABBREV_BINOP: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_BINOP as u64), AbbrevOp::Vbr(5), AbbrevOp::Vbr(5), AbbrevOp::Fixed(4)];
const ABBREV_CAST: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_CAST as u64), AbbrevOp::Vbr(5), AbbrevOp::Vbr(5), AbbrevOp::Fixed(4)];
const ABBREV_CMP2: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_CMP2 as u64), AbbrevOp::Vbr(5), AbbrevOp::Vbr(5), AbbrevOp::Fixed(6)];
const ABBREV_VSELECT: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_VSELECT as u64), AbbrevOp::Vbr(5), AbbrevOp::Vbr(5), AbbrevOp::Vbr(5)];
const ABBREV_EXTRACT: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_EXTRACTVAL as u64), AbbrevOp::Vbr(5), AbbrevOp::Vbr(4)];
const ABBREV_LOAD: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_LOAD as u64), AbbrevOp::Vbr(6), AbbrevOp::Vbr(5), AbbrevOp::Literal(3), AbbrevOp::Literal(0)];
const ABBREV_STORE: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_STORE as u64), AbbrevOp::Vbr(6), AbbrevOp::Vbr(5), AbbrevOp::Literal(3), AbbrevOp::Literal(0)];
const ABBREV_BR: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_BR as u64), AbbrevOp::Vbr(6)];
const ABBREV_CONDBR: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_BR as u64), AbbrevOp::Vbr(6), AbbrevOp::Vbr(6), AbbrevOp::Vbr(5)];
const ABBREV_CALL: &[AbbrevOp] = &[
    AbbrevOp::Literal(FUNC_CODE_INST_CALL as u64),
    AbbrevOp::Literal(0),
    AbbrevOp::Literal(1 << 15),
    AbbrevOp::Vbr(5),
    AbbrevOp::Vbr(6),
    AbbrevOp::ArrayVbr(5),
];
const ABBREV_PHI: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_PHI as u64), AbbrevOp::Vbr(5), AbbrevOp::ArrayVbr(6)];
const ABBREV_GEP: &[AbbrevOp] = &[
    AbbrevOp::Literal(FUNC_CODE_INST_GEP as u64),
    AbbrevOp::Literal(1),
    AbbrevOp::Vbr(5),
    AbbrevOp::Vbr(5),
    AbbrevOp::ArrayVbr(5),
];

struct FuncAbbrevs {
    binop: u32,
    cast: u32,
    cmp2: u32,
    vselect: u32,
    extract: u32,
    load: u32,
    store: u32,
    br: u32,
    condbr: u32,
    call: u32,
    phi: u32,
    gep: u32,
}

impl FuncAbbrevs {
    fn define(w: &mut BitWriter) -> Self {
        Self {
            binop: w.define_abbrev(ABBREV_BINOP),
            cast: w.define_abbrev(ABBREV_CAST),
            cmp2: w.define_abbrev(ABBREV_CMP2),
            vselect: w.define_abbrev(ABBREV_VSELECT),
            extract: w.define_abbrev(ABBREV_EXTRACT),
            load: w.define_abbrev(ABBREV_LOAD),
            store: w.define_abbrev(ABBREV_STORE),
            br: w.define_abbrev(ABBREV_BR),
            condbr: w.define_abbrev(ABBREV_CONDBR),
            call: w.define_abbrev(ABBREV_CALL),
            phi: w.define_abbrev(ABBREV_PHI),
            gep: w.define_abbrev(ABBREV_GEP),
        }
    }
}

// ------------------------------------------------------- introspection

/// What an instruction is, for analyses over the built function (e.g. the
/// signature dependency tables PSV0 carries).
#[derive(Debug, Clone)]
pub enum InstInfo<'a> {
    /// A call: callee name and arguments.
    Call(&'a str, &'a [Value]),
    Phi(&'a [(Value, Block)]),
    Load(Value),
    Store(Value, Value),
    /// An atomic write: pointer and value operands.
    Atomic(Vec<Value>),
    /// Any other value-producing instruction with its value operands.
    Other(Vec<Value>),
    /// A terminator: condition operand (if any) and successors.
    Term(Option<Value>, Vec<Block>),
}

impl Module {
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn block_insts(&self, b: Block) -> &[u32] {
        &self.blocks[b.0 as usize]
    }
    pub fn inst_info(&self, i: u32) -> InstInfo<'_> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) => InstInfo::Call(&self.funcs[*f as usize].name, args),
            Op::Phi(list) => InstInfo::Phi(list),
            Op::Load(p, _) => InstInfo::Load(*p),
            Op::Store(p, v, _) => InstInfo::Store(*p, *v),
            Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => InstInfo::Other(vec![*a, *b]),
            Op::Cast(_, v, _) | Op::Extract(v, _) => InstInfo::Other(vec![*v]),
            Op::Select(c, t, f) => InstInfo::Other(vec![*c, *t, *f]),
            Op::Gep(p, idx) => InstInfo::Other(std::iter::once(*p).chain(idx.iter().copied()).collect()),
            Op::AtomicRmw(_, p, v) => InstInfo::Atomic(vec![*p, *v]),
            Op::CmpXchg(p, c, n) => InstInfo::Atomic(vec![*p, *c, *n]),
            Op::Alloca(..) => InstInfo::Other(Vec::new()),
            Op::Br(b) => InstInfo::Term(None, vec![*b]),
            Op::CondBr(c, t, f) => InstInfo::Term(Some(*c), vec![*t, *f]),
            Op::Switch(v, d, cases) => InstInfo::Term(Some(*v), std::iter::once(*d).chain(cases.iter().map(|c| c.1)).collect()),
            Op::Ret | Op::Unreachable => InstInfo::Term(None, Vec::new()),
        }
    }
    /// Whether an instruction of the entry function produces or consumes a
    /// value of type `t` (the shader-flag rules key off instruction types).
    /// The 64-bit integer and double types, if already interned (lookup
    /// without adding them to the type table).
    pub fn existing_i64_f64(&self) -> (Option<Ty>, Option<Ty>) {
        (self.type_ids.get(&TypeDef::Int(64)).copied(), self.type_ids.get(&TypeDef::Double).copied())
    }
    /// Whether the entry uses a D3D11.1 double extension through plain
    /// instructions: double `fdiv`, or conversions between double and
    /// integers (DXC's shader-flag rules; `Fma` is flagged by its helper).
    pub fn uses_double_extensions(&self) -> bool {
        let Some(f64) = self.type_ids.get(&TypeDef::Double).copied() else { return false };
        self.blocks.iter().flatten().any(|&i| {
            let d = &self.insts[i as usize];
            match &d.op {
                Op::Bin(BinOp::UDiv | BinOp::SDiv, ..) => d.ty == f64,
                Op::Cast(CastOp::FPToUI | CastOp::FPToSI, v, _) => self.value_ty(*v) == f64,
                Op::Cast(CastOp::UIToFP | CastOp::SIToFP, _, t) => *t == f64,
                _ => false,
            }
        })
    }
    pub fn insts_use_type(&self, t: Ty) -> bool {
        self.blocks.iter().flatten().any(|&i| {
            let d = &self.insts[i as usize];
            if d.ty == t {
                return true;
            }
            let ops: Vec<Value> = match self.inst_info(i) {
                InstInfo::Call(_, a) => a.to_vec(),
                InstInfo::Phi(l) => l.iter().map(|p| p.0).collect(),
                InstInfo::Load(p) => vec![p],
                InstInfo::Store(p, v) => vec![p, v],
                InstInfo::Atomic(v) | InstInfo::Other(v) => v,
                InstInfo::Term(c, _) => c.into_iter().collect(),
            };
            ops.into_iter().any(|v| self.value_ty(v) == t)
        })
    }
    /// True if any surviving `dx.op.annotateHandle` call carries the `IsROV` flag (`0x2000`).
    pub fn has_rov_handle(&self) -> bool {
        self.blocks.iter().flatten().any(|&i| {
            let Op::Call(f, args) = &self.insts[i as usize].op else { return false };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
                return false;
            }
            let Value::Const(c) = args[2] else { return false };
            let ConstDef::Aggregate(_, fields) = &self.consts[c as usize] else { return false };
            fields.first().and_then(|&p0| self.const_u64(p0)).is_some_and(|w| w & 0x2000 != 0)
        })
    }
    /// Scan surviving instructions in reachable blocks for call/atomic features that must stay in
    /// sync with DXIL shader flags after optimization/DCE: `(double_fma, res_heap, smp_heap,
    /// i64_atomic_gs, i64_atomic_res, uav_tex_load)`.
    pub fn live_feature_scan(&self, i64: Option<Ty>) -> (bool, bool, bool, bool, bool, bool) {
        let mut has_double_fma = false;
        let mut has_res_heap = false;
        let mut has_smp_heap = false;
        let mut has_i64_atomic_gs = false;
        let mut has_i64_atomic_res = false;
        let mut has_uav_tex_load = false;
        for &i in self.blocks.iter().flatten() {
            let d = &self.insts[i as usize];
            match &d.op {
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name == "dx.op.createHandleFromHeap" && args.len() >= 3 {
                        if self.const_u64(args[2]) == Some(0) {
                            has_res_heap = true;
                        } else {
                            has_smp_heap = true;
                        }
                    } else if name == "dx.op.tertiary.f64" && args.first().and_then(|&a| self.const_u64(a)) == Some(47) {
                        has_double_fma = true;
                    } else if matches!(name, "dx.op.atomicBinOp.i64" | "dx.op.atomicCompareExchange.i64") {
                        has_i64_atomic_res = true;
                    } else if name.starts_with("dx.op.textureLoad")
                        && args.get(2).is_some_and(|&mip| matches!(mip, Value::Const(c) if matches!(self.consts[c as usize], ConstDef::Undef(_))))
                    {
                        has_uav_tex_load = true;
                    }
                }
                // (a cmpxchg's type is the `{ T, i1 }` pair: T is its compared value's)
                Op::AtomicRmw(..) if i64 == Some(d.ty) => {
                    has_i64_atomic_gs = true;
                }
                Op::CmpXchg(_, cmp, _) if i64 == Some(self.value_ty(*cmp)) => {
                    has_i64_atomic_gs = true;
                }
                _ => {}
            }
        }
        (has_double_fma, has_res_heap, has_smp_heap, has_i64_atomic_gs, has_i64_atomic_res, has_uav_tex_load)
    }
    /// The `f32` value of a float constant (also unwraps `bitcast i32_const to float`).
    pub fn const_f32(&self, v: Value) -> Option<f32> {
        match v {
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Float(t, bits) if matches!(self.types[t.0 as usize], TypeDef::Float) => Some(f32::from_bits(*bits as u32)),
                _ => None,
            },
            Value::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(CastOp::BitCast, src, to) if matches!(self.types[to.0 as usize], TypeDef::Float) => {
                    self.const_u64(src).map(|b| f32::from_bits(b as u32))
                }
                _ => None,
            },
            _ => None,
        }
    }
    /// The operator and operands of `v` if it is a binary instruction.
    pub fn bin_of(&self, v: Value) -> Option<(BinOp, Value, Value)> {
        match v {
            Value::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(op, a, b, _) => Some((op, a, b)),
                _ => None,
            },
            _ => None,
        }
    }
    /// The condition and arms of `v` if it is a `select`.
    pub fn select_of(&self, v: Value) -> Option<(Value, Value, Value)> {
        match v {
            Value::Inst(i) => match self.insts[i as usize].op {
                Op::Select(c, t, f) => Some((c, t, f)),
                _ => None,
            },
            _ => None,
        }
    }
    /// The integer value of a constant (zero-extended from its width).
    pub fn const_u64(&self, v: Value) -> Option<u64> {
        match v {
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Int(t, x) => {
                    let w = self.int_width(*t)?;
                    Some(if w >= 64 { *x as u64 } else { (*x as u64) & ((1u64 << w) - 1) })
                }
                _ => None,
            },
            _ => None,
        }
    }
}

impl Module {
    /// `getelementptr inbounds` through arrays and structs (struct indices
    /// must be constants).
    pub fn gep_fields(&mut self, ptr: Value, idx: &[Value]) -> Value {
        let pt = self.type_of(ptr);
        let (mut t, space) = self.pointee(pt);
        for &i in &idx[1..] {
            let next = match &self.types[t.0 as usize] {
                TypeDef::Array(_, e) => Ok(*e),
                TypeDef::Struct(_, f) => self
                    .const_u64(i)
                    .and_then(|k| f.get(k as usize).copied())
                    .ok_or_else(|| format!("gep: struct field {i:?} of {:?}", self.types[t.0 as usize])),
                other => Err(format!("gep into {other:?}")),
            };
            match next {
                Ok(n) => t = n,
                Err(e) => {
                    self.fail(e);
                    break;
                }
            }
        }
        let rt = self.ptr(t, space);
        self.push(Op::Gep(ptr, idx.to_vec()), rt)
    }

    /// Allocation size of a type under the DXIL data layout (scalars below
    /// 32 bits are 32-bit aligned).
    pub fn alloc_size(&self, t: Ty) -> u64 {
        self.size_align(t, false).0
    }
    /// Allocation size under the native 16-bit data layout (`i8:8`,
    /// `i16:16`, `f16:16`) when `native16`, else the 32-bit-aligned one.
    pub fn alloc_size_layout(&self, t: Ty, native16: bool) -> u64 {
        self.size_align(t, native16).0
    }
    fn size_align(&self, t: Ty, native16: bool) -> (u64, u64) {
        match &self.types[t.0 as usize] {
            TypeDef::Int(w) if *w > 32 => (8, 8),
            TypeDef::Int(8) if native16 => (1, 1),
            TypeDef::Int(16) | TypeDef::Half if native16 => (2, 2),
            TypeDef::Double => (8, 8),
            TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Ptr(..) => (4, 4),
            TypeDef::Array(n, e) => {
                let (s, a) = self.size_align(*e, native16);
                (n * s, a)
            }
            TypeDef::Struct(_, f) => {
                let (mut off, mut al) = (0u64, 1u64);
                for &x in f {
                    let (s, a) = self.size_align(x, native16);
                    off = off.div_ceil(a) * a + s;
                    al = al.max(a);
                }
                (off.div_ceil(al) * al, al)
            }
            _ => (0, 1),
        }
    }
    /// Total allocation size of the global variables in `addrspace`
    /// (3: thread-group shared memory).
    pub fn global_bytes(&self, addrspace: u32) -> u64 {
        self.global_bytes_layout(addrspace, false)
    }
    /// [`Module::global_bytes`] under the native 16-bit layout when `native16`.
    pub fn global_bytes_layout(&self, addrspace: u32, native16: bool) -> u64 {
        self.globals.iter().filter(|g| g.addrspace == addrspace).map(|g| self.alloc_size_layout(g.ty, native16)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::dxil::{container::Stage, shader::{self, Shader}, validate};

    /// The split-wave rendezvous, once written into its caller (`inline_helpers`), keeps the shape
    /// dxil-spirv and NVIDIA's compiler need: one loop with one back edge and one exit, every
    /// atomic behind the first-lane branch, both group-shared fences on the participating path
    /// only (the no-partner edge skips them), and no helper call or function left.
    #[test]
    fn inlined_rendezvous_is_one_loop_with_one_exit_and_first_lane_atomics() {
        let mut m = Module::new();
        m.define_entry("main");
        let word = m.i32();
        let own = m.global("own", word, 3, None, false, 4);
        let other = m.global("other", word, 3, None, false, 4);
        let epoch = m.i32c(1);
        let partners = m.i32c(32);
        let prior = m.i32c(0);
        let status = m.spin_wait(own, other, epoch, partners, prior);
        m.store(own, status, 4);
        m.ret();
        m.inline_helpers();
        let (order, pos) = m.block_layout();
        let op = |m: &Module, i: u32| m.insts[i as usize].op.clone();
        let calls = |m: &Module, name: &str| -> Vec<(usize, u32)> {
            order.iter().flat_map(|&b| m.blocks[b].iter().map(move |&i| (b, i)))
                .filter(|&(_, i)| matches!(op(m, i), Op::Call(f, _) if m.funcs[f as usize].name == name)).collect()
        };
        assert!(calls(&m, SPIN_WAIT).is_empty(), "the rendezvous is still a call");
        assert!(m.funcs.iter().all(|f| f.helper_body.is_none()));

        // one back edge (to a block holding the poll counter's phi) and one edge out of the loop
        let back: Vec<(usize, usize)> = order.iter()
            .flat_map(|&u| m.successors(u).into_iter().map(move |v| (u, v.0 as usize)))
            .filter(|&(u, v)| pos[v].unwrap() <= pos[u].unwrap()).collect();
        assert_eq!(back.len(), 1, "one back edge: {back:?}");
        let (latch, header) = back[0];
        assert!(matches!(op(&m, m.blocks[header][0]), Op::Phi(_)), "the loop header starts with the poll counter");
        // the loop: the header and every block that reaches the latch without passing the header
        let mut body = vec![header, latch];
        let mut work = vec![latch];
        while let Some(x) = work.pop() {
            for &p in &order {
                if x != header && m.successors(p).contains(&Block(x as u32)) && !body.contains(&p) {
                    body.push(p);
                    work.push(p);
                }
            }
        }
        let exits: Vec<(usize, usize)> = body.iter()
            .flat_map(|&u| m.successors(u).into_iter().map(move |v| (u, v.0 as usize)))
            .filter(|(_, v)| !body.contains(v)).collect();
        assert_eq!(exits.len(), 1, "one way out of the polling loop: {exits:?}");

        // every atomic sits in a block entered only from a branch on the first lane
        let first = calls(&m, "dx.op.waveIsFirstLane");
        assert_eq!(first.len(), 1);
        let first = Value::Inst(first[0].1);
        let preds = |b: usize| -> Vec<usize> { order.iter().copied().filter(|&p| m.successors(p).contains(&Block(b as u32))).collect() };
        let mut atomics = 0;
        for &b in &order {
            for &i in &m.blocks[b] {
                if !matches!(op(&m, i), Op::AtomicRmw(..) | Op::CmpXchg(..)) {
                    continue;
                }
                atomics += 1;
                let p = preds(b);
                assert_eq!(p.len(), 1, "atomic block {b}: one predecessor");
                let term = *m.blocks[p[0]].last().unwrap();
                assert!(matches!(op(&m, term), Op::CondBr(c, t, _) if t.0 as usize == b && (c == first || {
                    // (the timeout CAS: first lane and out of budget)
                    matches!(c, Value::Inst(ci) if matches!(op(&m, ci), Op::Bin(BinOp::And, _, f, _) if f == first))
                })), "atomic block {b} is not behind the first-lane branch");
            }
        }
        assert_eq!(atomics, 3, "the arrival add, the poll and the timeout CAS");

        // two fences, on the participating path only; the no-partner edge goes around both
        let fences = calls(&m, "dx.op.barrier");
        assert_eq!(fences.len(), 2);
        let entry_fence = fences.iter().map(|&(b, _)| b).min_by_key(|&b| pos[b]).unwrap();
        let p = preds(entry_fence);
        assert_eq!(p.len(), 1);
        let Op::CondBr(_, t, skip) = op(&m, *m.blocks[p[0]].last().unwrap()) else { panic!("participation is a branch") };
        assert_eq!(t.0 as usize, entry_fence);
        let skip = skip.0 as usize;
        assert!(!fences.iter().any(|&(b, _)| b == skip), "the no-partner edge passes no fence");
        assert!(matches!(op(&m, m.blocks[skip][0]), Op::Phi(_)), "it joins the participating path at the end");
    }

    #[test]
    fn block_layout_orders_shared_targets_and_back_edges_once() {
        let mut m = Module::new();
        let head = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let dead = m.new_block();
        let (key, zero, one) = (m.i32c(3), m.i32c(0), m.i32c(1));
        m.switch(key, exit, &[(zero, head), (one, exit)]);
        m.set_block(head);
        m.br(latch);
        m.set_block(latch);
        let cond = m.i1c(true);
        m.cond_br(cond, head, exit);
        m.set_block(exit);
        m.ret();
        let (order, pos) = m.block_layout();
        assert_eq!(order, [0, head.0 as usize, latch.0 as usize, exit.0 as usize]);
        assert_eq!(pos[dead.0 as usize], None);
        assert_eq!(m.successors(0), [exit, head, exit]);
    }

    #[test]
    fn sign_extension_does_not_intern_unrelated_integer_types() {
        let mut wide = Module::new();
        let signed = wide.i32c(u32::MAX);
        let i64 = wide.i64();
        wide.cast(CastOp::SExt, signed, i64);
        assert!(!wide.type_ids.contains_key(&TypeDef::Int(1)));

        let mut narrow = Module::new();
        let bit = narrow.i1c(true);
        let i16 = narrow.int(16);
        narrow.cast(CastOp::SExt, bit, i16);
        assert!(!narrow.type_ids.contains_key(&TypeDef::Int(64)));
    }

    #[test]
    fn sign_extension_from_i1_to_i64_still_uses_i32() {
        let mut module = Module::new();
        let bit = module.i1c(true);
        let i64 = module.i64();
        module.cast(CastOp::SExt, bit, i64);

        let [first, second] = module.insts.as_slice() else { panic!("expected two casts") };
        assert!(matches!(first.op, Op::Cast(CastOp::SExt, source, ty)
            if source == bit && module.int_width(ty) == Some(32)));
        assert!(matches!(second.op, Op::Cast(CastOp::SExt, Value::Inst(0), ty) if ty == i64));
    }

    fn symtab_names(bc: &[u8]) -> Vec<String> {
        fn walk(b: &super::super::bitreader_tests::Block, out: &mut Vec<String>) {
            if b.id == BLOCK_VALUE_SYMTAB {
                out.extend(b.records_with(VST_CODE_ENTRY).iter().map(|ops| String::from_utf8(ops[1..].iter().map(|&x| x as u8).collect()).unwrap()));
            }
            b.blocks.iter().for_each(|c| walk(c, out));
        }
        let mut out = Vec::new();
        walk(&super::super::bitreader_tests::parse(bc), &mut out);
        out
    }

    #[test]
    fn unused_scalar_constants_produce_identical_bitcode() {
        let build = |with_dead: bool| {
            let mut m = Module::new();
            m.define_entry("main");
            let (entry, merge, i32) = (m.entry_block(), m.new_block(), m.i32());
            let (c_i, c_f, c_md) = (m.i32c(7), m.f32c(1.0f32.to_bits()), m.i32c(99));
            let _ = m.md_value(c_md);
            let sum = m.bin(BinOp::Add, c_i, c_i);
            let _ = m.fbin(BinOp::Add, c_f, c_f, fmf::NONE);
            m.br(merge); m.set_block(merge);
            let phi = m.phi(i32); m.add_incoming(phi, sum, entry); m.ret();
            let mut dead = Vec::new();
            if with_dead {
                for k in 0..256u32 { dead.extend([m.i32c(10_000 + k), m.f32c((2.0f32 + k as f32).to_bits())]); }
                let unreach = m.new_block(); m.set_block(unreach);
                let (c_u, c_phi) = (m.i32c(0xDEAD_0001), m.i32c(0xDEAD_0002));
                let _ = m.bin(BinOp::Add, c_u, c_u); m.br(merge);
                m.add_incoming(phi, c_phi, unreach); dead.extend([c_u, c_phi]);
            }
            (m, [c_i, c_f, c_md], dead)
        };
        let ((mut clean, _, _), (mut noisy, live, dead)) = (build(false), build(true));
        let (order, pos) = noisy.block_layout(); let (_, _, cused) = noisy.live_values(&order, &pos);
        for v in live { let Value::Const(c) = v else { unreachable!() }; assert!(cused[c as usize]); }
        for v in dead { let Value::Const(c) = v else { unreachable!() }; assert!(!cused[c as usize]); }
        assert_eq!(clean.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap(), noisy.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap());
    }

    #[test]
    fn dead_aggregate_does_not_retain_unused_global_while_live_global_init_is_kept() {
        let mut m = Module::new(); m.define_entry("main");
        let i32 = m.i32();
        let (inner_ty, p_i32) = (m.array(2, i32), m.ptr(i32, 0));
        let (outer_ty, dead_arr_ty) = (m.array(2, inner_ty), m.array(1, p_i32));
        let (a0, a1, a2, a3, z, d_val) = (m.i32c(11), m.i32c(22), m.i32c(33), m.i32c(44), m.i32c(0), m.i32c(77));
        let (r0, r1) = (m.aggregate(inner_ty, &[a0, a1]), m.aggregate(inner_ty, &[a2, a3]));
        let live_init = m.aggregate(outer_ty, &[r0, r1]);
        let g_live = m.global("live_tbl", outer_ty, 0, Some(live_init), true, 4);
        let p = m.gep(g_live, &[z, z, z]); let _ = m.load(p, 4); m.ret();
        let g_dead_inner = m.global("dead_inner_sym", i32, 0, Some(d_val), true, 4);
        let dead_agg = m.aggregate(dead_arr_ty, &[g_dead_inner]);
        let g_dead = m.global("dead_outer_sym", dead_arr_ty, 0, Some(dead_agg), true, 4);
        let (order, pos) = m.block_layout(); let (gused, _, cused) = m.live_values(&order, &pos);
        let (Value::Global(gl), Value::Global(gd), Value::Global(gdi)) = (g_live, g_dead, g_dead_inner) else { unreachable!() };
        assert!(gused[gl as usize] && !gused[gd as usize] && !gused[gdi as usize], "globals: {gused:?}");
        for v in [a0, a1, a2, a3, r0, r1, live_init, z] { let Value::Const(c) = v else { unreachable!() }; assert!(cused[c as usize]); }
        for v in [d_val, dead_agg] { let Value::Const(c) = v else { unreachable!() }; assert!(!cused[c as usize]); }
        let bc = m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap();
        assert_eq!(bc, m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap());
        let names = symtab_names(&bc);
        assert!(names.iter().any(|n| n == "live_tbl") && !names.iter().any(|n| n == "dead_outer_sym" || n == "dead_inner_sym"), "{names:?}");
    }

    #[test]
    fn pruned_direct_dxil_shader_with_live_table_and_dead_constants_validates() {
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let (uav, i32) = (s.raw_uav(0, 0), s.m.i32());
        let (at, p_i32) = (s.m.array(4, i32), s.m.ptr(i32, 0));
        let vals = [s.m.i32c(10), s.m.i32c(20), s.m.i32c(30), s.m.i32c(40)];
        let init = s.m.aggregate(at, &vals); let tbl = s.m.global("live_tbl", at, 0, Some(init), true, 4);
        let tid = s.thread_id_in_group(0);
        let (c0, c2, c3) = (s.m.i32c(0), s.m.i32c(2), s.m.i32c(3));
        let idx = s.m.bin(BinOp::And, tid, c3); let ptr = s.m.gep(tbl, &[c0, idx]);
        let loaded = s.m.load(ptr, 4); let off = s.m.bin(BinOp::Shl, tid, c2);
        s.raw_store(uav, off, &[loaded]);
        for k in 0..64u32 { let _ = s.m.i32c(10_000 + k); }
        let d0 = s.m.i32c(9999); let g_dead = s.m.global("dead_inner_tbl", i32, 0, Some(d0), true, 4);
        let d_arr = s.m.array(1, p_i32); let _dead_agg = s.m.aggregate(d_arr, &[g_dead]);
        let dxil = s.try_finish([1, 1, 1], None).expect("try_finish must succeed");
        assert!(dxil.len() >= 32 && &dxil[..4] == b"DXBC");
        if crate::gpu::recomp::dxc::create_instance().is_some() {
            validate::validate(&dxil).expect("pruned DXIL shader must validate");
            let dis = validate::disassemble(&dxil).expect("disassemble pruned DXIL shader");
            assert!(dis.contains("@live_tbl") && !dis.contains("@dead_inner_tbl"), "unexpected globals:\n{dis}");
        }
    }
}
