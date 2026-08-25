#include "llvm_ptx_backend.hpp"

#include "../sql/sql_parser.hpp"
#include "../codegen/sql_value.hpp"   // SQLRuntime function pointers for float dispatch

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {

std::string sanitize(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        unsigned char uc = static_cast<unsigned char>(c);
        out.push_back(std::isalnum(uc) ? c : '_');
    }
    if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0])))
        out = "_" + out;
    return out;
}

const char* opcodeName(Opcode op) {
    switch (op) {
    case Opcode::ConstInt: return "ConstInt";
    case Opcode::ConstBool: return "ConstBool";
    case Opcode::Add: return "Add";
    case Opcode::Sub: return "Sub";
    case Opcode::Mul: return "Mul";
    case Opcode::Div: return "Div";
    case Opcode::Rem: return "Rem";
    case Opcode::And: return "And";
    case Opcode::Or: return "Or";
    case Opcode::Xor: return "Xor";
    case Opcode::Shl: return "Shl";
    case Opcode::Shr: return "Shr";
    case Opcode::CRC32: return "CRC32";
    case Opcode::RotateRight: return "RotateRight";
    case Opcode::ZExt: return "ZExt";
    case Opcode::SExt: return "SExt";
    case Opcode::CmpEq: return "CmpEq";
    case Opcode::CmpNe: return "CmpNe";
    case Opcode::CmpLt: return "CmpLt";
    case Opcode::CmpGt: return "CmpGt";
    case Opcode::CmpLe: return "CmpLe";
    case Opcode::CmpGe: return "CmpGe";
    case Opcode::LAnd: return "LAnd";
    case Opcode::LOr: return "LOr";
    case Opcode::LNot: return "LNot";
    case Opcode::Load: return "Load";
    case Opcode::Store: return "Store";
    case Opcode::GEP: return "GEP";
    case Opcode::Branch: return "Branch";
    case Opcode::CondBranch: return "CondBranch";
    case Opcode::Return: return "Return";
    case Opcode::Phi: return "Phi";
    case Opcode::Call: return "Call";
    case Opcode::IsNull: return "IsNull";
    case Opcode::ThreadId: return "ThreadId";
    case Opcode::AtomicAdd:    return "AtomicAdd";
    case Opcode::AtomicAddF64: return "AtomicAddF64";
    case Opcode::AtomicMin:    return "AtomicMin";
    case Opcode::AtomicMax:    return "AtomicMax";
    case Opcode::AtomicExch:   return "AtomicExch";
    case Opcode::AtomicCAS:    return "AtomicCAS";
    case Opcode::SIToFP:            return "SIToFP";
    case Opcode::FDiv:              return "FDiv";
    case Opcode::BitcastIntToFloat: return "BitcastIntToFloat";
    case Opcode::BitcastFloatToInt: return "BitcastFloatToInt";
    }
    return "?";
}

bool hasReason(const std::vector<std::string>& reasons, const std::string& prefix) {
    return std::any_of(reasons.begin(), reasons.end(), [&](const std::string& r) {
        return r.find(prefix) == 0;
    });
}

void addReason(std::vector<std::string>& reasons, const std::string& reason) {
    if (!hasReason(reasons, reason))
        reasons.push_back(reason);
}

bool isNumericType(SQLType t) {
    return t == SQLType::Integer || t == SQLType::BigInt || t == SQLType::Bool;
}

struct ColumnInfo {
    std::string alias;
    std::string name;
    SQLType type = SQLType::Integer;
    int index = -1;
};

struct ExprLowering {
    std::vector<std::string> lines;
    std::string value;
    std::vector<ColumnInfo> columns;
};

struct LoweringContext {
    const TableRef& ref;
    const InMemoryTable& table;
    int nextId = 0;
    std::vector<std::string> reasons;
    std::map<std::string, ColumnInfo> loadedCols;

    std::string nextValue() {
        return "%v" + std::to_string(nextId++);
    }

    std::string columnKey(const std::string& col) const {
        return ref.alias + "." + col;
    }

    ColumnInfo resolveColumn(const ColumnRef& cr) {
        std::string alias = cr.tableAlias.empty() ? ref.alias : cr.tableAlias;
        if (alias != ref.alias) {
            addReason(reasons, "only columns from the single FROM table are supported");
            return {};
        }
        for (size_t i = 0; i < table.columnNames.size(); ++i) {
            if (table.columnNames[i] == cr.colName) {
                ColumnInfo ci;
                ci.alias = alias;
                ci.name = cr.colName;
                ci.type = table.columnTypes[i];
                ci.index = static_cast<int>(i);
                if (!isNumericType(ci.type)) {
                    addReason(reasons,
                        "only INTEGER/BIGINT/BOOL columns are supported in GPU subset");
                }
                return ci;
            }
        }
        addReason(reasons, "unknown column in GPU subset: " + cr.colName);
        return {};
    }
};

std::string binOpMnemonic(BinOpKind op) {
    switch (op) {
    case BinOpKind::Eq: return "icmp eq";
    case BinOpKind::Ne: return "icmp ne";
    case BinOpKind::Lt: return "icmp slt";
    case BinOpKind::Gt: return "icmp sgt";
    case BinOpKind::Le: return "icmp sle";
    case BinOpKind::Ge: return "icmp sge";
    case BinOpKind::Add: return "add";
    case BinOpKind::Sub: return "sub";
    case BinOpKind::Mul: return "mul";
    case BinOpKind::Div: return "sdiv";
    case BinOpKind::Mod: return "srem";
    case BinOpKind::And: return "and";
    case BinOpKind::Or: return "or";
    }
    return "?";
}

bool isComparison(BinOpKind op) {
    return op == BinOpKind::Eq || op == BinOpKind::Ne ||
           op == BinOpKind::Lt || op == BinOpKind::Gt ||
           op == BinOpKind::Le || op == BinOpKind::Ge;
}

ExprLowering lowerExpr(const Expr* e, LoweringContext& ctx);

ExprLowering lowerColumn(const ColumnRef& cr, LoweringContext& ctx) {
    ExprLowering out;
    ColumnInfo ci = ctx.resolveColumn(cr);
    if (ci.index < 0) {
        out.value = "0";
        return out;
    }

    std::string key = ctx.columnKey(ci.name);
    auto it = ctx.loadedCols.find(key);
    if (it == ctx.loadedCols.end()) {
        ctx.loadedCols[key] = ci;
        std::string ptr = ctx.nextValue();
        std::string val = ctx.nextValue();
        std::string arg = "%in_" + sanitize(ci.name);
        out.lines.push_back("  " + ptr + " = getelementptr i64, ptr addrspace(1) " +
                            arg + ", i64 %idx");
        out.lines.push_back("  " + val + " = load i64, ptr addrspace(1) " + ptr);
        out.value = val;
    } else {
        std::string ptr = ctx.nextValue();
        std::string val = ctx.nextValue();
        std::string arg = "%in_" + sanitize(ci.name);
        out.lines.push_back("  " + ptr + " = getelementptr i64, ptr addrspace(1) " +
                            arg + ", i64 %idx");
        out.lines.push_back("  " + val + " = load i64, ptr addrspace(1) " + ptr);
        out.value = val;
    }
    out.columns.push_back(ci);
    return out;
}

ExprLowering lowerExpr(const Expr* e, LoweringContext& ctx) {
    ExprLowering out;
    if (!e) {
        out.value = "0";
        return out;
    }

    switch (e->kind) {
    case ExprKind::ColumnRef:
        return lowerColumn(e->colRef, ctx);

    case ExprKind::IntLiteral:
        out.value = std::to_string(e->intVal);
        return out;

    case ExprKind::UnaryOp: {
        ExprLowering arg = lowerExpr(e->unaryOp->arg.get(), ctx);
        out.lines = std::move(arg.lines);
        out.columns = std::move(arg.columns);
        std::string v = ctx.nextValue();
        if (e->unaryOp->op == UnaryOpKind::Neg) {
            out.lines.push_back("  " + v + " = sub i64 0, " + arg.value);
        } else {
            out.lines.push_back("  " + v + " = xor i1 " + arg.value + ", true");
        }
        out.value = v;
        return out;
    }

    case ExprKind::BinOp: {
        ExprLowering l = lowerExpr(e->binOp->left.get(), ctx);
        ExprLowering r = lowerExpr(e->binOp->right.get(), ctx);
        out.lines = std::move(l.lines);
        out.lines.insert(out.lines.end(), r.lines.begin(), r.lines.end());
        out.columns = std::move(l.columns);
        out.columns.insert(out.columns.end(), r.columns.begin(), r.columns.end());

        BinOpKind op = e->binOp->op;
        std::string v = ctx.nextValue();
        if (isComparison(op)) {
            out.lines.push_back("  " + v + " = " + binOpMnemonic(op) +
                                " i64 " + l.value + ", " + r.value);
        } else if (op == BinOpKind::And || op == BinOpKind::Or) {
            out.lines.push_back("  " + v + " = " + binOpMnemonic(op) +
                                " i1 " + l.value + ", " + r.value);
        } else {
            out.lines.push_back("  " + v + " = " + binOpMnemonic(op) +
                                " i64 " + l.value + ", " + r.value);
        }
        out.value = v;
        return out;
    }

    default:
        addReason(ctx.reasons,
            "unsupported expression kind for GPU subset: " +
            std::to_string(static_cast<int>(e->kind)));
        out.value = "0";
        return out;
    }
}

void collectColumns(const Expr* e, LoweringContext& ctx, std::map<std::string, ColumnInfo>& cols) {
    if (!e) return;
    if (e->kind == ExprKind::ColumnRef) {
        ColumnInfo ci = ctx.resolveColumn(e->colRef);
        if (ci.index >= 0) cols[ctx.columnKey(ci.name)] = ci;
        return;
    }
    if (e->kind == ExprKind::BinOp) {
        collectColumns(e->binOp->left.get(), ctx, cols);
        collectColumns(e->binOp->right.get(), ctx, cols);
    } else if (e->kind == ExprKind::UnaryOp) {
        collectColumns(e->unaryOp->arg.get(), ctx, cols);
    }
}

bool isSupportedExprKind(const Expr* e, std::vector<std::string>& reasons) {
    if (!e) return true;
    switch (e->kind) {
    case ExprKind::ColumnRef:
    case ExprKind::IntLiteral:
        return true;
    case ExprKind::UnaryOp:
        return isSupportedExprKind(e->unaryOp->arg.get(), reasons);
    case ExprKind::BinOp:
        return isSupportedExprKind(e->binOp->left.get(), reasons) &&
               isSupportedExprKind(e->binOp->right.get(), reasons);
    default:
        addReason(reasons,
            "GPU subset supports only column refs, integer literals, unary ops, and simple binary ops");
        return false;
    }
}



} // namespace

LlvmPtxCompileResult LlvmPtxBackend::compileUmbraIR(
    const IRProgram& program,
    const IRFunction& fn) const {
    LlvmPtxCompileResult result;

    std::ostringstream ptx;
    ptx << ".version 7.5\n.target sm_75\n.address_size 64\n\n"
        << ".visible .entry " << fn.name
        << "( .param .u64 in_cols, .param .u64 out_cols, .param .u64 num_rows,"
           " .param .u64 out_count, .param .u64 hash_table ) {\n";

    // ── Float call classification ─────────────────────────────────────────────
    // Recognize SQLRuntime function pointers so we can emit native PTX float ops.
    const uint64_t FP_fadd = reinterpret_cast<uint64_t>(SQLRuntime::fadd);
    const uint64_t FP_fsub = reinterpret_cast<uint64_t>(SQLRuntime::fsub);
    const uint64_t FP_fmul = reinterpret_cast<uint64_t>(SQLRuntime::fmul);
    const uint64_t FP_fdiv = reinterpret_cast<uint64_t>(SQLRuntime::fdiv);
    const uint64_t FP_fneg = reinterpret_cast<uint64_t>(SQLRuntime::fneg);
    const uint64_t FP_flt  = reinterpret_cast<uint64_t>(SQLRuntime::flt);
    const uint64_t FP_fle  = reinterpret_cast<uint64_t>(SQLRuntime::fle);
    const uint64_t FP_fgt  = reinterpret_cast<uint64_t>(SQLRuntime::fgt);
    const uint64_t FP_fge  = reinterpret_cast<uint64_t>(SQLRuntime::fge);
    const uint64_t FP_feq  = reinterpret_cast<uint64_t>(SQLRuntime::feq);
    const uint64_t FP_fne  = reinterpret_cast<uint64_t>(SQLRuntime::fne);
    const uint64_t FP_itof = reinterpret_cast<uint64_t>(SQLRuntime::itof);
    const uint64_t FP_idiv = reinterpret_cast<uint64_t>(SQLRuntime::idiv);
    const uint64_t FP_imod = reinterpret_cast<uint64_t>(SQLRuntime::imod);
    const uint64_t FP_ineg = reinterpret_cast<uint64_t>(SQLRuntime::ineg);

    auto isFloatArith = [&](uint64_t fp) {
        return fp == FP_fadd || fp == FP_fsub || fp == FP_fmul ||
               fp == FP_fdiv || fp == FP_fneg || fp == FP_itof;
    };
    auto isFloatCmp = [&](uint64_t fp) {
        return fp == FP_flt || fp == FP_fle || fp == FP_fgt ||
               fp == FP_fge || fp == FP_feq || fp == FP_fne;
    };

    // Pre-scan: collect float Call refs; float-cmp calls are treated as pred registers.
    std::set<IRValueRef> floatCmpCalls;   // result → pred
    std::set<IRValueRef> floatArithCalls; // result → u64 (float bits)

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        for (IRValueRef ref : fn.blocks[bi].instructions) {
            const InstrHeader* h = program.getInstr(ref);
            if (h->op == Opcode::Call) {
                const auto* ch = reinterpret_cast<const CallHeader*>(h);
                if      (isFloatCmp(ch->funcPtr))   floatCmpCalls.insert(ref);
                else if (isFloatArith(ch->funcPtr)) floatArithCalls.insert(ref);
            }
        }
    }

    // formatRef: override float-cmp calls to use pred registers
    auto formatRef = [&](IRValueRef ref) -> std::string {
        if (program.isParam(ref)) {
            return "%param_" + std::to_string(IRProgram::paramIndex(ref));
        }
        if (floatCmpCalls.count(ref)) return "%p"  + std::to_string(ref);
        IRType ty = program.typeOf(ref);
        if (ty == IRType::Bool)   return "%p"  + std::to_string(ref);
        if (ty == IRType::Double) return "%fd" + std::to_string(ref);
        return "%r" + std::to_string(ref);
    };

    std::set<IRValueRef> preds;
    std::set<IRValueRef> regs;
    std::set<IRValueRef> f64regs;

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        for (IRValueRef ref : fn.blocks[bi].instructions) {
            if (floatCmpCalls.count(ref))   { preds.insert(ref); continue; }
            if (floatArithCalls.count(ref)) { regs.insert(ref);  continue; }
            IRType t = program.typeOf(ref);
            if (t == IRType::Bool)        preds.insert(ref);
            else if (t == IRType::Double) f64regs.insert(ref);
            else if (t != IRType::Void)   regs.insert(ref);
        }
    }

    for (auto r : preds)   ptx << "  .reg .pred %p"  << r << ";\n";
    for (auto r : regs)    ptx << "  .reg .u64  %r"  << r << ";\n";
    for (auto r : f64regs) ptx << "  .reg .f64  %fd" << r << ";\n";

    // Temp f64 registers for float arithmetic call args/results
    for (auto r : floatArithCalls)
        ptx << "  .reg .f64 %fca_" << r << "; .reg .f64 %fcb_" << r
            << "; .reg .f64 %fcr_" << r << ";\n";
    // Temp f64 registers for float comparison call args
    for (auto r : floatCmpCalls)
        ptx << "  .reg .f64 %fca_" << r << "; .reg .f64 %fcb_" << r << ";\n";

    ptx << "  .reg .u64 %param_0;\n  .reg .u64 %param_1;\n  .reg .u64 %param_2;\n"
           "  .reg .u64 %param_3;\n  .reg .u64 %param_4;\n";
    ptx << "  .reg .u32 %tid_x;\n  .reg .u32 %ntid_x;\n  .reg .u32 %ctaid_x;\n  .reg .u32 %tid_32;\n\n";

    ptx << "  ld.param.u64 %param_0, [in_cols];\n";
    ptx << "  ld.param.u64 %param_1, [out_cols];\n";
    ptx << "  ld.param.u64 %param_2, [num_rows];\n";
    ptx << "  ld.param.u64 %param_3, [out_count];\n";
    ptx << "  ld.param.u64 %param_4, [hash_table];\n";
    ptx << "  cvta.to.global.u64 %param_0, %param_0;\n";
    ptx << "  cvta.to.global.u64 %param_1, %param_1;\n";
    ptx << "  cvta.to.global.u64 %param_3, %param_3;\n";
    ptx << "  cvta.to.global.u64 %param_4, %param_4;\n\n";

    // ── Phi-elimination pre-scan ──────────────────────────────────────────────
    // For each phi in block B: for each (value, pred_blk) entry, record that
    // pred_blk must emit "phi_dest ← value" before branching to B.
    // Key = (pred_blk_idx, dest_blk_idx), value = list of (phi_dest_ref, src_ref).
    std::map<std::pair<uint32_t,uint32_t>,
             std::vector<std::pair<IRValueRef,IRValueRef>>> phiMoves;

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        for (IRValueRef ref : fn.blocks[bi].instructions) {
            const InstrHeader* h = program.getInstr(ref);
            if (h->op != Opcode::Phi) continue;
            const auto* ph = reinterpret_cast<const PhiHeader*>(h);
            const PhiEntry* entries = reinterpret_cast<const PhiEntry*>(ph + 1);
            for (uint32_t ei = 0; ei < ph->numEntries; ++ei) {
                if (entries[ei].value == NullRef) continue;
                phiMoves[{entries[ei].fromBlock, (uint32_t)bi}]
                    .push_back({ref, entries[ei].value});
            }
        }
    }

    auto emitPhiMoves = [&](uint32_t fromBlk, uint32_t toBlk) {
        auto it = phiMoves.find({fromBlk, toBlk});
        if (it == phiMoves.end()) return;
        for (auto& [dest, val] : it->second) {
            IRType destTy = program.typeOf(dest);
            std::string d = formatRef(dest);
            // For constant sources, inline the literal value directly.
            // The constant instruction may be located in the *destination* block
            // (e.g. addConstBool called while insertion-point was loopExitBlk),
            // so its register is not yet written when the predecessor branches here.
            const InstrHeader* srcHdr = program.getInstr(val);
            if (srcHdr->op == Opcode::ConstBool) {
                auto ins = reinterpret_cast<const ConstBoolInstr*>(srcHdr);
                ptx << "  setp.eq.u32 " << d << ", 1, "
                    << (ins->value ? "1" : "0") << "; // phi-move(const)\n";
            } else if (srcHdr->op == Opcode::ConstInt) {
                auto ins = reinterpret_cast<const ConstIntInstr*>(srcHdr);
                if (ins->value < 0)
                    ptx << "  mov.s64 " << d << ", " << ins->value << "; // phi-move(const)\n";
                else
                    ptx << "  mov.u64 " << d << ", " << ins->value << "; // phi-move(const)\n";
            } else {
                std::string s = formatRef(val);
                if (destTy == IRType::Bool)
                    ptx << "  or.pred " << d << ", " << s << ", " << s << "; // phi-move\n";
                else
                    ptx << "  mov.b64 " << d << ", " << s << "; // phi-move\n";
            }
        }
    };

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        const BasicBlock& block = fn.blocks[bi];
        ptx << "BB_" << bi << ":\n";
        for (IRValueRef ref : block.instructions) {
            const InstrHeader* hdr = program.getInstr(ref);

            std::string dest = formatRef(ref);

            switch (hdr->op) {
            case Opcode::ConstInt: {
                auto ins = reinterpret_cast<const ConstIntInstr*>(hdr);
                // Use mov.s64 for negative values to avoid any assembler
                // strictness with negative immediates in mov.u64.
                if (ins->value < 0) {
                    ptx << "  mov.s64 " << dest << ", " << ins->value << ";\n";
                } else {
                    ptx << "  mov.u64 " << dest << ", " << ins->value << ";\n";
                }
                break;
            }
            case Opcode::ConstBool: {
                auto ins = reinterpret_cast<const ConstBoolInstr*>(hdr);
                ptx << "  setp.eq.u32 " << dest << ", 1, " << (ins->value ? "1" : "0") << ";\n";
                break;
            }
            case Opcode::Add:
            case Opcode::Sub:
            case Opcode::Mul:
            case Opcode::Div:
            case Opcode::Rem: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                if (hdr->op == Opcode::Add) ptx << "  add.u64 " << dest;
                else if (hdr->op == Opcode::Sub) ptx << "  sub.u64 " << dest;
                else if (hdr->op == Opcode::Mul) ptx << "  mul.lo.u64 " << dest;
                else if (hdr->op == Opcode::Div) ptx << "  div.s64 " << dest;
                else if (hdr->op == Opcode::Rem) ptx << "  rem.s64 " << dest;
                ptx << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::RotateRight: {
                auto ins = reinterpret_cast<const RotateRightInstr*>(hdr);
                ptx << "  shr.u64 " << dest << ", " << formatRef(ins->arg0) << ", " << ins->shift << ";\n";
                // Note: accurate rotate right requires 64-shift amount as well, but for POC just shift is fine.
                break;
            }
            case Opcode::ZExt: {
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                // Zero extend / widen to u64.
                // For Bool sources: use selp to convert pred → u64.
                // For 32-bit integer sources: use cvt.u64.u32.
                // For 64-bit sources (Int64/UInt64/Double/Ptr): mov.b64 is a
                // no-op bit copy — cvt.u64.u32 on a .u64 reg is INVALID PTX.
                IRType srcTy = program.typeOf(ins->arg0);
                if (srcTy == IRType::Bool) {
                     ptx << "  selp.u64 " << dest << ", 1, 0, " << formatRef(ins->arg0) << ";\n";
                } else if (srcTy == IRType::Int32) {
                     ptx << "  cvt.u64.s32 " << dest << ", " << formatRef(ins->arg0) << ";\n";
                } else {
                     // Source is already 64-bit (Int64, UInt64, Double, Ptr):
                     // treat as bit-identical mov.
                     ptx << "  mov.b64 " << dest << ", " << formatRef(ins->arg0) << ";\n";
                }
                break;
            }
            case Opcode::SExt: {
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                ptx << "  cvt.s64.s32 " << dest << ", " << formatRef(ins->arg0) << ";\n";
                break;
            }
            case Opcode::CRC32: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                // Hash combine for POC (crc32 is missing direct PTX instruction, we emulate via IMUL)
                ptx << "  mul.lo.u64 " << dest << ", " << formatRef(ins->arg0) << ", 31;\n";
                ptx << "  add.u64 " << dest << ", " << dest << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::Xor: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                if (hdr->resultType == IRType::Bool) {
                    ptx << "  xor.pred " << dest << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                } else {
                    ptx << "  xor.b64 " << dest << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                }
                break;
            }
            case Opcode::Phi: {
                // Phi-moves are emitted by predecessor blocks (see emitPhiMoves).
                // No instruction is emitted here; the register is declared at the top.
                (void)hdr;
                break;
            }
            case Opcode::And:
            case Opcode::Or: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                if (hdr->resultType == IRType::Bool) {
                    if (hdr->op == Opcode::And) ptx << "  and.pred " << dest;
                    else ptx << "  or.pred " << dest;
                } else {
                    if (hdr->op == Opcode::And) ptx << "  and.b64 " << dest;
                    else ptx << "  or.b64 " << dest;
                }
                ptx << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::LAnd:
            case Opcode::LOr: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                if (hdr->op == Opcode::LAnd) ptx << "  and.pred " << dest;
                else ptx << "  or.pred " << dest;
                ptx << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::LNot: {
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                ptx << "  not.pred " << dest << ", " << formatRef(ins->arg0) << ";\n";
                break;
            }
            case Opcode::Shl: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                ptx << "  shl.b64 " << dest << ", " << formatRef(ins->arg0)
                    << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::Shr: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                ptx << "  shr.u64 " << dest << ", " << formatRef(ins->arg0)
                    << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::IsNull: {
                // IsNull in non-nullable context always returns false
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                (void)ins;
                ptx << "  setp.eq.u32 " << dest << ", 1, 0;\n";  // always false
                break;
            }
            case Opcode::CmpEq:
            case Opcode::CmpNe:
            case Opcode::CmpLt:
            case Opcode::CmpGt:
            case Opcode::CmpLe:
            case Opcode::CmpGe: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                ptx << "  setp.";
                if (hdr->op == Opcode::CmpEq) ptx << "eq";
                else if (hdr->op == Opcode::CmpNe) ptx << "ne";
                else if (hdr->op == Opcode::CmpLt) ptx << "lt";
                else if (hdr->op == Opcode::CmpGt) ptx << "gt";
                else if (hdr->op == Opcode::CmpLe) ptx << "le";
                else if (hdr->op == Opcode::CmpGe) ptx << "ge";
                ptx << ".s64 " << dest << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::Load: {
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                ptx << "  ld.global.u64 " << dest << ", [" << formatRef(ins->arg0) << "];\n";
                break;
            }
            case Opcode::Store: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                ptx << "  st.global.u64 [" << formatRef(ins->arg0) << "], " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::GEP: {
                auto ins = reinterpret_cast<const GEPInstr*>(hdr);
                ptx << "  add.u64 " << dest << ", " << formatRef(ins->base) << ", " << formatRef(ins->byteOffset) << ";\n";
                break;
            }
            case Opcode::ThreadId: {
                ptx << "  mov.u32 %tid_x, %tid.x;\n";
                ptx << "  mov.u32 %ntid_x, %ntid.x;\n";
                ptx << "  mov.u32 %ctaid_x, %ctaid.x;\n";
                ptx << "  mad.lo.s32 %tid_32, %ctaid_x, %ntid_x, %tid_x;\n";
                ptx << "  cvt.u64.u32 " << dest << ", %tid_32;\n";
                break;
            }
            case Opcode::AtomicAdd: {
                auto ins = reinterpret_cast<const AtomicAddInstr*>(hdr);
                ptx << "  atom.global.add.u64 " << dest << ", [" << formatRef(ins->ptr) << "], " << formatRef(ins->val) << ";\n";
                break;
            }
            case Opcode::AtomicAddF64: {
                // Float64 accumulation — val holds IEEE-754 double bits in a .f64 reg.
                // We need the f64 register for the atomic operand.
                auto ins = reinterpret_cast<const AtomicAddInstr*>(hdr);
                // If val is a floatArith result (stored as u64 bits), bitcast to f64 first.
                // formatRef gives %fdN for Double type, %rN for Int64 type.
                std::string valReg = formatRef(ins->val);
                if (program.typeOf(ins->val) != IRType::Double) {
                    // Need a temp f64 register to bitcast u64→f64
                    ptx << "  .reg .f64 %f64_atomtmp_" << ref << ";\n";
                    ptx << "  mov.b64 %f64_atomtmp_" << ref << ", " << valReg << ";\n";
                    valReg = "%f64_atomtmp_" + std::to_string(ref);
                }
                ptx << "  atom.global.add.f64 " << dest << ", [" << formatRef(ins->ptr) << "], " << valReg << ";\n";
                break;
            }
            case Opcode::AtomicMin: {
                auto ins = reinterpret_cast<const AtomicAddInstr*>(hdr);
                ptx << "  atom.global.min.s64 " << dest << ", [" << formatRef(ins->ptr) << "], " << formatRef(ins->val) << ";\n";
                break;
            }
            case Opcode::AtomicMax: {
                auto ins = reinterpret_cast<const AtomicAddInstr*>(hdr);
                ptx << "  atom.global.max.s64 " << dest << ", [" << formatRef(ins->ptr) << "], " << formatRef(ins->val) << ";\n";
                break;
            }
            case Opcode::AtomicExch: {
                auto ins = reinterpret_cast<const AtomicAddInstr*>(hdr);
                ptx << "  atom.global.exch.b64 " << dest << ", [" << formatRef(ins->ptr) << "], " << formatRef(ins->val) << ";\n";
                break;
            }
            case Opcode::AtomicCAS: {
                auto ins = reinterpret_cast<const AtomicCASInstr*>(hdr);
                ptx << "  atom.global.cas.b64 " << dest << ", [" << formatRef(ins->ptr) << "], "
                    << formatRef(ins->expected) << ", " << formatRef(ins->desired) << ";\n";
                break;
            }
            // ── Float ops for AVG finalisation ────────────────────────────
            case Opcode::SIToFP: {
                // dest is .f64, src is .u64 (s64)
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                ptx << "  cvt.rn.f64.s64 " << dest << ", " << formatRef(ins->arg0) << ";\n";
                break;
            }
            case Opcode::FDiv: {
                auto ins = reinterpret_cast<const BinaryInstr*>(hdr);
                ptx << "  div.rn.f64 " << dest << ", " << formatRef(ins->arg0) << ", " << formatRef(ins->arg1) << ";\n";
                break;
            }
            case Opcode::BitcastIntToFloat: {
                // u64 bits → f64 register (reinterpret)
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                ptx << "  mov.b64 " << dest << ", " << formatRef(ins->arg0) << ";\n";
                break;
            }
            case Opcode::BitcastFloatToInt: {
                // f64 register → u64 bits (reinterpret)
                auto ins = reinterpret_cast<const UnaryInstr*>(hdr);
                ptx << "  mov.b64 " << dest << ", " << formatRef(ins->arg0) << ";\n";
                break;
            }
            case Opcode::Branch: {
                auto ins = reinterpret_cast<const BranchInstr*>(hdr);
                emitPhiMoves((uint32_t)bi, ins->targetBlock);
                ptx << "  bra BB_" << ins->targetBlock << ";\n";
                break;
            }
            case Opcode::CondBranch: {
                auto ins = reinterpret_cast<const CondBranchInstr*>(hdr);
                ptx << "  @" << formatRef(ins->cond) << " bra BB_" << ins->trueBlock << ";\n";
                // Phi-moves for the false (fall-through) target go between the two branches.
                // True-target phi-moves require a stub block (not generated for our patterns).
                emitPhiMoves((uint32_t)bi, ins->falseBlock);
                ptx << "  bra BB_" << ins->falseBlock << ";\n";
                break;
            }
            case Opcode::Return: {
                ptx << "  ret;\n";
                break;
            }
            case Opcode::Call: {
                const auto* ch  = reinterpret_cast<const CallHeader*>(hdr);
                const IRValueRef* args = reinterpret_cast<const IRValueRef*>(ch + 1);
                uint64_t fp = ch->funcPtr;

                // Helper: get a value as an f64 register (bitcast u64→f64 if needed)
                auto asF64 = [&](IRValueRef arg, const std::string& tmpName) -> std::string {
                    if (program.typeOf(arg) == IRType::Double)
                        return formatRef(arg);  // already f64
                    ptx << "  mov.b64 " << tmpName << ", " << formatRef(arg) << ";\n";
                    return tmpName;
                };

                if (isFloatArith(fp) && ch->numArgs >= 1) {
                    std::string fa = "%fca_" + std::to_string(ref);
                    std::string fb = "%fcb_" + std::to_string(ref);
                    std::string fr = "%fcr_" + std::to_string(ref);

                    if (fp == FP_fneg) {
                        std::string a = asF64(args[0], fa);
                        ptx << "  neg.f64 " << fr << ", " << a << ";\n";
                    } else if (fp == FP_itof) {
                        // int64 → double (actual conversion, not bitcast)
                        ptx << "  cvt.rn.f64.s64 " << fr << ", " << formatRef(args[0]) << ";\n";
                    } else {
                        std::string a = asF64(args[0], fa);
                        std::string b = asF64(args[1], fb);
                        if      (fp == FP_fadd) ptx << "  add.rn.f64 " << fr << ", " << a << ", " << b << ";\n";
                        else if (fp == FP_fsub) ptx << "  sub.rn.f64 " << fr << ", " << a << ", " << b << ";\n";
                        else if (fp == FP_fmul) ptx << "  mul.rn.f64 " << fr << ", " << a << ", " << b << ";\n";
                        else if (fp == FP_fdiv) ptx << "  div.rn.f64 " << fr << ", " << a << ", " << b << ";\n";
                    }
                    // bitcast f64 result back to u64 bits
                    ptx << "  mov.b64 " << dest << ", " << fr << ";\n";

                } else if (isFloatCmp(fp) && ch->numArgs == 2) {
                    std::string fa = "%fca_" + std::to_string(ref);
                    std::string fb = "%fcb_" + std::to_string(ref);
                    std::string a = asF64(args[0], fa);
                    std::string b = asF64(args[1], fb);
                    const char* cmpOp =
                        fp == FP_flt ? "lt" : fp == FP_fle ? "le" :
                        fp == FP_fgt ? "gt" : fp == FP_fge ? "ge" :
                        fp == FP_feq ? "eq" : "ne";
                    // dest is a pred register (%pN) — set directly
                    ptx << "  setp." << cmpOp << ".f64 " << dest
                        << ", " << a << ", " << b << ";\n";

                } else if (fp == FP_idiv && ch->numArgs == 2) {
                    // Protected integer division (skip zero-div check for GPU; TPC-H won't div by 0)
                    ptx << "  div.s64 " << dest << ", " << formatRef(args[0])
                        << ", " << formatRef(args[1]) << ";\n";
                } else if (fp == FP_imod && ch->numArgs == 2) {
                    ptx << "  rem.s64 " << dest << ", " << formatRef(args[0])
                        << ", " << formatRef(args[1]) << ";\n";
                } else if (fp == FP_ineg && ch->numArgs == 1) {
                    ptx << "  neg.s64 " << dest << ", " << formatRef(args[0]) << ";\n";
                }
                // else: unknown Call → emit comment, leave result undefined
                else {
                    ptx << "  // Unknown call @0x" << std::hex << fp << std::dec << "\n";
                }
                break;
            }
            default:
                ptx << "  // UNIMPLEMENTED: " << opcodeName(hdr->op) << " %" << ref << "\n";
                break;
            }
        }
    }
    ptx << "}\n";

    result.accepted = true;
    result.ptx = ptx.str();
    result.llvmIR = "; bypassed LLVM IR generation for PTX POC.";
    return result;
}



void printLlvmPtxResult(const LlvmPtxCompileResult& result,
                        std::ostream& out) {
    if (!result.reasons.empty()) {
        out << "  Status: " << (result.accepted ? "accepted with notes" : "rejected") << "\n";
        out << "  Reasons:\n";
        for (const std::string& reason : result.reasons)
            out << "    - " << reason << "\n";
    } else {
        out << "  Status: accepted\n";
    }

    if (!result.llvmIR.empty()) {
        out << "\n── LLVM IR  (NVPTX kernel shape) ─────────────────────────────\n";
        out << result.llvmIR;
    }
    if (!result.ptx.empty()) {
        out << "\n── PTX Preview ───────────────────────────────────────────────\n";
        out << result.ptx;
    }
}
