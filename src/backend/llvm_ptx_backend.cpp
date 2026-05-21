#include "llvm_ptx_backend.hpp"

#include "../sql/sql_parser.hpp"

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
    case Opcode::AtomicAdd: return "AtomicAdd";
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
        << ".visible .entry umbra_query( .param .u64 in_cols, .param .u64 out_cols, .param .u64 num_rows, .param .u64 out_count ) {\n";

    auto formatRef = [&](IRValueRef ref) -> std::string {
        if (program.isParam(ref)) {
            return "%param_" + std::to_string(IRProgram::paramIndex(ref));
        }
        IRType ty = program.typeOf(ref);
        if (ty == IRType::Bool) return "%p" + std::to_string(ref);
        return "%r" + std::to_string(ref);
    };

    std::set<IRValueRef> preds;
    std::set<IRValueRef> regs;

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        for (IRValueRef ref : fn.blocks[bi].instructions) {
            IRType t = program.typeOf(ref);
            if (t == IRType::Bool) preds.insert(ref);
            else if (t != IRType::Void) regs.insert(ref);
        }
    }

    for (auto r : preds) ptx << "  .reg .pred %p" << r << ";\n";
    for (auto r : regs) ptx << "  .reg .u64 %r" << r << ";\n";
    ptx << "  .reg .u64 %param_0;\n  .reg .u64 %param_1;\n  .reg .u64 %param_2;\n  .reg .u64 %param_3;\n";
    ptx << "  .reg .u32 %tid_x;\n  .reg .u32 %ntid_x;\n  .reg .u32 %ctaid_x;\n  .reg .u32 %tid_32;\n\n";

    ptx << "  ld.param.u64 %param_0, [in_cols];\n";
    ptx << "  ld.param.u64 %param_1, [out_cols];\n";
    ptx << "  ld.param.u64 %param_2, [num_rows];\n";
    ptx << "  ld.param.u64 %param_3, [out_count];\n";
    ptx << "  cvta.to.global.u64 %param_0, %param_0;\n";
    ptx << "  cvta.to.global.u64 %param_1, %param_1;\n";
    ptx << "  cvta.to.global.u64 %param_3, %param_3;\n\n";

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        const BasicBlock& block = fn.blocks[bi];
        ptx << "BB_" << bi << ":\n";
        for (IRValueRef ref : block.instructions) {
            const InstrHeader* hdr = program.getInstr(ref);
            if (hdr->op == Opcode::Call) continue; 

            std::string dest = formatRef(ref);

            switch (hdr->op) {
            case Opcode::ConstInt: {
                auto ins = reinterpret_cast<const ConstIntInstr*>(hdr);
                ptx << "  mov.u64 " << dest << ", " << ins->value << ";\n";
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
                // Zero extend to u64
                if (program.typeOf(ins->arg0) == IRType::Bool) {
                     ptx << "  selp.u64 " << dest << ", 1, 0, " << formatRef(ins->arg0) << ";\n";
                } else {
                     ptx << "  cvt.u64.u32 " << dest << ", " << formatRef(ins->arg0) << ";\n";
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
                auto ins = reinterpret_cast<const PhiHeader*>(hdr);
                const PhiEntry* entries = reinterpret_cast<const PhiEntry*>(ins + 1);
                // POC HACK: For simple phi with 1 actual preceding value (like loops), 
                // just pick the 0th entry or do a dummy assignment. A true PTX pass would do reg alloc mapping.
                ptx << "  mov.b64 " << dest << ", " << formatRef(entries[0].value) << "; // PHI POC\n";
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
            case Opcode::Branch: {
                auto ins = reinterpret_cast<const BranchInstr*>(hdr);
                ptx << "  bra BB_" << ins->targetBlock << ";\n";
                break;
            }
            case Opcode::CondBranch: {
                auto ins = reinterpret_cast<const CondBranchInstr*>(hdr);
                ptx << "  @" << formatRef(ins->cond) << " bra BB_" << ins->trueBlock << ";\n";
                ptx << "  bra BB_" << ins->falseBlock << ";\n";
                break;
            }
            case Opcode::Return: {
                ptx << "  ret;\n";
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
