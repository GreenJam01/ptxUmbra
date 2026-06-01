// sql_planner.cpp - AST → operator tree implementation

#include "sql_planner.hpp"
#include <stdexcept>
#include <algorithm>
#include <map>
#include <cstring>
#include <unordered_set>

// ─── FNV-1a (must match csv_loader.hpp) ─────────────────────────────────────
static uint64_t plannerFnv1a(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

// Recursively serialize an expression to a canonical string key.
static std::string exprStructKey(const Expr* e) {
    if (!e) return "null";
    switch (e->kind) {
    case ExprKind::ColumnRef:
        return e->colRef.tableAlias + "." + e->colRef.colName;
    case ExprKind::IntLiteral:
        return "i:" + std::to_string(e->intVal);
    case ExprKind::FloatLiteral:
        return "f:" + std::to_string(e->floatVal);
    case ExprKind::StrLiteral:
        return "s:" + e->strVal;
    case ExprKind::BinOp: {
        static const char* opStr[] = {
            "=","<>","<",">","<=",">=","+","-","*","/","%","AND","OR"
        };
        int idx = static_cast<int>(e->binOp->op);
        return "(" + exprStructKey(e->binOp->left.get()) + ")"
             + opStr[idx]
             + "(" + exprStructKey(e->binOp->right.get()) + ")";
    }
    case ExprKind::Case: {
        std::string s = "case(";
        for (auto& w : e->caseExpr->whenList)
            s += "when(" + exprStructKey(w.cond.get()) + ")then("
               + exprStructKey(w.result.get()) + ")";
        s += "else(" + exprStructKey(e->caseExpr->elseExpr.get()) + "))";
        return s;
    }
    case ExprKind::Like:
        return "like(" + exprStructKey(e->likeExpr->value.get()) + ","
               + e->likeExpr->pattern + ")";
    default:
        return "?";
    }
}

// Structural key for an AggFuncExpr (used to deduplicate across SELECT+HAVING)
static std::string aggFuncKey(const AggFuncExpr* af) {
    std::string k;
    switch (af->kind) {
    case AggFuncKind::Sum:       k = "sum:"; break;
    case AggFuncKind::Count:     k = af->distinct ? "countdistinct:" : "count:"; break;
    case AggFuncKind::CountStar: return "countstar";
    case AggFuncKind::Min:       k = "min:"; break;
    case AggFuncKind::Max:       k = "max:"; break;
    case AggFuncKind::Avg:       k = "avg:"; break;
    }
    if (af->arg)
        k += exprStructKey(af->arg.get());
    return k;
}

// ─── collectAggFuncs ──────────────────────────────────────────────────────────
// Collect all AggFuncExpr nodes reachable from e.
void QueryPlanner::collectAggFuncs(const Expr* e,
                                    std::vector<const AggFuncExpr*>& out) {
    if (!e) return;
    switch (e->kind) {
    case ExprKind::AggFunc:
        out.push_back(e->aggFunc.get());
        return;
    case ExprKind::BinOp:
        collectAggFuncs(e->binOp->left.get(),  out);
        collectAggFuncs(e->binOp->right.get(), out);
        return;
    case ExprKind::UnaryOp:
        collectAggFuncs(e->unaryOp->arg.get(), out);
        return;
    case ExprKind::Between:
        collectAggFuncs(e->between->value.get(), out);
        collectAggFuncs(e->between->lo.get(),    out);
        collectAggFuncs(e->between->hi.get(),    out);
        return;
    case ExprKind::InList:
        collectAggFuncs(e->inList->value.get(), out);
        for (auto& v : e->inList->list)
            collectAggFuncs(v.get(), out);
        return;
    case ExprKind::Exists:
        // Subquery aggregates are irrelevant to the outer query's aggregation.
        return;
    case ExprKind::ScalarSubquery:
        // Already substituted with a constant before planning; nothing to collect.
        return;
    case ExprKind::Case:
        for (auto& w : e->caseExpr->whenList) {
            collectAggFuncs(w.cond.get(),   out);
            collectAggFuncs(w.result.get(), out);
        }
        collectAggFuncs(e->caseExpr->elseExpr.get(), out);
        return;
    case ExprKind::Like:
        collectAggFuncs(e->likeExpr->value.get(), out);
        return;
    case ExprKind::Substring:
        collectAggFuncs(e->substringExpr->value.get(), out);
        return;
    default:
        return;
    }
}

// ─── collectAliases ───────────────────────────────────────────────────────────
// Collect all alias names referenced in an expression.
void QueryPlanner::collectAliases(const Expr* e, std::vector<std::string>& out) {
    if (!e) return;
    switch (e->kind) {
    case ExprKind::ColumnRef:
        if (!e->colRef.tableAlias.empty()) {
            // Only add if not already present
            for (auto& a : out) if (a == e->colRef.tableAlias) return;
            out.push_back(e->colRef.tableAlias);
        }
        break;
    case ExprKind::BinOp:
        collectAliases(e->binOp->left.get(),  out);
        collectAliases(e->binOp->right.get(), out);
        break;
    case ExprKind::UnaryOp:
        collectAliases(e->unaryOp->arg.get(), out);
        break;
    case ExprKind::AggFunc:
        if (e->aggFunc->arg) collectAliases(e->aggFunc->arg.get(), out);
        break;
    case ExprKind::Between:
        collectAliases(e->between->value.get(), out);
        collectAliases(e->between->lo.get(),    out);
        collectAliases(e->between->hi.get(),    out);
        break;
    case ExprKind::InList:
        collectAliases(e->inList->value.get(), out);
        for (auto& v : e->inList->list) collectAliases(v.get(), out);
        break;
    case ExprKind::Exists:
        // Don't traverse into the subquery — inner aliases are not outer aliases.
        break;
    case ExprKind::ScalarSubquery:
        // Already substituted with a constant before planning.
        break;
    case ExprKind::Case:
        for (auto& w : e->caseExpr->whenList) {
            collectAliases(w.cond.get(),   out);
            collectAliases(w.result.get(), out);
        }
        collectAliases(e->caseExpr->elseExpr.get(), out);
        break;
    case ExprKind::Like:
        collectAliases(e->likeExpr->value.get(), out);
        break;
    case ExprKind::Substring:
        collectAliases(e->substringExpr->value.get(), out);
        break;
    default:
        break;
    }
}

// ─── flattenAnd ───────────────────────────────────────────────────────────────
// Collect top-level AND conjuncts.
void QueryPlanner::flattenAnd(const Expr* e, std::vector<const Expr*>& out) {
    if (e->kind == ExprKind::BinOp && e->binOp->op == BinOpKind::And) {
        flattenAnd(e->binOp->left.get(),  out);
        flattenAnd(e->binOp->right.get(), out);
    } else {
        out.push_back(e);
    }
}

std::vector<std::string> QueryPlanner::conjunctAliases(const Expr* e) {
    std::vector<std::string> aliases;
    collectAliases(e, aliases);
    return aliases;
}

// ─── Column resolution ────────────────────────────────────────────────────────
std::string QueryPlanner::resolveAlias(const ColumnRef& ref) const {
    if (!ref.tableAlias.empty()) {
        if (scans.count(ref.tableAlias) == 0)
            throw std::runtime_error("Unknown table alias: " + ref.tableAlias);
        return ref.tableAlias;
    }
    // Unqualified: search all scans
    std::string found;
    for (auto& [alias, scan] : scans) {
        try {
            scan->getIU(ref.colName);
            if (!found.empty())
                throw std::runtime_error("Ambiguous column: " + ref.colName);
            found = alias;
        } catch (const std::runtime_error& e) {
            // Not in this scan — continue
            std::string msg = e.what();
            if (msg.find("Column not found") == std::string::npos) throw;
        }
    }
    if (found.empty())
        throw std::runtime_error("Column not found: " + ref.colName);
    return found;
}

IU* QueryPlanner::resolveColumn(const ColumnRef& ref) const {
    std::string alias = ref.tableAlias;
    if (alias.empty())
        alias = const_cast<QueryPlanner*>(this)->resolveAlias(ref);
    auto it = scans.find(alias);
    if (it == scans.end())
        throw std::runtime_error("Unknown table alias: " + alias);
    return it->second->getIU(ref.colName);
}


// ─── likePatternMatch ────────────────────────────────────────────────────────
// Recursive SQL LIKE pattern match: '%' matches any sequence, '_' matches one char.
static bool likePatternMatch(const std::string& str, const std::string& pat,
                             size_t si = 0, size_t pi = 0) {
    while (pi < pat.size() && si < str.size()) {
        if (pat[pi] == '%') {
            // Skip consecutive '%'
            while (pi < pat.size() && pat[pi] == '%') ++pi;
            if (pi == pat.size()) return true;
            for (size_t k = si; k <= str.size(); ++k)
                if (likePatternMatch(str, pat, k, pi)) return true;
            return false;
        } else if (pat[pi] == '_') {
            ++si; ++pi;
        } else {
            if (std::tolower((unsigned char)str[si]) != std::tolower((unsigned char)pat[pi]))
                return false;
            ++si; ++pi;
        }
    }
    while (pi < pat.size() && pat[pi] == '%') ++pi;
    return si == str.size() && pi == pat.size();
}

// ─── evalExpr ─────────────────────────────────────────────────────────────────
// Emit IR for an expression given the current ConsumerScope.
SQLValue QueryPlanner::evalExpr(const Expr* e, ConsumerScope& scope) {
    switch (e->kind) {

    case ExprKind::ColumnRef: {
        IU* iu = resolveColumn(e->colRef);
        // Direct lookup first (scan phase)
        if (scope.contains(iu)) return scope.get(iu);
        // Try group-key remap (post-aggregation phase)
        auto it = groupKeyRemap.find(iu);
        if (it != groupKeyRemap.end() && scope.contains(it->second))
            return scope.get(it->second);
        return scope.get(iu);  // will throw with descriptive message
    }

    case ExprKind::IntLiteral:
        return makeIntSQLValue(ctx.codegen, e->intVal);

    case ExprKind::FloatLiteral: {
        int64_t bits;
        double d = e->floatVal;
        std::memcpy(&bits, &d, sizeof(bits));
        IRValueRef r = ctx.codegen.emitConstInt(bits, IRType::Int64);
        return {r, NullRef, SQLType::Double, &ctx.codegen};
    }

    case ExprKind::StrLiteral: {
        int64_t h = static_cast<int64_t>(plannerFnv1a(e->strVal));
        IRValueRef r = ctx.codegen.emitConstInt(h, IRType::UInt64);
        return {r, NullRef, SQLType::Varchar, &ctx.codegen};
    }

    case ExprKind::UnaryOp: {
        SQLValue v = evalExpr(e->unaryOp->arg.get(), scope);
        switch (e->unaryOp->op) {
        case UnaryOpKind::Not: {
            IRValueRef r = ctx.codegen.emitUnary(Opcode::LNot, IRType::Bool, v.valueRef);
            return {r, NullRef, SQLType::Bool, &ctx.codegen};
        }
        case UnaryOpKind::Neg:
            return v.neg();
        }
        break;
    }

    case ExprKind::AggFunc: {
        auto it = aggOutputMap.find(e->aggFunc.get());
        if (it == aggOutputMap.end())
            throw std::runtime_error("AggFunc not resolved — missing GROUP BY?");
        return scope.get(it->second);
    }

    case ExprKind::Between: {
        const BetweenExpr* bw = e->between.get();
        SQLValue val = evalExpr(bw->value.get(), scope);
        SQLValue lo  = evalExpr(bw->lo.get(),    scope);
        SQLValue hi  = evalExpr(bw->hi.get(),    scope);
        Bool geq = val.ge(lo).asBool();
        Bool leq = val.le(hi).asBool();
        Bool b = geq && leq;
        IRValueRef r = b.ref;
        if (bw->negated)
            r = ctx.codegen.emitUnary(Opcode::LNot, IRType::Bool, r);
        return {r, NullRef, SQLType::Bool, &ctx.codegen};
    }

    case ExprKind::InList: {
        const InListExpr* il = e->inList.get();

        // ── Special case: substring(col FROM n FOR m) IN (str_list) ────────────
        // The GPU PTX backend cannot call the CPU-side substringFn proxy at
        // kernel runtime. Use the same plan-time enumeration trick as LIKE:
        // iterate all strings in the source column's dict, compute the substring
        // for each, check membership in the IN-list, and emit an OR chain of
        // equality tests on the *original* column hash.
        if (il->value->kind == ExprKind::Substring) {
            const SubstringExpr* se = il->value->substringExpr.get();
            // Collect the literal string values from the IN list
            std::vector<std::string> inLiterals;
            for (auto& lit : il->list) {
                if (lit->kind == ExprKind::StrLiteral)
                    inLiterals.push_back(lit->strVal);
            }
            // Find the source column's string dictionary
            const Expr* colExpr = se->value.get();
            std::string alias = (colExpr->kind == ExprKind::ColumnRef)
                                ? resolveAlias(colExpr->colRef) : "";
            const InMemoryTable* srcTbl = nullptr;
            if (!alias.empty()) {
                auto it = aliasTables.find(alias);
                if (it != aliasTables.end()) srcTbl = it->second;
            }
            // Enumerate original strings whose substring is in the IN list.
            // Also populate substringExpandCache_ so the SELECT Substring
            // expression can reuse this mapping without re-enumerating all strings.
            std::vector<int64_t> matchHashes;
            if (srcTbl && srcTbl->strings && colExpr->kind == ExprKind::ColumnRef) {
                std::string cacheKey = alias + ":"
                    + colExpr->colRef.colName + ":"
                    + std::to_string(se->from1) + ":"
                    + std::to_string(se->len);
                auto& cacheMap = substringExpandCache_[cacheKey];
                for (auto& [hash, str] : *srcTbl->strings) {
                    size_t from0 = (se->from1 > 0) ? (size_t)(se->from1 - 1) : 0;
                    std::string sub = (from0 < str.size())
                        ? str.substr(from0, (size_t)se->len) : "";
                    for (auto& lit : inLiterals) {
                        if (sub == lit) {
                            int64_t h = static_cast<int64_t>(hash);
                            matchHashes.push_back(h);
                            // Intern the substring string so the output printer can
                            // display it, and record srcHash → subHash for the
                            // SELECT Substring expression to reuse.
                            catalog.internString(sub);
                            cacheMap[h] = static_cast<int64_t>(plannerFnv1a(sub));
                            break;
                        }
                    }
                }
            }
            SQLValue colVal = evalExpr(colExpr, scope);
            if (matchHashes.empty()) {
                IRValueRef r = ctx.codegen.emitConstBool(il->negated);
                return {r, NullRef, SQLType::Bool, &ctx.codegen};
            }
            auto emitH = [&](int64_t h) {
                SQLValue hv = makeIntSQLValue(ctx.codegen, h);
                return colVal.eq(hv).valueRef;
            };
            IRValueRef acc2 = emitH(matchHashes[0]);
            for (size_t i = 1; i < matchHashes.size(); ++i)
                acc2 = ctx.codegen.emitBinary(Opcode::LOr, IRType::Bool, acc2, emitH(matchHashes[i]));
            if (il->negated)
                acc2 = ctx.codegen.emitUnary(Opcode::LNot, IRType::Bool, acc2);
            return {acc2, NullRef, SQLType::Bool, &ctx.codegen};
        }
        // ── General case ──────────────────────────────────────────────────────
        SQLValue val = evalExpr(il->value.get(), scope);
        if (il->list.empty()) {
            IRValueRef r = ctx.codegen.emitConstBool(il->negated);
            return {r, NullRef, SQLType::Bool, &ctx.codegen};
        }
        SQLValue first = val.eq(evalExpr(il->list[0].get(), scope));
        IRValueRef acc = first.valueRef;
        for (size_t i = 1; i < il->list.size(); ++i) {
            SQLValue cmp = val.eq(evalExpr(il->list[i].get(), scope));
            acc = ctx.codegen.emitBinary(Opcode::LOr, IRType::Bool, acc, cmp.valueRef);
        }
        if (il->negated)
            acc = ctx.codegen.emitUnary(Opcode::LNot, IRType::Bool, acc);
        return {acc, NullRef, SQLType::Bool, &ctx.codegen};
    }

    case ExprKind::BinOp: {
        const BinOpExpr* bop = e->binOp.get();
        SQLValue l = evalExpr(bop->left.get(),  scope);
        SQLValue r = evalExpr(bop->right.get(), scope);
        switch (bop->op) {
        case BinOpKind::Eq:  return l.eq(r);
        case BinOpKind::Ne:  return l.ne(r);
        case BinOpKind::Lt:  return l.lt(r);
        case BinOpKind::Gt:  return l.gt(r);
        case BinOpKind::Le:  return l.le(r);
        case BinOpKind::Ge:  return l.ge(r);
        case BinOpKind::Add: return l.add(r);
        case BinOpKind::Sub: return l.sub(r);
        case BinOpKind::Mul: return l.mul(r);
        case BinOpKind::Div: return l.div(r);
        case BinOpKind::Mod: return l.mod(r);
        case BinOpKind::And: {
            Bool b = l.asBool() && r.asBool();
            return {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
        }
        case BinOpKind::Or: {
            Bool b = l.asBool() || r.asBool();
            return {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
        }
        }
        break;
    }

    case ExprKind::Exists:
        throw std::runtime_error(
            "EXISTS expression reached evalExpr — should have been handled by semijoin planning");

    case ExprKind::ScalarSubquery:
        throw std::runtime_error(
            "ScalarSubquery reached evalExpr — should have been substituted by runner");

    case ExprKind::Like: {
        // Plan-time: enumerate all strings matching the pattern from the source table's string dict.
        // Emit an OR chain of hash equality checks (or a runtime setContains call if large).
        const LikeExpr* le = e->likeExpr.get();
        // Resolve the source column's alias → InMemoryTable to access string dict
        std::string alias = le->value->kind == ExprKind::ColumnRef
                            ? le->value->colRef.tableAlias : "";
        if (alias.empty() && le->value->kind == ExprKind::ColumnRef)
            alias = resolveAlias(le->value->colRef);
        const InMemoryTable* srcTbl = nullptr;
        if (!alias.empty()) {
            auto it = aliasTables.find(alias);
            if (it != aliasTables.end()) srcTbl = it->second;
        }
        // Collect matching hashes from the string dictionary
        std::vector<int64_t> matchHashes;
        if (srcTbl && srcTbl->strings) {
            for (auto& [hash, str] : *srcTbl->strings) {
                if (likePatternMatch(str, le->pattern))
                    matchHashes.push_back(static_cast<int64_t>(hash));
            }
        }
        SQLValue colVal = evalExpr(le->value.get(), scope);
        if (matchHashes.empty()) {
            // No matches → constant false (or true if negated)
            IRValueRef r = ctx.codegen.emitConstBool(le->negated);
            return {r, NullRef, SQLType::Bool, &ctx.codegen};
        }
        // Emit OR chain: colVal == h0 || colVal == h1 || ...
        auto emitHash = [&](int64_t h) {
            SQLValue hv = makeIntSQLValue(ctx.codegen, h);
            return colVal.eq(hv).valueRef;
        };
        IRValueRef acc = emitHash(matchHashes[0]);
        for (size_t i = 1; i < matchHashes.size(); ++i)
            acc = ctx.codegen.emitBinary(Opcode::LOr, IRType::Bool, acc, emitHash(matchHashes[i]));
        if (le->negated)
            acc = ctx.codegen.emitUnary(Opcode::LNot, IRType::Bool, acc);
        return {acc, NullRef, SQLType::Bool, &ctx.codegen};
    }

    case ExprKind::Substring: {
        // SUBSTRING(val FROM n FOR m)
        // The GPU PTX backend cannot call the substringFn CPU proxy.
        // Whenever the source column has a known string dictionary, we expand
        // the expression at plan time: enumerate every string in the dict,
        // compute its substring, and emit:
        //
        //   result = Σ_i  ZExt(col == src_hash_i) * dst_hash_i
        //
        // Rows with distinct source hashes are mutually exclusive, so at most
        // one term contributes a non-zero value.  The resulting integer is the
        // FNV-1a hash of the substring — identical to what the CPU proxy returns.
        // We also intern each distinct substring string so the output printer
        // can look it up from catalog.runtimeStrings.
        const SubstringExpr* se = e->substringExpr.get();
        SQLValue baseVal = evalExpr(se->value.get(), scope);

        if (baseVal.sqlType == SQLType::Varchar) {
            const std::string alias = (se->value->kind == ExprKind::ColumnRef)
                ? resolveAlias(se->value->colRef) : "";

            // ── Fast path: use the cache built by an InList/Substring WHERE expansion ──
            // This only emits comparisons for hashes that map to a known target
            // substring, keeping the generated kernel much smaller.
            if (!alias.empty() && se->value->kind == ExprKind::ColumnRef) {
                std::string cacheKey = alias + ":"
                    + se->value->colRef.colName + ":"
                    + std::to_string(se->from1) + ":"
                    + std::to_string(se->len);
                auto cacheIt = substringExpandCache_.find(cacheKey);
                if (cacheIt != substringExpandCache_.end() && !cacheIt->second.empty()) {
                    // Strings were already interned during the InList expansion.
                    // Group by destination hash and emit the CASE expression.
                    std::unordered_map<int64_t, std::vector<int64_t>> dstToSrcs;
                    for (auto& [srcH, dstH] : cacheIt->second)
                        dstToSrcs[dstH].push_back(srcH);

                    IRValueRef result = ctx.codegen.emitConstInt(0LL, IRType::Int64);
                    for (auto& [dstHash, srcs] : dstToSrcs) {
                        if (dstHash == 0) continue;
                        IRValueRef cond = ctx.codegen.emitConstBool(false);
                        for (int64_t srcH : srcs) {
                            IRValueRef hv = ctx.codegen.emitConstInt(srcH, IRType::Int64);
                            IRValueRef eq = ctx.codegen.emitBinary(
                                Opcode::CmpEq, IRType::Bool, baseVal.valueRef, hv);
                            cond = ctx.codegen.emitBinary(Opcode::LOr, IRType::Bool, cond, eq);
                        }
                        IRValueRef ext = ctx.codegen.emitUnary(Opcode::ZExt, IRType::Int64, cond);
                        IRValueRef dstHV = ctx.codegen.emitConstInt(dstHash, IRType::Int64);
                        IRValueRef contrib = ctx.codegen.emitBinary(
                            Opcode::Mul, IRType::Int64, ext, dstHV);
                        result = ctx.codegen.emitBinary(Opcode::Add, IRType::Int64, result, contrib);
                    }
                    return {result, NullRef, SQLType::Varchar, &ctx.codegen};
                }
            }

            // ── Slow path: full enumeration of source column's string dictionary ──
            const InMemoryTable* srcTbl = nullptr;
            if (!alias.empty()) {
                auto it = aliasTables.find(alias);
                if (it != aliasTables.end()) srcTbl = it->second;
            }
            if (srcTbl && srcTbl->strings) {
                size_t from0 = (se->from1 > 0) ? (size_t)(se->from1 - 1) : 0;

                // Group source hashes by the destination (substring) hash
                // so each group emits a single OR-chain + one contribution term.
                std::unordered_map<int64_t, std::vector<int64_t>> dstToSrcs;
                for (auto& [hash, str] : *srcTbl->strings) {
                    std::string sub = (from0 < str.size())
                        ? str.substr(from0, (size_t)se->len) : "";
                    int64_t subHash = static_cast<int64_t>(plannerFnv1a(sub));
                    catalog.internString(sub);   // visible to output printer
                    dstToSrcs[subHash].push_back(static_cast<int64_t>(hash));
                }

                // Emit: result = 0 + Σ (ZExt(OR(col == h_j)) * dstHash)
                IRValueRef result = ctx.codegen.emitConstInt(0LL, IRType::Int64);
                for (auto& [dstHash, srcs] : dstToSrcs) {
                    if (dstHash == 0) continue;  // empty-string group contributes 0

                    // OR-chain over all source hashes that map to this substring
                    IRValueRef cond = ctx.codegen.emitConstBool(false);
                    for (int64_t srcH : srcs) {
                        IRValueRef hv = ctx.codegen.emitConstInt(srcH, IRType::Int64);
                        IRValueRef eq = ctx.codegen.emitBinary(
                            Opcode::CmpEq, IRType::Bool, baseVal.valueRef, hv);
                        cond = ctx.codegen.emitBinary(Opcode::LOr, IRType::Bool, cond, eq);
                    }
                    IRValueRef ext = ctx.codegen.emitUnary(Opcode::ZExt, IRType::Int64, cond);
                    IRValueRef dstHV = ctx.codegen.emitConstInt(dstHash, IRType::Int64);
                    IRValueRef contrib = ctx.codegen.emitBinary(
                        Opcode::Mul, IRType::Int64, ext, dstHV);
                    result = ctx.codegen.emitBinary(Opcode::Add, IRType::Int64, result, contrib);
                }
                return {result, NullRef, SQLType::Varchar, &ctx.codegen};
            }
        }

        // ── Fall back: CPU-side substringFn proxy (not GPU-safe) ─────────────
        using SubstringFn = int64_t(*)(SQLCatalog*, int64_t, int64_t, int64_t);
        static SubstringFn substringFn = [](SQLCatalog* cat, int64_t hv,
                                             int64_t from1, int64_t len) -> int64_t {
            std::string orig = cat->lookupString(hv);
            size_t from0 = (from1 > 0) ? (size_t)(from1 - 1) : 0;
            if (from0 >= orig.size()) return cat->internString("");
            return cat->internString(orig.substr(from0, (size_t)len));
        };
        IRValueRef catPtr  = ctx.codegen.prog.addConstInt(
            reinterpret_cast<int64_t>(&catalog), IRType::Ptr);
        IRValueRef from1C  = ctx.codegen.prog.addConstInt(se->from1, IRType::Int64);
        IRValueRef lenC    = ctx.codegen.prog.addConstInt(se->len,   IRType::Int64);
        IRValueRef substResult  = ctx.codegen.prog.addCall(
            IRType::Int64,
            reinterpret_cast<uint64_t>(substringFn),
            {catPtr, baseVal.valueRef, from1C, lenC});
        return {substResult, NullRef, SQLType::Varchar, &ctx.codegen};
    }

    case ExprKind::Case: {
        // CASE WHEN c0 THEN r0 WHEN c1 THEN r1 ... ELSE re END
        // Determine target type: Double if any branch is Double, else Integer
        const CaseExpr* ce = e->caseExpr.get();
        // Infer result type from branches
        std::function<SQLType(const Expr*)> inferBranchType = [&](const Expr* ex) -> SQLType {
            if (!ex) return SQLType::Integer;
            if (ex->kind == ExprKind::FloatLiteral) return SQLType::Double;
            if (ex->kind == ExprKind::ColumnRef) return resolveColumn(ex->colRef)->type;
            if (ex->kind == ExprKind::BinOp) {
                SQLType lt = inferBranchType(ex->binOp->left.get());
                SQLType rt = inferBranchType(ex->binOp->right.get());
                return (lt == SQLType::Double || rt == SQLType::Double) ? SQLType::Double : lt;
            }
            return SQLType::Integer;
        };
        SQLType targetType = SQLType::Integer;
        for (auto& w : ce->whenList)
            if (inferBranchType(w.result.get()) == SQLType::Double) { targetType = SQLType::Double; break; }
        if (targetType != SQLType::Double && ce->elseExpr &&
            inferBranchType(ce->elseExpr.get()) == SQLType::Double)
            targetType = SQLType::Double;

        size_t n = ce->whenList.size();
        // Pre-allocate blocks: check[0] = current, n then-blocks, n-1 extra check-blocks, 1 else, 1 merge
        uint32_t mergeBlk = ctx.codegen.addBlock("case_merge");
        uint32_t elseBlk  = ctx.codegen.addBlock("case_else");
        std::vector<uint32_t> thenBlks(n), checkBlks(n);
        checkBlks[0] = ctx.codegen.currentBlock();
        for (size_t i = 0; i < n; ++i) {
            thenBlks[i] = ctx.codegen.addBlock("case_then");
            if (i + 1 < n) checkBlks[i + 1] = ctx.codegen.addBlock("case_check");
        }

        // Helper: coerce an SQLValue to match targetType bits
        auto coerceBits = [&](SQLValue v) -> IRValueRef {
            if (targetType == SQLType::Double && v.sqlType != SQLType::Double)
                return v.asFloatBits();
            return v.valueRef;
        };

        // PHI inputs: (value, from-block) pairs
        std::vector<std::pair<IRValueRef, uint32_t>> phiInputs;

        for (size_t i = 0; i < n; ++i) {
            // Emit condition check in checkBlks[i]
            ctx.codegen.setBlock(checkBlks[i]);
            SQLValue cond = evalExpr(ce->whenList[i].cond.get(), scope);
            IRValueRef condBool = cond.asBool().ref;
            uint32_t nextBlk = (i + 1 < n) ? checkBlks[i + 1] : elseBlk;
            ctx.codegen.prog.addCondBranch(condBool, thenBlks[i], nextBlk);

            // Emit then-block
            ctx.codegen.setBlock(thenBlks[i]);
            SQLValue thenVal = evalExpr(ce->whenList[i].result.get(), scope);
            phiInputs.push_back({coerceBits(thenVal), thenBlks[i]});
            ctx.codegen.prog.addBranch(mergeBlk);
        }

        // Emit else-block
        ctx.codegen.setBlock(elseBlk);
        IRValueRef elseValRef;
        if (ce->elseExpr) {
            SQLValue ev = evalExpr(ce->elseExpr.get(), scope);
            elseValRef = coerceBits(ev);
        } else {
            elseValRef = ctx.codegen.emitConstInt(0, IRType::Int64);
        }
        phiInputs.push_back({elseValRef, elseBlk});
        ctx.codegen.prog.addBranch(mergeBlk);

        // Emit merge block with PHI
        ctx.codegen.setBlock(mergeBlk);
        IRValueRef result = ctx.codegen.prog.addPhi(IRType::Int64, phiInputs);
        return {result, NullRef, targetType, &ctx.codegen};
    }
    }
    throw std::runtime_error("evalExpr: unhandled expression kind");
}

// ─── buildExistsSemijoin ──────────────────────────────────────────────────────
// Builds a semijoin (EXISTS) or anti-semijoin (NOT EXISTS) on top of outerPlan.
// The inner table is scanned separately and used as the build side.
// Correlated equality predicates become join keys; correlated <> predicates
// become payload-checked post-match filters; inner-only predicates are pushed
// down as local filters on the build scan.
OperatorTranslator* QueryPlanner::buildExistsSemijoin(const ExistsExpr& sub,
                                                       bool negated,
                                                       OperatorTranslator* outerPlan) {
    if (sub.fromList.size() != 1)
        throw std::runtime_error("EXISTS subquery must reference exactly one table");

    const std::string& innerTableName = sub.fromList[0].tableName;
    const std::string& innerAlias     = sub.fromList[0].alias;

    const InMemoryTable* innerTbl = catalog.lookup(innerTableName);
    auto* innerScan = new ScanTranslator(ctx, innerTbl);

    // Collect outer alias names for classification
    std::unordered_set<std::string> outerAliasSet;
    for (auto& [a, _] : scans) outerAliasSet.insert(a);

    // Determine which table a ColumnRef belongs to (inner vs outer).
    // Classification is alias-first to avoid name collisions.
    auto tryInnerIU = [&](const ColumnRef& ref) -> IU* {
        if (!ref.tableAlias.empty()) {
            if (ref.tableAlias != innerAlias) return nullptr;
            try { return innerScan->getIU(ref.colName); } catch (...) { return nullptr; }
        }
        // Unqualified: try inner scan
        try { return innerScan->getIU(ref.colName); } catch (...) { return nullptr; }
    };

    auto tryOuterIU = [&](const ColumnRef& ref) -> IU* {
        if (!ref.tableAlias.empty()) {
            if (!outerAliasSet.count(ref.tableAlias)) return nullptr;
            auto it = scans.find(ref.tableAlias);
            return (it != scans.end()) ? it->second->getIU(ref.colName) : nullptr;
        }
        // Unqualified: search all outer scans, error on ambiguity
        IU* found = nullptr;
        for (auto& [a, sc] : scans) {
            try {
                IU* iu = sc->getIU(ref.colName);
                if (found) throw std::runtime_error(
                    "Ambiguous column in EXISTS subquery: " + ref.colName);
                found = iu;
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("Column not found") == std::string::npos) throw;
            }
        }
        return found;
    };

    // Classify inner WHERE conjuncts
    IUSet buildKeys, probeKeys;
    IU* semiFilterBuildIU = nullptr;
    IU* semiFilterProbeIU = nullptr;
    std::vector<const Expr*> localFilters;

    if (sub.whereExpr) {
        std::vector<const Expr*> conjuncts;
        flattenAnd(sub.whereExpr.get(), conjuncts);

        for (const Expr* c : conjuncts) {
            bool handled = false;
            if (c->kind == ExprKind::BinOp &&
                (c->binOp->op == BinOpKind::Eq || c->binOp->op == BinOpKind::Ne) &&
                c->binOp->left->kind  == ExprKind::ColumnRef &&
                c->binOp->right->kind == ExprKind::ColumnRef)
            {
                IU* lInner = tryInnerIU(c->binOp->left->colRef);
                IU* lOuter = tryOuterIU(c->binOp->left->colRef);
                IU* rInner = tryInnerIU(c->binOp->right->colRef);
                IU* rOuter = tryOuterIU(c->binOp->right->colRef);

                IU* innerIU = nullptr, *outerIU = nullptr;
                if (lInner && rOuter) { innerIU = lInner; outerIU = rOuter; }
                else if (rInner && lOuter) { innerIU = rInner; outerIU = lOuter; }

                if (innerIU && outerIU) {
                    if (c->binOp->op == BinOpKind::Eq) {
                        buildKeys.push_back(innerIU);
                        probeKeys.push_back(outerIU);
                    } else {
                        // Correlated <> predicate (only one supported per semijoin)
                        semiFilterBuildIU = innerIU;
                        semiFilterProbeIU = outerIU;
                    }
                    handled = true;
                }
            }
            if (!handled) localFilters.push_back(c);
        }
    }

    // Temporarily register inner alias in scans and aliasTables so evalExpr
    // can resolve inner column references while building the local filter
    // SelectTranslator lambda (and when it executes during produce).
    // Note: these entries persist for the remainder of planning; this is a
    // known limitation shared with the existing scans-only registration.
    scans[innerAlias]       = innerScan;
    aliasTables[innerAlias] = innerTbl;

    OperatorTranslator* innerOp = innerScan;
    if (!localFilters.empty()) {
        auto lf = localFilters;
        innerOp = new SelectTranslator(ctx, innerOp,
            [this, lf](ConsumerScope& scope) -> SQLValue {
                SQLValue result = evalExpr(lf[0], scope);
                for (size_t i = 1; i < lf.size(); ++i) {
                    Bool b = result.asBool() && evalExpr(lf[i], scope).asBool();
                    result = {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
                }
                return result;
            });
    }

    JoinType jt = negated ? JoinType::LeftAntiSemi : JoinType::LeftSemi;
    return new HashJoinTranslator(ctx, innerOp, outerPlan,
                                  buildKeys, probeKeys,
                                  jt, semiFilterBuildIU, semiFilterProbeIU);
}

// ─── plan() ──────────────────────────────────────────────────────────────────

PlanResult QueryPlanner::plan(const SelectStmt& stmt) {

    // ── Phase 1: Create ScanTranslators ──────────────────────────────────────
    std::vector<std::string> aliases;  // in FROM order
    for (const TableRef& ref : stmt.fromList) {
        const InMemoryTable* tbl = catalog.lookup(ref.tableName);
        auto* scan = new ScanTranslator(ctx, tbl);
        scans[ref.alias] = scan;
        aliasTables[ref.alias] = tbl;
        aliases.push_back(ref.alias);
    }

    // ── Phase 2: Classify WHERE conjuncts ────────────────────────────────────
    // conjuncts referencing 1 alias → per-alias filter list
    // conjuncts referencing 2 aliases with root Eq(col, col) → join keys
    // EXISTS/NOT EXISTS → semijoin clauses (handled after regular join tree)
    // anything else → post-join filter
    struct JoinKey {
        std::string buildAlias, probeAlias;
        IU* buildIU; IU* probeIU;
    };
    struct ExistsClause {
        const ExistsExpr* sub;
        bool negated;
    };
    // per-alias filter conjuncts
    std::unordered_map<std::string, std::vector<const Expr*>> filterConjuncts;
    std::vector<JoinKey>     joinKeys;
    std::vector<const Expr*> postJoinFilters;
    std::vector<ExistsClause> existsClauses;

    if (stmt.whereExpr) {
        std::vector<const Expr*> conjuncts;
        flattenAnd(stmt.whereExpr.get(), conjuncts);

        for (const Expr* c : conjuncts) {
            // Detect EXISTS / NOT EXISTS → semijoin (handled after join tree)
            if (c->kind == ExprKind::Exists) {
                existsClauses.push_back({c->exists.get(), /*negated=*/false});
                continue;
            }
            if (c->kind == ExprKind::UnaryOp &&
                c->unaryOp->op == UnaryOpKind::Not &&
                c->unaryOp->arg->kind == ExprKind::Exists) {
                existsClauses.push_back({c->unaryOp->arg->exists.get(), /*negated=*/true});
                continue;
            }

            // First check: is this an equality between two column refs?
            // If so, try to classify as a join key regardless of whether
            // columns are qualified (c.col) or unqualified (col).
            if (c->kind == ExprKind::BinOp &&
                c->binOp->op == BinOpKind::Eq &&
                c->binOp->left->kind  == ExprKind::ColumnRef &&
                c->binOp->right->kind == ExprKind::ColumnRef) {
                const ColumnRef& lcr = c->binOp->left->colRef;
                const ColumnRef& rcr = c->binOp->right->colRef;
                std::string la = lcr.tableAlias;
                std::string ra = rcr.tableAlias;
                if (la.empty()) la = resolveAlias(lcr);
                if (ra.empty()) ra = resolveAlias(rcr);

                if (la != ra) {
                    // Equality between two different tables: it's a join key
                    auto lpos = std::find(aliases.begin(), aliases.end(), la) - aliases.begin();
                    auto rpos = std::find(aliases.begin(), aliases.end(), ra) - aliases.begin();

                    // Determine which side is build vs probe based on FROM order
                    JoinKey jk;
                    if (lpos <= rpos) {
                        jk = {la, ra, scans[la]->getIU(lcr.colName), scans[ra]->getIU(rcr.colName)};
                    } else {
                        jk = {ra, la, scans[ra]->getIU(rcr.colName), scans[la]->getIU(lcr.colName)};
                    }
                    joinKeys.push_back(jk);
                    continue;
                }
                // Same-table equality — falls through to single-alias filter below
            }

            // Non-join: classify by all distinct aliases referenced, resolving
            // unqualified column refs so mixed predicates (one qualified, one not)
            // are correctly identified as multi-table post-join filters.
            std::vector<std::string> allAliases = conjunctAliases(c);
            std::function<void(const Expr*)> gatherUnqualified = [&](const Expr* e) {
                if (!e) return;
                if (e->kind == ExprKind::ColumnRef && e->colRef.tableAlias.empty()) {
                    std::string a;
                    try { a = resolveAlias(e->colRef); } catch (...) {}
                    if (!a.empty()) {
                        bool dup = false;
                        for (auto& x : allAliases) if (x == a) { dup = true; break; }
                        if (!dup) allAliases.push_back(a);
                    }
                } else if (e->kind == ExprKind::BinOp) {
                    gatherUnqualified(e->binOp->left.get());
                    gatherUnqualified(e->binOp->right.get());
                } else if (e->kind == ExprKind::Between) {
                    gatherUnqualified(e->between->value.get());
                } else if (e->kind == ExprKind::Like) {
                    gatherUnqualified(e->likeExpr->value.get());
                } else if (e->kind == ExprKind::Substring) {
                    gatherUnqualified(e->substringExpr->value.get());
                }
            };
            gatherUnqualified(c);
            if (allAliases.size() == 1) {
                filterConjuncts[allAliases[0]].push_back(c);
            } else if (allAliases.empty()) {
                postJoinFilters.push_back(c);
            } else {
                // Multi-table filter (not an equi-join) — post-join
                postJoinFilters.push_back(c);
            }
        }
    }

    // ── Phase 3: Build left-deep operator tree ────────────────────────────────
    // Strategy:
    //   - Start with first alias's scan (possibly wrapped in SelectTranslator)
    //   - For each subsequent alias: create a HashJoin with current plan as probe,
    //     new scan as build
    //   - After all joins: wrap in post-join SelectTranslator if needed

    // Wrap each scan with its filter (if any).
    // We store the operator plan per alias.
    std::unordered_map<std::string, OperatorTranslator*> plans;
    for (const std::string& alias : aliases) {
        OperatorTranslator* current = scans[alias];
        if (!filterConjuncts[alias].empty()) {
            // Combine all filter conjuncts into one predicate lambda.
            // Capture the conjuncts by copy (they live in the AST).
            auto cj = filterConjuncts[alias];
            current = new SelectTranslator(ctx, current,
                [this, cj](ConsumerScope& scope) -> SQLValue {
                    // Emit each conjunct and AND them together
                    SQLValue result = evalExpr(cj[0], scope);
                    for (size_t i = 1; i < cj.size(); ++i) {
                        // result AND next: emit LAnd, wrap as Bool SQLValue
                        Bool b = result.asBool() && evalExpr(cj[i], scope).asBool();
                        result = {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
                    }
                    return result;
                });
        }
        plans[alias] = current;
    }

    OperatorTranslator* planRoot = plans[aliases[0]];

    // Build join tree
    if (aliases.size() == 1) {
        // Single table query — planRoot is already set
    } else {
        // For each subsequent alias, find a join key connecting it to what we
        // have so far.  Build left-deep: current plan is probe side, new scan
        // is build side.  (We match the paper: first FROM table = build side.)
        for (size_t i = 1; i < aliases.size(); ++i) {
            const std::string& newAlias = aliases[i];
            // Gather join keys where one side is newAlias
            IUSet buildKeys, probeKeys;
        for (const JoinKey& jk : joinKeys) {
            if (jk.buildAlias == aliases[0] && jk.probeAlias == newAlias) {
                buildKeys.push_back(jk.buildIU);
                probeKeys.push_back(jk.probeIU);
            } else if (jk.probeAlias == aliases[0] && jk.buildAlias == newAlias) {
                // Reversed
                buildKeys.push_back(jk.probeIU);
                probeKeys.push_back(jk.buildIU);
            }
        }

        // Build the join (build=first-alias scan side, probe=current plan).
        // Per paper: build side = inner (smaller) table; probe = outer (larger).
        // Here: first alias = build, subsequent alias = probe.
        if (i == 1) {
            // First join: build=aliases[0] plan, probe=aliases[1] plan
            planRoot = new HashJoinTranslator(ctx,
                plans[aliases[0]], plans[newAlias], buildKeys, probeKeys);
        } else {
            // Further joins: build=new alias scan, probe=current join tree.
            // Only include join keys where the other side is already in the accumulated plan.
            IUSet bk2, pk2;
            std::unordered_set<std::string> alreadyJoined(aliases.begin(), aliases.begin() + i);
            for (const JoinKey& jk : joinKeys) {
                if (jk.buildAlias == newAlias && alreadyJoined.count(jk.probeAlias)) {
                    bk2.push_back(jk.buildIU); pk2.push_back(jk.probeIU);
                } else if (jk.probeAlias == newAlias && alreadyJoined.count(jk.buildAlias)) {
                    bk2.push_back(jk.probeIU); pk2.push_back(jk.buildIU);
                }
            }
            planRoot = new HashJoinTranslator(ctx,
                plans[newAlias], planRoot, bk2, pk2);
        }
        }  // end for each alias
    }  // end else (multi-table join tree)

    // Wrap with post-join filters if any
    if (!postJoinFilters.empty()) {
        auto pf = postJoinFilters;
        planRoot = new SelectTranslator(ctx, planRoot,
            [this, pf](ConsumerScope& scope) -> SQLValue {
                SQLValue result = evalExpr(pf[0], scope);
                for (size_t i = 1; i < pf.size(); ++i) {
                    Bool b = result.asBool() && evalExpr(pf[i], scope).asBool();
                    result = {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
                }
                return result;
            });
    }

    // Apply EXISTS / NOT EXISTS semijoins (each wraps the current planRoot as probe side)
    for (const ExistsClause& ec : existsClauses) {
        planRoot = buildExistsSemijoin(*ec.sub, ec.negated, planRoot);
    }

    // ── Phase 3.6: LEFT OUTER JOINs ───────────────────────────────────────────
    // Each LeftJoinDef specifies: rightTable, onExpr (equi-join keys + right-side filters)
    // We classify the ON conjuncts:
    //   equi col_left = col_right  → join keys (left=probe, right=build)
    //   right-only predicates      → pushed onto build scan as local filter
    //   left-only / mixed          → post-join filter (applied to LOJ output)
    for (auto& lj : stmt.leftJoinList) {
        const std::string& rName  = lj.rightTable.tableName;
        const std::string& rAlias = lj.rightTable.alias;
        const InMemoryTable* rTbl = catalog.lookup(rName);
        auto* rScan = new ScanTranslator(ctx, rTbl);
        scans[rAlias] = rScan;
        aliasTables[rAlias] = rTbl;

        // Parse ON condition conjuncts
        std::vector<const Expr*> onConj;
        flattenAnd(lj.onExpr.get(), onConj);

        IUSet leftKeys, rightKeys;
        std::vector<const Expr*> buildFilters; // right-side-only filters
        std::vector<const Expr*> postLJFilters; // mixed / left-only filters

        for (const Expr* c : onConj) {
            // Equi-join key: col_left = col_right
            if (c->kind == ExprKind::BinOp &&
                c->binOp->op == BinOpKind::Eq &&
                c->binOp->left->kind  == ExprKind::ColumnRef &&
                c->binOp->right->kind == ExprKind::ColumnRef) {
                const ColumnRef& lcr = c->binOp->left->colRef;
                const ColumnRef& rcr = c->binOp->right->colRef;
                // Resolve aliases (one side should be rAlias, other side left/probe)
                std::string la, ra;
                try { la = lcr.tableAlias.empty() ? resolveAlias(lcr) : lcr.tableAlias; } catch (...) {}
                try { ra = rcr.tableAlias.empty() ? resolveAlias(rcr) : rcr.tableAlias; } catch (...) {}
                if (la == rAlias && ra != rAlias) {
                    // left expression is actually the right (build) side
                    rightKeys.push_back(rScan->getIU(lcr.colName));
                    leftKeys.push_back(scans.count(ra) ? scans[ra]->getIU(rcr.colName)
                                                        : planRoot->outputIUs[0]);
                } else if (ra == rAlias && la != rAlias) {
                    leftKeys.push_back(scans.count(la) ? scans[la]->getIU(lcr.colName)
                                                       : planRoot->outputIUs[0]);
                    rightKeys.push_back(rScan->getIU(rcr.colName));
                } else {
                    postLJFilters.push_back(c);
                }
                continue;
            }
            // Classify by aliases referenced
            std::vector<std::string> conjAl = conjunctAliases(c);
            // Resolve unqualified refs
            std::function<void(const Expr*)> gatherUq2 = [&](const Expr* ex) {
                if (!ex) return;
                if (ex->kind == ExprKind::ColumnRef && ex->colRef.tableAlias.empty()) {
                    std::string a2;
                    try { a2 = resolveAlias(ex->colRef); } catch (...) {}
                    if (!a2.empty()) {
                        bool dup = false;
                        for (auto& x : conjAl) if (x == a2) { dup = true; break; }
                        if (!dup) conjAl.push_back(a2);
                    }
                } else if (ex->kind == ExprKind::BinOp) {
                    gatherUq2(ex->binOp->left.get());
                    gatherUq2(ex->binOp->right.get());
                } else if (ex->kind == ExprKind::Like) {
                    gatherUq2(ex->likeExpr->value.get());
                } else if (ex->kind == ExprKind::Substring) {
                    gatherUq2(ex->substringExpr->value.get());
                }
            };
            gatherUq2(c);
            bool onlyRight = (conjAl.size() == 1 && conjAl[0] == rAlias);
            if (onlyRight) {
                buildFilters.push_back(c);
            } else {
                postLJFilters.push_back(c);
            }
        }

        // Apply right-side-only filters as a SelectTranslator on the build scan
        OperatorTranslator* buildOp = rScan;
        if (!buildFilters.empty()) {
            auto bf = buildFilters;
            buildOp = new SelectTranslator(ctx, rScan,
                [this, bf](ConsumerScope& scope) -> SQLValue {
                    SQLValue r = evalExpr(bf[0], scope);
                    for (size_t i = 1; i < bf.size(); ++i) {
                        Bool b = r.asBool() && evalExpr(bf[i], scope).asBool();
                        r = {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
                    }
                    return r;
                });
        }

        // Resolve probe-side keys: look up from the IU already in the output
        // For keys that weren't from a named alias scan, find via output IUs
        IUSet resolvedLeftKeys;
        for (size_t ki = 0; ki < leftKeys.size(); ++ki) {
            resolvedLeftKeys.push_back(leftKeys[ki]);
        }

        planRoot = new HashJoinTranslator(ctx,
            buildOp, planRoot,
            rightKeys, resolvedLeftKeys,
            JoinType::LeftOuter);

        // Apply any post-left-join filters
        if (!postLJFilters.empty()) {
            auto pljf = postLJFilters;
            planRoot = new SelectTranslator(ctx, planRoot,
                [this, pljf](ConsumerScope& scope) -> SQLValue {
                    SQLValue r = evalExpr(pljf[0], scope);
                    for (size_t i = 1; i < pljf.size(); ++i) {
                        Bool b = r.asBool() && evalExpr(pljf[i], scope).asBool();
                        r = {b.ref, NullRef, SQLType::Bool, &ctx.codegen};
                    }
                    return r;
                });
        }
    }

    // ── Phase 3.5: GROUP BY / Aggregate planning ──────────────────────────────
    std::vector<const AggFuncExpr*> allAggFuncs;
    for (const SelectItem& item : stmt.selectList)
        if (!item.isStar && item.expr)
            collectAggFuncs(item.expr.get(), allAggFuncs);
    if (stmt.havingExpr)
        collectAggFuncs(stmt.havingExpr.get(), allAggFuncs);

    bool hasAgg = !stmt.groupByList.empty() || !allAggFuncs.empty();
    std::vector<IU*> groupKeyIUs;

    // Infer expression result type (recursive, handles BinOp / Case).
    // Defined here (not inside `if (hasAgg)`) so the non-aggregate path can use it.
    std::function<SQLType(const Expr*)> inferExprType = [&](const Expr* ex) -> SQLType {
        if (ex->kind == ExprKind::ColumnRef) return resolveColumn(ex->colRef)->type;
        if (ex->kind == ExprKind::FloatLiteral) return SQLType::Double;
        if (ex->kind == ExprKind::StrLiteral)   return SQLType::Varchar;
        if (ex->kind == ExprKind::IntLiteral)   return SQLType::Integer;
        if (ex->kind == ExprKind::BinOp) {
            SQLType lt = inferExprType(ex->binOp->left.get());
            SQLType rt = inferExprType(ex->binOp->right.get());
            if (lt == SQLType::Double || rt == SQLType::Double) return SQLType::Double;
            return lt;
        }
        if (ex->kind == ExprKind::Case) {
            // Any Double branch promotes the whole CASE to Double
            for (auto& w : ex->caseExpr->whenList)
                if (inferExprType(w.result.get()) == SQLType::Double) return SQLType::Double;
            if (ex->caseExpr->elseExpr &&
                inferExprType(ex->caseExpr->elseExpr.get()) == SQLType::Double)
                return SQLType::Double;
            return SQLType::Integer;
        }
        if (ex->kind == ExprKind::Substring) return SQLType::Varchar;
        return SQLType::Integer;
    };

    if (hasAgg) {

        // Build GroupSpec list
        std::vector<GroupSpec> groupSpecs;
        for (size_t gi = 0; gi < stmt.groupByList.size(); ++gi) {
            const Expr* gbExpr = stmt.groupByList[gi].get();
            SQLType ktype = inferExprType(gbExpr);
            IU* outIU = ctx.createIU("gk" + std::to_string(gi), ktype);
            groupKeyIUs.push_back(outIU);

            // Populate remap for ColumnRef group keys
            if (gbExpr->kind == ExprKind::ColumnRef)
                groupKeyRemap[resolveColumn(gbExpr->colRef)] = outIU;

            GroupSpec gs;
            gs.outputIU = outIU;
            gs.keySlot  = (int)gi;
            const Expr* gbCapture = gbExpr;
            gs.keyEval  = [this, gbCapture](ConsumerScope& sc) {
                return evalExpr(gbCapture, sc);
            };
            groupSpecs.push_back(std::move(gs));
        }

        // Build AggSpec list, deduplicating by structural key
        std::map<std::string, IU*> aggKeyToIU;
        std::vector<AggSpec> aggSpecs;

        for (const AggFuncExpr* af : allAggFuncs) {
            std::string key = aggFuncKey(af);
            auto it = aggKeyToIU.find(key);
            if (it != aggKeyToIU.end()) {
                aggOutputMap[af] = it->second;
                continue;
            }

            AggKind kind = AggKind::CountStar;
            bool isFloat    = false;
            SQLType outType = SQLType::BigInt;
            switch (af->kind) {
            case AggFuncKind::Sum:
                kind = AggKind::Sum;
                if (af->arg && inferExprType(af->arg.get()) == SQLType::Double) {
                    isFloat = true; outType = SQLType::Double;
                }
                break;
            case AggFuncKind::Count:
                kind = af->distinct ? AggKind::CountDistinct : AggKind::Count;
                break;
            case AggFuncKind::CountStar:
                kind = AggKind::CountStar;
                break;
            case AggFuncKind::Min:
                kind = AggKind::Min;
                if (af->arg) {
                    outType = inferExprType(af->arg.get());
                    if (outType == SQLType::Double) isFloat = true;
                }
                break;
            case AggFuncKind::Max:
                kind = AggKind::Max;
                if (af->arg) {
                    outType = inferExprType(af->arg.get());
                    if (outType == SQLType::Double) isFloat = true;
                }
                break;
            case AggFuncKind::Avg:
                kind = AggKind::Avg;
                outType = SQLType::Double;  // AVG result is always double
                if (af->arg)
                    isFloat = (inferExprType(af->arg.get()) == SQLType::Double);
                break;
            }

            IU* outIU = ctx.createIU("agg" + std::to_string(aggSpecs.size()), outType);
            aggOutputMap[af] = outIU;
            aggKeyToIU[key]  = outIU;

            AggSpec spec;
            spec.kind     = kind;
            spec.outputIU = outIU;
            spec.isFloat  = isFloat;
            spec.accSlot  = 0;  // set by AggregateTranslator constructor

            if (af->arg && kind != AggKind::CountStar) {
                const Expr* argCapture = af->arg.get();
                spec.argEval = [this, argCapture](ConsumerScope& sc) {
                    return evalExpr(argCapture, sc);
                };
            }
            aggSpecs.push_back(std::move(spec));
        }

        planRoot = new AggregateTranslator(ctx, planRoot,
                                           std::move(groupSpecs),
                                           std::move(aggSpecs));

        if (stmt.havingExpr) {
            const Expr* havingCapture = stmt.havingExpr.get();
            planRoot = new SelectTranslator(ctx, planRoot,
                [this, havingCapture](ConsumerScope& sc) -> SQLValue {
                    return evalExpr(havingCapture, sc);
                });
        }
    }

    // ── Phase 4: Resolve SELECT list → output IUs ────────────────────────────
    PlanResult result;
    result.root = planRoot;

    if (hasAgg) {
        // SELECT list: GROUP BY keys, aggregate functions, or arithmetic expressions over them.
        // Composite expressions (e.g. 100 * sum(...) / sum(...)) are materialized via a
        // ProjectTranslator inserted on top of planRoot.
        std::vector<ProjectTranslator::Proj> projections;
        for (const SelectItem& item : stmt.selectList) {
            if (item.isStar)
                throw std::runtime_error("SELECT * not supported with GROUP BY");
            const Expr* e = item.expr.get();
            if (e->kind == ExprKind::AggFunc) {
                IU* iu = aggOutputMap.at(e->aggFunc.get());
                result.outputIUs.push_back(iu);
                result.columnNames.push_back(
                    item.alias.empty() ? aggFuncKey(e->aggFunc.get()) : item.alias);
            } else if (e->kind == ExprKind::ColumnRef) {
                IU* srcIU = resolveColumn(e->colRef);
                bool found = false;
                for (size_t gi = 0; gi < stmt.groupByList.size(); ++gi) {
                    const Expr* gb = stmt.groupByList[gi].get();
                    if (gb->kind == ExprKind::ColumnRef &&
                        resolveColumn(gb->colRef) == srcIU) {
                        result.outputIUs.push_back(groupKeyIUs[gi]);
                        result.columnNames.push_back(
                            item.alias.empty() ? e->colRef.colName : item.alias);
                        found = true;
                        break;
                    }
                }
                if (!found)
                    throw std::runtime_error(
                        "Column '" + e->colRef.colName + "' must appear in GROUP BY");
            } else {
                // Composite expression over aggregates: materialize via ProjectTranslator
                std::string colName = item.alias.empty() ? exprStructKey(e) : item.alias;
                IU* projIU = ctx.createIU(colName, SQLType::Double);
                result.outputIUs.push_back(projIU);
                result.columnNames.push_back(colName);
                const Expr* exprPtr = e;
                projections.push_back({projIU,
                    [this, exprPtr](ConsumerScope& sc) { return evalExpr(exprPtr, sc); }});
            }
        }
        if (!projections.empty()) {
            planRoot = new ProjectTranslator(ctx, planRoot, std::move(projections));
            result.root = planRoot;
        }
    } else {
        // Non-aggregate path: SELECT list may contain ColumnRefs or computed expressions.
        // Computed expressions are materialized via a ProjectTranslator.
        std::vector<ProjectTranslator::Proj> projections;
        for (const SelectItem& item : stmt.selectList) {
            if (item.isStar) {
                // Expand * → all columns in FROM order
                for (const std::string& alias : aliases) {
                    const InMemoryTable* tbl = aliasTables[alias];
                    for (const std::string& col : tbl->columnNames) {
                        IU* iu = scans[alias]->getIU(col);
                        result.outputIUs.push_back(iu);
                        result.columnNames.push_back(col);
                    }
                }
            } else if (item.expr->kind == ExprKind::ColumnRef) {
                IU* iu = resolveColumn(item.expr->colRef);
                result.outputIUs.push_back(iu);
                result.columnNames.push_back(
                    item.alias.empty() ? item.expr->colRef.colName : item.alias);
            } else {
                // Computed expression: emit via ProjectTranslator
                std::string colName = item.alias.empty() ? exprStructKey(item.expr.get()) : item.alias;
                SQLType exprType = inferExprType(item.expr.get());
                IU* projIU = ctx.createIU(colName, exprType);
                result.outputIUs.push_back(projIU);
                result.columnNames.push_back(colName);
                const Expr* exprPtr = item.expr.get();
                projections.push_back({projIU,
                    [this, exprPtr](ConsumerScope& sc) { return evalExpr(exprPtr, sc); }});
            }
        }
        if (!projections.empty()) {
            planRoot = new ProjectTranslator(ctx, planRoot, std::move(projections));
            result.root = planRoot;
        }
    }

    // ── ORDER BY: resolve to column indices ───────────────────────────────────
    result.distinct = stmt.distinct;
    for (const OrderByItem& obi : stmt.orderByList) {
        const Expr* e = obi.expr.get();
        int colIdx = -1;
        if (e->kind == ExprKind::IntLiteral) {
            colIdx = (int)e->intVal - 1;  // 1-based
        } else if (e->kind == ExprKind::ColumnRef) {
            for (size_t i = 0; i < result.columnNames.size(); ++i) {
                if (result.columnNames[i] == e->colRef.colName) {
                    colIdx = (int)i;
                    break;
                }
            }
        }
        if (colIdx >= 0 && colIdx < (int)result.outputIUs.size())
            result.orderByIndices.push_back({colIdx, obi.desc});
    }

    return result;
}
