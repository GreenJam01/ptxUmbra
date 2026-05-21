// sql_runner.cpp - SQL pipeline: parse → plan → IR codegen → JIT → execute
//
// Execution path:
//   SQL string
//     → Lexer/Parser → AST
//     → QueryPlanner → OperatorTranslator tree (produce/consume → Umbra IR)
//     → FlyingStartBackend: Umbra IR → real native machine code via asmJIT
//     → JitRuntime::add() → callable function pointer
//     → fn() → result rows collected via PrintTranslator trampoline

#include "sql_runner.hpp"
#include "sql_parser.hpp"
#include "sql_catalog.hpp"
#include "sql_planner.hpp"

#include "../operators/compilation_context.hpp"
#include "../operators/operator_base.hpp"
#include "../ir/umbra_ir.hpp"
#include "../ir/ir_printer.hpp"
#include "../backend/flying_start.hpp"
#include "../backend/llvm_ptx_backend.hpp"

#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <unordered_set>
#include <functional>
#include <cstring>

// ─── PrintTranslator ──────────────────────────────────────────────────────────
// Root consumer operator. Emits a Call IR instruction to a trampoline that
// appends each result row to a vector.
// This follows Layer 1 of the Tidy Tuples 5-layer architecture:
// the operator emits a Call into Layer 5 (codegen API) which generates Umbra IR.

struct PrintTranslator : OperatorTranslator {
    const std::vector<IU*>&           outputIUs;
    std::vector<std::vector<int64_t>> rows;

    PrintTranslator(CompilationContext& ctx, const std::vector<IU*>& ius)
        : OperatorTranslator(ctx), outputIUs(ius) {}

    void produce(OperatorTranslator* /*parent*/) override {
        // PrintTranslator is always the root — produce() is never called on it.
    }

    void consume(ConsumerScope& scope, OperatorTranslator* /*child*/) override {
        IRProgram& prog = ctx->program;

        int nCols = (int)outputIUs.size();
        if (nCols > 16)
            throw std::runtime_error("SELECT list too wide (max 16 columns)");

        IRValueRef outCountPtr = IRProgram::paramRef(prog.currentFnIdx, 3);
        IRValueRef one = prog.addConstInt(1, IRType::Int64);
        IRValueRef pos = prog.addAtomicAdd(outCountPtr, one);

        IRValueRef outputColsArray = IRProgram::paramRef(prog.currentFnIdx, 1);

        for (int i = 0; i < nCols; ++i) {
            // output_cols[i] is an array of size `num_rows`. output_cols is an array of ptrs.
            // Let's assume output_cols is just a flat pointer array.
            IRValueRef colPtrIndex = prog.addConstInt(i * 8, IRType::Int64);
            IRValueRef colPtrPtr = prog.addGEP(outputColsArray, colPtrIndex);
            IRValueRef colPtr = prog.addLoad(IRType::Ptr, colPtrPtr);
            
            IRValueRef offset = prog.addBinary(Opcode::Mul, IRType::Int64, pos, prog.addConstInt(8, IRType::Int64));
            IRValueRef writePtr = prog.addGEP(colPtr, offset);
            prog.addStore(writePtr, scope.get(outputIUs[i]).valueRef);
        }
    }
};

// ─── Operator tree printer ────────────────────────────────────────────────────
// Prints a human-readable operator tree (Layer 1 of Tidy Tuples).
// Each operator type is identified by dynamic_cast.

#include "../operators/scan_translator.hpp"
#include "../operators/select_translator.hpp"
#include "../operators/hash_join_translator.hpp"
#include "../operators/aggregate_translator.hpp"
#include "../operators/project_translator.hpp"

static void deleteOperatorTree(OperatorTranslator* op,
                               std::unordered_set<OperatorTranslator*>& seen) {
    if (!op || seen.count(op)) return;
    seen.insert(op);

    if (auto* sel = dynamic_cast<SelectTranslator*>(op)) {
        deleteOperatorTree(sel->childOp(), seen);
    } else if (auto* hj = dynamic_cast<HashJoinTranslator*>(op)) {
        deleteOperatorTree(hj->buildSideOp(), seen);
        deleteOperatorTree(hj->probeSideOp(), seen);
    } else if (auto* agg = dynamic_cast<AggregateTranslator*>(op)) {
        deleteOperatorTree(agg->childOp(), seen);
    } else if (auto* proj = dynamic_cast<ProjectTranslator*>(op)) {
        deleteOperatorTree(proj->childOp(), seen);
    }

    delete op;
}

static void printOperatorTree(OperatorTranslator* op, std::ostream& out,
                               const std::string& prefix = "",
                               const std::string& childPrefix = "") {
    if (!op) return;

    if (auto* scan = dynamic_cast<ScanTranslator*>(op)) {
        out << prefix << "Scan(" << scan->tableName() << ")"
            << "  [" << scan->numOutputIUs() << " cols]\n";
    } else if (auto* sel = dynamic_cast<SelectTranslator*>(op)) {
        out << prefix << "Select(predicate)\n";
        printOperatorTree(sel->childOp(), out,
                          childPrefix + "  └─ ", childPrefix + "     ");
    } else if (auto* hj = dynamic_cast<HashJoinTranslator*>(op)) {
        out << prefix << "HashJoin  [" << hj->numBuildKeys() << " key(s)]\n";
        printOperatorTree(hj->buildSideOp(), out,
                          childPrefix + "  ├─ ", childPrefix + "  │  ");
        printOperatorTree(hj->probeSideOp(), out,
                          childPrefix + "  └─ ", childPrefix + "     ");
    } else if (auto* agg = dynamic_cast<AggregateTranslator*>(op)) {
        out << prefix << "Aggregate  [" << agg->numAggSpecs() << " agg(s), "
            << agg->numGroupSpecs() << " group key(s)]\n";
        printOperatorTree(agg->childOp(), out,
                          childPrefix + "  └─ ", childPrefix + "     ");
    } else if (auto* proj = dynamic_cast<ProjectTranslator*>(op)) {
        out << prefix << "Project  [" << proj->projections.size() << " expr(s)]\n";
        printOperatorTree(proj->childOp(), out,
                          childPrefix + "  └─ ", childPrefix + "     ");
    } else {
        out << prefix << "Operator\n";
    }
}

// ─── Forward declarations ─────────────────────────────────────────────────────
static QueryResult runQueryImpl(SelectStmt& stmt, SQLCatalog& catalog,
                                const ExplainOptions* explain = nullptr,
                                std::ostream* out = nullptr);
static void resolveDerivedTables(SelectStmt& stmt, SQLCatalog& catalog,
                                 std::vector<std::unique_ptr<InMemoryTable>>& owned);
static void resolveAllScalarSubqs(SelectStmt& stmt, SQLCatalog& catalog);

// ─── resolveCTEs ─────────────────────────────────────────────────────────────
// Execute each CTE in stmt.cteList, materialize results as InMemoryTable,
// register in catalog (so subsequent CTEs and the main query can reference them).
// Ownership is transferred to `cteOwned`; caller must keep these alive until
// the main query completes, then deregister them.
static void resolveCTEs(SelectStmt& stmt, SQLCatalog& catalog,
                        std::vector<std::unique_ptr<InMemoryTable>>& cteOwned) {
    for (auto& [cteName, cteSub] : stmt.cteList) {
        // Resolve nested derived tables/scalar subqs within the CTE itself
        std::vector<std::unique_ptr<InMemoryTable>> innerOwned;
        resolveDerivedTables(*cteSub, catalog, innerOwned);
        resolveAllScalarSubqs(*cteSub, catalog);

        QueryResult qr = runQueryImpl(*cteSub, catalog, nullptr, nullptr);

        auto tbl = std::make_unique<InMemoryTable>();
        tbl->name        = cteName;
        tbl->columnNames = qr.columnNames;
        tbl->columnTypes = qr.columnTypes;
        tbl->numRows     = qr.rows.size();
        tbl->strings     = nullptr; // CTE values are pre-hashed

        size_t nc = qr.columnNames.size();
        tbl->columns.resize(nc);
        for (size_t c = 0; c < nc; ++c) {
            tbl->columns[c].resize(qr.rows.size());
            for (size_t r = 0; r < qr.rows.size(); ++r)
                tbl->columns[c][r] = qr.rows[r][c];
        }

        catalog.registerTable(tbl.get());
        // Move inner-owned tables into cteOwned so they stay alive
        for (auto& t : innerOwned) cteOwned.push_back(std::move(t));
        cteOwned.push_back(std::move(tbl));
    }
}

// ─── resolveDerivedTables ─────────────────────────────────────────────────────
// Walk the FROM list. For each derived table (ref.subquery != null):
//   1. Recursively resolve nested derived tables in the inner query.
//   2. Execute the inner query.
//   3. Materialise results as an InMemoryTable and register in catalog.
static void resolveDerivedTables(SelectStmt& stmt, SQLCatalog& catalog,
                                 std::vector<std::unique_ptr<InMemoryTable>>& owned) {
    for (auto& ref : stmt.fromList) {
        if (!ref.subquery) continue;

        // Depth-first: resolve nested derived tables inside this subquery first.
        resolveDerivedTables(*ref.subquery, catalog, owned);
        resolveAllScalarSubqs(*ref.subquery, catalog);

        QueryResult qr = runQueryImpl(*ref.subquery, catalog, nullptr, nullptr);

        auto tbl = std::make_unique<InMemoryTable>();
        tbl->name        = ref.tableName;
        tbl->columnNames = qr.columnNames;
        tbl->columnTypes = qr.columnTypes;
        tbl->numRows     = qr.rows.size();
        tbl->strings     = nullptr;  // derived table values are pre-hashed

        size_t nc = qr.columnNames.size();
        tbl->columns.resize(nc);
        for (size_t c = 0; c < nc; ++c) {
            tbl->columns[c].resize(qr.rows.size());
            for (size_t r = 0; r < qr.rows.size(); ++r)
                tbl->columns[c][r] = qr.rows[r][c];
        }

        catalog.registerTable(tbl.get());
        owned.push_back(std::move(tbl));
    }
}

// ─── resolveScalarSubqs ───────────────────────────────────────────────────────
// Recursively walk an Expr tree and substitute any ScalarSubquery nodes with
// the computed constant (FloatLiteral or IntLiteral).
static std::unique_ptr<Expr> resolveScalarSubqs(std::unique_ptr<Expr> e,
                                                 SQLCatalog& catalog);

static void resolveExprInPlace(std::unique_ptr<Expr>& e, SQLCatalog& catalog) {
    if (!e) return;
    e = resolveScalarSubqs(std::move(e), catalog);
}

static std::unique_ptr<Expr> resolveScalarSubqs(std::unique_ptr<Expr> e,
                                                 SQLCatalog& catalog) {
    if (!e) return e;

    if (e->kind == ExprKind::ScalarSubquery) {
        // Execute the scalar subquery and replace with a constant.
        QueryResult qr = runQueryImpl(*e->scalarSubq->stmt, catalog, nullptr, nullptr);
        if (qr.rows.size() != 1 || qr.rows[0].size() != 1)
            throw std::runtime_error(
                "Scalar subquery must return exactly one row and one column");
        int64_t val = qr.rows[0][0];
        SQLType t = qr.columnTypes.empty() ? SQLType::Integer : qr.columnTypes[0];
        if (t == SQLType::Double) {
            double d;
            std::memcpy(&d, &val, sizeof(d));
            return makeFloatLit(d);
        }
        return makeIntLit(val);
    }

    // Recurse into sub-expressions.
    switch (e->kind) {
    case ExprKind::BinOp:
        resolveExprInPlace(e->binOp->left,  catalog);
        resolveExprInPlace(e->binOp->right, catalog);
        break;
    case ExprKind::UnaryOp:
        resolveExprInPlace(e->unaryOp->arg, catalog);
        break;
    case ExprKind::AggFunc:
        resolveExprInPlace(e->aggFunc->arg, catalog);
        break;
    case ExprKind::Between:
        resolveExprInPlace(e->between->value, catalog);
        resolveExprInPlace(e->between->lo,    catalog);
        resolveExprInPlace(e->between->hi,    catalog);
        break;
    case ExprKind::InList:
        resolveExprInPlace(e->inList->value, catalog);
        for (auto& v : e->inList->list) resolveExprInPlace(v, catalog);
        break;
    case ExprKind::Case:
        for (auto& w : e->caseExpr->whenList) {
            resolveExprInPlace(w.cond,   catalog);
            resolveExprInPlace(w.result, catalog);
        }
        resolveExprInPlace(e->caseExpr->elseExpr, catalog);
        break;
    case ExprKind::Like:
        resolveExprInPlace(e->likeExpr->value, catalog);
        break;
    case ExprKind::Substring:
        resolveExprInPlace(e->substringExpr->value, catalog);
        break;
    default:
        break;
    }
    return e;
}

static void resolveAllScalarSubqs(SelectStmt& stmt, SQLCatalog& catalog) {
    // Walk SELECT list, WHERE, HAVING
    for (auto& item : stmt.selectList)
        if (!item.isStar) resolveExprInPlace(item.expr, catalog);
    resolveExprInPlace(stmt.whereExpr,  catalog);
    resolveExprInPlace(stmt.havingExpr, catalog);
    for (auto& gb : stmt.groupByList) resolveExprInPlace(gb, catalog);
    for (auto& ob : stmt.orderByList)  resolveExprInPlace(ob.expr, catalog);
}

// ─── runQueryImpl ─────────────────────────────────────────────────────────────
// Core pipeline: pre-resolve derived tables and scalar subqueries, then
// parse → plan → JIT → execute.  `catalog` already contains base tables.

static QueryResult runQueryImpl(SelectStmt& stmt, SQLCatalog& catalog,
                                const ExplainOptions* explain,
                                std::ostream* out) {
    std::ostream& o = out ? *out : std::cout;

    // Resolve CTEs first (WITH clause): execute each CTE and register as a table.
    std::vector<std::unique_ptr<InMemoryTable>> cteOwned;
    resolveCTEs(stmt, catalog, cteOwned);

    // Resolve derived tables in FROM (depth-first, recursive).
    std::vector<std::unique_ptr<InMemoryTable>> derivedOwned;
    resolveDerivedTables(stmt, catalog, derivedOwned);

    // Substitute scalar subqueries in WHERE / HAVING / SELECT.
    resolveAllScalarSubqs(stmt, catalog);

    // Create compilation context (owns the IRProgram).
    CompilationContext ctx;

    // Plan → build OperatorTranslator tree (Tidy Tuples Layer 1).
    QueryPlanner planner(ctx, catalog);
    PlanResult plan = planner.plan(stmt);

    bool planCleaned = false;
    auto cleanupPlan = [&]() {
        if (planCleaned) return;
        std::unordered_set<OperatorTranslator*> seen;
        deleteOperatorTree(plan.root, seen);
        // Unregister derived/CTE tables before their unique_ptrs are freed.
        for (auto& t : derivedOwned) catalog.unregisterTable(t->name);
        for (auto& t : cteOwned)     catalog.unregisterTable(t->name);
        planCleaned = true;
    };
    struct CleanupGuard {
        std::function<void()> fn;
        ~CleanupGuard() { fn(); }
    } cleanupGuard{cleanupPlan};

    // ── EXPLAIN: operator tree ─────────────────────────────────────────────
    if (explain && explain->showTree) {
        o << "\n── Operator Tree (Tidy Tuples Layer 1: produce/consume) ────────\n";
        printOperatorTree(plan.root, o, "  ", "  ");
        o << "\n";
        o << "  Output columns: ";
        for (size_t i = 0; i < plan.columnNames.size(); ++i) {
            if (i) o << ", ";
            o << plan.columnNames[i];
        }
        o << "\n";
    }

    auto beginKernel = [&](const std::string& name) {
        ctx.program.beginFunction(name, IRType::Void, {
            {"input_cols", IRType::Ptr},
            {"output_cols", IRType::Ptr},
            {"num_rows", IRType::Int64},
            {"out_count", IRType::Ptr}
        });
    };

    bool splitJoin = dynamic_cast<HashJoinTranslator*>(plan.root) != nullptr;

    if (splitJoin) {
        auto* join = static_cast<HashJoinTranslator*>(plan.root);

        beginKernel("sql_query_build");
        join->produceBuildKernel(nullptr);
        ctx.program.addReturn();

        beginKernel("sql_query_probe");
        PrintTranslator printer(ctx, plan.outputIUs);
        join->produceProbeKernel(&printer);
        ctx.program.addReturn();
    } else {
        beginKernel("sql_query");

        // Create PrintTranslator as the root consumer.
        PrintTranslator printer(ctx, plan.outputIUs);

        // Trigger produce/consume — generates all Umbra IR.
        plan.root->produce(&printer);
        ctx.program.addReturn();
    }

    // Run DCE.
    size_t instrsBefore = 0;
    for (auto& fn : ctx.program.functions)
        for (auto& blk : fn.blocks)
            instrsBefore += blk.instructions.size();

    ctx.program.eliminateDeadCode();

    size_t instrsAfter = 0;
    for (auto& fn : ctx.program.functions)
        for (auto& blk : fn.blocks)
            instrsAfter += blk.instructions.size();

    // ── EXPLAIN: Tidy Tuples / Umbra IR ───────────────────────────────────
    if (explain && explain->showTT) {
        o << "\n── Umbra IR  (Tidy Tuples → IR, after DCE) ─────────────────────\n";
        o << "── instrData: " << ctx.program.instrData.size() << " bytes, "
          << instrsAfter << " instructions"
          << " (DCE removed " << (instrsBefore - instrsAfter) << ")\n\n";
        printIR(ctx.program, o);
    }

    // ── EXPLAIN: Experimental LLVM/PTX backend diagnostics ────────────────
    if (explain && explain->showPTX) {
        LlvmPtxBackend ptxBackend;

        o << "\n── LLVM/PTX Backend Check  (Umbra IR → LLVM IR → PTX) ─────────\n";
        o << "  Umbra IR structural check:\n";
        for (const auto& fn : ctx.program.functions) {
            o << "    function " << fn.name << "\n";
            LlvmPtxCompileResult irResult = ptxBackend.compileUmbraIR(ctx.program, fn);
            printLlvmPtxResult(irResult, o);
        }

    }

    // Compile via PTX backend.
    LlvmPtxBackend backend;
    std::vector<LlvmPtxCompileResult> ptxResults;
    ptxResults.reserve(ctx.program.functions.size());
    for (const auto& fn : ctx.program.functions)
        ptxResults.push_back(backend.compileUmbraIR(ctx.program, fn));

    if (explain && explain->showFS) {
        o << "\n── PTX Generated Code ───────────────────────────────────────────\n";
        for (size_t i = 0; i < ctx.program.functions.size(); ++i) {
            o << "\n  [kernel " << i << "] " << ctx.program.functions[i].name << "\n";
            o << ptxResults[i].ptx << "\n";
        }
    }

    // Collect results.
    QueryResult qr;
    qr.columnNames = plan.columnNames;
    // qr.rows = std::move(printer.rows); // Disabled for GPU POC
    for (const IU* iu : plan.outputIUs)
        qr.columnTypes.push_back(iu->type);

    // Apply DISTINCT (sort + unique).
    if (plan.distinct) {
        std::sort(qr.rows.begin(), qr.rows.end());
        qr.rows.erase(std::unique(qr.rows.begin(), qr.rows.end()), qr.rows.end());
    }

    // Apply ORDER BY.
    if (!plan.orderByIndices.empty()) {
        auto& ord = plan.orderByIndices;
        auto& types = qr.columnTypes;
        std::stable_sort(qr.rows.begin(), qr.rows.end(),
            [&](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
                for (auto [col, desc] : ord) {
                    if (a[col] == b[col]) continue;
                    if ((size_t)col < types.size() && types[col] == SQLType::Varchar) {
                        std::string sa = catalog.lookupString(a[col]);
                        std::string sb = catalog.lookupString(b[col]);
                        if (sa != sb) return desc ? (sa > sb) : (sa < sb);
                    } else {
                        return desc ? (a[col] > b[col]) : (a[col] < b[col]);
                    }
                }
                return false;
            });
    }

    // Apply LIMIT.
    if (stmt.limit >= 0 && (int64_t)qr.rows.size() > stmt.limit)
        qr.rows.resize((size_t)stmt.limit);

    cleanupPlan();
    return qr;
}

// ─── runQuery ─────────────────────────────────────────────────────────────────
// Public entry point: registers base tables in catalog, then delegates to runQueryImpl.

QueryResult runQuery(const std::string& sql,
                     const std::vector<const InMemoryTable*>& tables,
                     const ExplainOptions* explain,
                     std::ostream* out) {
    SQLCatalog catalog;
    for (const InMemoryTable* tbl : tables)
        catalog.registerTable(tbl);

    SelectStmt stmt = parseSQL(sql);
    QueryResult qr = runQueryImpl(stmt, catalog, explain, out);
    qr.strings = catalog.getRuntimeStrings();
    return qr;
}
