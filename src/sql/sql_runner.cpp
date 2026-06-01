// sql_runner.cpp - SQL pipeline: parse → plan → IR codegen → PTX → GPU execute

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
#include <climits>

// CUDA Driver API — present when CMake found CUDA (HAVE_CUDA defined by cmake)
#ifdef HAVE_CUDA
#  include <cuda.h>
#endif

// ─── CUDA helpers ─────────────────────────────────────────────────────────────
#ifdef HAVE_CUDA

static CUcontext  g_cudaCtx    = nullptr;
static CUdevice   g_cudaDevice = 0;
static bool       g_cudaInited = false;  // cuInit(0) called once

static bool cudaInit() {
    if (g_cudaCtx) return true;
    if (!g_cudaInited) {
        CUresult r;
        if ((r = cuInit(0)) != CUDA_SUCCESS) {
            const char* e = "?"; cuGetErrorString(r, &e);
            std::cerr << "[CUDA] cuInit: " << e << "\n"; return false;
        }
        if ((r = cuDeviceGet(&g_cudaDevice, 0)) != CUDA_SUCCESS) {
            const char* e = "?"; cuGetErrorString(r, &e);
            std::cerr << "[CUDA] cuDeviceGet: " << e << "\n"; return false;
        }
        g_cudaInited = true;
    }
    // After a GPU crash the sticky error may linger; retry up to 3 times.
    for (int attempt = 0; attempt < 3; ++attempt) {
        cuDevicePrimaryCtxReset(g_cudaDevice);
        CUresult r = cuDevicePrimaryCtxRetain(&g_cudaCtx, g_cudaDevice);
        if (r == CUDA_SUCCESS) {
            r = cuCtxSetCurrent(g_cudaCtx);
            if (r == CUDA_SUCCESS) return true;
            cuDevicePrimaryCtxRelease(g_cudaDevice);
            g_cudaCtx = nullptr;
        } else {
            g_cudaCtx = nullptr;
        }
    }
    std::cerr << "[CUDA] cudaInit: failed to (re)create primary context\n";
    return false;
}

static bool cuCheck(CUresult r, const char* msg) {
    if (r == CUDA_SUCCESS) return true;
    const char* errStr = "(unknown)";
    cuGetErrorString(r, &errStr);
    std::cerr << "[CUDA] " << msg << ": " << errStr << "\n";
    // Only reset on actual device/launch errors — and only once (guard g_cudaCtx != nullptr).
    // CUDA_ERROR_INVALID_CONTEXT means the context is already gone; don't try to release again.
    if (g_cudaCtx != nullptr &&
        (r == CUDA_ERROR_ILLEGAL_ADDRESS || r == CUDA_ERROR_LAUNCH_FAILED ||
         r == CUDA_ERROR_ILLEGAL_INSTRUCTION)) {
        cuCtxSetCurrent(nullptr);
        cuDevicePrimaryCtxRelease(g_cudaDevice);
        cuDevicePrimaryCtxReset(g_cudaDevice);
        g_cudaCtx = nullptr;
    }
    return false;
}
#define CU_CHECK(call) cuCheck((call), #call)

#endif // HAVE_CUDA

// GPU HT buffer layout constants are in aggregate_translator.hpp
// (AGG_HT_CAPACITY, AGG_HT_BASE_OFFSET, GPU_HT_TOTAL_BYTES)

// Max output rows a single kernel invocation can produce
static constexpr int64_t GPU_MAX_OUT_ROWS = 1 << 22;  // 4 M rows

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
            {"input_cols",  IRType::Ptr},
            {"output_cols", IRType::Ptr},
            {"num_rows",    IRType::Int64},
            {"out_count",   IRType::Ptr},
            {"hash_table",  IRType::Ptr}
        });
    };

    // ── Helper: find the first ScanTranslator's table in a subtree ───────────
    std::function<const InMemoryTable*(OperatorTranslator*)> findScan =
        [&](OperatorTranslator* op) -> const InMemoryTable* {
        if (!op) return nullptr;
        if (auto* s  = dynamic_cast<ScanTranslator*>(op))    return s->getTable();
        if (auto* sl = dynamic_cast<SelectTranslator*>(op))  return findScan(sl->childOp());
        if (auto* hj = dynamic_cast<HashJoinTranslator*>(op)) {
            auto* r = findScan(hj->buildSideOp());
            return r ? r : findScan(hj->probeSideOp());
        }
        if (auto* ag = dynamic_cast<AggregateTranslator*>(op)) return findScan(ag->childOp());
        if (auto* pr = dynamic_cast<ProjectTranslator*>(op))   return findScan(pr->childOp());
        return nullptr;
    };

    // ── Helper: recursively find AggregateTranslator in operator tree ────────
    // Walks through Select/Project wrappers (e.g. HAVING clause above GROUP BY).
    std::function<AggregateTranslator*(OperatorTranslator*)> findAgg =
        [&](OperatorTranslator* op) -> AggregateTranslator* {
        if (!op) return nullptr;
        if (auto* ag = dynamic_cast<AggregateTranslator*>(op)) return ag;
        if (auto* sl = dynamic_cast<SelectTranslator*>(op))    return findAgg(sl->childOp());
        if (auto* pr = dynamic_cast<ProjectTranslator*>(op))   return findAgg(pr->childOp());
        return nullptr;
    };

    // ── Detect execution shape ────────────────────────────────────────────────
    // Look through Select/Project wrappers (HAVING) to find the aggregate.
    auto* rootAgg = findAgg(plan.root);
    bool  hasAgg  = (rootAgg != nullptr);

    // Collect the left-linear join chain (outermost → innermost), assigning each
    // join a unique PER_JOIN_HT_BYTES region inside the param[4] HT buffer.
    auto collectJoins = [&](OperatorTranslator* startOp) {
        std::vector<HashJoinTranslator*> joins;
        for (OperatorTranslator* op = startOp; op; ) {
            if (auto* hj = dynamic_cast<HashJoinTranslator*>(op)) {
                hj->setHtBaseOffset((int64_t)joins.size() * PER_JOIN_HT_BYTES);
                joins.push_back(hj);
                op = hj->probeSideOp();
            } else if (auto* a = dynamic_cast<AggregateTranslator*>(op)) op = a->childOp();
            else if (auto* s = dynamic_cast<SelectTranslator*>(op))      op = s->childOp();
            else if (auto* p = dynamic_cast<ProjectTranslator*>(op))     op = p->childOp();
            else break;
        }
        return joins;
    };

    // Deepest scan following the probe chain — this is the "driver" table whose
    // row count drives the probe kernel's thread count.
    std::function<const InMemoryTable*(OperatorTranslator*)> findDriverScan =
        [&](OperatorTranslator* op) -> const InMemoryTable* {
        while (op) {
            if (auto* s   = dynamic_cast<ScanTranslator*>(op))          return s->getTable();
            else if (auto* sel = dynamic_cast<SelectTranslator*>(op))   op = sel->childOp();
            else if (auto* hj  = dynamic_cast<HashJoinTranslator*>(op)) op = hj->probeSideOp();
            else if (auto* ag  = dynamic_cast<AggregateTranslator*>(op))op = ag->childOp();
            else if (auto* pr  = dynamic_cast<ProjectTranslator*>(op))  op = pr->childOp();
            else op = nullptr;
        }
        return nullptr;
    };

    auto allJoins = collectJoins(plan.root);
    int  numJoins = (int)allJoins.size();

    // ── Generate Umbra IR kernels ─────────────────────────────────────────────
    {
        PrintTranslator printer(ctx, plan.outputIUs);

        if (numJoins > 0 && !hasAgg) {
            // ── Pure join: one build kernel per join, one probe kernel ────────
            for (int i = 0; i < numJoins; ++i) {
                beginKernel("sql_query_build_" + std::to_string(i));
                allJoins[i]->produceBuildKernel(nullptr);
                ctx.program.addReturn();
            }
            for (auto* hj : allJoins) hj->setProbeOnly(true);
            beginKernel("sql_query_probe");
            plan.root->produce(&printer);   // rootJoin is plan.root here
            ctx.program.addReturn();

        } else if (hasAgg && numJoins > 0) {
            // ── Agg + joins: one build kernel per join, probe+agg, output-scan
            for (int i = 0; i < numJoins; ++i) {
                beginKernel("sql_query_build_" + std::to_string(i));
                allJoins[i]->produceBuildKernel(nullptr);
                ctx.program.addReturn();
            }
            for (auto* hj : allJoins) hj->setProbeOnly(true);
            beginKernel("sql_query_probe");
            rootAgg->produce(nullptr);      // probe rows → accumulate into agg HT
            ctx.program.addReturn();

            rootAgg->setOutputScanMode(true);
            beginKernel("sql_query_scan");
            plan.root->produce(&printer);   // Select(HAVING) or rootAgg directly
            ctx.program.addReturn();

        } else if (hasAgg) {
            // ── Plain agg (possibly with HAVING): accumulation + output-scan ──
            beginKernel("sql_query");
            rootAgg->produce(nullptr);
            ctx.program.addReturn();

            rootAgg->setOutputScanMode(true);
            beginKernel("sql_query_scan");
            plan.root->produce(&printer);
            ctx.program.addReturn();

        } else {
            // ── Single kernel: scan (+ select / project), no agg ─────────────
            beginKernel("sql_query");
            plan.root->produce(&printer);
            ctx.program.addReturn();
        }
    } // printer goes out of scope here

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

    // Debug: dump PTX to stderr when TPCH_DUMP_PTX=1 env var is set
    if (std::getenv("TPCH_DUMP_PTX")) {
        for (size_t i = 0; i < ctx.program.functions.size(); ++i) {
            std::cerr << "\n=== PTX [kernel " << i << "] "
                      << ctx.program.functions[i].name << " ===\n"
                      << ptxResults[i].ptx << "\n";
        }
    }

    // ── Collect results ───────────────────────────────────────────────────────
    QueryResult qr;
    qr.columnNames = plan.columnNames;
    for (const IU* iu : plan.outputIUs)
        qr.columnTypes.push_back(iu->type);

    int nOutCols = (int)plan.outputIUs.size();

#ifdef HAVE_CUDA
    // ── GPU execution via CUDA Driver API ─────────────────────────────────────
    auto cudaRun = [&]() {
        if (!cudaInit()) {
            std::cerr << "[CUDA] initialization failed\n";
            return;
        }

        // Declare all GPU handles upfront so cleanup is unconditional
        CUmodule cudaMod        = nullptr;
        CUdeviceptr d_ht        = 0;
        CUdeviceptr d_outCount  = 0;
        CUdeviceptr d_outColPtrs = 0;
        std::vector<CUdeviceptr> d_outCols(nOutCols, 0);

        auto cleanup = [&]() {
            if (d_outColPtrs) cuMemFree(d_outColPtrs);
            for (auto& dc : d_outCols) if (dc) cuMemFree(dc);
            if (d_outCount) cuMemFree(d_outCount);
            if (d_ht)       cuMemFree(d_ht);
            if (cudaMod)    cuModuleUnload(cudaMod);
        };

        // 1. Combine all function PTX into one module (header once, bodies appended)
        std::string fullPtx;
        for (size_t fi = 0; fi < ptxResults.size(); ++fi) {
            const std::string& src = ptxResults[fi].ptx;
            if (fi == 0) {
                fullPtx = src;
            } else {
                size_t ep = src.find(".visible .entry");
                if (ep != std::string::npos) fullPtx += "\n" + src.substr(ep);
            }
        }

        // 2. Load PTX module
        if (!CU_CHECK(cuModuleLoadDataEx(&cudaMod, fullPtx.c_str(), 0, nullptr, nullptr))) {
            std::cerr << "[CUDA] PTX JIT failed — dumping PTX for diagnostics:\n";
            std::cerr << "=== BEGIN PTX ===\n" << fullPtx << "\n=== END PTX ===\n";
            cleanup(); return;
        }

        // 3. Allocate shared GPU resources
        if (!CU_CHECK(cuMemAlloc(&d_ht,      GPU_HT_TOTAL_BYTES))) { cleanup(); return; }
        if (!CU_CHECK(cuMemAlloc(&d_outCount, sizeof(int64_t))))    { cleanup(); return; }
        CU_CHECK(cuMemsetD8(d_ht,      0, GPU_HT_TOTAL_BYTES));
        CU_CHECK(cuMemsetD8(d_outCount, 0, sizeof(int64_t)));
        // Initialize each join's head-pointer array to -1 (0xFF = "empty bucket").
        // Comes after the memset-to-0 so the pool counter stays 0.
        for (int i = 0; i < numJoins; ++i) {
            CUdeviceptr joinBase = d_ht + (CUdeviceptr)((int64_t)i * PER_JOIN_HT_BYTES);
            CU_CHECK(cuMemsetD8(joinBase, 0xFF, (size_t)(HJ_CAPACITY * 8)));
        }

        // Pre-initialize MIN/MAX agg accumulator slots with sentinel values.
        // Only needed when the query uses MIN or MAX (cuMemsetD8 already zeroed everything).
        if (hasAgg && rootAgg) {
            bool hasMinMax = false;
            for (const auto& spec : rootAgg->getAggTable()->accSpecs)
                if (spec.kind == AggKind::Min || spec.kind == AggKind::Max) { hasMinMax = true; break; }

            if (hasMinMax) {
                int nKeys  = rootAgg->getNumGroupKeys();
                int stride = rootAgg->getHtStrideFields();
                // K>0 has a tag word at offset 0; accumulator slots start at (1+nKeys)
                int accFieldStart = (nKeys > 0) ? (1 + nKeys) : 0;
                std::vector<int64_t> h_init((size_t)(AGG_HT_CAPACITY * stride), 0LL);
                for (int slot = 0; slot < (int)AGG_HT_CAPACITY; ++slot) {
                    for (const auto& spec : rootAgg->getAggTable()->accSpecs) {
                        int64_t* p = &h_init[(size_t)(slot * stride + accFieldStart + spec.accSlot)];
                        if      (spec.kind == AggKind::Min) *p = INT64_MAX;
                        else if (spec.kind == AggKind::Max) *p = INT64_MIN;
                    }
                }
                CU_CHECK(cuMemcpyHtoD(d_ht + (CUdeviceptr)AGG_HT_BASE_OFFSET,
                                       h_init.data(),
                                       h_init.size() * sizeof(int64_t)));
            }
        }

        // 4. Allocate GPU output-column arrays
        for (int c = 0; c < nOutCols; ++c)
            if (!CU_CHECK(cuMemAlloc(&d_outCols[c], GPU_MAX_OUT_ROWS * sizeof(int64_t))))
                { cleanup(); return; }
        {
            std::vector<uint64_t> ptrs((size_t)nOutCols);
            for (int c = 0; c < nOutCols; ++c) ptrs[c] = (uint64_t)d_outCols[c];
            if (!CU_CHECK(cuMemAlloc(&d_outColPtrs, ptrs.size() * sizeof(uint64_t))))
                { cleanup(); return; }
            CU_CHECK(cuMemcpyHtoD(d_outColPtrs, ptrs.data(), ptrs.size() * sizeof(uint64_t)));
        }

        // Helper: upload a table's columns to GPU; builds the in_cols pointer array
        auto uploadTable = [&](const InMemoryTable* tbl,
                               std::vector<CUdeviceptr>& dCols,
                               CUdeviceptr& dInCols) -> bool {
            dInCols = 0;
            if (!tbl || tbl->numRows == 0) return true;
            dCols.resize(tbl->columns.size(), 0);
            for (size_t c = 0; c < tbl->columns.size(); ++c) {
                if (!CU_CHECK(cuMemAlloc(&dCols[c], tbl->numRows * sizeof(int64_t))))
                    return false;
                CU_CHECK(cuMemcpyHtoD(dCols[c], tbl->columns[c].data(),
                                       tbl->numRows * sizeof(int64_t)));
            }
            std::vector<uint64_t> ptrs(tbl->columns.size());
            for (size_t c = 0; c < tbl->columns.size(); ++c) ptrs[c] = (uint64_t)dCols[c];
            if (!CU_CHECK(cuMemAlloc(&dInCols, ptrs.size() * sizeof(uint64_t)))) return false;
            CU_CHECK(cuMemcpyHtoD(dInCols, ptrs.data(), ptrs.size() * sizeof(uint64_t)));
            return true;
        };

        // Helper: launch a named kernel over a table
        auto launch = [&](const char* kname, const InMemoryTable* tbl) {
            CUfunction fn;
            if (!CU_CHECK(cuModuleGetFunction(&fn, cudaMod, kname))) return;
            std::vector<CUdeviceptr> dCols;
            CUdeviceptr dInCols = 0;
            if (!uploadTable(tbl, dCols, dInCols)) {
                if (dInCols) cuMemFree(dInCols);
                for (auto& dc : dCols) if (dc) cuMemFree(dc);
                return;
            }
            int64_t nRows = tbl ? (int64_t)tbl->numRows : 0LL;
            void* args[] = { &dInCols, &d_outColPtrs, &nRows, &d_outCount, &d_ht };
            int blockSz = 256;
            int gridSz  = (int)std::max<int64_t>(1LL, (nRows + blockSz - 1) / blockSz);
            CU_CHECK(cuLaunchKernel(fn, (unsigned)gridSz, 1, 1,
                                    (unsigned)blockSz, 1, 1, 0, nullptr, args, nullptr));
            CU_CHECK(cuCtxSynchronize());
            if (dInCols) cuMemFree(dInCols);
            for (auto& dc : dCols) if (dc) cuMemFree(dc);
        };

        // Helper: launch the agg output-scan kernel over all AGG_HT_CAPACITY slots.
        // Each thread handles one slot; no input-column pointer is needed.
        auto launchScan = [&](const char* kname) {
            CUfunction fn;
            if (!CU_CHECK(cuModuleGetFunction(&fn, cudaMod, kname))) return;
            int64_t nSlots = AGG_HT_CAPACITY;
            CUdeviceptr dInColsNull = 0;
            void* args[] = { &dInColsNull, &d_outColPtrs, &nSlots,
                             &d_outCount, &d_ht };
            // Launch exactly AGG_HT_CAPACITY threads (4 blocks × 256 threads).
            int blockSz = 256;
            int gridSz  = (int)(AGG_HT_CAPACITY / blockSz);  // = 4
            CU_CHECK(cuLaunchKernel(fn, (unsigned)gridSz, 1, 1,
                                    (unsigned)blockSz, 1, 1, 0, nullptr, args, nullptr));
            CU_CHECK(cuCtxSynchronize());
        };

        // 5. Execute kernel(s)
        if (numJoins > 0 && !hasAgg) {
            // Pure join: build each join's HT, then probe (writes to out_cols).
            for (int i = 0; i < numJoins; ++i)
                launch(("sql_query_build_" + std::to_string(i)).c_str(),
                       findScan(allJoins[i]->buildSideOp()));
            launch("sql_query_probe", findDriverScan(plan.root));
        } else if (hasAgg && numJoins > 0) {
            // Join + agg: build all join HTs, probe+accumulate, then output-scan.
            for (int i = 0; i < numJoins; ++i)
                launch(("sql_query_build_" + std::to_string(i)).c_str(),
                       findScan(allJoins[i]->buildSideOp()));
            launch("sql_query_probe", findDriverScan(plan.root));
            launchScan("sql_query_scan");
        } else if (hasAgg) {
            // Plain agg: accumulate then output-scan.
            launch("sql_query", findScan(plan.root));
            launchScan("sql_query_scan");
        } else {
            // Simple scan / filter / project.
            launch("sql_query", findScan(plan.root));
        }

        // 6. Collect results — always via out_count + out_cols.
        // For agg queries the output-scan kernel writes rows to out_cols, so
        // the same readback path works for both agg and non-agg queries.
        {
            int64_t h_outCount = 0;
            CU_CHECK(cuMemcpyDtoH(&h_outCount, d_outCount, sizeof(int64_t)));
            h_outCount = std::min(h_outCount, GPU_MAX_OUT_ROWS);
            if (h_outCount > 0) {
                std::vector<std::vector<int64_t>> colData((size_t)nOutCols);
                for (int c = 0; c < nOutCols; ++c) {
                    colData[(size_t)c].resize((size_t)h_outCount);
                    CU_CHECK(cuMemcpyDtoH(colData[(size_t)c].data(), d_outCols[(size_t)c],
                                           (size_t)h_outCount * sizeof(int64_t)));
                }
                for (int64_t r = 0; r < h_outCount; ++r) {
                    std::vector<int64_t> row((size_t)nOutCols);
                    for (int c = 0; c < nOutCols; ++c)
                        row[(size_t)c] = colData[(size_t)c][(size_t)r];
                    qr.rows.push_back(std::move(row));
                }
            }
        }

        cleanup();
    };
    cudaRun();
#else
    (void)hasAgg; (void)rootAgg; (void)rootJoin; (void)subJoin; (void)findScan;
    std::cerr << "[WARNING] Built without CUDA — GPU execution disabled\n";
#endif // HAVE_CUDA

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
