// aggregate_translator.cpp - Aggregate operator implementation

#include "aggregate_translator.hpp"
#include "../codegen/tuple_ops.hpp"
#include <cassert>
#include <cstring>
#include <climits>
#include <limits>

// ─── RuntimeAggTable ─────────────────────────────────────────────────────────

void RuntimeAggTable::initAcc(Entry& e, int specIdx) const {
    const AccSpec& spec = accSpecs[specIdx];
    int slot = spec.accSlot;
    switch (spec.kind) {
    case AggKind::Sum:
        e.accs[slot] = 0;
        break;
    case AggKind::CountStar:
    case AggKind::Count:
        e.accs[slot] = 0;
        break;
    case AggKind::CountDistinct:
        // Distinct set is stored in distSets; the accs slot is unused but allocated
        // to keep other accumulators' slot indices stable.
        e.accs[slot] = 0;
        break;
    case AggKind::Min:
        if (spec.isFloat) {
            double maxVal = std::numeric_limits<double>::max();
            std::memcpy(&e.accs[slot], &maxVal, 8);
        } else {
            e.accs[slot] = INT64_MAX;
        }
        break;
    case AggKind::Max:
        if (spec.isFloat) {
            double minVal = std::numeric_limits<double>::lowest();
            std::memcpy(&e.accs[slot], &minVal, 8);
        } else {
            e.accs[slot] = INT64_MIN;
        }
        break;
    case AggKind::Avg:
        e.accs[slot] = 0;       // sum
        e.accs[slot + 1] = 0;   // count
        break;
    }
}

void RuntimeAggTable::updateAcc(Entry& e, size_t entryIdx, int specIdx, int64_t v) {
    const AccSpec& spec = accSpecs[specIdx];
    int slot = spec.accSlot;
    switch (spec.kind) {
    case AggKind::Sum:
        if (spec.isFloat)
            e.accs[slot] = SQLRuntime::fadd(e.accs[slot], v);
        else
            e.accs[slot] += v;
        break;
    case AggKind::CountStar:
        e.accs[slot]++;
        break;
    case AggKind::Count:
        // Skip null-sentinel values (INT64_MIN = unmatched row from LEFT OUTER JOIN)
        if (v != std::numeric_limits<int64_t>::min())
            e.accs[slot]++;
        break;
    case AggKind::CountDistinct:
        // Insert into the per-group distinct set; duplicate inserts are no-ops.
        distSets[slot][entryIdx].insert(v);
        break;
    case AggKind::Min:
        if (spec.isFloat) {
            if (SQLRuntime::flt(v, e.accs[slot])) e.accs[slot] = v;
        } else {
            if (v < e.accs[slot]) e.accs[slot] = v;
        }
        break;
    case AggKind::Max:
        if (spec.isFloat) {
            if (SQLRuntime::fgt(v, e.accs[slot])) e.accs[slot] = v;
        } else {
            if (v > e.accs[slot]) e.accs[slot] = v;
        }
        break;
    case AggKind::Avg:
        if (spec.isFloat)
            e.accs[slot] = SQLRuntime::fadd(e.accs[slot], v);
        else
            e.accs[slot] += v;
        e.accs[slot + 1]++;  // count
        break;
    }
}

int64_t RuntimeAggTable::finalizeAcc(const Entry& e, size_t entryIdx, int specIdx) const {
    const AccSpec& spec = accSpecs[specIdx];
    int slot = spec.accSlot;
    if (spec.kind == AggKind::CountDistinct) {
        auto slotIt = distSets.find(slot);
        if (slotIt == distSets.end()) return 0;
        auto entryIt = slotIt->second.find(entryIdx);
        if (entryIt == slotIt->second.end()) return 0;
        return static_cast<int64_t>(entryIt->second.size());
    }
    if (spec.kind == AggKind::Avg) {
        int64_t count = e.accs[slot + 1];
        if (count == 0) return 0;
        if (spec.isFloat) {
            // Input was Double: sum is float bits → fdiv
            double dCount = static_cast<double>(count);
            int64_t countBits;
            std::memcpy(&countBits, &dCount, sizeof(countBits));
            return SQLRuntime::fdiv(e.accs[slot], countBits);
        }
        // Input was Integer: sum is integer → convert to double at finalize
        double d = static_cast<double>(e.accs[slot]) / static_cast<double>(count);
        int64_t bits;
        std::memcpy(&bits, &d, sizeof(bits));
        return bits;
    }
    return e.accs[slot];
}

void RuntimeAggTable::upsert(RuntimeAggTable* tbl, uint64_t hash,
                              const int64_t* keys, const int64_t* aggArgs) {
    auto& bucket = tbl->index[hash];
    for (size_t entryIdx : bucket) {
        Entry& e = tbl->entries[entryIdx];
        bool match = true;
        for (int i = 0; i < tbl->numKeys && match; ++i)
            if (e.keys[i] != keys[i]) match = false;
        if (match) {
            int argIdx = 0;
            for (int ai = 0; ai < (int)tbl->accSpecs.size(); ++ai) {
                int64_t v = (tbl->accSpecs[ai].kind == AggKind::CountStar) ? 0
                                                                             : aggArgs[argIdx++];
                tbl->updateAcc(e, entryIdx, ai, v);
            }
            return;
        }
    }
    tbl->entries.emplace_back();
    size_t newIdx = tbl->entries.size() - 1;
    Entry& ne = tbl->entries[newIdx];
    ne.keys.resize(tbl->numKeys);
    ne.accs.resize(tbl->numAccs, 0);
    for (int i = 0; i < tbl->numKeys; ++i) ne.keys[i] = keys[i];
    for (int ai = 0; ai < (int)tbl->accSpecs.size(); ++ai)
        tbl->initAcc(ne, ai);
    int argIdx = 0;
    for (int ai = 0; ai < (int)tbl->accSpecs.size(); ++ai) {
        int64_t v = (tbl->accSpecs[ai].kind == AggKind::CountStar) ? 0
                                                                     : aggArgs[argIdx++];
        tbl->updateAcc(ne, newIdx, ai, v);
    }
    bucket.push_back(newIdx);
}

int64_t RuntimeAggTable::numGroups(RuntimeAggTable* tbl) {
    return static_cast<int64_t>(tbl->entries.size());
}

int64_t RuntimeAggTable::getKey(RuntimeAggTable* tbl, int64_t idx, int64_t keySlot) {
    return tbl->entries[static_cast<size_t>(idx)].keys[keySlot];
}

int64_t RuntimeAggTable::getAgg(RuntimeAggTable* tbl, int64_t idx, int64_t aggSpecIdx) {
    return tbl->finalizeAcc(tbl->entries[static_cast<size_t>(idx)],
                             static_cast<size_t>(idx),
                             static_cast<int>(aggSpecIdx));
}

void RuntimeAggTable::seedEmptyGroup() {
    if (!entries.empty()) return;
    entries.emplace_back();
    Entry& e = entries[0];
    e.keys.resize(numKeys, 0);
    e.accs.resize(numAccs, 0);
    for (int ai = 0; ai < (int)accSpecs.size(); ++ai)
        initAcc(e, ai);
    index[0].push_back(0);
}

// ─── AggregateTranslator ─────────────────────────────────────────────────────

AggregateTranslator::AggregateTranslator(CompilationContext& ctx,
                                          OperatorTranslator* child,
                                          std::vector<GroupSpec> gs,
                                          std::vector<AggSpec>   as)
    : OperatorTranslator(ctx),
      childOperator(child),
      aggTable(new RuntimeAggTable()),
      groupSpecs(std::move(gs)),
      aggSpecs(std::move(as))
{
    // Set up RuntimeAggTable metadata
    aggTable->numKeys = (int)groupSpecs.size();

    // Compute physical accumulator slots
    int slotCounter = 0;
    for (AggSpec& spec : aggSpecs) {
        spec.accSlot = slotCounter;
        RuntimeAggTable::AccSpec rspec;
        rspec.kind    = spec.kind;
        rspec.isFloat = spec.isFloat;
        rspec.accSlot = slotCounter;
        aggTable->accSpecs.push_back(rspec);
        slotCounter += (spec.kind == AggKind::Avg) ? 2 : 1;
    }
    aggTable->numAccs = slotCounter;

    // Initialize translation-time buffers
    keyBuf_.resize(groupSpecs.empty() ? 1 : groupSpecs.size(), 0);
    int nonCountArgs = 0;
    for (const AggSpec& spec : aggSpecs)
        if (spec.kind != AggKind::CountStar) ++nonCountArgs;
    accBuf_.resize(nonCountArgs == 0 ? 1 : nonCountArgs, 0);

    // Output IUs = group key IUs + agg output IUs
    for (const GroupSpec& g : groupSpecs) outputIUs.push_back(g.outputIU);
    for (const AggSpec&   a : aggSpecs)   outputIUs.push_back(a.outputIU);
}

AggregateTranslator::~AggregateTranslator() {
    delete aggTable;
    // IUs are managed by CompilationContext; do not delete them here
}

void AggregateTranslator::produce(OperatorTranslator* p) {
    parentOp = p;
    IRProgram& prog = ctx->program;

    // For global aggregates (no group keys): seed one empty group before consuming
    if (groupSpecs.empty()) {
        IRValueRef tblPtr = prog.addConstInt(
            reinterpret_cast<int64_t>(aggTable), IRType::Ptr);
        using SeedFn = void(*)(RuntimeAggTable*);
        static SeedFn seedFn = [](RuntimeAggTable* tbl) { tbl->seedEmptyGroup(); };
        prog.addCall(IRType::Void, reinterpret_cast<uint64_t>(seedFn), {tblPtr});
    }

    childOperator->produce(this);
    emitOutput();
}

void AggregateTranslator::consume(ConsumerScope& scope, OperatorTranslator* /*child*/) {
    consumeChild(scope);
}

void AggregateTranslator::consumeChild(ConsumerScope& scope) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    IRValueRef tblPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(aggTable), IRType::Ptr);

    // Evaluate group key expressions
    std::vector<SQLValue> keyVals;
    for (const GroupSpec& gs : groupSpecs)
        keyVals.push_back(gs.keyEval(scope));

    // Compute hash of group keys (or 0 for global aggregate)
    IRValueRef hashRef;
    if (groupSpecs.empty()) {
        hashRef = prog.addConstInt(0, IRType::UInt64);
    } else {
        UInt64 h = hashValues(cg, keyVals);
        hashRef = h.ref;
    }

    // Evaluate aggregate argument expressions (skip CountStar — no arg slot)
    std::vector<SQLValue> aggArgs;
    for (const AggSpec& as : aggSpecs) {
        if (as.kind == AggKind::CountStar || !as.argEval)
            continue;
        aggArgs.push_back(as.argEval(scope));
    }

    // Store keys into keyBuf_ using IR Store instructions
    for (size_t i = 0; i < keyVals.size(); ++i) {
        IRValueRef addr = prog.addConstInt(
            reinterpret_cast<int64_t>(&keyBuf_[i]), IRType::Ptr);
        prog.addStore(addr, keyVals[i].valueRef);
    }
    // Store agg args into accBuf_
    for (size_t i = 0; i < aggArgs.size(); ++i) {
        IRValueRef addr = prog.addConstInt(
            reinterpret_cast<int64_t>(&accBuf_[i]), IRType::Ptr);
        prog.addStore(addr, aggArgs[i].valueRef);
    }

    // Call upsert with buffer pointers
    IRValueRef keyBufPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(keyBuf_.data()), IRType::Ptr);
    IRValueRef accBufPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(accBuf_.data()), IRType::Ptr);

    using UpsertFn = void(*)(RuntimeAggTable*, uint64_t, const int64_t*, const int64_t*);
    static UpsertFn upsertFn = [](RuntimeAggTable* tbl, uint64_t hash,
                                   const int64_t* keys, const int64_t* args) {
        RuntimeAggTable::upsert(tbl, hash, keys, args);
    };

    prog.addCall(IRType::Void, reinterpret_cast<uint64_t>(upsertFn),
                 {tblPtr, hashRef, keyBufPtr, accBufPtr});
}

void AggregateTranslator::emitOutput() {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    IRValueRef tblPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(aggTable), IRType::Ptr);

    // Get number of groups
    using NumGroupsFn = int64_t(*)(RuntimeAggTable*);
    static NumGroupsFn numGroupsFn = [](RuntimeAggTable* tbl) -> int64_t {
        return RuntimeAggTable::numGroups(tbl);
    };
    IRValueRef totalGroups = prog.addCall(IRType::Int64,
        reinterpret_cast<uint64_t>(numGroupsFn), {tblPtr});

    using GetKeyFn = int64_t(*)(RuntimeAggTable*, int64_t, int64_t);
    static GetKeyFn getKeyFn = [](RuntimeAggTable* tbl, int64_t idx, int64_t keySlot) -> int64_t {
        return RuntimeAggTable::getKey(tbl, idx, keySlot);
    };

    using GetAggFn = int64_t(*)(RuntimeAggTable*, int64_t, int64_t);
    static GetAggFn getAggFn = [](RuntimeAggTable* tbl, int64_t idx, int64_t aggSpecIdx) -> int64_t {
        return RuntimeAggTable::getAgg(tbl, idx, aggSpecIdx);
    };

    IRValueRef zero = prog.addConstInt(0, IRType::Int64);
    IRValueRef one  = prog.addConstInt(1, IRType::Int64);

    uint32_t headerBlk = prog.addBlock("agg_header");
    uint32_t bodyBlk   = prog.addBlock("agg_body");
    uint32_t exitBlk   = prog.addBlock("agg_exit");

    uint32_t entryBlk = prog.currentBlkIdx;
    prog.addBranch(headerBlk);
    prog.setInsertionPoint(prog.currentFnIdx, headerBlk);

    IRValueRef idxPhi = prog.addPhi(IRType::Int64, {{zero, entryBlk}, {NullRef, 0}});
    IRValueRef hasMore = prog.addBinary(Opcode::CmpLt, IRType::Bool, idxPhi, totalGroups);
    prog.addCondBranch(hasMore, bodyBlk, exitBlk);

    prog.setInsertionPoint(prog.currentFnIdx, bodyBlk);

    // Load group key values and bind to output IUs
    ConsumerScope outScope;
    for (const GroupSpec& gs : groupSpecs) {
        IRValueRef slotConst = prog.addConstInt(gs.keySlot, IRType::Int64);
        IRValueRef keyVal = prog.addCall(IRType::Int64,
            reinterpret_cast<uint64_t>(getKeyFn),
            {tblPtr, idxPhi, slotConst});
        outScope.bind(gs.outputIU, makeNonNullSQLValue(keyVal, gs.outputIU->type, cg));
    }

    // Load aggregate values and bind to output IUs
    for (size_t ai = 0; ai < aggSpecs.size(); ++ai) {
        IRValueRef aiConst = prog.addConstInt(static_cast<int64_t>(ai), IRType::Int64);
        IRValueRef aggVal = prog.addCall(IRType::Int64,
            reinterpret_cast<uint64_t>(getAggFn),
            {tblPtr, idxPhi, aiConst});
        outScope.bind(aggSpecs[ai].outputIU,
                      makeNonNullSQLValue(aggVal, aggSpecs[ai].outputIU->type, cg));
    }

    if (parentOp) parentOp->consume(outScope, this);

    IRValueRef idxNext = prog.addBinary(Opcode::Add, IRType::Int64, idxPhi, one);
    uint32_t backEdgeBlk = prog.currentBlkIdx;
    prog.patchPhiEntry(idxPhi, 1, idxNext, backEdgeBlk);
    prog.addBranch(headerBlk);

    prog.setInsertionPoint(prog.currentFnIdx, exitBlk);
}
