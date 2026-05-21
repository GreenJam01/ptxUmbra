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

    // Evaluate group key expressions
    std::vector<SQLValue> keyVals;
    for (const GroupSpec& gs : groupSpecs)
        keyVals.push_back(gs.keyEval(scope));

    // Evaluate aggregate argument expressions
    std::vector<SQLValue> aggArgs;
    for (const AggSpec& as : aggSpecs) {
        if (as.kind == AggKind::CountStar) {
            aggArgs.push_back(makeNonNullSQLValue(prog.addConstInt(1, IRType::Int64), SQLType::BigInt, cg)); // Count is just +1
        } else if (as.argEval) {
            aggArgs.push_back(as.argEval(scope));
        }
    }

    // -- GPU PTX Adaptation: Skip CPU host structures --
    // We emit IR to atomically update a hash table in GPU global memory.
    // In a real system, the hash table pointer would be a parameter.
    // For this POC, we use a dummy base pointer and compute an offset.
    IRValueRef basePtr = prog.addConstInt(0x400000000ULL, IRType::Ptr);
    IRValueRef slotIndex;

    if (groupSpecs.empty()) {
        slotIndex = prog.addConstInt(0, IRType::Int64);
    } else {
        UInt64 h = hashValues(cg, keyVals);
        // modulo hash by some dummy bucket count
        IRValueRef capacity = prog.addConstInt(1024, IRType::Int64);
        slotIndex = prog.addBinary(Opcode::Rem, IRType::Int64, h.ref, capacity);
    }

    // Emulate atomic aggregation into the slots
    // slotPtr = basePtr + slotIndex * (row_stride)
    IRValueRef stride = prog.addConstInt(aggArgs.size() * 8, IRType::Int64);
    IRValueRef byteOffset = prog.addBinary(Opcode::Mul, IRType::Int64, slotIndex, stride);
    IRValueRef rowPtr = prog.addGEP(basePtr, byteOffset);

    for (size_t i = 0; i < aggArgs.size(); ++i) {
        IRValueRef colOffset = prog.addConstInt(i * 8, IRType::Int64);
        IRValueRef accPtr = prog.addGEP(rowPtr, colOffset);
        prog.addAtomicAdd(accPtr, aggArgs[i].valueRef);
    }
}

void AggregateTranslator::emitOutput() {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    // -- GPU PTX Adaptation: Skip CPU host structures --
    // We simulate scanning the hash table built in the first phase.
    
    // For POC, simulate some number of groups (1 for global, 16 for group by).
    int64_t numGroups = groupSpecs.empty() ? 1 : 16;
    IRValueRef totalGroups = prog.addConstInt(numGroups, IRType::Int64);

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
    IRValueRef basePtr = prog.addConstInt(0x400000000ULL, IRType::Ptr);
    IRValueRef stride = prog.addConstInt(aggSpecs.size() * 8, IRType::Int64);
    IRValueRef byteOffset = prog.addBinary(Opcode::Mul, IRType::Int64, idxPhi, stride);
    IRValueRef rowPtr = prog.addGEP(basePtr, byteOffset);

    // Simulated dummy loads for keys/aggs.
    for (size_t i = 0; i < groupSpecs.size(); ++i) {
        IRValueRef keyVal = prog.addConstInt(0, IRType::Int64);
        outScope.bind(groupSpecs[i].outputIU, makeNonNullSQLValue(keyVal, groupSpecs[i].outputIU->type, cg));
    }

    for (size_t i = 0; i < aggSpecs.size(); ++i) {
        IRValueRef colOffset = prog.addConstInt(i * 8, IRType::Int64);
        IRValueRef accPtr = prog.addGEP(rowPtr, colOffset);
        IRValueRef accVal = prog.addLoad(IRType::Int64, accPtr);
        outScope.bind(aggSpecs[i].outputIU, makeNonNullSQLValue(accVal, aggSpecs[i].outputIU->type, cg));
    }

    if (parentOp) parentOp->consume(outScope, this);

    IRValueRef idxNext = prog.addBinary(Opcode::Add, IRType::Int64, idxPhi, one);
    uint32_t backEdgeBlk = prog.currentBlkIdx;
    prog.patchPhiEntry(idxPhi, 1, idxNext, backEdgeBlk);
    prog.addBranch(headerBlk);

    prog.setInsertionPoint(prog.currentFnIdx, exitBlk);
}
