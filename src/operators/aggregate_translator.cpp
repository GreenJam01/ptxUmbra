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

    // Output-scan mode: instead of re-running child accumulation, emit the
    // "scan the agg HT and emit rows" kernel body.  The parent chain (e.g.
    // SelectTranslator for HAVING, or PrintTranslator directly) has already
    // had its own parent set by the caller before calling produce() on us.
    if (outputScanMode_) {
        emitOutputKernel(parentOp);
        return;
    }

    IRProgram& prog = ctx->program;

    // For global aggregates (no group keys): seed one empty group before consuming.
    // Note: addCall() is a no-op in PTX; the GPU uses slot 0 and the
    // occupied-count mechanism signals non-empty results.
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

// AGG_HT_CAPACITY, AGG_HT_BASE_OFFSET are in aggregate_translator.hpp.

void AggregateTranslator::consumeChild(ConsumerScope& scope) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    // ── Slot layout ──────────────────────────────────────────────────────────
    // K=0 (global): [acc_0..acc_{A-1}][count]         stride = A+1 fields
    // K>0 (GROUP BY): [tag][key_0..key_{K-1}][acc_0..acc_{A-1}][count]
    //                 tag at offset 0 (CAS sentinel: 0=empty, fullHash=occupied)
    //                 key_k at (1+k)*8,  acc_s at (1+K+s)*8,  count at (1+K+A)*8
    //                 stride = K+A+2 fields
    // Using fullHash (hash of ALL keys) as the CAS tag eliminates the multi-key
    // initialization race: no individual key fields need to be read during build.
    int numGroupKeys = (int)groupSpecs.size();
    int numAccSlots  = aggTable->numAccs;
    int keyOff       = (numGroupKeys > 0) ? 1 : 0;  // 0 for global, 1 for GROUP BY (tag word)
    int strideFields = keyOff + numGroupKeys + numAccSlots + 1;

    // Evaluate group key expressions
    std::vector<SQLValue> keyVals;
    for (const GroupSpec& gs : groupSpecs)
        keyVals.push_back(gs.keyEval(scope));

    // Evaluate aggregate argument expressions (one per logical aggSpec)
    std::vector<SQLValue> aggArgVals;
    for (const AggSpec& as : aggSpecs) {
        if (as.kind == AggKind::CountStar) {
            aggArgVals.push_back(makeNonNullSQLValue(
                prog.addConstInt(1, IRType::Int64), SQLType::BigInt, cg));
        } else if (as.argEval) {
            aggArgVals.push_back(as.argEval(scope));
        } else {
            aggArgVals.push_back(makeNonNullSQLValue(
                prog.addConstInt(0, IRType::Int64), SQLType::BigInt, cg));
        }
    }

    // Agg HT pointer = param[4] + AGG_HT_BASE_OFFSET
    IRValueRef htBase   = IRProgram::paramRef(prog.currentFnIdx, 4);
    IRValueRef htOffset = prog.addConstInt(AGG_HT_BASE_OFFSET, IRType::Int64);
    IRValueRef htPtr    = prog.addGEP(htBase, htOffset);

    // Stride constant (emitted in current/entry block, used inside probe loop)
    IRValueRef stride = prog.addConstInt(strideFields * 8, IRType::Int64);

    // ── Probe-loop state ─────────────────────────────────────────────────────
    IRValueRef slotPtr     = NullRef;  // pointer to start of matched/claimed slot
    IRValueRef slotIdxPhi  = NullRef;  // PHI node for slot index in probe loop
    IRValueRef mask64      = NullRef;
    IRValueRef one64       = NullRef;
    uint32_t   probeHdrBlk = 0;
    uint32_t   probeNxtBlk = 0;
    uint32_t   probeDoneBlk= 0;

    if (groupSpecs.empty()) {
        // Global aggregate: always slot 0
        slotPtr = htPtr;
    } else {
        // GROUP BY: tag-based linear probing.
        // fullHash = hash of ALL group keys (non-zero by construction).
        // CAS(tag, 0, fullHash): 0→fullHash claims slot; tag==fullHash is our group.
        // Tag-based match means we NEVER read individual key fields during build,
        // eliminating all multi-key initialization races.
        UInt64 h = hashValues(cg, keyVals);
        IRValueRef zero64   = prog.addConstInt(0, IRType::Int64);
        // Ensure non-zero: OR with ZExt(h==0) gives 0→1, non-zero→unchanged
        IRValueRef isZero   = prog.addBinary(Opcode::CmpEq, IRType::Bool, h.ref, zero64);
        IRValueRef zeroAdj  = prog.addUnary(Opcode::ZExt, IRType::Int64, isZero);
        IRValueRef fullHash = prog.addBinary(Opcode::Or,  IRType::Int64, h.ref, zeroAdj);

        mask64    = prog.addConstInt(AGG_HT_CAPACITY - 1, IRType::Int64);
        one64     = prog.addConstInt(1, IRType::Int64);
        IRValueRef initSlot = prog.addBinary(Opcode::And, IRType::Int64, fullHash, mask64);

        // Block layout:
        //   entryBlk    → probeHdrBlk
        //   probeHdrBlk: slotIdx PHI, CAS tag, isNew → probeNewBlk
        //                                              isMatch → probeUpdBlk
        //                                              else → probeNxtBlk
        //   probeNewBlk: write key_0..K-1 (for output scan), → probeUpdBlk
        //   probeUpdBlk: update accumulators, increment count, → probeDoneBlk
        //   probeNxtBlk: advance slot, patch back-edge PHI, → probeHdrBlk
        //   probeDoneBlk: [fall through]
        uint32_t entryBlk    = prog.currentBlkIdx;
        probeHdrBlk          = prog.addBlock("agg_probe_hdr");
        uint32_t chkMatchBlk = prog.addBlock("agg_probe_chkmatch");
        uint32_t probeNewBlk = prog.addBlock("agg_probe_new");
        uint32_t probeUpdBlk = prog.addBlock("agg_probe_upd");
        probeNxtBlk          = prog.addBlock("agg_probe_nxt");
        probeDoneBlk         = prog.addBlock("agg_probe_done");

        // entryBlk → probeHdrBlk
        prog.addBranch(probeHdrBlk);

        // ── probeHdrBlk ──────────────────────────────────────────────────────
        prog.setInsertionPoint(prog.currentFnIdx, probeHdrBlk);
        slotIdxPhi = prog.addPhi(IRType::Int64,
                                 {{initSlot, entryBlk}, {NullRef, 0}});
        IRValueRef byteOff = prog.addBinary(Opcode::Mul, IRType::Int64, slotIdxPhi, stride);
        IRValueRef curSlot = prog.addGEP(htPtr, byteOff);  // tag word is at offset 0

        IRValueRef oldTag  = prog.addAtomicCAS(curSlot, zero64, fullHash);
        IRValueRef isNew   = prog.addBinary(Opcode::CmpEq, IRType::Bool, oldTag, zero64);
        prog.addCondBranch(isNew, probeNewBlk, chkMatchBlk);

        // ── chkMatchBlk ──────────────────────────────────────────────────────
        prog.setInsertionPoint(prog.currentFnIdx, chkMatchBlk);
        IRValueRef isMatch = prog.addBinary(Opcode::CmpEq, IRType::Bool, oldTag, fullHash);
        prog.addCondBranch(isMatch, probeUpdBlk, probeNxtBlk);

        // ── probeNewBlk: we claimed the slot — write key_0..K-1 ──────────────
        prog.setInsertionPoint(prog.currentFnIdx, probeNewBlk);
        for (int k = 0; k < numGroupKeys; ++k) {
            IRValueRef kPtr = prog.addGEP(curSlot, prog.addConstInt((1 + k) * 8, IRType::Int64));
            prog.addStore(kPtr, keyVals[k].valueRef);
        }
        prog.addBranch(probeUpdBlk);

        // Continue in probeUpdBlk for common accumulator-update code
        prog.setInsertionPoint(prog.currentFnIdx, probeUpdBlk);
        slotPtr = curSlot;  // IRValueRef from probeHdrBlk (dominates probeUpdBlk)
    }

    // ── Common: atomic accumulator updates ────────────────────────────────────
    for (int ai = 0; ai < (int)aggSpecs.size(); ++ai) {
        const AggSpec& as = aggSpecs[ai];
        int physSlot = as.accSlot;
        IRValueRef accPtr = prog.addGEP(
            slotPtr, prog.addConstInt((keyOff + numGroupKeys + physSlot) * 8, IRType::Int64));

        switch (as.kind) {
        case AggKind::Sum:
            if (as.isFloat)
                prog.addAtomicAddF64(accPtr, aggArgVals[ai].valueRef);
            else
                prog.addAtomicAdd(accPtr, aggArgVals[ai].valueRef);
            break;
        case AggKind::CountStar:
            prog.addAtomicAdd(accPtr, aggArgVals[ai].valueRef);
            break;
        case AggKind::Count: {
            IRValueRef nullSentinel = prog.addConstInt(
                std::numeric_limits<int64_t>::min(), IRType::Int64);
            IRValueRef isNotNull = prog.addBinary(Opcode::CmpNe, IRType::Bool,
                                                  aggArgVals[ai].valueRef, nullSentinel);
            IRValueRef increment = prog.addUnary(Opcode::ZExt, IRType::Int64, isNotNull);
            prog.addAtomicAdd(accPtr, increment);
            break;
        }
        case AggKind::CountDistinct: {
            // Deduplicated count via DIST_HT (param[4] + DIST_HT_BASE_OFFSET).
            // Composite key = (groupSlotIdx * BIG_PRIME) XOR distinctValue, guaranteed != 0.
            // CAS(slot, 0, key): success → new pair → increment accPtr.
            // Existing (old==key) or collision → advance slot and retry.
            IRValueRef slotIdent = (slotIdxPhi != NullRef)
                ? slotIdxPhi : prog.addConstInt(0LL, IRType::Int64);

            IRValueRef prime    = prog.addConstInt((int64_t)0x9e3779b97f4a7c15ULL, IRType::Int64);
            IRValueRef scramble = prog.addBinary(Opcode::Mul, IRType::Int64, slotIdent, prime);
            IRValueRef dKey     = prog.addBinary(Opcode::Xor, IRType::Int64,
                                                  scramble, aggArgVals[ai].valueRef);
            IRValueRef dIsZ     = prog.addBinary(Opcode::CmpEq, IRType::Bool, dKey,
                                                  prog.addConstInt(0LL, IRType::Int64));
            IRValueRef dKeyNZ   = prog.addBinary(Opcode::Or, IRType::Int64, dKey,
                                                  prog.addUnary(Opcode::ZExt, IRType::Int64, dIsZ));

            IRValueRef dHtPtr  = prog.addGEP(
                IRProgram::paramRef(prog.currentFnIdx, 4),
                prog.addConstInt(DIST_HT_BASE_OFFSET, IRType::Int64));
            IRValueRef dMask   = prog.addConstInt(DIST_HT_CAPACITY - 1, IRType::Int64);
            IRValueRef dInit   = prog.addBinary(Opcode::And, IRType::Int64, dKeyNZ, dMask);

            // Block layout:
            //   <cur> → dPrbBlk
            //   dPrbBlk: PHI slot, CAS probe → dFndBlk (empty|same) | dNxtBlk (collision)
            //   dFndBlk: if empty → dNewBlk; else → dDoneBlk (already counted)
            //   dNewBlk: AtomicAdd(accPtr, 1) → dDoneBlk
            //   dNxtBlk: advance slot, patch phi → dPrbBlk
            //   dDoneBlk: [continue with next accumulator]
            uint32_t dCurBlk  = prog.currentBlkIdx;
            uint32_t dPrbBlk  = prog.addBlock("dist_probe");
            uint32_t dFndBlk  = prog.addBlock("dist_found");
            uint32_t dNewBlk  = prog.addBlock("dist_new");
            uint32_t dNxtBlk  = prog.addBlock("dist_nxt");
            uint32_t dDoneBlk = prog.addBlock("dist_done");

            prog.addBranch(dPrbBlk);
            prog.setInsertionPoint(prog.currentFnIdx, dPrbBlk);

            IRValueRef dSlotPhi = prog.addPhi(IRType::Int64, {{dInit, dCurBlk}, {NullRef, 0}});
            IRValueRef dBOff   = prog.addBinary(Opcode::Mul, IRType::Int64, dSlotPhi,
                                                 prog.addConstInt(8LL, IRType::Int64));
            IRValueRef dPtr    = prog.addGEP(dHtPtr, dBOff);
            IRValueRef dOld    = prog.addAtomicCAS(dPtr,
                                                    prog.addConstInt(0LL, IRType::Int64), dKeyNZ);
            IRValueRef dEmpty  = prog.addBinary(Opcode::CmpEq, IRType::Bool, dOld,
                                                 prog.addConstInt(0LL, IRType::Int64));
            IRValueRef dSame   = prog.addBinary(Opcode::CmpEq, IRType::Bool, dOld, dKeyNZ);
            IRValueRef dStop   = prog.addBinary(Opcode::LOr, IRType::Bool, dEmpty, dSame);
            prog.addCondBranch(dStop, dFndBlk, dNxtBlk);

            prog.setInsertionPoint(prog.currentFnIdx, dFndBlk);
            prog.addCondBranch(dEmpty, dNewBlk, dDoneBlk);

            prog.setInsertionPoint(prog.currentFnIdx, dNewBlk);
            prog.addAtomicAdd(accPtr, prog.addConstInt(1LL, IRType::Int64));
            prog.addBranch(dDoneBlk);

            prog.setInsertionPoint(prog.currentFnIdx, dNxtBlk);
            IRValueRef dNext = prog.addBinary(Opcode::And, IRType::Int64,
                prog.addBinary(Opcode::Add, IRType::Int64, dSlotPhi,
                               prog.addConstInt(1LL, IRType::Int64)),
                dMask);
            prog.patchPhiEntry(dSlotPhi, 1, dNext, dNxtBlk);
            prog.addBranch(dPrbBlk);

            prog.setInsertionPoint(prog.currentFnIdx, dDoneBlk);
            break;
        }
        case AggKind::Avg: {
            if (as.isFloat)
                prog.addAtomicAddF64(accPtr, aggArgVals[ai].valueRef);
            else
                prog.addAtomicAdd(accPtr, aggArgVals[ai].valueRef);
            IRValueRef cntPtr = prog.addGEP(
                slotPtr, prog.addConstInt((keyOff + numGroupKeys + physSlot + 1) * 8, IRType::Int64));
            prog.addAtomicAdd(cntPtr, prog.addConstInt(1, IRType::Int64));
            break;
        }
        case AggKind::Min:
            prog.addAtomicMin(accPtr, aggArgVals[ai].valueRef);
            break;
        case AggKind::Max:
            prog.addAtomicMax(accPtr, aggArgVals[ai].valueRef);
            break;
        }
    }

    // Increment the occupied-count field
    IRValueRef countPtr = prog.addGEP(
        slotPtr, prog.addConstInt((keyOff + numGroupKeys + numAccSlots) * 8, IRType::Int64));
    prog.addAtomicAdd(countPtr, prog.addConstInt(1, IRType::Int64));

    // ── Close probe loop (GROUP BY only) ──────────────────────────────────────
    if (!groupSpecs.empty()) {
        prog.addBranch(probeDoneBlk);

        // probeNxtBlk: (slotIdx + 1) & mask → loop back
        prog.setInsertionPoint(prog.currentFnIdx, probeNxtBlk);
        IRValueRef nextSlot = prog.addBinary(Opcode::And, IRType::Int64,
            prog.addBinary(Opcode::Add, IRType::Int64, slotIdxPhi, one64),
            mask64);
        prog.patchPhiEntry(slotIdxPhi, 1, nextSlot, probeNxtBlk);
        prog.addBranch(probeHdrBlk);

        // Caller continues emitting into probeDoneBlk
        prog.setInsertionPoint(prog.currentFnIdx, probeDoneBlk);
    }
}

void AggregateTranslator::emitOutput() {
    // No-op: output is emitted by a dedicated output-scan kernel via
    // emitOutputKernel(), which is invoked from produce() when outputScanMode_=true.
}

// ─── emitOutputKernel ─────────────────────────────────────────────────────────
// Generates the "scan the agg HT → emit rows" kernel body.
// Called in output-scan mode from produce().  Each GPU thread processes one
// agg HT slot; if occupied, it finalises the aggregates, binds the result IUs,
// and calls parent->consume() — which applies any HAVING predicate and then
// writes matching rows to the output columns via PrintTranslator.
//
// Callers must add ctx->program.addReturn() after this to close the kernel.

void AggregateTranslator::emitOutputKernel(OperatorTranslator* parent) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    int nKeys      = (int)groupSpecs.size();
    int nAccSlots  = aggTable->numAccs;
    int nKeyOff    = (nKeys > 0) ? 1 : 0;   // tag word present only for GROUP BY
    int strideF    = nKeyOff + nKeys + nAccSlots + 1;

    // Thread ID = agg HT slot index.
    IRValueRef tid = prog.addThreadId();

    // Guard: tid >= AGG_HT_CAPACITY → skip (we launch exactly AGG_HT_CAPACITY
    // threads, but the guard is cheap insurance).
    IRValueRef cap      = prog.addConstInt(AGG_HT_CAPACITY, IRType::Int64);
    IRValueRef inBounds = prog.addBinary(Opcode::CmpLt, IRType::Bool, tid, cap);

    uint32_t activeBlk = prog.addBlock("agg_out_active");
    uint32_t doneBlk   = prog.addBlock("agg_out_done");
    prog.addCondBranch(inBounds, activeBlk, doneBlk);

    prog.setInsertionPoint(prog.currentFnIdx, activeBlk);

    // Compute row pointer inside the agg HT region (param[4] + AGG_HT_BASE_OFFSET).
    IRValueRef htBase   = IRProgram::paramRef(prog.currentFnIdx, 4);
    IRValueRef htOff    = prog.addConstInt(AGG_HT_BASE_OFFSET, IRType::Int64);
    IRValueRef htPtr    = prog.addGEP(htBase, htOff);
    IRValueRef stride   = prog.addConstInt((int64_t)strideF * 8, IRType::Int64);
    IRValueRef bOff     = prog.addBinary(Opcode::Mul, IRType::Int64, tid, stride);
    IRValueRef rowPtr   = prog.addGEP(htPtr, bOff);

    // Occupied check:
    //   K=0 (global): check count field at (nAccSlots)*8 (no tag/key fields)
    //   K>0 (GROUP BY): check tag field at offset 0 (non-zero = occupied)
    IRValueRef occOff = prog.addConstInt((int64_t)(nKeyOff + nKeys + nAccSlots) * 8, IRType::Int64);
    IRValueRef occPtr = prog.addGEP(rowPtr, occOff);
    IRValueRef occ;
    if (nKeys > 0) {
        // For GROUP BY: use the tag word (offset 0) — non-zero means slot is claimed
        IRValueRef tagPtr = rowPtr;  // tag at offset 0
        occ = prog.addLoad(IRType::Int64, tagPtr);
    } else {
        occ = prog.addLoad(IRType::Int64, occPtr);  // global agg: use count field
    }
    IRValueRef isOcc  = prog.addBinary(Opcode::CmpNe, IRType::Bool, occ,
                                        prog.addConstInt(0LL, IRType::Int64));

    uint32_t emitBlk = prog.addBlock("agg_out_emit");
    prog.addCondBranch(isOcc, emitBlk, doneBlk);

    prog.setInsertionPoint(prog.currentFnIdx, emitBlk);

    // Build the consumer scope: bind group-key IUs and finalised agg output IUs.
    ConsumerScope scope;

    // Group keys — stored at offsets (nKeyOff + k) * 8
    for (int k = 0; k < nKeys; ++k) {
        IRValueRef kPtr = prog.addGEP(rowPtr,
                                      prog.addConstInt((int64_t)(nKeyOff + k) * 8, IRType::Int64));
        IRValueRef kVal = prog.addLoad(IRType::Int64, kPtr);
        scope.bind(groupSpecs[k].outputIU,
                   makeNonNullSQLValue(kVal, groupSpecs[k].outputIU->type, cg));
    }

    // Aggregate outputs (with finalisation for AVG)
    for (int ai = 0; ai < (int)aggSpecs.size(); ++ai) {
        const AggSpec& as = aggSpecs[ai];
        int physSlot = as.accSlot;

        IRValueRef finalVal;
        if (as.kind == AggKind::Avg) {
            // AVG = sum / count  (GPU-side float finalisation)
            IRValueRef sumPtr = prog.addGEP(rowPtr,
                prog.addConstInt((int64_t)(nKeyOff + nKeys + physSlot) * 8, IRType::Int64));
            IRValueRef sumRaw = prog.addLoad(IRType::Int64, sumPtr);

            IRValueRef cntPtr = prog.addGEP(rowPtr,
                prog.addConstInt((int64_t)(nKeyOff + nKeys + physSlot + 1) * 8, IRType::Int64));
            IRValueRef cntRaw = prog.addLoad(IRType::Int64, cntPtr);

            IRValueRef sumF = as.isFloat
                ? prog.addBitcastIntToFloat(sumRaw)   // f64 bits already stored
                : prog.addSIToFP(sumRaw);             // integer → f64
            IRValueRef cntF = prog.addSIToFP(cntRaw); // count is always an integer

            IRValueRef quotF = prog.addFDiv(sumF, cntF);
            finalVal = prog.addBitcastFloatToInt(quotF);  // store result as u64 bits
        } else {
            IRValueRef accPtr = prog.addGEP(rowPtr,
                prog.addConstInt((int64_t)(nKeyOff + nKeys + physSlot) * 8, IRType::Int64));
            finalVal = prog.addLoad(IRType::Int64, accPtr);
        }

        scope.bind(as.outputIU,
                   makeNonNullSQLValue(finalVal, as.outputIU->type, cg));
    }

    // Emit through the parent chain:
    //   HAVING case:   SelectTranslator → PrintTranslator
    //   No-HAVING case: PrintTranslator directly
    // SelectTranslator::consume will call IfStmt, which may change the
    // insertion point.  After consume() returns we are in the IfStmt merge
    // block (or still in emitBlk if there was no IfStmt).
    if (parent) parent->consume(scope, this);

    // From the current block (emitBlk or IfStmt merge), jump to done.
    prog.addBranch(doneBlk);
    prog.setInsertionPoint(prog.currentFnIdx, doneBlk);
    // Caller adds addReturn() to doneBlk.
}
