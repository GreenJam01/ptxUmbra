// hash_join_translator.cpp
#include "hash_join_translator.hpp"
#include <algorithm>
#include <limits>

// ─── RuntimeHashTable implementation (precompiled, called via proxy) ───────────

void RuntimeHashTable::insert(RuntimeHashTable* ht, uint64_t hash,
                               const int64_t* keys, const int64_t* payload,
                               int numKeys, int numPayload) {
    HTEntry e;
    for (int i = 0; i < numKeys;    ++i) e.keyData[i]     = keys[i];
    for (int i = 0; i < numPayload; ++i) e.payloadData[i] = payload[i];
    int32_t newIdx = static_cast<int32_t>(ht->entries.size());
    size_t bucket = hash % NUM_BUCKETS;
    ht->entries.push_back(e);
    ht->nexts.push_back(ht->heads[bucket]);
    ht->heads[bucket] = newIdx;
}

RuntimeHashTable* RuntimeHashTable::lookupAll(RuntimeHashTable* ht, uint64_t hash,
                                               const int64_t* probeKeys, int numKeys) {
    size_t bucket = hash % NUM_BUCKETS;
    ht->matchBuffer.clear();
    for (int32_t idx = ht->heads[bucket]; idx != -1; idx = ht->nexts[idx]) {
        HTEntry& entry = ht->entries[static_cast<size_t>(idx)];
        bool match = true;
        for (int i = 0; i < numKeys && match; ++i)
            if (entry.keyData[i] != probeKeys[i]) match = false;
        if (match) ht->matchBuffer.push_back(&entry);
    }
    return ht;
}

int64_t RuntimeHashTable::matchCount(RuntimeHashTable* ht) {
    return static_cast<int64_t>(ht->matchBuffer.size());
}

HTEntry* RuntimeHashTable::matchAt(RuntimeHashTable* ht, int64_t idx) {
    if (idx < 0 || idx >= static_cast<int64_t>(ht->matchBuffer.size()))
        return nullptr;
    return ht->matchBuffer[static_cast<size_t>(idx)];
}

int64_t RuntimeHashTable::semiExistsNe(RuntimeHashTable* ht, int64_t slot, int64_t outerVal) {
    for (HTEntry* e : ht->matchBuffer) {
        if (e->payloadData[slot] != outerVal) return 1;
    }
    return 0;
}

// ─── HashJoinTranslator ─────────────────────────────────────────────────────

HashJoinTranslator::HashJoinTranslator(CompilationContext& ctx,
                                        OperatorTranslator* build,
                                        OperatorTranslator* probe,
                                        IUSet bkeys, IUSet pkeys,
                                        JoinType jt,
                                        IU* sfBuildIU, IU* sfProbeIU)
    : OperatorTranslator(ctx),
      buildSide(build), probeSide(probe),
      buildKeys(bkeys), probeKeys(pkeys),
      hashTable(new RuntimeHashTable()),
      joinType(jt),
      semiFilterBuildIU(sfBuildIU), semiFilterProbeIU(sfProbeIU)
{
    if (joinType == JoinType::Inner || joinType == JoinType::LeftOuter) {
        // Build payload IUs = all non-key build IUs
        for (IU* iu : buildSide->outputIUs) {
            bool isKey = false;
            for (IU* k : buildKeys) if (k == iu) { isKey = true; break; }
            if (!isKey) buildPayloadIUs.push_back(iu);
        }
        // Output IUs = probe side all + build key IUs + build payload IUs
        for (IU* iu : probeSide->outputIUs) outputIUs.push_back(iu);
        for (IU* iu : buildKeys)            outputIUs.push_back(iu);
        for (IU* iu : buildPayloadIUs)      outputIUs.push_back(iu);
    } else {
        // Semijoin: only store the correlated filter IU as payload (if any)
        if (semiFilterBuildIU) buildPayloadIUs.push_back(semiFilterBuildIU);
        // Output = probe side only (semijoin just filters, adds no build columns)
        for (IU* iu : probeSide->outputIUs) outputIUs.push_back(iu);
    }
}

void HashJoinTranslator::produce(OperatorTranslator* p) {
    parent = p;
    if (!probeOnly_) {
        buildSide->produce(this);
    }
    probeSide->produce(this);
}

void HashJoinTranslator::produceBuildKernel(OperatorTranslator* p) {
    parent = p;
    buildSide->produce(this);
}

void HashJoinTranslator::produceProbeKernel(OperatorTranslator* p) {
    parent = p;
    probeSide->produce(this);
}

void HashJoinTranslator::consume(ConsumerScope& scope,
                                  OperatorTranslator* child) {
    if (child == buildSide) {
        consumeBuildSide(scope);
    } else {
        consumeProbeSide(scope);
    }
}

// ── Join HT linked-list layout constants are in hash_join_translator.hpp ────────
// (HJ_CAPACITY, HJ_POOL_CTR_OFF, HJ_POOL_START)

void HashJoinTranslator::consumeBuildSide(ConsumerScope& scope) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    std::vector<SQLValue> keyVals;
    for (IU* k : buildKeys) keyVals.push_back(scope.get(k));
    std::vector<SQLValue> payloadVals;
    for (IU* p : buildPayloadIUs) payloadVals.push_back(scope.get(p));

    int nKeys    = (int)keyVals.size();
    int nPayload = (int)payloadVals.size();
    int rowFields = nKeys + nPayload + 1;  // +1 for "next" pointer

    IRValueRef htBase = prog.addGEP(IRProgram::paramRef(prog.currentFnIdx, 4),
                                    prog.addConstInt(htBaseOffset_, IRType::Int64));

    // Atomically claim a slot in the row pool
    IRValueRef ctrPtr   = prog.addGEP(htBase, prog.addConstInt(HJ_POOL_CTR_OFF, IRType::Int64));
    IRValueRef poolIdx  = prog.addAtomicAdd(ctrPtr, prog.addConstInt(1, IRType::Int64));

    // Compute row pointer in pool
    IRValueRef rowStride = prog.addConstInt(rowFields * 8, IRType::Int64);
    IRValueRef rowOff    = prog.addBinary(Opcode::Mul, IRType::Int64, poolIdx, rowStride);
    IRValueRef poolBase  = prog.addGEP(htBase, prog.addConstInt(HJ_POOL_START, IRType::Int64));
    IRValueRef rowPtr    = prog.addGEP(poolBase, rowOff);

    // Store keys
    for (int i = 0; i < nKeys; ++i) {
        IRValueRef p = prog.addGEP(rowPtr, prog.addConstInt(i * 8, IRType::Int64));
        prog.addStore(p, keyVals[i].valueRef);
    }
    // Store payload
    for (int i = 0; i < nPayload; ++i) {
        IRValueRef p = prog.addGEP(rowPtr, prog.addConstInt((nKeys + i) * 8, IRType::Int64));
        prog.addStore(p, payloadVals[i].valueRef);
    }

    // Prepend row to the bucket linked list via atomicExch
    UInt64 hash    = hashValues(cg, keyVals);
    IRValueRef slot = prog.addBinary(Opcode::And, IRType::Int64, hash.ref,
                                     prog.addConstInt(HJ_CAPACITY - 1, IRType::Int64));
    IRValueRef headOff  = prog.addBinary(Opcode::Mul, IRType::Int64, slot,
                                          prog.addConstInt(8, IRType::Int64));
    IRValueRef headPtr  = prog.addGEP(htBase, headOff);
    IRValueRef oldHead  = prog.addAtomicExch(headPtr, poolIdx);

    // Store old_head as "next" pointer in the new row
    IRValueRef nextPtr = prog.addGEP(rowPtr, prog.addConstInt((nKeys + nPayload) * 8, IRType::Int64));
    prog.addStore(nextPtr, oldHead);
}

void HashJoinTranslator::consumeProbeSide(ConsumerScope& scope) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    const bool isSemi     = (joinType == JoinType::LeftSemi);
    const bool isAntiSemi = (joinType == JoinType::LeftAntiSemi);

    std::vector<SQLValue> probeKeyVals;
    for (IU* k : probeKeys) probeKeyVals.push_back(scope.get(k));

    // semiFilterProbeVal: value from probe side for the correlated <> filter
    IRValueRef semiFilterProbeVal = NullRef;
    if ((isSemi || isAntiSemi) && semiFilterProbeIU)
        semiFilterProbeVal = scope.get(semiFilterProbeIU).valueRef;

    int nKeys    = (int)buildKeys.size();
    int nPayload = (int)buildPayloadIUs.size();
    int rowFields = nKeys + nPayload + 1;

    IRValueRef htBase = prog.addGEP(IRProgram::paramRef(prog.currentFnIdx, 4),
                                    prog.addConstInt(htBaseOffset_, IRType::Int64));

    // Load the head pointer for the probe key's bucket
    UInt64 hash      = hashValues(cg, probeKeyVals);
    IRValueRef slot  = prog.addBinary(Opcode::And, IRType::Int64, hash.ref,
                                      prog.addConstInt(HJ_CAPACITY - 1, IRType::Int64));
    IRValueRef headOff = prog.addBinary(Opcode::Mul, IRType::Int64, slot,
                                         prog.addConstInt(8, IRType::Int64));
    IRValueRef headPtr  = prog.addGEP(htBase, headOff);
    IRValueRef firstIdx = prog.addLoad(IRType::Int64, headPtr);

    IRValueRef rowStride = prog.addConstInt(rowFields * 8, IRType::Int64);
    IRValueRef poolBase  = prog.addGEP(htBase, prog.addConstInt(HJ_POOL_START, IRType::Int64));
    IRValueRef negOne    = prog.addConstInt(-1LL, IRType::Int64);

    // ── Linked-list traversal loop ──────────────────────────────────────────────
    // Block layout:
    //   entryBlk  → loopHdrBlk
    //   loopHdrBlk → loopBodyBlk | loopExitBlk
    //   loopBodyBlk → matchBlk | loopContBlk          (key equality check)
    //   matchBlk    → realMatchBlk | loopContBlk       (inequality filter)
    //   realMatchBlk → loopExitBlk (semi/anti) | loopContBlk (inner)
    //   loopContBlk → loopHdrBlk
    //   loopExitBlk : anti-semi emits here if no real match was found
    uint32_t entryBlk     = prog.currentBlkIdx;
    uint32_t loopHdrBlk   = prog.addBlock("hj_loop_hdr");
    uint32_t loopBodyBlk  = prog.addBlock("hj_loop_body");
    uint32_t matchBlk     = prog.addBlock("hj_match");
    uint32_t realMatchBlk = prog.addBlock("hj_real_match");
    uint32_t loopContBlk  = prog.addBlock("hj_loop_cont");
    uint32_t loopExitBlk  = prog.addBlock("hj_loop_exit");

    prog.addBranch(loopHdrBlk);
    prog.setInsertionPoint(prog.currentFnIdx, loopHdrBlk);

    // idx = phi(firstIdx [entryBlk], idxNext [loopContBlk — patched later])
    IRValueRef idxPhi = prog.addPhi(IRType::Int64,
                                    {{firstIdx, entryBlk}, {NullRef, 0}});
    IRValueRef isValid = prog.addBinary(Opcode::CmpNe, IRType::Bool, idxPhi, negOne);
    prog.addCondBranch(isValid, loopBodyBlk, loopExitBlk);

    // ── loopBodyBlk: compute row pointer, load build keys, key equality check ──
    prog.setInsertionPoint(prog.currentFnIdx, loopBodyBlk);

    IRValueRef rowOff = prog.addBinary(Opcode::Mul, IRType::Int64, idxPhi, rowStride);
    IRValueRef rowPtr = prog.addGEP(poolBase, rowOff);

    std::vector<IRValueRef> loadedBuildKeys;
    for (int i = 0; i < nKeys; ++i) {
        IRValueRef kPtr = prog.addGEP(rowPtr, prog.addConstInt(i * 8, IRType::Int64));
        loadedBuildKeys.push_back(prog.addLoad(IRType::Int64, kPtr));
    }

    IRValueRef matchPred = prog.addConstBool(true);
    for (int i = 0; i < nKeys; ++i) {
        IRValueRef eq = prog.addBinary(Opcode::CmpEq, IRType::Bool,
                                       loadedBuildKeys[i], probeKeyVals[i].valueRef);
        matchPred = prog.addBinary(Opcode::LAnd, IRType::Bool, matchPred, eq);
    }
    prog.addCondBranch(matchPred, matchBlk, loopContBlk);

    // ── matchBlk: apply the correlated <> inequality filter (for semi-joins) ───
    prog.setInsertionPoint(prog.currentFnIdx, matchBlk);
    if ((isSemi || isAntiSemi) && semiFilterBuildIU && semiFilterProbeVal != NullRef) {
        // Load the stored filter value (last payload slot)
        IRValueRef fPtr = prog.addGEP(rowPtr, prog.addConstInt(nKeys * 8, IRType::Int64));
        IRValueRef fVal = prog.addLoad(IRType::Int64, fPtr);
        // Condition: build.filter != probe.filter  →  genuine match
        IRValueRef genuine = prog.addBinary(Opcode::CmpNe, IRType::Bool, fVal, semiFilterProbeVal);
        prog.addCondBranch(genuine, realMatchBlk, loopContBlk);
    } else {
        prog.addBranch(realMatchBlk);
    }

    // ── realMatchBlk: handle a genuine key-match (with optional filter passed) ─
    prog.setInsertionPoint(prog.currentFnIdx, realMatchBlk);
    if (isSemi) {
        // Emit the probe row exactly once, then exit the loop
        ConsumerScope semiScope;
        semiScope.mergeFrom(scope);
        if (parent) parent->consume(semiScope, this);
        prog.addBranch(loopExitBlk);
    } else if (isAntiSemi) {
        // Mark that a match was found: exit the loop early
        prog.addBranch(loopExitBlk);
    } else {
        // Inner / LeftOuter: emit a joined row for every match
        ConsumerScope joinScope;
        joinScope.mergeFrom(scope);
        for (int i = 0; i < nKeys; ++i)
            joinScope.bind(buildKeys[i],
                           makeNonNullSQLValue(loadedBuildKeys[i], buildKeys[i]->type, cg));
        for (int i = 0; i < nPayload; ++i) {
            IRValueRef pPtr = prog.addGEP(rowPtr, prog.addConstInt((nKeys + i) * 8, IRType::Int64));
            IRValueRef pVal = prog.addLoad(IRType::Int64, pPtr);
            joinScope.bind(buildPayloadIUs[i],
                           makeNonNullSQLValue(pVal, buildPayloadIUs[i]->type, cg));
        }
        if (parent) parent->consume(joinScope, this);
        prog.addBranch(loopContBlk);
    }

    // ── loopContBlk: advance loop index ───────────────────────────────────────
    prog.setInsertionPoint(prog.currentFnIdx, loopContBlk);
    IRValueRef nextPtr = prog.addGEP(rowPtr,
                                     prog.addConstInt((nKeys + nPayload) * 8, IRType::Int64));
    IRValueRef idxNext = prog.addLoad(IRType::Int64, nextPtr);
    prog.patchPhiEntry(idxPhi, 1, idxNext, loopContBlk);
    prog.addBranch(loopHdrBlk);

    // ── loopExitBlk: anti-semi emits if no real match was found ───────────────
    prog.setInsertionPoint(prog.currentFnIdx, loopExitBlk);
    if (isAntiSemi) {
        // Predecessors:
        //   loopHdrBlk  (normal exit: idx==-1, no match found or all matches were false-positives)
        //   realMatchBlk (early exit: a real match WAS found → don't emit)
        //
        // We need to distinguish these two cases with a PHI node.
        IRValueRef matchWasFound = prog.addPhi(IRType::Bool,
            {{prog.addConstBool(false), loopHdrBlk},   // normal exit → no match
             {prog.addConstBool(true),  realMatchBlk}}); // early exit  → match found
        IRValueRef noMatch = prog.addUnary(Opcode::LNot, IRType::Bool, matchWasFound);
        uint32_t emitBlk = prog.addBlock("anti_semi_emit");
        uint32_t skipBlk = prog.addBlock("anti_semi_skip");
        prog.addCondBranch(noMatch, emitBlk, skipBlk);

        prog.setInsertionPoint(prog.currentFnIdx, emitBlk);
        if (parent) parent->consume(scope, this);
        prog.addBranch(skipBlk);

        prog.setInsertionPoint(prog.currentFnIdx, skipBlk);
        // Execution continues here after the entire semi-join
    }
    // For Inner/LeftSemi: execution continues here with the post-loop context
}
