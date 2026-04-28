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
    // Phase 1: build — ask build side to produce; we'll intercept in consume()
    buildSide->produce(this);
    // Phase 2: probe — ask probe side to produce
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

void HashJoinTranslator::consumeBuildSide(ConsumerScope& scope) {
    // Paper: "the hash-join operator translator must take each incoming tuple
    //         from the build side and insert it into a hash-table."
    //
    // We emit IR that:
    // 1. Hashes the build keys
    // 2. Packs all key+payload values into a temporary array
    // 3. Calls RuntimeHashTable::insert (proxy call)

    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    // Collect build key SQLValues
    std::vector<SQLValue> keyVals;
    for (IU* k : buildKeys) keyVals.push_back(scope.get(k));

    // Collect payload SQLValues (non-key build IUs)
    std::vector<SQLValue> payloadVals;
    for (IU* p : buildPayloadIUs) payloadVals.push_back(scope.get(p));

    // 1. Hash the keys (paper's hash function)
    UInt64 hash = hashValues(cg, keyVals);

    // 2. Emit call to RuntimeHashTable::insert
    IRValueRef htPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(hashTable), IRType::Ptr);

    int nKeys    = (int)keyVals.size();
    int nPayload = (int)payloadVals.size();

    hashTable->numKeyFields     = nKeys;
    hashTable->numPayloadFields = nPayload;

    // Initialize buffers (at translation time, size is now known)
    buildKeyBuf_.resize(nKeys == 0 ? 1 : nKeys, 0);
    buildPayBuf_.resize(nPayload == 0 ? 1 : nPayload, 0);

    // Store keys into buildKeyBuf_
    for (int i = 0; i < nKeys; ++i) {
        IRValueRef addr = prog.addConstInt(
            reinterpret_cast<int64_t>(&buildKeyBuf_[i]), IRType::Ptr);
        prog.addStore(addr, keyVals[i].valueRef);
    }
    // Store payload into buildPayBuf_
    for (int i = 0; i < nPayload; ++i) {
        IRValueRef addr = prog.addConstInt(
            reinterpret_cast<int64_t>(&buildPayBuf_[i]), IRType::Ptr);
        prog.addStore(addr, payloadVals[i].valueRef);
    }

    IRValueRef keyBufPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(buildKeyBuf_.data()), IRType::Ptr);
    IRValueRef payBufPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(buildPayBuf_.data()), IRType::Ptr);
    IRValueRef nKeysRef  = prog.addConstInt(nKeys, IRType::Int64);
    IRValueRef nPayRef   = prog.addConstInt(nPayload, IRType::Int64);

    using InsertFn = void(*)(RuntimeHashTable*, uint64_t,
                              const int64_t*, const int64_t*, int64_t, int64_t);
    static InsertFn insertFn = [](RuntimeHashTable* ht, uint64_t hash,
                                   const int64_t* keys, const int64_t* payload,
                                   int64_t nk, int64_t np) {
        RuntimeHashTable::insert(ht, hash, keys, payload,
                                  static_cast<int>(nk), static_cast<int>(np));
    };

    prog.addCall(IRType::Void,
                  reinterpret_cast<uint64_t>(insertFn),
                  {htPtr, hash.ref, keyBufPtr, payBufPtr, nKeysRef, nPayRef});
}

void HashJoinTranslator::consumeProbeSide(ConsumerScope& scope) {
    // Paper (Section 2.3, Layer 2 DataStructures):
    //   "probe the hash table: look up hash, iterate over chain,
    //    for matching keys: callback with result tuple"

    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    // Collect probe key SQLValues
    std::vector<SQLValue> probeKeyVals;
    for (IU* k : probeKeys) probeKeyVals.push_back(scope.get(k));

    // 1. Hash the probe keys
    UInt64 hash = hashValues(cg, probeKeyVals);

    // 2. Emit call to RuntimeHashTable::lookupAll
    IRValueRef htPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(hashTable), IRType::Ptr);

    int nKeys = (int)probeKeyVals.size();
    hashTable->numKeyFields = nKeys;

    probeBuf_.resize(nKeys == 0 ? 1 : nKeys, 0);

    // Store probe keys into probeBuf_
    for (int i = 0; i < nKeys; ++i) {
        IRValueRef addr = prog.addConstInt(
            reinterpret_cast<int64_t>(&probeBuf_[i]), IRType::Ptr);
        prog.addStore(addr, probeKeyVals[i].valueRef);
    }

    IRValueRef probeBufPtr = prog.addConstInt(
        reinterpret_cast<int64_t>(probeBuf_.data()), IRType::Ptr);
    IRValueRef nKeysRef = prog.addConstInt(nKeys, IRType::Int64);

    using LookupAllFn = RuntimeHashTable*(*)(RuntimeHashTable*, uint64_t,
                                              const int64_t*, int64_t);
    static LookupAllFn lookupAllFn = [](RuntimeHashTable* ht, uint64_t hash,
                                         const int64_t* keys, int64_t nk) -> RuntimeHashTable* {
        return RuntimeHashTable::lookupAll(ht, hash, keys, static_cast<int>(nk));
    };

    IRValueRef matchesPtr = prog.addCall(IRType::Ptr,
                                          reinterpret_cast<uint64_t>(lookupAllFn),
                                          {htPtr, hash.ref, probeBufPtr, nKeysRef});

    using MatchCountFn = int64_t(*)(RuntimeHashTable*);
    static MatchCountFn matchCountFn = [](RuntimeHashTable* ht) -> int64_t {
        return RuntimeHashTable::matchCount(ht);
    };
    IRValueRef totalMatches = prog.addCall(
        IRType::Int64,
        reinterpret_cast<uint64_t>(matchCountFn),
        {matchesPtr});

    // ── Semijoin: check existence condition, then conditionally call parent ──
    if (joinType == JoinType::LeftSemi || joinType == JoinType::LeftAntiSemi) {
        IRValueRef zero = prog.addConstInt(0, IRType::Int64);

        IRValueRef cond;
        if (semiFilterBuildIU) {
            // Correlated <> filter: call semiExistsNe
            IRValueRef outerVal = scope.get(semiFilterProbeIU).valueRef;

            using SemiExistsNeFn = int64_t(*)(RuntimeHashTable*, int64_t, int64_t);
            static SemiExistsNeFn semiExistsNeFn = [](RuntimeHashTable* ht,
                                                       int64_t slot,
                                                       int64_t val) -> int64_t {
                return RuntimeHashTable::semiExistsNe(ht, slot, val);
            };

            IRValueRef slotConst = prog.addConstInt(0, IRType::Int64);
            IRValueRef existsResult = prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(semiExistsNeFn),
                {matchesPtr, slotConst, outerVal});

            // LeftSemi: pass if some match satisfies filter; LeftAntiSemi: pass if none does
            cond = prog.addBinary(
                joinType == JoinType::LeftSemi ? Opcode::CmpNe : Opcode::CmpEq,
                IRType::Bool, existsResult, zero);
        } else {
            // Simple semijoin: check matchCount > 0 (semi) or == 0 (anti)
            cond = prog.addBinary(
                joinType == JoinType::LeftSemi ? Opcode::CmpGt : Opcode::CmpEq,
                IRType::Bool, totalMatches, zero);
        }

        uint32_t thenBlk = prog.addBlock("sj_then");
        uint32_t exitBlk = prog.addBlock("sj_exit");
        prog.addCondBranch(cond, thenBlk, exitBlk);

        prog.setInsertionPoint(prog.currentFnIdx, thenBlk);
        ConsumerScope semiScope;
        semiScope.mergeFrom(scope);
        if (parent) parent->consume(semiScope, this);
        prog.addBranch(exitBlk);

        prog.setInsertionPoint(prog.currentFnIdx, exitBlk);
        return;
    }

    // ── Left outer join: unconditional entry into match loop, post-loop null-extend ──
    //
    // Using an UNCONDITIONAL branch from the probe block into the loop header
    // (same as inner join) avoids an AsmJIT RA bug where a conditional-branch
    // dual-successor prevents matchesPtr/totalMatches from being kept live on
    // the taken edge when the loop body contains function calls (e.g. aggregate
    // upsert).  A post-loop "check" block decides null-extension instead.
    if (joinType == JoinType::LeftOuter) {
        IRValueRef zero = prog.addConstInt(0, IRType::Int64);
        IRValueRef one  = prog.addConstInt(1, IRType::Int64);

        // Allocate in natural forward-layout order for cleaner RA.
        uint32_t loHeaderBlk = prog.addBlock("loj_inner_header");
        uint32_t loBodyBlk   = prog.addBlock("loj_inner_body");
        uint32_t loCheckBlk  = prog.addBlock("loj_check");
        uint32_t nullExtBlk  = prog.addBlock("loj_null_ext");
        uint32_t loExitBlk   = prog.addBlock("loj_exit");

        // Capture probe block BEFORE the branch terminates it.
        uint32_t entryBlk = prog.currentBlkIdx;
        // Unconditional entry — mirrors the inner-join pattern exactly.
        prog.addBranch(loHeaderBlk);

        // ── Inner match loop ──────────────────────────────────────────────
        using MatchAtFn = HTEntry*(*)(RuntimeHashTable*, int64_t);
        static MatchAtFn matchAtFn2 = [](RuntimeHashTable* ht, int64_t idx) -> HTEntry* {
            return RuntimeHashTable::matchAt(ht, idx);
        };

        prog.setInsertionPoint(prog.currentFnIdx, loHeaderBlk);
        IRValueRef idxPhi2  = prog.addPhi(IRType::Int64, {{zero, entryBlk}, {NullRef, 0}});
        IRValueRef hasMore2 = prog.addBinary(Opcode::CmpLt, IRType::Bool, idxPhi2, totalMatches);
        prog.addCondBranch(hasMore2, loBodyBlk, loCheckBlk);

        prog.setInsertionPoint(prog.currentFnIdx, loBodyBlk);
        IRValueRef entryPtr2 = prog.addCall(
            IRType::Ptr,
            reinterpret_cast<uint64_t>(matchAtFn2),
            {matchesPtr, idxPhi2});

        using GetPayloadFn2 = int64_t(*)(HTEntry*, int32_t);
        static GetPayloadFn2 getPayloadFn2 = [](HTEntry* e, int32_t i) -> int64_t {
            return e->payloadData[i];
        };
        using GetKeyFn2 = int64_t(*)(HTEntry*, int32_t);
        static GetKeyFn2 getKeyFn2 = [](HTEntry* e, int32_t i) -> int64_t {
            return e->keyData[i];
        };

        ConsumerScope innerScope;
        innerScope.mergeFrom(scope);
        for (size_t i = 0; i < buildKeys.size(); ++i) {
            IRValueRef idxC = prog.addConstInt((int64_t)i, IRType::Int32);
            IRValueRef kv = prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(getKeyFn2), {entryPtr2, idxC});
            innerScope.bind(buildKeys[i], makeNonNullSQLValue(kv, buildKeys[i]->type, cg));
        }
        for (size_t i = 0; i < buildPayloadIUs.size(); ++i) {
            IRValueRef idxC = prog.addConstInt((int64_t)i, IRType::Int32);
            IRValueRef pv = prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(getPayloadFn2), {entryPtr2, idxC});
            innerScope.bind(buildPayloadIUs[i],
                makeNonNullSQLValue(pv, buildPayloadIUs[i]->type, cg));
        }
        if (parent) parent->consume(innerScope, this);

        IRValueRef idxNext2 = prog.addBinary(Opcode::Add, IRType::Int64, idxPhi2, one);
        uint32_t backEdge = prog.currentBlkIdx;
        prog.patchPhiEntry(idxPhi2, 1, idxNext2, backEdge);
        prog.addBranch(loHeaderBlk);

        // ── Post-loop: null-extend if probe row had no matches ───────────
        // At loop exit idxPhi2 == totalMatches; idxPhi2 == 0 iff no matches.
        prog.setInsertionPoint(prog.currentFnIdx, loCheckBlk);
        IRValueRef zero2     = prog.addConstInt(0, IRType::Int64);
        IRValueRef isNoMatch = prog.addBinary(Opcode::CmpEq, IRType::Bool, idxPhi2, zero2);
        prog.addCondBranch(isNoMatch, nullExtBlk, loExitBlk);

        // ── Null-extension ────────────────────────────────────────────────
        prog.setInsertionPoint(prog.currentFnIdx, nullExtBlk);
        IRValueRef nullVal = prog.addConstInt(
            std::numeric_limits<int64_t>::min(), IRType::Int64);
        ConsumerScope nullScope;
        nullScope.mergeFrom(scope);
        for (IU* iu : buildKeys) {
            nullScope.bind(iu, makeNonNullSQLValue(nullVal, iu->type, cg));
        }
        for (IU* iu : buildPayloadIUs) {
            nullScope.bind(iu, makeNonNullSQLValue(nullVal, iu->type, cg));
        }
        if (parent) parent->consume(nullScope, this);
        prog.addBranch(loExitBlk);

        prog.setInsertionPoint(prog.currentFnIdx, loExitBlk);
        return;
    }

    // ── Inner join: iterate all matches and emit one joined tuple per match ──
    using MatchAtFn = HTEntry*(*)(RuntimeHashTable*, int64_t);
    static MatchAtFn matchAtFn = [](RuntimeHashTable* ht, int64_t idx) -> HTEntry* {
        return RuntimeHashTable::matchAt(ht, idx);
    };

    // 3. Iterate all matches and emit one joined tuple per match.
    IRValueRef zero = prog.addConstInt(0, IRType::Int64);
    IRValueRef one  = prog.addConstInt(1, IRType::Int64);

    uint32_t headerBlk = prog.addBlock("hj_match_header");
    uint32_t bodyBlk   = prog.addBlock("hj_match_body");
    uint32_t exitBlk   = prog.addBlock("hj_match_exit");

    uint32_t entryBlk = prog.currentBlkIdx;
    prog.addBranch(headerBlk);
    prog.setInsertionPoint(prog.currentFnIdx, headerBlk);

    IRValueRef idxPhi = prog.addPhi(IRType::Int64, {{zero, entryBlk}, {NullRef, 0}});
    IRValueRef hasMore = prog.addBinary(Opcode::CmpLt, IRType::Bool, idxPhi, totalMatches);
    prog.addCondBranch(hasMore, bodyBlk, exitBlk);

    prog.setInsertionPoint(prog.currentFnIdx, bodyBlk);

    IRValueRef entryPtr = prog.addCall(
        IRType::Ptr,
        reinterpret_cast<uint64_t>(matchAtFn),
        {matchesPtr, idxPhi});

    // payload is at entry->payloadData.data()[i]
    using GetPayloadFn = int64_t(*)(HTEntry*, int32_t);
    static GetPayloadFn getPayloadFn = [](HTEntry* e, int32_t i) -> int64_t {
        return e->payloadData[i];
    };

    ConsumerScope joinScope;
    joinScope.mergeFrom(scope);  // include probe side values

    // Bind build key IUs by loading from HTEntry::keyData
    using GetKeyFn = int64_t(*)(HTEntry*, int32_t);
    static GetKeyFn getKeyFn = [](HTEntry* e, int32_t i) -> int64_t {
        return e->keyData[i];
    };
    for (size_t i = 0; i < buildKeys.size(); ++i) {
        IRValueRef idxConst = prog.addConstInt((int64_t)i, IRType::Int32);
        IRValueRef keyVal = prog.addCall(
            IRType::Int64,
            reinterpret_cast<uint64_t>(getKeyFn),
            {entryPtr, idxConst});
        joinScope.bind(buildKeys[i],
                       makeNonNullSQLValue(keyVal, buildKeys[i]->type, cg));
    }

    // Bind build payload IUs from HTEntry::payloadData
    for (size_t i = 0; i < buildPayloadIUs.size(); ++i) {
        IRValueRef idxConst = prog.addConstInt((int64_t)i, IRType::Int32);
        IRValueRef payloadVal = prog.addCall(
            IRType::Int64,
            reinterpret_cast<uint64_t>(getPayloadFn),
            {entryPtr, idxConst});
        joinScope.bind(buildPayloadIUs[i],
                       makeNonNullSQLValue(payloadVal,
                                           buildPayloadIUs[i]->type,
                                           cg));
    }

    if (parent) parent->consume(joinScope, this);

    IRValueRef idxNext = prog.addBinary(Opcode::Add, IRType::Int64, idxPhi, one);
    uint32_t backEdgeBlk = prog.currentBlkIdx;
    prog.patchPhiEntry(idxPhi, 1, idxNext, backEdgeBlk);
    prog.addBranch(headerBlk);

    prog.setInsertionPoint(prog.currentFnIdx, exitBlk);
}
