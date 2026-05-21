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

void HashJoinTranslator::consumeBuildSide(ConsumerScope& scope) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    // Collect build key SQLValues
    std::vector<SQLValue> keyVals;
    for (IU* k : buildKeys) keyVals.push_back(scope.get(k));

    // Collect payload SQLValues
    std::vector<SQLValue> payloadVals;
    for (IU* p : buildPayloadIUs) payloadVals.push_back(scope.get(p));

    // -- GPU PTX Adaptation --
    // Compute hash
    UInt64 hash = hashValues(cg, keyVals);
    
    // Compute bucket index and write to simulated global memory Hash Table
    IRValueRef basePtr = prog.addConstInt(0x500000000ULL, IRType::Ptr);
    IRValueRef capacity = prog.addConstInt(1024, IRType::Int64);
    IRValueRef slotIndex = prog.addBinary(Opcode::Rem, IRType::Int64, hash.ref, capacity);
    
    IRValueRef stride = prog.addConstInt((keyVals.size() + payloadVals.size()) * 8, IRType::Int64);
    IRValueRef byteOffset = prog.addBinary(Opcode::Mul, IRType::Int64, slotIndex, stride);
    IRValueRef rowPtr = prog.addGEP(basePtr, byteOffset);

    int colIdx = 0;
    for (size_t i = 0; i < keyVals.size(); ++i) {
        IRValueRef accPtr = prog.addGEP(rowPtr, prog.addConstInt(colIdx * 8, IRType::Int64));
        prog.addStore(accPtr, keyVals[i].valueRef);
        colIdx++;
    }
    for (size_t i = 0; i < payloadVals.size(); ++i) {
        IRValueRef accPtr = prog.addGEP(rowPtr, prog.addConstInt(colIdx * 8, IRType::Int64));
        prog.addStore(accPtr, payloadVals[i].valueRef);
        colIdx++;
    }
}
void HashJoinTranslator::consumeProbeSide(ConsumerScope& scope) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    std::vector<SQLValue> probeKeyVals;
    for (IU* k : probeKeys) probeKeyVals.push_back(scope.get(k));

    // -- GPU PTX Adaptation --
    // Compute hash
    UInt64 hash = hashValues(cg, probeKeyVals);
    
    // Compute bucket index and probe simulated global memory Hash Table
    IRValueRef basePtr = prog.addConstInt(0x500000000ULL, IRType::Ptr);
    IRValueRef capacity = prog.addConstInt(1024, IRType::Int64);
    IRValueRef slotIndex = prog.addBinary(Opcode::Rem, IRType::Int64, hash.ref, capacity);
    
    IRValueRef stride = prog.addConstInt((buildKeys.size() + buildPayloadIUs.size()) * 8, IRType::Int64);
    IRValueRef byteOffset = prog.addBinary(Opcode::Mul, IRType::Int64, slotIndex, stride);
    IRValueRef rowPtr = prog.addGEP(basePtr, byteOffset);

    // Simulate match count = 1 for the POC
    IRValueRef zero = prog.addConstInt(0, IRType::Int64);
    IRValueRef one = prog.addConstInt(1, IRType::Int64);

    uint32_t headerBlk = prog.addBlock("hj_match_header");
    uint32_t bodyBlk   = prog.addBlock("hj_match_body");
    uint32_t exitBlk   = prog.addBlock("hj_match_exit");

    uint32_t entryBlk = prog.currentBlkIdx;
    prog.addBranch(headerBlk);
    prog.setInsertionPoint(prog.currentFnIdx, headerBlk);

    IRValueRef idxPhi = prog.addPhi(IRType::Int64, {{zero, entryBlk}, {NullRef, 0}});
    IRValueRef hasMore = prog.addBinary(Opcode::CmpLt, IRType::Bool, idxPhi, one);
    prog.addCondBranch(hasMore, bodyBlk, exitBlk);

    prog.setInsertionPoint(prog.currentFnIdx, bodyBlk);

    ConsumerScope joinScope;
    joinScope.mergeFrom(scope);

    int colIdx = 0;
    for (size_t i = 0; i < buildKeys.size(); ++i) {
        IRValueRef accPtr = prog.addGEP(rowPtr, prog.addConstInt(colIdx * 8, IRType::Int64));
        IRValueRef kVal = prog.addLoad(IRType::Int64, accPtr);
        joinScope.bind(buildKeys[i], makeNonNullSQLValue(kVal, buildKeys[i]->type, cg));
        colIdx++;
    }
    for (size_t i = 0; i < buildPayloadIUs.size(); ++i) {
        IRValueRef accPtr = prog.addGEP(rowPtr, prog.addConstInt(colIdx * 8, IRType::Int64));
        IRValueRef pVal = prog.addLoad(IRType::Int64, accPtr);
        joinScope.bind(buildPayloadIUs[i], makeNonNullSQLValue(pVal, buildPayloadIUs[i]->type, cg));
        colIdx++;
    }

    if (parent) parent->consume(joinScope, this);

    IRValueRef idxNext = prog.addBinary(Opcode::Add, IRType::Int64, idxPhi, one);
    uint32_t backEdgeBlk = prog.currentBlkIdx;
    prog.patchPhiEntry(idxPhi, 1, idxNext, backEdgeBlk);
    prog.addBranch(headerBlk);

    prog.setInsertionPoint(prog.currentFnIdx, exitBlk);
}
