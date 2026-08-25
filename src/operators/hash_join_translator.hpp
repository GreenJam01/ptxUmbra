#pragma once
// hash_join_translator.hpp - Hash join operator translator
//
// Implements the paper's HJTranslator example:
//   Build phase: iterate build side, hash keys, insert into hash table
//   Probe phase: iterate probe side, hash probe keys, look up in hash table,
//                for each matching entry: emit join result to parent
//
// The "hash table" is a runtime C++ data structure (proxied in).
// This demonstrates the paper's "proxy system" concept: precompiled code
// called from generated code to reduce code generation time.

#include "operator_base.hpp"
#include <unordered_map>

// ── GPU join HT layout constants (shared between hash_join_translator and sql_runner) ──
// param[4] join region: [0..HJ_CAPACITY*8) = head array; [HJ_POOL_CTR_OFF] = counter;
// [HJ_POOL_START..] = row pool (key0..keyK, pay0..payP, next each × 8 bytes).
//
// HJ_CAPACITY = 1<<20 (1M buckets): at SF0.1 lineitem (600K rows) the average chain
// length becomes ~0.6, eliminating the 5000-element chains from the old 1024-bucket layout.
// Head array = 8 MB; pool starts at 8 MB; 120 MB remain for records (≫ SF0.1 needs).
static constexpr int64_t HJ_CAPACITY     = 1 << 20;              // 1 048 576 buckets
static constexpr int64_t HJ_POOL_CTR_OFF = HJ_CAPACITY * 8;      // 8 MB
static constexpr int64_t HJ_POOL_START   = HJ_CAPACITY * 8 + 8;  // 8 MB + 8 bytes

// Each join gets its own 128 MB region inside param[4].  Up to 8 joins fit before
// the agg HT region at AGG_HT_BASE_OFFSET (1 GB in aggregate_translator.hpp).
// Pool capacity: (128 MB - 8 MB head array) / avg_row_bytes ≈ 3M rows for 5-field rows.
static constexpr int64_t PER_JOIN_HT_BYTES = 128LL * 1024 * 1024;

// Runtime hash table entry (precompiled, called via proxy)
struct HTEntry {
    static constexpr int MAX_KEY     = 8;
    static constexpr int MAX_PAYLOAD = 16;
    int64_t keyData[MAX_KEY]         = {};
    int64_t payloadData[MAX_PAYLOAD] = {};
};

// Runtime hash table (the "proxy object" in the paper)
// Generated code calls into this precompiled structure
struct RuntimeHashTable {
    // 1M buckets — collision chains avoid quadratic probing degradation on SF1
    static constexpr size_t NUM_BUCKETS = (1u << 20);
    // Flat entry pool + index chains — avoids per-entry heap allocation
    std::vector<HTEntry>  entries;
    std::vector<int32_t>  heads;   // per-bucket head index into entries (-1 = empty)
    std::vector<int32_t>  nexts;   // parallel to entries: next in chain (-1 = end)
    std::vector<HTEntry*> matchBuffer;
    int numKeyFields    = 0;
    int numPayloadFields = 0;

    RuntimeHashTable() : heads(NUM_BUCKETS, -1) {
        entries.reserve(1 << 16);
        nexts.reserve(1 << 16);
    }

    // Called from generated code (via Call IR instruction)
    static void insert(RuntimeHashTable* ht, uint64_t hash,
                       const int64_t* keys, const int64_t* payload,
                       int numKeys, int numPayload);

    // Returns all matching entries for a probe key (buffer owned by ht).
    static RuntimeHashTable* lookupAll(RuntimeHashTable* ht, uint64_t hash,
                                       const int64_t* probeKeys, int numKeys);

    static int64_t matchCount(RuntimeHashTable* ht);
    static HTEntry* matchAt(RuntimeHashTable* ht, int64_t idx);

    // Returns 1 if any entry in matchBuffer has payloadData[slot] != outerVal; 0 otherwise.
    static int64_t semiExistsNe(RuntimeHashTable* ht, int64_t slot, int64_t outerVal);
};

// Join type for hash join: inner join or semijoin variants.
enum class JoinType { Inner, LeftSemi, LeftAntiSemi, LeftOuter };

class HashJoinTranslator : public OperatorTranslator {
    OperatorTranslator* buildSide;
    OperatorTranslator* probeSide;
    OperatorTranslator* parent = nullptr;

    IUSet buildKeys;   // IUs used as join keys from build side
    IUSet probeKeys;   // IUs used as join keys from probe side

    // Runtime hash table (lives in CompilationContext memory for the query)
    RuntimeHashTable* hashTable;

    JoinType joinType = JoinType::Inner;
    IU* semiFilterBuildIU = nullptr;  // inner IU for correlated <> filter
    IU* semiFilterProbeIU = nullptr;  // outer IU for correlated <> filter

    // IUs produced by the join (both sides)
    IUSet buildPayloadIUs;  // non-key IUs from build side

public:
    HashJoinTranslator(CompilationContext& ctx,
                       OperatorTranslator* buildSide,
                       OperatorTranslator* probeSide,
                       IUSet buildKeys,
                       IUSet probeKeys,
                       JoinType joinType = JoinType::Inner,
                       IU* semiFilterBuildIU = nullptr,
                       IU* semiFilterProbeIU = nullptr);

    ~HashJoinTranslator() { delete hashTable; }

    void produce(OperatorTranslator* parent) override;
    void consume(ConsumerScope& scope, OperatorTranslator* child) override;

    // Kernel-split entry points used by the SQL runner for hash joins.
    void produceBuildKernel(OperatorTranslator* parent);
    void produceProbeKernel(OperatorTranslator* parent);

    // When true, produce() skips the build phase (used when a parent agg-wrapper
    // is generating a probe-only kernel after the build kernel already ran).
    void setProbeOnly(bool v) { probeOnly_ = v; }

    // Offset (in bytes) from param[4] base to this join's HT region.
    // Assigned by sql_runner before code generation to give each join a unique slice.
    void setHtBaseOffset(int64_t off) { htBaseOffset_ = off; }
    int64_t getHtBaseOffset() const   { return htBaseOffset_; }

    // Introspection for EXPLAIN / operator tree printing
    OperatorTranslator* buildSideOp() const { return buildSide; }
    OperatorTranslator* probeSideOp() const { return probeSide; }
    size_t numBuildKeys() const { return buildKeys.size(); }

private:
    void consumeBuildSide(ConsumerScope& scope);
    void consumeProbeSide(ConsumerScope& scope);

    bool    probeOnly_     = false;
    int64_t htBaseOffset_  = 0;

    std::vector<int64_t> buildKeyBuf_;
    std::vector<int64_t> buildPayBuf_;
    std::vector<int64_t> probeBuf_;
};
