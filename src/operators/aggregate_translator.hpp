#pragma once
// aggregate_translator.hpp - Aggregate operator (GROUP BY + SUM/COUNT/etc.)
//
// Follows the same two-phase pattern as HashJoinTranslator:
//   Phase 1 (build): child->produce(this) → consume() accumulates rows into RuntimeAggTable
//   Phase 2 (emit): loop over groups calling parent->consume()

#include "operator_base.hpp"
#include "../codegen/sql_value.hpp"
#include <vector>

// ── Shared GPU HT buffer layout (param[4] in every kernel) ──────────────────────
// [0 .. AGG_HT_BASE_OFFSET)               join HT region (up to 8 joins × 128 MB)
// [AGG_HT_BASE_OFFSET .. DIST_HT_BASE)    agg HT region  (AGG_HT_CAPACITY slots)
// [DIST_HT_BASE .. DIST_HT_BASE+DIST_SIZE] distinct HT   (DIST_HT_CAPACITY slots)
static constexpr int64_t AGG_HT_CAPACITY    = 1 << 21;                // 2 097 152 slots
static constexpr int64_t AGG_HT_BASE_OFFSET = 1024LL * 1024 * 1024;  // 1 GB (8 × 128 MB)
// Agg HT: 2M slots × up to ~20 fields × 8 bytes ≈ 320 MB; reserve 512 MB headroom.
// DIST_HT sits immediately after the 512 MB agg region.
// Each DIST_HT slot stores a non-zero composite key (slotIdx*PRIME XOR distinctValue).
// 0 = empty. CAS(slot, 0, key) inserts; success → increment distinct count.
static constexpr int64_t DIST_HT_CAPACITY   = 1 << 23;                // 8 388 608 slots = 64 MB
static constexpr int64_t DIST_HT_BASE_OFFSET = AGG_HT_BASE_OFFSET + 512LL * 1024 * 1024; // 1.5 GB
static constexpr int64_t GPU_HT_TOTAL_BYTES  = DIST_HT_BASE_OFFSET + DIST_HT_CAPACITY * 8LL; // ~1.56 GB
#include <unordered_map>
#include <unordered_set>
#include <functional>

// ─── Aggregate kinds ──────────────────────────────────────────────────────────
enum class AggKind { Sum, CountStar, Count, CountDistinct, Min, Max, Avg };

// ─── RuntimeAggTable ─────────────────────────────────────────────────────────
// Runtime aggregate hash table — called from JIT via Call IR instructions.
struct RuntimeAggTable {
    struct Entry {
        std::vector<int64_t> keys;
        std::vector<int64_t> accs;
    };

    std::unordered_map<uint64_t, std::vector<size_t>> index;
    std::vector<Entry> entries;

    // Per-slot distinct value sets: accSlot → entryIdx → set of seen values.
    // Used only for CountDistinct accumulators.
    std::unordered_map<int, std::unordered_map<size_t, std::unordered_set<int64_t>>> distSets;

    int numKeys  = 0;
    int numAccs  = 0;  // total physical accumulator slots

    struct AccSpec {
        AggKind kind;
        bool    isFloat;
        int     accSlot;  // physical slot in Entry::accs[]
    };
    std::vector<AccSpec> accSpecs;  // one per logical aggregate

    void initAcc(Entry& e, int specIdx) const;
    // entryIdx is the index into `entries` — needed for CountDistinct's distSets.
    void updateAcc(Entry& e, size_t entryIdx, int specIdx, int64_t v);
    int64_t finalizeAcc(const Entry& e, size_t entryIdx, int specIdx) const;

    // Proxy functions called from JIT code (fixed arity trampolines)
    static void upsert(RuntimeAggTable* tbl, uint64_t hash,
                       const int64_t* keys, const int64_t* aggArgs);

    static int64_t numGroups(RuntimeAggTable* tbl);
    static int64_t getKey(RuntimeAggTable* tbl, int64_t idx, int64_t keySlot);
    // aggSpecIdx: logical aggregate index (into accSpecs)
    static int64_t getAgg(RuntimeAggTable* tbl, int64_t idx, int64_t aggSpecIdx);

    // Pre-seed one empty group (for global aggregates with no GROUP BY key)
    void seedEmptyGroup();
};

// ─── AggSpec: describes one aggregate output ─────────────────────────────────
struct AggSpec {
    AggKind  kind;
    IU*      outputIU;
    bool     isFloat  = false;
    int      accSlot  = 0;   // physical slot in Entry::accs (AVG uses slot and slot+1)
    std::function<SQLValue(ConsumerScope&)> argEval;  // nullptr for CountStar
};

// ─── GroupSpec: describes one GROUP BY key output ────────────────────────────
struct GroupSpec {
    IU*      outputIU;
    int      keySlot;
    std::function<SQLValue(ConsumerScope&)> keyEval;
};

// ─── AggregateTranslator ─────────────────────────────────────────────────────
class AggregateTranslator : public OperatorTranslator {
public:
    AggregateTranslator(CompilationContext& ctx,
                        OperatorTranslator* child,
                        std::vector<GroupSpec> groupSpecs,
                        std::vector<AggSpec>   aggSpecs);

    ~AggregateTranslator() override;

    void produce(OperatorTranslator* parent) override;
    void consume(ConsumerScope& scope, OperatorTranslator* child) override;

    OperatorTranslator* childOp() const { return childOperator; }
    size_t numAggSpecs()   const { return aggSpecs.size(); }
    size_t numGroupSpecs() const { return groupSpecs.size(); }

    RuntimeAggTable* getAggTable()    const { return aggTable; }
    int getNumGroupKeys()             const { return (int)groupSpecs.size(); }
    int getHtCapacity()               const { return (int)AGG_HT_CAPACITY; }
    int getHtStrideFields()           const {
        int K = (int)groupSpecs.size();
        int A = aggTable->numAccs;
        // K=0 (global): [acc_0..acc_{A-1}][count]          = A+1 fields
        // K>0 (GROUP BY): [tag][key_0..key_{K-1}][acc_0..acc_{A-1}][count] = K+A+2 fields
        return (K > 0) ? (K + A + 2) : (A + 1);
    }

    // ── Two-kernel support ────────────────────────────────────────────────────
    // When outputScanMode_ is true, produce() emits the "output scan" kernel:
    // each GPU thread reads one agg-HT slot, applies any parent filter (HAVING),
    // and writes matching rows to out_cols via the PrintTranslator chain.
    void setOutputScanMode(bool v) { outputScanMode_ = v; }

    // Emit the "scan the agg HT and emit rows" IR into the current kernel.
    // parent is the operator above us (SelectTranslator for HAVING, or
    // PrintTranslator directly when there is no HAVING).
    void emitOutputKernel(OperatorTranslator* parent);

private:
    OperatorTranslator* childOperator;
    OperatorTranslator* parentOp = nullptr;
    RuntimeAggTable*    aggTable;
    std::vector<GroupSpec> groupSpecs;
    std::vector<AggSpec>   aggSpecs;

    void consumeChild(ConsumerScope& scope);
    void emitOutput();

    bool outputScanMode_ = false;

    std::vector<int64_t> keyBuf_;
    std::vector<int64_t> accBuf_;
};
