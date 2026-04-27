#pragma once
// aggregate_translator.hpp - Aggregate operator (GROUP BY + SUM/COUNT/etc.)
//
// Follows the same two-phase pattern as HashJoinTranslator:
//   Phase 1 (build): child->produce(this) → consume() accumulates rows into RuntimeAggTable
//   Phase 2 (emit): loop over groups calling parent->consume()

#include "operator_base.hpp"
#include "../codegen/sql_value.hpp"
#include <vector>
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

private:
    OperatorTranslator* childOperator;
    OperatorTranslator* parentOp = nullptr;
    RuntimeAggTable*    aggTable;
    std::vector<GroupSpec> groupSpecs;
    std::vector<AggSpec>   aggSpecs;

    void consumeChild(ConsumerScope& scope);
    void emitOutput();

    std::vector<int64_t> keyBuf_;
    std::vector<int64_t> accBuf_;
};
