#include "../src/sql/sql_runner.hpp"
#include "../src/ir/umbra_ir.hpp"
#include "../src/backend/llvm_ptx_backend.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

struct TestFailure {
    std::string name;
    std::string message;
};

static InMemoryTable makeTable(
    const std::string& name,
    const std::vector<std::string>& colNames,
    const std::vector<std::vector<int64_t>>& cols) {
    InMemoryTable t;
    t.name = name;
    t.columnNames = colNames;
    t.columnTypes.assign(colNames.size(), SQLType::Integer);
    t.columns = cols;
    t.numRows = cols.empty() ? 0 : cols[0].size();
    return t;
}

static void expectRowCount(
    const std::string& testName,
    const QueryResult& r,
    size_t expected,
    std::vector<TestFailure>& failures) {
    if (r.rows.size() != expected) {
        failures.push_back({
            testName,
            "row-count mismatch: expected " + std::to_string(expected) +
                ", got " + std::to_string(r.rows.size())
        });
    }
}

static std::multiset<std::pair<int64_t, int64_t>> asPairSet(const QueryResult& r) {
    std::multiset<std::pair<int64_t, int64_t>> out;
    for (const auto& row : r.rows) {
        if (row.size() >= 2) out.insert({row[0], row[1]});
    }
    return out;
}

static void runSqlBehaviorTests(std::vector<TestFailure>& failures) {
    auto customers = std::make_unique<InMemoryTable>(makeTable(
        "customers",
        {"id", "name"},
        {
            {1, 2, 3},
            {100, 200, 300},
        }));

    auto orders = std::make_unique<InMemoryTable>(makeTable(
        "orders",
        {"id", "customer_id", "amount"},
        {
            {10, 11, 12, 13, 14},
            {1, 2, 1, 3, 2},
            {50, 150, 200, 75, 300},
        }));

    auto a = std::make_unique<InMemoryTable>(makeTable(
        "a",
        {"k", "v"},
        {
            {1, 1},
            {10, 11},
        }));

    auto b = std::make_unique<InMemoryTable>(makeTable(
        "b",
        {"k", "v"},
        {
            {1, 1, 2},
            {20, 21, 22},
        }));

    std::vector<const InMemoryTable*> tables = {
        customers.get(), orders.get(), a.get(), b.get()
    };

    {
        QueryResult r = runQuery(
            "SELECT o.id FROM orders o WHERE 0 = 1 OR o.id = 10",
            tables);
        expectRowCount("or-constant", r, 1, failures);
        if (r.rows.size() == 1 && r.rows[0][0] != 10) {
            failures.push_back({"or-constant", "expected row value 10"});
        }
    }

    {
        QueryResult r = runQuery(
            "SELECT o.id FROM orders o WHERE (o.id = 10) OR (o.id = 11)",
            tables);
        expectRowCount("or-comparison", r, 2, failures);
        std::set<int64_t> ids;
        for (const auto& row : r.rows) ids.insert(row[0]);
        if (ids != std::set<int64_t>{10, 11}) {
            failures.push_back({"or-comparison", "expected ids {10, 11}"});
        }
    }

    {
        QueryResult r = runQuery(
            "SELECT o.id FROM orders o WHERE o.id = 10 AND o.amount > 100",
            tables);
        expectRowCount("and-semantics", r, 0, failures);
    }

    {
        QueryResult r = runQuery(
            "SELECT c.id, o.id FROM customers c, orders o",
            tables);
        expectRowCount("cross-join", r, 15, failures);
    }

    {
        QueryResult r = runQuery(
            "SELECT a.v, b.v FROM a, b WHERE a.k = b.k",
            tables);
        expectRowCount("duplicate-hash-join", r, 4, failures);
        auto got = asPairSet(r);
        std::multiset<std::pair<int64_t, int64_t>> expected = {
            {10, 20}, {10, 21}, {11, 20}, {11, 21}
        };
        if (got != expected) {
            failures.push_back({"duplicate-hash-join", "expected 2x2 match combinations"});
        }
    }
}

static void runIrTests(std::vector<TestFailure>& failures) {
    {
        IRProgram p;
        p.beginFunction("const_fold", IRType::Void, {});

        IRValueRef c2 = p.addConstInt(2, IRType::Int64);
        IRValueRef c3 = p.addConstInt(3, IRType::Int64);
        IRValueRef add = p.addBinary(Opcode::Add, IRType::Int64, c2, c3);
        IRValueRef cmp = p.addBinary(Opcode::CmpLt, IRType::Bool, c2, c3);
        IRValueRef t   = p.addConstBool(true);
        IRValueRef f   = p.addConstBool(false);
        IRValueRef lor = p.addBinary(Opcode::LOr, IRType::Bool, t, f);
        p.addReturn();

        if (!p.isConstant(add) || p.constIntValue(add) != 5) {
            failures.push_back({"ir-const-fold-add", "expected folded constant 5"});
        }
        if (!p.isConstant(cmp) || p.constIntValue(cmp) != 1) {
            failures.push_back({"ir-const-fold-cmp", "expected folded boolean true"});
        }
        if (!p.isConstant(lor) || p.constIntValue(lor) != 1) {
            failures.push_back({"ir-const-fold-lor", "expected folded boolean true"});
        }
    }

    {
        IRProgram p;
        p.beginFunction("dce", IRType::Void, {});
        uint32_t reachable = p.addBlock("reachable");
        uint32_t dead = p.addBlock("dead");

        p.addBranch(reachable);

        p.setInsertionPoint(0, dead);
        p.addConstInt(42, IRType::Int64);
        p.addReturn();

        p.setInsertionPoint(0, reachable);
        p.addReturn();

        if (p.functions[0].blocks[dead].instructions.empty()) {
            failures.push_back({"ir-dce-unreachable-setup", "dead block setup failed"});
        }

        p.eliminateDeadCode();

        if (!p.functions[0].blocks[dead].instructions.empty()) {
            failures.push_back({"ir-dce-unreachable", "expected unreachable block instructions removed"});
        }
    }
}

static void runAggTests(std::vector<TestFailure>& failures) {
    // Table: items(id, cat, price) — 6 rows in 2 categories
    //   cat=1: prices 10, 20, 30  → sum=60,  count=3
    //   cat=2: prices 40, 50, 60  → sum=150, count=3
    InMemoryTable items;
    items.name = "items";
    items.columnNames = {"id", "cat", "price"};
    items.columnTypes.assign(3, SQLType::Integer);
    items.columns = {
        {1, 2, 3, 4, 5, 6},       // id
        {1, 1, 1, 2, 2, 2},       // cat
        {10, 20, 30, 40, 50, 60}, // price
    };
    items.numRows = 6;
    std::vector<const InMemoryTable*> tables = {&items};

    // BETWEEN filter: price BETWEEN 20 AND 50 → 4 rows
    {
        QueryResult r = runQuery(
            "SELECT t.price FROM items t WHERE t.price BETWEEN 20 AND 50",
            tables);
        expectRowCount("between-basic", r, 4, failures);
    }

    // IN filter: cat IN (1) → 3 rows
    {
        QueryResult r = runQuery(
            "SELECT t.id FROM items t WHERE t.cat IN (1)",
            tables);
        expectRowCount("in-list-single", r, 3, failures);
    }

    // NOT IN: cat NOT IN (2) → 3 rows
    {
        QueryResult r = runQuery(
            "SELECT t.id FROM items t WHERE t.cat NOT IN (2)",
            tables);
        expectRowCount("not-in-list", r, 3, failures);
    }

    // Global COUNT(*) = 6
    {
        QueryResult r = runQuery(
            "SELECT COUNT(*) FROM items t",
            tables);
        expectRowCount("global-count-star", r, 1, failures);
        if (!r.rows.empty() && r.rows[0][0] != 6)
            failures.push_back({"global-count-star",
                "expected 6, got " + std::to_string(r.rows[0][0])});
    }

    // Global SUM(price) = 210
    {
        QueryResult r = runQuery(
            "SELECT SUM(t.price) FROM items t",
            tables);
        expectRowCount("global-sum", r, 1, failures);
        if (!r.rows.empty() && r.rows[0][0] != 210)
            failures.push_back({"global-sum",
                "expected 210, got " + std::to_string(r.rows[0][0])});
    }

    // Global MIN(price) = 10, MAX(price) = 60
    {
        QueryResult r = runQuery(
            "SELECT MIN(t.price), MAX(t.price) FROM items t",
            tables);
        expectRowCount("global-min-max", r, 1, failures);
        if (!r.rows.empty()) {
            if (r.rows[0][0] != 10)
                failures.push_back({"global-min-max",
                    "MIN expected 10, got " + std::to_string(r.rows[0][0])});
            if (r.rows[0].size() < 2 || r.rows[0][1] != 60)
                failures.push_back({"global-min-max",
                    "MAX expected 60, got " + std::to_string(r.rows[0].size() > 1 ? r.rows[0][1] : -1)});
        }
    }

    // GROUP BY cat + SUM(price): cat1→60, cat2→150
    {
        QueryResult r = runQuery(
            "SELECT t.cat, SUM(t.price) FROM items t GROUP BY t.cat",
            tables);
        expectRowCount("group-by-sum", r, 2, failures);
        std::map<int64_t, int64_t> catSum;
        for (auto& row : r.rows)
            if (row.size() >= 2) catSum[row[0]] = row[1];
        if (catSum[1] != 60)
            failures.push_back({"group-by-sum", "cat=1 sum expected 60, got " + std::to_string(catSum[1])});
        if (catSum[2] != 150)
            failures.push_back({"group-by-sum", "cat=2 sum expected 150, got " + std::to_string(catSum[2])});
    }

    // GROUP BY cat + COUNT(*): each cat → 3
    {
        QueryResult r = runQuery(
            "SELECT t.cat, COUNT(*) FROM items t GROUP BY t.cat",
            tables);
        expectRowCount("group-by-count-star", r, 2, failures);
        for (auto& row : r.rows)
            if (row.size() >= 2 && row[1] != 3)
                failures.push_back({"group-by-count-star",
                    "cat=" + std::to_string(row[0]) + " count expected 3, got " + std::to_string(row[1])});
    }

    // HAVING SUM(price) > 100: only cat=2 (sum=150)
    {
        QueryResult r = runQuery(
            "SELECT t.cat, SUM(t.price) FROM items t GROUP BY t.cat HAVING SUM(t.price) > 100",
            tables);
        expectRowCount("having-sum", r, 1, failures);
        if (!r.rows.empty() && r.rows[0][0] != 2)
            failures.push_back({"having-sum", "expected cat=2, got " + std::to_string(r.rows[0][0])});
    }

    // ORDER BY price DESC: first row should be id=6, price=60
    {
        QueryResult r = runQuery(
            "SELECT t.id, t.price FROM items t ORDER BY t.price DESC",
            tables);
        expectRowCount("order-by-desc", r, 6, failures);
        if (!r.rows.empty() && r.rows[0][1] != 60)
            failures.push_back({"order-by-desc",
                "expected first price=60, got " + std::to_string(r.rows[0][1])});
    }

    // DISTINCT cat: 2 unique categories
    {
        QueryResult r = runQuery(
            "SELECT DISTINCT t.cat FROM items t",
            tables);
        expectRowCount("distinct-cat", r, 2, failures);
    }
}

static void runLlvmPtxSubsetTests(std::vector<TestFailure>& failures) {
    auto orders = std::make_unique<InMemoryTable>(makeTable(
        "orders",
        {"id", "customer_id", "amount"},
        {
            {10, 11, 12, 13, 14},
            {1, 2, 1, 3, 2},
            {50, 150, 200, 75, 300},
        }));
    std::vector<const InMemoryTable*> tables = {orders.get()};
    LlvmPtxBackend backend;

    auto expectAccepted = [&](const std::string& name, const std::string& sql) {
        LlvmPtxCompileResult r = backend.compileRestrictedSQL(sql, tables);
        if (!r.accepted) {
            std::string msg = "expected accepted query; reasons:";
            for (const auto& reason : r.reasons) msg += " [" + reason + "]";
            failures.push_back({name, msg});
            return;
        }
        if (r.llvmIR.find("define ptx_kernel void @umbra_query") == std::string::npos) {
            failures.push_back({name, "expected generated NVPTX-shaped LLVM IR"});
        }
        if (r.ptx.find(".visible .entry umbra_query") == std::string::npos) {
            failures.push_back({name, "expected generated PTX preview"});
        }
    };

    auto expectRejected = [&](const std::string& name, const std::string& sql) {
        LlvmPtxCompileResult r = backend.compileRestrictedSQL(sql, tables);
        if (r.accepted) {
            failures.push_back({name, "expected rejected query"});
        }
        if (r.reasons.empty()) {
            failures.push_back({name, "expected rejection reasons"});
        }
    };

    expectAccepted(
        "ptx-subset-project",
        "SELECT o.id, o.amount FROM orders o");
    expectAccepted(
        "ptx-subset-filter",
        "SELECT o.id, o.amount FROM orders o WHERE o.amount > 100");
    expectAccepted(
        "ptx-subset-arithmetic",
        "SELECT o.id, o.amount * 2 FROM orders o WHERE o.customer_id = 2 AND o.amount > 100");

    expectRejected(
        "ptx-reject-join",
        "SELECT o.id FROM orders o, orders x WHERE o.id = x.id");
    expectRejected(
        "ptx-reject-group-by",
        "SELECT o.customer_id, SUM(o.amount) FROM orders o GROUP BY o.customer_id");
    expectRejected(
        "ptx-reject-order-by",
        "SELECT o.id FROM orders o ORDER BY o.amount");
}

int main() {
    std::vector<TestFailure> failures;

    runSqlBehaviorTests(failures);
    runIrTests(failures);
    runAggTests(failures);
    runLlvmPtxSubsetTests(failures);

    if (failures.empty()) {
        std::cout << "[PASS] All tests passed\n";
        return 0;
    }

    std::cout << "[FAIL] " << failures.size() << " test(s) failed:\n";
    for (const auto& f : failures) {
        std::cout << "  - " << f.name << ": " << f.message << "\n";
    }
    return 1;
}
