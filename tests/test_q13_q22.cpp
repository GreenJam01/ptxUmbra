// test_q13_q22.cpp — standalone test for Q13 (LEFT OUTER JOIN) and Q22 (SUBSTRING + CTE Q15)

#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <memory>
#include <future>
#include <cstring>
#include <chrono>
#include "../src/io/csv_loader.hpp"
#include "../src/sql/sql_runner.hpp"
#include "../src/operators/scan_translator.hpp"

static StringDict g_strings;
static void mergeDict(const StringDict& d) {
    for (auto& [s, h] : d.strToId) { g_strings.strToId[s] = h; g_strings.idToStr[h] = s; }
}

static std::string fmtVal(int64_t v, SQLType t) {
    if (t == SQLType::Varchar) return g_strings.lookup(v);
    if (t == SQLType::Double) {
        double d; std::memcpy(&d, &v, sizeof(d));
        std::ostringstream ss; ss << std::fixed << std::setprecision(2) << d; return ss.str();
    }
    return std::to_string(v);
}

static void printResult(const QueryResult& qr, double ms) {
    std::cout << "  ";
    for (auto& col : qr.columnNames) std::cout << std::left << std::setw(22) << col.substr(0,21);
    std::cout << "\n  ";
    for (size_t i = 0; i < qr.columnNames.size(); ++i) std::cout << std::string(22, '-');
    std::cout << "\n";
    size_t shown = std::min(qr.rows.size(), size_t(30));
    for (size_t r = 0; r < shown; ++r) {
        std::cout << "  ";
        for (size_t c = 0; c < qr.rows[r].size(); ++c) {
            SQLType t = (c < qr.columnTypes.size()) ? qr.columnTypes[c] : SQLType::Integer;
            std::cout << std::left << std::setw(22) << fmtVal(qr.rows[r][c], t).substr(0,21);
        }
        std::cout << "\n";
    }
    if (qr.rows.size() > shown) std::cout << "  ... (" << (qr.rows.size() - shown) << " more)\n";
    std::cout << "  (" << qr.rows.size() << " rows, " << std::fixed << std::setprecision(0) << ms << " ms)\n\n";
}

static void runQ(const std::string& name, const std::string& sql,
                  const std::vector<const InMemoryTable*>& tables) {
    std::cout << "=== " << name << " ===\n";
    auto t0 = std::chrono::steady_clock::now();
    try {
        QueryResult qr = runQuery(sql, tables);
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        printResult(qr, ms);
    } catch (const std::exception& ex) {
        std::cout << "  ERROR: " << ex.what() << "\n\n";
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <tpch-data-dir>\n";
        return 1;
    }
    std::string dataDir = argv[1];
    std::cout << "Test Q13/Q15/Q22\nData: " << dataDir << "\n\n";

    struct Spec { std::string file, name; std::vector<std::string> cols; };
    std::vector<Spec> specs = {
        {"lineitem.tbl", "lineitem", {
            "l_orderkey","l_partkey","l_suppkey","l_linenumber",
            "l_quantity","l_extendedprice","l_discount","l_tax",
            "l_returnflag","l_linestatus","l_shipdate","l_commitdate",
            "l_receiptdate","l_shipinstruct","l_shipmode","l_comment"}},
        {"orders.tbl", "orders", {
            "o_orderkey","o_custkey","o_orderstatus","o_totalprice",
            "o_orderdate","o_orderpriority","o_clerk","o_shippriority","o_comment"}},
        {"customer.tbl", "customer", {
            "c_custkey","c_name","c_address","c_nationkey",
            "c_phone","c_acctbal","c_mktsegment","c_comment"}},
        {"supplier.tbl", "supplier", {
            "s_suppkey","s_name","s_address","s_nationkey",
            "s_phone","s_acctbal","s_comment"}},
    };

    std::vector<std::unique_ptr<CSVTable>> owned;
    std::vector<const InMemoryTable*> tables;

    using LR = std::pair<std::unique_ptr<CSVTable>, double>;
    std::vector<std::future<LR>> futures;
    for (auto& s : specs) {
        futures.push_back(std::async(std::launch::async,
            [path = dataDir + "/" + s.file, name = s.name, cols = s.cols]() -> LR {
                auto t0 = std::chrono::steady_clock::now();
                auto csv = std::make_unique<CSVTable>(loadTBL(path, name, cols));
                double ms = std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-t0).count();
                return {std::move(csv), ms};
            }));
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        auto [csv, ms] = futures[i].get();
        std::cout << "  " << std::left << std::setw(12) << specs[i].name
                  << csv->table.numRows << " rows (" << std::fixed << std::setprecision(0) << ms << " ms)\n";
        mergeDict(csv->strings);
        tables.push_back(&csv->table);
        owned.push_back(std::move(csv));
    }
    std::cout << "\n";

    // Q13: LEFT OUTER JOIN
    runQ("Q13: Customer Distribution", R"(
select c_count, count(*) as custdist
from (
    select c_custkey, count(o_orderkey) as c_count
    from customer left outer join orders
        on c_custkey = o_custkey
        and o_comment not like '%special%requests%'
    group by c_custkey
) c_orders
group by c_count
order by custdist desc, c_count desc
)", tables);

    // Q15: CTE-based top supplier
    runQ("Q15: Top Supplier (CTE)", R"(
with revenue0 as (
    select l_suppkey as supplier_no,
           sum(l_extendedprice * (1 - l_discount)) as total_revenue
    from lineitem
    where l_shipdate >= 19960101 and l_shipdate < 19960401
    group by l_suppkey
)
select s_suppkey, s_name, s_address, s_phone, total_revenue
from supplier, revenue0
where s_suppkey = revenue0.supplier_no
  and total_revenue = (select max(total_revenue) from revenue0)
order by s_suppkey
)", tables);

    // Q22: SUBSTRING + NOT EXISTS
    runQ("Q22: Global Sales Opportunity", R"(
select cntrycode, count(*) as numcust, sum(c_acctbal) as totacctbal
from (
    select substring(c_phone from 1 for 2) as cntrycode, c_acctbal
    from customer
    where substring(c_phone from 1 for 2) in ('13','31','23','29','30','18','17')
      and c_acctbal > (select avg(c_acctbal) from customer
                       where c_acctbal > 0
                       and substring(c_phone from 1 for 2) in ('13','31','23','29','30','18','17'))
      and not exists (select * from orders where o_custkey = c_custkey)
) custsale
group by cntrycode
order by cntrycode
)", tables);

    return 0;
}
