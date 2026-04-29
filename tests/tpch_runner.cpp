#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <string>
#include <vector>
#include <memory>
#include <future>
#include <cstring>
#include <csignal>
#include <cstdlib>
#include <execinfo.h>

#include "../src/io/csv_loader.hpp"
#include "../src/sql/sql_runner.hpp"
#include "../src/operators/scan_translator.hpp"

static void sigsegvHandler(int) {
    void* buf[32];
    int n = backtrace(buf, 32);
    fprintf(stderr, "\n*** SIGSEGV — backtrace (%d frames) ***\n", n);
    backtrace_symbols_fd(buf, n, 2);
    _exit(1);
}

// Global string dict for all tables
static StringDict g_strings;

static void mergeDict(const StringDict& d) {
    for (auto& [s, h] : d.strToId) {
        g_strings.strToId[s] = h;
        g_strings.idToStr[h] = s;
    }
}

static std::string formatValue(int64_t v, SQLType t) {
    if (t == SQLType::Varchar) {
        return g_strings.lookup(v);
    } else if (t == SQLType::Double) {
        double d;
        std::memcpy(&d, &v, sizeof(d));
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << d;
        return oss.str();
    } else {
        return std::to_string(v);
    }
}

static void printResult(const QueryResult& qr, double ms) {
    std::cout << "  ";
    for (auto& col : qr.columnNames)
        std::cout << std::left << std::setw(22) << col.substr(0, 21);
    std::cout << "\n  ";
    for (size_t i = 0; i < qr.columnNames.size(); ++i)
        std::cout << std::string(22, '-');
    std::cout << "\n";

    size_t shown = std::min(qr.rows.size(), size_t(25));
    for (size_t r = 0; r < shown; ++r) {
        std::cout << "  ";
        for (size_t c = 0; c < qr.rows[r].size(); ++c) {
            SQLType t = (c < qr.columnTypes.size()) ? qr.columnTypes[c] : SQLType::Integer;
            std::cout << std::left << std::setw(22) << formatValue(qr.rows[r][c], t).substr(0, 21);
        }
        std::cout << "\n";
    }
    if (qr.rows.size() > shown)
        std::cout << "  ... (" << (qr.rows.size() - shown) << " more)\n";
    std::cout << "  (" << qr.rows.size() << " rows, "
              << std::fixed << std::setprecision(0) << ms << " ms)\n\n";
}

static void runTpchQuery(const std::string& name, const std::string& sql,
                     const std::vector<const InMemoryTable*>& tables) {
    std::cout << "=== " << name << " ===\n";
    auto t0 = std::chrono::steady_clock::now();
    try {
        QueryResult qr = runQuery(sql, tables);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        for (auto& [h, s] : qr.strings) { g_strings.strToId[s] = h; g_strings.idToStr[h] = s; }
        printResult(qr, ms);
    } catch (const std::exception& ex) {
        std::cout << "  ERROR: " << ex.what() << "\n\n";
    }
}

int main(int argc, char* argv[]) {
    signal(SIGSEGV, sigsegvHandler);

    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <tpch-data-dir>\n";
        return 1;
    }
    std::string dataDir = argv[1];

    std::cout << "TPC-H Query Runner\n";
    std::cout << "Data directory: " << dataDir << "\n\n";

    std::vector<std::unique_ptr<CSVTable>> csvTables;
    std::vector<const InMemoryTable*> tables;

    // Each entry describes one TBL file to load.
    struct TableSpec {
        std::string filename, name;
        std::vector<std::string> cols;
    };
    std::vector<TableSpec> tableSpecs = {
        {"lineitem.tbl", "lineitem", {
            "l_orderkey", "l_partkey", "l_suppkey", "l_linenumber",
            "l_quantity", "l_extendedprice", "l_discount", "l_tax",
            "l_returnflag", "l_linestatus", "l_shipdate", "l_commitdate",
            "l_receiptdate", "l_shipinstruct", "l_shipmode", "l_comment"}},
        {"orders.tbl", "orders", {
            "o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice",
            "o_orderdate", "o_orderpriority", "o_clerk", "o_shippriority", "o_comment"}},
        {"customer.tbl", "customer", {
            "c_custkey", "c_name", "c_address", "c_nationkey",
            "c_phone", "c_acctbal", "c_mktsegment", "c_comment"}},
        {"part.tbl", "part", {
            "p_partkey", "p_name", "p_mfgr", "p_brand", "p_type",
            "p_size", "p_container", "p_retailprice", "p_comment"}},
        {"partsupp.tbl", "partsupp", {
            "ps_partkey", "ps_suppkey", "ps_availqty", "ps_supplycost", "ps_comment"}},
        {"supplier.tbl", "supplier", {
            "s_suppkey", "s_name", "s_address", "s_nationkey",
            "s_phone", "s_acctbal", "s_comment"}},
        {"nation.tbl", "nation", {
            "n_nationkey", "n_name", "n_regionkey", "n_comment"}},
        {"region.tbl", "region", {
            "r_regionkey", "r_name", "r_comment"}},
    };

    // Launch all table loads in parallel. Each loadTBL() call is independent:
    // it uses a local ifstream, local rawRows, and a per-table StringDict.
    // mergeDict into g_strings is done sequentially after all futures resolve.
    using LoadResult = std::pair<std::unique_ptr<CSVTable>, double>;
    std::vector<std::future<LoadResult>> futures;
    futures.reserve(tableSpecs.size());

    auto wallStart = std::chrono::steady_clock::now();
    for (auto& spec : tableSpecs) {
        futures.push_back(std::async(std::launch::async,
            [path = dataDir + "/" + spec.filename,
             name = spec.name, cols = spec.cols]() -> LoadResult {
                auto t0 = std::chrono::steady_clock::now();
                auto csv = std::make_unique<CSVTable>(loadTBL(path, name, cols));
                double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                return {std::move(csv), ms};
            }));
    }

    // Collect results in original order so the catalog is stable.
    for (size_t i = 0; i < tableSpecs.size(); ++i) {
        try {
            auto [csv, ms] = futures[i].get();
            std::cout << "  " << std::left << std::setw(12) << tableSpecs[i].name
                      << csv->table.numRows << " rows ("
                      << std::fixed << std::setprecision(0) << ms << " ms)\n";
            mergeDict(csv->strings);
            tables.push_back(&csv->table);
            csvTables.push_back(std::move(csv));
        } catch (const std::exception& ex) {
            std::cout << "  " << tableSpecs[i].name << ": FAILED: " << ex.what() << "\n";
        }
    }

    double msWall = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wallStart).count();
    std::cout << "  loaded in " << std::fixed << std::setprecision(0)
              << msWall << " ms\n\n";

    // Q1
    runTpchQuery("Q1: Pricing Summary Report", R"(
select l_returnflag, l_linestatus,
  sum(l_quantity) as sum_qty,
  sum(l_extendedprice) as sum_base_price,
  sum(l_extendedprice * (1 - l_discount)) as sum_disc_price,
  sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) as sum_charge,
  avg(l_quantity) as avg_qty,
  avg(l_extendedprice) as avg_price,
  avg(l_discount) as avg_disc,
  count(*) as count_order
from lineitem
where l_shipdate <= 19980902
group by l_returnflag, l_linestatus
order by l_returnflag, l_linestatus
)", tables);

    // Q2: Minimum Cost Supplier
    runTpchQuery("Q2: Minimum Cost Supplier", R"(
select s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
from partsupp, part, supplier, nation, region,
     (select ps_partkey as ps_pk, min(ps_supplycost) as min_cost
      from partsupp, supplier, nation, region
      where ps_suppkey = s_suppkey
        and s_nationkey = n_nationkey
        and n_regionkey = r_regionkey
        and r_name = 'EUROPE'
      group by ps_partkey) mincost
where p_partkey = ps_partkey
  and s_suppkey = ps_suppkey
  and p_partkey = mincost.ps_pk
  and ps_supplycost = mincost.min_cost
  and p_size = 15
  and p_type like '%BRASS'
  and s_nationkey = n_nationkey
  and n_regionkey = r_regionkey
  and r_name = 'EUROPE'
order by s_acctbal desc, n_name, s_name, p_partkey
limit 10
)", tables);

    // Q3
    runTpchQuery("Q3: Shipping Priority", R"(
select l_orderkey,
  sum(l_extendedprice * (1 - l_discount)) as revenue,
  o_orderdate, o_shippriority
from customer, orders, lineitem
where c_mktsegment = 'BUILDING'
  and c_custkey = o_custkey
  and l_orderkey = o_orderkey
  and o_orderdate < 19950315
  and l_shipdate > 19950315
group by l_orderkey, o_orderdate, o_shippriority
order by revenue desc, o_orderdate
limit 10
)", tables);

    runTpchQuery("Q4: Order Priority Checking", R"(
select o_orderpriority, count(*) as order_count
from orders
where o_orderdate >= 19930701
  and o_orderdate < 19931001
  and exists (
    select * from lineitem
    where l_orderkey = o_orderkey
      and l_commitdate < l_receiptdate
  )
group by o_orderpriority
order by o_orderpriority
)", tables);
    // Q5
    runTpchQuery("Q5: Local Supplier Volume", R"(
select n_name,
  sum(l_extendedprice * (1 - l_discount)) as revenue
from customer, orders, lineitem, supplier, nation, region
where c_custkey = o_custkey
  and l_orderkey = o_orderkey
  and l_suppkey = s_suppkey
  and c_nationkey = s_nationkey
  and s_nationkey = n_nationkey
  and n_regionkey = r_regionkey
  and r_name = 'ASIA'
  and o_orderdate >= 19940101
  and o_orderdate < 19950101
group by n_name
order by revenue desc
)", tables);

    // Q6
    runTpchQuery("Q6: Forecasting Revenue Change", R"(
select sum(l_extendedprice * l_discount) as revenue
from lineitem
where l_shipdate >= 19940101
  and l_shipdate < 19950101
  and l_discount between 0.05 and 0.07
  and l_quantity < 24.0
)", tables);

    // Q7: Volume Shipping
    runTpchQuery("Q7: Volume Shipping", R"(
select supp_nation, cust_nation, l_year,
  sum(volume) as revenue
from (
  select n1.n_name as supp_nation, n2.n_name as cust_nation,
    l_shipdate / 10000 as l_year,
    l_extendedprice * (1 - l_discount) as volume
  from supplier, lineitem, orders, customer, nation n1, nation n2
  where s_suppkey = l_suppkey
    and o_orderkey = l_orderkey
    and c_custkey = o_custkey
    and s_nationkey = n1.n_nationkey
    and c_nationkey = n2.n_nationkey
    and ((n1.n_name = 'FRANCE' and n2.n_name = 'GERMANY')
      or (n1.n_name = 'GERMANY' and n2.n_name = 'FRANCE'))
    and l_shipdate >= 19950101
    and l_shipdate <= 19961231
) shipping
group by supp_nation, cust_nation, l_year
order by supp_nation, cust_nation, l_year
)", tables);

    // Q8: National Market Share
    runTpchQuery("Q8: National Market Share", R"(
select o_year, sum(case when nation = 'BRAZIL' then volume else 0 end) / sum(volume) as mkt_share
from (
  select o_orderdate / 10000 as o_year,
    l_extendedprice * (1 - l_discount) as volume,
    n2.n_name as nation
  from lineitem, part, supplier, orders, customer, nation n1, nation n2, region
  where p_partkey = l_partkey
    and s_suppkey = l_suppkey
    and l_orderkey = o_orderkey
    and o_custkey = c_custkey
    and c_nationkey = n1.n_nationkey
    and n1.n_regionkey = r_regionkey
    and r_name = 'AMERICA'
    and s_nationkey = n2.n_nationkey
    and o_orderdate >= 19950101
    and o_orderdate <= 19961231
    and p_type = 'ECONOMY ANODIZED STEEL'
) all_nations
group by o_year
order by o_year
)", tables);

    // Q9: Product Type Profit Measure
    runTpchQuery("Q9: Product Type Profit Measure", R"(
select nation, o_year, sum(amount) as sum_profit
from (
  select n_name as nation,
    o_orderdate / 10000 as o_year,
    l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity as amount
  from lineitem, partsupp, part, supplier, orders, nation
  where ps_suppkey = l_suppkey
    and ps_partkey = l_partkey
    and p_partkey = l_partkey
    and s_suppkey = l_suppkey
    and o_orderkey = l_orderkey
    and s_nationkey = n_nationkey
    and p_name like '%green%'
) profit
group by nation, o_year
order by nation, o_year desc
)", tables);

    // Q10
    runTpchQuery("Q10: Returned Item Reporting", R"(
select c_custkey, c_name,
  sum(l_extendedprice * (1 - l_discount)) as revenue,
  c_acctbal, n_name, c_address, c_phone, c_comment
from customer, orders, lineitem, nation
where c_custkey = o_custkey
  and l_orderkey = o_orderkey
  and o_orderdate >= 19931001
  and o_orderdate < 19940101
  and l_returnflag = 'R'
  and c_nationkey = n_nationkey
group by c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
order by revenue desc
limit 20
)", tables);

    // Q11: Important Stock Identification
    runTpchQuery("Q11: Important Stock Identification", R"(
select ps_partkey, sum(ps_supplycost * ps_availqty) as value
from partsupp, supplier, nation
where ps_suppkey = s_suppkey
  and s_nationkey = n_nationkey
  and n_name = 'GERMANY'
group by ps_partkey
having sum(ps_supplycost * ps_availqty) > (
  select sum(ps_supplycost * ps_availqty) * 0.0001
  from partsupp, supplier, nation
  where ps_suppkey = s_suppkey
    and s_nationkey = n_nationkey
    and n_name = 'GERMANY'
)
order by value desc
)", tables);

    // Q12: Shipping Modes and Order Priority
    runTpchQuery("Q12: Shipping Modes and Order Priority", R"(
select l_shipmode,
       sum(case when o_orderpriority = '1-URGENT' or o_orderpriority = '2-HIGH' then 1 else 0 end) as high_line_count,
       sum(case when o_orderpriority <> '1-URGENT' and o_orderpriority <> '2-HIGH' then 1 else 0 end) as low_line_count
from orders, lineitem
where o_orderkey = l_orderkey
  and l_shipmode in ('MAIL', 'SHIP')
  and l_commitdate < l_receiptdate
  and l_shipdate < l_commitdate
  and l_receiptdate >= 19940101
  and l_receiptdate < 19950101
group by l_shipmode
order by l_shipmode
)", tables);

    std::cout << "=== Q13: Customer Distribution ===\n";
    runTpchQuery("Q13: Customer Distribution", R"(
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

    // Q14: Promotion Effect
    runTpchQuery("Q14: Promotion Effect", R"(
select 100.00 * sum(case when p_type like 'PROMO%' then l_extendedprice * (1 - l_discount) else 0.0 end)
       / sum(l_extendedprice * (1 - l_discount)) as promo_revenue
from lineitem, part
where l_partkey = p_partkey
  and l_shipdate >= 19950901
  and l_shipdate < 19951001
)", tables);

    // Q15: Top Supplier — using WITH (CTE) for revenue0
    runTpchQuery("Q15: Top Supplier", R"(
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

    // Q16: Parts/Supplier Relationship
    runTpchQuery("Q16: Parts/Supplier Relationship", R"(
select p_brand, p_type, p_size, count(distinct ps_suppkey) as supplier_cnt
from partsupp, part
where p_partkey = ps_partkey
  and p_brand <> 'Brand#45'
  and p_type not like 'MEDIUM POLISHED%'
  and p_size in (49, 14, 23, 45, 19, 3, 36, 9)
  and ps_suppkey not in (
      select s_suppkey from supplier
      where s_comment like '%Customer%Complaints%'
  )
group by p_brand, p_type, p_size
order by supplier_cnt desc, p_brand, p_type, p_size
limit 20
)", tables);
    // Q17: Small-Quantity-Order Revenue
    runTpchQuery("Q17: Small-Quantity-Order Revenue", R"(
select sum(l1.l_extendedprice) / 7.0 as avg_yearly
from lineitem l1, part,
     (select l_partkey, 0.2 * avg(l_quantity) as threshold
      from lineitem
      group by l_partkey) l_avg
where p_partkey = l1.l_partkey
  and p_partkey = l_avg.l_partkey
  and p_brand = 'Brand#23'
  and p_container = 'MED BOX'
  and l1.l_quantity < l_avg.threshold
)", tables);

    // Q18: Large Volume Customer (rewritten: move the IN subquery condition to outer HAVING)
    runTpchQuery("Q18: Large Volume Customer", R"(
select c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
from customer, orders, lineitem
where c_custkey = o_custkey
  and o_orderkey = l_orderkey
group by c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
having sum(l_quantity) > 300
order by o_totalprice desc, o_orderdate
)", tables);


    // Q19
    runTpchQuery("Q19: Discounted Revenue", R"(
select sum(l_extendedprice * (1 - l_discount)) as revenue
from lineitem, part
where p_partkey = l_partkey
  and l_shipinstruct = 'DELIVER IN PERSON'
  and l_shipmode in ('AIR', 'AIR REG')
  and ((p_brand = 'Brand#12'
        and p_container in ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
        and l_quantity >= 1.0 and l_quantity <= 11.0
        and p_size between 1 and 5)
    or (p_brand = 'Brand#23'
        and p_container in ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
        and l_quantity >= 10.0 and l_quantity <= 20.0
        and p_size between 1 and 10)
    or (p_brand = 'Brand#34'
        and p_container in ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
        and l_quantity >= 20.0 and l_quantity <= 30.0
        and p_size between 1 and 15))
)", tables);

    // Q20: Potential Part Promotion (reformulated using nested derived tables)
    runTpchQuery("Q20: Potential Part Promotion", R"(
select s_name, s_address
from supplier, nation,
     (select distinct ps_suppkey as sup_key
      from partsupp,
           (select l_partkey, l_suppkey, 0.5 * sum(l_quantity) as half_qty
            from lineitem
            where l_shipdate >= 19940101
              and l_shipdate < 19950101
            group by l_partkey, l_suppkey) lsa,
           (select p_partkey from part where p_name like 'forest%') fp
      where ps_partkey = fp.p_partkey
        and ps_partkey = lsa.l_partkey
        and ps_suppkey = lsa.l_suppkey
        and ps_availqty > lsa.half_qty) sup_cands
where s_suppkey = sup_cands.sup_key
  and s_nationkey = n_nationkey
  and n_name = 'CANADA'
order by s_name
)", tables);
    runTpchQuery("Q21: Suppliers Who Kept Orders Waiting", R"(
select s_name, count(*) as numwait
from supplier, lineitem l1, orders, nation
where s_suppkey = l1.l_suppkey
  and o_orderkey = l1.l_orderkey
  and o_orderstatus = 'F'
  and l1.l_receiptdate > l1.l_commitdate
  and exists (
    select * from lineitem l2
    where l2.l_orderkey = l1.l_orderkey
      and l2.l_suppkey <> l1.l_suppkey
  )
  and not exists (
    select * from lineitem l3
    where l3.l_orderkey = l1.l_orderkey
      and l3.l_suppkey <> l1.l_suppkey
      and l3.l_receiptdate > l3.l_commitdate
  )
  and s_nationkey = n_nationkey
  and n_name = 'SAUDI ARABIA'
group by s_name
order by numwait desc, s_name
limit 100
)", tables);
    runTpchQuery("Q22: Global Sales Opportunity", R"(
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
