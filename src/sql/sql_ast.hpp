#pragma once
// sql_ast.hpp - SQL AST node types (header-only, tagged union approach)
//
// Represents the output of the SQL parser. Uses tagged unions (not virtual
// dispatch) to avoid vtable overhead and keep the planner simple.

#include <string>
#include <vector>
#include <memory>
#include <cstdint>

// ─── Expression Kinds ─────────────────────────────────────────────────────────
enum class ExprKind {
    ColumnRef,      // table.col or just col
    IntLiteral,     // 42
    FloatLiteral,   // 3.14
    StrLiteral,     // 'hello'
    BinOp,          // lhs op rhs
    UnaryOp,        // NOT expr / -expr
    AggFunc,        // SUM/COUNT/AVG/MIN/MAX
    Between,        // x BETWEEN lo AND hi
    InList,         // x IN (v1, v2, ...)
    Exists,         // EXISTS (SELECT ... FROM t WHERE ...) / NOT EXISTS (via UnaryOp NOT)
    Case,           // CASE WHEN cond THEN result ... [ELSE default] END
    Like,           // col LIKE 'pattern' / col NOT LIKE 'pattern'
    ScalarSubquery, // (SELECT scalar_expr FROM ...)
    Substring,      // SUBSTRING(col FROM n FOR m)
};

enum class BinOpKind {
    Eq,   // =
    Ne,   // <>
    Lt,   // <
    Gt,   // >
    Le,   // <=
    Ge,   // >=
    Add,  // +
    Sub,  // -
    Mul,  // *
    Div,  // /
    Mod,  // %
    And,  // AND
    Or,   // OR
};

enum class UnaryOpKind { Not, Neg };

enum class AggFuncKind { Sum, Count, CountStar, Min, Max, Avg };

struct Expr;

// Forward declaration so TableRef can hold a subquery pointer.
struct SelectStmt;

struct ColumnRef {
    std::string tableAlias;  // empty if unqualified
    std::string colName;
};

// ─── FROM item (table reference with optional alias) ──────────────────────────
// Defined early so ExistsExpr can reference it.
struct TableRef {
    std::string tableName;
    std::string alias;      // may equal tableName if no alias given
    // Non-null for derived tables: (SELECT ...) alias
    std::unique_ptr<SelectStmt> subquery;
};

// ─── EXISTS subquery (stores FROM + WHERE; SELECT list irrelevant for semijoin)
struct ExistsExpr {
    std::vector<TableRef>  fromList;
    std::unique_ptr<Expr>  whereExpr;  // may be null
};

// ─── CASE WHEN ... THEN ... [ELSE ...] END ────────────────────────────────────
struct CaseWhenEntry {
    std::unique_ptr<Expr> cond;
    std::unique_ptr<Expr> result;
};
struct CaseExpr {
    std::vector<CaseWhenEntry> whenList;
    std::unique_ptr<Expr>      elseExpr;  // may be null → NULL semantics (treated as 0)
};

// ─── LIKE / NOT LIKE expression ───────────────────────────────────────────────
struct LikeExpr {
    std::unique_ptr<Expr> value;   // the column/expression being matched
    std::string           pattern; // raw SQL LIKE pattern string (not hashed)
    bool                  negated = false;
};

// ─── Scalar subquery expression: (SELECT expr FROM ...) ───────────────────────
struct ScalarSubqExpr {
    std::unique_ptr<SelectStmt> stmt;
};

// ─── SUBSTRING(col FROM n FOR m) ─────────────────────────────────────────────
struct SubstringExpr {
    std::unique_ptr<Expr> value; // the source string expression
    int64_t from1;               // 1-based start index (FROM clause)
    int64_t len;                 // number of characters (FOR clause)
};

// ─── LEFT OUTER JOIN definition ───────────────────────────────────────────────
// Stores a single LEFT JOIN clause parsed from "... LEFT [OUTER] JOIN t ON cond"
struct LeftJoinDef {
    TableRef               rightTable;
    std::unique_ptr<Expr>  onExpr;     // the ON condition
};

struct BinOpExpr {
    BinOpKind op;
    std::unique_ptr<Expr> left;
    std::unique_ptr<Expr> right;
};

struct UnaryOpExpr {
    UnaryOpKind op;
    std::unique_ptr<Expr> arg;
};

struct AggFuncExpr {
    AggFuncKind kind;
    std::unique_ptr<Expr> arg;  // nullptr for CountStar
    bool distinct = false;      // true for COUNT(DISTINCT col)
};

struct BetweenExpr {
    std::unique_ptr<Expr> value;
    std::unique_ptr<Expr> lo;
    std::unique_ptr<Expr> hi;
    bool negated = false;
};

struct InListExpr {
    std::unique_ptr<Expr> value;
    std::vector<std::unique_ptr<Expr>> list;
    bool negated = false;
};

struct Expr {
    ExprKind kind;
    // Only one of the following is active (based on kind):
    ColumnRef   colRef;             // ColumnRef
    int64_t     intVal{0};          // IntLiteral
    double      floatVal{0.0};      // FloatLiteral
    std::string strVal;             // StrLiteral
    std::unique_ptr<BinOpExpr>    binOp;
    std::unique_ptr<UnaryOpExpr>  unaryOp;
    std::unique_ptr<AggFuncExpr>  aggFunc;
    std::unique_ptr<BetweenExpr>  between;
    std::unique_ptr<InListExpr>   inList;
    std::unique_ptr<ExistsExpr>   exists;
    std::unique_ptr<CaseExpr>     caseExpr;
    std::unique_ptr<LikeExpr>     likeExpr;
    std::unique_ptr<ScalarSubqExpr> scalarSubq;
    std::unique_ptr<SubstringExpr>  substringExpr;
};

// ─── Order by item ────────────────────────────────────────────────────────────
struct OrderByItem {
    std::unique_ptr<Expr> expr;
    bool desc = false;
};

// ─── Select Item ──────────────────────────────────────────────────────────────
// Represents one element in the SELECT list.
struct SelectItem {
    bool isStar = false;             // SELECT *
    std::unique_ptr<Expr> expr;      // the expression
    std::string alias;               // AS alias (may be empty)
};

// ─── Top-level SELECT statement ───────────────────────────────────────────────
struct SelectStmt {
    bool                              distinct = false;
    std::vector<SelectItem>           selectList;
    std::vector<TableRef>             fromList;
    std::vector<LeftJoinDef>          leftJoinList; // explicit LEFT [OUTER] JOIN clauses
    std::unique_ptr<Expr>             whereExpr;  // may be null (no WHERE)
    std::vector<std::unique_ptr<Expr>> groupByList;
    std::unique_ptr<Expr>             havingExpr;
    std::vector<OrderByItem>          orderByList;
    int64_t                           limit = -1; // -1 = no limit
    // WITH clause CTEs (pre-materialized before the main query)
    std::vector<std::pair<std::string, std::unique_ptr<SelectStmt>>> cteList;
};

// ─── Helpers for building Expr nodes ─────────────────────────────────────────

inline std::unique_ptr<Expr> makeColumnRef(const std::string& alias,
                                            const std::string& col) {
    auto e = std::make_unique<Expr>();
    e->kind = ExprKind::ColumnRef;
    e->colRef.tableAlias = alias;
    e->colRef.colName    = col;
    return e;
}

inline std::unique_ptr<Expr> makeIntLit(int64_t val) {
    auto e = std::make_unique<Expr>();
    e->kind   = ExprKind::IntLiteral;
    e->intVal = val;
    return e;
}

inline std::unique_ptr<Expr> makeFloatLit(double val) {
    auto e = std::make_unique<Expr>();
    e->kind     = ExprKind::FloatLiteral;
    e->floatVal = val;
    return e;
}

inline std::unique_ptr<Expr> makeStrLit(const std::string& s) {
    auto e = std::make_unique<Expr>();
    e->kind   = ExprKind::StrLiteral;
    e->strVal = s;
    return e;
}

inline std::unique_ptr<Expr> makeBinOp(BinOpKind op,
                                        std::unique_ptr<Expr> lhs,
                                        std::unique_ptr<Expr> rhs) {
    auto e = std::make_unique<Expr>();
    e->kind   = ExprKind::BinOp;
    e->binOp  = std::make_unique<BinOpExpr>();
    e->binOp->op    = op;
    e->binOp->left  = std::move(lhs);
    e->binOp->right = std::move(rhs);
    return e;
}

inline std::unique_ptr<Expr> makeUnaryOp(UnaryOpKind op, std::unique_ptr<Expr> arg) {
    auto e = std::make_unique<Expr>();
    e->kind    = ExprKind::UnaryOp;
    e->unaryOp = std::make_unique<UnaryOpExpr>();
    e->unaryOp->op  = op;
    e->unaryOp->arg = std::move(arg);
    return e;
}

inline std::unique_ptr<Expr> makeAggFunc(AggFuncKind kind,
                                          std::unique_ptr<Expr> arg = nullptr) {
    auto e = std::make_unique<Expr>();
    e->kind    = ExprKind::AggFunc;
    e->aggFunc = std::make_unique<AggFuncExpr>();
    e->aggFunc->kind = kind;
    e->aggFunc->arg  = std::move(arg);
    return e;
}
