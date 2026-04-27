// sql_parser.cpp - Recursive-descent SQL parser

#include "sql_parser.hpp"
#include <stdexcept>

// ─── Parser state ─────────────────────────────────────────────────────────────
class Parser {
    const std::vector<Token>& tokens;
    size_t pos = 0;

public:
    explicit Parser(const std::vector<Token>& toks) : tokens(toks) {}

    // ── Peek / consume ──────────────────────────────────────────────────────
    const Token& peek() const { return tokens[pos]; }

    bool at(TokenKind k) const { return tokens[pos].kind == k; }

    Token consume() {
        Token t = tokens[pos];
        if (t.kind != TokenKind::END_OF_INPUT) ++pos;
        return t;
    }

    Token expect(TokenKind k, const char* msg) {
        if (!at(k))
            throw std::runtime_error(
                std::string(msg) + "; got '" + tokens[pos].text + "'");
        return consume();
    }

    bool tryConsume(TokenKind k) {
        if (at(k)) { consume(); return true; }
        return false;
    }

    // ── Top-level: SELECT ────────────────────────────────────────────────────
    SelectStmt parseSelect() {
        return parseSelectCore(/*topLevel=*/true);
    }

    SelectStmt parseSelectCore(bool topLevel) {
        expect(TokenKind::KW_SELECT, "Expected SELECT");

        SelectStmt stmt;

        // Optional DISTINCT
        stmt.distinct = tryConsume(TokenKind::KW_DISTINCT);

        // SELECT list
        stmt.selectList = parseSelectList();

        // FROM
        expect(TokenKind::KW_FROM, "Expected FROM");
        stmt.fromList = parseFromList();

        // Optional WHERE
        if (tryConsume(TokenKind::KW_WHERE)) {
            stmt.whereExpr = parseOrExpr();
        }

        // Optional GROUP BY
        if (tryConsume(TokenKind::KW_GROUP)) {
            expect(TokenKind::KW_BY, "Expected BY after GROUP");
            do {
                stmt.groupByList.push_back(parseOrExpr());
            } while (tryConsume(TokenKind::COMMA));
        }

        // Optional HAVING
        if (tryConsume(TokenKind::KW_HAVING)) {
            stmt.havingExpr = parseOrExpr();
        }

        // Optional ORDER BY
        if (tryConsume(TokenKind::KW_ORDER)) {
            expect(TokenKind::KW_BY, "Expected BY after ORDER");
            do {
                OrderByItem item;
                item.expr = parseOrExpr();
                item.desc = tryConsume(TokenKind::KW_DESC);
                if (!item.desc) tryConsume(TokenKind::KW_ASC);
                stmt.orderByList.push_back(std::move(item));
            } while (tryConsume(TokenKind::COMMA));
        }

        // Optional LIMIT n
        if (tryConsume(TokenKind::KW_LIMIT)) {
            Token t = expect(TokenKind::INT_LIT, "Expected integer after LIMIT");
            if (t.intVal < 0)
                throw std::runtime_error("LIMIT value must be non-negative");
            stmt.limit = t.intVal;
        }

        // Optional trailing semicolon
        tryConsume(TokenKind::SEMICOLON);

        if (topLevel && !at(TokenKind::END_OF_INPUT))
            throw std::runtime_error(
                "Unexpected token after query: '" + peek().text + "'");

        return stmt;
    }

private:
    // ── SELECT list: * | expr [AS alias] (, expr [AS alias])* ────────────────
    std::vector<SelectItem> parseSelectList() {
        std::vector<SelectItem> items;

        // Handle SELECT *
        if (at(TokenKind::STAR)) {
            consume();
            SelectItem item;
            item.isStar = true;
            items.push_back(std::move(item));
            return items;
        }

        do {
            SelectItem item;
            item.isStar = false;
            item.expr   = parseOrExpr();
            // Optional alias
            if (tryConsume(TokenKind::KW_AS)) {
                item.alias = expect(TokenKind::IDENT, "Expected alias").text;
            }
            items.push_back(std::move(item));
        } while (tryConsume(TokenKind::COMMA));

        return items;
    }

    // ── FROM list: tableName [alias] (, tableName [alias])* ──────────────────
    std::vector<TableRef> parseFromList() {
        std::vector<TableRef> refs;

        do {
            TableRef ref;
            ref.tableName = expect(TokenKind::IDENT, "Expected table name").text;
            // Optional alias (no AS keyword — just IDENT after table name)
            if (at(TokenKind::IDENT)) {
                ref.alias = consume().text;
            } else {
                ref.alias = ref.tableName;
            }
            refs.push_back(std::move(ref));
        } while (tryConsume(TokenKind::COMMA));

        return refs;
    }

    // ── Expression grammar ────────────────────────────────────────────────────
    // orExpr := andExpr ('OR' andExpr)*
    std::unique_ptr<Expr> parseOrExpr() {
        auto lhs = parseAndExpr();
        while (at(TokenKind::KW_OR)) {
            consume();
            auto rhs = parseAndExpr();
            lhs = makeBinOp(BinOpKind::Or, std::move(lhs), std::move(rhs));
        }
        return lhs;
    }

    // andExpr := notExpr ('AND' notExpr)*
    std::unique_ptr<Expr> parseAndExpr() {
        auto lhs = parseNotExpr();
        while (at(TokenKind::KW_AND)) {
            consume();
            auto rhs = parseNotExpr();
            lhs = makeBinOp(BinOpKind::And, std::move(lhs), std::move(rhs));
        }
        return lhs;
    }

    // notExpr := NOT notExpr | compExpr
    std::unique_ptr<Expr> parseNotExpr() {
        if (tryConsume(TokenKind::KW_NOT)) {
            auto arg = parseNotExpr();
            return makeUnaryOp(UnaryOpKind::Not, std::move(arg));
        }
        return parseCompExpr();
    }

    // compExpr := addExpr [NOT] [BETWEEN / IN / LIKE / comparison_op addExpr]
    std::unique_ptr<Expr> parseCompExpr() {
        auto lhs = parseAddExpr();

        // Check for postfix NOT (before BETWEEN/IN/LIKE)
        bool notKeyword = false;
        if (at(TokenKind::KW_NOT)) {
            notKeyword = true;
            consume();
        }

        // BETWEEN lo AND hi
        if (at(TokenKind::KW_BETWEEN)) {
            consume();
            auto lo = parseAddExpr();
            expect(TokenKind::KW_AND, "Expected AND in BETWEEN");
            auto hi = parseAddExpr();
            auto e = std::make_unique<Expr>();
            e->kind = ExprKind::Between;
            e->between = std::make_unique<BetweenExpr>();
            e->between->value   = std::move(lhs);
            e->between->lo      = std::move(lo);
            e->between->hi      = std::move(hi);
            e->between->negated = notKeyword;
            return e;
        }

        // IN (list)
        if (at(TokenKind::KW_IN)) {
            consume();
            expect(TokenKind::LPAREN, "Expected '(' after IN");
            auto e = std::make_unique<Expr>();
            e->kind   = ExprKind::InList;
            e->inList = std::make_unique<InListExpr>();
            e->inList->value   = std::move(lhs);
            e->inList->negated = notKeyword;
            do {
                e->inList->list.push_back(parseOrExpr());
            } while (tryConsume(TokenKind::COMMA));
            expect(TokenKind::RPAREN, "Expected ')' after IN list");
            return e;
        }

        // LIKE / NOT LIKE — proper pattern matching via ExprKind::Like
        if (at(TokenKind::KW_LIKE)) {
            consume();
            if (!at(TokenKind::STR_LIT))
                throw std::runtime_error("Expected string literal after LIKE");
            std::string pattern = peek().strVal;
            consume();
            auto e = std::make_unique<Expr>();
            e->kind = ExprKind::Like;
            e->likeExpr = std::make_unique<LikeExpr>();
            e->likeExpr->value   = std::move(lhs);
            e->likeExpr->pattern = std::move(pattern);
            e->likeExpr->negated = notKeyword;
            return e;
        }

        if (notKeyword) {
            throw std::runtime_error("Unexpected NOT before comparison operator");
        }

        // Regular comparison operators
        BinOpKind op;
        switch (peek().kind) {
        case TokenKind::EQ:  op = BinOpKind::Eq; break;
        case TokenKind::NE:  op = BinOpKind::Ne; break;
        case TokenKind::LT:  op = BinOpKind::Lt; break;
        case TokenKind::GT:  op = BinOpKind::Gt; break;
        case TokenKind::LE:  op = BinOpKind::Le; break;
        case TokenKind::GE:  op = BinOpKind::Ge; break;
        default: return lhs;
        }
        consume();
        auto rhs = parseAddExpr();
        return makeBinOp(op, std::move(lhs), std::move(rhs));
    }

    // addExpr := mulExpr [('+' | '-') mulExpr]*
    std::unique_ptr<Expr> parseAddExpr() {
        auto lhs = parseMulExpr();
        while (at(TokenKind::PLUS) || at(TokenKind::MINUS)) {
            BinOpKind op = at(TokenKind::PLUS) ? BinOpKind::Add : BinOpKind::Sub;
            consume();
            auto rhs = parseMulExpr();
            lhs = makeBinOp(op, std::move(lhs), std::move(rhs));
        }
        return lhs;
    }

    // mulExpr := primaryExpr [('*' | '/' | '%') primaryExpr]*
    std::unique_ptr<Expr> parseMulExpr() {
        auto lhs = parsePrimary();
        while (at(TokenKind::STAR) || at(TokenKind::SLASH) || at(TokenKind::PERCENT)) {
            BinOpKind op;
            if (at(TokenKind::STAR))    op = BinOpKind::Mul;
            else if (at(TokenKind::SLASH)) op = BinOpKind::Div;
            else                           op = BinOpKind::Mod;
            consume();
            auto rhs = parsePrimary();
            lhs = makeBinOp(op, std::move(lhs), std::move(rhs));
        }
        return lhs;
    }

    // primaryExpr := INT_LIT | FLOAT_LIT | STR_LIT
    //             | IDENT ['.' IDENT]
    //             | aggregate_func '(' [* | expr] ')'
    //             | '-' primaryExpr
    //             | '(' orExpr ')'
    std::unique_ptr<Expr> parsePrimary() {
        if (at(TokenKind::INT_LIT)) {
            Token t = consume();
            return makeIntLit(t.intVal);
        }

        if (at(TokenKind::FLOAT_LIT)) {
            Token t = consume();
            return makeFloatLit(t.floatVal);
        }

        if (at(TokenKind::STR_LIT)) {
            Token t = consume();
            return makeStrLit(t.strVal);
        }

        // Unary minus
        if (at(TokenKind::MINUS)) {
            consume();
            auto arg = parsePrimary();
            return makeUnaryOp(UnaryOpKind::Neg, std::move(arg));
        }

        // EXISTS (SELECT ... FROM t WHERE ...) — semijoin
        if (at(TokenKind::KW_EXISTS)) {
            consume();
            expect(TokenKind::LPAREN, "Expected '(' after EXISTS");
            SelectStmt inner = parseSelectCore(/*topLevel=*/false);
            expect(TokenKind::RPAREN, "Expected ')' after EXISTS subquery");
            auto e = std::make_unique<Expr>();
            e->kind   = ExprKind::Exists;
            e->exists = std::make_unique<ExistsExpr>();
            e->exists->fromList  = std::move(inner.fromList);
            e->exists->whereExpr = std::move(inner.whereExpr);
            return e;
        }

        // CASE WHEN cond THEN result ... [ELSE default] END
        if (at(TokenKind::KW_CASE)) {
            consume();
            auto ce = std::make_unique<CaseExpr>();
            // Support both searched CASE (CASE WHEN ...) and simple CASE (CASE expr WHEN val ...).
            // Desugar simple CASE: CASE x WHEN v THEN r → CASE WHEN x=v THEN r.
            // For simple CASE with multiple WHENs, we parse the base expression only once
            // and clone the condition for each WHEN entry.
            bool isSimple = !at(TokenKind::KW_WHEN);
            std::unique_ptr<Expr> base;
            if (isSimple)
                base = parseOrExpr();
            while (at(TokenKind::KW_WHEN)) {
                consume();
                CaseWhenEntry entry;
                if (isSimple) {
                    auto val = parseOrExpr();
                    // Clone base by re-parsing if needed — instead make a ColumnRef copy manually.
                    // Since base is consumed by move at first use, we parse base fresh each time.
                    // Workaround: build Eq(copy_of_base, val). We keep base valid via raw copy.
                    auto baseCopy = std::make_unique<Expr>();
                    baseCopy->kind    = base->kind;
                    baseCopy->colRef  = base->colRef;
                    baseCopy->intVal  = base->intVal;
                    baseCopy->strVal  = base->strVal;
                    baseCopy->floatVal = base->floatVal;
                    entry.cond = makeBinOp(BinOpKind::Eq, std::move(baseCopy), std::move(val));
                } else {
                    entry.cond = parseOrExpr();
                }
                expect(TokenKind::KW_THEN, "Expected THEN in CASE");
                entry.result = parseOrExpr();
                ce->whenList.push_back(std::move(entry));
            }
            if (at(TokenKind::KW_ELSE)) {
                consume();
                ce->elseExpr = parseOrExpr();
            }
            expect(TokenKind::KW_END, "Expected END in CASE");
            auto e = std::make_unique<Expr>();
            e->kind     = ExprKind::Case;
            e->caseExpr = std::move(ce);
            return e;
        }


        // Aggregate functions
        if (at(TokenKind::KW_SUM) || at(TokenKind::KW_COUNT) ||
            at(TokenKind::KW_AVG) || at(TokenKind::KW_MIN)   ||
            at(TokenKind::KW_MAX)) {            AggFuncKind kind;
            switch (peek().kind) {
            case TokenKind::KW_SUM:   kind = AggFuncKind::Sum;   break;
            case TokenKind::KW_COUNT: kind = AggFuncKind::Count; break;
            case TokenKind::KW_AVG:   kind = AggFuncKind::Avg;   break;
            case TokenKind::KW_MIN:   kind = AggFuncKind::Min;   break;
            case TokenKind::KW_MAX:   kind = AggFuncKind::Max;   break;
            default:                  kind = AggFuncKind::Count; break;
            }
            consume();
            expect(TokenKind::LPAREN, "Expected '(' after aggregate function");
            if (kind == AggFuncKind::Count && at(TokenKind::STAR)) {
                consume();
                expect(TokenKind::RPAREN, "Expected ')' after COUNT(*)");
                return makeAggFunc(AggFuncKind::CountStar, nullptr);
            }
            auto arg = parseOrExpr();
            expect(TokenKind::RPAREN, "Expected ')' after aggregate arg");
            return makeAggFunc(kind, std::move(arg));
        }

        if (at(TokenKind::IDENT)) {
            Token first = consume();
            if (tryConsume(TokenKind::DOT)) {
                // qualified: alias.col
                Token col = expect(TokenKind::IDENT, "Expected column name after '.'");
                return makeColumnRef(first.text, col.text);
            }
            // unqualified column
            return makeColumnRef("", first.text);
        }

        if (at(TokenKind::LPAREN)) {
            consume();
            auto e = parseOrExpr();
            expect(TokenKind::RPAREN, "Expected ')'");
            return e;
        }

        throw std::runtime_error(
            "Unexpected token in expression: '" + peek().text + "'");
    }
};

// ─── Public entry point ───────────────────────────────────────────────────────
SelectStmt parseSQL(const std::string& sql) {
    auto tokens = tokenize(sql);
    Parser parser(tokens);
    return parser.parseSelect();
}
