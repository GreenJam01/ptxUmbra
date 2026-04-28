#pragma once
// sql_lexer.hpp - Token types for the SQL lexer

#include <string>
#include <cstdint>

enum class TokenKind {
    // Keywords
    KW_SELECT,
    KW_FROM,
    KW_WHERE,
    KW_AND,
    KW_OR,
    KW_NOT,
    KW_AS,
    KW_LIMIT,

    // New keywords
    KW_BETWEEN,
    KW_IN,
    KW_LIKE,
    KW_GROUP,
    KW_ORDER,
    KW_BY,
    KW_HAVING,
    KW_ASC,
    KW_DESC,
    KW_DISTINCT,
    KW_SUM,
    KW_COUNT,
    KW_AVG,
    KW_MIN,
    KW_MAX,
    KW_EXISTS,
    KW_CASE,
    KW_WHEN,
    KW_THEN,
    KW_ELSE,
    KW_END,
    KW_LEFT,
    KW_OUTER,
    KW_JOIN,
    KW_ON,
    KW_WITH,
    KW_SUBSTRING,
    KW_FOR,

    // Identifiers and literals
    IDENT,       // table/column names
    INT_LIT,     // integer literal
    FLOAT_LIT,   // floating-point literal
    STR_LIT,     // single-quoted string literal

    // Punctuation
    COMMA,       // ,
    DOT,         // .
    STAR,        // *
    LPAREN,      // (
    RPAREN,      // )

    // Comparison operators
    EQ,          // =
    NE,          // <>
    LT,          // <
    GT,          // >
    LE,          // <=
    GE,          // >=

    // Arithmetic
    PLUS,        // +
    MINUS,       // -
    SLASH,       // /
    PERCENT,     // %

    // Special
    SEMICOLON,   // ;
    END_OF_INPUT,
    UNKNOWN,
};

struct Token {
    TokenKind   kind;
    std::string text;     // raw text (for IDENT)
    int64_t     intVal;   // parsed value (for INT_LIT)
    double      floatVal; // parsed value (for FLOAT_LIT)
    std::string strVal;   // raw string content (for STR_LIT)

    Token(TokenKind k, std::string t = "", int64_t v = 0, double fv = 0.0)
        : kind(k), text(std::move(t)), intVal(v), floatVal(fv) {}
};

#include <vector>

// Tokenize a SQL string into a flat token vector.
std::vector<Token> tokenize(const std::string& sql);
