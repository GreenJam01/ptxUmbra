#pragma once
// sql_value.hpp - Layer 4 of Tidy Tuples: SQL Values
//
// Wraps a codegen value with NULL-semantics.
// "A SQLValue consists of a NULL indicator, the value, and a SQL type specifier."

#include "codegen_types.hpp"
#include <cstring>
#include <cstdint>

enum class SQLType {
    Integer,  // 32-bit
    BigInt,   // 64-bit
    Double,
    Varchar,  // simplified: stored as hash for POC
    Bool,
};

inline const char* sqlTypeName(SQLType t) {
    switch (t) {
        case SQLType::Integer: return "INTEGER";
        case SQLType::BigInt:  return "BIGINT";
        case SQLType::Double:  return "DOUBLE";
        case SQLType::Varchar: return "VARCHAR";
        case SQLType::Bool:    return "BOOL";
    }
    return "?";
}

inline IRType sqlTypeToIR(SQLType t) {
    switch (t) {
        case SQLType::Integer: return IRType::Int64;
        case SQLType::BigInt:  return IRType::Int64;
        case SQLType::Double:  return IRType::Int64;   // stored as bitcast int64
        case SQLType::Varchar: return IRType::UInt64;  // stored as hash
        case SQLType::Bool:    return IRType::Bool;
    }
    return IRType::Int64;
}

// ─── Runtime helpers for float arithmetic ────────────────────────────────────
// Float values are stored as bitcast int64_t (IEEE-754 double).
// These are called via IRProgram::addCall() from generated code.
namespace SQLRuntime {
    inline double   i64_to_f64(int64_t v) { double d; std::memcpy(&d, &v, 8); return d; }
    inline int64_t  f64_to_i64(double d)  { int64_t v; std::memcpy(&v, &d, 8); return v; }

    // ALL functions are `inline` (not `static`) so every translation unit that
    // includes this header shares the SAME function address after linking.
    // Using `static` would give each TU its own private copy at a different
    // address, breaking the pointer-comparison in llvm_ptx_backend.cpp.
    inline int64_t fadd(int64_t a, int64_t b) { return f64_to_i64(i64_to_f64(a) + i64_to_f64(b)); }
    inline int64_t fsub(int64_t a, int64_t b) { return f64_to_i64(i64_to_f64(a) - i64_to_f64(b)); }
    inline int64_t fmul(int64_t a, int64_t b) { return f64_to_i64(i64_to_f64(a) * i64_to_f64(b)); }
    inline int64_t fdiv(int64_t a, int64_t b) {
        double db = i64_to_f64(b);
        return db != 0.0 ? f64_to_i64(i64_to_f64(a) / db) : 0;
    }
    inline int64_t fneg(int64_t a) { return f64_to_i64(-i64_to_f64(a)); }
    inline int64_t flt(int64_t a, int64_t b)  { return i64_to_f64(a) <  i64_to_f64(b) ? 1 : 0; }
    inline int64_t fle(int64_t a, int64_t b)  { return i64_to_f64(a) <= i64_to_f64(b) ? 1 : 0; }
    inline int64_t fgt(int64_t a, int64_t b)  { return i64_to_f64(a) >  i64_to_f64(b) ? 1 : 0; }
    inline int64_t fge(int64_t a, int64_t b)  { return i64_to_f64(a) >= i64_to_f64(b) ? 1 : 0; }
    inline int64_t feq(int64_t a, int64_t b)  { return i64_to_f64(a) == i64_to_f64(b) ? 1 : 0; }
    inline int64_t fne(int64_t a, int64_t b)  { return i64_to_f64(a) != i64_to_f64(b) ? 1 : 0; }
    inline int64_t idiv(int64_t a, int64_t b) { return b != 0 ? a / b : 0; }
    inline int64_t imod(int64_t a, int64_t b) { return b != 0 ? a % b : 0; }
    inline int64_t ineg(int64_t a) { return -a; }
    inline int64_t itof(int64_t a) {
        double d = static_cast<double>(a);
        int64_t bits;
        std::memcpy(&bits, &d, sizeof(bits));
        return bits;
    }
}

// ─── SQLValue ─────────────────────────────────────────────────────────────────
struct SQLValue {
    IRValueRef valueRef;  // The actual value (IR value reference)
    IRValueRef nullRef;   // Bool: true = IS NULL (NullRef means definitely not null)
    SQLType    sqlType;
    CodegenContext* ctx;

    bool isNullable() const { return nullRef != NullRef; }

    // Get as Int64 wrapper (for use in comparisons etc.)
    Int64 asInt64() const { return {valueRef, ctx}; }
    UInt64 asUInt64() const { return {valueRef, ctx}; }
    Bool   asBool() const  { return {valueRef, ctx}; }

    // Ensure value is float bits (converts integer to double bits if needed).
    // Must only be called when emitting float operations.
    IRValueRef asFloatBits() const {
        if (sqlType == SQLType::Double) return valueRef;
        return ctx->prog.addCall(IRType::Int64,
            reinterpret_cast<uint64_t>(SQLRuntime::itof), {valueRef});
    }

    // NULL propagation: result is NULL if either operand is NULL
    SQLValue propagateNull(IRValueRef resultRef, SQLType rtype) const;
    static SQLValue propagateNull2(const SQLValue& a, const SQLValue& b,
                                   IRValueRef resultRef, SQLType rtype);

    // ── Arithmetic ─────────────────────────────────────────────────────────
    SQLValue add(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        SQLType rtype = isFloat ? SQLType::Double : sqlType;
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fadd),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::Add, IRType::Int64, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, rtype);
    }

    SQLValue sub(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        SQLType rtype = isFloat ? SQLType::Double : sqlType;
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fsub),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::Sub, IRType::Int64, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, rtype);
    }

    SQLValue mul(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        SQLType rtype = isFloat ? SQLType::Double : sqlType;
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fmul),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::Mul, IRType::Int64, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, rtype);
    }

    SQLValue div(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        SQLType rtype = isFloat ? SQLType::Double : sqlType;
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fdiv),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::idiv),
                {valueRef, other.valueRef});
        }
        return propagateNull2(*this, other, r, rtype);
    }

    SQLValue mod(const SQLValue& other) const {
        IRValueRef r = ctx->prog.addCall(IRType::Int64,
            reinterpret_cast<uint64_t>(SQLRuntime::imod),
            {valueRef, other.valueRef});
        return propagateNull2(*this, other, r, sqlType);
    }

    SQLValue neg() const {
        bool isFloat = (sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fneg),
                {valueRef});
        } else {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::ineg),
                {valueRef});
        }
        return propagateNull(r, sqlType);
    }

    // ── Comparisons (return Bool SQLValue) ────────────────────────────────
    SQLValue eq(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::feq),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::CmpEq, IRType::Bool, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, SQLType::Bool);
    }

    SQLValue ne(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fne),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::CmpNe, IRType::Bool, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, SQLType::Bool);
    }

    SQLValue lt(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::flt),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::CmpLt, IRType::Bool, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, SQLType::Bool);
    }

    SQLValue gt(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fgt),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::CmpGt, IRType::Bool, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, SQLType::Bool);
    }

    SQLValue le(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fle),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::CmpLe, IRType::Bool, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, SQLType::Bool);
    }

    SQLValue ge(const SQLValue& other) const {
        bool isFloat = (sqlType == SQLType::Double || other.sqlType == SQLType::Double);
        IRValueRef r;
        if (isFloat) {
            r = ctx->prog.addCall(IRType::Int64,
                reinterpret_cast<uint64_t>(SQLRuntime::fge),
                {asFloatBits(), other.asFloatBits()});
        } else {
            r = ctx->emitBinary(Opcode::CmpGe, IRType::Bool, valueRef, other.valueRef);
        }
        return propagateNull2(*this, other, r, SQLType::Bool);
    }

    // ── NULL handling ──────────────────────────────────────────────────────
    SQLValue isNull() const {
        if (!isNullable()) {
            // Definitely not null: emit false constant
            IRValueRef falseRef = ctx->emitConstBool(false);
            return {falseRef, NullRef, SQLType::Bool, ctx};
        }
        return {nullRef, NullRef, SQLType::Bool, ctx};
    }

    SQLValue isNotNull() const {
        auto n = isNull();
        IRValueRef r = ctx->emitUnary(Opcode::LNot, IRType::Bool, n.valueRef);
        return {r, NullRef, SQLType::Bool, ctx};
    }
};

inline SQLValue SQLValue::propagateNull(IRValueRef resultRef,
                                         SQLType rtype) const {
    return {resultRef, nullRef, rtype, ctx};
}

inline SQLValue SQLValue::propagateNull2(const SQLValue& a, const SQLValue& b,
                                          IRValueRef resultRef, SQLType rtype) {
    if (!a.isNullable() && !b.isNullable()) {
        return {resultRef, NullRef, rtype, a.ctx};
    }
    if (!a.isNullable()) {
        return {resultRef, b.nullRef, rtype, a.ctx};
    }
    if (!b.isNullable()) {
        return {resultRef, a.nullRef, rtype, a.ctx};
    }
    // Both nullable: result is null if either is null
    IRValueRef combinedNull = a.ctx->emitBinary(Opcode::LOr, IRType::Bool,
                                                  a.nullRef, b.nullRef);
    return {resultRef, combinedNull, rtype, a.ctx};
}

// ─── Factories ────────────────────────────────────────────────────────────────

inline SQLValue makeIntSQLValue(CodegenContext& ctx, int64_t val) {
    IRValueRef r = ctx.emitConstInt(val, IRType::Int64);
    return {r, NullRef, SQLType::Integer, &ctx};
}

inline SQLValue makeBigIntSQLValue(CodegenContext& ctx, int64_t val) {
    IRValueRef r = ctx.emitConstInt(val, IRType::Int64);
    return {r, NullRef, SQLType::BigInt, &ctx};
}

inline SQLValue makeDoubleSQLValue(CodegenContext& ctx, double val) {
    int64_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    IRValueRef r = ctx.emitConstInt(bits, IRType::Int64);
    return {r, NullRef, SQLType::Double, &ctx};
}

inline SQLValue makeNonNullSQLValue(IRValueRef valueRef, SQLType t,
                                     CodegenContext& ctx) {
    return {valueRef, NullRef, t, &ctx};
}

inline SQLValue makeNullableSQLValue(IRValueRef valueRef, IRValueRef nullRef,
                                      SQLType t, CodegenContext& ctx) {
    return {valueRef, nullRef, t, &ctx};
}

