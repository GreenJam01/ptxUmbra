// scan_translator.cpp
#include "scan_translator.hpp"
#include <stdexcept>

ScanTranslator::ScanTranslator(CompilationContext& ctx,
                                const InMemoryTable* tbl)
    : OperatorTranslator(ctx), table(tbl) {
    // Create one IU per column
    for (size_t i = 0; i < tbl->columnNames.size(); ++i) {
        IU* iu = ctx.createIU(tbl->name + "." + tbl->columnNames[i],
                               tbl->columnTypes[i]);
        colIUs.push_back(iu);
        outputIUs.push_back(iu);
    }
}

IU* ScanTranslator::getIU(const std::string& colName) const {
    for (IU* iu : colIUs) {
        // IU name is "table.col"
        std::string suffix = "." + colName;
        if (iu->name.size() >= suffix.size() &&
            iu->name.substr(iu->name.size() - suffix.size()) == suffix)
            return iu;
    }
    throw std::runtime_error("Column not found: " + colName);
}

void ScanTranslator::produce(OperatorTranslator* parent) {
    CodegenContext& cg = ctx->codegen;
    IRProgram& prog    = ctx->program;

    // Constants
    IRValueRef numRows = IRProgram::paramRef(prog.currentFnIdx, 2);

    // Thread ID mapping
    IRValueRef tid = prog.addThreadId();

    // Setup blocks
    uint32_t bodyBlk   = prog.addBlock(table->name + "_scan_body");
    uint32_t exitBlk   = prog.addBlock(table->name + "_scan_exit");

    // Check tid < numRows
    IRValueRef cond = prog.addBinary(Opcode::CmpLt, IRType::Bool, tid, numRows);
    prog.addCondBranch(cond, bodyBlk, exitBlk);

    prog.setInsertionPoint(prog.currentFnIdx, bodyBlk);

    ConsumerScope scope;

    IRValueRef inputColsArray = IRProgram::paramRef(prog.currentFnIdx, 0);

    for (size_t col = 0; col < colIUs.size(); ++col) {
        IRValueRef colPtrIndex = prog.addConstInt(col * 8, IRType::Int64);
        IRValueRef colPtrPtr = prog.addGEP(inputColsArray, colPtrIndex);
        IRValueRef colPtr = prog.addLoad(IRType::Ptr, colPtrPtr);
        
        IRValueRef offset = prog.addBinary(Opcode::Mul, IRType::Int64, tid, prog.addConstInt(8, IRType::Int64));
        IRValueRef valPtr = prog.addGEP(colPtr, offset);
        IRValueRef val = prog.addLoad(IRType::Int64, valPtr);

        SQLType stype = table->columnTypes[col];
        scope.bind(colIUs[col],
                   makeNonNullSQLValue(val, stype, cg));
    }

    if (parent) {
        parent->consume(scope, this);
    }

    prog.addBranch(exitBlk);

    prog.setInsertionPoint(prog.currentFnIdx, exitBlk);
}
