#pragma once
// llvm_ptx_backend.hpp - experimental GPU backend scaffold
//
// This file intentionally separates two concerns:
//   1. Verify whether the current Umbra IR is safe to lower to NVPTX.
//   2. Demonstrate the GPU-compatible SQL subset by emitting LLVM-IR-shaped
//      kernel text and PTX-shaped text for simple scan/filter/project queries.
//
// The project does not currently link LLVM.  The generated strings are the
// contract for a future LLVM TargetMachine integration, not a replacement for
// the real NVPTX code generator.

#include "../ir/umbra_ir.hpp"
#include "../sql/sql_ast.hpp"
#include "../sql/sql_catalog.hpp"
#include "../operators/scan_translator.hpp"

#include <ostream>
#include <string>
#include <vector>

struct LlvmPtxCompileResult {
    bool accepted = false;
    std::vector<std::string> reasons;
    std::string llvmIR;
    std::string ptx;
};

class LlvmPtxBackend {
public:
    // Checks whether an already-generated Umbra IR function is GPU-safe.
    // Current SQL-generated IR normally fails this check because it contains
    // host pointers and calls to host C++ trampolines/runtime helpers.
    LlvmPtxCompileResult compileUmbraIR(const IRProgram& program,
                                        const IRFunction& fn) const;

    
};

void printLlvmPtxResult(const LlvmPtxCompileResult& result,
                        std::ostream& out);
