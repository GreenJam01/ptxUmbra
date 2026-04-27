#pragma once
// project_translator.hpp - Projection operator translator
//
// Wraps a child operator and computes derived column expressions (e.g.
// arithmetic over aggregate results) that can't be represented as direct IU
// references.  Each projection maps a new output IU to a lambda that emits
// the expression IR given the current ConsumerScope.

#include "operator_base.hpp"
#include <functional>

class ProjectTranslator : public OperatorTranslator {
    OperatorTranslator* child;
    OperatorTranslator* parent = nullptr;

public:
    // A single projection: output IU + expression emitter
    struct Proj {
        IU*                                   outputIU;
        std::function<SQLValue(ConsumerScope&)> emit;
    };

    std::vector<Proj> projections;

    ProjectTranslator(CompilationContext& ctx,
                      OperatorTranslator* child,
                      std::vector<Proj> projs)
        : OperatorTranslator(ctx), child(child), projections(std::move(projs)) {}

    OperatorTranslator* childOp() const { return child; }

    void produce(OperatorTranslator* par) override {
        parent = par;
        child->produce(this);
    }

    void consume(ConsumerScope& scope, OperatorTranslator* /*child*/) override {
        // Evaluate each derived expression and bind the result to its IU
        for (auto& p : projections)
            scope.bind(p.outputIU, p.emit(scope));
        parent->consume(scope, this);
    }
};
