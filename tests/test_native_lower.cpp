#include "native_lower.hpp"
#include <cassert>
#include <cstdint>
#include <stdexcept>

using namespace workload_native;

namespace mobile_ft {
Problem problem_from_json(const Json&) {
    throw std::runtime_error("the lowering test does not load a full trace");
}
}

Json tensor(const std::string& storage, const std::string& dtype, const std::vector<Bytes>& shape,
            Bytes offset = 0) {
    return {{"storage", storage}, {"dtype", dtype}, {"shape", shape}, {"offset", offset}};
}

class CpuFixture final : public Backend {
    std::string identity() const override { return "test"; }
    Json routes(const Trace&, const Operator&) override { throw std::runtime_error("unexpected route"); }
    PreparedKernel prepare_route(const Trace&, const Operator&, const Json&) override {
        throw std::runtime_error("unexpected backend call");
    }
};

int main() {
    Json transpose{{"op", "transpose_copy"}, {"inputs", {"T0"}}, {"outputs", {"T1"}},
                   {"tensors", {{"T0", tensor("S0", "float16", {2, 3}, 4)},
                                {"T1", tensor("S1", "float16", {3, 2})}}}};
    Job copy;
    assert(lower("transpose", transpose, copy));
    const auto& transposed = copy.trace.tensors.at("T0");
    assert(copy.trace.ops.front().name == "clone");
    assert((transposed.shape == std::vector<Bytes>{3, 2}));
    assert((transposed.strides == std::vector<Bytes>{1, 3}));
    assert(transposed.offset == 8 && transposed.extent() == 20);
    auto aliased = transpose;
    aliased["tensors"]["T1"]["storage"] = "S0";
    Job invalid;
    assert(!lower("aliased", aliased, invalid));

    Json embedding{{"op", "aten.embedding.default"}, {"inputs", {"T0", "T1"}}, {"outputs", {"T2"}},
                   {"tensors", {{"T0", tensor("S0", "float16", {5, 4})},
                                {"T1", tensor("S1", "int64", {1, 3})},
                                {"T2", tensor("S2", "float16", {1, 3, 4})}}}};
    Job gather;
    assert(lower("embedding", embedding, gather));
    assert(gather.trace.ops.front().name == "embedding");
    assert(gather.trace.ops.front().inputs.at(1) == "T1");
    embedding["tensors"]["T1"]["dtype"] = "float32";
    Job nonintegral;
    assert(!lower("nonintegral", embedding, nonintegral));

    Json spec{{"op", "step_increment"}, {"inputs", {"T0"}}, {"outputs", {"T0"}},
              {"tensors", {{"T0", tensor("S0", "int64", {})}}}};
    Job step;
    assert(lower("step", spec, step));
    CpuFixture backend;
    assert(job_routes(backend, step, Json{{"enabled_pus", {"npu"}}}).empty());
    const auto routes = job_routes(backend, step, Json::object());
    assert(routes.size() == 1);
    auto increment = prepare_job_route(backend, step, routes.front());
    auto allocation = std::make_shared<Allocation>();
    int64_t value = int64_t{1} << 53;
    allocation->data = &value;
    allocation->size = sizeof(value);
    Views views{{"T0", {step.trace.tensors.at("T0"), allocation, 0}}};
    increment(views);
    assert(value == (int64_t{1} << 53) + 1);
    value = std::numeric_limits<int64_t>::max();
    try {
        increment(views);
        assert(false);
    } catch (const std::runtime_error&) {
        assert(value == std::numeric_limits<int64_t>::max());
    }
}
