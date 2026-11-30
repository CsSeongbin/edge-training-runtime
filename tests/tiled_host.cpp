#include "native_lower.hpp"
#include <fstream>
#include <iostream>

using namespace workload_native;

namespace mobile_ft {
Problem problem_from_json(const Json&) {
    throw std::runtime_error("the tile test does not load a full trace");
}
}

class CpuFixture final : public Backend {
    std::string identity() const override { return "host-tile"; }
    Json routes(const Trace&, const Operator&) override { throw std::runtime_error("unexpected route"); }
    PreparedKernel prepare_route(const Trace&, const Operator&, const Json&) override {
        throw std::runtime_error("unexpected backend call");
    }
};

int main(int argc, char** argv) {
    try {
        require(argc==4,"expected fixture.json, input.bin, and output.bin");
        std::ifstream config(argv[1]), in(argv[2],std::ios::binary);
        const auto fixture=Json::parse(config);
        std::map<std::string,std::shared_ptr<Allocation>> buffers;
        for (const auto& [id,desc]:fixture.at("buffers").items()) {
            const auto size=desc.get<Bytes>();
            auto allocation=std::make_shared<Allocation>();
            allocation->size=size;
            allocation->data=new char[size]{};
            allocation->deleter=[](void* p) { delete[] static_cast<char*>(p); };
            in.read(static_cast<char*>(allocation->data),size);
            require(bool(in),"short tile fixture");
            buffers.emplace(id,std::move(allocation));
        }
        CpuFixture backend;
        for (const auto& cmd:fixture.at("calls")) {
            Job job;
            const auto& spec=cmd.at("spec");
            require(lower("fixture",spec,job),"no tile lowering for "+spec.at("op").get<std::string>());
            const auto routes=job_routes(backend,job,Json::object());
            require(routes.size()==1,"expected one tile route");
            Views views;
            for (const auto& [id,t]:job.trace.tensors) views[id]={t,buffers.at(cmd.at("bindings").at(id)),0};
            prepare_job_route(backend,job,routes.front())(views);
        }
        std::ofstream out(argv[3],std::ios::binary);
        for (const auto& [id,b]:buffers)
            out.write(static_cast<const char*>(b->data),b->size);
        out.close();
        require(bool(out),"cannot write tile results");
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
