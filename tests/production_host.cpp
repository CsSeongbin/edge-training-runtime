#include "backend.hpp"
#include "mobile_ft/core.hpp"
#include <chrono>
#include <fstream>
#include <iostream>

namespace mobile_ft {
Problem problem_from_json(const Json&) {
    throw std::runtime_error("the production test does not load a full trace");
}
}

int main(int argc, char** argv) {
    try {
        mobile_ft::require(argc==2,"expected a manifest filename");
        std::ifstream file(argv[1]);
        const auto manifest=bench::Json::parse(file);
        std::unique_ptr<bench::Backend> backend(workload_backend_v1());
        const auto ready=backend->prepare(manifest);
        auto measurements=bench::Json::object();
        for (const auto& [key,spec]:manifest.at("kernels").items()) {
            auto routes=backend->routes(key,spec);
            measurements[key]=bench::Json::array();
            if (spec.value("dispatch",std::string())=="alias_only") continue;
            mobile_ft::require(routes.size()==1,"incomplete production profile");
            const auto& route=routes.front();
            auto times=bench::Json::array();
            route.execute();
            for (int i=0;i<3;++i) {
                const auto start=std::chrono::steady_clock::now();
                route.execute();
                const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-start).count();
                times.push_back(std::max(int64_t(1),int64_t(elapsed)));
            }
            measurements[key].push_back({{"pu",route.pu},{"kernel",route.kernel},{"host_ns",times}});
        }
        backend->release_fixtures();
        std::cout<<bench::Json{{"production_graphs_resident",ready.production_graphs_resident},
                              {"graphs",ready.graph_ids},{"resident_tensor_bytes",ready.resident_tensor_bytes},
                              {"kernels",measurements},{"backend",backend->identity()}}.dump()<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
