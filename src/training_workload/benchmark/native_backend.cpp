 
#include "backend.hpp"
#include "native_lower.hpp"
#include "production.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <set>

namespace {
using namespace workload_native;
class Native final:public bench::Backend {
    Json config_;
    std::unique_ptr<mobile_ft::Backend> engine_;
    std::map<std::string,Job> jobs_;
    std::map<std::string,std::shared_ptr<Allocation>> banks_;
    std::map<std::string,std::vector<bench::Route>> prepared_;
    ResidentWorkload resident_;
    bool diagnostics_ready_ = false;
public:
    Native() {
        auto path=std::getenv("WORKLOAD_NATIVE_CONFIG");
        require(path,"set WORKLOAD_NATIVE_CONFIG to the existing device backend config");
        config_=read_json(path);
        engine_=create_backend(config_);
    }
    std::string identity() const override {return engine_->identity();}
    bench::Ready prepare(const Json& manifest) override {
        const bool production=config_.contains("production_layout") || config_.contains("production_assets");
        require(!production || (config_.contains("production_layout") && config_.contains("production_assets")),
                "production_layout and production_assets must be supplied together");
        for(const auto& [id,spec]:manifest.at("kernels").items()) {
            if (spec.value("dispatch",std::string())=="alias_only") continue;
            Job job;
            if(!lower(id,spec,job))continue;
            job.routes=job_routes(*engine_,job,config_);
            if(job.routes.empty())continue;
            if (production) {
                const auto pus=config_.value("enabled_pus",std::vector<std::string>{"cpu","gpu","npu"});
                auto preferred=std::min_element(job.routes.begin(),job.routes.end(),[&](const Json& a,const Json& b) {
                    return std::find(pus.begin(),pus.end(),a.at("pu").get<std::string>()) <
                           std::find(pus.begin(),pus.end(),b.at("pu").get<std::string>());
                });
                job.routes={*preferred};
            }
            jobs_[id]=std::move(job);
        }
        if (!production) {
            prepare_diagnostics();
            bench::Ready ready;
            for (const auto& [id,job]:jobs_)
                for (const auto& route:job.routes)
                    if (route.value("prepared_qnn_graph",false))
                        ready.graph_ids.push_back(id+"|"+route.at("route").get<std::string>());
            return ready;
        }
        resident_=prepare_resident(*engine_,manifest,read_json(config_.at("production_layout").get<std::string>()),
                                   config_,config_.at("production_assets").get<std::string>(),jobs_);
        return resident_.ready;
    }
    void prepare_diagnostics() {
        std::map<std::string,Bytes> sizes;
        for (const auto& [id,job]:jobs_)
            for (const auto& [key,t]:job.trace.tensors)
                sizes[t.storage]=std::max(sizes[t.storage],t.storage_bytes);
        for(const auto& [storage,bytes]:sizes){
            auto a=allocate(align_up(bytes),config_);
            std::memset(a->data,0x24,a->size);
            banks_[storage]=std::move(a);
        }
        for(auto& [id,job]:jobs_) {
            for(auto& [key,t]:job.trace.tensors)job.views[key]={t,banks_.at(t.storage),0};
             
            const auto& op = job.trace.ops.front();
            if (op.name == "embedding" || op.name == "step_increment" || op.name == "adamw_" ||
                op.name == "shifted_cross_entropy_inplace") {
                const auto input = op.name == "embedding" ? 1 : op.name == "adamw_" ? 4 : 0;
                const auto& tensor = job.trace.tensors.at(op.inputs[input]);
                Bytes bytes = tensor.storage_bytes;
                for (const auto& [key, view] : job.views)
                    if (view.tensor.storage == tensor.storage) bytes = std::max(bytes, view.tensor.storage_bytes);
                auto fixture = allocate(bytes, config_);
                for (auto& [key, view] : job.views) {
                    if (view.tensor.storage == tensor.storage) view.allocation = fixture;
                }
            }
            for(const auto& route:job.routes) {
                auto execute=resident_.kernels.contains(id) ? resident_.kernels.at(id) :
                    prepare_job_route(*engine_,job,route);
                prepared_[id].push_back({route.at("pu"),kernel_label(route),
                    [&job,execute=std::move(execute)]{execute(job.views);}});
            }
        }
        diagnostics_ready_=true;
    }
    std::vector<bench::Route> routes(const std::string& id,const Json&) override {
        if (!diagnostics_ready_) prepare_diagnostics();
        auto it=prepared_.find(id);
        return it==prepared_.end()?std::vector<bench::Route>{}:it->second;
    }
    void release_fixtures() override {
        prepared_.clear();
        jobs_.clear();
        banks_.clear();
        diagnostics_ready_=true;
    }
    ~Native() override {
        if (resident_.ready.production_graphs_resident) engine_->release_bindings();
    }
};
}
extern "C" bench::Backend* workload_backend_v1() {return new Native();}
