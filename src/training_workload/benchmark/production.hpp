#pragma once
#include "backend.hpp"
#include "native_lower.hpp"
#include <fstream>

namespace workload_native {
struct ResidentWorkload {
    std::map<std::string,std::shared_ptr<Allocation>> allocations;
    std::map<std::string,PreparedKernel> kernels;
    bench::Ready ready;
};

inline ResidentWorkload prepare_resident(Backend& backend, const Json& manifest, const Json& layout,
                                         const Json& config, const std::string& asset_path,
                                         const std::map<std::string,Job>& jobs) {
    require(layout.at("manifest_id")==manifest.at("id"),"production layout belongs to another bundle");
    const auto& specs=manifest.at("kernels");
    const auto& calls=manifest.at("calls");
    const auto& bindings=layout.at("calls");
    const auto& stores=layout.at("stores");
    const auto& assets=layout.at("assets");
    require(calls.is_array() && !calls.empty() && bindings.is_array() && calls.size()==bindings.size() &&
            stores.is_object() && assets.is_object(),"incomplete production bindings");
    std::set<std::string> used, written, initial;
    std::vector<std::string> sequence;
    std::vector<size_t> indices;
    for (size_t i=0; i<calls.size(); ++i) {
        const auto key=calls.at(i).get<std::string>();
        const auto& spec=specs.at(key);
        const auto& views=bindings.at(i);
        require(views.is_object() && views.size()==spec.at("tensors").size(),"incomplete production call binding");
        std::map<std::string,std::string> logical, physical;
        for (const auto& [id,desc]:spec.at("tensors").items()) {
            const auto backing=desc.at("storage").get<std::string>();
            const auto actual=views.at(id).get<std::string>();
            const auto normalized=logical.emplace(backing,actual).first;
            const auto registered=physical.emplace(actual,backing).first;
            require(normalized->second==actual && registered->second==backing,
                    "production binding changes storage aliasing");
        }
        if (spec.value("dispatch",std::string())=="alias_only") continue;
        const auto job=jobs.find(key);
        require(job!=jobs.end() && job->second.routes.size()==1,
                "no prepared production route for "+key+" "+spec.at("op").get<std::string>());
        for (const auto& [id,t]:job->second.trace.tensors) {
            const auto backing=views.at(id).get<std::string>();
            const auto size=stores.at(backing).get<Bytes>();
            require(size>0 && t.extent()<=size,"production tensor exceeds its backing buffer");
            used.insert(backing);
        }
        for (const auto& id:spec.at("inputs")) {
            const auto backing=views.at(id).get<std::string>();
            if (!backing.starts_with("@pool/") && !written.contains(backing))
                initial.insert(backing);
        }
        for (const auto& id:spec.at("outputs"))
            written.insert(views.at(id).get<std::string>());
        indices.push_back(i);
        sequence.push_back(key);
    }
    require(!sequence.empty() && used.size()==stores.size() && initial.size()==assets.size(),
            "production stores or initial assets do not match the workload");
    std::vector<std::pair<Bytes,Bytes>> asset_extents;
    for (const auto& name:initial) {
        const auto offset=assets.at(name).get<Bytes>();
        require(offset>=0 && offset%4096==0,"unaligned production asset");
        asset_extents.emplace_back(offset,checked_add(offset,align_up(stores.at(name).get<Bytes>())));
    }
    std::sort(asset_extents.begin(),asset_extents.end());
    Bytes end=0;
    for (const auto& [lo,hi]:asset_extents) {
        require(lo==end,"production asset spans overlap or leave a gap");
        end=hi;
    }
    require(end==layout.at("asset_bytes").get<Bytes>(),"incorrect production asset length");
    std::ifstream input(asset_path,std::ios::binary|std::ios::ate);
    require(input.good() && std::streamoff(input.tellg())==end,"production asset image size mismatch");
    ResidentWorkload result;
    for (const auto& [name,desc]:stores.items()) {
        const auto size=desc.get<Bytes>();
        auto a=allocate(size,config);
        if (assets.contains(name)) {
            input.seekg(assets.at(name).get<Bytes>());
            input.read(static_cast<char*>(a->data),size);
            require(bool(input),"short production asset read");
        }
        result.ready.resident_tensor_bytes.emplace(name,a->size);
        result.allocations.emplace(name,std::move(a));
    }
    std::vector<std::pair<Operator,Views>> bound;
    for (size_t i=0; i<sequence.size(); ++i) {
        const auto& key=sequence[i];
        const auto& job=jobs.at(key);
        if (!result.kernels.contains(key)) {
            result.kernels.emplace(key,prepare_job_route(backend,job,job.routes.front()));
            result.ready.graph_ids.emplace_back(key+"|"+kernel_label(job.routes.front()));
        }
        Views views;
        for (const auto& [id,t]:job.trace.tensors)
            views.emplace(id, View{t,result.allocations.at(bindings.at(indices[i]).at(id)),0});
        bound.emplace_back(job.trace.ops.front(),std::move(views));
    }
    backend.prepare_bindings(bound);
    for (size_t i=0; i<sequence.size(); ++i)
        result.kernels.at(sequence[i])(bound[i].second);
    result.ready.production_graphs_resident=true;
    return result;
}
}
