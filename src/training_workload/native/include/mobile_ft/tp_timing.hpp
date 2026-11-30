#pragma once

#include "mobile_ft/core.hpp"
#include <chrono>

namespace mobile_ft {
namespace tp_timing {
using Stamp = int64_t;
inline Stamp now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct CpuWorker {
    Stamp submit=0,start=0,packing_end=0,finish=0;
    Bytes first=0,last=0;
};
struct GpuStage {
    Stamp enqueue_begin=0,enqueue_end=0;
    Stamp completion_observed=0;
    std::array<uint64_t,4> event{};
    bool valid=false;
};
struct Gpu {
    Stamp dispatch_begin=0,dispatch_end=0,finish_begin=0,finish_end=0;
    std::vector<GpuStage> stages;
    size_t count=0;
};
inline thread_local Gpu* gpu_sink=nullptr;
struct GpuScope {
    Gpu* previous;
    explicit GpuScope(Gpu* sink) : previous(gpu_sink) {
        gpu_sink=sink;
        if(sink)sink->dispatch_begin=now();
    }
    ~GpuScope() {
        if(gpu_sink)gpu_sink->dispatch_end=now();
        gpu_sink=previous;
    }
};

struct Sample {
    Stamp start=0,cpu_submit=0,cpu_begin=0,cpu_finish=0,gpu_submit=0,
          npu_submit=0,npu_begin=0,npu_finish=0,join_begin=0,join_end=0;
    std::array<CpuWorker,4> workers{};
    Gpu gpu;
    Json json() const {
        const auto us=[&](Stamp t){return t?Json(double(t-start)/1000.0):Json();};
        Json cpus=Json::array(),gpus=Json::array();
        const int cores[]={7,0,1,2};
        for(size_t i=0;i<workers.size();++i) {
            const auto& worker=workers[i];
            if(worker.start)cpus.push_back({{"core",cores[i]},{"first_row",worker.first},
                {"end_row",worker.last},{"submit_us",us(worker.submit)},{"start_us",us(worker.start)},
                {"packing_end_us",us(worker.packing_end)},{"finish_us",us(worker.finish)}});
        }
        for(size_t i=0;i<gpu.count;++i) {
            const auto& stage=gpu.stages[i];
            Json row={{"enqueue_begin_us",us(stage.enqueue_begin)},{"enqueue_end_us",us(stage.enqueue_end)},
                      {"completion_observed_us",us(stage.completion_observed)},
                      {"event_available",stage.valid}};
            if(stage.valid) {
                row["queued_to_submit_us"]=double(stage.event[1]-stage.event[0])/1000;
                row["submit_to_start_us"]=double(stage.event[2]-stage.event[1])/1000;
                row["start_to_end_us"]=double(stage.event[3]-stage.event[2])/1000;
                row["raw_device_clock_ns"]=stage.event;
            }
            gpus.push_back(std::move(row));
        }
        return {{"raw_host_start_ns",start},{"host_clock","steady_clock"},
            {"cpu_submit_us",us(cpu_submit)},{"cpu_begin_us",us(cpu_begin)},
            {"cpu_finish_us",us(cpu_finish)},{"cpu_workers",cpus},{"gpu_worker_submit_us",us(gpu_submit)},
            {"gpu_dispatch_begin_us",us(gpu.dispatch_begin)},{"gpu_dispatch_end_us",us(gpu.dispatch_end)},
            {"gpu_finish_begin_us",us(gpu.finish_begin)},{"gpu_finish_end_us",us(gpu.finish_end)},
            {"gpu_stages",gpus},{"npu_submit_us",us(npu_submit)},{"npu_begin_us",us(npu_begin)},
            {"npu_finish_us",us(npu_finish)},{"join_begin_us",us(join_begin)},{"join_end_us",us(join_end)}};
    }
};
}  
}  
