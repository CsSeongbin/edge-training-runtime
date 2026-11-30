#include "backend.hpp"
#include "transfer.hpp"
#include <atomic>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <set>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
using namespace transfer;
using bench::Json;
namespace fs = std::filesystem;

static uint64_t memory_available() {
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream fields(line);
        std::string key, units;
        uint64_t value;
        if (fields >> key >> value >> units && key == "MemAvailable:" && units == "kB")
            return value * 1024;
    }
    throw std::runtime_error("no MemAvailable in /proc/meminfo");
}

 
static uint64_t headroom(const std::string& task="self") {
    uint64_t value = memory_available();
    std::ifstream groups("/proc/"+task+"/cgroup");
    check(groups.good(),"cannot read worker cgroups");
    std::string line;
    while (std::getline(groups, line)) {
        auto colon = line.find(':'), sep = line.find(':', colon+1);
        if (sep == std::string::npos) continue;
        auto ctrls = "," + line.substr(colon+1, sep-colon-1) + ",";
        bool v2 = ctrls == ",,";
        if (!v2 && ctrls.find(",memory,") == std::string::npos) continue;
        fs::path group = line.substr(sep+1);
        std::ifstream mounts("/proc/self/mountinfo");
        std::string mount;
        while (std::getline(mounts, mount)) {
            auto dash = mount.find(" - ");
            if (dash == std::string::npos) continue;
            std::istringstream type_fields(mount.substr(dash+3)), paths(mount);
            std::string type, dev, opts, a, b, c, root, point;
            type_fields >> type >> dev >> opts;
            if (type != (v2 ? "cgroup2" : "cgroup") ||
                (!v2 && (","+opts+",").find(",memory,") == std::string::npos)) continue;
            paths >> a >> b >> c >> root >> point;
            auto rel = group.lexically_relative(root);
            if (rel.empty() || *rel.begin() == "..") continue;
            fs::path p = (fs::path(point) / rel).lexically_normal();
            if (p.filename().empty()) p = p.parent_path();
            while (true) {
                std::ifstream limit_file(p / (v2 ? "memory.max" : "memory.limit_in_bytes"));
                std::string limit;
                if (limit_file >> limit && limit != "max") {
                    uint64_t used;
                    std::ifstream current(p / (v2 ? "memory.current" : "memory.usage_in_bytes"));
                    check(bool(current >> used), "unreadable memory cgroup usage");
                    uint64_t cap = std::stoull(limit);
                    value = std::min(value, cap > used ? cap-used : uint64_t(0));
                }
                if (p == point || p == p.root_path()) break;
                p = p.parent_path();
            }
        }
    }
    return value;
}

static std::vector<uint64_t> snapshot() {
    std::vector<uint64_t> values;
    for (int i=0; i<5; ++i) {
        values.push_back(headroom());
        if (i<4) std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    return values;
}

static Json sample(Aio& aio, CopyWorker& worker, Buffers& buffers, DirectFile& file,
                   const Json& cfg, bool write, int trial) {
    size_t payload=cfg.at("payload_bytes"), chunk=cfg.at("memcpy_bytes");
    size_t request=cfg.at(write?"offload_request_bytes":"load_request_bytes");
    unsigned depth=cfg.at(write?"offload_qd":"load_qd");
    check(payload && payload<=buffer_bytes && payload%alignment==0 && chunk &&
          request && request%alignment==0 && depth && depth<=max_depth,"bad transfer geometry");
    auto begin=Clock::now();
    long long copy_ns=0;
    if (write) copy_ns=worker.copy(buffers.staging(),buffers.working(),payload,chunk);
    auto io=aio.transfer(file.fd(),buffers.staging(),(trial%4)*payload,payload,request,depth,write);
    if (!write) copy_ns=worker.copy(buffers.working(),buffers.staging(),payload,chunk);
    return {{"wall_ns",elapsed_ns(begin)},{"storage_ns",io.nanoseconds},{"memcpy_ns",copy_ns},
            {"bytes",payload},{"peak_qd",io.peak_pending}};
}

 
 
class Transfers {
    const Json cfg_;
    int io_core_;
    Aio aio_;
    Buffers buffers_{true};
    CopyWorker worker_;
    DirectFile file_;
public:
    Transfers(const Json& cfg, const std::string& path, int io_core, int copy_core)
      : cfg_(cfg), io_core_(io_core), worker_(copy_core), file_(path,true) {
        for (int i=0;i<4;++i)
            aio_.transfer(file_.fd(),buffers_.staging(),i*tensor_bytes,tensor_bytes,MiB,4,true);
        check_system(fdatasync(file_.fd())==0,"scratch prime");
    }
    Json measure(const std::function<void()>& compute) {
        Json result=Json::object();
        for (bool write : {false,true}) {
            auto& samples=result[write?"offload":"load"]=Json::array();
            for (int trial=0;trial<3;++trial) {
                if (compute) compute();  
                std::promise<void> start;
                auto signal=start.get_future();
                auto io=std::async(std::launch::async,[&] {
                    pin(io_core_);
                    signal.get();
                    return sample(aio_,worker_,buffers_,file_,cfg_,write,trial);
                });
                start.set_value();
                size_t calls=0;
                if (compute) {
                    while (io.wait_for(std::chrono::nanoseconds(0))!=std::future_status::ready) {
                        compute();
                        ++calls;
                    }
                }
                auto row=io.get();
                check(!compute || calls>0,"no overlapping kernel invocation");
                row["concurrent_calls"]=calls;
                samples.push_back(row);
            }
        }
        return result;
    }
};

static std::string device_build() {
#ifdef __ANDROID__
    char text[PROP_VALUE_MAX]{};
    __system_property_get("ro.build.fingerprint",text);
    return text;
#else
    return "linux-host";
#endif
}

 
 
static Json deployed_memory(const std::string& path, const char* deployment) {
    std::ifstream file(path);
    const Json setup=Json::parse(file);
    const auto& roles=setup.at("cdsp_sessions");
    if (deployment) {
        std::ifstream plan_file(deployment);
        const auto plan=Json::parse(plan_file);
        check(plan.at("manifest_id").is_string() && !plan.at("manifest_id").get<std::string>().empty() &&
              plan.at("manifest_id")==setup.at("manifest_id"), "READY workload mismatch");
        const auto& expected=plan.at("session_graphs");
        check(expected.is_object() && !expected.empty() && roles.is_object() &&
              roles.size()==expected.size(),"READY session count mismatch");
        for(const auto& [role, graph_ids]:expected.items()) {
            const auto& worker=roles.at(role);
            auto actual=worker.at("graphs").get<std::set<std::string>>();
            auto wanted=graph_ids.get<std::set<std::string>>();
            check(!wanted.empty() && actual==wanted && actual.size()==worker.at("graphs").size() &&
                  wanted.size()==graph_ids.size() && worker.at("status")=="READY" &&
                  worker.at("buffers").is_array() && !worker.at("buffers").empty(),
                  "READY graph set or imported bindings incomplete");
        }
    } else {
        check(roles.contains("projection-forward") && roles.contains("projection-backward") &&
              roles.contains("vocab-forward") && roles.contains("vocab-backward"),"missing session roles");
        if (!roles.at("projection-forward").value("also_runs_attention",false))
            check(roles.contains("attention-forward") && roles.contains("attention-backward"),
                  "missing attention sessions");
        check(setup.at("prepared_projections").get<int>()>0 && setup.at("prepared_gqa_regions").get<int>()>0,
              "no prepared projection/attention graph set");
    }
    Json samples=Json::array();
    uint64_t budget=UINT64_MAX;
    for(int i=0;i<5;++i) {
        uint64_t available=memory_available();
        std::set<int> pids;
        for(const auto& [role,row]:roles.items()) {
            int pid=row.at("pid");
            check(pid>1 && (deployment || pids.insert(pid).second),"invalid session PID");
            std::string id=std::to_string(pid);
            std::ifstream statfile("/proc/"+id+"/stat");
            std::string statline;
            check(bool(std::getline(statfile,statline)),"READY worker exited");
            std::istringstream stats(statline.substr(statline.rfind(')')+2));
            std::string token;
            for(int field=3;field<=22;++field) check(bool(stats>>token),"invalid worker stat");
            double started=std::stoull(token)/double(sysconf(_SC_CLK_TCK));
            check(started<=setup.at("ready_boottime_ns").get<uint64_t>()/1e9,"READY worker was replaced");
            if(row.contains("status"))check(row.at("status")=="READY","worker did not reach READY");
            if(row.contains("buffers"))for(const auto& buffer:row.at("buffers")){
                auto fd="/proc/"+id+"/fd/"+std::to_string(buffer.at("fd").get<int>());
                struct stat st{};
                check_system(stat(fd.c_str(),&st)==0,"verify READY DMA-BUF");
                const auto& expected=buffer.at("identity");
                check(uint64_t(st.st_dev)==expected.at("dev").get<uint64_t>() &&
                      uint64_t(st.st_ino)==expected.at("inode").get<uint64_t>(),"READY binding changed");
            }
            available=std::min(available,headroom(id));
        }
        samples.push_back(available);
        budget=std::min(budget,available);
        if(i!=4)std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    return {{"device",device_build()},{"ready_boottime_ns",setup.at("ready_boottime_ns")},
            {"ready_headroom_samples_bytes",samples},{"additional_tensor_budget_bytes",budget}};
}

int main(int argc,char** argv) {
    try {
        if((argc==3 || argc==4) && std::string(argv[1])=="--ready-memory") {
            std::cout<<deployed_memory(argv[2],argc==4?argv[3]:nullptr).dump()<<'\n';return 0;
        }
        const std::string_view overlap_option = argc == 7 ? argv[6] : "";
        check(argc == 6 || (argc == 7 && (overlap_option == "--overlap" || overlap_option == "--no-overlap")),
              "usage: workload_bench MANIFEST BACKEND.so|--transfer-only NEW_SCRATCH IO_CORE COPY_CORE [--overlap|--no-overlap]");
        const bool transfer_only = std::string_view(argv[2]) == "--transfer-only";
        const bool with_overlap = !transfer_only && overlap_option != "--no-overlap";
        std::ifstream file(argv[1]);
        auto manifest=Json::parse(file);
        Json result={{"manifest_id",manifest.at("id")},{"device",device_build()},
                     {"transfer_backend",std::string(implementation())},
                     {"transfer_config",manifest.at("transfer")},{"schema",1},{"with_overlap",with_overlap},
                     {"io_core",std::stoi(argv[4])},{"copy_core",std::stoi(argv[5])}};
        result["memory"]["before"]=snapshot();
        std::unique_ptr<void,decltype(&dlclose)> library(nullptr,dlclose);
        std::unique_ptr<bench::Backend> backend;
        if (!transfer_only) {
            library.reset(dlopen(argv[2],RTLD_NOW|RTLD_LOCAL));
            if (!library) throw std::runtime_error(dlerror());
            auto create=reinterpret_cast<bench::Backend*(*)()>(dlsym(library.get(),"workload_backend_v1"));
            check(create,"backend ABI missing");
            backend.reset(create());
            check(bool(backend),"backend initialization failed");
            auto ready=backend->prepare(manifest);
            result["production_graphs_resident"]=ready.production_graphs_resident;
            result["backend"]=backend->identity();
            result["graphs"]=ready.graph_ids;
            result["resident_tensor_bytes"]=ready.resident_tensor_bytes;
            result["memory"]["ready"]=snapshot();
        }
        {
            Transfers xfer(manifest.at("transfer"),argv[3],std::stoi(argv[4]),std::stoi(argv[5]));
            result["idle"]=xfer.measure({});
            if (backend) for (auto& [id,spec]:manifest.at("kernels").items()) {
                auto& rows=result["kernels"][id]=Json::array();
                for (auto& route:backend->routes(id,spec)) {
                    route.execute();
                    Json times=Json::array();
                    for (int i=0;i<3;++i) {
                        auto begin=Clock::now();
                        route.execute();
                        times.push_back(elapsed_ns(begin));
                    }
                    Json row={{"pu",route.pu},{"kernel",route.kernel},{"host_ns",times}};
                    if (with_overlap) row["overlap"]=xfer.measure(route.execute);
                    rows.push_back(std::move(row));
                }
            }
        }  
        if (backend) {
            backend->release_fixtures();
            result["memory"]["after_warmup"]=snapshot();
        }
        std::cout<<result.dump()<<'\n';
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n'; return 1;
    }
}
