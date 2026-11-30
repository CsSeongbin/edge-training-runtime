#include "native_lower.hpp"
#include "train.hpp"
#include "transfer.hpp"
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <thread>
#include <unistd.h>

using namespace workload_native;
using transfer::Clock;
using ns = std::chrono::nanoseconds;

namespace {
constexpr char trailer[] = "TWRUN003";

Json embedded() {
    std::ifstream file("/proc/self/exe", std::ios::binary);
    file.seekg(-16, std::ios::end);
    const auto limit = file.tellg();
    uint64_t size = 0;
    char magic[8]{};
    file.read(reinterpret_cast<char*>(&size), 8);
    file.read(magic, 8);
    require(file.good() && !std::memcmp(magic, trailer, 8) && size && size <= uint64_t(limit),
            "no embedded plan; supply --plan package.json");
    file.seekg(std::streamoff(limit) - std::streamoff(size));
    std::string payload(size, '\0');
    file.read(payload.data(), size);
    require(file.good(), "truncated executable plan");
    return Json::parse(payload);
}

 
 
class Lane {
    std::mutex m;
    std::condition_variable cv;
    std::packaged_task<void()> task;
    std::future<void> done;
    bool stop = false;
    std::thread worker;
public:
    explicit Lane(int core = -1) {
        std::promise<void> ready;
        auto started = ready.get_future();
        worker = std::thread([this,core,ready=std::move(ready)]() mutable {
            try { transfer::pin(core); ready.set_value(); }
            catch (...) { ready.set_exception(std::current_exception()); return; }
            std::unique_lock lock(m);
            for (;;) {
                cv.wait(lock,[&]{return stop || task.valid();});
                if (!task.valid()) return;
                auto next = std::move(task);
                lock.unlock();
                next();
                lock.lock();
            }
        });
        try { started.get(); } catch (...) { worker.join(); throw; }
    }
    ~Lane() {
        { std::lock_guard guard(m); stop = true; }
        cv.notify_one();
        worker.join();
    }
    void launch(std::function<void()> fn) {
        require(!done.valid(), "overlap on serial lane");
        std::lock_guard guard(m);
        task = std::packaged_task<void()>(std::move(fn));
        done = task.get_future();
        cv.notify_one();
    }
    void join() { done.get(); }
    void offset(Clock::time_point target) {
        if (done.valid()) done.wait_until(target);
    }
};

struct BoundTensor {
    Tensor tensor;
    std::string storage;
};

struct BoundCall {
    const PreparedKernel* kernel;
    std::vector<BoundTensor> tensors;
};

struct TransferStage {
    enum Kind { read, write, copy_in, copy_out } kind;
    std::string storage;
    size_t offset;
    size_t bytes;
    bool scratch;

    bool is_storage_io() const { return kind==read || kind==write; }
};

void run(const Json& p, const Json& cfg, const std::string& asset_path,
         const std::string& scratch_path, const std::string& save_path) {
    auto engine=create_backend(cfg);
    require(p.at("backend")==engine->identity(), "measured backend identity mismatch");
    require(p.at("transfer_backend")==std::string(transfer::implementation()),
            "measured transfer backend mismatch");
    std::map<std::string, Job> jobs;
    for (auto& [key, spec] : p.at("kernels").items()) {
        auto& job=jobs[key];
        require(lower(key,spec,job), "no native lowering for "+spec.at("op").get<std::string>());
        job.routes=job_routes(*engine,job,cfg);
    }
    std::map<std::pair<std::string,std::string>, PreparedKernel> prepared;
    std::vector<BoundCall> calls;
    for (const auto& c:p.at("calls")) {
        const auto& job=jobs.at(c.at("key"));
        std::vector<BoundTensor> tensors;
        for (const auto& [id,store]:c.at("buffers").items()) {
            const auto& tensor=job.trace.tensors.at(id);
            require(tensor.extent()<=p.at("stores").at(store).at("size").get<Bytes>(),
                    "view outside backing storage");
            tensors.push_back({tensor,store});
        }
        const auto selected = std::pair(c.at("key").get<std::string>(), c.at("kernel").get<std::string>());
        if (auto found = prepared.find(selected); found != prepared.end()) {
            calls.push_back({&found->second,std::move(tensors)});
            continue;
        }
        const auto& available=job.routes;
        auto it=std::find_if(available.begin(),available.end(),[&](const Json& r) {
            return r.at("pu")==c.at("pu") &&
                kernel_label(r)==c.at("kernel").get<std::string>();
        });
        require(it!=available.end(), "profiled route unavailable at "+c.at("name").get<std::string>());
        auto entry = prepared.emplace(selected, prepare_job_route(*engine,job,*it));
        calls.push_back({&entry.first->second,std::move(tensors)});
    }
    const auto& protocol=p.at("protocol");
    size_t staging_size=p.at("staging"), chunk=protocol.at("memcpy_bytes");
    unsigned rd=protocol.at("load_qd"), wd=protocol.at("offload_qd");
    size_t rr=protocol.at("load_request_bytes"), wr=protocol.at("offload_request_bytes");
    require(staging_size && staging_size%4096==0 && rd && wd && rd<=16 && wd<=16 &&
            rr && wr && !(rr%4096) && !(wr%4096) && chunk, "unsupported transfer geometry");
    const std::map<std::string,TransferStage::Kind> kinds{
        {"read",TransferStage::read},{"write",TransferStage::write},
        {"copy_in",TransferStage::copy_in},{"copy_out",TransferStage::copy_out},
    };
    std::vector<TransferStage> stages;
    for (const auto& t:p.at("transfers")) {
        TransferStage stage{kinds.at(t.at("kind")), t.at("storage"), t.at("offset"),
                            t.at("bytes"), t.at("scratch")};
        require(stage.bytes && stage.bytes<=staging_size, "invalid staging span");
        auto size=p.at("stores").at(stage.storage).at("size").get<Bytes>();
        require(size>0, "invalid transfer storage size");
        if (stage.is_storage_io()) {
            require(stage.offset%4096==0 && stage.bytes%4096==0 &&
                    stage.offset<=size_t(align_up(size)) &&
                    stage.bytes<=size_t(align_up(size))-stage.offset, "invalid Direct I/O extent");
            require(stage.kind!=TransferStage::write || stage.scratch, "write to immutable asset image");
            const auto& offsets=p.at(stage.scratch?"scratch":"assets");
            const auto pos=offsets.at(stage.storage).get<size_t>();
            auto file_size=p.at(stage.scratch?"scratch_bytes":"asset_bytes").get<size_t>();
            require(pos<=file_size && stage.offset<=file_size-pos &&
                    stage.bytes<=file_size-pos-stage.offset && pos%4096==0, "invalid Direct I/O file span");
            stage.offset+=pos;
        } else {
            require(stage.offset<=size_t(size) && stage.bytes<=size_t(size)-stage.offset,
                    "copy outside tensor");
        }
        stages.push_back(std::move(stage));
    }
    std::ifstream assets(asset_path,std::ios::binary|std::ios::ate);
    require(assets.good() && std::streamoff(assets.tellg())==p.at("asset_bytes").get<int64_t>(),
            "asset image size disagrees with layout");
    std::unique_ptr<transfer::DirectFile> direct, scratch;
    std::unique_ptr<transfer::Aio> aio;
    bool any_io=!p.at("transfers").empty();
    if (any_io) {
        direct=std::make_unique<transfer::DirectFile>(asset_path,false);
        aio=std::make_unique<transfer::Aio>();
        if (p.at("scratch_bytes")!=0) {
            scratch=std::make_unique<transfer::DirectFile>(scratch_path,true);
            transfer::check_system(ftruncate(scratch->fd(),p.at("scratch_bytes").get<off_t>())==0,"scratch size");
        }
    }
    auto staging=allocate(staging_size,cfg);
    auto* buf=static_cast<char*>(staging->data);
    std::map<std::string,std::shared_ptr<Allocation>> live;
    uint64_t used=p.at("fixed_unused").get<uint64_t>()+staging->size, peak=used;
    auto reserve=[&](const std::string& s) {
        auto size=p.at("stores").at(s).at("size").get<Bytes>();
        require(!live.contains(s) && used+align_up(size)<=p.at("budget").get<uint64_t>(),
                "allocation exceeds measured tensor budget or has overlapping lifetime: "+s);
        live[s]=allocate(size,cfg);
        used+=live.at(s)->size;
        peak=std::max(peak,used);
    };
    for (auto& e:p.at("events")) if(e.at(2)=="initial") {
        require(e.at(0)==0,"late initial tensor");
        auto s=e.at(3).get<std::string>();
        reserve(s);
        auto len=p.at("stores").at(s).at("size").get<size_t>();
        assets.seekg(p.at("assets").at(s).get<std::streamoff>());
        assets.read(static_cast<char*>(live.at(s)->data),len);
        require(assets.good(),"short initial asset read: "+s);
    }
    size_t executed=0, transfers=0;
    auto affinity=cfg.value("runtime_workers", Json::object());
    transfer::CopyWorker copier(affinity.value("memcpy",-1));
    Lane compute, io(affinity.value("ufs",-1));
    const auto start=Clock::now();
    Clock::time_point anchor=start;
    int64_t anchor_ns=0;
    for (auto& e:p.at("events")) {
        auto kind=e.at(2).get<std::string>();
        if(kind=="initial") continue;
        if(kind=="join_compute") { compute.join(); ++executed; continue; }
        if(kind=="join_transfer") { io.join(); ++transfers; continue; }
        if(kind=="alloc") { reserve(e.at(3)); continue; }
        if(kind=="free") {
            auto s=e.at(3).get<std::string>();
            used-=live.at(s)->size;
            live.erase(s);
            continue;
        }
        size_t i=e.at(3);
        if(kind=="compute") {
            const auto& call=calls.at(i);
            Views views;
            for(const auto& [tensor,storage]:call.tensors)
                views[tensor.id]={tensor,live.at(storage),0};
            anchor=Clock::now(); anchor_ns=e.at(0);
            compute.launch([&,i,views=std::move(views)]() mutable {
                (*calls[i].kernel)(views);
            });
        } else {
            require(kind=="transfer","unknown event "+kind);
            const auto& stage=stages.at(i);
            const auto n=stage.bytes, offset=stage.offset;
            compute.offset(anchor+ns(e.at(0).get<int64_t>()-anchor_ns));
            if(stage.is_storage_io()) {
                const bool writing=stage.kind==TransferStage::write;
                auto file=stage.scratch?scratch.get():direct.get();
                io.launch([&,file,offset,n,writing]{aio->transfer(file->fd(),buf,offset,n,writing?wr:rr,writing?wd:rd,writing);});
            } else {
                const bool in=stage.kind==TransferStage::copy_in;
                auto a=live.at(stage.storage);
                auto ptr=static_cast<char*>(a->data)+offset;
                io.launch([&,ptr,n,in,a] {
                    if(!in && n%4096) std::memset(buf+n,0,4096-n%4096);
                    copier.copy(in?ptr:buf,in?buf:ptr,n,chunk);
                });
            }
        }
    }
    auto wall=transfer::elapsed_ns(start);
    if(!save_path.empty()) {
        require(std::filesystem::create_directory(save_path),"new output directory required");
        for(auto& [s,a]:live) if(p.at("stores").at(s).value("retain",false) && !s.starts_with("@pool/")) {
            std::string filename;
            constexpr char hex[]="0123456789abcdef";
            for(unsigned char c:s){filename+=hex[c>>4];filename+=hex[c&15];}
            std::ofstream f(std::filesystem::path(save_path)/filename,std::ios::binary);
            f.write(static_cast<char*>(a->data),p.at("stores").at(s).at("size").get<size_t>());
            f.close(); require(f.good(),"write retained tensor");
        }
    }
    std::cout<<Json{{"executed_ops",executed},{"transfer_stages",transfers},
                    {"wall_ns",wall},{"tensor_accounting_peak_bytes",peak}}.dump()<<'\n';
}
}
int main(int argc,char** argv) {
    if(argc>1 && std::string(argv[1])=="train") return train_llama(argc-2,argv+2);
    try {
        int i=1;
        if(i<argc && std::string(argv[i])=="--help") {
            std::cout<<"training_workload.runtime/3 (Android arm64)\nworkload_runtime [--plan package.json] --inspect | CONFIG ASSETS NEW_SCRATCH [NEW_OUTPUT_DIR]\n";
            std::cout<<"workload_runtime train --help\n";
            return 0;
        }
        Json plan;
        if(i+1<argc && std::string(argv[i])=="--plan"){plan=read_json(argv[i+1]);i+=2;}
        else plan=embedded();
        require(plan.at("schema")==3, "unknown runtime package schema");
        if(argc-i==1 && std::string(argv[i])=="--inspect") {
            std::cout<<Json{{"calls",plan.at("calls").size()},{"transfers",plan.at("transfers").size()},
                {"manifest_id",plan.at("manifest_id")},{"budget",plan.at("budget")},
                {"transfer_backend",plan.at("transfer_backend")}}.dump()<<'\n';
            return 0;
        }
        require(argc-i==3 || argc-i==4,"see --help");
        run(plan,read_json(argv[i]),argv[i+1],argv[i+2],argc-i==4?argv[i+3]:"");
        return 0;
    } catch(const std::exception& e){std::cerr<<"runtime: "<<e.what()<<'\n';return 1;}
}
