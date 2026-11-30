#include "transfer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <future>
#include <linux/aio_abi.h>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>

namespace transfer {

void check(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

void check_system(bool ok, const char* operation) {
    if (!ok) throw std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}

void pin(int core) {
    if (core == -1) return;
    check(core >= 0 && core < CPU_SETSIZE, "invalid worker affinity");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core, &mask);
    check_system(sched_setaffinity(0, sizeof(mask), &mask) == 0, "worker affinity");
}

long long elapsed_ns(Clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
}

DirectFile::DirectFile(const std::string& path, bool write)
    : scratch_(write ? path : std::string()),
      fd_(open(path.c_str(), O_CLOEXEC | O_DIRECT |
                (write ? O_RDWR | O_CREAT | O_EXCL : O_RDONLY), 0600)) {
    check_system(fd_ >= 0, "open O_DIRECT file");
}

DirectFile::~DirectFile() {
    close(fd_);
    if (!scratch_.empty()) unlink(scratch_.c_str());
}

int DirectFile::fd() const { return fd_; }

struct Buffers::Impl {
    using Allocate = void*(*)(int, unsigned, int);
    using Release = void(*)(void*);
    std::unique_ptr<void, decltype(&dlclose)> rpc{nullptr, dlclose};
    std::unique_ptr<void, Release> working{nullptr, nullptr};
    std::unique_ptr<void, decltype(&free)> staging{nullptr, free};
};

Buffers::Buffers(bool need_working) : impl_(std::make_unique<Impl>()) {
    void* buffer = nullptr;
    check(posix_memalign(&buffer, alignment, buffer_bytes) == 0, "allocate staging");
    impl_->staging.reset(buffer);
    std::mt19937 rng(3159);
    auto* words = static_cast<uint32_t*>(buffer);
    for (size_t i = 0; i < 64 * KiB / sizeof(*words); ++i) words[i] = rng();
    for (size_t i = 64 * KiB; i < buffer_bytes; i += 64 * KiB)
        std::memcpy(staging() + i, staging(), 64 * KiB);
    if (!need_working) return;
    impl_->rpc.reset(dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL));
    check(bool(impl_->rpc), "load libcdsprpc");
    const auto allocate = reinterpret_cast<Impl::Allocate>(dlsym(impl_->rpc.get(), "rpcmem_alloc"));
    const auto release = reinterpret_cast<Impl::Release>(dlsym(impl_->rpc.get(), "rpcmem_free"));
    check(allocate && release, "load rpcmem functions");
    impl_->working = {allocate(25, 0, buffer_bytes), release};
    check(bool(impl_->working), "allocate working buffer");
    std::memcpy(working(), staging(), buffer_bytes);
}

Buffers::~Buffers() = default;
char* Buffers::staging() const { return static_cast<char*>(impl_->staging.get()); }
char* Buffers::working() const { return static_cast<char*>(impl_->working.get()); }

#ifndef WORKLOAD_OPTIMIZED_TRANSFER
std::string_view implementation() { return "direct-aio-batches-v1"; }

struct Aio::Impl {
    aio_context_t context = 0;
    Impl() { check_system(syscall(SYS_io_setup, max_depth, &context) == 0, "io_setup"); }
    ~Impl() { syscall(SYS_io_destroy, context); }
};

Aio::Aio() : impl_(std::make_unique<Impl>()) {}
Aio::~Aio() = default;

Aio::Stats Aio::transfer(int fd, char* staging, size_t file_offset, size_t bytes,
                         size_t request, unsigned depth, bool write) {
    std::array<iocb, max_depth> blocks{};
    std::array<iocb*, max_depth> submissions{};
    std::array<io_event, max_depth> events{};
    Stats stats;
    const auto begin = Clock::now();
    for (size_t offset = 0; offset < bytes;) {
        unsigned count = 0;
        for (auto next = offset; count < depth && next < bytes; ++count) {
            auto& block = blocks[count];
            block = {};
            block.aio_data = count;
            block.aio_lio_opcode = write ? IOCB_CMD_PWRITE : IOCB_CMD_PREAD;
            block.aio_fildes = fd;
            block.aio_buf = reinterpret_cast<uintptr_t>(staging + next);
            block.aio_offset = file_offset + next;
            block.aio_nbytes = std::min(request, bytes - next);
            next += block.aio_nbytes;
            submissions[count] = &block;
        }
        long accepted;
        do { accepted = syscall(SYS_io_submit, impl_->context, long(count), submissions.data()); }
        while (accepted < 0 && errno == EINTR);
        check_system(accepted > 0 && accepted <= count, "io_submit");
        ++stats.submit_calls;
        stats.peak_pending = std::max(stats.peak_pending, static_cast<unsigned>(accepted));
        for (long i = 0; i < accepted; ++i) offset += blocks[i].aio_nbytes;
        bool complete = true;
        for (long left = accepted; left > 0;) {
            long received;
            do { received = syscall(SYS_io_getevents, impl_->context, 1L, left, events.data(), nullptr); }
            while (received < 0 && errno == EINTR);
            check_system(received > 0 && received <= left, "io_getevents");
            ++stats.reap_calls;
            for (long i = 0; i < received; ++i) {
                const auto& e = events[i];
                complete &= e.data < static_cast<uint64_t>(accepted) && e.res2 == 0 &&
                            e.res == static_cast<int64_t>(blocks[e.data].aio_nbytes);
            }
            left -= received;
        }
        check(complete, "short or failed Direct I/O request");
    }
    stats.nanoseconds = elapsed_ns(begin);
    return stats;
}

struct CopyWorker::Impl {
    int core;
};

CopyWorker::CopyWorker(int core) : impl_(std::make_unique<Impl>(Impl{core})) {}
CopyWorker::~CopyWorker() = default;

long long CopyWorker::copy(char* destination, const char* source, size_t bytes,
                           size_t chunk, size_t passes) {
    return std::async(std::launch::async, [=, core = impl_->core] {
        pin(core);
        const auto begin = Clock::now();
        for (size_t pass = 0; pass < passes; ++pass)
            for (size_t offset = 0; offset < bytes; offset += chunk)
                std::memcpy(destination + offset, source + offset, std::min(chunk, bytes - offset));
        return elapsed_ns(begin);
    }).get();
}
#endif
}
