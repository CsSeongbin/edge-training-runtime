#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

namespace transfer {
using Clock = std::chrono::steady_clock;
inline constexpr size_t KiB = 1024, MiB = 1024 * KiB;
inline constexpr size_t tensor_bytes = 24 * MiB, buffer_bytes = tensor_bytes, alignment = 4096;
inline constexpr unsigned max_depth = 16;

void check(bool ok, std::string_view message);
void check_system(bool ok, const char* operation);
void pin(int core);
long long elapsed_ns(Clock::time_point begin);
std::string_view implementation();

class DirectFile {
    std::string scratch_;
    int fd_;
public:
    DirectFile(const std::string& path, bool write);
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    int fd() const;
};

class Aio {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    struct Stats {
        long long nanoseconds = 0;
        unsigned submit_calls = 0, reap_calls = 0, peak_pending = 0;
    };

    Aio();
    ~Aio();
    Stats transfer(int fd, char* staging, size_t file_offset, size_t bytes,
                   size_t request, unsigned depth, bool write);
};

class CopyWorker {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit CopyWorker(int core);
    ~CopyWorker();
    long long copy(char* destination, const char* source, size_t bytes, size_t chunk, size_t passes = 1);
};

class Buffers {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit Buffers(bool need_working);
    ~Buffers();
    char* staging() const;
    char* working() const;
};
}
