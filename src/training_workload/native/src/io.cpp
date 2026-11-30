#include "mobile_ft/core.hpp"
#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

namespace mobile_ft {
void Allocation::before_free(std::function<void()> callback) {
  std::lock_guard lock(cleanup_mutex);
  cleanup_callbacks.push_back(std::move(callback));
}
Allocation::~Allocation() {
   
   
  for (auto &callback : cleanup_callbacks) {
    try { callback(); } catch (...) {}
  }
  if (data && deleter)
    deleter(data);
}
std::shared_ptr<Allocation> allocate(Bytes bytes, const Json &config) {
  require(bytes > 0, "cannot allocate empty buffer");
  auto a = std::make_shared<Allocation>();
  a->size = align_up(bytes);
  if (config.value("memory_backend", std::string("host_test")) == "rpcmem") {
    auto path = config.value("rpcmem_library", std::string("libcdsprpc.so"));
    void *lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    require(lib, "RPCMem library unavailable: " + path);
    auto alloc = reinterpret_cast<void *(*)(int, unsigned, int)>(
        dlsym(lib, "rpcmem_alloc"));
    auto free = reinterpret_cast<void (*)(void *)>(dlsym(lib, "rpcmem_free"));
    auto fd = reinterpret_cast<int (*)(void *)>(dlsym(lib, "rpcmem_to_fd"));
    if (!alloc || !free || !fd || a->size > INT32_MAX) {
      dlclose(lib);
      throw std::runtime_error("RPCMem ABI or allocation limit");
    }
     
     
     
    require(config.value("rpcmem_flags", 0u) == 0u,
            "cached RPCMem mapping is not supported by this backend");
    a->data = alloc(25, 0, int(a->size));
    if (!a->data) {
      dlclose(lib);
      throw std::runtime_error("RPCMem allocation failed");
    }
    a->deleter = [lib, free](void *p) {
      free(p);
      dlclose(lib);
    };
    a->fd = fd(a->data);
    require(a->fd >= 0 && uintptr_t(a->data) % 4096 == 0,
            "invalid RPCMem shared allocation");
  } else {
    require(config.value("execution_mode", "") == "host_test",
            "ordinary memory is restricted to explicitly labeled host tests");
    void *data = nullptr;
    require(posix_memalign(&data, 4096, a->size) == 0, "allocation failed");
    a->data = data;
    a->deleter = [](void *p) { std::free(p); };
  }
  std::memset(a->data, 0, a->size);
  return a;
}
}
