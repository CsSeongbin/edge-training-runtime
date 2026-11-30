#include "mobile_ft/core.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
namespace mobile_ft {
std::atomic<bool> cancelled{false};
std::string implementation_identity() {
  return std::string(version) + ":" + MOBILE_FT_BUILD_ID;
}
void require(bool c, const std::string &m) {
  if (!c)
    throw std::runtime_error(m);
}
void check_cancelled() {
  require(!cancelled.load(),
          "CANCELLED: resume from the last completed checkpoint");
}
Bytes checked_add(Bytes a, Bytes b) {
  require(a >= 0 && b >= 0 && a <= INT64_MAX - b, "byte count overflow");
  return a + b;
}
Bytes checked_mul(Bytes a, Bytes b) {
  require(a >= 0 && b >= 0 && (!b || a <= INT64_MAX / b),
          "byte count overflow");
  return a * b;
}
Bytes align_up(Bytes n, Bytes a) {
  require(n >= 0 && a > 0, "invalid alignment");
  return checked_mul(checked_add(n, a - 1) / a, a);
}
std::string read_text(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  require(bool(f), "cannot read " + p.string());
  std::ostringstream s;
  s << f.rdbuf();
  require(!f.bad(), "read failed " + p.string());
  return s.str();
}
Json read_json(const fs::path &p) { return Json::parse(read_text(p)); }
void atomic_write(const fs::path &p, const std::string &text) {
  if (!p.parent_path().empty())
    fs::create_directories(p.parent_path());
  auto tmp = p.string() + ".tmp.XXXXXX";
  std::vector<char> name(tmp.begin(), tmp.end());
  name.push_back(0);
  int fd = mkstemp(name.data());
  require(fd >= 0, "create temporary file: " + p.string());
  try {
    size_t pos = 0;
    while (pos < text.size()) {
      ssize_t n = ::write(fd, text.data() + pos, text.size() - pos);
      if (n < 0 && errno == EINTR)
        continue;
      require(n > 0, "write failed");
      pos += n;
    }
    require(fsync(fd) == 0, "fsync failed");
    require(close(fd) == 0, "close failed");
    fd = -1;
    fs::rename(name.data(), p);
    int dir = open(
        (p.parent_path().empty() ? fs::path(".") : p.parent_path()).c_str(),
        O_RDONLY | O_DIRECTORY);
    if (dir >= 0) {
      fsync(dir);
      close(dir);
    }
  } catch (...) {
    if (fd >= 0)
      close(fd);
    unlink(name.data());
    throw;
  }
}
void write_json(const fs::path &p, const Json &j) {
  atomic_write(p, j.dump(2) + "\n");
}
double median(std::vector<double> v) {
  require(!v.empty(), "empty measurement set");
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2]
                      : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}
int run_subprocess(const std::vector<std::string> &args, const fs::path &log) {
  require(!args.empty(), "empty command");
  std::vector<char *> av;
  for (auto &a : args)
    av.push_back(const_cast<char *>(a.c_str()));
  av.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  if (!log.empty()) {
    fs::create_directories(log.parent_path());
    posix_spawn_file_actions_addopen(&actions, 1, log.c_str(),
                                     O_CREAT | O_TRUNC | O_WRONLY, 0600);
    posix_spawn_file_actions_adddup2(&actions, 1, 2);
  }
  pid_t pid;
  int e = posix_spawnp(&pid, av[0], &actions, nullptr, av.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  require(!e, "cannot execute " + args[0] + ": " + std::strerror(e));
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno == EINTR)
      continue;
    throw std::runtime_error("waitpid failed");
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
}  
