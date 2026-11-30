#pragma once
#include "json.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace mobile_ft {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Bytes = int64_t;
inline constexpr const char *version = "mobile-ft-native-v1";
std::string implementation_identity();
extern std::atomic<bool> cancelled;
void require(bool condition, const std::string &message);
Bytes checked_add(Bytes a, Bytes b);
Bytes checked_mul(Bytes a, Bytes b);
Bytes align_up(Bytes bytes, Bytes alignment = 4096);
std::string read_text(const fs::path &path);
Json read_json(const fs::path &path);
void atomic_write(const fs::path &path, const std::string &bytes);
void write_json(const fs::path &path, const Json &value);
int run_subprocess(const std::vector<std::string> &argv, const fs::path &log = {});
double median(std::vector<double> values);
void check_cancelled();

struct Tensor {
  std::string id, storage, dtype;
  std::string physical_layout="dense", packed_orientation, source_weight;
  std::vector<int64_t> logical_shape, padding, source_shape;
  Json initialization=Json::object();
  std::vector<int64_t> shape, strides;
  Bytes offset = 0, storage_bytes = 0;
  bool external = false, immutable = false, carried = false;
  bool has_initial_value = false;
  double initial_value = 0;
  Bytes elements() const;
  Bytes itemsize() const;
  Bytes extent() const;
  bool contiguous() const;
};
struct Operator {
  std::string id, name;
  std::vector<std::string> inputs, outputs, writes;
  Json args = Json::object();
  bool metadata = false;
};
struct Segment {
  std::string id, storage;
  Bytes size = 0, lo = 0, hi = 0;
  int birth = 0, death = 0;
  std::vector<int> uses;
  bool mutable_value = true, pinned = false, carried = false, entry = false;
};
struct Trace {
  Json source;
  std::map<std::string, Tensor> tensors;
  std::vector<Operator> ops;
  std::vector<Segment> segments;
};
Json specialize_trace(const Json &source,
                      const Json &parameters = Json::object());
Trace load_trace(const Json &input);
Json trace_report(const Trace &trace);
Json weight_slot_groups(const Trace &trace);
std::string normalize_operator_name(const std::string &name);
bool is_metadata(const std::string &name);
void validate_single_pu(const Json &route);
Json select_single_pu(const Json &candidates);

struct OpCost {
  double duration = 0;
  std::array<double, 2> load{0, 0}, offload{0, 0};
};
struct Problem {
  std::vector<OpCost> ops;
  std::vector<Segment> segments;
  Bytes budget = 0, load_chunk = 1 << 20, offload_chunk = 1 << 20;
  double load_rate = 0, offload_rate = 0;
};
struct Candidate {
  int segment = 0, start = 0, end = 0;
  bool wraps = false, stalled = false;
  double bound = 0;
  int load_floor = -1;
  std::string id(const Problem &problem) const;
};
struct Transfer {
  std::string candidate;
  int segment = 0, lane = 0, launch = 0, start_boundary = 0, deadline = 0;
  double start = 0, done = 0, deadline_time = 0;
};
struct Window {
  int lo = 0, hi = 0;
};
struct Simulation {
  std::vector<double> boundaries;
  std::vector<Transfer> transfers;
  std::vector<std::vector<Window>> resident;
  std::vector<Bytes> live;
  std::map<int, double> stalls;
  double excess = 0, makespan = 0;
  Bytes peak = 0;
  bool converged = false;
  int passes = 0;
};
struct Schedule {
  std::vector<Candidate> committed;
  Simulation simulation;
  std::string status = "INFEASIBLE", reason;
  int rounds = 0;
  bool stall_search_active = false;
  std::set<std::string> blocked;
  std::map<std::string, double> bounds;
};
Problem problem_from_json(const Json &j);
Json problem_json(const Problem &p);
Simulation simulate_execution_timeline(const Problem &p, const std::vector<Candidate> &plan);
std::vector<std::string> find_schedule_violations(const Problem &p,
                                    const std::vector<Candidate> &plan,
                                    const Simulation &s);
std::vector<Candidate> enumerate_offload_candidates(const Problem &p, const Simulation &s,
                                  const std::vector<Candidate> &committed);
Schedule build_offload_schedule(const Problem &p, const Json &options = Json::object(),
                  const Json &resume = Json::object(),
                  const std::function<void(const Json &)> &checkpoint = {});
Json schedule_json(const Problem &p, const Schedule &s);
Json simulation_json(const Problem &p, const Simulation &s);
Problem build_scheduling_problem(const Trace &trace, const Json &profile, Bytes budget);
Json plan_tensor_memory(const Trace &trace, const Problem &problem, const Schedule &schedule,
           const Json &profile, const Json &config);
Json validate_placement(const Trace &trace, const Problem &p, const Schedule &s,
                        const Json &placement);

struct Allocation {
  void *data = nullptr;
  Bytes size = 0;
  int fd = -1;
  bool npu_weight_slot = false;
  std::function<void(void *)> deleter;
   
  void before_free(std::function<void()> callback);
  ~Allocation();
  Allocation() = default;
  Allocation(const Allocation &) = delete;
  Allocation &operator=(const Allocation &) = delete;
private:
  std::mutex cleanup_mutex;
  std::vector<std::function<void()>> cleanup_callbacks;
};
std::shared_ptr<Allocation> allocate(Bytes size, const Json &config);
struct View {
  Tensor tensor;
  std::shared_ptr<Allocation> allocation;
  Bytes base = 0;
};
using Views = std::map<std::string, View>;
using PreparedKernel = std::function<void(Views &)>;
class Backend {
public:
  virtual ~Backend() = default;
  virtual std::string identity() const = 0;
  virtual Json diagnostics() const { return Json::object(); }
  virtual Json routes(const Trace &, const Operator &) = 0;
  virtual PreparedKernel prepare_route(const Trace &, const Operator &, const Json &route) = 0;
  virtual void prepare_bindings(const std::vector<std::pair<Operator,Views>> &) {}
  virtual void release_bindings() {}
};
struct SlotRef {int slot=-1;Bytes offset=0,bytes=0;};
struct ExecutionMemoryPlan {Json document=Json::object();};
ExecutionMemoryPlan make_execution_memory_plan(const Trace&,const Json& profile,const Schedule&,const Json& placement,const Json& config);
Schedule prefetch_weight_slots(const Trace&,const Problem&,const Schedule&,const Json& placement);
class ExecutionMemory {
  struct Impl;std::unique_ptr<Impl> impl;
public:
  ExecutionMemory(const ExecutionMemoryPlan&,const Trace&,Views&,Backend&,const Json&);
  ~ExecutionMemory();
  void prepare();
  void before_io(size_t);void before_op(size_t);void after_op(size_t);
  bool begin_transfer(const std::string&,bool write,Bytes bytes=0);void finish_transfer(const std::string&,bool write);
  void reset();Json diagnostics()const;
  void rebind_storage_bank(const std::vector<std::string>& tensor_ids,
                           const std::shared_ptr<Allocation>& allocation);
};
std::unique_ptr<Backend> create_backend(const Json &config);
Views standalone_views(const Trace &trace, const Json &config);
void initialize_views(Views &views);
Json profile_trace(const Trace &, const Json &config, const fs::path &out);
Json collect_profile(const Trace &, const Json &raw);


using Dispatch = void (*)(size_t, Backend &, const Trace &, const Json &,
                          Views &);
struct ForwardReplay {
  int iterations, batch;
  void (*warmup)();
  int repeats_per_batch=0;
  int batch_cycle=0;
  void (*prepare_step)(int)=nullptr;
};
Json execute_plan(const Json &package, const fs::path &workdir,
                  Dispatch dispatch = nullptr);
Json execute_plan(const Json &package, const fs::path &workdir,
                  Dispatch dispatch, const ForwardReplay* replay);
Json emit_program(const Json &package, const fs::path &out,
                  const fs::path &sdk);
Json build_program(const fs::path &out, const std::string &compiler);
int cli(int argc, char **argv);
}  
