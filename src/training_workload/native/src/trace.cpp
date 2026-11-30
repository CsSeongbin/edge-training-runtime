#include "mobile_ft/core.hpp"
#include <algorithm>
#include <cmath>
#include <tuple>

namespace mobile_ft {
Bytes Tensor::elements() const {
  Bytes n = 1;
  for (auto d : shape)
    n = checked_mul(n, d);
  return n;
}
Bytes Tensor::itemsize() const {
  static const std::map<std::string, int> sizes = {
      {"float16", 2}, {"float32", 4}, {"float64", 8},
      {"int64", 8},   {"int32", 4},   {"int16", 2},
      {"int8", 1},    {"uint8", 1},   {"bool", 1}};
  auto it = sizes.find(dtype);
  require(it != sizes.end(), "unsupported dtype: " + dtype);
  return it->second;
}
Bytes Tensor::extent() const {
  if (!elements())
    return offset;
  Bytes n = 0;
  for (size_t i = 0; i < shape.size(); ++i)
    n = checked_add(n, checked_mul(shape[i] - 1, strides[i]));
  return checked_add(offset, checked_mul(checked_add(n, 1), itemsize()));
}
bool Tensor::contiguous() const {
  Bytes stride = 1;
  for (int i = int(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] > 1 && strides[i] != stride)
      return false;
    stride = checked_mul(stride, shape[i]);
  }
  return true;
}
std::string normalize_operator_name(const std::string &name) {
  auto n = name;
  if (n.starts_with("aten."))
    n = n.substr(5);
  return n.substr(0, n.find('.'));
}
bool is_metadata(const std::string &name) {
  static const std::set<std::string> names = {
      "view",  "_unsafe_view", "reshape",   "transpose", "t",
      "slice", "select",       "unsqueeze", "squeeze",   "expand",
      "alias", "detach",       "as_strided"};
  return names.contains(normalize_operator_name(name));
}

Trace load_trace(const Json &source) {
  require(source.is_object(), "trace must be an object");
  if (source.contains("nodes") && source.contains("tensor_bindings")) {
    Json normalized = {{"schema", "mobile_ft.trace.v1"},
                       {"tensors", Json::object()},
                       {"operators", Json::array()}};
    std::set<std::string> produced;
    for (auto &node : source.at("nodes"))
      for (auto &id : node.at("outputs"))
        produced.insert(id.get<std::string>());
    for (auto &[id, binding] : source.at("tensor_bindings").items()) {
      auto d = binding.at("descriptor");
      require(d.contains("storage_id") && d.contains("storage_bytes"),
              "legacy tensor " + id +
                  " needs descriptor.storage_id (including allocation "
                  "generation) and descriptor.storage_bytes; a raw "
                  "storage_cdata address is insufficient");
      Tensor typed;
      typed.dtype = d.at("dtype");
      if (typed.dtype.starts_with("torch."))
        typed.dtype = typed.dtype.substr(6);
      normalized["tensors"][id] = {
          {"storage_id", d.at("storage_id")},
          {"storage_bytes", d.at("storage_bytes")},
          {"dtype", typed.dtype},
          {"shape", d.at("shape")},
          {"strides", d.at("stride")},
          {"offset_bytes",
           checked_mul(d.value("storage_offset", Bytes(0)), typed.itemsize())},
          {"external", !produced.contains(id)},
          {"immutable", binding.value("immutable", false)},
          {"carried_out", binding.value("carried_out", false)}};
    }
    for (auto &node : source.at("nodes")) {
      require(node.contains("execution_args") || node.at("args").is_object(),
              "legacy node " + std::to_string(node.at("sequence").get<int>()) +
                  " needs normalized execution_args, including scalar "
                  "bindings; positional argument guessing is forbidden");
      normalized["operators"].push_back(
          {{"id", std::to_string(node.at("trace_step").get<int>()) + ":" +
                      node.at("operator").get<std::string>()},
           {"name", node.at("operator")},
           {"inputs", node.at("inputs")},
           {"outputs", node.at("outputs")},
           {"writes", node.value("writes", Json::array())},
           {"args", node.contains("execution_args") ? node.at("execution_args")
                                                    : node.at("args")}});
    }
    if (source.contains("segments"))
      normalized["segments"] = source["segments"];
    if (source.contains("pinned_storages"))
      normalized["pinned_storages"] = source["pinned_storages"];
    return load_trace(normalized);
  }
  require(source.value("schema", "") == "mobile_ft.trace.v1",
          "trace.schema must be mobile_ft.trace.v1; legacy "
          "nodes/tensor_bindings must include explicit storage identities, "
          "mutations and iteration state before importing");
  require(source.contains("tensors") && source["tensors"].is_object(),
          "trace.tensors must be an object");
  require(source.contains("operators") && source["operators"].is_array() &&
              !source["operators"].empty(),
          "trace.operators must be nonempty");
  Trace t;
  t.source = source;
  for (auto &[id, j] : source["tensors"].items()) {
    Tensor v;
    v.id = id;
    v.storage = j.at("storage_id");
    v.dtype = j.at("dtype");
    v.initialization=j.value("initialization",Json::object());v.physical_layout=j.value("physical_layout",std::string("dense"));v.packed_orientation=j.value("packed_orientation",std::string());v.source_weight=j.value("source_weight",std::string());v.logical_shape=j.value("logical_shape",std::vector<int64_t>{});v.padding=j.value("padding",std::vector<int64_t>{});v.source_shape=j.value("source_shape",std::vector<int64_t>{});
    require(v.physical_layout=="dense"||v.physical_layout=="n32_k32_pair_v1","unknown physical layout");
    if (v.dtype.starts_with("torch."))
      v.dtype = v.dtype.substr(6);
    v.shape = j.at("shape").get<std::vector<int64_t>>();
    for (auto d : v.shape)
      require(d >= 0, "negative shape: " + id);
    if (j.contains("strides"))
      v.strides = j["strides"].get<std::vector<int64_t>>();
    else {
      v.strides.resize(v.shape.size());
      Bytes stride = 1;
      for (int i = int(v.shape.size()) - 1; i >= 0; --i) {
        v.strides[i] = stride;
        stride = checked_mul(stride, v.shape[i]);
      }
    }
    require(v.strides.size() == v.shape.size(), "stride rank mismatch: " + id);
    for (auto s : v.strides)
      require(s >= 0, "negative stride unsupported: " + id);
    v.offset = j.value("offset_bytes", Bytes(0));
    v.storage_bytes = j.at("storage_bytes");
    v.external = j.value("external", false);
    v.immutable = j.value("immutable", false);
    v.carried = j.value("carried_out", false);
    v.has_initial_value = j.contains("initial_value");
    if (v.has_initial_value) {
      v.initial_value = j.at("initial_value").get<double>();
      require(std::isfinite(v.initial_value), "nonfinite tensor initial value");
    }
    require(!v.storage.empty() && v.offset >= 0 && v.storage_bytes >= 0 &&
                v.extent() <= v.storage_bytes,
            "view exceeds storage: " + id);
    t.tensors.emplace(id, std::move(v));
  }
  std::set<std::string> ids, available;
  for (auto &[id, v] : t.tensors)
    if (v.external)
      available.insert(id);
  for (auto &j : source["operators"]) {
    Operator o;
    o.id = j.at("id");
    o.name = j.at("name");
    require(ids.insert(o.id).second, "duplicate operator id: " + o.id);
    o.inputs = j.value("inputs", std::vector<std::string>{});
    o.outputs = j.value("outputs", std::vector<std::string>{});
    o.writes = j.value("writes", std::vector<std::string>{});
    o.args = j.value("args", Json::object());
    o.metadata = is_metadata(o.name);
    require(!j.value("metadata", false) || o.metadata,
            "unrecognized metadata operation: " + o.name);
    for (auto &id : o.inputs)
      require(t.tensors.contains(id) && available.contains(id),
              "input before production: " + o.id + "/" + id);
    for (auto &id : o.outputs) {
      require(t.tensors.contains(id), "unknown output: " + id);
      available.insert(id);
    }
    for (auto &id : o.writes) {
      require(t.tensors.contains(id) &&
                  std::find(o.inputs.begin(), o.inputs.end(), id) !=
                      o.inputs.end(),
              "mutation must name an input: " + id);
      require(!t.tensors.at(id).immutable, "write to immutable tensor: " + id);
    }
    require(o.args.is_object(),
            "operator args must be a named object: " + o.id);
    if (normalize_operator_name(o.name).ends_with('_'))
      require(!o.writes.empty(),
              "in-place operator requires explicit writes: " + o.id);
    auto dependency = [&](const std::string &id) {
      require(std::find(o.inputs.begin(), o.inputs.end(), id) !=
                      o.inputs.end() ||
                  std::find(o.outputs.begin(), o.outputs.end(), id) !=
                      o.outputs.end(),
              "argument tensor missing from scheduling dependencies: " + o.id +
                  "/" + id);
    };
    std::function<void(const Json &)> check_scalar = [&](const Json &value) {
      if (value.is_object() && value.contains("tensor_scalar")) {
        auto id = value.at("tensor_scalar").get<std::string>();
        require(std::find(o.inputs.begin(), o.inputs.end(), id) !=
                    o.inputs.end(),
                "scalar dependency must be an input: " + id);
        require(t.tensors.at(id).elements() == 1,
                "scalar dependency is not scalar: " + id);
      } else if (value.is_object() || value.is_array()) {
        for (auto &child : value)
          check_scalar(child);
      }
    };
    check_scalar(o.args);
    if (o.args.contains("lists"))
      for (auto &list : o.args.at("lists"))
        for (auto &id : list)
          dependency(id.get<std::string>());
    if (o.args.contains("tensors"))
      for (auto &id : o.args.at("tensors"))
        dependency(id.get<std::string>());
    for (auto key : {"found_inf", "inv_scale"})
      if (o.args.contains(key))
        dependency(o.args.at(key).get<std::string>());
    if (o.metadata) {
      require(!o.inputs.empty(), "metadata operator needs input");
      for (auto &id : o.outputs)
        require(t.tensors.at(id).storage == t.tensors.at(o.inputs[0]).storage,
                "metadata output must alias input: " + id);
    }
    t.ops.push_back(std::move(o));
  }
  int n = int(t.ops.size());
  auto pinned = source.value("pinned_storages", std::vector<std::string>{});
  std::map<std::string, Bytes> sizes;
  std::map<std::string, std::set<Bytes>> cuts;
  for (auto &[id, v] : t.tensors) {
    if (sizes.contains(v.storage))
      require(sizes.at(v.storage) == v.storage_bytes,
              "storage size mismatch: " + v.storage);
    sizes[v.storage] = v.storage_bytes;
    if (v.elements()) {
      cuts[v.storage].insert(v.offset);
      cuts[v.storage].insert(v.extent());
    }
  }
  for (auto &[storage, edges] : cuts) {
    std::vector<Bytes> e(edges.begin(), edges.end());
    for (size_t k = 1; k < e.size(); ++k) {
      Segment s;
      s.storage = storage;
      s.lo = e[k - 1];
      s.hi = e[k];
      s.size = s.hi - s.lo;
      s.id = storage + "[" + std::to_string(s.lo) + ":" + std::to_string(s.hi) +
             "]";
      s.birth = n;
      s.death = 0;
      s.mutable_value = true;
      std::set<std::string> members;
      bool explicit_lifetimes = true;
      bool allocated_here = false;
      for (auto &[id, v] : t.tensors)
        if (v.storage == storage && v.elements() && v.offset < s.hi &&
            s.lo < v.extent()) {
          members.insert(id);
          s.entry |= v.external;
          s.carried |= v.carried;
          s.mutable_value &= !v.immutable;
          s.pinned |= v.shape.empty();
          auto &record = source.at("tensors").at(id);
          explicit_lifetimes &= record.contains("lifetime");
          if (record.contains("lifetime")) {
            auto &life = record.at("lifetime");
            int birth = life.at("produced_at"), death = life.at("released_at");
            require(birth >= 0 && death >= birth && death <= n,
                    "invalid tensor lifetime: " + id);
            s.birth = std::min(s.birth, birth);
            s.death = std::max(s.death, death);
            for (int use : life.at("uses")) {
              require(use >= birth && use < death,
                      "use outside tensor lifetime: " + id);
              s.uses.push_back(use);
            }
            auto producer = life.at("producer_kind").get<std::string>();
            allocated_here |=
                producer == "alloc" || producer == "storage_reuse";
            s.pinned |= life.value("pinned", false);
          }
        }
      if (members.empty())
        continue;
      require(explicit_lifetimes || s.uses.empty(),
              "mixed explicit/inferred tensor lifetimes in storage: " +
                  storage);
      if (explicit_lifetimes) {
        s.entry = !allocated_here;
        std::sort(s.uses.begin(), s.uses.end());
        s.uses.erase(std::unique(s.uses.begin(), s.uses.end()), s.uses.end());
      } else
        for (int i = 0; i < n; ++i) {
          auto &o = t.ops[i];
          bool accessed = false;
          for (auto *list : {&o.inputs, &o.outputs, &o.writes})
            for (auto &id : *list)
              if (members.contains(id))
                accessed = true;
          if (accessed) {
            s.uses.push_back(i);
            s.birth = std::min(s.birth, i);
            s.death = i + 1;
          }
        }
      if (s.entry)
        s.birth = 0;
      if (s.carried)
        s.death = n;
      if (s.death > s.birth) {
        s.pinned =
            s.pinned || s.death - s.birth <= 1 ||
            std::find(pinned.begin(), pinned.end(), storage) != pinned.end();
        t.segments.push_back(s);
      }
    }
  }
   
   
  if (source.contains("segments")) {
    Json p = {{"operators", Json::array()},
              {"tensors", source["segments"]},
              {"budget_bytes", 1},
              {"load_bytes_per_second", 1},
              {"offload_bytes_per_second", 1}};
    for (int i = 0; i < n; ++i)
      p["operators"].push_back({{"isolated_duration_s", 1.0}});
    t.segments = problem_from_json(p).segments;
    for (auto &s : t.segments)
      require(sizes.contains(s.storage) && s.hi <= sizes.at(s.storage),
              "segment exceeds trace storage: " + s.id);
  }
  return t;
}
Json trace_report(const Trace &t) {
  Json out = {{"schema", "mobile_ft.inspect.v1"},
              {"operator_count", t.ops.size()},
              {"tensor_count", t.tensors.size()},
              {"segments", Json::array()}};
  for (auto &s : t.segments)
    out["segments"].push_back({{"tensor_id", s.id},
                               {"storage_id", s.storage},
                               {"byte_lo", s.lo},
                               {"byte_hi", s.hi},
                               {"size_bytes", s.size},
                               {"produced_at", s.birth},
                               {"released_at", s.death},
                               {"uses", s.uses},
                               {"mutable", s.mutable_value},
                               {"pinned", s.pinned},
                               {"enters_iteration", s.entry},
                               {"carried_out", s.carried}});
  return out;
}
void validate_single_pu(const Json &r) {
  auto pu = r.at("pu").get<std::string>();
  require(pu == "cpu" || pu == "gpu" || pu == "npu", "invalid PU");
  require(r.value("single_pu", false), "route has no single-PU contract");
  auto used = r.at("compute_pus").get<std::vector<std::string>>();
  require(used == std::vector<std::string>{pu},
          "hybrid compute route is forbidden");
  require(r.contains("extent") && r["extent"].get<Bytes>() > 0,
          "invalid operator extent");
  if (r.contains("counts")) {
    auto c = r["counts"].get<std::vector<Bytes>>();
    require(c.size() == 3, "counts must have three lanes");
    int lane = pu == "cpu" ? 0 : pu == "gpu" ? 1 : 2;
    for (int i = 0; i < 3; ++i)
      require(c[i] == (i == lane ? r["extent"].get<Bytes>() : 0),
              "mixed or partial operator counts forbidden");
  }
}
Json select_single_pu(const Json &rows) {
  Json best;
  std::tuple<double, int, std::string> key;
  for (auto &r : rows) {
    if (r.value("status", "") != "PASS")
      continue;
    validate_single_pu(r);
    double time = r.at("duration_s");
    require(std::isfinite(time) && time > 0, "invalid measured duration");
    auto pu = r.at("pu").get<std::string>();
    auto k = std::make_tuple(time,
                             pu == "cpu"   ? 0
                             : pu == "gpu" ? 1
                                           : 2,
                             r.at("route").get<std::string>());
    if (best.is_null() || k < key) {
      best = r;
      key = k;
    }
  }
  require(!best.is_null(), "no valid single-PU candidate");
  return best;
}
}  
