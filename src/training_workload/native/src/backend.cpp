#include <tuple>
#include "support/qnn_bridge_abi.h"
#include "cpu_matmul.hpp"
#include <iostream>
#include "mobile_ft/core.hpp"
#include "mobile_ft/cpu_layout_policy.hpp"
#include "mobile_ft/tp_timing.hpp"

extern "C" void training_gpu_work_begin() __attribute__((weak));
extern "C" void training_gpu_work_end() __attribute__((weak));
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <sstream>
#include <sched.h>

namespace mobile_ft {
namespace {
float float16_to_float32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 31,
           mant = h & 1023, bits;
  if (!exp) {
    if (!mant)
      bits = sign;
    else {
      int e = -14;
      while (!(mant & 1024)) {
        mant <<= 1;
        --e;
      }
      bits = sign | uint32_t(e + 127) << 23 | (mant & 1023) << 13;
    }
  } else
    bits = sign | ((exp == 31 ? 255 : exp + 112) << 23) | (mant << 13);
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}
uint16_t float32_to_float16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000;
  int exp = int((u >> 23) & 255) - 127 + 15;
  uint32_t mant = u & 0x7fffff;
  if (exp >= 31)
    return uint16_t(sign | 0x7c00 | (((u >> 23) & 255) == 255 && mant ? 0x200 : 0));
  if (exp <= 0) {
    if (exp < -10)
      return uint16_t(sign);
    mant |= 0x800000;
    int shift = 14 - exp;
    uint32_t round = (1u << (shift - 1)) - 1 + ((mant >> shift) & 1);
    return uint16_t(sign | ((mant + round) >> shift));
  }
  mant += 0xfff + ((mant >> 13) & 1);
  if (mant & 0x800000) {
    mant = 0;
    if (++exp >= 31)
      return uint16_t(sign | 0x7c00);
  }
  return uint16_t(sign | (exp << 10) | (mant >> 13));
}
Bytes index_offset(const Tensor &t, Bytes index) {
  if(t.contiguous())return checked_add(t.offset,checked_mul(index,t.itemsize()));
  Bytes off = t.offset;
  for (int i = int(t.shape.size()) - 1; i >= 0; --i) {
    require(t.shape[i] > 0, "index of empty tensor");
    off =
        checked_add(off, checked_mul(index % t.shape[i],
                                     checked_mul(t.strides[i], t.itemsize())));
    index /= t.shape[i];
  }
  return off;
}
double read_tensor_element(const View &v, Bytes i) {
  require(i >= 0 && i < v.tensor.elements(), "tensor read index out of bounds");
  char *p = static_cast<char *>(v.allocation->data) + v.base +
            index_offset(v.tensor, i);
  auto &d = v.tensor.dtype;
  if (d == "float32") {
    float x;
    memcpy(&x, p, 4);
    return x;
  }
  if (d == "float16") {
    uint16_t x;
    memcpy(&x, p, 2);
    return float16_to_float32(x);
  }
  if (d == "float64") {
    double x;
    memcpy(&x, p, 8);
    return x;
  }
  if (d == "int64") {
    int64_t x;
    memcpy(&x, p, 8);
    return double(x);
  }
  if (d == "int32") {
    int32_t x;
    memcpy(&x, p, 4);
    return x;
  }
  if (d == "int16") {
    int16_t x;
    memcpy(&x, p, 2);
    return x;
  }
  if (d == "int8")
    return *reinterpret_cast<int8_t *>(p);
  return *reinterpret_cast<uint8_t *>(p);
}
void write_tensor_element(View &v, Bytes i, double value) {
  require(i >= 0 && i < v.tensor.elements(),
          "tensor write index out of bounds");
  char *p = static_cast<char *>(v.allocation->data) + v.base +
            index_offset(v.tensor, i);
  auto &d = v.tensor.dtype;
  if (d == "float32") {
    float x = value;
    memcpy(p, &x, 4);
  } else if (d == "float16") {
    auto x = float32_to_float16(float(value));
    memcpy(p, &x, 2);
  } else if (d == "float64")
    memcpy(p, &value, 8);
  else if (d == "int64") {
    int64_t x = int64_t(value);
    memcpy(p, &x, 8);
  } else if (d == "int32") {
    int32_t x = int32_t(value);
    memcpy(p, &x, 4);
  } else if (d == "int16") {
    int16_t x = int16_t(value);
    memcpy(p, &x, 2);
  } else if (d == "bool")
    *p = value != 0;
  else
    *p = char(value);
}
Bytes broadcast_index(const Tensor &in, const Tensor &out, Bytes index) {
  require(in.shape.size() <= out.shape.size(), "broadcast rank mismatch");
  Bytes result = 0, stride = 1;
  for (int i = int(out.shape.size()) - 1, j = int(in.shape.size()) - 1; i >= 0;
       --i, --j) {
    Bytes coordinate = out.shape[i] ? index % out.shape[i] : 0;
    if (out.shape[i])
      index /= out.shape[i];
    if (j >= 0) {
      require(in.shape[j] == 1 || in.shape[j] == out.shape[i],
              "broadcast shape mismatch");
      result += in.shape[j] == 1 ? 0 : coordinate * stride;
      stride = checked_mul(stride, in.shape[j]);
    }
  }
  return result;
}
const std::set<std::string> unary = {
    "neg",        "exp",        "log",       "sqrt",  "rsqrt",
    "reciprocal", "sin",        "cos",       "silu",  "relu",
    "sigmoid",    "tanh",       "clone",     "copy_", "_to_copy",
    "contiguous", "lift_fresh", "clamp_min", "pow",   "native_dropout"};
const std::set<std::string> binary = {"add",
                                      "add_",
                                      "sub",
                                      "sub_",
                                      "mul",
                                      "mul_",
                                      "div",
                                      "div_",
                                      "maximum",
                                      "minimum",
                                      "eq",
                                      "ne",
                                      "lt",
                                      "le",
                                      "gt",
                                      "ge",
                                      "bitwise_and",
                                      "silu_backward",
                                      "native_dropout_backward"};
const std::set<std::string> cpu_extra = {
    "mm",
    "bmm",
    "matmul",
    "embedding",
    "sum",
    "mean",
    "any",
    "max",
    "_softmax",
    "_softmax_backward_data",
    "where",
    "masked_fill",
    "masked_fill_",
    "zeros",
    "empty",
    "full",
    "ones_like",
    "zeros_like",
    "scalar_tensor",
    "arange",
    "triu",
    "cat",
    "slice_backward",
    "constant_pad_nd",
    "scatter",
    "index",
    "index_put_",
    "_local_scalar_dense",
    "_amp_foreach_non_finite_check_and_unscale_",
    "_amp_update_scale_",
    "attention",
    "attention_backward",
    "attn_gather",
    "attn_transpose",
    "attn_softmax",
    "attn_softmax_grad",
    "attn_merge",
    "rms_norm",
    "rms_norm_backward",
    "rope",
    "rope_backward",
    "causal_lm_loss_grad",
    "adamw_"};
bool cpu_support(const std::string &name) {
  if(name=="pack_weight"||name=="pack_contiguous_A"||name=="packed_embedding")return true;
  return unary.contains(name) || binary.contains(name) ||
         cpu_extra.contains(name) ||
         std::set<std::string>{"_foreach_add_",    "_foreach_mul_",
                               "_foreach_div_",    "_foreach_sqrt",
                               "_foreach_lerp_",   "_foreach_addcmul_",
                               "_foreach_addcdiv_"}
             .contains(name);
}
View &output(const Operator &o, Views &views) {
  if (!o.outputs.empty())
    return views.at(o.outputs[0]);
  require(!o.writes.empty(),
          "operator needs output or mutation target: " + o.id);
  return views.at(o.writes[0]);
}
 
 
 
bool execute_cpu_model_operator(const Operator &o, Views &v) {
  auto name = normalize_operator_name(o.name);
  if (name != "rms_norm" && name != "rms_norm_backward" && name != "rope" &&
      name != "rope_backward" && name != "causal_lm_loss_grad" &&
      name != "adamw_")
    return false;
  auto &out = output(o, v);
  auto &x = v.at(o.inputs.at(0));
  if (name == "rms_norm" || name == "rms_norm_backward") {
    require(!x.tensor.shape.empty() && out.tensor.shape == x.tensor.shape,
            "RMSNorm shape mismatch");
    auto &weight = v.at(o.inputs.at(1));
    Bytes width = x.tensor.shape.back();
    require(width > 0 && weight.tensor.elements() == width,
            "RMSNorm weight shape");
    double eps = o.args.value("eps", 1e-5);
    require(std::isfinite(eps) && eps > 0, "RMSNorm epsilon");
    bool back = name == "rms_norm_backward";
    const View *dy = back ? &v.at(o.inputs.at(2)) : nullptr;
    require(!dy || dy->tensor.shape == x.tensor.shape,
            "RMSNorm gradient shape");
    for (Bytes base = 0; base < x.tensor.elements(); base += width) {
      double sq = 0, dot = 0;
      for (Bytes j = 0; j < width; ++j) {
        double a = read_tensor_element(x, base + j);
        sq += a * a;
        if (back)
          dot += read_tensor_element(*dy, base + j) * read_tensor_element(weight, j) * a;
      }
      double inv = 1 / std::sqrt(sq / width + eps);
      for (Bytes j = 0; j < width; ++j) {
        double a = read_tensor_element(x, base + j);
        write_tensor_element(out, base + j,
            back ? inv * (read_tensor_element(*dy, base + j) * read_tensor_element(weight, j) -
                          a * dot / width * inv * inv)
                 : a * inv * read_tensor_element(weight, j));
      }
    }
    return true;
  }
  if (name == "rope" || name == "rope_backward") {
    require(x.tensor.shape.size() == 4 && out.tensor.shape == x.tensor.shape,
            "RoPE requires BSHD");
    Bytes seq = x.tensor.shape[1], heads = x.tensor.shape[2],
          width = x.tensor.shape[3];
    require(seq > 0 && heads > 0 && width > 0 && width % 2 == 0,
            "RoPE geometry");
    double theta = o.args.value("theta", 500000.0),
           direction = name == "rope" ? 1 : -1;
    require(std::isfinite(theta) && theta > 0, "RoPE theta");
    auto scaling = o.args.value("scaling", Json::object());
    for (Bytes base = 0; base < x.tensor.elements(); base += width) {
      Bytes position = (base / width / heads) % seq;
      for (Bytes j = 0; j < width / 2; ++j) {
        double freq = 1 / std::pow(theta, 2.0 * j / width);
        if (!scaling.empty()) {
          require(scaling.value("rope_type", "") == "llama3",
                  "unsupported RoPE scaling");
          double factor = scaling.at("factor"),
                 old = scaling.at("original_max_position_embeddings"),
                 low = scaling.at("low_freq_factor"),
                 high = scaling.at("high_freq_factor");
          require(factor > 0 && old > 0 && low > 0 && high > low,
                  "invalid RoPE scaling");
          double wave = 2 * 3.14159265358979323846 / freq;
          if (wave > old / low)
            freq /= factor;
          else if (wave >= old / high) {
            double smooth = (old / wave - low) / (high - low);
            freq = (1 - smooth) * freq / factor + smooth * freq;
          }
        }
        double angle = position * freq, c = std::cos(angle),
               s = direction * std::sin(angle);
        double a = read_tensor_element(x, base + j), b = read_tensor_element(x, base + j + width / 2);
        write_tensor_element(out, base + j, a * c - b * s);
        write_tensor_element(out, base + j + width / 2, a * s + b * c);
      }
    }
    return true;
  }
  if (name == "causal_lm_loss_grad") {
    require(o.outputs.size() == 2 && x.tensor.shape.size() == 2,
            "loss requires logits matrix and loss/gradient outputs");
    auto &labels = v.at(o.inputs.at(1));
    auto &grad = v.at(o.outputs[1]);
    Bytes seq = o.args.at("sequence_length"), batches = o.args.at("batch_size"),
          vocab = x.tensor.shape[1];
    require(seq >= 2 && batches > 0 && vocab > 0 &&
                x.tensor.shape[0] == checked_mul(seq, batches) &&
                labels.tensor.elements() == checked_mul(seq, batches) &&
                grad.tensor.shape == x.tensor.shape &&
                out.tensor.elements() == 1,
            "loss geometry");
    Bytes ignore = o.args.value("ignore_index", Bytes(-100)), count = 0;
    for (Bytes b = 0; b < batches; ++b)
      for (Bytes t = 0; t < seq - 1; ++t) {
        double label = read_tensor_element(labels, b * seq + t + 1);
        require(std::isfinite(label) && std::floor(label) == label &&
                    (label == ignore || (label >= 0 && label < vocab)),
                "label out of vocabulary");
        count += label != ignore;
      }
    require(count > 0, "loss has no unmasked shifted labels");
    double loss = 0;
    for (Bytes b = 0; b < batches; ++b)
      for (Bytes t = 0; t < seq; ++t) {
        Bytes base = (b * seq + t) * vocab;
        Bytes target =
            t + 1 < seq ? Bytes(read_tensor_element(labels, b * seq + t + 1)) : ignore;
        if (target == ignore) {
          for (Bytes j = 0; j < vocab; ++j)
            write_tensor_element(grad, base + j, 0);
          continue;
        }
        double peak = -INFINITY, total = 0;
        for (Bytes j = 0; j < vocab; ++j)
          peak = std::max(peak, read_tensor_element(x, base + j));
        for (Bytes j = 0; j < vocab; ++j)
          total += std::exp(read_tensor_element(x, base + j) - peak);
        loss += peak + std::log(total) - read_tensor_element(x, base + target);
        for (Bytes j = 0; j < vocab; ++j)
          write_tensor_element(grad, base + j,
              (std::exp(read_tensor_element(x, base + j) - peak) / total - (j == target)) /
                  count);
      }
    write_tensor_element(out, 0, loss / count);
    return true;
  }
  auto &grad = v.at(o.inputs.at(1));
  auto &m = v.at(o.inputs.at(2));
  auto &variance = v.at(o.inputs.at(3));
  auto &step = v.at(o.inputs.at(4));
  require(grad.tensor.shape == x.tensor.shape &&
              m.tensor.shape == x.tensor.shape &&
              variance.tensor.shape == x.tensor.shape &&
              step.tensor.elements() == 1,
          "AdamW geometry");
  require(o.outputs.size() == 3 && o.outputs[0] == o.inputs[0] &&
              o.outputs[1] == o.inputs[2] && o.outputs[2] == o.inputs[3],
          "AdamW output aliases");
  if (o.args.value("amp_skip_on_nonfinite", false)) {
    require(o.inputs.size() == 6 && v.at(o.inputs[5]).tensor.elements() == 1,
            "AMP AdamW requires global found_inf");
    if (read_tensor_element(v.at(o.inputs[5]), 0) != 0) return true;
  }
  double lr = o.args.value("lr", 1e-4), b1 = o.args.value("beta1", 0.9),
         b2 = o.args.value("beta2", 0.999), eps = o.args.value("eps", 1e-8),
         wd = o.args.value("weight_decay", 0.01), iteration = read_tensor_element(step, 0) + 1;
  require(lr >= 0 && b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps > 0 &&
              wd >= 0 && std::isfinite(iteration) && iteration >= 1,
          "AdamW configuration");
  double bias1 = 1 - std::pow(b1, iteration),
         bias2 = 1 - std::pow(b2, iteration);
  for (Bytes i = 0; i < x.tensor.elements(); ++i) {
    double g = read_tensor_element(grad, i), first = b1 * read_tensor_element(m, i) + (1 - b1) * g,
           second = b2 * read_tensor_element(variance, i) + (1 - b2) * g * g;
    write_tensor_element(m, i, first);
    write_tensor_element(variance, i, second);
    write_tensor_element(x, i,
        read_tensor_element(x, i) * (1 - lr * wd) -
            lr * (first / bias1) / (std::sqrt(second / bias2) + eps));
  }
  return true;
}
bool cpu_layout_materialize(const Operator& op,std::string_view name,Views& views) {
  if(name=="pack_weight" && op.args.value("runtime_dense_rhs",false)) {
    const auto& in=views.at(op.inputs.at(0));
    auto& out=output(op,views);
    const Bytes k=op.args.at("K"), n=op.args.at("N");
    const bool transpose=op.args.value("transpose",false);
    require(in.tensor.dtype=="float32" && out.tensor.dtype=="float16" &&
            out.tensor.shape==std::vector<Bytes>{k,n} && in.tensor.elements()==checked_mul(k,n),
            "CPU dense FP16 weight conversion");
    for(Bytes i=0;i<out.tensor.elements();++i)
      write_tensor_element(out,i,read_tensor_element(in,transpose?(i%n)*k+i/n:i));
    return true;
  }
  if(name!="pack_contiguous_A" && name!="_to_copy" && name!="clone" &&
     name!="contiguous" && name!="copy_")return false;
  const auto& in=views.at(op.inputs.at(name=="copy_" && op.inputs.size()>1?1:0));
  auto& out=output(op,views);
  if(in.tensor.dtype!=out.tensor.dtype || in.tensor.shape!=out.tensor.shape ||
     !in.tensor.contiguous() || !out.tensor.contiguous())return false;
  require(in.allocation && out.allocation &&
          checked_add(in.base,in.tensor.extent())<=in.allocation->size &&
          checked_add(out.base,out.tensor.extent())<=out.allocation->size,
          "CPU layout materialization bounds");
  const auto bytes=checked_mul(out.tensor.elements(),out.tensor.itemsize());
  if(bytes)std::memmove(static_cast<char*>(out.allocation->data)+out.base+out.tensor.offset,
                       static_cast<const char*>(in.allocation->data)+in.base+in.tensor.offset,bytes);
  return true;
}

bool can_materialize_layout(const Trace &trace, const Operator &op, const std::string &name) {
  if (name == "pack_weight")
    return op.args.value("runtime_dense_rhs", false);
  if (name != "pack_contiguous_A" && name != "_to_copy" && name != "clone" &&
      name != "contiguous" && name != "copy_")
    return false;
  const auto &in = trace.tensors.at(op.inputs.at(name == "copy_" && op.inputs.size() > 1 ? 1 : 0));
  const auto &out = trace.tensors.at(op.outputs.empty() ? op.writes.at(0) : op.outputs.at(0));
  return in.dtype == out.dtype && in.shape == out.shape && in.contiguous() && out.contiguous();
}

void cpu_execute(const Operator &o, Views &v) {
  if (execute_cpu_model_operator(o, v))
    return;
  std::string name = normalize_operator_name(o.name);
  if(name=="pack_contiguous_A"){auto&a=v.at(o.inputs[0]);auto&c=output(o,v);require(a.tensor.shape==c.tensor.shape,"A pack shape");for(Bytes i=0;i<c.tensor.elements();i++)write_tensor_element(c,i,read_tensor_element(a,i));return;}
  if(name=="pack_weight"){auto&a=v.at(o.inputs[0]);auto&c=output(o,v);Bytes k=o.args.at("K"),n=o.args.at("N"),kp=align_up(k,32),np=align_up(n,32);bool tr=o.args.value("transpose",false);require(c.tensor.elements()==kp*np&&a.tensor.elements()==k*n,"packed weight size");
   for(Bytes i=0;i<kp*np;i++){Bytes col=i/(kp*32)*32+(i%64)/2,row=(i%(kp*32))/1024*32+(i%1024)/64*2+i%2;write_tensor_element(c,i,row<k&&col<n?read_tensor_element(a,tr?col*k+row:row*n+col):0);}return;}
  if(name=="packed_embedding"){auto&w=v.at(o.inputs[0]);auto&idx=v.at(o.inputs[1]);auto&c=output(o,v);Bytes width=o.args.at("embedding_width"),rows=o.args.at("embedding_rows"),kp=align_up(width,32);for(Bytes i=0;i<c.tensor.elements();i++){Bytes row=int64_t(read_tensor_element(idx,i/width)),k=i%width;require(row>=0&&row<rows,"embedding index");Bytes z=((row/32)*(kp/32)+k/32)*1024+(k%32/2)*64+2*(row%32)+k%2;write_tensor_element(c,i,read_tensor_element(w,z));}return;}
  if(name=="hmx_packed_mm"){cpu_mm_packed_fp16(v.at(o.inputs.at(0)),v.at(o.inputs.at(1)),output(o,v));return;}
  if(name=="attn_softmax" || name=="attn_softmax_grad") {
    const auto &x=v.at(o.inputs.at(0));
    auto &y=output(o,v);
    require(x.tensor.shape.size()==2 && x.tensor.shape==y.tensor.shape,"attention probability shape");
    const auto rows=x.tensor.shape[0], width=x.tensor.shape[1];
    const auto scale=o.args.at("scale").get<float>();
    if(name=="attn_softmax_grad") {
      const auto &dp=v.at(o.inputs.at(1));
      require(dp.tensor.shape==x.tensor.shape,"attention probability gradient shape");
      for(Bytes i=0;i<rows;++i) {
        const auto base=i*width;
        float sum=0;
        for(Bytes j=0;j<width;++j)
          sum+=float(read_tensor_element(x,base+j))*float(read_tensor_element(dp,base+j));
        for(Bytes j=0;j<width;++j)
          write_tensor_element(y,base+j,float(read_tensor_element(x,base+j))*
              (float(read_tensor_element(dp,base+j))-sum)*scale);
      }
    } else {
      auto &p16=v.at(o.outputs.at(1));
      require(p16.tensor.shape==x.tensor.shape,"attention FP16 probability shape");
      const bool causal=o.args.value("causal",false);
      std::vector<float> row(width);
      for(Bytes i=0;i<rows;++i) {
        const auto base=i*width;
        const auto valid=causal?std::clamp(i+width-rows+1,Bytes(0),width):width;
        float peak=-INFINITY, sum=0;
        for(Bytes j=0;j<valid;++j) {
          row[j]=float(read_tensor_element(x,base+j))*scale;
          peak=std::fmax(peak,row[j]);
        }
        for(Bytes j=0;j<valid;++j) {
          row[j]=std::isfinite(peak)?std::exp(row[j]-peak):0;
          sum+=row[j];
        }
        for(Bytes j=0;j<width;++j) {
          const float probability=j<valid && sum!=0?row[j]/sum:0;
          write_tensor_element(y,base+j,probability);
          write_tensor_element(p16,base+j,probability);
        }
      }
    }
    return;
  }
  if(name=="attn_gather" || name=="attn_transpose") {
    const auto &x=v.at(o.inputs.at(0));
    auto &y=output(o,v);
    if(name=="attn_transpose") {
      require(x.tensor.shape.size()==2 &&
              y.tensor.shape==std::vector<Bytes>{x.tensor.shape[1],x.tensor.shape[0]},
              "attention transpose shape");
      const auto rows=x.tensor.shape[0], width=x.tensor.shape[1];
      for(Bytes i=0;i<y.tensor.elements();++i)
        write_tensor_element(y,i,read_tensor_element(x,(i%rows)*width+i/rows));
    } else {
      const auto &shape=x.tensor.shape;
      require(shape.size()==4,"attention gather shape");
      const bool bshd=o.args.value("layout",std::string("BSHD"))=="BSHD";
      const auto heads=shape[bshd?2:1],seq=shape[bshd?1:2],depth=shape[3];
      const auto batch=o.args.at("batch").get<Bytes>(), head=o.args.at("head").get<Bytes>();
      require(batch>=0 && batch<shape[0] && head>=0 && head<heads &&
              y.tensor.shape==std::vector<Bytes>{seq,depth},"attention gather geometry");
      for(Bytes i=0;i<y.tensor.elements();++i) {
        const auto index=bshd?((batch*seq+i/depth)*heads+head)*depth+i%depth:
                              (batch*heads+head)*seq*depth+i;
        write_tensor_element(y,i,read_tensor_element(x,index));
      }
    }
    return;
  }
  if(name=="attn_merge") {
    auto &y=output(o,v);
    const auto &shape=y.tensor.shape;
    require(shape.size()==4,"attention merge shape");
    const bool bshd=o.args.value("layout",std::string("BSHD"))=="BSHD";
    const auto heads=shape[bshd?2:1], seq=shape[bshd?1:2], depth=shape[3];
    const auto query_heads=o.args.at("query_heads").get<Bytes>();
    require(heads>0 && query_heads%heads==0 &&
            o.inputs.size()==size_t(checked_mul(shape[0],query_heads)),"attention merge geometry");
    const auto group=query_heads/heads;
    for(Bytes i=0;i<y.tensor.elements();++i) {
      const auto cell=i/depth, batch=cell/(seq*heads);
      const auto head=bshd?cell%heads:(cell/seq)%heads;
      const auto token=bshd?(cell/heads)%seq:cell%seq;
      float sum=0;
      for(Bytes j=0;j<group;++j)
        sum+=float(read_tensor_element(v.at(o.inputs.at(batch*query_heads+head*group+j)),token*depth+i%depth));
      write_tensor_element(y,i,sum);
    }
    return;
  }
  if (o.metadata)
    return;
  if (name == "_local_scalar_dense") {
    require(!o.inputs.empty(), "scalar input missing");
    if (!o.outputs.empty())
      write_tensor_element(output(o, v), 0, read_tensor_element(v.at(o.inputs[0]), 0));
    return;
  }
  auto in = [&](size_t i) -> View & {
    require(i < o.inputs.size(), "operator input missing: " + o.id);
    return v.at(o.inputs[i]);
  };
  if (name.starts_with("_foreach_")) {
    auto groups =
        o.args.at("lists").get<std::vector<std::vector<std::string>>>();
    require(!groups.empty(), "foreach list missing");
    size_t count = groups[0].size();
    for (auto &g : groups)
      require(g.size() == count, "foreach list lengths differ");
    std::string action = name.substr(9);
    for (size_t k = 0; k < count; ++k) {
      auto &a = v.at(groups[0][k]);
      View &out = o.outputs.empty() ? a : v.at(o.outputs.at(k));
      double scalar = o.args.value("scalar", 1.0);
      if (o.args.contains("scalars"))
        scalar = o.args["scalars"].at(k);
      for (Bytes i = 0; i < a.tensor.elements(); ++i) {
        double x = read_tensor_element(a, i),
               y = groups.size() > 1 ? read_tensor_element(v.at(groups[1][k]), i) : scalar,
               z = groups.size() > 2 ? read_tensor_element(v.at(groups[2][k]), i) : 0, result;
        if (action == "add_")
          result = x + y;
        else if (action == "mul_")
          result = x * y;
        else if (action == "div_")
          result = x / y;
        else if (action == "sqrt")
          result = std::sqrt(x);
        else if (action == "lerp_")
          result = x + scalar * (y - x);
        else if (action == "addcmul_")
          result = x + scalar * y * z;
        else if (action == "addcdiv_")
          result = x + scalar * y / z;
        else
          throw std::runtime_error("unsupported foreach operation");
        write_tensor_element(out, i, result);
      }
    }
    return;
  }
  if (name == "_amp_foreach_non_finite_check_and_unscale_") {
    auto ids = o.args.at("tensors").get<std::vector<std::string>>();
    auto &found = v.at(o.args.at("found_inf").get<std::string>());
    double scale = read_tensor_element(v.at(o.args.at("inv_scale").get<std::string>()), 0);
    bool bad = false;
    for (auto &id : ids) {
      auto &a = v.at(id);
      for (Bytes i = 0; i < a.tensor.elements(); ++i) {
        double x = read_tensor_element(a, i);
        bad |= !std::isfinite(x);
        write_tensor_element(a, i, x * scale);
        bad |= !std::isfinite(read_tensor_element(a, i));
      }
    }
    if (bad)
      write_tensor_element(found, 0, 1);
    return;
  }
  if (name == "_amp_update_scale_") {
    auto &scale = in(0);
    auto &tracker = in(1);
    bool bad = read_tensor_element(in(2), 0) != 0;
    auto count = read_tensor_element(tracker, 0) + 1;
    if (bad) {
      write_tensor_element(scale, 0, read_tensor_element(scale, 0) * o.args.value("backoff_factor", 0.5));
      write_tensor_element(tracker, 0, 0);
    } else if (count >= o.args.value("growth_interval", 2000)) {
      float next = float(read_tensor_element(scale, 0) * o.args.value("growth_factor", 2.0));
      if (std::isfinite(next)) write_tensor_element(scale, 0, next);
      write_tensor_element(tracker, 0, 0);
    } else
      write_tensor_element(tracker, 0, count);
    return;
  }
  View &out = output(o, v);
  Bytes count = out.tensor.elements();
  if (name == "mm" || name == "bmm" || name == "matmul") {
    auto &a = in(0);
    auto &b = in(1);
    int rank = int(out.tensor.shape.size());
    require(rank == 2 || rank == 3, "matrix rank must be 2 or 3");
    require(a.tensor.shape.size() == size_t(rank) &&
                b.tensor.shape.size() == size_t(rank),
            "matrix rank mismatch");
    Bytes m = a.tensor.shape[rank - 2], k = a.tensor.shape.back(),
          n = b.tensor.shape.back(),
          batches = rank == 3 ? out.tensor.shape[0] : 1;
    require(b.tensor.shape[rank - 2] == k && out.tensor.shape[rank - 2] == m &&
                out.tensor.shape.back() == n,
            "matrix dimension mismatch");
    if (rank == 3)
      require(a.tensor.shape[0] == batches && b.tensor.shape[0] == batches,
              "matrix batch mismatch");
    if(a.tensor.dtype=="float16"&&b.tensor.dtype=="float16"&&out.tensor.dtype=="float16") {
      cpu_mm_fp16(a,b,out);return;
    }
    for (Bytes batch = 0; batch < batches; ++batch)
      for (Bytes i = 0; i < m; ++i)
        for (Bytes j = 0; j < n; ++j) {
          float sum = 0;
          for (Bytes z = 0; z < k; ++z)
            sum += float(read_tensor_element(a, batch * m * k + i * k + z)) *
                   float(read_tensor_element(b, batch * k * n + z * n + j));
          write_tensor_element(out, batch * m * n + i * n + j, sum);
        }
    return;
  }

  if (name == "attention" || name == "attention_backward") {
    auto &q = in(0);
    auto &k = in(1);
    auto &value = in(2);
     
     
    auto get = [](const View &view, Bytes index) { return read_tensor_element(view, index); };
    bool bshd = o.args.value("layout", std::string("BHSD")) == "BSHD";
    require(q.tensor.shape.size() == 4 && k.tensor.shape.size() == 4 &&
                value.tensor.shape.size() == 4,
            "attention requires rank four tensors");
    int hi = bshd ? 2 : 1, si = bshd ? 1 : 2;
    Bytes batches = q.tensor.shape[0], heads = q.tensor.shape[hi],
          kvheads = k.tensor.shape[hi], queries = q.tensor.shape[si],
          keys = k.tensor.shape[si], dim = q.tensor.shape[3],
          vdim = value.tensor.shape[3];
    require(kvheads > 0 && heads % kvheads == 0 &&
                k.tensor.shape[0] == batches &&
                value.tensor.shape[0] == batches &&
                value.tensor.shape[hi] == kvheads &&
                value.tensor.shape[si] == keys && k.tensor.shape[3] == dim,
            "attention geometry mismatch");
    auto ix = [&](const View &v, Bytes b, Bytes h, Bytes token, Bytes d) {
      return bshd ? ((b * v.tensor.shape[1] + token) * v.tensor.shape[2] + h) *
                            v.tensor.shape[3] +
                        d
                  : ((b * v.tensor.shape[1] + h) * v.tensor.shape[2] + token) *
                            v.tensor.shape[3] +
                        d;
    };
    double scale = o.args.value("scale", 1 / std::sqrt(double(dim)));
    bool causal = o.args.value("causal", false);
    std::vector<double> prob(keys), dp(keys);
    bool backward = name == "attention_backward";
    std::vector<float> dqacc,dkacc,dvacc;
    if (backward) {
      require(o.inputs.size() == 4 && o.outputs.size() == 3,
              "attention backward requires Q,K,V,dO and dQ,dK,dV");
      dqacc.resize(v.at(o.outputs[0]).tensor.elements(),0);
      dkacc.resize(v.at(o.outputs[1]).tensor.elements(),0);
      dvacc.resize(v.at(o.outputs[2]).tensor.elements(),0);
      for (auto &id : o.outputs) {
        auto &grad = v.at(id);
        for (Bytes i = 0; i < grad.tensor.elements(); ++i)
          write_tensor_element(grad, i, 0);
      }
    } else
      require(out.tensor.shape[0] == batches && out.tensor.shape[hi] == heads &&
                  out.tensor.shape[si] == queries &&
                  out.tensor.shape[3] == vdim,
              "attention output geometry");
    for (Bytes b = 0; b < batches; ++b)
      for (Bytes h = 0; h < heads; ++h)
        for (Bytes i = 0; i < queries; ++i) {
          Bytes kh = h / (heads / kvheads);
          double peak = -INFINITY;
          for (Bytes j = 0; j < keys; ++j) {
            double dot = 0;
            for (Bytes d = 0; d < dim; ++d)
              dot += read_tensor_element(q, ix(q, b, h, i, d)) * read_tensor_element(k, ix(k, b, kh, j, d));
            prob[j] =
                causal && j > i + keys - queries ? -INFINITY : dot * scale;
            peak = std::max(peak, prob[j]);
          }
          double sum = 0;
          for (auto &x : prob) {
            x = std::isfinite(peak) ? std::exp(x - peak) : 0;
            sum += x;
          }
          for (auto &x : prob)
            x = sum ? x / sum : 0;
          if (!backward) {
            for (Bytes d = 0; d < vdim; ++d) {
              double acc = 0;
              for (Bytes j = 0; j < keys; ++j)
                acc += prob[j] * read_tensor_element(value, ix(value, b, kh, j, d));
              write_tensor_element(out, ix(out, b, h, i, d), acc);
            }
            if (o.outputs.size() > 1) {
              auto &lse = v.at(o.outputs[1]);
              require(lse.tensor.elements() == batches * heads * queries,
                      "attention LSE shape");
              write_tensor_element(lse, (b * heads + h) * queries + i, peak + std::log(sum));
            }
          } else {
            auto &dy = in(3);
            auto &dq = v.at(o.outputs[0]);
            auto &dk = v.at(o.outputs[1]);
            auto &dv = v.at(o.outputs[2]);
            double average = 0;
            for (Bytes j = 0; j < keys; ++j) {
              dp[j] = 0;
              for (Bytes d = 0; d < vdim; ++d)
                dp[j] += read_tensor_element(dy, ix(dy, b, h, i, d)) *
                         read_tensor_element(value, ix(value, b, kh, j, d));
              average += prob[j] * dp[j];
            }
            for (Bytes j = 0; j < keys; ++j) {
              double ds = prob[j] * (dp[j] - average) * scale;
              for (Bytes d = 0; d < dim; ++d) {
                auto qi = ix(dq, b, h, i, d), ki = ix(dk, b, kh, j, d);
                dqacc[qi] += float(ds * read_tensor_element(k, ix(k, b, kh, j, d)));
                dkacc[ki] += float(ds * read_tensor_element(q, ix(q, b, h, i, d)));
              }
              for (Bytes d = 0; d < vdim; ++d) {
                auto vi = ix(dv, b, kh, j, d);
                dvacc[vi] += float(prob[j] * read_tensor_element(dy, ix(dy, b, h, i, d)));
              }
            }
          }
        }
    if(backward){std::vector<float>*accs[]={&dqacc,&dkacc,&dvacc};for(int j=0;j<3;j++){auto&target=v.at(o.outputs[j]);for(Bytes i=0;i<target.tensor.elements();i++)write_tensor_element(target,i,(*accs[j])[i]);}}
    return;
  }
  if (name == "embedding") {
    auto &w = in(0);
    auto &ix = in(1);
    require(w.tensor.shape.size() == 2, "embedding weight rank");
    Bytes width = w.tensor.shape[1];
    require(count == ix.tensor.elements() * width, "embedding output shape");
    for (Bytes i = 0; i < ix.tensor.elements(); ++i) {
      Bytes row = Bytes(read_tensor_element(ix, i));
      require(row >= 0 && row < w.tensor.shape[0],
              "embedding index out of range");
      for (Bytes j = 0; j < width; ++j)
        write_tensor_element(out, i * width + j, read_tensor_element(w, row * width + j));
    }
    return;
  }
  if (name == "_softmax" || name == "_softmax_backward_data") {
    auto &a = in(0);
    int rank = int(a.tensor.shape.size()), dim = o.args.value("dim", -1);
    if (dim < 0)
      dim += rank;
    require(dim >= 0 && dim < rank, "softmax dim");
    Bytes width = a.tensor.shape[dim], inner = 1;
    for (int i = dim + 1; i < rank; ++i)
      inner *= a.tensor.shape[i];
    Bytes outer = a.tensor.elements() / (width * inner);
    for (Bytes i = 0; i < outer; ++i)
      for (Bytes j = 0; j < inner; ++j) {
        double acc = name == "_softmax" ? -INFINITY : 0;
        for (Bytes k = 0; k < width; ++k) {
          Bytes ix = (i * width + k) * inner + j;
          if (name == "_softmax")
            acc = std::max(acc, read_tensor_element(a, ix));
          else
            acc += read_tensor_element(a, ix) * read_tensor_element(in(1), ix);
        }
        double sum = 0;
        if (name == "_softmax")
          for (Bytes k = 0; k < width; ++k)
            sum += std::exp(read_tensor_element(a, (i * width + k) * inner + j) - acc);
        for (Bytes k = 0; k < width; ++k) {
          Bytes ix = (i * width + k) * inner + j;
          write_tensor_element(out, ix,
              name == "_softmax" ? std::exp(read_tensor_element(a, ix) - acc) / sum
                                 : (read_tensor_element(a, ix) - acc) * read_tensor_element(in(1), ix));
        }
      }
    return;
  }
  if (name == "sum" || name == "mean" || name == "any" || name == "max") {
    auto &a = in(0);
    auto dims = o.args.value("dims", std::vector<int>{});
    if (o.args.contains("dim"))
      dims = {o.args["dim"].get<int>()};
    if (dims.empty())
      for (int d = 0; d < int(a.tensor.shape.size()); ++d)
        dims.push_back(d);
    std::set<int> axes;
    for (int d : dims) {
      if (d < 0)
        d += int(a.tensor.shape.size());
      require(d >= 0 && d < int(a.tensor.shape.size()), "reduction dim");
      axes.insert(d);
    }
    std::vector<double> sums(count, name == "max" ? -INFINITY : 0);
    std::vector<Bytes> counts(count, 0), maxidx(count, 0);
    for (Bytes i = 0; i < a.tensor.elements(); ++i) {
      Bytes rem = i, dst = 0, stride = 1, reduced = 0, rs = 1;
      for (int d = int(a.tensor.shape.size()) - 1; d >= 0; --d) {
        Bytes coord = rem % a.tensor.shape[d];
        rem /= a.tensor.shape[d];
        if (!axes.contains(d)) {
          dst += coord * stride;
          stride *= a.tensor.shape[d];
        } else {
          reduced += coord * rs;
          rs *= a.tensor.shape[d];
        }
      }
      require(dst < count, "reduction output shape mismatch");
      double x = read_tensor_element(a, i);
      if (name == "max") {
        if (x > sums[dst]) {
          sums[dst] = x;
          maxidx[dst] = reduced;
        }
      } else if (name == "any")
        sums[dst] = sums[dst] != 0 || x != 0;
      else
        sums[dst] += x;
      ++counts[dst];
    }
    for (Bytes i = 0; i < count; ++i) {
      write_tensor_element(out, i, name == "mean" ? sums[i] / counts[i] : sums[i]);
      if (name == "max" && o.outputs.size() > 1)
        write_tensor_element(v.at(o.outputs[1]), i, maxidx[i]);
    }
    return;
  }
  if (name == "cat") {
    int dim = o.args.value("dim", 0), rank = int(out.tensor.shape.size());
    if (dim < 0)
      dim += rank;
    require(dim >= 0 && dim < rank, "cat dim");
    Bytes inner = 1;
    for (int d = dim + 1; d < rank; ++d)
      inner *= out.tensor.shape[d];
    Bytes outer = count / (out.tensor.shape[dim] * inner);
    for (Bytes b = 0; b < outer; ++b) {
      Bytes at = 0;
      for (auto &id : o.inputs) {
        auto &a = v.at(id);
        Bytes width = a.tensor.shape.at(dim) * inner;
        for (Bytes i = 0; i < width; ++i)
          write_tensor_element(out, b * out.tensor.shape[dim] * inner + at + i,
              read_tensor_element(a, b * width + i));
        at += width;
      }
      require(at == out.tensor.shape[dim] * inner, "cat shape mismatch");
    }
    return;
  }
  if (name == "slice_backward" || name == "constant_pad_nd") {
    for (Bytes i = 0; i < count; ++i)
      write_tensor_element(out, i, o.args.value("value", 0.0));
    auto &a = in(0);
    int rank = int(out.tensor.shape.size());
    auto pad = o.args.value("pad", std::vector<int64_t>{});
    int dim = o.args.value("dim", 0);
    if (dim < 0)
      dim += rank;
    Bytes start = o.args.value("start", Bytes(0)),
          step = o.args.value("step", Bytes(1));
    require(step > 0, "slice step must be positive");
    for (Bytes i = 0; i < a.tensor.elements(); ++i) {
      Bytes rem = i, dst = 0, stride = 1;
      bool keep = true;
      for (int d = rank - 1; d >= 0; --d) {
        Bytes coord = rem % a.tensor.shape[d];
        rem /= a.tensor.shape[d];
        if (name == "slice_backward" && d == dim)
          coord = start + coord * step;
        if (name == "constant_pad_nd" && 2 * (rank - 1 - d) < int(pad.size()))
          coord += pad[2 * (rank - 1 - d)];
        keep &= coord >= 0 && coord < out.tensor.shape[d];
        dst += coord * stride;
        stride *= out.tensor.shape[d];
      }
      if (keep)
        write_tensor_element(out, dst, read_tensor_element(a, i));
    }
    return;
  }
  if (name == "index" || name == "index_put_") {
    auto &a = in(0);
    auto &ix = in(1);
    require(o.args.value("dim", 0) == 0,
            "only first-axis advanced index supported");
    Bytes row = a.tensor.elements() / a.tensor.shape[0];
    if (name == "index") {
      require(count == ix.tensor.elements() * row, "index output shape");
      for (Bytes i = 0; i < ix.tensor.elements(); ++i) {
        Bytes r = Bytes(read_tensor_element(ix, i));
        if (r < 0)
          r += a.tensor.shape[0];
        require(r >= 0 && r < a.tensor.shape[0], "index out of range");
        for (Bytes j = 0; j < row; ++j)
          write_tensor_element(out, i * row + j, read_tensor_element(a, r * row + j));
      }
    } else {
      auto &values = in(2);
      for (Bytes i = 0; i < ix.tensor.elements(); ++i) {
        Bytes r = Bytes(read_tensor_element(ix, i));
        require(r >= 0 && r < a.tensor.shape[0], "index_put out of range");
        for (Bytes j = 0; j < row; ++j) {
          double x = read_tensor_element(values, i * row + j);
          write_tensor_element(out, r * row + j,
              x + (o.args.value("accumulate", false) ? read_tensor_element(out, r * row + j)
                                                     : 0));
        }
      }
    }
    return;
  }
  if (name == "scatter") {
    auto &a = in(0);
    auto &ix = in(1);
    auto &src = in(2);
    int dim = o.args.value("dim", 0), rank = int(out.tensor.shape.size());
    if (dim < 0)
      dim += rank;
    require(dim >= 0 && dim < rank, "scatter dim");
    for (Bytes i = 0; i < count; ++i)
      write_tensor_element(out, i, read_tensor_element(a, i));
    for (Bytes i = 0; i < ix.tensor.elements(); ++i) {
      Bytes rem = i, dst = 0, stride = 1;
      for (int d = rank - 1; d >= 0; --d) {
        Bytes coord = rem % ix.tensor.shape[d];
        rem /= ix.tensor.shape[d];
        if (d == dim)
          coord = Bytes(read_tensor_element(ix, i));
        require(coord >= 0 && coord < out.tensor.shape[d],
                "scatter index out of range");
        dst += coord * stride;
        stride *= out.tensor.shape[d];
      }
      write_tensor_element(out, dst, read_tensor_element(src, i));
    }
    return;
  }
  for (Bytes i = 0; i < count; ++i) {
    double a = o.inputs.empty()
                   ? 0
                   : read_tensor_element(in(0), broadcast_index(in(0).tensor, out.tensor, i));
    double b = o.inputs.size() > 1
                   ? read_tensor_element(in(1), broadcast_index(in(1).tensor, out.tensor, i))
                   : o.args.value("scalar", 1.0),
           r = 0;
    if (name == "add" || name == "add_")
      r = a + o.args.value("alpha", 1.0) * b;
    else if (name == "sub" || name == "sub_")
      r = a - o.args.value("alpha", 1.0) * b;
    else if (name == "mul" || name == "mul_")
      r = a * b;
    else if (name == "div" || name == "div_")
      r = a / b;
    else if (name == "maximum")
      r = std::max(a, b);
    else if (name == "minimum")
      r = std::min(a, b);
    else if (name == "eq")
      r = a == b;
    else if (name == "ne")
      r = a != b;
    else if (name == "lt")
      r = a < b;
    else if (name == "le")
      r = a <= b;
    else if (name == "gt")
      r = a > b;
    else if (name == "ge")
      r = a >= b;
    else if (name == "bitwise_and")
      r = int64_t(a) & int64_t(b);
    else if (name == "neg")
      r = -a;
    else if (name == "exp")
      r = std::exp(a);
    else if (name == "log")
      r = std::log(a);
    else if (name == "sqrt")
      r = std::sqrt(a);
    else if (name == "rsqrt")
      r = 1 / std::sqrt(a);
    else if (name == "reciprocal")
      r = 1 / a;
    else if (name == "sin")
      r = std::sin(a);
    else if (name == "cos")
      r = std::cos(a);
    else if (name == "silu")
      r = a / (1 + std::exp(-a));
    else if (name == "sigmoid")
      r = 1 / (1 + std::exp(-a));
    else if (name == "tanh")
      r = std::tanh(a);
    else if (name == "relu")
      r = std::max(a, 0.0);
    else if (name == "clamp_min")
      r = std::max(a, o.args.value("min", 0.0));
    else if (name == "pow")
      r = std::pow(a, o.args.value("exponent", o.args.value("scalar", 2.0)));
    else if (name == "clone" || name == "copy_" || name == "_to_copy" ||
             name == "contiguous" || name == "lift_fresh")
      r = name == "copy_" && o.inputs.size() > 1 ? b : a;
    else if (name == "silu_backward") {
      double s = 1 / (1 + std::exp(-b));
      r = a * s * (1 + b * (1 - s));
    } else if (name == "where")
      r = a ? b : read_tensor_element(in(2), broadcast_index(in(2).tensor, out.tensor, i));
    else if (name == "masked_fill" || name == "masked_fill_")
      r = b ? o.args.value("value", 0.0) : a;
    else if (name == "native_dropout") {
      double prob = o.args.value("p", 0.0);
      require(prob >= 0 && prob < 1, "dropout probability");
      uint64_t bits=uint64_t(i)+o.args.value("rng_seed",uint64_t(0))+o.args.value("rng_offset",uint64_t(0));
      bits+=0x9e3779b97f4a7c15ULL;bits=(bits^(bits>>30))*0xbf58476d1ce4e5b9ULL;bits=(bits^(bits>>27))*0x94d049bb133111ebULL;bits^=bits>>31;
      bool keep = !o.args.value("train",true)||(bits>>40)>=uint64_t(std::ceil(prob*16777216.));
      r = keep ? a / (o.args.value("train", true) ? 1 - prob : 1) : 0;
      if (o.outputs.size() > 1)
        write_tensor_element(v.at(o.outputs[1]), i, keep);
    } else if (name == "native_dropout_backward")
      r = a * b * o.args.value("scale", 1.0);
    else if (name == "zeros" || name == "zeros_like" || name == "empty")
      r = 0;
    else if (name == "ones_like")
      r = 1;
    else if (name == "full" || name == "scalar_tensor")
      r = o.args.value("value", 0.0);
    else if (name == "arange")
      r = o.args.value("start", 0.0) + i * o.args.value("step", 1.0);
    else if (name == "triu") {
      require(out.tensor.shape.size() >= 2, "triu rank");
      Bytes cols = out.tensor.shape.back(),
            rows = out.tensor.shape[out.tensor.shape.size() - 2];
      r = (i % cols) - (i / cols) % rows >= o.args.value("diagonal", 0) ? a : 0;
    } else
      throw std::runtime_error("unsupported CPU operation: " + name);
    write_tensor_element(out, i, r);
  }
}

void require_packed_contract(const Tensor &tensor, Bytes k, Bytes n) {
  require(tensor.physical_layout == "n32_k32_pair_v1" &&
              tensor.logical_shape == std::vector<Bytes>{k, n} &&
              tensor.dtype == "float16" &&
              tensor.elements() == checked_mul(align_up(k, 32), align_up(n, 32)),
          "packed matrix layout");
}

class NativeBackend final : public Backend {
  static std::set<std::string> operand_ids(const Operator&o,const Views&v){
    std::set<std::string>ids(o.inputs.begin(),o.inputs.end());ids.insert(o.outputs.begin(),o.outputs.end());ids.insert(o.writes.begin(),o.writes.end());
    std::function<void(const Json&)>scan=[&](const Json&x){if(x.is_string()){auto id=x.get<std::string>();if(v.contains(id))ids.insert(id);}else if(x.is_object()||x.is_array())for(const auto&child:x)scan(child);};scan(o.args);return ids;
  }
  Json config;
  std::map<std::string,uint64_t> rng_offsets;
  void *cllib = nullptr;
  void *qlib = nullptr;
  TvQnnBridgeApiV1 qapi{};
  void *qruntime = nullptr;
  cl_context context = nullptr;
  cl_command_queue queue = nullptr;
  cl_device_id device = nullptr;
  struct GpuImport {
    std::mutex mutex;
    cl_mem memory = nullptr;
    decltype(&clReleaseMemObject) release_fn = nullptr;
    void release() noexcept {
      std::lock_guard lock(mutex);
      if (memory) { release_fn(memory); memory = nullptr; }
    }
    ~GpuImport() { release(); }
  };
  struct GpuCacheEntry {
    std::weak_ptr<Allocation> owner;
    std::shared_ptr<GpuImport> handle;
  };
  std::map<const Allocation *, GpuCacheEntry> gpu_imports;
  uint64_t gpu_import_count=0, gpu_import_hits=0, gpu_finish_count=0;
#define CL_API(name) decltype(&name) name##_p = nullptr;
  CL_API(clGetPlatformIDs)
  CL_API(clGetDeviceIDs)
  CL_API(clCreateContext)
  CL_API(clCreateCommandQueue)
  CL_API(clGetEventProfilingInfo)
  CL_API(clReleaseEvent)
  CL_API(clCreateBuffer)
  CL_API(clCreateProgramWithSource) CL_API(clBuildProgram)
      CL_API(clGetProgramBuildInfo) CL_API(clCreateKernel)
          CL_API(clSetKernelArg) CL_API(clEnqueueNDRangeKernel) CL_API(clFinish)
              CL_API(clReleaseMemObject) CL_API(clReleaseKernel)
                  CL_API(clReleaseProgram) CL_API(clReleaseCommandQueue)
                      CL_API(clReleaseContext)
#undef CL_API
                          struct Kernel {
    cl_program program;
    cl_kernel kernel;
  };
  std::map<std::string, Kernel> kernels;
  std::string cl_failure, q_failure;
  void gpu_prune_imports() {
    for (auto it=gpu_imports.begin(); it!=gpu_imports.end();)
      if (it->second.owner.expired()) it=gpu_imports.erase(it); else ++it;
  }
  cl_mem gpu_import(const std::shared_ptr<Allocation> &allocation) {
    require(allocation && allocation->fd>=0, "GPU requires RPCMem allocation");
    auto found=gpu_imports.find(allocation.get());
    if(found!=gpu_imports.end()) {
       
      if(!found->second.owner.owner_before(allocation) &&
         !allocation.owner_before(found->second.owner)) {
        ++gpu_import_hits; return found->second.handle->memory;
      }
      gpu_imports.erase(found);
    }
    auto handle=std::make_shared<GpuImport>();
    handle->release_fn=clReleaseMemObject_p;
    cl_mem_ion_host_ptr ion{};
    ion.ext_host_ptr.allocation_type=CL_MEM_ION_HOST_PTR_QCOM;
    ion.ext_host_ptr.host_cache_policy=CL_MEM_HOST_UNCACHED_QCOM;
    ion.ion_filedesc=allocation->fd; ion.ion_hostptr=allocation->data;
    cl_int error=CL_SUCCESS;
    handle->memory=clCreateBuffer_p(context,
        CL_MEM_READ_WRITE|CL_MEM_USE_HOST_PTR|CL_MEM_EXT_HOST_PTR_QCOM,
        allocation->size,&ion,&error);
    require(handle->memory && error==CL_SUCCESS,
            "OpenCL RPCMem import failed: cl_error="+std::to_string(error));
    std::weak_ptr<GpuImport> weak_handle=handle;
    allocation->before_free([weak_handle] {
      if(auto live=weak_handle.lock()) live->release();
    });
    gpu_imports.emplace(allocation.get(),GpuCacheEntry{allocation,handle});
    ++gpu_import_count;
    return handle->memory;
  }
  cl_int gpu_finish() { ++gpu_finish_count; return clFinish_p(queue); }
  struct TimingEvents {
    tp_timing::Gpu* sample=tp_timing::gpu_sink;
    decltype(&clGetEventProfilingInfo) read;
    decltype(&clReleaseEvent) release;
    std::vector<cl_event> events;
    ~TimingEvents() {
      if(!sample)return;
      for(auto event:events)if(event)release(event);
    }
    cl_event* begin_enqueue() {
      if(!sample)return nullptr;
      sample->stages.emplace_back().enqueue_begin=tp_timing::now();
      events.push_back(nullptr);
      ++sample->count;
      return read && release?&events.back():nullptr;
    }
    void end_enqueue() {
      if(sample)sample->stages.back().enqueue_end=tp_timing::now();
    }
    void collect() {
      if(!sample)return;
      const cl_profiling_info selectors[]={CL_PROFILING_COMMAND_QUEUED,CL_PROFILING_COMMAND_SUBMIT,
                                          CL_PROFILING_COMMAND_START,CL_PROFILING_COMMAND_END};
      const auto first=sample->count-events.size();
      for(size_t i=0;i<events.size();++i)if(events[i]) {
        auto& stage=sample->stages[first+i];
        stage.completion_observed=sample->finish_end;
        bool valid=true;
        for(size_t j=0;j<stage.event.size();++j) {
          cl_ulong value=0;
          valid&=read(events[i],selectors[j],sizeof(value),&value,nullptr)==CL_SUCCESS;
          stage.event[j]=value;
        }
        stage.valid=valid && stage.event[0]>0 && std::is_sorted(stage.event.begin(),stage.event.end());
      }
    }
  };
  cl_int gpu_finish(TimingEvents& trace) {
    if(trace.sample)trace.sample->finish_begin=tp_timing::now();
    const auto status=gpu_finish();
    if(trace.sample)trace.sample->finish_end=tp_timing::now();
    if(status==CL_SUCCESS)trace.collect();
    return status;
  }
  void init_cl() {
    if (context)
      return;
    require(cl_failure.empty(), cl_failure);
    try {
      auto path = config.value("opencl_library", std::string("libOpenCL.so"));
      cllib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      require(cllib, "OpenCL library unavailable");
#define LOAD(name)                                                             \
  name##_p = reinterpret_cast<decltype(name##_p)>(dlsym(cllib, #name));        \
  require(name##_p, "OpenCL symbol missing: " #name);
      LOAD(clGetPlatformIDs)
      LOAD(clGetDeviceIDs)
      LOAD(clCreateContext)
      LOAD(clCreateCommandQueue)
      LOAD(clCreateBuffer)
      LOAD(clCreateProgramWithSource) LOAD(clBuildProgram)
          LOAD(clGetProgramBuildInfo) LOAD(clCreateKernel) LOAD(clSetKernelArg)
              LOAD(clEnqueueNDRangeKernel) LOAD(clFinish)
                  LOAD(clReleaseMemObject) LOAD(clReleaseKernel)
                      LOAD(clReleaseProgram) LOAD(clReleaseCommandQueue)
                          LOAD(clReleaseContext)
#undef LOAD
    clGetEventProfilingInfo_p=reinterpret_cast<decltype(clGetEventProfilingInfo_p)>(
        dlsym(cllib,"clGetEventProfilingInfo"));
    clReleaseEvent_p=reinterpret_cast<decltype(clReleaseEvent_p)>(dlsym(cllib,"clReleaseEvent"));
                              cl_platform_id platform = nullptr;
      cl_uint count = 0;
      require(clGetPlatformIDs_p(1, &platform, &count) == CL_SUCCESS && count,
              "no OpenCL platform");
      require(clGetDeviceIDs_p(platform, CL_DEVICE_TYPE_GPU, 1, &device,
                               &count) == CL_SUCCESS &&
                  count,
              "no OpenCL GPU");
      cl_int err;
      context = clCreateContext_p(nullptr, 1, &device, nullptr, nullptr, &err);
      require(context && err == CL_SUCCESS, "OpenCL context creation failed");
      queue = clCreateCommandQueue_p(context, device, CL_QUEUE_PROFILING_ENABLE,
                                     &err);
      require(queue && err == CL_SUCCESS, "OpenCL queue creation failed");
    } catch (const std::exception &e) {
      cl_failure = e.what();
      throw;
    }
  }
  void init_qnn() {
    if (qruntime)
      return;
    require(q_failure.empty(), q_failure);
    try {
      auto path = config.at("qnn_bridge_library").get<std::string>();
      qlib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      require(qlib, "QNN bridge unavailable");
      auto getapi = reinterpret_cast<TvQnnBridgeGetApiFn>(
          dlsym(qlib, "tv_qnn_bridge_get_api"));
      qapi.struct_size = sizeof(qapi);
      require(getapi && getapi(1, &qapi) == 0, "QNN bridge ABI mismatch");
      std::string backend = config.at("qnn_backend_library");
      require(fs::path(backend).filename() == "libQnnHtp.so",
              "NPU requires the HTP backend");
      TvQnnBridgeCreateOptions options{sizeof(options), backend.c_str(), 1, 0};
      require(qapi.create(&options, &qruntime) == 0, "QNN create failed");
    } catch (const std::exception &e) {
      q_failure = e.what();
      throw;
    }
  }
  std::string offset_source(const Tensor &t, const std::string &fn) {
    std::ostringstream s;
    s << "ulong " << fn << "(ulong i){ulong o=" << t.offset / t.itemsize()
      << "UL;";
    for (int d = int(t.shape.size()) - 1; d >= 0; --d)
      s << "o+=(i%" << std::max(Bytes(1), t.shape[d]) << "UL)*" << t.strides[d]
        << "UL;i/=" << std::max(Bytes(1), t.shape[d]) << "UL;";
    s << "return o;}\n";
    return s.str();
  }
  std::string gpu_source(const Operator &o, Views &views) {
    auto &out = output(o, views);
    auto &a = views.at(o.inputs[0]);
    const View &b = o.inputs.size() > 1 ? views.at(o.inputs[1]) : a;
    bool half = out.tensor.dtype == "float16";
    std::string type = half ? "half" : "float", name = normalize_operator_name(o.name);
    std::ostringstream s;
    s.precision(17);
    if (half)
      s << "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
    s << offset_source(a.tensor, "oa") << offset_source(b.tensor, "ob")
      << offset_source(out.tensor, "oc");
    s << "__kernel void op(__global " << type << "* a,__global " << type
      << "* b,__global " << type
      << "* c,ulong ba,ulong bb,ulong bc){ulong i=get_global_id(0);if(i>="
      << out.tensor.elements() << "UL)return;";
    if (name == "mm" || name == "bmm") {
      auto rank = a.tensor.shape.size();
      Bytes m = a.tensor.shape[rank - 2], k = a.tensor.shape.back(),
            n = b.tensor.shape.back();
      s << "ulong batch=i/" << m * n << "UL,row=(i/" << n << "UL)%" << m
        << "UL,col=i%" << n << "UL;float r=0;for(ulong z=0;z<" << k
        << "UL;++z)r+=convert_float(a[ba+oa(batch*" << m * k << "UL+row*" << k
        << "UL+z)])*convert_float(b[bb+ob(batch*" << k * n << "UL+z*" << n
        << "UL+col)]);";
    } else {
      s << "float x=convert_float(a[ba+oa(i)]),y=";
      if (o.inputs.size() > 1)
        s << "convert_float(b[bb+ob(" << (b.tensor.elements() == 1 ? "0" : "i")
          << ")])";
      else
        s << "(float)(" << o.args.value("scalar", 1.0) << ")";
      s << ",r=";
      if (name == "add" || name == "add_")
        s << "x+" << "(float)(" << o.args.value("alpha", 1.0) << ")*y";
      else if (name == "sub")
        s << "x-y";
      else if (name == "mul" || name == "mul_")
        s << "x*y";
      else if (name == "div")
        s << "x/y";
      else if (name == "neg")
        s << "-x";
      else if (name == "silu")
        s << "x/(1.0f+exp(-x))";
      else if (name == "relu")
        s << "fmax(x,0.0f)";
      else if (name == "rsqrt")
        s << "rsqrt(x)";
      else if (name == "reciprocal")
        s << "1.0f/x";
      else if (name == "clone" || name == "_to_copy")
        s << "x";
      else if (name == "pow")
        s << "pow(x,(float)("
          << o.args.value("exponent", o.args.value("scalar", 2.0)) << "))";
      else
        s << name << "(x)";
      s << ";";
    }
    s << "c[bc+oc(i)]=(" << type << ")r;}";
    return s.str();
  }
  cl_kernel prepare_gpu_kernel(const Operator &op, Views &descriptors) {
    init_cl();
    const auto source = gpu_source(op, descriptors);
    if (auto it = kernels.find(source); it != kernels.end())
      return it->second.kernel;
    const char *text = source.c_str();
    size_t length = source.size();
    cl_int status;
    auto program = clCreateProgramWithSource_p(context, 1, &text, &length, &status);
    require(program && status == CL_SUCCESS, "OpenCL program creation");
    auto owned_program = std::unique_ptr<std::remove_pointer_t<cl_program>,
                                         decltype(clReleaseProgram_p)>(program, clReleaseProgram_p);
    status = clBuildProgram_p(program, 1, &device, "", nullptr, nullptr);
    if (status != CL_SUCCESS) {
      size_t size = 0;
      clGetProgramBuildInfo_p(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
      std::string log(size, 0);
      clGetProgramBuildInfo_p(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
      throw std::runtime_error("OpenCL compile: " + log);
    }
    auto kernel = clCreateKernel_p(program, "op", &status);
    require(kernel && status == CL_SUCCESS, "OpenCL kernel creation");
    auto owned_kernel = std::unique_ptr<std::remove_pointer_t<cl_kernel>,
                                        decltype(clReleaseKernel_p)>(kernel, clReleaseKernel_p);
    kernels.emplace(source, Kernel{program, kernel});
    owned_kernel.release();
    owned_program.release();
    return kernel;
  }
  void gpu_execute(const Operator &op, Views &views, cl_kernel kernel, size_t local_size) {
    gpu_prune_imports();
    auto &a = views.at(op.inputs.at(0));
    auto &b = views.at(op.inputs.size() > 1 ? op.inputs[1] : op.inputs[0]);
    auto &c = output(op, views);
    std::array<View *, 3> operands{&a, &b, &c};
    for (int i = 0; i < 3; ++i) {
      const auto &view = *operands[i];
      const auto buffer = gpu_import(view.allocation);
      require(view.base % view.tensor.itemsize() == 0, "GPU view base alignment");
      const cl_ulong offset = view.base / view.tensor.itemsize();
      require(clSetKernelArg_p(kernel, i, sizeof(buffer), &buffer) == CL_SUCCESS &&
                  clSetKernelArg_p(kernel, i + 3, sizeof(offset), &offset) == CL_SUCCESS,
              "OpenCL kernel argument");
    }
    size_t global = c.tensor.elements();
    if (local_size)
      global = size_t(align_up(global, local_size));
    TimingEvents trace{tp_timing::gpu_sink, clGetEventProfilingInfo_p, clReleaseEvent_p};
    const auto status = clEnqueueNDRangeKernel_p(queue, kernel, 1, nullptr, &global,
        local_size ? &local_size : nullptr, 0, nullptr, trace.begin_enqueue());
    trace.end_enqueue();
    require(status == CL_SUCCESS, "OpenCL enqueue");
    require(gpu_finish(trace) == CL_SUCCESS, "OpenCL finish");
  }
  using Call = std::function<void(const Operator &, Views &)>;
  Call prepare_npu(const Trace &trace, const Operator &op, const std::string &name) {
    init_qnn();
    const auto &a = trace.tensors.at(op.inputs.at(0));
    const auto &b = trace.tensors.at(op.inputs.at(1));
    const auto &out = trace.tensors.at(op.outputs.at(0));
    TvQnnBridgeGraphDesc d{};
    d.struct_size = sizeof(d);
    d.op = name == "mm"    ? TV_QNN_BRIDGE_OP_MM
           : name == "bmm" ? TV_QNN_BRIDGE_OP_BMM
           : name == "add" ? TV_QNN_BRIDGE_OP_ADD
                           : TV_QNN_BRIDGE_OP_MUL;
    d.dtype_bits = 16;
    d.a_rank = a.shape.size();
    d.b_rank = b.shape.size();
    d.out_rank = out.shape.size();
    for (size_t i = 0; i < a.shape.size(); ++i)
      d.a_dims[i] = a.shape[i];
    for (size_t i = 0; i < b.shape.size(); ++i)
      d.b_dims[i] = b.shape[i];
    for (size_t i = 0; i < out.shape.size(); ++i)
      d.out_dims[i] = out.shape[i];
    void *session = nullptr;
    uint32_t hit = 0;
    require(qapi.prepare(qruntime, &d, &session, &hit) == 0,
            "QNN graph preparation failed");
    auto prepared = std::shared_ptr<void>(session, [this](void *handle) { qapi.release(handle); });
    TvQnnBridgeBuffers buffers{};
    buffers.struct_size = sizeof(buffers);
    require(qapi.get_buffers(session, &buffers) == 0, "QNN buffer query");
    require(buffers.input_a_bytes == uint64_t(a.elements() * 2) &&
                buffers.input_b_bytes == uint64_t(b.elements() * 2) &&
                buffers.output_bytes == uint64_t(out.elements() * 2),
            "QNN buffer extent mismatch");
    return [this, prepared = std::move(prepared), buffers](const Operator &resolved, Views &views) {
      const auto data = [&](const std::string &key) {
        const auto &view = views.at(key);
        return static_cast<char *>(view.allocation->data) + view.base + view.tensor.offset;
      };
      std::memcpy(buffers.input_a, data(resolved.inputs[0]), buffers.input_a_bytes);
      std::memcpy(buffers.input_b, data(resolved.inputs[1]), buffers.input_b_bytes);
      TvQnnBridgeExecuteStats stats{};
      stats.struct_size = sizeof(stats);
      require(qapi.execute(prepared.get(), &stats) == 0 && stats.bridge_status == 0 &&
                  stats.qnn_status == 0, "QNN execution failed");
      std::memcpy(data(resolved.outputs[0]), buffers.output, buffers.output_bytes);
    };
  }

public:
  explicit NativeBackend(Json cfg) : config(std::move(cfg)) {}
  ~NativeBackend() {
    if(queue && clFinish_p) clFinish_p(queue);
    for(auto &[allocation,entry]:gpu_imports) entry.handle->release();
    gpu_imports.clear();
    if (qruntime)
      qapi.destroy(qruntime);
    if (qlib)
      dlclose(qlib);
    for (auto &[id, k] : kernels) {
      clReleaseKernel_p(k.kernel);
      clReleaseProgram_p(k.program);
    }
    if (queue)
      clReleaseCommandQueue_p(queue);
    if (context)
      clReleaseContext_p(context);
    if (cllib)
      dlclose(cllib);
  }
  std::string identity() const override {
    return "native-general-v1";
  }
  Json routes(const Trace &t, const Operator &o) override {
    Json r = Json::array();
    if (o.metadata)
      return r;
    auto name = normalize_operator_name(o.name);
    if(name=="packed_embedding") require_packed_contract(t.tensors.at(o.inputs.at(0)),o.args.at("embedding_width"),o.args.at("embedding_rows"));
    const bool layout_cpu = force_training_cpu_layout(o, name);
    auto enabled = config.value("enabled_pus",
                                std::vector<std::string>{"cpu", "gpu", "npu"});
    if(o.args.contains("required_pu")){auto pu=o.args.at("required_pu").get<std::string>();require(std::find(enabled.begin(),enabled.end(),pu)!=enabled.end(),"required PU disabled");enabled={pu};}
    if (layout_cpu) {
      if (std::find(enabled.begin(), enabled.end(), "cpu") == enabled.end())
        return r;
      enabled = {"cpu"};
    }
    Bytes extent = 1;
    for (auto &id : o.outputs)
      extent = std::max(extent, t.tensors.at(id).elements());
    auto add = [&](std::string pu, Bytes scratch) {
      int lane = pu == "cpu" ? 0 : pu == "gpu" ? 1 : 2;
      std::array<Bytes, 3> counts{};
      counts[lane] = extent;
      r.push_back({{"pu", pu},
                   {"single_pu", true},
                   {"compute_pus", std::vector<std::string>{pu}},
                   {"extent", extent},
                   {"counts", counts},
                   {"route", pu + ":" + name},
                   {"backend", identity()},
                   {"scratch_bytes", scratch},
                   {"packed_bytes", 0},
                   {"context_bytes", 0}});
      if (layout_cpu && can_materialize_layout(t, o, name)) {
        r.back()["cpu_layout"] = true;
        r.back()["kernel"] = "cpu-layout-materialize-v1";
      }
    };
    if(name=="hmx_packed_mm") {
      require(o.inputs.size()==2 && o.outputs.size()==1,"packed HMX arity");
      auto&a=t.tensors.at(o.inputs[0]);auto&b=t.tensors.at(o.inputs[1]);auto&c=t.tensors.at(o.outputs[0]);
      require(a.shape.size()==2&&c.shape.size()==2,"packed matrix rank");
      require_packed_contract(b,a.shape[1],c.shape[1]);
      bool ok=a.shape.size()==2 && b.shape.size()==1 && c.shape.size()==2 && a.contiguous() && b.contiguous() && c.contiguous() && a.dtype=="float16" && b.dtype=="float16" && c.dtype=="float16";
      if(ok){auto m=a.shape[0],k=a.shape[1],n=c.shape[1];ok=m>0 && m<=INT32_MAX && k>0 && k<=INT32_MAX-31 && n>0 && n<=INT32_MAX-31 && c.shape[0]==m && b.elements()==((k+31)/32*32)*((n+31)/32*32);}
      if(ok && std::find(enabled.begin(),enabled.end(),"cpu")!=enabled.end()){add("cpu",0);r.back()["kernel"]="scalar-packed-fp16-v1";}
      return r;
    }
    if (std::find(enabled.begin(), enabled.end(), "cpu") != enabled.end() &&
        cpu_support(name)) {
      Bytes scratch = 0;
      if (name == "sum" || name == "mean" || name == "max" || name == "any")
        scratch = checked_mul(extent, 24);
      if (name == "attention" || name == "attention_backward") {
        auto &k = t.tensors.at(o.inputs.at(1));
        int si = o.args.value("layout", std::string("BHSD")) == "BSHD" ? 1 : 2;
        scratch = checked_mul(k.shape.at(si), 16);
        if(name=="attention_backward")for(auto&id:o.outputs)scratch=checked_add(scratch,checked_mul(t.tensors.at(id).elements(),4));
      }
      bool fp16_mm=(name=="mm"||name=="bmm"||name=="matmul")&&o.inputs.size()==2&&o.outputs.size()==1;
      if(fp16_mm) for(auto&id:o.inputs) fp16_mm &= t.tensors.at(id).dtype=="float16";
      if(fp16_mm) fp16_mm=t.tensors.at(o.outputs[0]).dtype=="float16";
      add("cpu", align_up(scratch));
      if(fp16_mm) r.back()["kernel"]="scalar-fp16-v1";
    }
    if (o.outputs.empty() || o.inputs.empty())
      return r;
    auto &out = t.tensors.at(o.outputs[0]);
    bool same = out.dtype == "float16" || out.dtype == "float32";
    for (auto &id : o.inputs)
      same &= t.tensors.at(id).dtype == out.dtype;
    static const std::set<std::string> gpu_ops = {
        "mm",    "bmm",        "add",      "add_", "sub",  "mul",
        "mul_",  "div",        "neg",      "exp",  "log",  "sqrt",
        "rsqrt", "reciprocal", "sin",      "cos",  "silu", "relu",
        "tanh",  "clone",      "_to_copy", "pow"};
    bool shapes = true;
    if (name == "mm" || name == "bmm") {
      auto rank = name == "mm" ? 2u : 3u;
      shapes = o.inputs.size() == 2 && out.shape.size() == rank;
      for (auto &id : o.inputs)
        shapes &= t.tensors.at(id).shape.size() == rank;
      if (shapes) {
        auto &a = t.tensors.at(o.inputs[0]);
        auto &b = t.tensors.at(o.inputs[1]);
        shapes = a.shape[rank - 1] == b.shape[rank - 2] &&
                 out.shape[rank - 2] == a.shape[rank - 2] &&
                 out.shape[rank - 1] == b.shape[rank - 1];
        if (rank == 3)
          shapes &= a.shape[0] == b.shape[0] && out.shape[0] == a.shape[0];
        for (auto d : out.shape)
          shapes &= d > 0;
      }
    } else {
      shapes = t.tensors.at(o.inputs[0]).shape == out.shape;
      for (auto &id : o.inputs)
        shapes &= t.tensors.at(id).shape == out.shape ||
                  t.tensors.at(id).elements() == 1;
    }
    if (same && shapes && out.elements() > 0 && gpu_ops.contains(name) &&
        std::find(enabled.begin(), enabled.end(), "gpu") != enabled.end() &&
        config.value("execution_mode", "") != "host_test") {
      try {
        init_cl();
        for (size_t group : {0u, 64u, 128u, 256u}) {
          add("gpu", 0);
          r.back()["local_size"] = group;
          r.back()["kernel"]="generic-scalar-v1";
          r.back()["route"] = "gpu:" + name + "/wg" + std::to_string(group);
        }
      } catch (const std::exception &) {
      }
    }
    bool qshape =
        o.inputs.size() == 2 &&
        (name == "mm" || name == "bmm" || name == "add" || name == "mul") &&
        out.dtype == "float16";
    Bytes scratch = align_up(out.elements() * out.itemsize());
    for (auto &id : o.inputs) {
      auto &x = t.tensors.at(id);
      qshape &= x.contiguous() && x.shape.size() <= 4 && x.dtype == "float16";
      for (auto d : x.shape)
        qshape &= d > 0 && d <= UINT32_MAX;
      scratch = checked_add(scratch, align_up(x.elements() * x.itemsize()));
    }
    qshape &= shapes && out.contiguous() && out.shape.size() <= 4;
    if (qshape && config.contains("qnn_bridge_library") &&
        std::find(enabled.begin(), enabled.end(), "npu") != enabled.end()) {
      try {
        init_qnn();
        add("npu", scratch);
        r.back()["prepared_qnn_graph"] = true;
      } catch (const std::exception &) {
      }
    }
    return r;
  }
  PreparedKernel prepare_route(const Trace &trace, const Operator &op,
                               const Json &route) override {
    validate_single_pu(route);
    require(route.at("backend") == identity(), "backend identity mismatch");
    const auto pu = route.at("pu").get<std::string>();
    const auto name = normalize_operator_name(op.name);
    const auto local_size = route.value("local_size", size_t(0));
    auto label = pu + ":" + name;
    if (pu == "gpu")
      label += "/wg" + std::to_string(local_size);
    require(route.at("route") == label, "route/operator mismatch");
    if (name == "hmx_packed_mm") {
      const auto &a = trace.tensors.at(op.inputs.at(0));
      const auto &b = trace.tensors.at(op.inputs.at(1));
      const auto &c = trace.tensors.at(op.outputs.at(0));
      require(a.shape.size() == 2 && c.shape.size() == 2, "packed matrix rank");
      require_packed_contract(b, a.shape[1], c.shape[1]);
    }
    using Dispatch = std::function<void(const Operator &, Views &)>;
    Dispatch dispatch;
    if (pu == "cpu") {
      const bool layout_cpu = route.value("cpu_layout", false);
      dispatch = [this, layout_cpu, name](const Operator &resolved, Views &views) {
        if (config.contains("affinity") && config["affinity"].contains("compute")) {
          cpu_set_t mask;
          CPU_ZERO(&mask);
          for (int core : config["affinity"]["compute"].get<std::vector<int>>()) {
            require(core >= 0 && core < CPU_SETSIZE, "invalid compute core");
            CPU_SET(core, &mask);
          }
          require(sched_setaffinity(0, sizeof(mask), &mask) == 0, "CPU compute affinity");
        }
        if (layout_cpu)
          require(cpu_layout_materialize(resolved, name, views), "prepared CPU layout");
        else
          cpu_execute(resolved, views);
      };
    } else if (pu == "gpu") {
      Views descriptors;
      for (const auto &[id, tensor] : trace.tensors)
        descriptors.emplace(id, View{tensor, nullptr, 0});
      auto kernel = prepare_gpu_kernel(op, descriptors);
      dispatch = [this, kernel, local_size](const Operator &resolved, Views &views) {
        struct GpuWorkScope {
          GpuWorkScope() { if (training_gpu_work_begin) training_gpu_work_begin(); }
          ~GpuWorkScope() { if (training_gpu_work_end) training_gpu_work_end(); }
        } work_scope;
        gpu_execute(resolved, views, kernel, local_size);
      };
    } else {
      dispatch = prepare_npu(trace, op, name);
    }
    return [this, op, name, dispatch = std::move(dispatch)](Views &views) {
      Operator resolved = op;
      if (name == "native_dropout") {
        if (!resolved.args.contains("rng_seed"))
          resolved.args["rng_seed"] = config.value("rng_seed", uint64_t(0));
        if (!resolved.args.contains("rng_offset")) {
          auto &offset = rng_offsets[op.id];
          resolved.args["rng_offset"] = offset;
          if (resolved.args.value("train", true) && resolved.args.value("p", 0.0) > 0) {
            const auto size = uint64_t(views.at(op.outputs.at(0)).tensor.elements());
            require(size <= UINT64_MAX - offset, "dropout RNG offset overflow");
            offset += size;
          }
        }
      }
      std::function<void(Json &)> resolve = [&](Json &value) {
        if (value.is_object() && value.contains("tensor_scalar")) {
          auto id = value.at("tensor_scalar").get<std::string>();
          require(std::find(op.inputs.begin(), op.inputs.end(), id) != op.inputs.end(),
                  "scalar dependency must be an operator input: " + id);
          auto &input = views.at(id);
          require(input.tensor.elements() == 1, "scalar dependency is not scalar: " + id);
          value = read_tensor_element(input, 0);
        } else if (value.is_object() || value.is_array()) {
          for (auto &child : value) resolve(child);
        }
      };
      resolve(resolved.args);
      dispatch(resolved, views);
    };
  }
};
}  
std::unique_ptr<Backend> create_backend(const Json &config) {
  return std::make_unique<NativeBackend>(config);
}
}
