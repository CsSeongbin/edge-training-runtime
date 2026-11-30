#pragma once
#include "mobile_ft/core.hpp"
#include "tiled.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
namespace workload_native {
using namespace mobile_ft;
struct Job {
    Trace trace;
    std::vector<Json> routes;
    Views views;
};

inline std::string kernel_label(const Json& route) {
    return route.at("route").get<std::string>() + "/" +
           route.value("kernel", std::string("native"));
}

inline std::vector<int64_t> contiguous(const std::vector<int64_t>& shape) {
    int64_t size=1;
    std::vector<int64_t> strides(shape.size());
    for(size_t i=shape.size();i>0;--i) {
        strides[i-1]=size;
        size=checked_mul(size,std::max<int64_t>(1,shape[i-1]));
    }
    return strides;
}

inline std::vector<Json> job_routes(Backend& backend, const Job& job, const Json& config) {
    const auto& op = job.trace.ops.front();
    const auto stage = tiled::kind(op.name);
    if (op.name != "step_increment" && stage == tiled::Kind::none)
        return backend.routes(job.trace, op).get<std::vector<Json>>();
    const auto enabled = config.value("enabled_pus", std::vector<std::string>{"cpu", "gpu", "npu"});
    if (std::find(enabled.begin(), enabled.end(), "cpu") == enabled.end()) return {};
    Json route={{"pu", "cpu"}, {"route", "cpu:"+op.name}};
    if (stage != tiled::Kind::none) route["kernel"]="tiled-reference-v1";
    return {std::move(route)};
}

inline PreparedKernel prepare_job_route(Backend& backend, const Job& job, const Json& route) {
    const auto& op = job.trace.ops.front();
    if (const auto stage=tiled::kind(op.name); stage != tiled::Kind::none) {
        require(route.at("pu")=="cpu" && route.at("route")=="cpu:"+op.name &&
                route.value("kernel",std::string())=="tiled-reference-v1", "invalid tile kernel route");
        return tiled::prepare(op,stage);
    }
    if (op.name != "step_increment") return backend.prepare_route(job.trace, op, route);
    require(route.at("pu") == "cpu" && route.at("route") == "cpu:step_increment", "invalid step counter route");
    return [id = op.inputs.front()](Views& views) {
        const auto& view = views.at(id);
        auto* data = static_cast<char*>(view.allocation->data) + view.base + view.tensor.offset;
        int64_t step;
        std::memcpy(&step, data, sizeof(step));
        require(step >= 0 && step < std::numeric_limits<int64_t>::max(), "invalid optimizer step counter");
        ++step;
        std::memcpy(data, &step, sizeof(step));
    };
}

 
 
inline bool lower(const std::string& id,const Json& spec,Job& job) {
    const std::string name=spec.at("op");
    const bool projection=name=="projection_forward" || name=="projection_dx";
    const bool transpose=name=="transpose_copy", embedding=name=="aten.embedding.default";
    const bool increment=name=="step_increment";
    const bool arange=name=="aten.arange.start", empty=name=="aten.new_empty_strided.default";
    const bool slice_backward=name=="aten.slice_backward.default";
    const auto stage=tiled::kind(name);
    const bool tile_op=stage != tiled::Kind::none;
    const bool vocab=stage >= tiled::Kind::logits;
    static const std::map<std::string,std::string> builtins={
        {"aten.mm.default","mm"},{"aten.bmm.default","bmm"},
        {"aten.add.Tensor","add"},{"aten.mul.Tensor","mul"},{"aten.sub.Tensor","sub"},
        {"aten.silu_backward.default","silu_backward"},{"aten.clone.default","clone"},
        {"aten.copy_.default","copy_"},{"aten._to_copy.default","_to_copy"},
        {"aten.pow.Tensor_Scalar","pow"},{"aten.mul.Scalar","mul"},{"aten.div.Scalar","div"},
        {"aten.mean.dim","mean"},{"aten.sum.dim_IntList","sum"},{"aten.cat.default","cat"},
        {"aten.silu.default","silu"},{"aten.neg.default","neg"},{"aten.exp.default","exp"},
        {"aten.rsqrt.default","rsqrt"},{"aten.sin.default","sin"},{"aten.cos.default","cos"}
    };
    bool adam=name=="adamw";
    if (!projection && !adam && !transpose && !embedding && !increment && !tile_op &&
        !arange && !empty && !slice_backward && !builtins.contains(name))
        return false;
    Operator op;
    op.id=id;
    op.inputs=spec.at("inputs").get<std::vector<std::string>>();
    op.outputs=spec.at("outputs").get<std::vector<std::string>>();
    if((op.inputs.empty() != arange) || op.outputs.empty() || (!adam && !tile_op && op.outputs.size()!=1))
        return false;
    if (tile_op) {
        op.name=name;
        for (const auto* attr : {"batch", "query", "key", "policy", "tile", "seq", "heads", "groups",
                                 "depth", "window", "grad_k", "grad_v", "first_row", "active_rows",
                                 "capacity", "vocab", "hidden", "col", "width", "scale"})
            if (spec.contains(attr)) op.args[attr]=spec.at(attr);
        const auto seq=op.args.value("seq",Bytes(0));
        if (seq<2 || op.args.value("batch",Bytes(-1))<0) return false;
        if (vocab) {
            const auto first=op.args.value("first_row",Bytes(-1)), rows=op.args.value("active_rows",Bytes(0));
            const auto v=op.args.value("vocab",Bytes(0)), cap=op.args.value("capacity",Bytes(0));
            const auto col=op.args.value("col",Bytes(0)), width=op.args.value("width",v);
            if (first<0 || first>=seq || rows<1 || rows>seq-first || rows>cap || cap>512 ||
                v<1 || col<0 || col>=v || width<1 || width>v-col ||
                op.args.value("hidden",Bytes(0))<1) return false;
        } else {
            const auto t=op.args.value("tile",Bytes(0)), h=op.args.value("heads",Bytes(0));
            const auto g=op.args.value("groups",Bytes(0));
            const auto q=op.args.value("query",Bytes(0)), k=op.args.value("key",q);
            const auto policy=op.args.value("policy",std::string());
            if (t<1 || t>512 || h<1 || g<1 || h%g || op.args.value("depth",Bytes(0))<1 ||
                q<0 || q>(seq-1)/t || k<0 || k>q ||
                op.args.value("window",Bytes(-1))<0 || (policy!="saved_p" && policy!="restore"))
                return false;
        }
    } else if (arange || empty || slice_backward) {
        const auto& args=spec.at("args");
        if (arange) {
            if (args.size()!=2 || !args[0].is_number_integer() || !args[1].is_number_integer()) return false;
            const auto start=args[0].get<Bytes>(), end=args[1].get<Bytes>();
            if (start<0 || end<start) return false;
            op.name="arange";
            op.args["start"]=start;
        } else if (empty) {
            if (op.inputs.size()!=1 || args.size()!=3 || !args[1].is_array() || !args[2].is_array()) return false;
            op.name="empty";
            op.inputs.clear();
        } else {
            if (op.inputs.size()!=1 || args.size()!=6 || !args[1].is_array() ||
                !args[2].is_number_integer() || !args[3].is_number_integer() ||
                !args[4].is_number_integer() || !args[5].is_number_integer()) return false;
            op.name="slice_backward";
            const auto shape=args[1].get<std::vector<Bytes>>();
            auto dim=args[2].get<Bytes>();
            if (dim<0) dim+=Bytes(shape.size());
            if (dim<0 || dim>=Bytes(shape.size()) || args[5].get<Bytes>()<=0) return false;
            const auto width=shape[dim];
            if (width<0) return false;
            auto start=args[3].get<Bytes>(), end=args[4].get<Bytes>();
            if (start<0) start+=width;
            if (end<0) end+=width;
            op.args["dim"]=dim;
            op.args["start"]=std::clamp(start,Bytes(0),width);
            op.args["end"]=std::clamp(end,Bytes(0),width);
            op.args["step"]=args[5];
        }
    } else if (adam) {
        if(op.inputs.size()!=5 || op.outputs!=std::vector<std::string>{op.inputs[0],op.inputs[2],op.inputs[3]})return false;
        op.name="adamw_";
    } else if (transpose || increment) {
        if (op.inputs.size() != 1 || (op.inputs == op.outputs) != increment) return false;
        op.name = increment ? "step_increment" : "clone";
    } else if (embedding) {
        if (op.inputs.size() != 2) return false;
        op.name = "embedding";
    } else if(!projection) {
        op.name=builtins.at(name);
        auto& args=spec.at("args");
        const auto& kwargs=spec.at("kwargs");
        if (op.name=="cat") {
            if(args.empty() || !args.at(0).is_array() || args.size()>2)return false;
            op.args["dim"]=args.size()==2?args.at(1):Json(0);
        } else if(op.name=="sum" || op.name=="mean") {
            if(args.size()<2 || args.size()>3 || !args[1].is_array())return false;
            op.args["dims"]=args[1]; op.args["keepdim"]=args.size()>2 && args[2]==true;
        } else if(op.inputs.size()==1 && args.size()==2 && args[1].is_number()
                  && (op.name=="add" || op.name=="sub" || op.name=="mul" || op.name=="div" || op.name=="pow")) {
            if (!args[0].is_object() || args[0].value("tensor",std::string())!=op.inputs[0]) return false;
            op.args[op.name=="pow"?"exponent":"scalar"]=args[1];
        } else {
            if(args.size()!=op.inputs.size())return false;
            for(size_t i=0;i<args.size();++i)
                if(!args[i].is_object() || args[i].value("tensor",std::string())!=op.inputs[i])return false;
        }
        for(auto& [key,value]:kwargs.items()){
            if(key=="dtype" && op.name=="_to_copy")continue;  
            if(op.name=="_to_copy" && ((key=="layout" && value=="torch.strided") ||
                (key=="device" && value=="cpu") || (key=="pin_memory" && value==false)))continue;
            if(key=="memory_format" && (op.name=="clone" || op.name=="_to_copy") &&
               (value=="torch.contiguous_format" || value=="torch.preserve_format"))continue;
            if(key=="alpha" && (op.name=="add" || op.name=="sub"))op.args[key]=value;
            else return false;
        }
    } else {
        if(op.inputs.size()!=2)return false;  
        op.name=spec.at("tensors").at(op.inputs[1]).value("layout","dense")=="n32_k32_pair_v1"
                    ? "hmx_packed_mm":"mm";
    }
    for(const auto& [key,desc]:spec.at("tensors").items()) {
        Tensor t;
        t.id=key; t.dtype=desc.at("dtype"); t.storage=desc.at("storage");
        static const std::set<std::string> native_types={
            "float16","float32","float64","int64","int32","int16","int8","uint8","bool"};
        if(!native_types.contains(t.dtype)) return false;
        t.shape=desc.at("shape").get<std::vector<int64_t>>();
        t.strides=desc.value("stride",contiguous(t.shape));
        if (t.strides.size()!=t.shape.size() ||
            std::ranges::any_of(t.shape,[](Bytes n){return n<0;}) ||
            std::ranges::any_of(t.strides,[](Bytes n){return n<0;})) return false;
        t.offset=checked_mul(desc.value("offset",desc.value("offset_elements",Bytes(0))),t.itemsize());
        if (tile_op && desc.contains("pool")) {
            if (op.args.contains("workspace") || t.dtype!="uint8" || t.shape.size()!=1 || !t.contiguous() ||
                desc.at("pool")!=(vocab?"vocab":"attention"))
                return false;
            op.args["workspace"]=key;
        }
        if(projection && (key==op.inputs[0] || key==op.outputs[0])) {
            if(!t.contiguous() || t.shape.empty() || !t.shape.back())return false;
            t.shape={t.elements()/t.shape.back(),t.shape.back()};
            t.strides=contiguous(t.shape);
        }
        if (((projection && op.name=="hmx_packed_mm") ||
             ((stage==tiled::Kind::logits || stage==tiled::Kind::dx) &&
              desc.value("layout",std::string())=="n32_k32_pair_v1")) && key==op.inputs.at(1)) {
            t.padding=t.shape;t.physical_layout="n32_k32_pair_v1";
            t.logical_shape=desc.at("logical_shape").get<std::vector<int64_t>>();
            t.shape={t.elements()};t.strides={1};
        }
        t.storage_bytes=std::max<Bytes>(1,t.extent());
        job.trace.tensors.emplace(key,std::move(t));
    }
    if (tile_op && (!op.args.contains("workspace") || !tiled::valid_operands(job.trace,op,stage))) return false;
    if (arange || empty || slice_backward) {
        const auto& out=job.trace.tensors.at(op.outputs.front());
        if (arange && (out.dtype!="int64" || out.shape!=std::vector<Bytes>{spec["args"][1].get<Bytes>()-spec["args"][0].get<Bytes>()}))
            return false;
        if (empty && (out.shape!=spec["args"][1].get<std::vector<Bytes>>() ||
                      out.strides!=spec["args"][2].get<std::vector<Bytes>>()))
            return false;
        if (slice_backward) {
            const auto& input=job.trace.tensors.at(op.inputs.front());
            if (out.shape!=spec["args"][1].get<std::vector<Bytes>>() || out.dtype!=input.dtype) return false;
            auto expect=out.shape;
            const Bytes begin=op.args.at("start"), end=op.args.at("end"), step=op.args.at("step");
            expect[op.args.at("dim").get<size_t>()]=end<=begin ? 0 : 1+(end-begin-1)/step;
            if (input.shape!=expect) return false;
        }
    }
    if (transpose || embedding || increment) {
        auto& first = job.trace.tensors.at(op.inputs[0]);
        const auto& out = job.trace.tensors.at(op.outputs[0]);
        if (transpose) {
            if (first.shape.size() != 2 || first.dtype != "float16" ||
                first.dtype != out.dtype || first.storage == out.storage ||
                out.shape != std::vector<Bytes>{first.shape[1], first.shape[0]} || !out.contiguous())
                return false;
            std::swap(first.shape[0], first.shape[1]);
            std::swap(first.strides[0], first.strides[1]);
        } else if (embedding) {
            const auto& indices = job.trace.tensors.at(op.inputs[1]);
            auto shape = indices.shape;
            if (first.shape.size() != 2 || first.shape[0] <= 0 || out.dtype != first.dtype ||
                (indices.dtype != "int64" && indices.dtype != "int32"))
                return false;
            shape.push_back(first.shape[1]);
            if (out.shape != shape) return false;
        } else if (first.dtype != "int64" || first.elements() != 1) {
            return false;
        }
    }
    job.trace.ops={op};
    return true;
}

}
