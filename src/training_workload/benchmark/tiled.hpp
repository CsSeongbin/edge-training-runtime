#pragma once
#include "mobile_ft/core.hpp"
#include "mobile_ft/fp16.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <span>

namespace workload_native::tiled {
using namespace mobile_ft;
using llama_train::from_half;
using llama_train::to_half;

enum class Kind {
    none, qk, online_softmax, save_p, pv, add_pv, store, publish, delta, restore_qk, restore_p,
    dv, add_dv, dp, backward_softmax, dq, add_dq, dk, add_dk, publish_q, publish_kv,
    logits, lora_logits, ce, dx, dw, lora_grad, publish_dx
};

inline Kind kind(std::string_view name) {
    static const std::map<std::string_view, Kind> names{
        {"qk_matmul", Kind::qk}, {"causal_softmax", Kind::online_softmax},
        {"causal_softmax_save_p", Kind::save_p}, {"pv_matmul", Kind::pv},
        {"pv_accumulate", Kind::add_pv}, {"store_query", Kind::store},
        {"publish_attention", Kind::publish}, {"row_delta", Kind::delta},
        {"qk_matmul_restore_p", Kind::restore_qk}, {"restore_probability", Kind::restore_p},
        {"dv_matmul", Kind::dv}, {"dv_accumulate", Kind::add_dv},
        {"dp_matmul", Kind::dp}, {"softmax_backward", Kind::backward_softmax},
        {"dq_matmul", Kind::dq}, {"dq_accumulate", Kind::add_dq},
        {"dk_matmul", Kind::dk}, {"dk_accumulate", Kind::add_dk},
        {"publish_dq", Kind::publish_q}, {"publish_kv_grads", Kind::publish_kv},
        {"vocab_matmul", Kind::logits}, {"vocab_adapter_zb_scale_add", Kind::lora_logits},
        {"shifted_cross_entropy_inplace", Kind::ce}, {"vocab_dx_panel_accumulate", Kind::dx},
        {"vocab_dw_panel_accumulate", Kind::dw},
        {"vocab_adapter_dz_db_accumulate", Kind::lora_grad}, {"publish_vocab_dx", Kind::publish_dx},
    };
    const auto found = names.find(name);
    return found == names.end() ? Kind::none : found->second;
}

inline char* address(const View& view) {
    const auto end = checked_add(view.base, view.tensor.extent());
    require(view.allocation && view.allocation->data && end <= view.allocation->size,
            "tile binding outside backing allocation: " + view.tensor.id);
    return static_cast<char*>(view.allocation->data) + view.base + view.tensor.offset;
}

struct Data {
    const Tensor& t;
    char* ptr;
    bool half;

    explicit Data(const View& view)
        : t(view.tensor), ptr(address(view)), half(t.dtype == "float16") {}
    Bytes index(Bytes a, Bytes b) const { return a*t.strides[0] + b*t.strides[1]; }
    Bytes index(Bytes a, Bytes b, Bytes c) const { return index(a,b) + c*t.strides[2]; }
    Bytes index(Bytes a, Bytes b, Bytes c, Bytes d) const { return index(a,b,c) + d*t.strides[3]; }
    float get(Bytes at) const {
        if (half) {
            uint16_t v;
            std::memcpy(&v, ptr + at*2, 2);
            return from_half(v);
        }
        float v;
        std::memcpy(&v, ptr + at*4, 4);
        return v;
    }
    void put(Bytes at, float x) const {
        if (half) {
            const auto v = to_half(x);
            std::memcpy(ptr + at*2, &v, 2);
        } else std::memcpy(ptr + at*4, &x, 4);
    }
    int64_t label(Bytes batch, Bytes row) const {
        int64_t v;
        std::memcpy(&v,ptr+index(batch,row)*8,8);
        return v;
    }
    float matrix(Bytes row, Bytes col) const {
        if (t.physical_layout != "n32_k32_pair_v1") return get(index(row,col));
        const auto blocks = (t.logical_shape[0]+31)/32;
        return get(((col/32)*blocks+row/32)*1024+(row%32/2)*64+2*(col%32)+row%2);
    }
};

class Scratch {
    char* ptr_;
    Bytes size_, offset_ = 0;
public:
    explicit Scratch(const View& view) : ptr_(address(view)), size_(view.tensor.elements()) {}
    template<class T> std::span<T> take(Bytes count) {
        const auto at = align_up(offset_, alignof(T));
        offset_ = checked_add(at, checked_mul(count, sizeof(T)));
        require(offset_ <= size_ && reinterpret_cast<uintptr_t>(ptr_+at)%alignof(T)==0,
                "tile workspace is too small or unaligned");
        return {reinterpret_cast<T*>(ptr_+at), size_t(count)};
    }
};

struct Call {
    const Operator& op;
    const Views& views;
    Data in(size_t i) const { return Data(views.at(op.inputs.at(i))); }
    Data out(size_t i=0) const { return Data(views.at(op.outputs.at(i))); }
    Scratch scratch() const { return Scratch(views.at(op.args.at("workspace").get<std::string>())); }
};

struct Attention {
    Bytes seq, h, g, d, t, window, b, q, k, q0, k0, qr, kr, first, blocks, values, scores, groups_per_head;
    bool saved;
    float scale;

    explicit Attention(const Json& a)
        : seq(a.at("seq")), h(a.at("heads")), g(a.at("groups")), d(a.at("depth")),
          t(a.at("tile")), window(a.at("window")), b(a.at("batch")),
          q(a.value("query", Bytes(0))), k(a.value("key",q)),
          q0(q*t), k0(k*t), qr(std::min(t,seq-q0)), kr(std::min(t,seq-k0)),
          first(first_key(q)), blocks((seq+t-1)/t), values(h*t*d), scores(h*t*t),
          groups_per_head(h/g), saved(a.at("policy")=="saved_p"), scale(1.0f/std::sqrt(float(d))) {}
    Bytes first_key(Bytes query) const {
        return window ? std::max(Bytes(0),(query*t-window+1)/t) : 0;
    }
    Bytes pair(Bytes key) const {
        Bytes index = key - first;
        for (Bytes query=0; query<q; ++query) index += query+1-first_key(query);
        return index;
    }
    Bytes score(Bytes head, Bytes row, Bytes col) const { return (head*t+row)*t+col; }
    Bytes partial(Bytes head, Bytes row, Bytes col) const { return (head*t+row)*d+col; }
    Bytes seq_value(Bytes head, Bytes row, Bytes col) const { return (head*seq+row)*d+col; }
    bool visible(Bytes row, Bytes col) const {
        return col <= row && (!window || col >= row-window+1);
    }
    void qk(const Call& call, std::span<float> out) const {
        auto query = call.in(0), key = call.in(1);
        for (Bytes i=0; i<h; ++i) for (Bytes r=0; r<qr; ++r) for (Bytes c=0; c<kr; ++c) {
            float sum = -std::numeric_limits<float>::infinity();
            if (visible(q0+r,k0+c)) {
                sum = 0;
                for (Bytes j=0; j<d; ++j)
                    sum += query.get(query.index(b,i,q0+r,j))*key.get(key.index(b,i/groups_per_head,k0+c,j));
                sum *= scale;
            }
            out[score(i,r,c)] = sum;
        }
    }
};

inline void attention_forward(const Call& call, Kind op, const Attention& a) {
    auto scratch = call.scratch();
    auto scores = scratch.take<float>(a.scores*(a.saved?a.blocks:1));
    auto pv = scratch.take<float>(a.values);
    auto accum = scratch.take<float>(a.values);
    auto stats = a.saved ? std::span<float>() : scratch.take<float>(3*a.h*a.t);
    auto output = a.saved ? std::span<uint16_t>() : scratch.take<uint16_t>(a.h*a.seq*a.d);
    auto lse = a.saved ? std::span<float>() : scratch.take<float>(a.h*a.seq);
    switch (op) {
    case Kind::qk:
        if (a.k==a.first) {
            std::ranges::fill(accum,0.0f);
            if (!a.saved) {
                std::fill_n(stats.begin(),a.h*a.t,-std::numeric_limits<float>::infinity());
                std::fill(stats.begin()+a.h*a.t,stats.end(),0.0f);
            }
        }
        a.qk(call,scores.subspan(a.saved?a.k*a.scores:0,a.scores));
        break;
    case Kind::online_softmax:
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) {
            auto* row = scores.data()+a.score(h,r,0);
            const auto index = h*a.t+r;
            auto& max = stats[index];
            auto& sum = stats[a.h*a.t+index];
            auto& rescale = stats[2*a.h*a.t+index];
            const float next = std::max(max,*std::max_element(row,row+a.kr));
            rescale = std::isfinite(max) ? std::exp(max-next) : 0;
            sum *= rescale;
            for (Bytes c=0; c<a.kr; ++c) {
                row[c] = std::isfinite(next) ? std::exp(row[c]-next) : 0;
                sum += row[c];
            }
            max = next;
        }
        break;
    case Kind::save_p: {
        auto logsum=call.out(1), ph=call.out(2), pf=call.out(3);
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) {
            float max=-std::numeric_limits<float>::infinity(), sum=0;
            for (Bytes k=a.first; k<=a.q; ++k) {
                const auto* row = scores.data()+k*a.scores+a.score(h,r,0);
                const auto cols = std::min(a.t,a.seq-k*a.t);
                max=std::max(max,*std::max_element(row,row+cols));
            }
            for (Bytes k=a.first; k<=a.q; ++k) {
                const auto* row=scores.data()+k*a.scores+a.score(h,r,0);
                for (Bytes c=0; c<std::min(a.t,a.seq-k*a.t); ++c) sum+=std::exp(row[c]-max);
            }
            const float l=max+std::log(sum);
            logsum.put(logsum.index(a.b,h,a.q0+r),l);
            for (Bytes k=a.first; k<=a.q; ++k) {
                const auto* row=scores.data()+k*a.scores+a.score(h,r,0);
                const auto base=a.pair(k)*a.scores+a.score(h,r,0);
                for (Bytes c=0; c<std::min(a.t,a.seq-k*a.t); ++c) {
                    const float p=std::exp(row[c]-l);
                    ph.put(ph.index(a.b,base+c),p);
                    pf.put(pf.index(a.b,base+c),p);
                }
            }
        }
        break;
    }
    case Kind::pv: {
        auto v=call.in(1);
        auto p=call.in(0);
        const auto base=a.saved ? a.pair(a.k)*a.scores : 0;
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) for (Bytes j=0; j<a.d; ++j) {
            float sum=0;
            for (Bytes c=0; c<a.kr; ++c) {
                const auto at=a.score(h,r,c);
                sum+=(a.saved ? p.get(p.index(a.b,base+at)) : scores[at])*v.get(v.index(a.b,h/a.groups_per_head,a.k0+c,j));
            }
            pv[a.partial(h,r,j)]=sum;
        }
        break;
    }
    case Kind::add_pv:
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) for (Bytes j=0; j<a.d; ++j) {
            const auto i=a.partial(h,r,j);
            const float factor=a.saved?1:stats[2*a.h*a.t+h*a.t+r];
            accum[i]=factor*accum[i]+pv[i];
        }
        break;
    case Kind::store:
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) {
            const auto sum=stats[a.h*a.t+h*a.t+r];
            lse[h*a.seq+a.q0+r]=stats[h*a.t+r]+std::log(sum);
            for (Bytes j=0; j<a.d; ++j)
                output[a.seq_value(h,a.q0+r,j)]=to_half(accum[a.partial(h,r,j)]/sum);
        }
        break;
    case Kind::publish: {
        auto out=call.out();
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<(a.saved?a.qr:a.seq); ++r)
            for (Bytes j=0; j<a.d; ++j)
                out.put(out.index(a.b,a.saved?a.q0+r:r,h,j),
                        a.saved?accum[a.partial(h,r,j)]:from_half(output[a.seq_value(h,r,j)]));
        if (!a.saved) {
            auto out_lse=call.out(1);
            for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.seq; ++r)
                out_lse.put(out_lse.index(a.b,h,r),lse[h*a.seq+r]);
        }
        break;
    }
    default:
        throw std::runtime_error("invalid forward attention stage");
    }
}

inline void attention_backward(const Call& call, Kind op, const Attention& a) {
    auto scratch=call.scratch();
    auto ds=scratch.take<float>(a.scores*(a.saved?a.blocks:1));
    auto p=a.saved ? std::span<float>() : scratch.take<float>(a.scores);
    auto part=scratch.take<float>(a.values);
    auto dq=scratch.take<float>(a.values);
    auto dk=scratch.take<float>(a.g*a.seq*a.d);
    auto dv=scratch.take<float>(a.g*a.seq*a.d);
    auto delta=a.saved ? std::span<float>() : scratch.take<float>(a.h*a.t);
    const bool grad_v=call.op.args.at("grad_v").get<bool>();
    const bool start_tile=op==Kind::restore_qk ||
        (a.saved && (op==Kind::dv || (!grad_v && op==Kind::dp)));
    if (start_tile && a.k==a.first) {
        std::ranges::fill(dq,0.0f);
        if (a.q==0) {
            std::ranges::fill(dk,0.0f);
            std::ranges::fill(dv,0.0f);
        }
    }
    const auto ds_base=a.saved?a.k*a.scores:0;
    switch (op) {
    case Kind::delta: {
        auto o=call.in(0), dy=call.in(1);
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) {
            float sum=0;
            for (Bytes j=0; j<a.d; ++j)
                sum+=o.get(o.index(a.b,a.q0+r,h,j))*dy.get(dy.index(a.b,a.q0+r,h,j));
            delta[h*a.t+r]=sum;
        }
        break;
    }
    case Kind::restore_qk:
        a.qk(call,p);
        break;
    case Kind::restore_p: {
        auto lse=call.in(1);
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r)
            for (Bytes c=0; c<a.kr; ++c) {
                auto& v=p[a.score(h,r,c)];
                v=std::exp(v-lse.get(lse.index(a.b,h,a.q0+r)));
            }
        break;
    }
    case Kind::dv: {
        auto dy=call.in(0);
        auto saved=call.in(a.saved?2:1);
        const auto base=a.saved?a.pair(a.k)*a.scores:0;
        for (Bytes group=0; group<a.g; ++group) for (Bytes c=0; c<a.kr; ++c) for (Bytes j=0; j<a.d; ++j) {
            float sum=0;
            for (Bytes h=group*a.groups_per_head; h<(group+1)*a.groups_per_head; ++h)
                for (Bytes r=0; r<a.qr; ++r) {
                    const auto i=a.score(h,r,c);
                    sum+=(a.saved?saved.get(saved.index(a.b,base+i)):p[i])*dy.get(dy.index(a.b,a.q0+r,h,j));
                }
            part[a.partial(group,c,j)]=sum;
        }
        break;
    }
    case Kind::dp: {
        auto dy=call.in(0), v=call.in(1);
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) for (Bytes c=0; c<a.kr; ++c) {
            float sum=0;
            for (Bytes j=0; j<a.d; ++j)
                sum+=dy.get(dy.index(a.b,a.q0+r,h,j))*v.get(v.index(a.b,h/a.groups_per_head,a.k0+c,j));
            ds[ds_base+a.score(h,r,c)]=sum;
        }
        break;
    }
    case Kind::backward_softmax: {
        auto saved=call.in(a.saved?1:0);
        const auto first=a.saved?a.first:a.k;
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) {
            float dot=0;
            if (a.saved) {
                for (Bytes k=first; k<=a.k; ++k) for (Bytes c=0; c<std::min(a.t,a.seq-k*a.t); ++c) {
                    const auto i=a.score(h,r,c);
                    dot+=saved.get(saved.index(a.b,a.pair(k)*a.scores+i))*ds[k*a.scores+i];
                }
            } else dot=delta[h*a.t+r];
            for (Bytes k=first; k<=a.k; ++k) for (Bytes c=0; c<std::min(a.t,a.seq-k*a.t); ++c) {
                const auto i=a.score(h,r,c);
                auto& v=ds[(a.saved?k*a.scores:0)+i];
                const auto prob=a.saved?saved.get(saved.index(a.b,a.pair(k)*a.scores+i)):p[i];
                v=prob*(v-dot)*a.scale;
            }
        }
        break;
    }
    case Kind::dq: {
        auto k=call.in(0);
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) for (Bytes j=0; j<a.d; ++j) {
            float sum=0;
            for (Bytes c=0; c<a.kr; ++c)
                sum+=ds[ds_base+a.score(h,r,c)]*k.get(k.index(a.b,h/a.groups_per_head,a.k0+c,j));
            part[a.partial(h,r,j)]=sum;
        }
        break;
    }
    case Kind::dk: {
        auto q=call.in(0);
        for (Bytes group=0; group<a.g; ++group) for (Bytes c=0; c<a.kr; ++c) for (Bytes j=0; j<a.d; ++j) {
            float sum=0;
            for (Bytes h=group*a.groups_per_head; h<(group+1)*a.groups_per_head; ++h)
                for (Bytes r=0; r<a.qr; ++r)
                    sum+=ds[ds_base+a.score(h,r,c)]*q.get(q.index(a.b,h,a.q0+r,j));
            part[a.partial(group,c,j)]=sum;
        }
        break;
    }
    case Kind::add_dq:
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) for (Bytes j=0; j<a.d; ++j) {
            const auto i=a.partial(h,r,j);
            dq[i]+=part[i];
        }
        break;
    case Kind::add_dv:
    case Kind::add_dk: {
        auto target=op==Kind::add_dv?dv:dk;
        for (Bytes g=0; g<a.g; ++g) for (Bytes c=0; c<a.kr; ++c) for (Bytes j=0; j<a.d; ++j)
            target[a.seq_value(g,a.k0+c,j)]+=part[a.partial(g,c,j)];
        break;
    }
    case Kind::publish_q: {
        auto out=call.out();
        for (Bytes h=0; h<a.h; ++h) for (Bytes r=0; r<a.qr; ++r) for (Bytes j=0; j<a.d; ++j)
            out.put(out.index(a.b,h,a.q0+r,j),dq[a.partial(h,r,j)]);
        break;
    }
    case Kind::publish_kv:
        for (size_t i=0; i<call.op.outputs.size(); ++i) {
            auto out=call.out(i);
            auto src=i==0 && call.op.args.at("grad_k").get<bool>()?dk:dv;
            for (Bytes g=0; g<a.g; ++g) for (Bytes r=0; r<a.seq; ++r) for (Bytes j=0; j<a.d; ++j)
                out.put(out.index(a.b,g,r,j),src[a.seq_value(g,r,j)]);
        }
        break;
    default:
        throw std::runtime_error("invalid backward attention stage");
    }
}

inline void vocabulary(const Call& call, Kind op) {
    const auto& a=call.op.args;
    const Bytes b=a.at("batch"), first=a.at("first_row"), rows=a.at("active_rows"),
        seq=a.at("seq"), vocab=a.at("vocab"), hidden=a.at("hidden"), capacity=a.at("capacity"),
        col=a.value("col",Bytes(0)), width=a.value("width",vocab);
    auto scratch=call.scratch();
    auto data=scratch.take<uint16_t>(capacity*vocab);
    auto input_grad=scratch.take<float>(capacity*hidden);
    switch (op) {
    case Kind::logits:
    case Kind::lora_logits: {
        auto x=call.in(0), w=call.in(1);
        const auto rank=op==Kind::logits?hidden:x.t.shape.back();
        const auto scale=a.value("scale",1.0f);
        for (Bytes r=0; r<rows; ++r) for (Bytes c=0; c<width; ++c) {
            float sum=0;
            for (Bytes j=0; j<rank; ++j)
                sum+=x.get(x.index(b,first+r,j))*
                     (op==Kind::logits?w.matrix(j,c):w.get(w.index(col+c,j)));
            auto& out=data[r*vocab+col+c];
            out=to_half(op==Kind::logits?sum:from_half(out)+scale*sum);
        }
        break;
    }
    case Kind::ce: {
        auto labels=call.in(0), loss=call.out(1);
        Bytes valid=0;
        for (Bytes sample=0; sample<labels.t.shape[0]; ++sample)
            for (Bytes r=1; r<seq; ++r) if (labels.label(sample,r)!=-100) ++valid;
        require(valid>0,"no vocabulary targets");
        double total=first || b ? loss.get(0) : 0;
        for (Bytes r=0; r<rows; ++r) {
            auto row=data.subspan(r*vocab,vocab);
            const auto target=first+r+1<seq?labels.label(b,first+r+1):-100;
            if (target==-100) {
                std::ranges::fill(row,0);
                continue;
            }
            require(target>=0 && target<vocab,"vocabulary target out of range");
            const auto max=from_half(*std::max_element(row.begin(),row.end(),
                [](uint16_t x,uint16_t y){return from_half(x)<from_half(y);}));
            double sum=0;
            for (const auto h:row) sum+=std::exp(from_half(h)-max);
            total+=(std::log(sum)+max-from_half(row[target]))/valid;
            for (Bytes c=0; c<vocab; ++c)
                row[c]=to_half(float((std::exp(from_half(row[c])-max)/sum-(c==target))/valid));
        }
        loss.put(0,float(total));
        std::ranges::fill(input_grad,0.0f);
        break;
    }
    case Kind::dx: {
        auto w=call.in(1);
        for (Bytes r=0; r<rows; ++r) for (Bytes j=0; j<hidden; ++j) {
            float sum=0;
            for (Bytes c=0; c<width; ++c) sum+=from_half(data[r*vocab+col+c])*w.matrix(c,j);
            input_grad[r*hidden+j]+=sum;
        }
        break;
    }
    case Kind::dw:
    case Kind::lora_grad: {
        auto x=call.in(1);
        const auto rank=x.t.shape.back();
        auto dw=call.out(op==Kind::dw?0:1);
        const auto scale=a.value("scale",1.0f);
        for (Bytes c=0; c<width; ++c) for (Bytes j=0; j<rank; ++j) {
            float sum=0;
            for (Bytes r=0; r<rows; ++r)
                sum+=from_half(data[r*vocab+col+c])*x.get(x.index(b,first+r,j));
            const auto at=dw.index(col+c,j);
            dw.put(at,(first || b ? dw.get(at) : 0)+scale*sum);
        }
        if (op==Kind::lora_grad) {
            auto w=call.in(2), dz=call.out(0);
            for (Bytes r=0; r<rows; ++r) for (Bytes j=0; j<rank; ++j) {
                float sum=0;
                for (Bytes c=0; c<width; ++c)
                    sum+=from_half(data[r*vocab+col+c])*w.get(w.index(col+c,j));
                const auto at=dz.index(b,first+r,j);
                dz.put(at,(col?dz.get(at):0)+scale*sum);
            }
        }
        break;
    }
    case Kind::publish_dx: {
        auto dx=call.out();
        for (Bytes r=0; r<rows; ++r) for (Bytes j=0; j<hidden; ++j)
            dx.put(dx.index(b,first+r,j),input_grad[r*hidden+j]);
        break;
    }
    default:
        throw std::runtime_error("invalid vocabulary stage");
    }
}

inline PreparedKernel prepare(const Operator& op, Kind stage) {
    return [op,stage](Views& views) {
        const Call call{op,views};
        if (stage>=Kind::logits) vocabulary(call,stage);
        else {
            const Attention args(op.args);
            if (stage<=Kind::publish) attention_forward(call,stage,args);
            else attention_backward(call,stage,args);
        }
    };
}

inline bool valid_operands(const Trace& trace, const Operator& op, Kind stage) {
    const auto& args=op.args;
    const Bytes batch=args.at("batch"), seq=args.at("seq");
    auto at=[&](const std::vector<std::string>& ids,size_t i) -> const Tensor* {
        return i<ids.size()?&trace.tensors.at(ids[i]):nullptr;
    };
    auto by_batch=[&](const Tensor* t,std::initializer_list<Bytes> shape,std::string_view dtype="float16") {
        return t && t->dtype==dtype && t->shape.size()==shape.size()+1 && t->shape[0]>batch &&
               std::equal(shape.begin(),shape.end(),t->shape.begin()+1);
    };
    auto in=[&](size_t i){return at(op.inputs,i);};
    auto out=[&](size_t i){return at(op.outputs,i);};
    auto matrix=[](const Tensor* t,Bytes rows,Bytes cols,bool packed=false) {
        if (!t || t->dtype!="float16") return false;
        if (t->physical_layout=="n32_k32_pair_v1")
            return packed && t->logical_shape==std::vector<Bytes>{rows,cols} &&
                   t->elements()==checked_mul(align_up(rows,32),align_up(cols,32));
        return t->shape==std::vector<Bytes>{rows,cols};
    };
    if (stage>=Kind::logits) {
        const Bytes vocab=args.at("vocab"), hidden=args.at("hidden"), width=args.value("width",vocab);
        switch(stage) {
        case Kind::logits: return by_batch(in(0),{seq,hidden}) && matrix(in(1),hidden,width,true);
        case Kind::lora_logits:
        case Kind::lora_grad: {
            const auto* z=in(stage==Kind::lora_logits?0:1);
            if (!z || z->shape.size()!=3 || z->shape.back()<=0) return false;
            const auto rank=z->shape.back();
            if (!by_batch(z,{seq,rank}) || !matrix(in(stage==Kind::lora_logits?1:2),vocab,rank)) return false;
            return stage==Kind::lora_logits || (by_batch(out(0),{seq,rank}) && matrix(out(1),vocab,rank));
        }
        case Kind::ce:
            return by_batch(in(0),{seq},"int64") && out(1) && out(1)->dtype=="float32" && out(1)->elements()==1;
        case Kind::dx: return matrix(in(1),width,hidden,true);
        case Kind::dw: return by_batch(in(1),{seq,hidden}) && matrix(out(0),vocab,hidden);
        case Kind::publish_dx: return by_batch(out(0),{seq,hidden});
        default: return false;
        }
    }
    const Attention a(args);
    if (a.k<a.first || (stage>Kind::publish &&
        (!args.contains("grad_k") || !args["grad_k"].is_boolean() ||
         !args.contains("grad_v") || !args["grad_v"].is_boolean()))) return false;
    auto saved_p=[&](const Tensor* t,std::string_view dtype) {
        Bytes pairs=0;
        for (Bytes query=0; query<a.blocks; ++query)
            pairs=checked_add(pairs,query+1-a.first_key(query));
        return by_batch(t,{checked_mul(pairs,a.scores)},dtype);
    };
    switch (stage) {
    case Kind::qk:
    case Kind::restore_qk: return by_batch(in(0),{a.h,seq,a.d}) && by_batch(in(1),{a.g,seq,a.d});
    case Kind::save_p: return a.saved && by_batch(out(1),{a.h,seq},"float32") &&
                                saved_p(out(2),"float16") && saved_p(out(3),"float32");
    case Kind::pv: return (!a.saved || saved_p(in(0),"float16")) && by_batch(in(1),{a.g,seq,a.d});
    case Kind::publish: return by_batch(out(0),{seq,a.h,a.d}) &&
                                 (a.saved || by_batch(out(1),{a.h,seq},"float32"));
    case Kind::delta: return by_batch(in(0),{seq,a.h,a.d}) && by_batch(in(1),{seq,a.h,a.d});
    case Kind::restore_p: return !a.saved && by_batch(in(1),{a.h,seq},"float32");
    case Kind::dv: return by_batch(in(0),{seq,a.h,a.d}) && (!a.saved || saved_p(in(2),"float16"));
    case Kind::dp: return by_batch(in(0),{seq,a.h,a.d}) && by_batch(in(1),{a.g,seq,a.d});
    case Kind::backward_softmax: return !a.saved || saved_p(in(1),"float32");
    case Kind::dq: return by_batch(in(0),{a.g,seq,a.d});
    case Kind::dk: return by_batch(in(0),{a.h,seq,a.d});
    case Kind::publish_q: return by_batch(out(0),{a.h,seq,a.d});
    case Kind::publish_kv:
        return op.outputs.size()==size_t(args.at("grad_k").get<bool>()+args.at("grad_v").get<bool>()) &&
               by_batch(out(0),{a.g,seq,a.d}) && (op.outputs.size()==1 || by_batch(out(1),{a.g,seq,a.d}));
    case Kind::online_softmax:
    case Kind::store: return !a.saved;
    default: return true;
    }
}
}
