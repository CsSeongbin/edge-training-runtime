#include "train.hpp"
#include "fp16.hpp"
#include "json.hpp"
#include "support/qnn_bridge_abi.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace llama_train {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

Json read_json(const fs::path& path) {
    std::ifstream file(path);
    check(bool(file), "cannot open " + path.string());
    return Json::parse(file);
}

struct Matrix {
    size_t rows, cols;
    Vec values;
    Matrix(size_t r, size_t c) : rows(r), cols(c), values(r*c) {}
};

class Matmul {
    using Key = std::array<uint32_t, 5>;
    struct Session { void *handle; TvQnnBridgeBuffers buffers; };
#ifdef _WIN32
    HMODULE library_ = nullptr;
#else
    void* library_ = nullptr;
#endif
    TvQnnBridgeApiV1 api_{};
    void* runtime_ = nullptr;
    size_t tile_ = 512;
    std::map<Key,Session> graphs_;
    size_t calls_ = 0;

    void clear() {
        for (auto& [key, session] : graphs_) api_.release(session.handle);
        if (runtime_) api_.destroy(runtime_);
#ifdef _WIN32
        if (library_) FreeLibrary(library_);
#else
        if (library_) dlclose(library_);
#endif
    }

    Session& graph(uint32_t m, uint32_t n, uint32_t k, bool ta, bool tb) {
        const Key key{m,n,k,ta,tb};
        if (auto it = graphs_.find(key); it != graphs_.end()) return it->second;
        TvQnnBridgeGraphDesc d{};
        d.struct_size = sizeof(d); d.op = TV_QNN_BRIDGE_OP_MM; d.dtype_bits = 16;
        d.a_rank = d.b_rank = d.out_rank = 2;
        d.transpose_in0 = ta; d.transpose_in1 = tb;
        d.a_dims[0] = ta?k:m; d.a_dims[1] = ta?m:k;
        d.b_dims[0] = tb?n:k; d.b_dims[1] = tb?k:n;
        d.out_dims[0] = m; d.out_dims[1] = n;
        Session s{};
        uint32_t hit = 0;
        check(api_.prepare(runtime_, &d, &s.handle, &hit) == 0 && s.handle,
              "dynamic native QNN MatMul preparation failed");
        try {
            s.buffers.struct_size = sizeof(s.buffers);
            check(api_.get_buffers(s.handle, &s.buffers) == 0 &&
                  s.buffers.input_a && s.buffers.input_b && s.buffers.output &&
                  s.buffers.input_a_bytes == 2ull*m*k && s.buffers.input_b_bytes == 2ull*k*n &&
                  s.buffers.output_bytes == 2ull*m*n, "QNN MatMul buffer geometry");
            return graphs_.emplace(key,s).first->second;
        } catch (...) { api_.release(s.handle); throw; }
    }

public:
    Matmul(const Json& device, bool full) {
        if (!full && !device.contains("qnn_bridge_library")) return;
        check(device.contains("qnn_bridge_library") && device.contains("qnn_backend_library"),
              "Full fine-tuning requires a native QNN HTP bridge");
        const auto path = device.at("qnn_bridge_library").get<std::string>();
        const auto backend = device.at("qnn_backend_library").get<std::string>();
        check(fs::path(backend).filename() == "libQnnHtp.so", "use the QNN HTP backend");
        tile_ = device.value("training_qnn_tile", size_t(512));
        check(tile_ && tile_ <= 512, "training_qnn_tile must be in [1, 512]");
#ifdef _WIN32
        library_ = LoadLibraryW(fs::path(path).c_str());
        auto get = library_ ? reinterpret_cast<TvQnnBridgeGetApiFn>(GetProcAddress(library_, "tv_qnn_bridge_get_api")) : nullptr;
#else
        library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        auto get = library_ ? reinterpret_cast<TvQnnBridgeGetApiFn>(dlsym(library_, "tv_qnn_bridge_get_api")) : nullptr;
#endif
        try {
            api_.struct_size = sizeof(api_);
            check(get && get(TV_QNN_BRIDGE_ABI_VERSION,&api_) == 0 &&
                  api_.abi_version == TV_QNN_BRIDGE_ABI_VERSION &&
                  api_.create && api_.destroy && api_.prepare && api_.get_buffers &&
                  api_.execute && api_.release, "native QNN bridge unavailable or incompatible");
            TvQnnBridgeCreateOptions options{sizeof(options),backend.c_str(),1,0};
            check(api_.create(&options,&runtime_) == 0 && runtime_, "cannot initialize QNN HTP");
        } catch (...) { clear(); throw; }
    }
    ~Matmul() { clear(); }
    size_t qnn_calls() const { return calls_; }
    std::string build_id() const { return api_.bridge_build_id ? api_.bridge_build_id : ""; }

    Matrix multiply(const Matrix& a, const Matrix& b, bool ta=false, bool tb=false) {
        const auto m = ta?a.cols:a.rows, k = ta?a.rows:a.cols, n = tb?b.rows:b.cols;
        check(k == (tb?b.cols:b.rows), "MatMul shape mismatch");
        Matrix c(m,n);
        auto av = [&](size_t i,size_t z) {return a.values[ta?z*a.cols+i:i*a.cols+z];};
        auto bv = [&](size_t z,size_t j) {return b.values[tb?j*b.cols+z:z*b.cols+j];};
        if (!runtime_) {
            for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j)
                for (size_t z=0;z<k;++z) c.values[i*n+j] += av(i,z)*bv(z,j);
            return c;
        }
        for (size_t i=0;i<m;i+=tile_) for (size_t j=0;j<n;j+=tile_)
            for (size_t z=0;z<k;z+=tile_) {
                const auto mm=std::min(tile_,m-i), nn=std::min(tile_,n-j), kk=std::min(tile_,k-z);
                auto& s=graph(uint32_t(mm),uint32_t(nn),uint32_t(kk),ta,tb);
                auto* pa=static_cast<uint16_t*>(s.buffers.input_a);
                auto* pb=static_cast<uint16_t*>(s.buffers.input_b);
                for (size_t r=0;r<mm;++r) for (size_t t=0;t<kk;++t)
                    pa[ta?t*mm+r:r*kk+t]=to_half(av(i+r,z+t));
                for (size_t t=0;t<kk;++t) for (size_t q=0;q<nn;++q)
                    pb[tb?q*kk+t:t*nn+q]=to_half(bv(z+t,j+q));
                TvQnnBridgeExecuteStats stats{};
                stats.struct_size=sizeof(stats);
                check(api_.execute(s.handle,&stats)==0 && stats.bridge_status==0 && stats.qnn_status==0,
                      "native QNN MatMul failed");
                ++calls_;
                const auto* pc=static_cast<uint16_t*>(s.buffers.output);
                for (size_t r=0;r<mm;++r) for (size_t q=0;q<nn;++q)
                    c.values[(i+r)*n+j+q]+=from_half(pc[r*nn+q]);
            }
        return c;
    }
};

struct Value {
    std::optional<Matrix> owned;
    const Matrix& data;
    Matrix grad;
    bool trainable;
    Value(Matrix&& value,bool needs_grad)
        : owned(std::move(value)),data(*owned),
          grad(needs_grad?data.rows:0,needs_grad?data.cols:0),trainable(needs_grad) {}
    Value(const Matrix& value,bool needs_grad)
        : data(value),grad(needs_grad?data.rows:0,needs_grad?data.cols:0),trainable(needs_grad) {}
};
using V = Value*;

class Tape {
    Matmul& mm_;
    std::vector<std::unique_ptr<Value>> values_;
    std::vector<std::function<void()>> backward_;

    static void accumulate(V v,const Matrix& g) {
        if (v->trainable) for (size_t i=0;i<g.values.size();++i) v->grad.values[i]+=g.values[i];
    }
    V record(Matrix data,bool trainable,const std::function<void(V)>& backward) {
        values_.push_back(std::make_unique<Value>(std::move(data),trainable));
        V v=values_.back().get();
        if (trainable) backward_.push_back([v,backward]{backward(v);});
        return v;
    }

public:
    explicit Tape(Matmul& mm):mm_(mm) {}
    V parameter(const Matrix& data,bool needs_grad) {
        values_.push_back(std::make_unique<Value>(data,needs_grad));
        return values_.back().get();
    }
    void backward(V loss) {
        check(loss->trainable && loss->grad.values.size()==1,"training loss gradient");
        loss->grad.values[0]=1;
        for (auto it=backward_.rbegin();it!=backward_.rend();++it) (*it)();
    }
    V matmul(V a,V b,bool ta=false,bool tb=false) {
        return record(mm_.multiply(a->data,b->data,ta,tb),a->trainable||b->trainable,
            [=,this](V c) {
                if (a->trainable)
                    accumulate(a,ta?mm_.multiply(b->data,c->grad,tb,true):
                                    mm_.multiply(c->grad,b->data,false,!tb));
                if (b->trainable)
                    accumulate(b,tb?mm_.multiply(c->grad,a->data,true,ta):
                                    mm_.multiply(a->data,c->grad,!ta,false));
            });
    }
    V add(V a,V b) {
        check(a->data.rows==b->data.rows && a->data.cols==b->data.cols,"residual shape");
        Matrix out=a->data;
        for(size_t i=0;i<out.values.size();++i) out.values[i]+=b->data.values[i];
        return record(std::move(out),a->trainable||b->trainable,[=](V v){
            accumulate(a,v->grad); accumulate(b,v->grad);
        });
    }
    V scale(V x,float s) {
        Matrix out=x->data;
        for (float& f:out.values) f*=s;
        return record(std::move(out),x->trainable,[=](V v){
            for(size_t i=0;i<v->grad.values.size();++i) x->grad.values[i]+=s*v->grad.values[i];
        });
    }
    V swiglu(V a,V b) {
        Matrix out=a->data;
        for(size_t i=0;i<out.values.size();++i) {
            float x=a->data.values[i];
            out.values[i]=x/(1+std::exp(-x))*b->data.values[i];
        }
        return record(std::move(out),a->trainable||b->trainable,[=](V v){
            for(size_t i=0;i<v->grad.values.size();++i) {
                const auto x=a->data.values[i], s=1/(1+std::exp(-x)), dy=v->grad.values[i];
                if(a->trainable) a->grad.values[i]+=dy*b->data.values[i]*s*(1+x*(1-s));
                if(b->trainable) b->grad.values[i]+=dy*x*s;
            }
        });
    }
    V rmsnorm(V x,V w,float eps) {
        const auto cols=x->data.cols;
        Matrix out=x->data;
        Vec inv(x->data.rows);
        for(size_t row=0;row<x->data.rows;++row) {
            float ss=0;
            for(size_t col=0;col<cols;++col) { auto t=x->data.values[row*cols+col]; ss+=t*t; }
            inv[row]=1/std::sqrt(ss/float(cols)+eps);
            for(size_t col=0;col<cols;++col) out.values[row*cols+col]*=inv[row]*w->data.values[col];
        }
        return record(std::move(out),x->trainable||w->trainable,[=](V v){
            for(size_t row=0;row<x->data.rows;++row) {
                float dot=0; const float r=inv[row];
                for(size_t col=0;col<cols;++col) {
                    const auto i=row*cols+col;
                    dot+=v->grad.values[i]*w->data.values[col]*x->data.values[i];
                }
                for(size_t col=0;col<cols;++col) {
                    const auto i=row*cols+col;
                    const auto t=x->data.values[i], dy=v->grad.values[i];
                    if(x->trainable) x->grad.values[i]+=r*(dy*w->data.values[col]-t*r*r*dot/float(cols));
                    if(w->trainable) w->grad.values[col]+=dy*t*r;
                }
            }
        });
    }
    V embedding(V w,const std::vector<int>& ids) {
        const auto cols=w->data.cols;
        Matrix out(ids.size(),cols);
        for(size_t i=0;i<ids.size();++i)
            std::copy_n(w->data.values.begin()+ids[i]*cols,cols,out.values.begin()+i*cols);
        return record(std::move(out),w->trainable,[=](V v){
            for(size_t i=0;i<ids.size();++i) for(size_t j=0;j<cols;++j)
                w->grad.values[ids[i]*cols+j]+=v->grad.values[i*cols+j];
        });
    }
    V head(V x,size_t width,size_t h,const Vec& frequencies) {
        Matrix out(x->data.rows,width);
        for(size_t row=0;row<out.rows;++row) {
            const auto start=row*x->data.cols+h*width;
            std::copy_n(x->data.values.begin()+start,width,out.values.begin()+row*width);
            for(size_t j=0;j<frequencies.size();++j) {
                const float c=std::cos(row*frequencies[j]),s=std::sin(row*frequencies[j]);
                const auto i=row*width+j, k=i+width/2;
                const float a=out.values[i], b=out.values[k];
                out.values[i]=c*a-s*b; out.values[k]=s*a+c*b;
            }
        }
        return record(std::move(out),x->trainable,[=](V v){
            for(size_t row=0;row<x->data.rows;++row) {
                const auto dest=row*x->data.cols+h*width, src=row*width;
                if(frequencies.empty()) {
                    for(size_t j=0;j<width;++j) x->grad.values[dest+j]+=v->grad.values[src+j];
                } else for(size_t j=0;j<width/2;++j) {
                    const float c=std::cos(row*frequencies[j]),s=std::sin(row*frequencies[j]);
                    const float a=v->grad.values[src+j], b=v->grad.values[src+j+width/2];
                    x->grad.values[dest+j]+=c*a+s*b;
                    x->grad.values[dest+j+width/2]+=-s*a+c*b;
                }
            }
        });
    }
    V join(const std::vector<V>& heads) {
        const auto width=heads.at(0)->data.cols;
        Matrix out(heads[0]->data.rows,width*heads.size());
        for(size_t h=0;h<heads.size();++h) for(size_t row=0;row<out.rows;++row)
            std::copy_n(heads[h]->data.values.begin()+row*width,width,
                        out.values.begin()+row*out.cols+h*width);
        const bool train=std::any_of(heads.begin(),heads.end(),[](V v){return v->trainable;});
        return record(std::move(out),train,[=](V v){
            for(size_t h=0;h<heads.size();++h) if(heads[h]->trainable)
                for(size_t row=0;row<v->data.rows;++row) for(size_t j=0;j<width;++j)
                    heads[h]->grad.values[row*width+j]+=v->grad.values[row*v->data.cols+h*width+j];
        });
    }
    V causal_softmax(V x) {
        Matrix out(x->data.rows,x->data.cols);
        for(size_t row=0;row<out.rows;++row) {
            auto start=x->data.values.begin()+row*out.cols;
            float peak=*std::max_element(start,start+row+1), sum=0;
            for(size_t j=0;j<=row;++j) sum+=(out.values[row*out.cols+j]=std::exp(start[j]-peak));
            for(size_t j=0;j<=row;++j) out.values[row*out.cols+j]/=sum;
        }
        return record(std::move(out),x->trainable,[=](V v){
            for(size_t row=0;row<v->data.rows;++row) {
                const auto off=row*v->data.cols;
                float dot=0;
                for(size_t j=0;j<=row;++j) dot+=v->grad.values[off+j]*v->data.values[off+j];
                for(size_t j=0;j<=row;++j) x->grad.values[off+j]+=v->data.values[off+j]*(v->grad.values[off+j]-dot);
            }
        });
    }
    V dropout(V x,float p,std::mt19937& random) {
        if(p==0) return x;
        Matrix out=x->data;
        Vec mask(out.values.size());
        for(size_t i=0;i<mask.size();++i) {
            mask[i]=double(random())/4294967296.0<p?0:1/(1-p);
            out.values[i]*=mask[i];
        }
        return record(std::move(out),x->trainable,[x,mask=std::move(mask)](V v){
            for(size_t i=0;i<mask.size();++i) x->grad.values[i]+=mask[i]*v->grad.values[i];
        });
    }
    V loss(V logits,const std::vector<int>& labels,size_t count) {
        const auto cols=logits->data.cols;
        Matrix grad(logits->data.rows,cols);
        double loss_sum=0;
        for(size_t r=0;r+1<labels.size();++r) {
            int y=labels[r+1];
            if(y==-100) continue;
            auto row=logits->data.values.begin()+r*cols;
            auto g=grad.values.begin()+r*cols;
            const float max=*std::max_element(row,row+cols);
            double sum=0;
            for(size_t j=0;j<cols;++j) sum+=(g[j]=std::exp(row[j]-max));
            loss_sum+=double(max)-row[y]+std::log(sum);
            for(size_t j=0;j<cols;++j) g[j]=float((g[j]/sum-(j==size_t(y)?1:0))/count);
        }
        Matrix scalar(1,1); scalar.values[0]=float(loss_sum/count);
        return record(std::move(scalar),logits->trainable,[logits,g=std::move(grad)](V v){
            for(size_t i=0;i<g.values.size();++i) logits->grad.values[i]+=v->grad.values[0]*g.values[i];
        });
    }
};

struct Parameter {
    std::string name;
    Matrix weight;
    Vec first, second;
    bool trainable;
    V current = nullptr;

    Parameter(std::string key,size_t rows,size_t cols,bool train)
        : name(std::move(key)),weight(rows,cols),trainable(train) {
        if(train) {first.resize(rows*cols);second.resize(rows*cols);}
    }
};

void read_vector(std::istream& in,Vec& v) {
    in.read(reinterpret_cast<char*>(v.data()),std::streamsize(v.size()*sizeof(float)));
    check(bool(in),"short model or checkpoint read");
}

void write_vector(std::ostream& out,const Vec& v) {
    out.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(float)));
}

class Model {
    std::map<std::string,Parameter> params_;
    std::vector<std::string> order_;
    size_t heads_,kv_, width_,layers_;
    float eps_,scale_,dropout_;
    Json opt_;
    Vec frequency_;
    bool tied_;
public:
    Model(const Json& package,const fs::path& weights,size_t memory_limit)
        : heads_(package.at("config").at("num_attention_heads")),
          kv_(package.at("config").at("num_key_value_heads")),
          width_(package.at("config").at("head_dim")),
          layers_(package.at("config").at("num_hidden_layers")),
          eps_(package.at("config").at("rms_norm_eps")),
          scale_(package.at("lora").value("scale",0.0f)),
          dropout_(package.at("lora").value("dropout",0.0f)),
          opt_(package.at("optimizer")),
          frequency_(package.at("config").at("rope_frequencies").get<Vec>()),
          tied_(package.at("config").at("tie_word_embeddings")) {
        check(heads_ && kv_ && heads_%kv_==0 && width_ && width_%2==0 &&
              width_/2==frequency_.size() && layers_,"invalid Llama geometry");
        uint64_t resident=0;
        for (const auto& p:package.at("parameters")) {
            uint64_t rows=p.at("rows"), cols=p.at("cols");
            uint64_t copies=p.at("trainable")==true?4:1;
            check(rows && cols && rows<=UINT64_MAX/cols/sizeof(float)/copies,
                  "invalid parameter extent");
            const auto bytes=rows*cols*sizeof(float)*copies;
            check(resident<=memory_limit && bytes<=memory_limit-resident,
                  "resident training parameters exceed available memory");
            resident+=bytes;
        }
        std::ifstream in(weights,std::ios::binary);
        check(bool(in),"cannot open model weights");
        for (const auto& p:package.at("parameters")) {
            const auto key=p.at("name").get<std::string>();
            auto [pos,inserted]=params_.try_emplace(key,key,p.at("rows").get<size_t>(),
                            p.at("cols").get<size_t>(),p.at("trainable").get<bool>());
            check(inserted,"duplicate model parameter "+key);
            read_vector(in,pos->second.weight.values);
            order_.push_back(key);
        }
        check(in.peek()==EOF,"unexpected model weight bytes");
    }

    double step(Matmul& mm,const std::vector<int>& tokens,const std::vector<int>& labels,
                size_t count,uint32_t seed,size_t step,const fs::path& dump) {
        Tape t(mm);
        for (auto& [name,p]:params_) p.current=t.parameter(p.weight,p.trainable);
        auto param=[&](const std::string& name){return params_.at(name).current;};
        std::seed_seq dropout_seed{seed,uint32_t(step),uint32_t(uint64_t(step)>>32),5153u};
        std::mt19937 random(dropout_seed);
        auto project=[&](V x,const std::string& name) {
            const std::string base=name=="lm_head" && tied_?"model.embed_tokens.weight":name+".weight";
            auto out=t.matmul(x,param(base),false,true);
            if(params_.contains(name+".lora_A")) {
                auto a=t.matmul(t.dropout(x,dropout_,random),param(name+".lora_A"),false,true);
                out=t.add(out,t.scale(t.matmul(a,param(name+".lora_B"),false,true),scale_));
            }
            return out;
        };
        auto x=t.embedding(param("model.embed_tokens.weight"),tokens);
        for(size_t l=0;l<layers_;++l) {
            const std::string layer="model.layers."+std::to_string(l);
            auto n=t.rmsnorm(x,param(layer+".input_layernorm.weight"),eps_);
            auto q=project(n,layer+".self_attn.q_proj");
            auto k=project(n,layer+".self_attn.k_proj");
            auto v=project(n,layer+".self_attn.v_proj");
            std::vector<V> keys, values, heads;
            for(size_t group=0;group<kv_;++group) {
                keys.push_back(t.head(k,width_,group,frequency_));
                values.push_back(t.head(v,width_,group,{}));
            }
            for(size_t h=0;h<heads_;++h) {
                const size_t group=h/(heads_/kv_);
                auto qh=t.head(q,width_,h,frequency_);
                auto scores=t.scale(t.matmul(qh,keys[group],false,true),1/std::sqrt(float(width_)));
                heads.push_back(t.matmul(t.causal_softmax(scores),values[group]));
            }
            x=t.add(x,project(t.join(heads),layer+".self_attn.o_proj"));
            n=t.rmsnorm(x,param(layer+".post_attention_layernorm.weight"),eps_);
            auto gate=project(n,layer+".mlp.gate_proj");
            auto up=project(n,layer+".mlp.up_proj");
            x=t.add(x,project(t.swiglu(gate,up),layer+".mlp.down_proj"));
        }
        auto loss=t.loss(project(t.rmsnorm(x,param("model.norm.weight"),eps_),"lm_head"),labels,count);
        check(std::isfinite(loss->data.values[0]),"training loss is non-finite");
        t.backward(loss);
        std::ofstream gradients;
        if(!dump.empty()) {
            gradients.open(dump,std::ios::binary|std::ios::trunc);
            check(bool(gradients),"cannot open gradient output");
        }
        const auto lr=opt_.at("lr").get<double>(), b1=opt_.at("beta1").get<double>(),
            b2=opt_.at("beta2").get<double>(), eps=opt_.at("eps").get<double>(),
            wd=opt_.at("weight_decay").get<double>();
        const auto bias1=1-std::pow(b1,step),bias2=1-std::pow(b2,step);
        for(const auto& name:order_) {
            auto& p=params_.at(name);
            if(!p.trainable) continue;
            const auto& g=p.current->grad.values;
            if(gradients.is_open()) write_vector(gradients,g);
            for(size_t i=0;i<g.size();++i) {
                check(std::isfinite(g[i]),"non-finite gradient for "+name);
                const float first=float(p.first[i]*b1+g[i]*(1-b1));
                const float second=float(p.second[i]*b2+double(g[i])*g[i]*(1-b2));
                p.weight.values[i]=float(p.weight.values[i]*(1-lr*wd)-
                         (lr/bias1)*(first/(std::sqrt(second/bias2)+eps)));
                p.first[i]=first;p.second[i]=second;
            }
        }
        if(gradients.is_open()) {gradients.close();check(bool(gradients),"write gradients");}
        return loss->data.values[0];
    }

    void save(std::ostream& out) const {
        for(const auto& name:order_) {
            const auto& p=params_.at(name);
            if(p.trainable) {
                write_vector(out,p.weight.values);
                write_vector(out,p.first);
                write_vector(out,p.second);
            }
        }
    }
    void load(std::istream& in) {
        for(const auto& name:order_) {
            auto& p=params_.at(name);
            if(p.trainable) {
                read_vector(in,p.weight.values);
                read_vector(in,p.first);
                read_vector(in,p.second);
            }
        }
        check(in.peek()==EOF,"unexpected checkpoint bytes");
    }
};

struct Batch {
    std::vector<int> ids,labels;
    size_t count=0;
};

class Dataset {
    std::ifstream file_;
    std::vector<std::streampos> offsets_;
    std::vector<size_t> order_;
    size_t epoch_ = SIZE_MAX;
    size_t seq_,vocab_;
public:
    Dataset(const fs::path& path,size_t seq,size_t vocab):file_(path,std::ios::binary),seq_(seq),vocab_(vocab) {
        check(bool(file_),"cannot open training dataset");
        std::string line;
        for(auto at=file_.tellg();std::getline(file_,line);at=file_.tellg())
            if(!line.empty()) offsets_.push_back(at);
        check(!offsets_.empty(),"empty training dataset");
        order_.resize(offsets_.size());
    }

    Batch batch(size_t cursor,uint32_t seed,bool shuffle) {
        const auto epoch=cursor/order_.size();
        if(epoch!=epoch_) {
            std::iota(order_.begin(),order_.end(),0);
            if(shuffle) {
                std::seed_seq s{seed,uint32_t(epoch),uint32_t(uint64_t(epoch)>>32)};
                std::mt19937 g(s);
                for(size_t i=order_.size();i>1;--i) std::swap(order_[i-1],order_[g()%i]);
            }
            epoch_=epoch;
        }
        file_.clear();
        file_.seekg(offsets_.at(order_[cursor%order_.size()]));
        std::string line;
        check(bool(std::getline(file_,line)),"cannot read batch");
        auto item=Json::parse(line);
        Batch b{item.at("input_ids"),item.at("labels")};
        check(b.ids.size()==seq_ && b.labels.size()==seq_,"batch sequence shape");
        for(size_t i=0;i<seq_;++i) {
            check(b.ids[i]>=0 && size_t(b.ids[i])<vocab_ &&
                  (b.labels[i]==-100 || (b.labels[i]>=0 && size_t(b.labels[i])<vocab_)),
                  "token outside vocabulary");
            if(i && b.labels[i]!=-100) ++b.count;
        }
        check(b.count!=0,"batch has no next-token targets");
        return b;
    }
};

class RunLock {
#ifdef _WIN32
    HANDLE lock_;
#else
    int lock_;
#endif
public:
    explicit RunLock(const fs::path& path) {
#ifdef _WIN32
        lock_=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
        check(lock_!=INVALID_HANDLE_VALUE,"run directory is locked or unavailable");
#else
        lock_=open(path.c_str(),O_CREAT|O_WRONLY|O_CLOEXEC,0600);
        check(lock_>=0,"open run lock");
        if(flock(lock_,LOCK_EX|LOCK_NB)!=0) {
            close(lock_);
            throw std::runtime_error("run directory is locked or unavailable");
        }
#endif
    }
    ~RunLock() {
#ifdef _WIN32
        CloseHandle(lock_);
#else
        close(lock_);
#endif
    }
    RunLock(const RunLock&)=delete;
    RunLock& operator=(const RunLock&)=delete;
};

void sync_file(const fs::path& path) {
#ifdef _WIN32
    auto file=CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,
                         nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    check(file!=INVALID_HANDLE_VALUE,"open for sync "+path.string());
    const bool synced=FlushFileBuffers(file);
    CloseHandle(file);
    check(synced,"sync "+path.string());
#else
    const int file=open(path.c_str(),O_RDONLY|O_CLOEXEC);
    check(file>=0,"open for sync "+path.string());
    const int status=fsync(file);
    close(file);
    check(status==0,"sync "+path.string());
#endif
}

void publish(const fs::path& temporary,const fs::path& path) {
    sync_file(temporary);
#ifdef _WIN32
    check(MoveFileExW(temporary.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH),
          "publish "+path.string());
#else
    fs::rename(temporary,path);
    const int fd=open(path.parent_path().c_str(),O_RDONLY|O_CLOEXEC|O_DIRECTORY);
    check(fd>=0,"open checkpoint directory for sync");
    const int status=fsync(fd);
    close(fd);
    check(status==0,"sync checkpoint directory");
#endif
}

void save(const fs::path& path,const Json& meta,const Model& model) {
    auto temp=path; temp+=".tmp";
    std::ofstream out(temp,std::ios::binary|std::ios::trunc);
    check(bool(out),"open checkpoint");
    out<<meta.dump()<<'\n';
    model.save(out);
    out.close();
    check(bool(out),"write checkpoint");
    publish(temp,path);
}

void reconcile_log(const fs::path& path,size_t completed) {
    auto temp=path;temp+=".tmp";
    std::ifstream in(path);
    std::ofstream out(temp,std::ios::trunc);
    std::string line;
    for(size_t n=1;n<=completed;++n) {
        check(bool(std::getline(in,line)) && Json::parse(line).at("step")==n,
              "loss log missing a checkpointed step");
        out<<line<<'\n';
    }
    out.close();
    check(bool(out),"write loss log");
    in.close();
    publish(temp,path);
}

size_t system_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength=sizeof(mem);
    return GlobalMemoryStatusEx(&mem)?size_t(mem.ullAvailPhys):SIZE_MAX;
#else
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while(std::getline(mem,line))
        if(line.starts_with("MemAvailable:")) return std::stoull(line.substr(13))*1024;
    return SIZE_MAX;
#endif
}

size_t parse_steps(const std::string& value) {
    check(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,"expected a positive integer");
    auto result=std::stoull(value);
    check(result>0 && result<SIZE_MAX,"expected a positive integer");
    return result;
}

int run(int argc,char** argv) {
    if(argc==1 && std::string(argv[0])=="--help") {
        std::cout<<"workload_runtime train PACKAGE DEVICE --out DIR --steps N [--save-every N] [--resume] [--dump-gradients]\n";
        return 0;
    }
    check(argc>=2,"train requires a prepared package and device config. See train --help.");
    const fs::path source=argv[0];
    const auto package=read_json(source);
    const auto device=read_json(argv[1]);
    fs::path dir;
    size_t steps=0,save_every=1;
    bool resume=false, gradients=false;
    std::set<std::string> seen;
    for(int i=2;i<argc;++i) {
        const std::string arg=argv[i];
        check(seen.insert(arg).second,"duplicate option "+arg);
        if(arg=="--resume") {resume=true;continue;}
        if(arg=="--dump-gradients") {gradients=true;continue;}
        check(i+1<argc,"missing argument for "+arg);
        const std::string value=argv[++i];
        if(arg=="--out") dir=value;
        else if(arg=="--steps") steps=parse_steps(value);
        else if(arg=="--save-every") save_every=parse_steps(value);
        else throw std::runtime_error("unknown training option "+arg);
    }
    check(!dir.empty() && steps,"train requires --out and --steps");
    check(package.at("schema")=="llama-resident-training-v1","unknown training package");
    const auto mode=package.at("mode");
    check(mode=="full" || mode=="lora","unknown training mode");
    const bool full=mode=="full";
    const auto seq=package.at("sequence_length").get<size_t>();
    check(seq>=2 && seq<=package.at("config").at("max_position_embeddings").get<size_t>(),"training sequence length");
    const auto seed=package.at("seed").get<uint32_t>();
    const auto id=package.at("id");
    const auto epoch_shuffle=package.at("shuffle").get<bool>();
    if(resume) check(fs::is_directory(dir),"resume requires an existing run directory");
    else check(!fs::exists(dir) && fs::create_directories(dir),"use a new run directory or --resume");
    const RunLock lock(dir/".lock");
    Matmul mm(device,full);
    Model model(package,source.parent_path()/"weights.f32",
                std::min(system_memory(),device.value("training_memory_bytes",SIZE_MAX)));
    Dataset dataset(source.parent_path()/"batches.jsonl",seq,package.at("config").at("vocab_size"));
    const fs::path ckpt=dir/"checkpoint.bin",logpath=dir/"loss.jsonl";
    const auto backend=Json{{"hardware",device.value("qnn_backend_library",std::string())},
                           {"bridge",device.value("qnn_bridge_library",std::string())},
                           {"bridge_build",mm.build_id()},
                           {"tile",device.value("training_qnn_tile",512)}};
    size_t completed=0;
    double previous_elapsed=0;
    if(resume) {
        std::ifstream in(ckpt,std::ios::binary);
        std::string header;
        check(bool(std::getline(in,header)),"no completed checkpoint");
        auto meta=Json::parse(header);
        check(meta.at("schema")==1 && meta.at("id")==id && meta.at("backend")==backend &&
              meta.at("mode")==mode && meta.at("optimizer")==package.at("optimizer") &&
              meta.at("seed")==seed && meta.at("shuffle")==epoch_shuffle,
              "checkpoint is incompatible with this training package or device");
        completed=meta.at("step");
        check(completed<=steps && meta.at("cursor")==completed,"invalid checkpoint step or data position");
        previous_elapsed=meta.at("elapsed_seconds");
        model.load(in);
        reconcile_log(logpath,completed);
    }
    std::ofstream log(logpath,std::ios::app);
    check(bool(log),"open loss log");
    auto start=Clock::now();
    for(size_t i=completed;i<steps;++i) {
        auto batch=dataset.batch(i,seed,epoch_shuffle);
        auto begin=Clock::now();
        size_t qnn_calls=mm.qnn_calls();
        const auto loss=model.step(mm,batch.ids,batch.labels,batch.count,seed,i+1,
                                   gradients?dir/"gradients.f32":fs::path{});
        const double seconds=std::chrono::duration<double>(Clock::now()-begin).count();
        const double elapsed=previous_elapsed+std::chrono::duration<double>(Clock::now()-start).count();
        Json record={{"step",i+1},{"loss",loss},{"valid_tokens",batch.count},{"step_seconds",seconds},
                     {"elapsed_seconds",elapsed}};
        if(gradients) record["qnn_matmul_calls"]=mm.qnn_calls()-qnn_calls;
        log<<record.dump()<<'\n';
        log.flush();check(bool(log),"write loss log");
        std::cout<<"Step "<<i+1<<'/'<<steps<<" | loss "<<std::fixed<<std::setprecision(6)<<loss
                 <<" | step "<<std::setprecision(3)<<seconds<<" s | elapsed "<<elapsed<<" s"<<std::endl;
        if((i+1)%save_every==0 || i+1==steps) {
            log.close();
            check(bool(log),"close loss log");
            sync_file(logpath);
            save(ckpt,{{"schema",1},{"id",id},{"mode",mode},{"step",i+1},{"cursor",i+1},
                       {"backend",backend},{"seed",seed},{"shuffle",epoch_shuffle},{"optimizer",package.at("optimizer")},
                       {"elapsed_seconds",elapsed}},model);
            if(i+1!=steps) {
                log.open(logpath,std::ios::app);
                check(bool(log),"reopen loss log");
            }
        }
    }
    return 0;
}
}

int train_llama(int argc,char** argv) {
    try { return llama_train::run(argc,argv); }
    catch(const std::exception& e) {std::cerr<<"train: "<<e.what()<<'\n';return 1;}
}
