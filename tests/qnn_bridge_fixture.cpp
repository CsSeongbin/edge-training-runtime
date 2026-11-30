#include "fp16.hpp"
#include "support/qnn_bridge_abi.h"
#include <vector>

namespace {
using llama_train::from_half;
using llama_train::to_half;
struct Graph {
    TvQnnBridgeGraphDesc desc;
    std::vector<uint16_t> a,b,c;
};

int create(const TvQnnBridgeCreateOptions*,void** out) {
    *out = new int(1);
    return 0;
}
void destroy(void* runtime) {delete static_cast<int*>(runtime);}
int prepare(void*,const TvQnnBridgeGraphDesc* d,void** out,uint32_t* hit) {
    if(d->op!=TV_QNN_BRIDGE_OP_MM || d->dtype_bits!=16 ||
       d->a_rank!=2 || d->b_rank!=2 || d->out_rank!=2) return -1;
    const auto m=d->out_dims[0],n=d->out_dims[1],k=d->a_dims[d->transpose_in0?0:1];
    if(d->a_dims[d->transpose_in0?1:0]!=m ||
       d->b_dims[d->transpose_in1?1:0]!=k || d->b_dims[d->transpose_in1?0:1]!=n) return -1;
    auto* g=new Graph{*d,{},{},{}};
    g->a.resize(m*k);g->b.resize(k*n);g->c.resize(m*n);
    *out=g;*hit=0;
    return 0;
}
void release(void* value) {delete static_cast<Graph*>(value);}
int buffers(void* value,TvQnnBridgeBuffers* out) {
    auto& g=*static_cast<Graph*>(value);
    out->input_a=g.a.data();out->input_b=g.b.data();out->output=g.c.data();
    out->input_a_bytes=g.a.size()*2;out->input_b_bytes=g.b.size()*2;out->output_bytes=g.c.size()*2;
    return 0;
}
int execute(void* value,TvQnnBridgeExecuteStats* stats) {
    auto& g=*static_cast<Graph*>(value);
    const auto m=g.desc.out_dims[0],n=g.desc.out_dims[1],k=g.desc.a_dims[g.desc.transpose_in0?0:1];
    for(size_t i=0;i<m;++i) for(size_t j=0;j<n;++j) {
        float sum=0;
        for(size_t z=0;z<k;++z) {
            sum+=from_half(g.a[g.desc.transpose_in0?z*m+i:i*k+z])*
                 from_half(g.b[g.desc.transpose_in1?j*k+z:z*n+j]);
        }
        g.c[i*n+j]=to_half(sum);
    }
    stats->bridge_status=0;stats->qnn_status=0;return 0;
}
}

extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
int tv_qnn_bridge_get_api(uint32_t version,TvQnnBridgeApiV1* out) {
    if(version!=TV_QNN_BRIDGE_ABI_VERSION) return -1;
    *out={sizeof(*out),version,"cpu-test-only",create,destroy,prepare,buffers,execute,release,nullptr};
    return 0;
}
