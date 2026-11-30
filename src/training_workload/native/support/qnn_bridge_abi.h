#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TV_QNN_BRIDGE_ABI_VERSION 1u
#define TV_QNN_BRIDGE_MAX_RANK 4u
#define TV_QNN_ATTENTION_MAX_RANK 5u
#define TV_QNN_ATTENTION_MAX_BLOCKS 64u

typedef enum TvQnnBridgeOp {
    TV_QNN_BRIDGE_OP_MM = 1,
    TV_QNN_BRIDGE_OP_BMM = 2,
    TV_QNN_BRIDGE_OP_ADD = 3,
    TV_QNN_BRIDGE_OP_MUL = 4,
    TV_QNN_BRIDGE_OP_MM_TRANSPOSE_OUT = 5,
    TV_QNN_BRIDGE_OP_HEAD_BROADCAST_ADD_CUSTOM = 6,
} TvQnnBridgeOp;

typedef struct TvQnnBridgeCreateOptions {
    uint32_t struct_size;
    const char* backend_path;
    uint32_t request_htp_performance_mode;
    uint32_t reserved;
} TvQnnBridgeCreateOptions;

typedef struct TvQnnBridgeGraphDesc {
    uint32_t struct_size;
    uint32_t op;
    uint32_t dtype_bits;
    uint32_t a_rank;
    uint32_t b_rank;
    uint32_t out_rank;
    uint32_t transpose_in0;
    uint32_t transpose_in1;
    uint32_t a_dims[TV_QNN_BRIDGE_MAX_RANK];
    uint32_t b_dims[TV_QNN_BRIDGE_MAX_RANK];
    uint32_t out_dims[TV_QNN_BRIDGE_MAX_RANK];
} TvQnnBridgeGraphDesc;

typedef struct TvQnnBridgeBuffers {
    uint32_t struct_size;
    void* input_a;
    void* input_b;
    void* output;
    uint64_t input_a_bytes;
    uint64_t input_b_bytes;
    uint64_t output_bytes;
} TvQnnBridgeBuffers;

typedef struct TvQnnBridgeExecuteStats {
    uint32_t struct_size;
    int32_t bridge_status;
    uint64_t qnn_status;
    uint64_t execute_ns;
    uint64_t input_a_bytes;
    uint64_t input_b_bytes;
    uint64_t output_bytes;
    uint32_t graph_cache_hit;
    uint32_t memhandle_boundary;
    uint32_t provider_backend_id;
    uint32_t power_vote_applied;
} TvQnnBridgeExecuteStats;

typedef struct TvQnnBridgeApiV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* bridge_build_id;
    int (*create)(const TvQnnBridgeCreateOptions* options, void** runtime);
    void (*destroy)(void* runtime);
    int (*prepare)(void* runtime, const TvQnnBridgeGraphDesc* desc,
                   void** session, uint32_t* graph_cache_hit);
    int (*get_buffers)(void* session, TvQnnBridgeBuffers* buffers);
    int (*execute)(void* session, TvQnnBridgeExecuteStats* stats);
    void (*release)(void* session);
    const char* (*last_error)(void* runtime);
} TvQnnBridgeApiV1;

typedef int (*TvQnnBridgeGetApiFn)(uint32_t requested_abi,
                                   TvQnnBridgeApiV1* api);

#ifdef __cplusplus
}
#endif
