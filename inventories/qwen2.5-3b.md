# Qwen/Qwen2.5-3B

Batch 1, sequence length 1024, full training.

| Phase | Module | Operator | Inputs | Outputs | Calls |
|---|---|---|---|---|---:|
| forward | model.embed_tokens | aten.embedding.default | float16[151936,2048], int64[1,1024] | float16[1,1024,2048] | 1 |
| forward | model | aten.arange.start |  | int64[1024] | 1 |
| forward | model | aten.detach.default | int64[1024] | int64[1024] | 1 |
| forward | model | aten.unsqueeze.default | int64[1024] | int64[1,1024] | 1 |
| forward | model.rotary_emb | aten.unsqueeze.default | float32[64] | float32[1,64] | 1 |
| forward | model.rotary_emb | aten.slice.Tensor | float32[1,64] | float32[1,64] | 1 |
| forward | model.rotary_emb | aten.unsqueeze.default | float32[1,64] | float32[1,64,1] | 1 |
| forward | model.rotary_emb | aten.expand.default | float32[1,64,1] | float32[1,64,1] | 2 |
| forward | model.rotary_emb | aten.slice.Tensor | int64[1,1024] | int64[1,1024] | 1 |
| forward | model.rotary_emb | aten.unsqueeze.default | int64[1,1024] | int64[1,1,1024] | 1 |
| forward | model.rotary_emb | aten.slice.Tensor | int64[1,1,1024] | int64[1,1,1024] | 1 |
| forward | model.rotary_emb | aten._to_copy.default | int64[1,1,1024] | float32[1,1,1024] | 1 |
| forward | model.rotary_emb | aten.view.default | float32[1,64,1] | float32[1,64,1] | 1 |
| forward | model.rotary_emb | aten.expand.default | float32[1,1,1024] | float32[1,1,1024] | 1 |
| forward | model.rotary_emb | aten.view.default | float32[1,1,1024] | float32[1,1,1024] | 1 |
| forward | model.rotary_emb | aten.bmm.default | float32[1,64,1], float32[1,1,1024] | float32[1,64,1024] | 1 |
| forward | model.rotary_emb | aten._unsafe_view.default | float32[1,64,1024] | float32[1,64,1024] | 1 |
| forward | model.rotary_emb | aten.transpose.int | float32[1,64,1024] | float32[1,1024,64] | 1 |
| forward | model.rotary_emb | aten.cat.default | float32[1,1024,64], float32[1,1024,64] | float32[1,1024,128] | 1 |
| forward | model.rotary_emb | aten.cos.default | float32[1,1024,128] | float32[1,1024,128] | 1 |
| forward | model.rotary_emb | aten.sin.default | float32[1,1024,128] | float32[1,1024,128] | 1 |
| forward | model.rotary_emb | aten.mul.Tensor | float32[1,1024,128] | float32[1,1024,128] | 2 |
| forward | model.rotary_emb | aten._to_copy.default | float32[1,1024,128] | float16[1,1024,128] | 2 |
| forward | model.layers.*.input_layernorm | aten._to_copy.default | float16[1,1024,2048] | float32[1,1024,2048] | 36 |
| forward | model.layers.*.input_layernorm | aten.pow.Tensor_Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| forward | model.layers.*.input_layernorm | aten.mean.dim | float32[1,1024,2048] | float32[1,1024,1] | 36 |
| forward | model.layers.*.input_layernorm | aten.add.Tensor | float32[1,1024,1] | float32[1,1024,1] | 36 |
| forward | model.layers.*.input_layernorm | aten.rsqrt.default | float32[1,1024,1] | float32[1,1024,1] | 36 |
| forward | model.layers.*.input_layernorm | aten.detach.default | float32[1,1024,1] | float32[1,1024,1] | 36 |
| forward | model.layers.*.input_layernorm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,1] | float32[1,1024,2048] | 36 |
| forward | model.layers.*.input_layernorm | aten._to_copy.default | float32[1,1024,2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.*.input_layernorm | aten.mul.Tensor | float16[2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.*.self_attn.q_proj | projection_forward | float16[1,1024,2048], float16[2048,2048], float16[2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.*.self_attn | aten.view.default | float16[1,1024,2048] | float16[1,1024,16,128] | 36 |
| forward | model.layers.*.self_attn | aten.transpose.int | float16[1,1024,16,128] | float16[1,16,1024,128] | 36 |
| forward | model.layers.*.self_attn.k_proj | projection_forward | float16[1,1024,2048], float16[2048,256], float16[256] | float16[1,1024,256] | 36 |
| forward | model.layers.*.self_attn | aten.view.default | float16[1,1024,256] | float16[1,1024,2,128] | 72 |
| forward | model.layers.*.self_attn | aten.transpose.int | float16[1,1024,2,128] | float16[1,2,1024,128] | 72 |
| forward | model.layers.*.self_attn.v_proj | projection_forward | float16[1,1024,2048], float16[2048,256], float16[256] | float16[1,1024,256] | 36 |
| forward | model.layers.*.self_attn | aten.unsqueeze.default | float16[1,1024,128] | float16[1,1,1024,128] | 72 |
| forward | model.layers.*.self_attn | aten.mul.Tensor | float16[1,16,1024,128], float16[1,1,1024,128] | float16[1,16,1024,128] | 72 |
| forward | model.layers.*.self_attn | aten.slice.Tensor | float16[1,16,1024,128] | float16[1,16,1024,64] | 72 |
| forward | model.layers.*.self_attn | aten.neg.default | float16[1,16,1024,64] | float16[1,16,1024,64] | 36 |
| forward | model.layers.*.self_attn | aten.cat.default | float16[1,16,1024,64], float16[1,16,1024,64] | float16[1,16,1024,128] | 36 |
| forward | model.layers.*.self_attn | aten.add.Tensor | float16[1,16,1024,128], float16[1,16,1024,128] | float16[1,16,1024,128] | 36 |
| forward | model.layers.*.self_attn | aten.mul.Tensor | float16[1,2,1024,128], float16[1,1,1024,128] | float16[1,2,1024,128] | 72 |
| forward | model.layers.*.self_attn | aten.slice.Tensor | float16[1,2,1024,128] | float16[1,2,1024,64] | 72 |
| forward | model.layers.*.self_attn | aten.neg.default | float16[1,2,1024,64] | float16[1,2,1024,64] | 36 |
| forward | model.layers.*.self_attn | aten.cat.default | float16[1,2,1024,64], float16[1,2,1024,64] | float16[1,2,1024,128] | 36 |
| forward | model.layers.*.self_attn | aten.add.Tensor | float16[1,2,1024,128], float16[1,2,1024,128] | float16[1,2,1024,128] | 36 |
| forward | model.layers.*.self_attn | qk_matmul | float16[1,16,1024,128], float16[1,2,1024,128], uint8[30572544] | uint8[30572544] | 108 |
| forward | model.layers.*.self_attn | causal_softmax | uint8[30572544] | uint8[30572544] | 108 |
| forward | model.layers.*.self_attn | pv_matmul | uint8[30572544], float16[1,2,1024,128] | uint8[30572544] | 108 |
| forward | model.layers.*.self_attn | pv_accumulate | uint8[30572544] | uint8[30572544] | 108 |
| forward | model.layers.*.self_attn | store_query | uint8[30572544] | uint8[30572544] | 72 |
| forward | model.layers.*.self_attn | publish_attention | uint8[30572544] | float16[1,1024,16,128], float32[1,16,1024] | 36 |
| forward | model.layers.*.self_attn | aten.detach.default | float16[1,1024,16,128] | float16[1,1024,16,128] | 36 |
| forward | model.layers.*.self_attn | aten.view.default | float16[1,1024,16,128] | float16[1,1024,2048] | 36 |
| forward | model.layers.*.self_attn.o_proj | projection_forward | float16[1,1024,2048], float16[2048,2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.0 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.*.post_attention_layernorm | aten._to_copy.default | float16[1,1024,2048] | float32[1,1024,2048] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.pow.Tensor_Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.mean.dim | float32[1,1024,2048] | float32[1,1024,1] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.add.Tensor | float32[1,1024,1] | float32[1,1024,1] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.rsqrt.default | float32[1,1024,1] | float32[1,1024,1] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.detach.default | float32[1,1024,1] | float32[1,1024,1] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,1] | float32[1,1024,2048] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten._to_copy.default | float32[1,1024,2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float16[2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.*.mlp.gate_proj | projection_forward | float16[1,1024,2048], float16[2048,11008] | float16[1,1024,11008] | 36 |
| forward | model.layers.*.mlp.act_fn | aten.silu.default | float16[1,1024,11008] | float16[1,1024,11008] | 36 |
| forward | model.layers.*.mlp.up_proj | projection_forward | float16[1,1024,2048], float16[2048,11008] | float16[1,1024,11008] | 36 |
| forward | model.layers.*.mlp | aten.mul.Tensor | float16[1,1024,11008], float16[1,1024,11008] | float16[1,1024,11008] | 36 |
| forward | model.layers.*.mlp.down_proj | projection_forward | float16[1,1024,11008], float16[11008,2048] | float16[1,1024,2048] | 36 |
| forward | model.layers.1 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.2 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.3 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.4 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.5 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.6 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.7 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.8 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.9 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.10 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.11 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.12 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.13 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.14 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.15 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.16 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.17 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.18 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.19 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.20 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.21 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.22 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.23 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.24 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.25 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.26 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.27 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.28 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.29 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.30 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.31 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.32 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.33 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.34 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.layers.35 | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 2 |
| forward | model.norm | aten._to_copy.default | float16[1,1024,2048] | float32[1,1024,2048] | 1 |
| forward | model.norm | aten.pow.Tensor_Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 1 |
| forward | model.norm | aten.mean.dim | float32[1,1024,2048] | float32[1,1024,1] | 1 |
| forward | model.norm | aten.add.Tensor | float32[1,1024,1] | float32[1,1024,1] | 1 |
| forward | model.norm | aten.rsqrt.default | float32[1,1024,1] | float32[1,1024,1] | 1 |
| forward | model.norm | aten.detach.default | float32[1,1024,1] | float32[1,1024,1] | 1 |
| forward | model.norm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,1] | float32[1,1024,2048] | 1 |
| forward | model.norm | aten._to_copy.default | float32[1,1024,2048] | float16[1,1024,2048] | 1 |
| forward | model.norm | aten.mul.Tensor | float16[2048], float16[1,1024,2048] | float16[1,1024,2048] | 1 |
| vocab | lm_head | vocab_matmul | float16[1,1024,2048], float16[2048,8192], uint8[185292800] | uint8[185292800] | 36 |
| vocab | lm_head | vocab_matmul | float16[1,1024,2048], float16[2048,4480], uint8[185292800] | uint8[185292800] | 2 |
| vocab | lm_head | shifted_cross_entropy_inplace | int64[1,1024], uint8[185292800] | uint8[185292800], float32[] | 2 |
| vocab | lm_head | vocab_dx_panel_accumulate | uint8[185292800], float16[8192,2048] | uint8[185292800] | 36 |
| vocab | lm_head | vocab_dw_panel_accumulate | uint8[185292800], float16[1,1024,2048] | float16[151936,2048] | 38 |
| vocab | lm_head | vocab_dx_panel_accumulate | uint8[185292800], float16[4480,2048] | uint8[185292800] | 2 |
| vocab | lm_head | publish_vocab_dx | uint8[185292800] | float16[1,1024,2048] | 2 |
| backward | model.norm | aten.mul.Tensor | float16[1,1024,2048], float16[2048] | float16[1,1024,2048] | 1 |
| backward | model.norm | aten.mul.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 1 |
| backward | model.norm | aten.sum.dim_IntList | float16[1,1024,2048] | float16[1,1,2048] | 1 |
| backward | model.norm | aten.view.default | float16[1,1,2048] | float16[2048] | 1 |
| backward | model.norm | aten.new_empty_strided.default | float16[2048] | float16[2048] | 1 |
| backward | model.norm | aten.copy_.default | float16[2048], float16[2048] | float16[2048] | 1 |
| backward | model.norm | aten._to_copy.default | float16[1,1024,2048] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,2048] | float32[1,1024,2048] | 2 |
| backward | model.norm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,1] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten.sum.dim_IntList | float32[1,1024,2048] | float32[1,1024,1] | 1 |
| backward | model.norm | aten.detach.default | float32[1,1024,1] | float32[1,1024,1] | 1 |
| backward | model.norm | aten.pow.Tensor_Scalar | float32[1,1024,1] | float32[1,1024,1] | 1 |
| backward | model.norm | aten.mul.Scalar | float32[1,1024,1] | float32[1,1024,1] | 1 |
| backward | model.norm | aten.mul.Tensor | float32[1,1024,1], float32[1,1024,1] | float32[1,1024,1] | 1 |
| backward | model.norm | aten.expand.default | float32[1,1024,1] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten.div.Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten.pow.Tensor_Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten.mul.Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten.add.Tensor | float32[1,1024,2048], float32[1,1024,2048] | float32[1,1024,2048] | 1 |
| backward | model.norm | aten._to_copy.default | float32[1,1024,2048] | float16[1,1024,2048] | 1 |
| backward | model.layers.*.mlp.down_proj | projection_dx | float16[1,1024,2048], float16[2048,11008] | float16[1,1024,11008] | 36 |
| backward | model.layers.*.mlp.down_proj | projection_dw | float16[1,1024,2048], float16[1,1024,11008] | float16[2048,11008] | 36 |
| backward | model.layers.*.mlp.down_proj | aten.new_empty_strided.default | float16[2048,11008] | float16[2048,11008] | 36 |
| backward | model.layers.*.mlp.down_proj | aten.copy_.default | float16[2048,11008], float16[2048,11008] | float16[2048,11008] | 36 |
| backward | autograd | aten.mul.Tensor | float16[1,1024,11008], float16[1,1024,11008] | float16[1,1024,11008] | 72 |
| backward | model.layers.*.mlp.up_proj | projection_dx | float16[1,1024,11008], float16[11008,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.mlp.up_proj | projection_dw | float16[1,1024,11008], float16[1,1024,2048] | float16[11008,2048] | 36 |
| backward | model.layers.*.mlp.up_proj | aten.new_empty_strided.default | float16[11008,2048] | float16[11008,2048] | 36 |
| backward | model.layers.*.mlp.up_proj | aten.copy_.default | float16[11008,2048], float16[11008,2048] | float16[11008,2048] | 36 |
| backward | model.layers.*.mlp.act_fn | aten.silu_backward.default | float16[1,1024,11008], float16[1,1024,11008] | float16[1,1024,11008] | 36 |
| backward | model.layers.*.mlp.gate_proj | projection_dx | float16[1,1024,11008], float16[11008,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.mlp.gate_proj | projection_dw | float16[1,1024,11008], float16[1,1024,2048] | float16[11008,2048] | 36 |
| backward | model.layers.*.mlp.gate_proj | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.mlp.gate_proj | aten.new_empty_strided.default | float16[11008,2048] | float16[11008,2048] | 36 |
| backward | model.layers.*.mlp.gate_proj | aten.copy_.default | float16[11008,2048], float16[11008,2048] | float16[11008,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float16[1,1024,2048], float16[2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.sum.dim_IntList | float16[1,1024,2048] | float16[1,1,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.view.default | float16[1,1,2048] | float16[2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.new_empty_strided.default | float16[2048] | float16[2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.copy_.default | float16[2048], float16[2048] | float16[2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten._to_copy.default | float16[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,2048] | float32[1,1024,2048] | 72 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,1] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.sum.dim_IntList | float32[1,1024,2048] | float32[1,1024,1] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.detach.default | float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.pow.Tensor_Scalar | float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Scalar | float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Tensor | float32[1,1024,1], float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.expand.default | float32[1,1024,1] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.div.Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.pow.Tensor_Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.mul.Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.add.Tensor | float32[1,1024,2048], float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten._to_copy.default | float32[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.post_attention_layernorm | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.o_proj | projection_dx | float16[1,1024,2048], float16[2048,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.o_proj | projection_dw | float16[1,1024,2048], float16[1,1024,2048] | float16[2048,2048] | 36 |
| backward | model.layers.*.self_attn.o_proj | aten.new_empty_strided.default | float16[2048,2048] | float16[2048,2048] | 36 |
| backward | model.layers.*.self_attn.o_proj | aten.copy_.default | float16[2048,2048], float16[2048,2048] | float16[2048,2048] | 36 |
| backward | autograd | aten.view.default | float16[1,1024,2048] | float16[1,1024,16,128] | 36 |
| backward | autograd | aten.detach.default | float16[1,1024,16,128] | float16[1,1024,16,128] | 36 |
| backward | model.layers.*.self_attn | row_delta | float16[1,1024,16,128], float16[1,1024,16,128], uint8[30441472] | uint8[30441472] | 72 |
| backward | model.layers.*.self_attn | qk_matmul_restore_p | float16[1,16,1024,128], float16[1,2,1024,128], uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | restore_probability | uint8[30441472], float32[1,16,1024] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dv_matmul | float16[1,1024,16,128], uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dv_accumulate | uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dp_matmul | float16[1,1024,16,128], float16[1,2,1024,128], uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | softmax_backward | uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dq_matmul | float16[1,2,1024,128], uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dq_accumulate | uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dk_matmul | float16[1,16,1024,128], uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | dk_accumulate | uint8[30441472] | uint8[30441472] | 108 |
| backward | model.layers.*.self_attn | publish_dq | uint8[30441472] | float16[1,16,1024,128] | 72 |
| backward | model.layers.*.self_attn | publish_kv_grads | uint8[30441472] | float16[1,2,1024,128], float16[1,2,1024,128] | 36 |
| backward | autograd | aten.mul.Tensor | float16[1,2,1024,128], float16[1,1,1024,128] | float16[1,2,1024,128] | 72 |
| backward | autograd | aten.slice.Tensor | float16[1,2,1024,128] | float16[1,2,1024,64] | 72 |
| backward | autograd | aten.neg.default | float16[1,2,1024,64] | float16[1,2,1024,64] | 36 |
| backward | autograd | aten.slice_backward.default | float16[1,2,1024,64] | float16[1,2,1024,128] | 72 |
| backward | autograd | aten.add.Tensor | float16[1,2,1024,128], float16[1,2,1024,128] | float16[1,2,1024,128] | 72 |
| backward | autograd | aten.mul.Tensor | float16[1,16,1024,128], float16[1,1,1024,128] | float16[1,16,1024,128] | 72 |
| backward | autograd | aten.slice.Tensor | float16[1,16,1024,128] | float16[1,16,1024,64] | 72 |
| backward | autograd | aten.neg.default | float16[1,16,1024,64] | float16[1,16,1024,64] | 36 |
| backward | autograd | aten.slice_backward.default | float16[1,16,1024,64] | float16[1,16,1024,128] | 72 |
| backward | autograd | aten.add.Tensor | float16[1,16,1024,128], float16[1,16,1024,128] | float16[1,16,1024,128] | 72 |
| backward | autograd | aten.transpose.int | float16[1,2,1024,128] | float16[1,1024,2,128] | 72 |
| backward | autograd | aten.view.default | float16[1,1024,2,128] | float16[1,1024,256] | 36 |
| backward | model.layers.*.self_attn.v_proj | projection_dx | float16[1,1024,256], float16[256,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.v_proj | projection_dw | float16[1,1024,256], float16[1,1024,2048] | float16[256,2048] | 36 |
| backward | model.layers.*.self_attn.v_proj | projection_db | float16[1,1024,256] | float16[256] | 36 |
| backward | model.layers.*.self_attn.v_proj | aten.new_empty_strided.default | float16[256,2048] | float16[256,2048] | 36 |
| backward | model.layers.*.self_attn.v_proj | aten.copy_.default | float16[256,2048], float16[256,2048] | float16[256,2048] | 36 |
| backward | model.layers.*.self_attn.v_proj | aten.new_empty_strided.default | float16[256] | float16[256] | 36 |
| backward | model.layers.*.self_attn.v_proj | aten.copy_.default | float16[256], float16[256] | float16[256] | 36 |
| backward | autograd | aten.clone.default | float16[1,1024,2,128] | float16[1,1024,2,128] | 36 |
| backward | autograd | aten._unsafe_view.default | float16[1,1024,2,128] | float16[1,1024,256] | 36 |
| backward | model.layers.*.self_attn.k_proj | projection_dx | float16[1,1024,256], float16[256,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.k_proj | projection_dw | float16[1,1024,256], float16[1,1024,2048] | float16[256,2048] | 36 |
| backward | model.layers.*.self_attn.k_proj | projection_db | float16[1,1024,256] | float16[256] | 36 |
| backward | model.layers.*.self_attn.k_proj | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.k_proj | aten.new_empty_strided.default | float16[256,2048] | float16[256,2048] | 36 |
| backward | model.layers.*.self_attn.k_proj | aten.copy_.default | float16[256,2048], float16[256,2048] | float16[256,2048] | 36 |
| backward | model.layers.*.self_attn.k_proj | aten.new_empty_strided.default | float16[256] | float16[256] | 36 |
| backward | model.layers.*.self_attn.k_proj | aten.copy_.default | float16[256], float16[256] | float16[256] | 36 |
| backward | autograd | aten.transpose.int | float16[1,16,1024,128] | float16[1,1024,16,128] | 36 |
| backward | autograd | aten.clone.default | float16[1,1024,16,128] | float16[1,1024,16,128] | 36 |
| backward | autograd | aten._unsafe_view.default | float16[1,1024,16,128] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | projection_dx | float16[1,1024,2048], float16[2048,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | projection_dw | float16[1,1024,2048], float16[1,1024,2048] | float16[2048,2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | projection_db | float16[1,1024,2048] | float16[2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | aten.new_empty_strided.default | float16[2048,2048] | float16[2048,2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | aten.copy_.default | float16[2048,2048], float16[2048,2048] | float16[2048,2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | aten.new_empty_strided.default | float16[2048] | float16[2048] | 36 |
| backward | model.layers.*.self_attn.q_proj | aten.copy_.default | float16[2048], float16[2048] | float16[2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.mul.Tensor | float16[1,1024,2048], float16[2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.mul.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.sum.dim_IntList | float16[1,1024,2048] | float16[1,1,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.view.default | float16[1,1,2048] | float16[2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.new_empty_strided.default | float16[2048] | float16[2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.copy_.default | float16[2048], float16[2048] | float16[2048] | 36 |
| backward | model.layers.*.input_layernorm | aten._to_copy.default | float16[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,2048] | float32[1,1024,2048] | 72 |
| backward | model.layers.*.input_layernorm | aten.mul.Tensor | float32[1,1024,2048], float32[1,1024,1] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.sum.dim_IntList | float32[1,1024,2048] | float32[1,1024,1] | 36 |
| backward | model.layers.*.input_layernorm | aten.detach.default | float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.input_layernorm | aten.pow.Tensor_Scalar | float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.input_layernorm | aten.mul.Scalar | float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.input_layernorm | aten.mul.Tensor | float32[1,1024,1], float32[1,1024,1] | float32[1,1024,1] | 36 |
| backward | model.layers.*.input_layernorm | aten.expand.default | float32[1,1024,1] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.div.Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.pow.Tensor_Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.mul.Scalar | float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.add.Tensor | float32[1,1024,2048], float32[1,1024,2048] | float32[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten._to_copy.default | float32[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.layers.*.input_layernorm | aten.add.Tensor | float16[1,1024,2048], float16[1,1024,2048] | float16[1,1024,2048] | 36 |
| backward | model.embed_tokens | aten.embedding_dense_backward.default | float16[1,1024,2048], int64[1,1024] | float16[151936,2048] | 1 |
| backward | model.embed_tokens | aten.add.Tensor | float16[151936,2048], float16[151936,2048] | float16[151936,2048] | 1 |
| backward | model.embed_tokens | aten.new_empty_strided.default | float16[151936,2048] | float16[151936,2048] | 1 |
| backward | model.embed_tokens | aten.copy_.default | float16[151936,2048], float16[151936,2048] | float16[151936,2048] | 1 |
| optimizer | optimizer | step_increment | int64[] | int64[] | 1 |
| optimizer | model.embed_tokens.weight | adamw | float16[151936,2048], float16[151936,2048], float32[151936,2048], float32[151936,2048], int64[] | float16[151936,2048], float32[151936,2048], float32[151936,2048] | 1 |
| optimizer | model.embed_tokens.weight | repack_updated_weight | float16[151936,2048] | float16[2048,8192] | 18 |
| optimizer | model.embed_tokens.weight | repack_updated_weight | float16[151936,2048] | float16[2048,4480] | 1 |
| optimizer | model.embed_tokens.weight | repack_updated_weight | float16[151936,2048] | float16[8192,2048] | 18 |
| optimizer | model.embed_tokens.weight | repack_updated_weight | float16[151936,2048] | float16[4480,2048] | 1 |
| optimizer | model.layers.*.self_attn.q_proj.weight | adamw | float16[2048,2048], float16[2048,2048], float32[2048,2048], float32[2048,2048], int64[] | float16[2048,2048], float32[2048,2048], float32[2048,2048] | 36 |
| optimizer | model.layers.*.self_attn.q_proj.weight | repack_updated_weight | float16[2048,2048] | float16[2048,2048] | 72 |
| optimizer | model.layers.*.self_attn.q_proj.bias | adamw | float16[2048], float16[2048], float32[2048], float32[2048], int64[] | float16[2048], float32[2048], float32[2048] | 36 |
| optimizer | model.layers.*.self_attn.k_proj.weight | adamw | float16[256,2048], float16[256,2048], float32[256,2048], float32[256,2048], int64[] | float16[256,2048], float32[256,2048], float32[256,2048] | 36 |
| optimizer | model.layers.*.self_attn.k_proj.weight | repack_updated_weight | float16[256,2048] | float16[2048,256] | 36 |
| optimizer | model.layers.*.self_attn.k_proj.weight | repack_updated_weight | float16[256,2048] | float16[256,2048] | 36 |
| optimizer | model.layers.*.self_attn.k_proj.bias | adamw | float16[256], float16[256], float32[256], float32[256], int64[] | float16[256], float32[256], float32[256] | 36 |
| optimizer | model.layers.*.self_attn.v_proj.weight | adamw | float16[256,2048], float16[256,2048], float32[256,2048], float32[256,2048], int64[] | float16[256,2048], float32[256,2048], float32[256,2048] | 36 |
| optimizer | model.layers.*.self_attn.v_proj.weight | repack_updated_weight | float16[256,2048] | float16[2048,256] | 36 |
| optimizer | model.layers.*.self_attn.v_proj.weight | repack_updated_weight | float16[256,2048] | float16[256,2048] | 36 |
| optimizer | model.layers.*.self_attn.v_proj.bias | adamw | float16[256], float16[256], float32[256], float32[256], int64[] | float16[256], float32[256], float32[256] | 36 |
| optimizer | model.layers.*.self_attn.o_proj.weight | adamw | float16[2048,2048], float16[2048,2048], float32[2048,2048], float32[2048,2048], int64[] | float16[2048,2048], float32[2048,2048], float32[2048,2048] | 36 |
| optimizer | model.layers.*.self_attn.o_proj.weight | repack_updated_weight | float16[2048,2048] | float16[2048,2048] | 72 |
| optimizer | model.layers.*.mlp.gate_proj.weight | adamw | float16[11008,2048], float16[11008,2048], float32[11008,2048], float32[11008,2048], int64[] | float16[11008,2048], float32[11008,2048], float32[11008,2048] | 36 |
| optimizer | model.layers.*.mlp.gate_proj.weight | repack_updated_weight | float16[11008,2048] | float16[2048,11008] | 36 |
| optimizer | model.layers.*.mlp.gate_proj.weight | repack_updated_weight | float16[11008,2048] | float16[11008,2048] | 36 |
| optimizer | model.layers.*.mlp.up_proj.weight | adamw | float16[11008,2048], float16[11008,2048], float32[11008,2048], float32[11008,2048], int64[] | float16[11008,2048], float32[11008,2048], float32[11008,2048] | 36 |
| optimizer | model.layers.*.mlp.up_proj.weight | repack_updated_weight | float16[11008,2048] | float16[2048,11008] | 36 |
| optimizer | model.layers.*.mlp.up_proj.weight | repack_updated_weight | float16[11008,2048] | float16[11008,2048] | 36 |
| optimizer | model.layers.*.mlp.down_proj.weight | adamw | float16[2048,11008], float16[2048,11008], float32[2048,11008], float32[2048,11008], int64[] | float16[2048,11008], float32[2048,11008], float32[2048,11008] | 36 |
| optimizer | model.layers.*.mlp.down_proj.weight | repack_updated_weight | float16[2048,11008] | float16[11008,2048] | 36 |
| optimizer | model.layers.*.mlp.down_proj.weight | repack_updated_weight | float16[2048,11008] | float16[2048,11008] | 36 |
| optimizer | model.layers.*.input_layernorm.weight | adamw | float16[2048], float16[2048], float32[2048], float32[2048], int64[] | float16[2048], float32[2048], float32[2048] | 36 |
| optimizer | model.layers.*.post_attention_layernorm.weight | adamw | float16[2048], float16[2048], float32[2048], float32[2048], int64[] | float16[2048], float32[2048], float32[2048] | 36 |
| optimizer | model.norm.weight | adamw | float16[2048], float16[2048], float32[2048], float32[2048], int64[] | float16[2048], float32[2048], float32[2048] | 1 |
