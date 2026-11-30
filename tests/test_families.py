import json
from pathlib import Path
import tempfile
import unittest

import torch

from training_workload.benchmark.bundle import export_bundle
from training_workload.graph.memory import estimate_memory
from training_workload.graph.model import (
    attention_geometry,
    attention_windows,
    build_training_graph,
    capture_training_step,
    iter_attention_tiles,
    prepare_capture_workload,
    resolve_model,
)


class FamilyTests(unittest.TestCase):
    def test_qwen3_shapes_and_windows(self):
        spec = resolve_model("qwen3-0.6b")
        spec["config"].update(
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            layer_types=["full_attention", "sliding_attention"],
            sliding_window=128,
            vocab_size=521,
        )
        for policy in ("restore", "saved_p"):
            graph = build_training_graph(spec, 1, 1025, attention_state=policy)
            self.assertEqual(
                graph["tensors"]["model.layers.0.self_attn.q_norm.weight"]["shape"],
                [32],
            )
            for suffix in ("q_norm", "k_norm"):
                key = f"model.layers.1.self_attn.{suffix}.weight"
                self.assertTrue(
                    any(
                        key in op["inputs"]
                        for op in graph["operators"]
                        if op["phase"] == "forward"
                    )
                )
            qks = [op for op in graph["operators"] if op["op"] == "qk_matmul"]
            self.assertEqual(
                [
                    sum(op["role"].startswith(f"model.layers.{i}.") for op in qks)
                    for i in range(2)
                ],
                [6, 5],
            )
            self.assertTrue(
                all(op["window"] == 128 for op in qks if "layers.1." in op["role"])
            )
            self.assertGreater(estimate_memory(graph)["peak"]["bytes"], 0)

    def test_window_boundaries(self):
        for window in (1, 128, 512, 513, 4096):
            dims = attention_geometry(1100, 4, 2, 8, window=window)
            pairs = {(q, k) for _, q, k, _ in iter_attention_tiles(1, 1100, dims)}
            expected = {
                (q // 512, k // 512)
                for q in range(1100)
                for k in range(max(0, q - window + 1), q + 1)
            }
            self.assertEqual(pairs, expected)
            self.assertEqual(dims["saved_cells"], 4 * 512**2 * len(pairs))

    def test_raw_local_config_and_real_moe(self):
        config = dict(
            model_type="qwen2_moe",
            architectures=["Qwen2MoeForCausalLM"],
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            max_position_embeddings=32,
            use_cache=False,
        )
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            (d / "config.json").write_text(json.dumps(config))
            spec = resolve_model(str(d))
            with self.assertRaisesRegex(ValueError, "capture_step"):
                attention_windows(spec["config"])
            with torch.random.fork_rng():
                torch.manual_seed(5)
                m, opt, loss = prepare_capture_workload(spec, None, 1, 6, "cpu")
                graph = capture_training_step(m, opt, loss, spec, 1, 6)
            manifest = export_bundle(d / "bundle", graph, estimate_memory(graph))
            self.assertEqual(
                {v["phase"] for v in manifest["kernels"].values()},
                {"forward", "backward", "optimizer"},
            )
            self.assertTrue(any("topk" in op["op"] for op in graph["operators"]))
            self.assertTrue(any(".experts." in k for k in graph["parameter_aliases"]))
            self.assertEqual(manifest["workload"]["weight_mode"], "as_executed")

    def test_vision_fixture_executes_image_encoder(self):
        from safetensors.torch import save_file

        cfg = dict(
            model_type="qwen2_vl",
            architectures=["Qwen2VLForConditionalGeneration"],
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            use_cache=False,
            image_token_id=50,
            video_token_id=51,
            vision_start_token_id=52,
            vision_end_token_id=53,
            rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
            vision_config=dict(
                depth=1,
                embed_dim=16,
                hidden_size=32,
                num_heads=2,
                patch_size=2,
                temporal_patch_size=1,
                spatial_merge_size=2,
            ),
        )
        spec = {"config": cfg, "checkpoint": "tiny-vision"}
        ids = torch.tensor([[2, 52, 50, 53, 4, 5]])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "inputs.safetensors"
            save_file(
                dict(
                    input_ids=ids,
                    labels=ids.clone(),
                    pixel_values=torch.zeros(4, 12),
                    image_grid_thw=torch.tensor([[1, 2, 2]]),
                ),
                str(path),
            )
            m, opt, loss = prepare_capture_workload(spec, path, 1, 6, "cpu")
            g = capture_training_step(m, opt, loss, spec, 1, 6)
            self.assertTrue(any("visual" in op["role"] for op in g["operators"]))
            export_bundle(Path(name) / "bundle", g, estimate_memory(g))

    def test_llama_vision_cross_attention(self):
        from safetensors.torch import save_file

        spec = {
            "checkpoint": "tiny-mllama",
            "config": {
                "model_type": "mllama",
                "architectures": ["MllamaForConditionalGeneration"],
                "image_token_index": 64,
                "text_config": dict(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=2,
                    cross_attention_layers=[1],
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=64,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                    use_cache=False,
                    rope_scaling={"rope_type": "default"},
                ),
                "vision_config": dict(
                    hidden_size=16,
                    intermediate_size=24,
                    num_attention_heads=2,
                    num_hidden_layers=1,
                    num_global_layers=1,
                    image_size=4,
                    patch_size=2,
                    max_num_tiles=1,
                    supported_aspect_ratios=[[1, 1]],
                    intermediate_layers_indices=[0],
                    vision_output_dim=32,
                ),
            },
        }
        ids = torch.tensor([[1, 64, 5, 3]])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "vision.safetensors"
            save_file(
                dict(
                    input_ids=ids,
                    labels=torch.tensor([[1, -100, 5, 3]]),
                    pixel_values=torch.zeros(1, 1, 1, 3, 4, 4),
                    aspect_ratio_ids=torch.ones(1, 1, dtype=torch.long),
                    aspect_ratio_mask=torch.ones(1, 1, 1, dtype=torch.long),
                    cross_attention_mask=torch.ones(1, 4, 1, 1, dtype=torch.long),
                ),
                str(path),
            )
            m, opt, loss = prepare_capture_workload(spec, path, 1, 4, "cpu")
            g = capture_training_step(m, opt, loss, spec, 1, 4)
            self.assertTrue(any("cross_attn" in op["role"] for op in g["operators"]))
            self.assertTrue(any("vision_model" in op["role"] for op in g["operators"]))
            export_bundle(Path(name) / "bundle", g, estimate_memory(g))
