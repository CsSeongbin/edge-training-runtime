import json
from importlib.resources import files
import unittest

from training_workload.graph.memory import compare_target, estimate_memory
from training_workload.graph.model import (
    attention_geometry,
    build_training_graph,
    iter_attention_tiles,
    round_up,
    vocab_geometry,
)

ROOT = files("training_workload.graph")


def tiny(model="llama-3.2-3b"):
    spec = json.loads((ROOT / "models" / (model + ".json")).read_text())
    spec["config"].update(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        num_hidden_layers=2,
        vocab_size=8197,
    )
    return spec


class TrainingGraphTests(unittest.TestCase):
    def test_geometry(self):
        for s in (256, 512, 513, 1024, 1025, 4096):
            dims = attention_geometry(s, 24, 8, 128)
            blocks = (s + 511) // 512
            causal = list(iter_attention_tiles(1, s, dims))
            self.assertEqual(len(causal), blocks * (blocks + 1) // 2)
            self.assertEqual(causal[-1][-1], [s - (blocks - 1) * 512] * 2)
            self.assertEqual(dims["tile"], min(512, s))
            v = vocab_geometry(s, 128256, 3072, 512)
            self.assertEqual(v["native_bytes"], 157548544)
            self.assertEqual(v["panels"], 16)
        self.assertEqual(vocab_geometry(129, 8197, 64, 32)["capacity"], 160)
        self.assertEqual(attention_geometry(256, 24, 8, 128, "padded")["tile"], 512)

    def test_model_layouts_and_tail(self):
        for model in ("llama-3.2-3b", "llama-3.1-8b", "qwen2.5-3b"):
            for mode in ("packed_split", "native_shared"):
                with self.subTest(model=model, mode=mode):
                    g = build_training_graph(
                        tiny(model),
                        2,
                        513,
                        lora_targets=["q_proj", "k_proj"],
                        lora_rank=4,
                        weight_mode=mode,
                    )
                    ops, tensors = g["operators"], g["tensors"]
                    r = estimate_memory(g)
                    self.assertTrue(
                        all(
                            k in tensors
                            for op in ops
                            for k in (*op["inputs"], *op["outputs"])
                        )
                    )
                    self.assertEqual(sum(op["op"] == "adamw" for op in ops), 8)
                    self.assertEqual(sum(op["op"] == "qk_matmul" for op in ops), 12)
                    ce = [
                        op for op in ops if op["op"] == "shifted_cross_entropy_inplace"
                    ]
                    self.assertEqual([op["active_rows"] for op in ce], [512, 1] * 2)
                    self.assertEqual(
                        sum(op["valid_next_token_rows"] for op in ce), 2 * 512
                    )
                    self.assertFalse(
                        any(
                            t["shape"][-2:] == [513, 8197]
                            or t["shape"][-2:] == [513, 513]
                            for t in tensors.values()
                        )
                    )
                    w = "model.layers.1.self_attn.k_proj.base.weight"
                    if mode == "packed_split":
                        self.assertNotIn(w, r["weight_arena"])
                        self.assertIn("model.embed_tokens.weight", r["weight_arena"])
                        for direction in ("forward", "dx"):
                            key = f"pack/{w}/0+32/{direction}"
                            self.assertEqual(
                                r["weight_arena"][key]["bytes"], 32 * 64 * 2
                            )
                        tail = next(
                            t
                            for t in tensors.values()
                            if t.get("source_rows") == [8192, 8197]
                        )
                        self.assertEqual(sorted(tail["shape"]), [32, 64])
                    else:
                        self.assertIn(w, r["weight_arena"])
                        self.assertFalse(
                            any(
                                t.get("kind") == "packed_weights"
                                for t in tensors.values()
                            )
                        )
                        tr = [
                            op
                            for op in ops
                            if op["op"] == "transpose_copy" and op["role"] == "lm_head"
                        ]
                        self.assertEqual(len(tr), 8)
                        self.assertEqual(
                            tensors[tr[-1]["outputs"][0]]["shape"], [64, 5]
                        )
                    self.assertGreaterEqual(
                        r["peak_with_prepared_workspaces"]["bytes"], r["peak"]["bytes"]
                    )
                    self.assertTrue(compare_target(r, r["peak"]["bytes"])["fits"])
                    self.assertEqual(
                        compare_target(r, r["peak"]["bytes"] - 1)["excess_bytes"], 1
                    )

    def test_full_training_and_embedding(self):
        g = build_training_graph(tiny(), 1, 20, attention_state="saved_p")
        self.assertEqual(
            len([o for o in g["operators"] if o["op"] == "adamw"]),
            len(set(g["parameter_aliases"].values())),
        )
        self.assertTrue(any(o["op"] == "repack_updated_weight" for o in g["operators"]))
        self.assertFalse(any(o["op"] == "qk_matmul_restore_p" for o in g["operators"]))
        self.assertEqual(
            len(
                [
                    t
                    for t in g["tensors"].values()
                    if t.get("kind") == "saved_activation"
                ]
            ),
            4,
        )
        self.assertEqual(
            sum(o["op"] == "vocab_dx_panel_accumulate" for o in g["operators"]), 2
        )
        for mode in ("packed_split", "native_shared"):
            a = build_training_graph(
                tiny(),
                1,
                20,
                weight_mode=mode,
                embedding="storage",
                lora_targets=["lm_head"],
                lora_rank=3,
            )
            self.assertEqual(sum(o["op"] == "adamw" for o in a["operators"]), 2)
            self.assertEqual(
                ("model.embed_tokens.weight" in estimate_memory(a)["weight_arena"]),
                mode == "native_shared",
            )
            self.assertTrue(
                any(o["op"] == "embedding_read_rows" for o in a["operators"])
            )
        with self.assertRaises(ValueError):
            build_training_graph(tiny(), 1, 20, embedding="storage")

    def test_known_runtime_workspace_and_arena(self):
        vocab = vocab_geometry(1024, 128256, 3072, 512)
        self.assertEqual(
            sum(vocab[k] for k in ("native_bytes", "host_bytes", "ce_staging_bytes")),
            165908480,
        )
        d = attention_geometry(1024, 24, 8, 128)

        q, kv, score = 24 * 512 * 128, 8 * 512 * 128, 24 * 512 * 512
        self.assertEqual(
            d["restore_forward"],
            sum(
                [
                    2 * q,
                    4 * kv,
                    4 * kv,
                    2 * score,
                    2 * score,
                    2 * q,
                    4 * q,
                    4 * 24 * 512 * 3,
                    2 * 24 * 1024 * 128,
                    4 * 24 * 1024,
                ]
            ),
        )
        self.assertEqual(
            d["restore_backward"],
            max(8*score + 8*q + 16*kv + 4*24*512, sum(
                [
                    2 * q,
                    2 * q,
                    4 * kv,
                    4 * kv,
                    2 * score,
                    2 * score,
                    2 * q,
                    4 * q,
                    8 * kv,
                    8 * kv,
                    4 * 24 * 512,
                ]
            )),
        )
        g = build_training_graph(tiny(), 1, 12, lora_targets=["q_proj"], lora_rank=3)
        arena = estimate_memory(g)["weight_arena"]
        end = 0
        for item in arena.values():
            self.assertEqual(item["offset"], round_up(end, 128))
            end = item["offset"] + item["bytes"]
