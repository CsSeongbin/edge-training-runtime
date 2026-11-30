from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from training_workload.benchmark.bundle import export_bundle
from training_workload.benchmark.collect import scheduler_input


class DeviceBenchmarkTests(unittest.TestCase):
    def setUp(self):
        desc = dict(shape=[3], dtype="float16", stride=[1], offset=0)
        graph = {"tensors": {}, "operators": []}
        for layer in range(2):
            ids = [f"layer{layer}_{i}" for i in range(2)]
            graph["tensors"].update({k: dict(desc, storage=k) for k in ids})
            graph["operators"].append(dict(op="aten.neg.default", role=f"model.layers.{layer}.ffn",
                                           phase="forward", inputs=ids[:1], outputs=ids[1:],
                                           args=({"tensor": ids[0]},), kwargs={}))
        with tempfile.TemporaryDirectory() as d:
            self.manifest = export_bundle(Path(d), graph, {"peak": {"bytes": 500}})
        key, = self.manifest["kernels"]
        self.assertEqual(self.manifest["calls"], [key, key])
        r = dict(wall_ns=20, storage_ns=12, memcpy_ns=6, bytes=24<<20, concurrent_calls=0)
        idle = {d:[dict(r) for _ in range(3)] for d in ("load", "offload")}
        self.run = dict(manifest_id=self.manifest["id"], device="fixture", backend="test",
                        transfer_backend="direct-aio-batches-v1",
                        schema=1, production_graphs_resident=True, with_overlap=False, graphs=["context/graph"], idle=idle,
                        transfer_config=self.manifest["transfer"],
                        memory=dict(before=[900]*5,ready=[700]*5,after_warmup=[650]*5),
                        resident_tensor_bytes={"backing0":50},
                        kernels={key:[dict(pu="cpu",kernel="neg",host_ns=[8,5,7])]})

    def test_measure_before_scheduling(self):
        p = scheduler_input(self.manifest, self.run)
        self.assertFalse(p["with_overlap"])
        self.assertEqual(p["tensor_budget_bytes"], 700)
        self.assertEqual(next(iter(p["kernel_costs"].values()))[0]["host_ns"], 7)
        self.assertEqual(p["idle"]["load"]["bytes_per_second"], (24<<20)*1e9/20)

    def test_collects_overlap_in_both_directions(self):
        run = deepcopy(self.run)
        run["with_overlap"] = True
        key, = run["kernels"]
        durations = {"load": 40, "offload": 50}
        run["kernels"][key][0]["overlap"] = {
            direction: [dict(row, wall_ns=duration, memcpy_ns=18, concurrent_calls=1)
                        for row in run["idle"][direction]]
            for direction, duration in durations.items()
        }
        profile = scheduler_input(self.manifest, run)
        self.assertTrue(profile["with_overlap"])
        for direction, duration in durations.items():
            rate = profile["kernel_costs"][key][0]["overlap"][direction]
            self.assertEqual(rate["bytes_per_second"], (24 << 20) * 1e9 / duration)

    def test_fail_closed(self):
        for field, value in (("kernels", {}), ("graphs", []), ("manifest_id", "other"),
                             ("with_overlap", True), ("production_graphs_resident", False)):
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                scheduler_input(self.manifest, {**self.run, field:value})
        bad = deepcopy(self.run)
        bad["idle"]["offload"][0]["wall_ns"] = 5
        with self.assertRaises(ValueError):
            scheduler_input(self.manifest,bad)

    def test_diagnostic_profile_reports_missing_production_backend(self):
        result = {**self.run, "production_graphs_resident": False, "graphs": []}
        with self.assertRaisesRegex(ValueError, "use a backend that prepares the full workload"):
            scheduler_input(self.manifest, result)
