import unittest
from dataclasses import replace
from training_workload.benchmark.bundle import kernel_spec
from training_workload.planner.profile import benchmark_problem
from training_workload.planner.search import Recipe, rewrite, search
from training_workload.planner.transfer import ALIGN, MIB, Op, Rates, Storage, Workload

rates = Rates(dict(read=1, write=1, copy_in=1, copy_out=1), {})


def replayable_graph(duration=20_000_000):


    ops = [
        Op("make", duration, "cpu", "forward", ("input",), ("act",), "mul", "mul"),
        Op("post", 12_000_000, "gpu", "forward"),
        Op("peak", 1_000_000, "gpu", "forward", (), ("scratch",)),
        Op("pre", 12_000_000, "gpu", "backward"),
        Op("consume", 100_000, "cpu", "backward", ("act",)),
    ]
    stores = dict(input=Storage(4096, initial=True, pinned=True),
                  act=Storage(MIB), scratch=Storage(2*MIB, pinned=True))
    return Workload(ops, stores)


class Planning(unittest.TestCase):
    def test_slower_recompute_still_finds_volume_minimum(self):
        r = search(replayable_graph(), rates, 2*MIB + 8192, 4096)
        self.assertEqual(r["candidates"], 1)
        self.assertEqual(r["transfer_only"]["stall_ns"], 0)
        self.assertEqual(r["transfer_only"]["total_bytes"], 2*MIB)
        self.assertEqual(r["minimum_transfer"]["total_bytes"], 0)
        self.assertEqual(r["minimum_transfer"]["recompute_ns"], 20_000_000)
        self.assertEqual(r["fastest"], r["transfer_only"])
        for name in ("transfer_only", "minimum_transfer", "fastest"):
            self.assertLessEqual(r[name]["peak_bytes"], r["budget_bytes"])
            self.assertEqual(r[name]["step_ns"], sum(o["end_ns"]-o["start_ns"] for o in r[name]["operators"]) + r[name]["stall_ns"])

    def test_rng_is_not_replayed(self):
        r = search(replayable_graph(), rates, 2*MIB + 8192, 4096, pure=frozenset())
        self.assertEqual(r["evaluated"], 1)

    def test_exposed_transfers_make_recompute_faster(self):
        w = replayable_graph(30_000)
        w = Workload([replace(o, ns=400_000) if o.name in ("post","pre") else o for o in w.ops], w.storages)
        r = search(w, rates, 2*MIB + 8192, 4096)
        self.assertGreater(r["transfer_only"]["stall_ns"], r["fastest"]["recompute_ns"])
        self.assertEqual(r["fastest"]["targets"], ["act"])
        self.assertEqual(r["fastest"]["stall_ns"], 0)

    def test_search_accounts_for_overlap_costs_by_default(self):
        work = Workload([
            Op("produce", 100, "cpu", "forward", ("input",), ("act",), kernel="mul"),
            Op("forward", 15_000, "gpu", "forward", profile="slow-copy"),
            Op("peak", 1000, "gpu", "forward", writes=("scratch",)),
            Op("backward", 15_000, "gpu", "backward", profile="slow-copy"),
            Op("consume", 100, "cpu", "backward", ("act",)),
        ], dict(input=Storage(ALIGN, initial=True, pinned=True), act=Storage(ALIGN),
                scratch=Storage(2 * ALIGN, pinned=True)))
        slow = dict(rates.idle, copy_in=0.2, copy_out=0.2)
        budget = 3 * ALIGN
        idle = search(work, rates, budget, ALIGN)["transfer_only"]
        overlap = search(work, Rates(rates.idle, {"slow-copy": slow}), budget, ALIGN)["transfer_only"]
        self.assertEqual(idle["total_bytes"], 2 * ALIGN)
        self.assertEqual(overlap["total_bytes"], idle["total_bytes"])
        self.assertEqual(overlap["peak_bytes"], budget)
        self.assertEqual(idle["stall_ns"], 0)
        self.assertGreater(overlap["stall_ns"], 0)

    def test_shared_outputs_and_dependency_order(self):
        stores = {k:Storage(4096, initial=(k=="x")) for k in ("x","a","b","c")}
        w = Workload([Op("ab",10,"cpu","forward",("x",),("a","b")),
                      Op("c",20,"cpu","forward",("a","b"),("c",)),
                      Op("use_c",3,"gpu","backward",("c",)),
                      Op("use_ab",4,"gpu","backward",("a","b"))], stores)
        updated = rewrite(w, [Recipe(0,("a",),3), Recipe(0,("b",),3), Recipe(1,("c",),2)])
        ab, c = [o for o in updated.ops if o.phase=="recompute"]
        self.assertEqual(ab.writes,c.reads)
        self.assertEqual(updated.ops[-2].reads,c.writes)
        self.assertEqual(updated.ops[-1].reads,ab.writes)

    def test_measured_profile_entry(self):
        graph = dict(manifest_id="test-bundle", tensors={"x":dict(storage="s",shape=[1024],dtype="float32"),
                              "y":dict(shape=[1024],dtype="float32",kind="activation")},
                     operators=[dict(inputs=["x"],outputs=["y"],role="x",op="aten.mul.Tensor",phase="forward")],
                     raw_storage_bytes={"s":4096},parameter_aliases={"x":"x"},model_buffers=[],physical_sources=[])
        sample = dict(bytes_per_second=1e9,storage_ns=3000,memcpy_ns=1000)
        spec = kernel_spec(graph, graph["operators"][0])
        profile = dict(schema=2, manifest_id=graph["manifest_id"], kernels={"a":spec},
                       idle=dict(load=sample,offload=sample),
                       calls=["a"], kernel_costs={"a":[dict(host_ns=7500,pu="gpu")]},with_overlap=False,
                       tensor_budget_bytes=16384,transfer_config=dict(payload_bytes=4096,load_request_bytes=4096,
                       load_qd=1,offload_request_bytes=4096,offload_qd=1,memcpy_bytes=4096))
        w, measured, budget, staging, fixed = benchmark_problem(graph,profile)
        self.assertEqual(measured.measured, {})
        self.assertAlmostEqual(1/measured.idle["read"]+1/measured.idle["copy_in"],1)
        self.assertEqual(search(w,measured,budget,staging,fixed=fixed)["fastest"]["peak_bytes"],12288)

        slowed = dict(sample, bytes_per_second=5e8, memcpy_ns=5000)
        profile["with_overlap"] = True
        profile["kernel_costs"]["a"][0]["overlap"] = dict(load=slowed, offload=slowed)
        w, measured, *_ = benchmark_problem(graph, profile)
        during = measured.curves(w.reference, aware=True)
        idle = measured.curves(w.reference, aware=False)
        for phase in ("copy_in", "copy_out"):
            self.assertAlmostEqual(during[phase].service(w.reference.end), 6000)
            self.assertAlmostEqual(idle[phase].service(w.reference.end), 30000)

        graph["tensors"]["x"]["shape"] = [512]
        with self.assertRaisesRegex(ValueError, "Kernel specification mismatch"):
            benchmark_problem(graph, profile)

    def test_only_target_weight_sources_are_pinned_through_transpose(self):
        tensors, ops, aliases = {}, [], {}
        for op, role in (("projection_forward", "model.layers.0.q_proj"),
                         ("projection_forward", "model.layers.1.q_proj"),
                         ("vocab_matmul", "lm_head")):
            weight, view, transposed, data, out = (f"{role}/{key}" for key in
                                                     ("weight", "panel", "transpose", "input", "output"))
            for key in (weight, view, transposed, data, out):
                tensors[key] = dict(shape=[32, 64], dtype="float16")
            tensors[view]["alias"] = weight
            aliases[weight] = weight
            ops.extend([dict(op="transpose_copy", role=role, phase="forward", inputs=[view], outputs=[transposed]),
                        dict(op=op, role=role, phase="forward", inputs=[data, transposed], outputs=[out])])
        graph = dict(manifest_id="transpose-test", tensors=tensors, operators=ops, raw_storage_bytes={},
                     parameter_aliases=aliases, model_buffers=[], physical_sources=list(aliases))
        sample = dict(bytes_per_second=1e9, storage_ns=3000, memcpy_ns=1000)
        keys = [str(i) for i in range(len(ops))]
        profile = dict(schema=2, manifest_id=graph["manifest_id"], with_overlap=False,
                       calls=keys, kernels={k: kernel_spec(graph, op) for k, op in zip(keys, ops)},
                       kernel_costs={k: [dict(host_ns=7500, pu="cpu")] for k in keys},
                       idle=dict(load=sample, offload=sample), tensor_budget_bytes=1 << 20,
                       transfer_config=dict(payload_bytes=4096, load_request_bytes=4096, load_qd=1,
                                            offload_request_bytes=4096, offload_qd=1, memcpy_bytes=4096))
        work, *_ = benchmark_problem(graph, profile)
        self.assertEqual({s for s, store in work.storages.items() if store.pinned},
                         {"model.layers.0.q_proj/weight", "lm_head/weight"})
        self.assertNotIn("model.layers.0.q_proj/weight", {g.storage for g in work.gaps})


if __name__ == "__main__":
    unittest.main()
