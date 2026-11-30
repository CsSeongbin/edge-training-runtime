import unittest
from dataclasses import replace

from training_workload.planner.rematerialize import ReplayGraph, verify_versions
from training_workload.planner.search import PURE, search
from training_workload.planner.transfer import MIB, Op, Rates, Storage, Workload, solve


RATES = Rates(dict(read=1, write=1, copy_in=1, copy_out=1), {})
BUDGET = 2*MIB + 8192


def chain():
    stores = {"seed": Storage(4096, initial=True, pinned=True),
              "gate": Storage(MIB), "silu": Storage(MIB),
              "scratch": Storage(2*MIB, pinned=True)}
    ops = [Op("gate", 5000, "npu", "forward", ("seed",), ("gate",), kernel="packed_inline_matmul"),
           Op("silu", 3000, "gpu", "forward", ("gate",), ("silu",), kernel="silu"),
           Op("post", 12000000, "cpu", "forward"),
           Op("pressure", 2000, "cpu", "forward", (), ("scratch",)),
           Op("pre", 12000000, "cpu", "backward"),
           Op("use", 2000, "gpu", "backward", ("silu",))]
    return Workload(ops, stores)


class Chains(unittest.TestCase):
    def test_upstream_without_original_backward_read_or_offload(self):
        w = chain()
        result = search(w, RATES, BUDGET, 4096)
        self.assertEqual(result["transfer_only"]["total_bytes"], 2*MIB)
        best = result["minimum_transfer"]
        self.assertEqual((best["total_bytes"], best["recompute_ns"]), (0, 8000))
        self.assertEqual([r["producer"] for r in best["replays"]], ["gate", "silu"])
        self.assertEqual(best["replays"][1]["inputs"], (best["replays"][0]["bindings"]["gate"],))
        self.assertTrue(result["search_complete"])
        self.assertEqual(result["fastest"], result["transfer_only"])

    def test_shared_gate_and_second_replay_are_both_generated(self):
        w = chain()
        w = Workload([*w.ops, Op("silu_backward", 8000, "gpu", "backward", ("gate",))], w.storages)
        graph = ReplayGraph(w, PURE)
        plans = set(graph.plans(solve(w, RATES, BUDGET, staging=4096)))
        shared = frozenset({(0,5),(1,5)})
        split = shared | {(0,6)}

        self.assertEqual(plans, {frozenset(), frozenset({(0,6)}), frozenset({(1,5)}),
                                 frozenset({(1,5),(0,6)}), shared, split})
        one, trace = graph.build(shared)
        self.assertEqual(trace[0]["consumers"]["gate"], [trace[1]["name"], "silu_backward"])
        gate_buffer = trace[0]["bindings"]["gate"]
        last_use = next(end for k, _, end, _ in one.lifetimes(one.reference, ()) if k == gate_buffer)
        self.assertEqual(last_use, one.reference.end)
        two, trace2 = graph.build(split)
        self.assertEqual(trace2[0]["consumers"]["gate"], [trace2[1]["name"]])
        self.assertEqual(trace2[2]["consumers"]["gate"], ["silu_backward"])
        intervals = {k: (a,z) for k,a,z,_ in two.lifetimes(two.reference, ())}
        self.assertLess(intervals[trace2[0]["bindings"]["gate"]][1],
                        intervals[trace2[2]["bindings"]["gate"]][0])
        self.assertEqual(two.reference.end - one.reference.end, 5000)

        bad = list(one.ops)
        bad[-1] = replace(bad[-1], reads=("seed",))
        with self.assertRaisesRegex(ValueError, "Incorrect input version"):
            verify_versions(w, Workload(bad, one.storages), trace)

    def test_changed_input_version_and_rng_form_boundaries(self):
        w = chain()
        ops = list(w.ops)
        ops[2] = replace(ops[2], writes=("seed",))
        g = ReplayGraph(Workload(ops,w.storages), PURE)
        self.assertEqual(g.parents({(1,5)}), set())
        with self.assertRaises(ValueError):
            g.build({(0,5),(1,5)})
        ops[0] = replace(ops[0], kernel="native_dropout")
        self.assertNotIn("gate", ReplayGraph(Workload(ops,w.storages), PURE).owner)

    def test_split_is_selected_when_consumers_straddle_two_peaks(self):
        w = chain()
        ops = list(w.ops)
        ops.extend([Op("post_b", 12000000, "cpu", "backward"),
                    Op("second_pressure", 2000, "cpu", "backward", (), ("scratch2",)),
                    Op("pre_b", 12000000, "cpu", "backward"),
                    Op("use_again", 2000, "gpu", "backward", ("silu",))])
        stores = dict(w.storages, scratch2=w.storages["scratch"])
        result = search(Workload(ops, stores), RATES, BUDGET, 4096)
        best = result["minimum_transfer"]
        self.assertEqual(best["total_bytes"], 0)
        self.assertEqual([r["before"] for r in best["replays"] if r["producer"] == "silu"],
                         ["use", "use_again"])
        self.assertLessEqual(best["peak_bytes"], BUDGET)

    def test_prior_replay_can_be_reused_after_its_input_changes(self):
        w = chain()
        ops = [*w.ops, Op("update_seed", 4000, "cpu", "backward", ("seed",), ("seed",)),
               Op("use_gate", 2000, "gpu", "backward", ("gate",))]
        graph = ReplayGraph(Workload(ops, w.storages), PURE)
        self.assertNotIn((0,7), graph.roots)
        _, trace = graph.build({(0,5),(1,5)})
        self.assertIn("use_gate", trace[0]["consumers"]["gate"])

    def test_resident_activation_can_save_a_weight_read(self):
        w = chain()

        ops = list(w.ops)
        ops[3] = replace(ops[3], writes=("scratch",))
        ops.append(Op("dX", 8000, "npu", "backward", ("weight",)))
        stores = dict(w.storages, weight=Storage(2*MIB, initial=True, backed=True))
        w = Workload(ops, stores)
        result = search(w, RATES, 4*MIB+8192, 4096)
        self.assertEqual(result["transfer_only"]["offload_bytes"], 0)
        self.assertEqual(result["transfer_only"]["load_bytes"], 2*MIB)
        self.assertEqual(result["minimum_transfer"]["total_bytes"], 0)
        short = search(w, RATES, 4*MIB+8192, 4096, max_plans=1)
        self.assertFalse(short["search_complete"])
        self.assertFalse(short["minimum_transfer_proven"])

    def test_private_workspace_and_sibling_outputs(self):
        w = chain()
        stores = dict(w.storages, private=Storage(4096,pinned=True), twin=Storage(4096))
        ops = list(w.ops)
        ops[0] = replace(ops[0], writes=("gate","private","twin"))
        ops[5] = replace(ops[5], reads=("silu","twin"))
        rebuilt, trace = ReplayGraph(Workload(ops,stores), PURE).build({(0,5),(1,5)})
        ws = trace[0]["bindings"]["private"]
        self.assertEqual(len(rebuilt.accesses[ws]), 1)
        self.assertEqual(rebuilt.storages[ws], stores["private"])
        self.assertEqual(trace[0]["consumers"]["twin"], ["use"])


if __name__ == "__main__":
    unittest.main()
