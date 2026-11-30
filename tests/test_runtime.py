from copy import deepcopy
import unittest

from training_workload.benchmark.bundle import kernel_spec
from training_workload.planner.profile import benchmark_problem
from training_workload.planner.search import search
from training_workload.runtime.package import package


def fixture():
    tensors = {k: dict(shape=[1024], dtype="float32", storage=k) for k in ("input","intermediate","result")}
    ops = []
    for src, dst in (("input","intermediate"), ("intermediate","result")):
        ops.append(dict(op="aten.neg.default", inputs=[src], outputs=[dst], phase="forward",
                        args=[{"tensor":src}], kwargs={}, role="smoke"))
    graph = dict(manifest_id="smoke-bundle", tensors=tensors, operators=ops, parameter_aliases={}, model_buffers=[],
                 physical_sources=[], retained_until_end=["result"], raw_storage_bytes={})
    kernels = {"kernel_0":kernel_spec(graph, ops[0])}
    sample = dict(bytes_per_second=1e9,storage_ns=3000,memcpy_ns=1000)
    profile = dict(schema=2, manifest_id=graph["manifest_id"], kernels=kernels,
                   backend="native-general-v1", transfer_backend="direct-aio-batches-v1",
                   idle=dict(load=sample, offload=sample), calls=["kernel_0"]*len(ops), with_overlap=False,
                   tensor_budget_bytes=16*1024, transfer_config=dict(payload_bytes=4096, memcpy_bytes=4096,
                   load_request_bytes=4096, offload_request_bytes=4096, load_qd=1, offload_qd=1),
                   kernel_costs={k:[dict(pu="cpu", kernel="cpu:neg/native",host_ns=1000)] for k in kernels})
    return graph, profile


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.profile = fixture()
        self.work, rates, budget, self.staging, self.fixed = benchmark_problem(self.graph,self.profile)
        self.plan = search(self.work,rates,budget,self.staging)["fastest"]

    def bind(self):
        return package(self.graph,self.profile,self.work,self.plan,self.staging,self.fixed)

    def test_chain_shares_physical_output(self):
        data = self.bind()
        self.assertEqual(data["calls"][0]["buffers"]["T1"],data["calls"][1]["buffers"]["T0"])
        self.assertEqual(data["assets"],{"input":0})
        self.assertEqual(data["scratch_bytes"],0)
        self.assertEqual([e[2] for e in data["events"] if e[0]==1000],
                         ["join_compute","free","alloc","compute"])

    def test_rejects_kernel_mismatch(self):
        self.graph["operators"][0]["args"]=[]
        with self.assertRaisesRegex(ValueError,"Kernel specification mismatch"):
            self.bind()

    def test_replay_writes_to_new_generation(self):
        original=self.plan["operators"][0]
        rep=dict(name="@test",producer=original["name"],bindings={"intermediate":"@out"})
        clone=dict(deepcopy(original),name="@test",writes=("@out",),start_ns=1000,end_ns=2000)
        self.plan["replays"]=[rep]
        self.plan["operators"].insert(1,clone)
        self.plan["operators"][2].update(start_ns=2000,end_ns=3000,reads=("@out",))
        self.plan["step_ns"]=3000
        data=self.bind()
        self.assertEqual(data["calls"][1]["buffers"]["T1"],"@out")
        self.assertEqual(data["calls"][2]["buffers"]["T0"],"@out")

    def test_eviction_uses_scratch_for_matching_reload(self):
        self.plan["operators"][1].update(start_ns=2000,end_ns=3000)
        self.plan["step_ns"]=3000
        self.plan["transfers"]=[dict(storage="intermediate", before_op=1, kind=k, bytes=4096,
            offset=0,start=t,end=t+100) for k,t in zip(
                ("copy_out","write","read","copy_in"),(1000,1100,1700,1800))]
        data=self.bind()
        self.assertTrue(all(t["scratch"] for t in data["transfers"]))
        self.assertIn((1200,2,"free","intermediate"),data["events"])
        self.assertIn((1800,3,"alloc","intermediate"),data["events"])
