import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import LlamaConfig, LlamaForCausalLM

from training_workload.graph.model import apply_lora
from training_workload.runtime.prepare import prepare


def parameters(package, raw, kinds):
    offset = 0
    items = {}
    for p in package["parameters"]:
        if "m" in kinds and not p["trainable"]:
            continue
        n = p["rows"] * p["cols"]
        for kind in kinds:
            data = raw[offset:offset + n]
            assert len(data) == n
            items[p["name"], kind] = torch.from_numpy(data.copy())
            offset += n
    assert offset == len(raw)
    return items


def read_checkpoint(path, package):
    with path.open("rb") as file:
        state = json.loads(file.readline())
        values = np.frombuffer(file.read(), dtype="<f4")
    return state, parameters(package, values, ("weight", "m", "v"))


class StagedMatmul(TorchDispatchMode):
    def __init__(self, tile):
        super().__init__()
        self.tile = tile
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            return func(*args, **(kwargs or {}))
        a, b = args
        m, k = a.shape[-2:]
        n = b.shape[-1]
        out = a.new_zeros((*a.shape[:-2], m, n))
        tile = self.tile
        for i in range(0, m, tile):
            for j in range(0, n, tile):
                for z in range(0, k, tile):
                    av = a[..., i:i+tile, z:z+tile].half().float()
                    bv = b[..., z:z+tile, j:j+tile].half().float()
                    out[..., i:i+tile, j:j+tile].add_(func(av, bv).half().float())
                    self.calls += 1
        return out


def compare(mode, base, package_path, step_out, tile=None):
    model = LlamaForCausalLM.from_pretrained(base, attn_implementation="eager")
    model.train()
    package = json.loads(package_path.read_bytes())
    initial = parameters(package, np.fromfile(package_path.with_name("weights.f32"),dtype="<f4"), ("weight",))
    if mode=="lora":
        settings = package["lora"]
        apply_lora(model, settings["targets"], settings["rank"],
                   settings["scale"]*settings["rank"],settings["dropout"])
    torch_params = {}
    for p in package["parameters"]:
        key = p["name"]
        if key.endswith(("lora_A","lora_B")):
            name, suffix = key.rsplit(".",1)
            param = getattr(model.get_submodule(name),suffix[-1]).weight
        elif p["name"].removesuffix(".weight") in package["lora"].get("targets",[]):
            param = model.get_submodule(key.removesuffix(".weight")).base.weight
        else:
            param = model.get_parameter(key)
        with torch.no_grad():
            param.copy_(initial[key,"weight"].view_as(param))
        if p["trainable"]:
            torch_params[key] = param
    opt = package["optimizer"]
    optimizer = torch.optim.AdamW(list(torch_params.values()), lr=opt["lr"], betas=(opt["beta1"],opt["beta2"]),
                                  eps=opt["eps"], weight_decay=opt["weight_decay"], foreach=False)
    row = json.loads(package_path.with_name("batches.jsonl").read_text().splitlines()[0])
    reference_mode = StagedMatmul(tile) if tile is not None else nullcontext()
    with reference_mode:
        result = model(input_ids=torch.tensor([row["input_ids"]]),
                       labels=torch.tensor([row["labels"]]),use_cache=False)
        result.loss.backward()
    if tile is not None:
        assert reference_mode.calls > 0
    optimizer.step()

    actual = json.loads((step_out/"loss.jsonl").read_text().splitlines()[0])
    assert (actual["qnn_matmul_calls"] > 0)==(mode=="full")
    _, state = read_checkpoint(step_out/"checkpoint.bin", package)
    grads = np.fromfile(step_out/"gradients.f32",dtype="<f4")
    offset = 0
    error = {"gradient":0.0,"weight":0.0,"m":0.0,"v":0.0}
    for name, param in torch_params.items():
        n = param.numel()
        expected = {"gradient":param.grad,"weight":param,
                    "m":optimizer.state[param]["exp_avg"],"v":optimizer.state[param]["exp_avg_sq"]}
        observed = {"gradient":torch.from_numpy(grads[offset:offset+n].copy()),
                    **{key:state[name,key] for key in ("weight","m","v")}}
        for key,value in observed.items():
            reference = expected[key].detach().reshape(-1)
            error[key]=max(error[key],torch.max(torch.abs(value-reference)).item())
        offset += n
    assert offset == len(grads)
    delta = abs(actual["loss"]-result.loss.item())
    print(json.dumps(dict(mode=mode,loss=actual["loss"],pytorch_loss=result.loss.item(),
                          pytorch_matmul="fp16_tiles" if tile is not None else "fp32",
                          loss_delta=delta,max_absolute_error=error,
                          dynamic_matmul_calls=actual["qnn_matmul_calls"])))
    if mode=="lora":
        assert delta<3e-6 and error["gradient"]<5e-6 and error["weight"]<5e-6
        assert error["m"]<5e-7 and error["v"]<5e-8
    elif tile is not None:
        assert delta<2e-3 and error["gradient"]<2e-3 and error["weight"]<2e-4
        assert error["m"]<2e-4 and error["v"]<2e-5
    else:
        assert delta<2e-3 and error["gradient"]<2e-3


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--runner",type=Path,required=True)
    cli.add_argument("--qnn-bridge",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(715)
    cfg=LlamaConfig(vocab_size=41,hidden_size=24,intermediate_size=32,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,
                    pad_token_id=0,tie_word_embeddings=True)
    base=root/"base"
    LlamaForCausalLM(cfg).save_pretrained(base)
    data=root/"train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in (
        {"input_ids":[1,5,7,9,11,4],"labels":[1,5,-100,9,11,4]},
        {"input_ids":[1,6,10,3,8,4]},
        {"input_ids":[1,16,23,3]},
    ))+"\n",encoding="utf8")
    configs={"lora":{},"full":{"qnn_bridge_library":str(a.qnn_bridge.resolve()),
                               "qnn_backend_library":"libQnnHtp.so","training_qnn_tile":8}}
    for mode, config in configs.items():
        force = root/f"{mode}.json"
        force.write_text(json.dumps(config))
        p=prepare(base,data,root/f"{mode}-parity",mode=mode,sequence_length=8,targets=["q_proj","lm_head"] if mode=="lora" else (),
                  rank=3,seed=24,lr=1e-3)
        def run(pkg,out,steps,*args,device=force,allowed=True):
            cmd=[str(a.runner.resolve()),"train",str(pkg),str(device),"--out",str(out),"--steps",str(steps),*args]
            r=subprocess.run(cmd,text=True,capture_output=True)
            if allowed and r.returncode:
                raise RuntimeError(r.stdout+r.stderr)
            if not allowed:
                assert r.returncode and "requires a native QNN" in r.stderr
            return r
        out=root/f"{mode}-step"
        run(p,out,1,"--dump-gradients")
        compare(mode,base,p,out)
        if mode=="full":
            compare(mode,base,p,out,config["training_qnn_tile"])

        p=prepare(base,data,root/f"{mode}-resume",mode=mode,sequence_length=8,targets=["q_proj"] if mode=="lora" else (),
                  rank=3,dropout=0.25 if mode=="lora" else 0,shuffle=True,seed=61)
        continuous=root/f"{mode}-continuous"
        split=root/f"{mode}-split"
        run(p,continuous,5,"--save-every","3")
        run(p,split,2,"--save-every","3")
        with (split/"loss.jsonl").open("a") as file:
            file.write('{"step":3,"loss":0}\n')
        (split/"checkpoint.bin.tmp").write_text("interrupted write")
        run(p,split,5,"--resume","--save-every","3")
        def values(folder):
            with (folder/"checkpoint.bin").open("rb") as file:
                header=json.loads(file.readline())
                assert header["step"]==header["cursor"]==5
                result=file.read()
            logs=[json.loads(l) for l in (folder/"loss.jsonl").read_text().splitlines()]
            return result, [(r["step"],r["loss"],r["valid_tokens"]) for r in logs]
        assert values(continuous)==values(split)
        print(mode,"continuous/resume match byte for byte at step 5")
        if mode=="full":
            blank=root/"missing-npu.json"
            blank.write_text("{}")
            run(p,root/"no-bridge",1,device=blank,allowed=False)


if __name__ == "__main__":
    main()
