import argparse
import json
from math import prod
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from training_workload.benchmark.bundle import kernel_spec
from training_workload.graph.model import build_training_graph


DTYPES = {"float16": "<f2", "float32": "<f4", "int64": "<i8", "uint8": "u1"}


def backing(graph, key):
    tensor = graph["tensors"][key]
    if "pool" in tensor:
        return "pool/" + tensor["pool"]
    return backing(graph, tensor["alias"]) if "alias" in tensor else tensor.get("storage", key)


def execute(runner, graph, ops, inputs, outputs):
    sizes, calls = {}, []
    for op in ops:
        spec = kernel_spec(graph, op)
        bindings = {}
        for i, key in enumerate(dict.fromkeys(op["inputs"] + op["outputs"])):
            name = f"T{i}"
            store = bindings[name] = backing(graph, key)
            tensor = spec["tensors"][name]
            num_bytes = prod(tensor["shape"]) * np.dtype(DTYPES[tensor["dtype"]]).itemsize
            sizes[store] = max(sizes.get(store, 0), graph["raw_storage_bytes"].get(store, num_bytes))
        calls.append(dict(spec=spec, bindings=bindings))
    buffers = {key: bytearray(size) for key, size in sorted(sizes.items())}

    def view(key):
        tensor = graph["tensors"][key]
        dtype = np.dtype(DTYPES[tensor["dtype"]])
        stride = tensor.get("stride")
        offset = tensor.get("offset", tensor.get("offset_elements", 0)) * dtype.itemsize
        return np.ndarray(tensor["shape"], dtype, buffers[backing(graph, key)], offset,
                          strides=None if stride is None else tuple(s * dtype.itemsize for s in stride))

    for key, value in inputs.items():
        view(key)[...] = value.detach().cpu().numpy()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixture, incoming, outgoing = (root / n for n in ("fixture.json", "input.bin", "output.bin"))
        fixture.write_text(json.dumps(dict(calls=calls, buffers=sizes)), encoding="utf8")
        incoming.write_bytes(b"".join(buffers.values()))
        subprocess.run([str(runner), str(fixture), str(incoming), str(outgoing)], check=True)
        with outgoing.open("rb") as stream:
            for data in buffers.values():
                assert stream.readinto(data) == len(data)
            assert not stream.read(1)
    return [torch.from_numpy(view(key).astype(np.float32, copy=True)) for key in outputs]


def packed(w, shape):
    k, n = shape
    padded = F.pad(w, (0, n - w.shape[1], 0, k - w.shape[0]))
    return padded.reshape(k//32, 16, 2, n//32, 32).permute(3,0,1,4,2).contiguous().reshape(shape)


def assert_close(case, actual, expected, *, atol, rtol):
    torch.testing.assert_close(actual, expected.float(), atol=atol, rtol=rtol)
    print(f"{case}: max absolute error {(actual - expected.float()).abs().max():.7g}")


def model(vocab):
    config = LlamaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=1024, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    net = LlamaForCausalLM(config).eval()
    return net, dict(checkpoint="local-test-llama", config=config.to_dict())


def attention(runner, policy, window=None):
    net, spec = model(41)
    seq, batch = 517, 2
    if window:
        spec["config"].update(layer_types=["sliding_attention"], sliding_window=window)
    g = build_training_graph(spec, batch, seq, attention_state=policy, weight_mode="native_shared")
    tiles = [o for o in g["operators"] if "tile" in o]
    assert len([o for o in tiles if o["op"] == "qk_matmul"]) == batch * 3
    layer = net.model.layers[0]
    tokens = torch.randint(0, net.config.vocab_size, (batch, seq))
    with torch.no_grad():
        hidden = layer.input_layernorm(net.model.embed_tokens(tokens))
        q, k, v = [proj(hidden).reshape(batch, seq, heads, 4).transpose(1, 2)
                   for proj, heads in ((layer.self_attn.q_proj, 4), (layer.self_attn.k_proj, 2),
                                       (layer.self_attn.v_proj, 2))]
        q, k = apply_rotary_pos_emb(q, k, *net.model.rotary_emb(hidden, torch.arange(seq).unsqueeze(0)))
    q, k, v = [x.half().float().detach().requires_grad_() for x in (q, k, v)]
    scores = q @ k.repeat_interleave(2, dim=1).transpose(-1, -2) / 2
    row = torch.arange(seq)[:, None]
    mask = row < row.T
    if window:
        mask |= row - row.T >= window
    probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
    if policy == "saved_p":
        probs = probs.half().float()
    expected = (probs @ v.repeat_interleave(2, dim=1)).transpose(1, 2).contiguous()
    dy = torch.randn_like(expected).mul_(0.1).half().float()
    reference = torch.autograd.grad(expected, (q, k, v), dy)
    qk = next(o for o in tiles if o["op"] == "qk_matmul")
    pv = next(o for o in tiles if o["op"] == "pv_matmul")
    dv = next(o for o in tiles if o["op"] == "dv_matmul")
    names = [next(o for o in tiles if o["op"] == "publish_attention")["outputs"][0],
             *next(o for o in tiles if o["op"] == "publish_dq")["outputs"],
             *next(o for o in tiles if o["op"] == "publish_kv_grads")["outputs"]]
    output = execute(runner, g, tiles, dict(zip([*qk["inputs"][:2], pv["inputs"][1], dv["inputs"][0]],
                                                (q, k, v, dy))), names)
    for key, actual, ref in zip(("O", "dQ", "dK", "dV"), output, (expected, *reference)):
        assert_close(f"attention {policy} window={window} {key}", actual, ref, atol=7e-5, rtol=4e-3)


def vocabulary(runner, mode, seq, vocab, adapter):
    net, spec = model(vocab)
    batch = 2
    g = build_training_graph(spec, batch, seq, weight_mode=mode,
                             lora_targets=["q_proj", "lm_head"] if adapter else None,
                             lora_rank=3 if adapter else None, vocab_graph_rows=32)
    tiles = [o for o in g["operators"] if "capacity" in o]
    ids = torch.randint(0, vocab, (batch, seq))
    labels = ids.clone()
    labels[:, 2::7] = -100
    with torch.no_grad():
        x = net.model(input_ids=ids).last_hidden_state.half().float().requires_grad_()
    weight = net.lm_head.weight.detach().half().float().requires_grad_()
    logits = (x @ weight.T).half().float()
    params = (x, weight)
    if adapter:
        z = (torch.randn(batch, seq, 3) / 4).half().float().requires_grad_()
        lora_b = (torch.randn(vocab, 3) / 4).half().float().requires_grad_()
        logits = (logits + z @ lora_b.T).half().float()
        params = (x, z, lora_b)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), labels[:, 1:].reshape(-1))
    expected = torch.autograd.grad(loss, params)
    inp = {next(o for o in tiles if o["op"] == "vocab_matmul")["inputs"][0]: x,
           next(o for o in tiles if o["op"] == "shifted_cross_entropy_inplace")["inputs"][0]: labels}
    if adapter:
        lora = next(o for o in tiles if o["op"] == "vocab_adapter_zb_scale_add")
        inp.update(zip(lora["inputs"][:2], (z, lora_b)))
    for op in tiles:
        if op["op"] not in {"vocab_matmul", "vocab_dx_panel_accumulate"}:
            continue
        key = op["inputs"][1]
        if key in inp:
            continue
        desc = g["tensors"][key]
        panel = weight[op["col"]:op["col"] + op["width"]]
        if op["op"] == "vocab_matmul":
            panel = panel.T
        if mode == "packed_split":
            panel = packed(panel, desc["shape"])
        inp[key] = panel
    first_ce = next(i for i, op in enumerate(tiles) if op["op"] == "shifted_cross_entropy_inplace")
    first_ops = tiles[:first_ce]
    pre_ce_inputs = {key for op in first_ops for key in op["inputs"]}
    capacity = tiles[0]["capacity"]
    g["tensors"]["fixture/logits"] = dict(dtype="float16", shape=[capacity, vocab], alias=tiles[0]["outputs"][0])
    published, = execute(runner, g, first_ops, {k: v for k, v in inp.items() if k in pre_ce_inputs},
                         ["fixture/logits"])
    rows = min(512, seq)
    assert_close(f"vocab {mode} {seq}x{vocab} logits", published[:rows], logits[0, :rows],
                 atol=7e-5, rtol=4e-3)
    tail = [next(o for o in tiles if o["op"] == "shifted_cross_entropy_inplace")["outputs"][1],
            next(o for o in tiles if o["op"] == "publish_vocab_dx")["outputs"][0],
            *next(o for o in tiles if o["op"] == (
                "vocab_adapter_dz_db_accumulate" if adapter else "vocab_dw_panel_accumulate"))["outputs"]]
    output = execute(runner, g, tiles, inp, tail)
    names = ("loss", "dX", "dZ", "dB") if adapter else ("loss", "dX", "dW")
    for key, actual, ref in zip(names, output, (loss, *expected), strict=True):
        assert_close(f"vocab {mode} {seq}x{vocab} {key}", actual, ref, atol=7e-5, rtol=4e-3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runner", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(3907)
    attention(args.runner.resolve(), "restore")
    attention(args.runner.resolve(), "saved_p", window=127)
    vocabulary(args.runner.resolve(), "native_shared", 517, 41, adapter=False)
    vocabulary(args.runner.resolve(), "packed_split", 19, 8197, adapter=True)
