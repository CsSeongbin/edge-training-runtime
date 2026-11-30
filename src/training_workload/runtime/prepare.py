import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def model_parameters(config):
    hidden = config["hidden_size"]
    width = config["head_dim"]
    heads = config["num_attention_heads"]
    kv = config["num_key_value_heads"]
    inner = config["intermediate_size"]
    vocab = config["vocab_size"]
    specs = {"model.embed_tokens.weight": (vocab, hidden)}
    targets = set()
    for i in range(config["num_hidden_layers"]):
        layer = f"model.layers.{i}"
        specs[layer+".input_layernorm.weight"] = (hidden,)
        specs[layer+".post_attention_layernorm.weight"] = (hidden,)
        for name, shape in (
            ("self_attn.q_proj", (heads*width, hidden)),
            ("self_attn.k_proj", (kv*width, hidden)),
            ("self_attn.v_proj", (kv*width, hidden)),
            ("self_attn.o_proj", (hidden, heads*width)),
            ("mlp.gate_proj", (inner, hidden)),
            ("mlp.up_proj", (inner, hidden)),
            ("mlp.down_proj", (hidden, inner)),
        ):
            path = layer+"."+name
            specs[path+".weight"] = shape
            targets.add(path)
    specs["model.norm.weight"] = (hidden,)
    if not config["tie_word_embeddings"]:
        specs["lm_head.weight"] = (vocab, hidden)
    targets.add("lm_head")
    return specs, targets


def prepare_batches(model, data, output, sequence_length, vocab, pad):
    tokenizer = None
    count = 0
    with data.open(encoding="utf-8-sig") as src, output.open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if not line.strip():
                continue
            item = json.loads(line)
            if "input_ids" in item:
                ids = item["input_ids"]
            else:
                if not isinstance(item.get("text"), str):
                    raise ValueError("dataset rows need text or input_ids")
                if tokenizer is None:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
                ids = tokenizer(item["text"], truncation=True, max_length=sequence_length)["input_ids"]
            labels = item.get("labels", ids)
            if (len(ids) != len(labels) or
                    any(type(t) is not int or not 0 <= t < vocab for t in ids) or
                    any(type(t) is not int or not (t == -100 or 0 <= t < vocab) for t in labels)):
                raise ValueError("invalid input_ids or labels")
            ids, labels = ids[:sequence_length], labels[:sequence_length]
            if all(t == -100 for t in labels[1:]):
                raise ValueError("each sample needs at least one next-token target")
            tail = sequence_length-len(ids)
            dst.write(json.dumps({"input_ids":ids+[pad]*tail, "labels":labels+[-100]*tail})+"\n")
            count += 1
    if not count:
        raise ValueError("empty training dataset")


def prepare(model, dataset, out, *, mode, sequence_length, targets=(), rank=8,
            alpha=None, dropout=0.0, seed=0, shuffle=False, lr=1e-4,
            weight_decay=0.01):
    import torch
    from safetensors import safe_open
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    model, dataset, out = map(Path, (model, dataset, out))
    raw = json.loads((model/"config.json").read_bytes())
    if (raw.get("model_type") != "llama" or raw.get("attention_bias") or raw.get("mlp_bias")
            or raw.get("attention_dropout", 0) or raw.get("hidden_act", "silu") != "silu"
            or raw.get("quantization_config")):
        raise ValueError("training requires a dense, unquantized Llama with SwiGLU and bias-free projections")
    hf = LlamaConfig(**raw)
    if not 2 <= sequence_length <= hf.max_position_embeddings:
        raise ValueError("invalid sequence length")
    if getattr(hf,"rope_scaling",None) and hf.rope_scaling.get("rope_type","default") not in ("default","llama3"):
        raise ValueError("only default and llama3 RoPE are supported")
    config = {key:getattr(hf,key) for key in (
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "vocab_size", "tie_word_embeddings", "rms_norm_eps", "max_position_embeddings")}
    config["head_dim"] = getattr(hf,"head_dim",None) or hf.hidden_size//hf.num_attention_heads
    rotary = LlamaRotaryEmbedding(config=hf)
    config["rope_frequencies"] = rotary.inv_freq.tolist()
    shapes, projections = model_parameters(config)
    alpha = rank if alpha is None else alpha
    selected = set()
    if mode == "lora":
        if rank <= 0 or not math.isfinite(alpha) or alpha<=0 or not 0<=dropout<1:
            raise ValueError("invalid LoRA configuration")
        for target in targets or ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"):
            matched = {name for name in projections if name==target or name.rsplit(".",1)[-1]==target}
            if not matched:
                raise ValueError(f"unknown LoRA target {target}")
            selected.update(matched)
    elif mode != "full" or targets:
        raise ValueError("use full or lora mode and supply LoRA targets only for lora")
    if not math.isfinite(lr) or lr<=0 or not math.isfinite(weight_decay) or weight_decay<0 or not 0<=seed<2**32:
        raise ValueError("invalid optimizer values or seed")
    index = model/"model.safetensors.index.json"
    shards = json.loads(index.read_bytes())["weight_map"] if index.exists() else {
        key: "model.safetensors" for key in shapes}
    if out.exists():
        raise ValueError("use a new package directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(seed)
    records = []
    with TemporaryDirectory(dir=out.parent) as temporary:
        directory = Path(temporary)/"package"
        directory.mkdir()
        with (directory/"weights.f32").open("wb") as dst:
            def write(name, value, shape, trainable):
                if tuple(value.shape)!=shape:
                    raise ValueError(f"checkpoint shape mismatch for {name}")
                rows, cols = shape if len(shape)==2 else (1,shape[0])
                records.append(dict(name=name,rows=rows,cols=cols,trainable=trainable))
                dst.write(value.float().contiguous().numpy().astype("<f4",copy=False).tobytes())
            for name, shape in shapes.items():
                shard = (model/shards[name]).resolve()
                if not shard.is_relative_to(model.resolve()):
                    raise ValueError("checkpoint shard is outside the model directory")
                with safe_open(shard, framework="pt", device="cpu") as checkpoint:
                    write(name,checkpoint.get_tensor(name),shape,mode=="full")
            for name in sorted(selected):
                base = "model.embed_tokens.weight" if hf.tie_word_embeddings and name=="lm_head" else name+".weight"
                n, k = shapes[base]
                a = torch.empty(rank,k).uniform_(-1/math.sqrt(k),1/math.sqrt(k),generator=rng)
                write(name+".lora_A",a,(rank,k),True)
                write(name+".lora_B",torch.zeros(n,rank),(n,rank),True)
        pad = hf.pad_token_id if hf.pad_token_id is not None else 0
        prepare_batches(model,dataset,directory/"batches.jsonl",sequence_length,hf.vocab_size,pad)
        package = dict(schema="llama-resident-training-v1",id=uuid4().hex,mode=mode,
                       sequence_length=sequence_length,config=config,parameters=records,
                       optimizer=dict(lr=lr,beta1=0.9,beta2=0.999,eps=1e-8,weight_decay=weight_decay),
                       lora=dict(rank=rank,scale=alpha/rank,dropout=dropout,targets=sorted(selected)) if selected else {},
                       seed=seed,shuffle=shuffle)
        (directory/"training.json").write_text(json.dumps(package,indent=2)+"\n",encoding="utf-8")
        directory.rename(out)
    return out/"training.json"


def main():
    cli = argparse.ArgumentParser(description="Prepare a local Llama checkpoint and JSONL dataset.")
    for name in ("model","dataset","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--mode",choices=("lora","full"),required=True)
    cli.add_argument("--seq",type=int,required=True)
    cli.add_argument("--lora-targets",nargs="+",default=())
    cli.add_argument("--lora-rank",type=int,default=8)
    cli.add_argument("--lora-alpha",type=float)
    cli.add_argument("--lora-dropout",type=float,default=0)
    cli.add_argument("--seed",type=int,default=0)
    cli.add_argument("--shuffle",action="store_true")
    cli.add_argument("--lr",type=float,default=1e-4)
    cli.add_argument("--weight-decay",type=float,default=0.01)
    a=cli.parse_args()
    print(prepare(a.model,a.dataset,a.out,mode=a.mode,sequence_length=a.seq,targets=a.lora_targets,
                  rank=a.lora_rank,alpha=a.lora_alpha,dropout=a.lora_dropout,seed=a.seed,
                  shuffle=a.shuffle,lr=a.lr,weight_decay=a.weight_decay))


if __name__ == "__main__":
    main()
