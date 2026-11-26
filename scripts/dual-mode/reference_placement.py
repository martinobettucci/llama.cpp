"""Place text reference models on CUDA while retaining Gemma's per-layer table on the host."""
import torch


def place_on_cuda_with_host_ple(model):
    matches = [(name, module) for name, module in model.named_modules()
               if name.endswith(".embed_tokens_per_layer") and isinstance(module, torch.nn.Embedding)]
    if len(matches) != 1:
        raise ValueError(f"expected one Gemma per-layer embedding table, found {len(matches)}")
    name, table = matches[0]
    parent = model.get_submodule(name.rsplit(".", 1)[0])
    if table.weight.device.type != "cpu":
        raise ValueError("load the reference model on CPU before placing it")
    parent.embed_tokens_per_layer = None
    try:
        model.to("cuda")
    finally:
        parent.embed_tokens_per_layer = table
    table.register_forward_pre_hook(lambda module, inputs: (inputs[0].cpu(),))
    table.register_forward_hook(lambda module, inputs, rows: rows.to("cuda"))
