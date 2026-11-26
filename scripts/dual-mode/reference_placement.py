"""Place text reference models on CUDA while retaining Gemma's per-layer table on the host."""
import torch


def parameter_placement(model, device):
    placement = dict(device=device)
    if device == "cuda":
        size = sum(p.numel() * p.element_size() for p in model.parameters() if p.is_cuda)
        if not size:
            raise ValueError("reference model has no parameters on CUDA")
        placement.update(device_name=torch.cuda.get_device_name(), cuda_parameter_bytes=size)
    return placement


def place_on_cuda_with_host_ple(model, *, move=None):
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
        (move or model.to)("cuda")
    finally:
        parent.embed_tokens_per_layer = table
    table.register_forward_pre_hook(lambda module, inputs: (inputs[0].cpu(),))
    table.register_forward_hook(lambda module, inputs, rows: rows.to("cuda"))
