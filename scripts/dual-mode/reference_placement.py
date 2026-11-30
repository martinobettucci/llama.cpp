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


def stream_frozen_layer(layer):
    """Keep master tensors on the host and materialize a single layer during its CUDA forward."""
    if layer.training:
        raise ValueError("layer streaming requires evaluation mode")
    members = [(values, key, tensor) for module in layer.modules()
               for values in (module._parameters, module._buffers)
               for key, tensor in values.items() if tensor is not None]

    def upload(module, inputs):
        copies = {}
        for values, key, tensor in members:
            if id(tensor) not in copies:
                device_tensor = tensor.detach().to("cuda")
                copies[id(tensor)] = (torch.nn.Parameter(device_tensor, requires_grad=False)
                                      if isinstance(tensor, torch.nn.Parameter) else device_tensor)
            values[key] = copies[id(tensor)]

    def restore(module, inputs, output):
        for values, key, tensor in members:
            values[key] = tensor

    layer.register_forward_pre_hook(upload)
    layer.register_forward_hook(restore, always_call=True)


def place_on_cuda_with_host_ple(model, *, move=None, resident_layers=None):
    matches = [(name, module) for name, module in model.named_modules()
               if name.endswith(".embed_tokens_per_layer") and isinstance(module, torch.nn.Embedding)]
    if len(matches) != 1:
        raise ValueError(f"expected one Gemma per-layer embedding table, found {len(matches)}")
    name, table = matches[0]
    parent = model.get_submodule(name.rsplit(".", 1)[0])
    if table.weight.device.type != "cpu":
        raise ValueError("load the reference model on CPU before placing it")
    layers = None
    if resident_layers is not None:
        layers = parent.layers
        if not 0 <= resident_layers <= len(layers):
            raise ValueError(f"expected 0..{len(layers)} resident layers")
        parent.layers = layers[:resident_layers]
    parent.embed_tokens_per_layer = None
    try:
        (move or model.to)("cuda")
    finally:
        parent.embed_tokens_per_layer = table
        if layers is not None:
            parent.layers = layers
    if layers is not None:
        for layer in layers[resident_layers:]:
            stream_frozen_layer(layer)
    table.register_forward_pre_hook(lambda module, inputs: (inputs[0].cpu(),))
    table.register_forward_hook(lambda module, inputs, rows: rows.to("cuda"))
