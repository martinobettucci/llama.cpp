"""Record the reference decoder residuals and readout rows for one causal decision."""
import json

import torch


def save_trace(output, model, enc, case_id):
    if len(enc["decide_idx"]) != 1:
        raise ValueError("one causal row is required for layer comparison")
    pos = [*enc["opt_idx"][0], enc["decide_idx"][0]]
    output.mkdir(parents=True, exist_ok=True)
    counts = {}

    def capture(name):
        def hook(module, inputs, result):
            if not torch.is_tensor(result) or result.shape[:2] != (1, len(enc["ids"])):
                raise ValueError("unexpected residual shape in " + name)
            counts[name] = counts.get(name, 0) + 1
            result[0, pos].detach().float().cpu().numpy().astype("<f4").tofile(output / (name+".f32"))
        return hook

    layers = model.lm.get_base_model().layers
    handles = [m.register_forward_hook(capture(f"l_out-{i}")) for i, m in enumerate(layers)]
    try:
        rows = model.hidden(enc)[pos].float()
    finally:
        for handle in handles:
            handle.remove()
    if len(counts) != len(layers) or any(n != 1 for n in counts.values()):
        raise ValueError("incomplete original residual trace")
    rows.cpu().numpy().astype("<f4").tofile(output / "result_norm.f32")
    scores = model.head(rows[-1], rows[:-1], temperature=1)
    meta = dict(case_id=case_id, ids=enc["ids"], positions=pos, layers=len(layers),
                width=rows.shape[-1], temperature=model.head.temperature, scores=scores.cpu().tolist())
    (output / "trace.json").write_text(json.dumps(meta) + "\n")
