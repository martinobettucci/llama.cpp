"""Evaluate the brief's numerical targets from one qualify-cuda.sh run."""
import argparse
import json
from pathlib import Path

# The default backbone of the distribution: it must work in both modes; its agreement with D1A is reported, not gated.
DEFAULT = "Q4_WSP"


def read(path):
    return json.loads(path.read_text())


def summarize(directory, default=DEFAULT):
    stress = [json.loads(s) for s in (directory / "stress.jsonl").read_text().splitlines()]
    buffers = next(r["backend_memory"] for r in stress if r.get("phase") == "after_load")
    base_bytes = sum(row["model_bytes"] for row in buffers)
    weights = next(r["decision_weights"] for r in stress if "decision_weights" in r)
    extra = weights["adapter_buffer_bytes"] + weights["head_arena_bytes"]
    allocations = next(r["stable_tensor_allocations"] for r in stress if "stable_tensor_allocations" in r)
    generation = read(directory / "chat/metrics.json")
    throughput = generation["median_decode_change_percent"]
    runs = read(directory / "chat/runs.json")
    mixed = next(r for r in stress if "completed_mixed_requests" in r)
    precisions = {}
    quants = ["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
    if default != "Q8_0" or (directory / "Q4_WSP").exists():
        quants.append("Q4_WSP")
    if default == "Q4_M1" or (directory / "Q4_M1").exists():
        quants.append("Q4_M1")
    for quant in quants:
        suites = read(directory / quant / "metrics.json")
        precisions[quant] = {
            name: dict(cases=s["n"], outside_boundary_cases=s["outside_boundary_n"],
                       agreement=s["outside_boundary_agreement"], accuracy_delta=s["accuracy_delta"],
                       passes=s["outside_boundary_n"] > 0 and s["outside_boundary_agreement"] >= 0.99
                       and s["accuracy_delta"] >= -0.01 and s["output_tokens"] == 0)
            for name, s in suites.items()
        }
    memory = {}
    for scenario in "ABCDEF":
        measurement = read(directory / "memory" / f"{scenario}.json")
        memory[scenario] = dict(peak_pss=measurement["peak_sample_by_total_pss_bytes"]["Pss"],
                                peak_vram=measurement["nvidia_process_memory"]["peak_sample_bytes"])
    # Equal backbone representation and placement, with the decision weights counted once in both designs.
    saving = base_bytes / (2 * base_bytes + extra)
    http = read(directory / "http/results.json")
    tested = {name: row["cases"] for name, row in precisions["Q8_0"].items()}
    checks = dict(q8_reference=tested == {"jevbench-original": 72, "kev-v7-test": 24, "strands-v18-generated": 12}
                  and all(row["passes"] for row in precisions["Q8_0"].values()),
                  q8_gpu_weights=any(r["backend"] == "CUDA0" and r["model_bytes"] > 0 for r in buffers),
                  stable_weight_addresses=allocations > 0, decision_overhead=0 < extra / base_bytes < 0.10,
                  equal_backbone_weight_saving=saving >= 0.40, chat_throughput=throughput > -5,
                  http_decision_tokens=http["decision_generated_tokens"] == 0,
                  streaming_overlap=http["stream_overlap"]["decision_output_tokens"] == 0,
                  mixed_requests=mixed["completed_mixed_requests"] == 16 and mixed["cancelled_streams"] == 1,
                  reference_logits=len(runs) == 4 and len({r["fingerprint"] for r in runs}) == 1,
                  warm_trials=generation["hybrid"]["n"] == generation["upstream"]["n"] == 24,
                  encoding_parity=read(directory / "encoding.json")["matching_causal_rows"] == 124)
    report = dict(q8_acceptance=checks, precision_by_suite=precisions, q8_backbone_buffer_bytes=base_bytes,
                  q8_decision_buffer_bytes=extra, q8_stable_tensor_allocations=allocations,
                  q8_modeled_equal_backbone_weight_saving_fraction=saving, bf16_sampled_memory_bytes=memory,
                  q8_median_decode_change_percent=throughput)
    if default == "Q8_0":
        return report
    default_stress = [json.loads(s) for s in (directory / f"{default}-stress.jsonl").read_text().splitlines()]
    default_buffers = next(r["backend_memory"] for r in default_stress if r.get("phase") == "after_load")
    default_mixed = next(r for r in default_stress if "completed_mixed_requests" in r)
    default_http = read(directory / f"{default}-http/results.json")
    default_suites = read(directory / default / "metrics.json")
    default_checks = dict(
        cases={name: s["n"] for name, s in default_suites.items()} == {"jevbench-original": 72, "kev-v7-test": 24, "strands-v18-generated": 12}
        and all(s["output_tokens"] == 0 for s in default_suites.values()),
        gpu_weights=any(r["backend"] == "CUDA0" and r["model_bytes"] > 0 for r in default_buffers),
        stable_weight_addresses=next(r["stable_tensor_allocations"] for r in default_stress if "stable_tensor_allocations" in r) > 0,
        mixed_requests=default_mixed["completed_mixed_requests"] == 16 and default_mixed["cancelled_streams"] == 1,
        http_decision_tokens=default_http["decision_generated_tokens"] == 0,
        streaming_overlap=default_http["stream_overlap"]["decision_output_tokens"] == 0)
    report.update(default_backbone=default, default_acceptance=default_checks,
                  default_backbone_buffer_bytes=sum(row["model_bytes"] for row in default_buffers))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--default-backbone", choices=["Q8_0", "Q4_M1", "Q4_WSP"], default=DEFAULT)
    args = parser.parse_args()
    report = summarize(args.directory, args.default_backbone)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if all(report["q8_acceptance"].values()) and all(report.get("default_acceptance", {}).values()) else 1)
