"""Run the released ClassOne v1.1 heads and Stage 2 evaluator on a local snapshot."""
import torch
from transformers import AutoTokenizer

from classone.modeling.modeling_classone import ClassOneModel
from classone.schemas import DecisionRequest, DecisionUsage
from classone.stage2_readout import ChatDecisionPromptBuilder, evaluate_stage2_request
from reference_placement import place_on_cuda_with_host_ple


def load_classone(checkpoint, device, cpu_ple):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = ClassOneModel.from_backbone(
        str(checkpoint), tokenizer=tokenizer, torch_dtype=torch.bfloat16,
        device="cpu" if cpu_ple else device, local_files_only=True, trust_remote_code=False,
    )
    heads = torch.load(checkpoint / "classone_heads.pt", weights_only=True, map_location="cpu")
    for name in ("noul_head", "choice_head", "score_head"):
        getattr(model, name).load_state_dict(heads[name])
    if cpu_ple:
        place_on_cuda_with_host_ple(model)
    model.eval()
    config = model.backbone.config.classone_config
    if config["eval_mode"] != "stage2":
        raise ValueError("expected the released Stage 2 snapshot")
    builder = ChatDecisionPromptBuilder(tokenizer, codebook_path=checkpoint / config["codebook_file"])

    def evaluate(request):
        typed = DecisionRequest.model_validate(request)
        answers, tokens = evaluate_stage2_request(
            model, builder, state=typed.state, questions=typed.questions,
            m2_k_threshold=config["m2_k_threshold"], m2_top_k=config["m2_top_k"],
        )
        return dict(answers={key: answer.model_dump() for key, answer in answers.items()},
                    usage=DecisionUsage(input_tokens=tokens).model_dump())

    return model, evaluate
