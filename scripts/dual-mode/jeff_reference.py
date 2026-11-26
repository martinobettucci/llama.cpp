"""Run the published Jeff v1.0 Gemma reader on its local two-shard checkpoint."""
from jeff.decoder import GenericDecoderDecisionModel
from jeff.model import answer
from reference_placement import place_on_cuda_with_host_ple


class HostEmbeddingDecoder(GenericDecoderDecisionModel):
    def to(self, device):
        # The original constructor picks the CUDA dtype before it moves the
        # whole module. Preserve that dtype and keep the large PLE table on the host.
        if device != "cuda":
            raise ValueError("host embedding placement requires CUDA")
        place_on_cuda_with_host_ple(self, move=super().to)
        return self


def load_jeff(checkpoint, device, cpu_ple):
    reader = HostEmbeddingDecoder if cpu_ple else GenericDecoderDecisionModel
    model = reader(checkpoint=checkpoint, device=device, cpu_threads=2)

    def evaluate(request):
        questions = request["questions"]
        rows = [dict(state=request["state"], question=q) for q in questions.values()]
        probabilities = model.predict(rows)
        answers = {key: answer(questions[key], p) for key, p in zip(questions, probabilities, strict=True)}
        return dict(answers=answers, usage=dict(output_tokens=0))

    return model, evaluate
