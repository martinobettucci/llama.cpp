"""BF16 Jevling inference using the published segmented prompt and letter readout."""
import json
from string import ascii_uppercase, ascii_lowercase

import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

from reference_placement import place_on_cuda_with_host_ple


def as_text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def options(question):
    criteria = question.get("criteria")
    if question["type"] == "noul":
        return [(word, word, (criteria or {}).get(key, "")) for word, key in (("no", "false"), ("yes", "true"))]
    if question["type"] == "score":
        return [(str(i), as_text(level), "") for i, level in enumerate(criteria)]
    if question["type"] == "choice":
        return [(key, key, description) for key, description in criteria.items()]
    raise ValueError(f"unsupported Jevling question type: {question['type']}")


def load_jevling(checkpoint, device, cpu_ple):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.bfloat16,
                                                            local_files_only=True).eval()
    if cpu_ple:
        place_on_cuda_with_host_ple(model)
    else:
        model.to(device)
    alphabet = ascii_uppercase + ascii_lowercase
    letter_ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in alphabet]
    if any(len(ids) != 1 for ids in letter_ids) or len({ids[0] for ids in letter_ids}) != len(alphabet):
        raise ValueError("expected distinct single-token answer letters")
    letters = torch.tensor([ids[0] for ids in letter_ids], device=device)

    def evaluate(request):
        state = as_text(request["state"])
        ids = [tokenizer.bos_token_id] + tokenizer.encode(f"<state>\n{state}\n</state>\n", add_special_tokens=False)
        questions = request["questions"]
        slots, option_keys = [], []
        for i, question in enumerate(questions.values(), start=1):
            kind = question["type"]
            choices = options(question)
            if not 2 <= len(choices) <= len(alphabet):
                raise ValueError("Jevling needs between two and 52 options")
            number = f" {i}" if len(questions) > 1 else ""
            tag = "yes/no" if kind == "noul" else kind
            text = f"\nQuestion{number} ({tag}): {as_text(question['instructions']).strip()}"
            if kind != "noul":
                text += "\nLevels:" if kind == "score" else "\nOptions:"
            for letter, (_, label, description) in zip(alphabet, choices):
                text += f"\n({letter}) {label}"
                if description:
                    text += f" — {as_text(description)}"
            text += f"\nAnswer{number}: ("
            ids.extend(tokenizer.encode(text, add_special_tokens=False))
            slots.append(len(ids) - 1)
            option_keys.append([key for key, _, _ in choices])
        inputs = torch.tensor([ids], device=device)
        positions = torch.tensor(slots, device=device)
        logits = model(input_ids=inputs, logits_to_keep=positions, use_cache=False).logits[0]
        answers = {}
        for (name, question), row, keys in zip(questions.items(), logits, option_keys, strict=True):
            # The published BF16 final norm already incorporates temperature 1.10.
            p = row.index_select(0, letters[:len(keys)]).float().softmax(dim=0).tolist()
            if question["type"] == "noul":
                answers[name] = dict(type="noul", noul=p[1])
            else:
                answers[name] = dict(type=question["type"], probabilities=dict(zip(keys, p, strict=True)))
        return dict(answers=answers, usage=dict(output_tokens=0))

    return model.model.language_model, evaluate
