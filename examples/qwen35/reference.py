"""The independent Transformers oracle. The RSInfra executor never imports this file."""

import sys
from pathlib import Path

import torch
from generate import device_info, encode, stop_tokens
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

PROMPTS = (
    "请只用一句话回答：中国的首都是哪里？",
    "Answer in one short sentence. A box contains two red balls and three blue balls. How many balls are there in total?",
    (
        "Read the following short paragraph carefully and answer the question in one complete English sentence. "
        "On Monday, Ada took a red backpack and a green umbrella to the library. On Tuesday she stayed home. "
        "On Wednesday she rode a blue bicycle to the park and had a picnic under a tall tree. "
        "Question: What color was Ada's bicycle on Wednesday?"
    ),
)


def load_reference(path, device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
        trust_remote_code=False,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"incomplete HF reference {info}")
    model = model.eval().to(device)
    linear = model.model.language_model.layers[0].linear_attn
    print(
        "HF reference",
        type(model).__name__,
        linear.A_log.dtype,
        linear.norm.weight.dtype,
        linear.chunk_gated_delta_rule.__name__,
        linear.recurrent_gated_delta_rule.__name__,
    )
    return tokenizer, model


if __name__ == "__main__":
    print(device_info())
    tok, hf = load_reference(Path(sys.argv[1]))
    with torch.inference_mode():
        for prompt in PROMPTS:
            ids = encode(tok, prompt)
            generated = hf.generate(
                ids,
                do_sample=False,
                max_new_tokens=16,
                use_cache=True,
                eos_token_id=sorted(stop_tokens(tok, hf.config.text_config)),
            )
            output = generated[0, ids.shape[-1] :]
            print(prompt, ids.shape, output.tolist(), tok.decode(output))
