# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0005: replay two of four trial rows from an immutable, single-sequence prefix."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from executor import Executor
from generate import device_info, encode
from hf_import import REVISION, load
from reference import PROMPTS, load_reference
from verify import check, check_cache
from verify_decode import same, same_cache


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = device_info() if args.device == "cuda" else "cpu"
    runner = Executor(*load(args.model, args.device))
    tok, hf = load_reference(args.model, args.device)
    ids = encode(tok, PROMPTS[1], args.device)
    base, trial = ids[:, :8], ids[:, 8:12]
    accepted = trial[:, :2]
    # The next input deliberately differs from the rejected third trial row.
    next_id = ids[:, 12:13]
    check(next_id.item() != trial[0, 2].item(), "expected a distinct correction")
    _, view = runner.extend(base)
    saved = replace(view, tensors=tuple(t.clone() for t in view.tensors))
    direct, original = runner.extend(accepted, saved)
    _, final = runner.extend(trial, view)
    replay, state = runner.extend(accepted, view)
    check_cache(runner.c, final, 12)
    check_cache(runner.c, state, 10)
    same_cache(saved, view, "trial modified the committed prefix")
    same_cache(original, state, "accepted prefix replay")
    same(replay, direct, "replayed logits")

    # Independent HF reference takes exactly the same cuts. No trial tail reaches HF.
    past = None
    for part in (base, accepted):
        ref = hf(input_ids=part, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = ref.past_key_values
    same(replay, ref.logits, "HF accepted prefix")
    changed = {"conv": 0, "recurrent": 0, "k": 0, "v": 0}
    cropped = []
    for i, kind in enumerate(runner.c.layer_types):
        layer = past.layers[i]
        full = kind == "full_attention"
        pair = (layer.keys, layer.values) if full else (layer.conv_states[0], layer.recurrent_states[0])
        for j, role in enumerate(("k", "v") if full else ("conv", "recurrent")):
            slot = i * 2 + j
            same(state.tensors[slot], pair[j], f"HF state {i}/{role}")
            t = final.tensors[slot]
            cropped.append(t[:, :, :10] if full else t)
            changed[role] += int(not torch.equal(cropped[-1], state.tensors[slot]))

    # This deliberately inconsistent cache is confined to a negative test.
    wrong = replace(final, length=10, tensors=tuple(cropped))
    check_cache(runner.c, wrong, 10)  # Shape checks alone cannot reject it.
    correct_logits, _ = runner.extend(next_id, state)
    bad_logits, _ = runner.extend(next_id, wrong)
    expected = hf(input_ids=next_id, past_key_values=past, use_cache=True, logits_to_keep=1)
    same(correct_logits, expected.logits, "HF after replay")
    error = (correct_logits.float() - bad_logits.float()).abs().max().item()
    check(changed["conv"] and changed["recurrent"] and error > 0, "KV-only counterexample not observed")
    print(
        json.dumps(
            {
                "revision": REVISION,
                "device": device,
                "input_ids": ids[0, :13].tolist(),
                "base": view.length,
                "trial_end": final.length,
                "keep_until": state.length,
                "exact_slots": len(state.tensors),
                "kv_only_changed_slots": changed,
                "kv_only_next_logit_max_abs": error,
                "replay_hf_next_logit_max_abs": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
