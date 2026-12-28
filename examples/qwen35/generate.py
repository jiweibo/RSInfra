"""Greedy text generation with the RSInfra model, using HF only for tokenization."""

import argparse
import os
from pathlib import Path

import torch
from executor import Executor
from hf_import import load
from transformers import AutoTokenizer


def device_info():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one allocated GPU with CUDA_VISIBLE_DEVICES")
    torch.cuda.set_per_process_memory_fraction(0.08)
    free, total = torch.cuda.mem_get_info()
    if free < 10 * 2**30:
        raise RuntimeError("insufficient shared GPU headroom")
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "uuid": str(props.uuid),
        "free_mib": free >> 20,
        "total_mib": total >> 20,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def encode(tokenizer, prompt, device="cuda"):
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer(template, add_special_tokens=False, return_tensors="pt").input_ids
    if any(i in ids for i in (248053, 248054, 248056, 248057)):
        raise ValueError("only plain text requests are supported")
    return ids.to(device)


def stop_tokens(tokenizer, config):
    return {config.eos_token_id, tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", default="请只用一句话回答：中国的首都是哪里？")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--tune", action="store_true", help="compare MLP plans before generation")
    parser.add_argument("--decode", choices=("eager", "static", "graph"), default="eager")
    parser.add_argument("--buckets", type=int, nargs="+", default=[64, 128])
    parser.add_argument(
        "--decay",
        choices=("auto", "torch", "cuda", "iree", "triton"),
        help="opt in to the one-row GDN decay plan, before Graph capture",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--fusion",
        choices=("split.update_readout@1", "fused.update_readout@1"),
        help="optional GDN update/readout candidate for one-row Decode",
    )
    parser.add_argument("--artifacts", type=Path, help="parent for a fresh build and selection record")
    args = parser.parse_args()
    if args.device == "cpu":
        if args.decode != "eager" or args.decay or args.tune:
            parser.error("CPU supports eager without CUDA decay calibration or MLP tuning")
        torch.set_num_threads(4)
    else:
        print(device_info())
    runner = Executor(*load(args.model, args.device))
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    ids = encode(tok, args.prompt, args.device)
    if args.tune:
        initial, state = runner.calibrate(ids)
        runner.calibrate(initial[:, -1].argmax(-1, keepdim=True), state)
        for p, metrics in runner.metrics.items():
            print("P", p, "layer0", metrics["decoder.layers[0].mlp"]["selected"])
    decoder = None
    if args.decay:
        import json
        import tempfile

        from decay_backends import Candidates

        if args.artifacts:
            args.artifacts.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="decay-", dir=args.artifacts))
        options = Candidates(runner, ids, root, args.decay)
        runner, decoder = options.prepare_generation(args.decay, args.decode, ids, args.buckets)
        print("decay selection", runner.decay, root)
        (root / "selection.json").write_text(
            json.dumps({"selection": runner.decay, "candidates": options.records}, indent=2)
        )
    if args.fusion:
        import json
        import tempfile

        from fusion import prepare

        if args.artifacts:
            args.artifacts.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="fusion-", dir=args.artifacts))
        # A new binding needs a new graph. Keep the selected decay adapter.
        decoder = None
        prepared = prepare(runner, ids, root, args.decode, args.buckets, requested=args.fusion)
        runner, decoder = prepared["model"], prepared["decoder"]
        print("update/readout selection", prepared["record"], root)
        (root / "selection.json").write_text(json.dumps(prepared["record"], indent=2) + "\n")
    if (
        decoder is None
        and args.decode != "eager"
        and not (args.fusion and prepared["record"].get("fallback_mode") == "eager")
    ):
        from decode_graph import DecodeSession

        decoder = DecodeSession(runner, args.decode, args.buckets)
    output = runner.generate(ids, args.max_new_tokens, stop_tokens(tok, runner.c), decoder=decoder)
    if decoder is not None:
        print("decode", args.decode, "prepared", decoder.preparation, "steps", dict(decoder.counts))
    if args.fusion:
        print(
            "update/readout host adapter calls since preflight (excludes graph replay)",
            dict(getattr(runner, "fusion_calls", {})),
        )
    print("input", args.prompt, ids.tolist())
    print("output", output, tok.decode(output, skip_special_tokens=True))
