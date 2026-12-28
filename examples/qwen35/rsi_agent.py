# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Offline RSI for one Qwen3.5-0.8B CPU contract. No online publication or code evaluation."""

import argparse
import sys
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import fusion
import torch
from executor import Executor
from generate import encode
from hf_import import load
from reference import PROMPTS, load_reference
from rsi_policy import (
    POLICY,
    canonical,
    check_proposal,
    digest,
    environment,
    generate,
    observations,
    propose,
    read,
    verdict,
    write,
)
from verify_fusion import benchmark, check_sequence, continuous

SPLIT = fusion.SPLIT


class Experiment:
    """Swap only a private executor reference after validation. Never patch the source model."""

    def __init__(self, baseline):
        self.baseline = self.active = baseline
        self.events = []

    def rollback(self, reason):
        self.active = self.baseline
        self.events.append({"binding": SPLIT, "reason": reason})

    def decide(self, candidate, timings, canary):
        decision = verdict(timings, candidate.fusion_name)
        if not decision["accept"]:
            self.rollback("latency or win-rate gate not met")
            return decision
        self.active = candidate
        self.events.append({"binding": candidate.fusion_name, "reason": "passed both gates"})
        try:
            canary(self.active)
        except (RuntimeError, ValueError, AssertionError) as exc:
            self.rollback(f"post-bind validation failed: {exc}")
        return decision


def finalize(path, result):
    write(path, {"record": result, "sha256": digest(canonical(result))})


def capture_witness(original, prepared, prompt):
    """Separate from timing. Observe the return of the generated wrapper, not its requested name."""
    model = prepared["model"]
    runner = prepared.get("run")
    logits, cache = original.extend(prompt)
    token = logits[:, -1].argmax(-1, keepdim=True)
    expected = original.extend(token, cache)
    calls = []
    sites = []

    def watch(frame, event, result):
        if (
            event == "return"
            and runner is not None
            and frame.f_code is runner.__code__
            and isinstance(result, tuple)
            and len(result) == 2
        ):
            calls.append(1)

    def observe(site, args, result):
        if site.endswith(".linear_attention"):
            sites.append(site + ".update_readout")

    old = sys.getprofile()
    if hasattr(model, "fusion_calls"):
        model.fusion_calls.clear()
    try:
        sys.setprofile(watch)
        actual = model.extend(token, cache, observe)
    finally:
        sys.setprofile(old)
    fusion.same_step(actual, expected)
    return {
        "site": fusion.SITE,
        "layers": sites,
        "wrapper_returns": len(calls),
        "actual": dict(getattr(model, "fusion_calls", {})),
        "slots": len(actual[1].tensors),
        "token": actual[0].argmax().item(),
    }


def verify_witness(row, folder):
    name = row["id"]
    trial = row["trial"]
    w = row["witness"]
    chosen = trial["selected"]
    expected = [f"decoder.layers[{i}].linear_attention.update_readout" for i in range(24) if i % 4 != 3]
    if (
        trial["requested"] != name
        or trial["site"] != fusion.SITE
        or trial["contract"] != fusion.CONTRACT
        or trial["mode"] != "eager"
        or trial["target"] != "cpu"
        or w["site"] != fusion.SITE
        or w["layers"] != expected
        or w["slots"] != 48
        or w["wrapper_returns"] != (18 if chosen == name else 0)
        or chosen not in (name, SPLIT, "original")
        or w["actual"] != ({} if chosen == "original" else {chosen: 18})
    ):
        raise ValueError("wrong trial site, fallback or actual return")
    if row["status"] == "measured" and (chosen != name or trial["backend"] != "iree-llvm-cpu"):
        raise ValueError("fallback cannot be measured as candidate")
    if row["status"] in ("rejected_numeric", "rejected_structure", "rejected_build") and chosen == name:
        raise ValueError("rejection contradicts executed binding")
    if (
        read(folder / "proposal.json") != row["proposal"]
        or digest((folder / "payload.mlir").read_bytes()) != row["source_sha256"]
    ):
        raise ValueError("proposal artifact mismatch")
    if row.get("vmfb_sha256") != file_hash(folder / "update_readout.vmfb"):
        raise ValueError("VMFB artifact mismatch")
    if chosen == name:
        if (
            not row.get("vmfb_sha256")
            or not row.get("dispatch_sha256")
            or row["dispatch_sha256"]
            != file_hash(folder / "lowering/module_update_readout_dispatch_0.mlir")
        ):
            raise ValueError("missing or wrong dispatch artifact")
        for key in (name, SPLIT):
            if row["bound_sha256"][key] != file_hash(folder / (key + ".mlir")):
                raise ValueError("bound program mismatch")
    if row["status"] == "measured":
        active = row["events"][-1]["binding"]
        if (
            active not in (SPLIT, name)
            or row["active_calls"] != {active: 18}
            or (active == name and not row["decision"]["accept"])
        ):
            raise ValueError("wrong final binding evidence")


def file_hash(path):
    return digest(path.read_bytes()) if path.is_file() else None


def audit(path, context):
    """Validate a record. Its paths, prior selections, and compiled bytes never drive execution."""
    envelope = read(path)
    data = envelope["record"]
    if set(envelope) != {"record", "sha256"} or envelope["sha256"] != digest(canonical(data)):
        raise ValueError("invalid experiment digest")
    if data["format"] not in ("rsinfra.experiment.v1", "rsinfra.experiment.v2") or canonical(
        data["context"]
    ) != canonical(context):
        raise ValueError("model, environment, contract, policy or sources changed")
    attempts = data["attempts"]
    if not 1 <= len(attempts) <= POLICY["max_trials"]:
        raise ValueError("bad trial count")
    for i, row in enumerate(attempts):
        obj = row["proposal"]
        name = check_proposal(obj)
        if name != row["id"]:
            raise ValueError("candidate identity mismatch")
        if data["strategy"] == "feedback":
            expected, _ = propose(data["observations"], attempts[:i])
            if canonical(obj) != canonical(expected):
                raise ValueError("recorded feedback path changed")
        elif data["strategy"] != "single" or len(attempts) != 1:
            raise ValueError("invalid strategy")
        source, schedule = generate(obj)
        if row["source_sha256"] != digest(source.encode()) or row["schedule_sha256"] != digest(
            (schedule or "").encode()
        ):
            raise ValueError("generated MLIR or schedule mismatch")
        if data["format"] == "rsinfra.experiment.v2":
            verify_witness(row, path.parent / f"trial-{i + 1}")
        elif row["status"] == "measured":
            raise ValueError("legacy measurement has no verified execution witness")
        if row["status"] == "measured":
            if row["trial"]["selected"] != name or obj["axis"] == "counterexample":
                raise ValueError("unverified timed binding")
            check_validation(row)
            if canonical(verdict(row["timings"], name)) != canonical(row["decision"]):
                raise ValueError("timings do not justify the recorded decision")
        elif (
            row["status"]
            not in ("rejected_numeric", "rejected_structure", "rejected_validation", "rejected_build")
            or "timings" in row
        ):
            raise ValueError("invalid rejection")
    if data["strategy"] == "feedback" and propose(data["observations"], attempts)[0] is not None:
        raise ValueError("incomplete search")
    last = attempts[-1]
    if (
        data["format"] == "rsinfra.experiment.v2"
        and last["status"] == "measured"
        and last["events"][-1]["binding"] != data["selected"]
    ):
        raise ValueError("final selection mismatch")
    if data["selected"] != SPLIT and not (
        data["selected"] == last["id"] and last["status"] == "measured" and last["decision"]["accept"]
    ):
        raise ValueError("unjustified promotion")
    return data


def check_validation(row):
    cases = row["cases"]
    if (
        len(cases) != 3
        or [len(c["input_ids"]) for c in cases] != [22, 37, 80]
        or [len(c["tokens"]) for c in cases] != [3, 16, 9]
        or any(c["calls_per_variant"] != 18 * (len(c["tokens"]) - 1) for c in cases)
        or row["continuous"] != {"steps": 96, "initial": 22, "final": 118, "replays_per_variant": 0}
        or row["trial"]["exact_samples"] != 18
    ):
        raise ValueError("incomplete HF, state or dispatch evidence")


def run_trial(original, hf, tok, prompts, obj, directory, row):
    name = check_proposal(obj)
    source, schedule = generate(obj)
    directory.mkdir()
    write(directory / "proposal.json", obj)
    (directory / "payload.mlir").write_text(source)
    if schedule:
        (directory / "transform.mlir").write_text(schedule)
    row.update(
        id=name,
        proposal=obj,
        source_sha256=digest(source.encode()),
        schedule_sha256=digest((schedule or "").encode()),
    )
    start = perf_counter_ns()
    prepared = fusion.prepare(
        original,
        prompts[1],
        directory,
        requested=name,
        candidate_id=name,
        builder=partial(fusion.build, cpu_source=source),
    )
    row["preparation_ms"] = (perf_counter_ns() - start) / 1e6
    trial = row["trial"] = prepared["record"]
    row["witness"] = capture_witness(original, prepared, prompts[1])
    row["vmfb_sha256"] = file_hash(directory / "update_readout.vmfb")
    row["dispatch_sha256"] = file_hash(directory / "lowering/module_update_readout_dispatch_0.mlir")
    if trial["selected"] != name:
        reason = trial["reason"]
        if "FP32 mismatch" in reason:
            row["status"] = "rejected_numeric"
        elif len(trial.get("dispatch_definitions", [])) > 1:
            row["status"] = "rejected_structure"
        else:
            row["status"] = "rejected_build"
        row["reason"] = reason
        print(name, row["status"], reason, flush=True)
        return SPLIT
    if obj["axis"] == "counterexample":
        row.update(status="rejected_validation", reason="negative control not reproduced; never eligible")
        return SPLIT
    baseline, candidate = prepared["split"], prepared["model"]
    experiment = Experiment(baseline)
    models = {SPLIT: baseline, name: candidate}
    row["bound_sha256"] = {k: digest(m.bound[1].encode()) for k, m in models.items()}
    print(name, "built", trial["dispatch"], flush=True)
    start = perf_counter_ns()
    try:
        row["cases"] = [check_sequence(models, {}, ids, hf, tok) for ids in prompts]
        row["continuous"] = continuous(models, {}, prompts[0], POLICY["steps"])
        check_validation(row)
    except (RuntimeError, ValueError, AssertionError) as exc:
        row.update(status="rejected_validation", reason=str(exc))
        experiment.rollback(str(exc))
        row["events"] = experiment.events
        return SPLIT
    row["validation_ms"] = (perf_counter_ns() - start) / 1e6
    row["timings"] = benchmark(prepared, False, {}, prompts[1], row["cases"][1]["tokens"])
    logits, prefix = baseline.extend(prompts[0])
    token = logits[:, -1].argmax(-1, keepdim=True)
    ref = baseline.extend(token, prefix)

    def canary(model):
        model.fusion_calls.clear()
        fusion.same_step(model.extend(token, prefix), ref)
        if model.fusion_calls != {model.fusion_name: 18}:
            raise ValueError("binding did not execute")

    row["decision"] = experiment.decide(candidate, row["timings"], canary)
    canary(experiment.active)
    row.update(
        status="measured", events=experiment.events, active_calls=dict(experiment.active.fusion_calls)
    )
    print("decision", row["decision"], "active", row["active_calls"], flush=True)
    return experiment.active.fusion_name


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--history",
        type=Path,
        help="previous fusion directory with confirmed/result.json and rounding.json",
    )
    group.add_argument("--proposal", type=Path, help="single declarative proposal")
    group.add_argument("--replay", type=Path, help="verify and re-run the previous policy from scratch")
    args = parser.parse_args()
    torch.set_num_threads(POLICY["threads"])
    context = environment()
    old = audit(args.replay, context) if args.replay else None
    if args.proposal:
        single = read(args.proposal)
        check_proposal(single)
    elif old and old["strategy"] == "single":
        single = old["attempts"][0]["proposal"]
    else:
        single = None
    if old:
        history = old["observations"]
    elif single:
        history = {}
    elif args.history:
        history = observations(args.history)
    else:
        history = read(Path(__file__).with_name("rsi_observations.json"))
    result = {
        "format": "rsinfra.experiment.v2",
        "context": context,
        "observations": history,
        "strategy": "single" if single else "feedback",
        "attempts": [],
        "selected": SPLIT,
    }
    if old:
        result["replay_of"] = digest(canonical(old))
    args.output.mkdir(parents=True, exist_ok=False)
    original = Executor(*load(args.model, "cpu"))
    tok, hf = load_reference(args.model, "cpu")
    prompts = [encode(tok, text, "cpu") for text in PROMPTS]
    while True:
        attempts = result["attempts"]
        if single:
            obj, why = (
                (None, "single proposal evaluated") if attempts else (single, "explicit single proposal")
            )
        else:
            obj, why = propose(history, attempts)
        if obj is None:
            result["stop"] = why
            break
        trial = {"rationale": why}
        print("propose", check_proposal(obj), why, flush=True)
        directory = args.output / f"trial-{len(attempts) + 1}"
        result["selected"] = run_trial(original, hf, tok, prompts, obj, directory, trial)
        attempts.append(trial)
        write(directory / "result.json", trial)
    if old:

        def signature(data):
            return [
                (
                    a["id"],
                    a["status"],
                    a["source_sha256"],
                    a["schedule_sha256"],
                    a.get("dispatch_sha256"),
                    a.get("bound_sha256"),
                    a.get("witness"),
                    a.get("cases"),
                    a.get("continuous"),
                )
                for a in data["attempts"]
            ]

        result["reproduced"] = signature(old) == signature(result)
        if not result["reproduced"]:
            result["selected"] = SPLIT
    path = args.output / "experiment.json"
    finalize(path, result)
    audit(path, context)
    print("selected", result["selected"], result["stop"], path, flush=True)
    if old and not result["reproduced"]:
        raise ValueError("replay did not reproduce generated IR, bindings and correctness")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        sys.exit(f"RSI failed: {exc}")
