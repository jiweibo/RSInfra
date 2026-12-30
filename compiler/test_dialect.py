"""Run via CTest. Failure cases must fail for the expected semantic reason."""

import subprocess
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "examples/mlir"
PIPELINE = "builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)"


def run(module, diagnostic=None):
    result = subprocess.run(
        [sys.argv[1], "--pass-pipeline=" + PIPELINE],
        text=True,
        input=module,
        capture_output=True,
        check=False,
    )
    if diagnostic is None:
        result.check_returncode()
        return result.stdout
    if result.returncode <= 0 or diagnostic not in result.stderr:
        raise AssertionError(f"expected {diagnostic!r}, got {result.stderr}")
    print("REJECT", diagnostic)


if __name__ == "__main__":
    decode = """module { func.func @expanded() attributes {
      rsi.contract = "qwen35.linear_attention@1", rsi.rows = 1 : i64} { return } }"""
    run(decode)
    run(decode.replace("1 : i64", "2 : i64"), "one-row decode expansion")
    run(decode.replace("1 : i64", "1 : i32"), "one-row decode expansion")
    media = (FIXTURES / "media-step.mlir").read_text()
    run(run(media))
    for old, new, why in [
        ("feature_bytes", "kv_pages", "unexpected media budget unit"),
        ("%patches, %bytes", "%bytes, %patches", "misrouted media budget"),
        ("@prepare(%work, %lease)", "@prepare(%work, %work)", "broken media lease at prepare"),
        ("@dispatch(%prepared,", "@dispatch(%work,", "broken media lease at dispatch"),
        ("@retire(%done,", "@retire(%prepared,", "broken media lease at retire"),
        ("host.retire", "host.prepare", "invalid media import"),
        ("return %result", "return %done", "expected retired media receipt"),
    ]:
        run(media.replace(old, new), why)
    recovery = (FIXTURES / "state-recovery.mlir").read_text()
    run(run(recovery))
    for old, new, reason in [
        ("state.recover@1", "state.recover@2", "invalid recovery ABI"),
        ("%same, %ready", "%same, %same", "incomplete recovery guard"),
        ("%range, %readout", "%range, %ready", "incomplete recovery guard"),
        ("ule, %target, %last", "ule, %target, %first", "incomplete recovery guard"),
        ("%more, %can_replay", "%more, %readout", "incomplete recovery guard"),
        ("%covered, %yes", "%range, %yes", "incomplete recovery guard"),
        ("%ok, %target, %base", "%ok, %last, %base", "wrong recovery endpoint"),
        ("return %exact, %replay", "return %replay, %exact", "missing recovery decision"),
    ]:
        run(recovery.replace(old, new, 1), reason)
    resources = (FIXTURES / "resources.mlir").read_text()
    run(run(resources))
    for old, new, reason in [
        ('"resource.access@1"', '"resource.access@2"', "invalid resource access ABI"),
        ('access = "read"', 'access = "write"', "invalid resource declaration for weight"),
        ('generation = "version"', 'generation = "model"', "invalid resource declaration for adapter"),
        ('unit = "row"', 'unit = "byte"', "invalid resource declaration for feature"),
        ('owner = "store"', 'owner = "plan"', "invalid resource declaration for state"),
        ('borrow = "exclusive"', 'borrow = "shared"', "invalid resource declaration for private"),
        ('generation = "submission"', 'generation = "epoch"', "invalid resource declaration for workspace"),
        ("return %ok", "return %yes", "incomplete resource guard"),
        ("%issued, %current", "%issued, %issued", "incomplete resource guard"),
        ("%last, %extent", "%first, %extent", "incomplete resource guard"),
        ("%read, %exclusive", "%read, %writable", "incomplete resource guard"),
        ('rsi.effect = "read"', 'rsi.effect = "write"', "invalid resource borrow effects"),
        ('rsi.effect = "write.fresh"', 'rsi.effect = "write"', "invalid resource borrow effects"),
        ("@extract(%out, %source,", "@extract(%source, %out,", "illegal storage effect"),
        ("@extract(%out, %source,", "@extract(%source, %source,", "illegal storage effect"),
        ("@window(%base, %at,", "@window(%out, %at,", "illegal storage effect"),
    ]:
        if old not in resources:
            raise AssertionError(old)
        run(resources.replace(old, new, 1), reason)
    storage = (FIXTURES / "storage.mlir").read_text()
    run(run(storage))
    copy = next(line for line in storage.splitlines() if "memref.copy %src, %row" in line)
    extra = """
    func.call @scatter(%table, %position, %width, %pool, %row) :
        (memref<?xindex>, index, index, memref<?xbf16>, memref<?xbf16>) -> ()"""
    run(storage.replace(copy, copy + extra), "illegal storage effect")
    run(storage.replace(copy, ""), "missing storage effect")
    run(storage.replace("memref.copy %row, %dst", "memref.copy %pool, %dst"), "illegal storage effect")
    run(storage.replace(copy, extra.replace("@scatter", "@gather")), "recursive storage effect")
    plan = (FIXTURES / "plan.mlir").read_text()
    run(run(plan))
    run(plan.replace("offset = 8192", "offset = 0"), "overlapping live workspace regions")
    run(plan.replace("end = 3", "end = 2"), "premature workspace release")
    run(plan.replace("8192 : i64", "8192 : i32", 1), "invalid workspace interval")
    run(plan.replace("@event(%e)", "@event(%d)"), "broken event dependency")
    run(plan.replace("wait.stream", "read.view"), "broken event dependency at complete")
    run(plan.replace("return %f", "return %start"), "broken event dependency")
    dist = (FIXTURES / "distributed.mlir").read_text()
    run(run(dist))
    for before, after, why in [
        ("plan.distributed@1", "plan.distributed@2", "expected distributed plan contract"),
        ("0, 256, 512", "0, 256, 511", "invalid distributed binding or partition"),
        ("@post(%sum)", "@post(%work)", "broken distributed dependency"),
        ("@post(%bridge)", "@post(%work)", "broken distributed dependency"),
        ("0, 3, 6", "0, 0, 6", "invalid distributed binding or partition"),
        ("rsi.placement = array<i64: 1>", "rsi.placement = array<i64: 0>", "participant mismatch at last"),
        ("0, 2, 3", "0, 3, 3", "invalid distributed binding or partition"),
        ("all_to_allv.return", "all_to_allv.dispatch", "broken distributed dependency"),
        ("rsi.order = 2", "rsi.order = 1", "distributed order mismatch"),
        ("0, 2, 6", "0, 2, 7", "invalid distributed binding or partition"),
        ("tensor<?x2x4xf32>", "tensor<?x4xf32>", "distributed packet mismatch"),
        ("@wait(%q)", "@wait(%kv)", "broken distributed dependency"),
        ("rsi.group = array<i64: 0, 1>", "rsi.group = array<i64: 0, 0>", "invalid distributed group"),
        ("rsi.peers = array<i64: 0, 1>", "rsi.peers = array<i64: 1, 0>", "participant mismatch"),
        ("host.wait", "host.post", "invalid distributed import"),
    ]:
        run(dist.replace(before, after, 1), why)
    graph = (FIXTURES / "cuda-plan.mlir").read_text()
    run(run(graph))
    run(graph.replace("@capture(%warm)", "@capture(%buffers)"), "broken graph dependency")
    run(graph.replace("context.11", "context.12"), "broken graph dependency")
    run(graph.replace("@wait(%done)", "@wait(%s6)"), "broken graph dependency")
    run(graph.replace("rsi.warmup = 3", "rsi.warmup = 0"), "invalid graph layout")
    run(graph.replace("cuda.segment", "cuda.context"), "invalid graph import")
    large = graph.replace("rsi.capacity = 16", 'rsi.model = "qwen35.image_extend@1", rsi.capacity = 128')
    run(run(large))
    run(large.replace("128 : i64", "129 : i64"), "invalid graph layout")
    run(large.replace("image_extend", "packed_extend"), "invalid graph layout")
    run(graph.replace("rsi.capacity = 16", "rsi.capacity = 65"), "invalid graph layout")
    spec = (FIXTURES / "speculate.mlir").read_text()
    run(run(spec))
    run(spec.replace("@score(%target,", "@score(%draft,"), "broken round dependency")
    run(spec.replace("@choose(%tree, %rows)", "@choose(%rows, %tree)"), "broken round dependency")
    run(spec.replace("return %receipt", "return %choice"), "expected round receipt")
    run(spec.replace("rsi.max_depth = 4", "rsi.max_depth = 5"), "invalid speculation entry")
    transfer = (FIXTURES / "transfer.mlir").read_text()
    run(run(transfer))
    run(transfer.replace("state.transfer@1", "state.transfer@2"), "invalid transfer entry")
    run(transfer.replace("@handoff", "@relabel"), "invalid transfer entry")
    run(transfer.replace("@install(%permit)", "@install(%ready)"), "invalid transfer dependency")
    run(transfer.replace('"decode"', '"prefill"', 1), "invalid transfer dependency at prepare")
    run(transfer.replace("rsi.decode_rows = 2", "rsi.decode_rows = 0"), "invalid transfer layout")
    bridge = (FIXTURES / "media-transfer.mlir").read_text()
    run(run(bridge))
    for old, new, why in [
        ("media.resume@1", "media.resume@2", "invalid media resume ABI"),
        ("%advance, %decoded", "%language, %decoded", "wrong media resume coordinates"),
        ("%language, %decoded", "%language, %memory", "wrong media resume coordinates"),
        ("%memory, %zero", "%language, %zero", "wrong memory condition"),
        ("%feature_bytes, %zero", "%zero, %feature_bytes", "wrong retained memory"),
        ("qwen35.image@1", "qwen35.logical@1", "invalid transfer layout"),
        ("prefill_rows = 0", "prefill_rows = 4", "invalid transfer layout"),
        ("contiguous", "kv", "invalid transfer layout"),
        ("pd.prepare", "pd.grant", "invalid transfer import at prepare"),
        ("@install(%permit)", "@install(%ready)", "invalid transfer dependency at grant"),
        ("return %receipt", "return %ack", "invalid transfer dependency at retire"),
    ]:
        run(bridge.replace(old, new), why)
    streams = (FIXTURES / "streams.mlir").read_text()
    run(run(streams))
    run(streams.replace("%writes, %done)", "%writes, %read)"), "broken stream dependency at stage")
    run(streams.replace("%scores, %ready)", "%scores, %pending)"), "broken stream dependency at finish")
    private = (FIXTURES / "private-stage.mlir").read_text()
    run(run(private))
    for old, new, why in [
        ("plan.stage@1", "plan.stage@2", "invalid private stage ABI"),
        ("%a, %segments", "%batch, %segments", "broken private stage dependency"),
        ("%k, %v)", "%v, %k)", "broken private stage dependency"),
        ("write.private", "write.committed", "invalid private stage import"),
        ("host.append", "host.replace", "wrong private update"),
        ("layer1.k", "layer1.v", "wrong state result or bank"),
        ("i64: 3, 4", "i64: 4, 3", "wrong state result or bank"),
        ("i64: 1, 0", "i64: 0, 1", "wrong state result or bank"),
        ("return %b", "return %a", "expected final private stage ticket"),
    ]:
        run(private.replace(old, new, 1), why)
    pair = (FIXTURES / "stage-pair.mlir").read_text()
    packed = pair.replace("@one", "@stage").replace("layer3", "layer0").replace(
        '"state.pair@1"', '"state.packed@1", rsi.layers = 1 : i64'
    )
    run(run(packed))
    run(packed.replace("1 : i64", "2 : i64"), "invalid packed state signature")
    run(packed.replace("layer0", "layer1"), "unexpected packed state group")
    run(packed.replace("xbf16", "xf32"), "unexpected packed state group or dtype")
    if "rsi.stage_pair" not in run(run(pair)):
        raise AssertionError("staged write was lost")
    run(pair.replace('"append"', '"commit"'), "expected append or replace")
    run(pair.replace('"append"', '"replace"'), "expected a GDN window")
    run(pair.replace('lease<"layer3">', 'lease<"layer4">'), "mismatched state groups")
    run(pair.replace('"layer3.k"', '"layer3.v"'), "state slot does not match")
    run(pair.replace("%k, %v,", "%v, %k,"), "wrong state argument order")
    run(pair.replace("%view, %lease)", "%view, %view)"), "expects different type")
    run(pair.replace("state.pair@1", "qwen35.stage@1"), "incomplete state signature")
    run(pair.replace("state.pair@1", "state.pair@2"), "outside a state contract")
    extra = '%extra = builtin.unrealized_conversion_cast %d : !rsi.delta<"layer3"> to i64'
    run(pair.replace("    return", f"    {extra}\n    return"), "one returned delta per group")
    valid = (FIXTURES / "attend-append.mlir").read_text()
    if "rsi.attend_append" not in run(run(valid)):
        raise AssertionError("expected the effectful op to survive round-trip and CSE")
    run((FIXTURES / "packed-extend.mlir").read_text())
    run(valid.replace("%view, %lease)", "%view, %view)"), "expects different type")
    run(valid.replace("return %ctx, %pending", "return %ctx, %lease"), "expects different type")
    run(valid.replace('lease<"g0">', 'lease<"g1">'), "shared non-empty KV group")
    run(valid.replace('"causal"', '"full"'), "only causal attention")
    run(valid.replace("4x128xbf16", "3x128xbf16"), "invalid GQA")
    run(valid.replace("?xi64", "2xi64"), "inconsistent row dimensions")
    run(valid.replace('"self_attn.attend_append"', '""'), "non-empty rsi.site")
    run(valid.replace("nn.attend_append@1", "nn.attend_append@2"), "expected typed")
    run((FIXTURES / "decoder-layer.mlir").read_text(), "expected typed rsi.attend_append")
    for value, kind, reason in [
        ("lease", "lease", "lease must be consumed exactly once"),
        ("pending", "delta", "unique pending delta"),
    ]:
        extra_use = f'%bad = builtin.unrealized_conversion_cast %{value} : !rsi.{kind}<"g0"> to i64'
        run(valid.replace("    return", f"    {extra_use}\n    return"), reason)
    gate = """module {
      func.func private @gate(tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
          attributes {rsi.contract = "nn.silu_mul@1"}
      func.func @main(%x: tensor<?x37888xbf16>) -> tensor<?x18944xbf16> {
        %a = func.call @gate(%x) {rsi.site = "a"} : (tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
        %b = func.call @gate(%x) {rsi.site = "b"} : (tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
        return %b : tensor<?x18944xbf16>
      }
    }"""
    run(gate)
    run(gate.replace('"b"', '"a"'), "unique non-empty rsi.site")
    run(gate.replace("37888", "123"), "incorrect nn.silu_mul@1 signature")
    run(gate.replace('attributes {rsi.contract = "nn.silu_mul@1"}', ""), "contracted callee")
