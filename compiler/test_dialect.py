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
