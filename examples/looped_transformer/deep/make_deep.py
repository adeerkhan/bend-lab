#!/usr/bin/env python3
"""Deep arm: replace only the model's Body with a flat-parameter 8-block stack.

No package import changes: the published `bendtorch@2.1.0.0` is enough, because
the flat wrapper uses its `Layer.load/store/step` and each block's own
closures.

  python3 examples/looped_transformer/deep/make_deep.py
  BEND_MEM=2G scripts/bend-guard.sh bend .scratch/looped_deep.bend \
      -o .scratch/looped_deep
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "examples/looped_transformer/main.bend"
DEFS = Path(__file__).resolve().parent / "flat_defs.bend"
OUT = ROOT / ".scratch" / "looped_deep.bend"


def main() -> None:
    src = SRC.read_text()
    flat = DEFS.read_text()
    marker = "def Body(+passes: Nat) ->"
    assert src.count(marker) == 1
    text = src.replace(marker, flat + marker, 1)

    # protect the two definitions whose names are also call sites before
    # swapping BodyP/BodyS/Body(passes) for the flat layer
    protected: dict[str, str] = {}
    for i, name in enumerate(["def Body(+passes: Nat) ->", "def Model(+passes: Nat) ->",
                              "def BodyP() -> Type:", "def BodyS() -> Type:"]):
        key = f"@@DEF{i}@@"
        assert text.count(name) == 1, name
        protected[key] = name
        text = text.replace(name, key)
    text = text.replace("BodyP()", "FP()").replace("BodyS()", "FS()")
    text = text.replace("Body(passes)", "Flat()")
    for key, name in protected.items():
        text = text.replace(key, name)

    # the original Body and the unchanged Model keep their old signatures;
    # their bodies still typecheck with the published package
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("def Body(+passes: Nat) ->"):
            lines[i] = "def Body(+passes: Nat) -> T.Layer<BodyP(), A(D()), A(D()), BodyS()>:"
        if line.startswith("def Model(+passes: Nat) ->"):
            lines[i] = "def Model(+passes: Nat) -> T.Layer<ModelP(), X(), Y(), ModelS()>:"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"{OUT}: Body -> Flat (8 blocks, one flat Mat of 92,736 cells)")


if __name__ == "__main__":
    main()
