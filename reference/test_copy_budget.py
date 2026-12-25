"""Count CPU blk_copy calls in a complete BendTorch ReLU fixture, including observation."""
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BEND = os.environ.get("BEND_BIN") or Path.home() / ".bend/bin/bend"
LIMIT = 1


def measure(program):
    env = dict(os.environ, BEND_NO_TELEMETRY="1")
    if (ROOT / ".bend/env").is_dir():
        env["BEND_LIB"] = str(ROOT / ".bend/env")
    with tempfile.TemporaryDirectory() as tmp:
        src, c, exe = (Path(tmp) / name for name in ("main.bend", "main.c", "relu"))
        src.write_text(program)
        subprocess.run([BEND, "-o", c, src], check=True, env=env)
        emitted = c.read_text()
        hook = "OUTLINE Term blk_copy(Env e, Term a) {"
        if emitted.count(hook) != 1 or not re.search(r"^#define BANGS\s+0$", emitted, re.M):
            raise SystemExit("copy count unavailable: expected one CPU blk_copy definition and BANGS 0")
        c.write_text(emitted.replace(hook, hook + '\n  fputs("blk_copy\\n", stderr);'))
        subprocess.run(["clang", "-std=c11", "-O3", c, "-lpthread", "-lm", "-o", exe], check=True)
        result = subprocess.run([exe, "+RTS", "--threads", "1", "--gpu", "off", "-RTS"],
                                capture_output=True, text=True, check=True)
        if result.stdout.splitlines() != ["[0, 3]", "[0, 3]"]:
            raise SystemExit(f"wrong ReLU output or saved activation: {result.stdout!r}")
        return result.stderr.splitlines().count("blk_copy")


def main():
    source = Path(__file__).with_name("relu_copy.bend").read_text()
    if source.count("forward(x)") != 1:
        raise SystemExit("cannot inject the extra clone: expected one forward(x) call")
    baseline = measure(source)
    if baseline > LIMIT:
        raise SystemExit(f"ReLU: {baseline} block copies exceed budget {LIMIT}")
    extra = measure(source.replace("forward(x)", "forward(discard_twin(TA.Mat.clone(1n, 2n, x)))"))
    if extra != baseline + 1 or extra <= LIMIT:
        raise SystemExit(f"extra clone must break budget {LIMIT}: baseline={baseline}, extra={extra}")
    print(f"ok   ReLU output and saved state [0, 3]; CPU blk_copy: {baseline}, "
          f"extra clone: {extra} (over budget {LIMIT})")


if __name__ == "__main__":
    main()
