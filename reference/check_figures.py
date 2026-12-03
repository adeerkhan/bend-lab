"""Fail when the committed README figures differ from the generator.

  reference/.venv/bin/python reference/check_figures.py

Regenerates every figure into a temporary directory (FIGURES_OUT) and compares
the SVG, webp and gallery byte for byte with docs/assets/figures. The fix is
always the same: run `make figures` and commit the result.
"""
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITTED = os.path.join(ROOT, "docs", "assets", "figures")
GENERATOR = os.path.join(ROOT, "reference", "make_readme_figures.py")
NAMES = ("legibility", "loss", "samples", "flow", "plumbing", "looped")


def rgba(path):
    """Decode an image to raw RGBA, so a webp is compared by pixels, not bytes."""
    run = subprocess.run(["convert", path, "rgba:-"], capture_output=True)
    if run.returncode != 0:
        raise RuntimeError(run.stderr.decode(errors="replace"))
    return run.stdout


def main():
    if shutil.which("convert") is None:
        print("figures-check: unavailable (ImageMagick `convert` is not on PATH)")
        return 2
    tmp = tempfile.mkdtemp(prefix="bend-figures-")
    env = dict(os.environ, FIGURES_OUT=tmp)
    try:
        run = subprocess.run([sys.executable, GENERATOR], cwd=ROOT, env=env,
                             capture_output=True, text=True)
        if run.returncode != 0:
            sys.stderr.write(run.stdout)
            sys.stderr.write(run.stderr)
            print("figures-check: the generator failed")
            return 1

        expected = [n + ext for n in NAMES for ext in (".svg", ".webp")]
        expected.append("index.html")
        bad, missing = [], []
        for name in expected:
            a = os.path.join(COMMITTED, name)
            b = os.path.join(tmp, name)
            if not os.path.exists(a) or not os.path.exists(b):
                missing.append(name)
            elif name.endswith(".webp"):
                # ImageMagick builds differ in the webp byte stream; the
                # figures are written lossless, so the decoded pixels must match.
                if rgba(a) != rgba(b):
                    bad.append(name)
            elif not filecmp.cmp(a, b, shallow=False):
                bad.append(name)
        generated = sorted(f for f in os.listdir(tmp)
                           if f.endswith(".svg") or f.endswith(".webp")
                           or f == "index.html")
        extra = sorted(set(generated) - set(expected))
        if bad or missing or extra:
            for name in bad:
                print(f"figures-check: changed {name}")
            for name in missing:
                print(f"figures-check: missing {name}")
            for name in extra:
                print(f"figures-check: unexpected {name}")
            print("figures-check: run `make figures` and commit the result")
            return 1
        print(f"figures-check: {len(expected)} files match the generator")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
