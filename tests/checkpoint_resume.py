"""WSL integration test: python3 tests/checkpoint_resume.py CUDA_TRAIN CPU_TRAIN GENERATE."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

gpu, cpu, generate = (Path(arg).resolve() for arg in sys.argv[1:])
data = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"
args = ["--data", data, "--batch_size", "1", "--block_size", "4", "--n_layer", "1",
        "--n_head", "1", "--n_embd", "4"]
env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")


def run(folder, *command, check=True):
    return subprocess.run(command, cwd=folder, check=check, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    split = root / "split"
    split.mkdir()
    # A real legacy-format CPU checkpoint also tests the CPU save interval.
    run(root, cpu, *args, "--max_steps", "1000")
    boundary = root / "checkpoint_1000.bin"
    legacy = root / "legacy.bin"
    assert boundary.read_bytes() == (root / "checkpoint_final.bin").read_bytes()
    boundary.rename(legacy)
    output = run(root, gpu, *args, "--device", "cuda", "--resume", legacy, "--max_steps", "2001")
    assert "step 1000 with fresh AdamW" in output.stdout
    boundary = root / "checkpoint_2000.bin"
    output = run(root, generate, "--checkpoint", boundary, "--max_new_tokens", "1")
    assert "(step 2000)" in output.stdout
    output = run(split, gpu, *args, "--device", "cuda", "--resume", boundary, "--max_steps", "2001")
    assert "step 2000 with restored AdamW" in output.stdout
    assert (root / "checkpoint_final.bin").read_bytes() == (split / "checkpoint_final.bin").read_bytes()
    truncated = root / "truncated.bin"
    truncated.write_bytes(boundary.read_bytes()[:-1])
    failure = run(split, gpu, *args, "--device", "cuda", "--resume", truncated,
                  "--max_steps", "2001", check=False)
    assert failure.returncode != 0 and "Cannot restore optimizer" in failure.stdout
    print("Verified CPU and CUDA checkpoint boundaries, legacy resume, bit-identical resumed "
          "weights and moments, generator compatibility, and rejection of truncated state.")
