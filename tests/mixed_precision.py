"""Run on CUDA with python3 tests/mixed_precision.py build/cuda/train build/generate."""
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

trainer, generator = (Path(arg).resolve() for arg in sys.argv[1:])
data = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"
capability = torch.cuda.get_device_capability()
auto = "bf16" if capability >= (8, 0) else "fp16" if capability >= (7, 5) else "fp32"

with tempfile.TemporaryDirectory() as folder:
    previous = None
    for step, mode in enumerate(["fp32", "fp16", "auto", "fp32"], 1):
        run = Path(folder) / str(step)
        run.mkdir()
        cmd = [trainer, "--device", "cuda", "--data", data, "--batch_size", "9",
               "--block_size", "32", "--n_layer", "1", "--n_head", "2", "--n_embd", "64",
               "--max_steps", str(step), "--precision", mode]
        if previous:
            cmd.extend(["--resume", previous])
        output = subprocess.check_output(cmd, cwd=run, text=True)
        expected = auto if mode == "auto" else mode
        assert f"precision {expected}" in output, output
        if previous:
            assert f"step {step - 1} with restored AdamW" in output, output
        previous = run / "checkpoint_final.bin"
        assert (previous.read_bytes()[-16:-8] == b"TNGScal1") == (expected == "fp16")
        subprocess.run([generator, "--checkpoint", previous, "--max_new_tokens", "1"],
                       cwd=run, check=True)
