"""Linux regression test: python3 tests/checkpoint_save.py TRAIN GENERATE [cpu|cuda]."""
import hashlib
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile


def limit_file_size():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))


trainer, generator = (Path(value).resolve() for value in sys.argv[1:3])
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
data = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"
command = [trainer, "--device", device, "--data", data, "--batch_size", "1",
           "--block_size", "8", "--n_layer", "1", "--n_head", "1", "--n_embd", "8"]

with tempfile.TemporaryDirectory() as folder:
    checkpoint = Path(folder) / "checkpoint_final.bin"
    checkpoint.write_bytes(b"previous checkpoint")
    subprocess.run(command + ["--max_steps", "1"], cwd=folder, check=True, capture_output=True)
    result = subprocess.run([generator, "--checkpoint", checkpoint, "--max_new_tokens", "1"],
                            cwd=folder, check=True, capture_output=True, text=True)
    assert "(step 1)" in result.stdout
    original = hashlib.sha256(checkpoint.read_bytes()).digest()
    failed = subprocess.run(command + ["--max_steps", "0"], cwd=folder, capture_output=True,
                            text=True, preexec_fn=limit_file_size)
    assert failed.returncode == 1, failed
    assert "Failed to save checkpoint" in failed.stderr
    assert "Checkpoint saved" not in failed.stdout
    assert hashlib.sha256(checkpoint.read_bytes()).digest() == original
    assert not list(Path(folder).glob("*.tmp-*"))
    print(f"{device}: verified replacement, checkpoint reload, and preservation after write failure")
