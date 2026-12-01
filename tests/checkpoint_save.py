"""Run with python3 tests/checkpoint_save.py TRAIN GENERATE."""

import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


def limit_file_size():
    import resource
    import signal

    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))


def main():
    trainer, generator = (Path(argument).resolve() for argument in sys.argv[1:])
    data = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"
    train = [trainer, "--data", data, "--batch_size", "1", "--block_size", "8",
             "--n_layer", "1", "--n_head", "1", "--n_embd", "8", "--max_steps"]

    with tempfile.TemporaryDirectory() as folder:
        run_dir = Path(folder)
        final = run_dir / "checkpoint_final.bin"
        final.write_bytes(b"previous checkpoint")
        train_options = {}
        if os.name == "posix":
            final.chmod(0o600)
            train_options["umask"] = 0o022

        subprocess.run(train + ["1000"], cwd=run_dir, check=True, capture_output=True, **train_options)
        periodic = run_dir / "checkpoint_1000.bin"
        saved = final.read_bytes()
        assert saved == periodic.read_bytes()
        result = subprocess.run([generator, "--checkpoint", periodic, "--max_new_tokens", "1"],
                                cwd=run_dir, check=True, capture_output=True, text=True)
        assert "(step 1000)" in result.stdout, result.stdout
        assert "Generated text:" in result.stdout, result.stdout
        print("Verified replacement, the 1000-update checkpoint, and generation.")

        if os.name == "posix":
            mode = stat.S_IMODE(final.stat().st_mode)
            assert mode == 0o600, f"replacement checkpoint mode is {mode:04o}"
            assert stat.S_IMODE(periodic.stat().st_mode) == 0o644
            print("Verified replacement preserves the previous checkpoint's permissions.")
            failure = subprocess.run(train + ["0"], cwd=run_dir, capture_output=True,
                                     text=True, preexec_fn=limit_file_size)
            assert failure.returncode == 1, failure
            assert "Failed to save checkpoint" in failure.stderr, failure.stderr
            assert "Checkpoint saved" not in failure.stdout, failure.stdout
            assert "Training completed" not in failure.stdout, failure.stdout
            assert final.read_bytes() == saved
            assert not list(run_dir.glob("*.tmp-*"))
            print("Verified the previous checkpoint survives a failed write.")


if __name__ == "__main__":
    main()
