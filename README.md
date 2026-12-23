# TinyNanoGPT - C++ Port

A pure C++ implementation of a GPT-style language model, ported from the Python TinyNanoGPT example. This implementation uses only standard C++ and no external deep learning libraries.

## Overview

This project implements a transformer-based language model (GPT) in C++17. It includes:
- Token and position embeddings
- Transformer blocks with multi-head self-attention and feed-forward networks
- Layer normalization
- Language model head with weight tying
- Training loop with AdamW optimizer
- Text generation with temperature and top-k sampling

## Model Architecture

The model follows the standard GPT architecture:
- **Embedding Layer**: Token embeddings + Position embeddings
- **Transformer Blocks**: Each block consists of:
  - Multi-head self-attention
  - Feed-forward network (2-layer MLP with GELU activation)
  - Residual connections and layer normalization
- **Output Layer**: Language model head (tied weights with token embedding)

## Building

### Requirements
- C++17 compiler (GCC, Clang, or MSVC)
- Make or your preferred build system

### Build Instructions
```bash
# Compile the training executable
g++ -std=c++17 -O2 -o train train.cpp -I.

# Compile the generation executable
g++ -std=c++17 -O2 -o generate generate.cpp -I.
```

### Compute device

Run `make` to build `build/train` and `build/generate`. On macOS this enables Accelerate and builds the optional Metal backend. The backend requires macOS 10.15 or newer and a GPU that supports Metal Performance Shaders. On Linux and with the single-file build commands above, the executables use the portable CPU implementation.

```bash
make
./build/train --device auto --data data/shakespeare.txt
./build/generate --device cpu --checkpoint checkpoint_final.bin --prompt "ROMEO: "
```

- `--device auto` (default) uses Metal for large matrix products on a supported Mac and CPU for smaller products. It selects CPU when a GPU or Metal-enabled build is unavailable.
- `--device cpu` runs all operations on CPU and skips GPU detection. On macOS, a build with Accelerate enabled uses it for dense matrix products.
- `--device metal` requests Metal for matrix products of any size. Unsupported products and GPU errors fall back to CPU.

With the Metal backend, the trainer offloads eligible matrix multiplications to the GPU and runs attention and the optimizer on the CPU. When Metal is selected, the trainer prints the count of completed GPU matrix multiplications after the first step and at the end. A count of zero means the CPU handled all products up to that point. Transferring matrices between the CPU and a discrete GPU can offset compute savings. CPU and Metal builds use the same checkpoint format.

Use `make METAL=0 ACCELERATE=0 BUILD_DIR=build/cpu` for a portable CPU-only build on macOS. To enable parallel CPU attention with OpenMP, pass `OPENMP=1` and use `OMP_NUM_THREADS` to choose the thread count at runtime. Apple Clang builds may need `OPENMP_FLAGS` and `OPENMP_LIBS` pointing to an installed OpenMP runtime. Use a separate `BUILD_DIR` for each build configuration.

### Standalone Metal training benchmark

On macOS 12 or newer with a GPU that supports Metal Performance Shaders, run this benchmark from the repo root:

```bash
make metal-benchmark
./build/metal-train-bench data/shakespeare.txt 64 8
```

This runs eight steps at batch size 64 with a six-layer model and a context of 256 characters. The benchmark uses FP16 matrix multiplications and selected activations and keeps optimizer updates on the GPU. Each `STEP` line gives the step number, elapsed seconds, and loss. Skip the first step when calculating steady-state timing because it includes graph compilation.

These timings apply to the standalone benchmark, which runs up to 100 steps and writes no checkpoints. Use `build/train` to save checkpoints for text generation.

## Usage

### NVIDIA CUDA training on Linux or WSL 2

With a CUDA-enabled PyTorch installation visible to `python3` and a C++20
compiler, build the optional C++ trainer from the repository root:

```bash
make cuda-train
run_dir=$(mktemp -d "$PWD/build/cuda-run-XXXXXX")
cd "$run_dir"
../cuda/train --device cuda --data ../../data/shakespeare.txt --max_steps 5000
```

This target links the LibTorch libraries shipped with PyTorch. Training uses
causal scaled dot-product attention and keeps the FP32 master parameters
and AdamW moments on the GPU. The trainer prints the detected
compute capability and selected precision at startup.

CUDA training defaults to `--precision auto`. It uses FP16 on Turing (7.5,
including T4), BF16 on Ampere and newer (8.0+, including RTX 3070 Laptop),
and FP32 on older GPUs. Override with `--precision fp32` for a full precision
baseline, `--precision fp16`, or `--precision bf16` (8.0+). Projection and
attention operations use the selected dtype. Residuals, layer normalization
and cross-entropy stay FP32. FP16 scales the loss dynamically and retries
overflowing batches before updating the optimizer.

Existing checkpoints can resume with any supported precision. FP16 adds
optional scaler state after the existing AdamW data. The FP32 weight layout
and generator are unchanged. Different precisions can produce different
training trajectories.

Run `python3 tests/mixed_precision.py build/cuda/train build/generate` after
building both targets on a CUDA host to check cross-precision resume and
generation.

Each optimizer step accumulates the requested batch in groups of at most eight
sequences. The trainer prints cumulative training throughput and writes the
branch's binary checkpoints for use with the existing generator.

To continue CUDA training in a fresh run directory, pass
`--resume /path/to/checkpoint_final.bin --max_steps 1000` to the same training
command. The step target is cumulative. Use the original data, dimensions and
batch size to continue the same sequence of training windows. The binary
checkpoint restores weights and step count. New CUDA checkpoints also save
AdamW moments, per-parameter update counts, and the next data position in
the same atomic write. Older checkpoints load with fresh AdamW moments.
For the same learning-rate trajectory, keep the original total step target.

For GPU generation, run `make cuda-generate` from the repository root.
From the training run directory created above, run:

```bash
../cuda/generate --device cuda --checkpoint checkpoint_final.bin \
  --prompt "ROMEO:" --max_new_tokens 300 --temperature 0.8 --top_k 40 --seed 42
```

### Training
```bash
./train --data ./data/shakespeare.txt --max_steps 1000 --batch_size 32 --block_size 128
```

#### Training Arguments
- `--data`: Path to training text file (default: ./data/shakespeare.txt)
- `--max_steps`: Number of training steps (default: 1000)
- `--batch_size`: Batch size (default: 32)
- `--block_size`: Sequence length (default: 128)
- Other model hyperparameters are fixed in the code (vocab_size=65, n_layer=6, n_head=6, n_embd=384)

### Generation
```bash
./generate --prompt "ROMEO: " --checkpoint ./checkpoint_final.bin --max_new_tokens 200 --temperature 0.8 --top_k 200
```

#### Generation Arguments
- `--prompt`: Initial text to condition on (default: "To be or not")
- `--checkpoint`: Path to model checkpoint file (default: ./checkpoint_final.bin)
- `--max_new_tokens`: Number of tokens to generate (default: 200)
- `--temperature`: Sampling temperature (default: 0.8)
- `--top_k`: Top-k sampling filter (default: 40, set to 0 to disable)
- `--seed`: Random seed (default: -1 for random seed)

## Data Preparation

The model expects raw text files. The training script will:
1. Read the text file
2. Build a vocabulary from unique characters
3. Convert text to token indices
4. Train on batches of sequences

Place your text file in the `data/` directory or specify a path with `--data`.

## Model Checkpoints

Checkpoints are saved periodically during training and include:
- Model weights
- Optimizer state
- Vocabulary mappings (stoi and itos)
- Model configuration

The final checkpoint is saved as `checkpoint_final.bin` in the current directory.

## Implementation Details

### Tensor Operations
All tensor operations are implemented in the `ops` namespace in `model.h`:
- Basic arithmetic: add, sub, mul, div
- Matrix multiplication: matmul
- Layer normalization: layer_norm
- Softmax: softmax
- Dropout: dropout (not used in this implementation for determinism)
- Embedding lookup: embedding
- Transpose: transpose2d

### Model Files
- `model.h`: Contains the Tensor class, model definition (GPT, Block, etc.), and all operations
- `train.cpp`: Training loop with learning rate scheduling and validation
- `generate.cpp`: Text generation with checkpoint loading and sampling

## Performance

This implementation is designed for clarity and correctness rather than maximum performance. For larger models or longer training runs, consider:
- Increasing optimization level (-O3)
- Using compiler-specific optimizations
- Implementing CUDA kernels for GPU acceleration (not included)

## License

This project is for educational purposes. See the original TinyNanoGPT for licensing information.

## Acknowledgements

Based on the TinyNanoGPT Python implementation by Andrej Karpathy and others in the nanoGPT repository.
