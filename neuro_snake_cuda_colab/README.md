# Neuro Snake (work in progress)

This project loads the four exported models in `snake_cpp_models` without changing or retraining them. The current prototype contains the observation encoder, dense inference, a sequential game engine, OpenMP inference, and optional MPI inference. A lightweight Windows graphical interface supports sequential and OpenMP play. An optional CUDA inference benchmark is available but has not yet been validated on a CUDA GPU; CUDA game integration and the full multi-mode benchmark suite remain unfinished.

## Build and test on Windows

Open **x64 Native Tools Command Prompt for VS 2026**, then run:

```bat
cd /d "D:\Project Neuro Snake"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
build\snake_game.exe snake_cpp_models sequential
build\snake_game.exe snake_cpp_models openmp 4
```

The optional final number is the OpenMP thread count. The current command runs a headless game with seed 42 and a 300-turn limit. It reports elapsed and inference time, but those one-run timings are not benchmark results.

## Graphical game (Windows)

From the project folder, after building as described above, run:

```bat
build\snake_gui.exe
```

The window shows the grid, food, scores, alive/dead status, mode, and inference time for the most recent turn. Use the buttons to pause or resume, restart, change speed, or switch between sequential and OpenMP inference. Space pauses; R restarts. Each new game uses a fresh random seed. The game continues until all snakes die or the board fills. The interface currently does not support MPI; run MPI separately using the instructions below. CUDA is deferred.

The live panel shows a sample of the selected snake's **actual activations** (6 of 27 inputs, 6 of 64 first-layer neurons, 6 of 32 second-layer neurons) and all four raw Q-values from its latest decision. The lines are the real model weights between the displayed sampled neurons; the full network contains many additional connections. `*` marks the action selected; the reverse action is excluded. Click **Next snake** to inspect another network. A dead snake's last decision stays visible.

### Experimental learning

Click **Learning: OFF** to enable online reinforcement learning. It uses a small Q-learning adjustment to each network's four output biases, plus 10% random exploration among valid actions. Rewards follow the notebook's food, death, and food-distance shaping. This is a deliberately lightweight experiment, not the notebook's full DQN training procedure; it may worsen performance and does not guarantee improvement. The panel displays the original raw network Q-values, while learning mode chooses using the adjusted Q-values or exploration, so its selected action can differ from the highest raw Q-value.

Learning starts off on each launch. When enabled, adjustments are saved separately to `learning_progress/online_biases_v1.txt` every 25 turns, at game over, when learning is turned off, and on normal exit. Enable learning again to load and continue those adjustments. Turn it off to use the original models without adjustments. The exported model files and parity tests remain unchanged. The progress path is relative to the working directory; launch from the project folder to keep it in one place.

## MPI mode on Windows

Install the Microsoft MPI runtime and SDK, then open a **new** x64 Native Tools Command Prompt so it picks up their environment variables. Configure a separate build directory:

```bat
cd /d "D:\Project Neuro Snake"
cmake -S . -B build-mpi -G Ninja -DCMAKE_BUILD_TYPE=Release -DNEURO_SNAKE_MPI=ON
cmake --build build-mpi
ctest --test-dir build-mpi --output-on-failure
mpiexec -n 4 build-mpi\snake_mpi.exe snake_cpp_models --verify
```

The `--verify` option compares every live snake's MPI action to its sequential action. Rank 0 manages the game; each rank infers its own snake's action. Dead snakes still participate in communication so the other ranks do not wait forever. The displayed MPI collective time includes waiting for other ranks, so it is not a pure network-transfer measurement. The MPI test uses one seeded game and does not prove correctness for every possible state.

## Current design and limits

The manifest determines each model file, weights use input-major layout, and reverse actions are masked. `parity_test` checks all supplied fixtures with absolute feature tolerance 1e-6 and Q-value tolerance 1e-4 + 1e-4 times the expected magnitude. Snakes choose actions from the same game snapshot; prospective bodies are evaluated before any deaths are committed. The C++ food generator uses `std::mt19937`, not Python's `random.Random`, so equal numeric seeds do not reproduce the notebook's food sequence. The game-rule test compares 14 scenarios generated from the notebook, including simultaneous collisions and vacating or retained tails. These cover important cases but are not an exhaustive proof of identical behavior. The fixtures can be regenerated with `python tests/generate_game_fixtures.py` (requires NumPy, Matplotlib, and IPython); running the C++ tests does not require those Python packages.

## Optional CUDA kernels and benchmark

CUDA is optional and is **not needed** for the existing game, OpenMP, or MPI modes. The experimental CUDA target is a **headless inference benchmark**; it is not yet connected to the game or graphical interface. It uses the original exported models and does not train or change them. A compatible NVIDIA GPU, driver and CUDA toolkit are needed to run it. No CUDA timings are included until measured on such a device.

### Kernel architecture

The batch consists of the notebook's observations paired with a snake ID; IDs select one of the four models. Model parameters use the manifest's input-major layout and are uploaded once. Observations and IDs are transferred to the device for every measured inference. One GPU block processes one observation with **64 threads**. Threads calculate different output neurons; consecutive output-neuron weights are adjacent in memory.

```text
27 features + snake ID
        |
        +--> UNFUSED: Dense 27x64 + ReLU --> global memory
        |             Dense 64x32 + ReLU --> global memory
        |             Dense 32x4         --> 4 Q-values
        |
        +--> FUSED:   Dense + ReLU --> 64 shared floats --> barrier
                      Dense + ReLU --> 32 shared floats --> barrier
                      Dense          --> 4 Q-values
```

The fused kernel uses 384 bytes of shared memory per block for the two activation layers and two block-wide synchronizations. The unfused path launches three kernels and stores the intermediate activations in global memory. Both use the same weights and batch. The four Q-values are copied back; reverse masking and action parity are checked on the CPU. The benchmark compares **forward inference**, not complete game turns or actions on the GPU. Tiny networks can be slower on the GPU because of launch and transfer costs.

### Build and run on a CUDA machine

From a terminal with a working C++ toolchain, CMake and `nvcc` on PATH:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNEURO_SNAKE_CUDA=ON
cmake --build build-cuda --config Release
ctest --test-dir build-cuda -C Release --output-on-failure
./build-cuda/cuda_benchmark snake_cpp_models 4 100 10 cuda_batch4.csv
./build-cuda/cuda_benchmark snake_cpp_models 4096 100 10 cuda_batch4096.csv
```

On Windows, use `build-cuda\\Release\\cuda_benchmark.exe` for a multi-configuration generator or `build-cuda\\cuda_benchmark.exe` for Ninja. Arguments are model directory, batch size, measured repetitions, warmups, and optional CSV path. The program first tests **all** supplied Python fixtures, checking features, Q-values and masked actions for both kernels. It stops on any mismatch. CTest marks the CUDA test skipped if no compatible device or driver is available.

The batch repeats the supplied real observation fixtures; the larger size tests throughput and does not represent 4096 unique game states. CPU timing measures the current sequential C++ forward pass. GPU host wall time includes preparing pinned host buffers, the input and model-ID transfer, launch, synchronization, and output transfer; the model upload, observation encoding, action choice and game logic are excluded. CUDA events report H2D, kernel and D2H times separately. CSV includes CPU / GPU host-wall speedup and unfused / fused kernel and host-wall ratios. These timings have different boundaries and should not be confused with full-game speedup. Run each workload several times and report the actual device and variability.

### Running on Google Colab

1. Create a ZIP containing `CMakeLists.txt`, `src`, `tests`, and `snake_cpp_models` from this project. Keep their folder structure.
2. Open a Colab notebook, choose **Runtime > Change runtime type > GPU**, then upload the ZIP using the Files panel. GPU availability depends on Colab.
3. Run the following cells, replacing the ZIP filename with the uploaded name:

```python
!nvidia-smi
!nvcc --version
!unzip -q /content/neuro_snake_cuda.zip -d /content/neuro_snake
%cd /content/neuro_snake
!cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNEURO_SNAKE_CUDA=ON
!cmake --build build-cuda --parallel 2
!ctest --test-dir build-cuda --output-on-failure
!./build-cuda/cuda_benchmark snake_cpp_models 4 100 10 cuda_batch4.csv
!./build-cuda/cuda_benchmark snake_cpp_models 4096 100 10 cuda_batch4096.csv
```

Download the CSV files from the Files panel. If the ZIP contains an extra top-level project folder, change `%cd` to the folder containing `CMakeLists.txt` before running CMake. The notebook is only a test environment; original model exports stay unchanged.

To graph CSV files actually produced by the benchmark, install Python's `matplotlib` if necessary and run:

```bash
python scripts/plot_cuda.py cuda_batch4.csv cuda_batch4096.csv --output cuda_comparison.png
```

The chart compares CPU forward time with GPU host wall time and shows the unfused-to-fused kernel ratio. CUDA event timings and host wall timings have different measurement boundaries; use the CSV for the separate transfer values.
