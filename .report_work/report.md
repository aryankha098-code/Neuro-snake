# Project overview

**Neuro Snake** is a Parallel and Distributed Computing project in which four AI-controlled snakes play on the same 40 × 40 grid. Each snake has its own trained neural network. All snakes compete for shared food, earn individual scores, and can die through collisions.

The central PDC question is: **Can the four independent neural-network decisions be computed concurrently while preserving the same game rules and decisions as the sequential version?** The project uses C++17 and compares a sequential baseline, shared-memory OpenMP, and message-passing MPI. Optional CUDA kernels have been written for a separate inference benchmark, but they still require compilation and validation on a compatible GPU.

This report describes the implementation present in the project, its verified behavior, and its unfinished work. It is written to help explain the project in a viva.

# 1. Problem and objectives

A snake game is a useful parallel-computing example because each snake must make a decision on every turn. The four neural networks can evaluate the same game snapshot independently. Once their decisions are ready, however, the game must resolve the movements together.

The project objectives are to:

1. Reuse four networks trained in TensorFlow/Keras without changing the exported models.

2. Reproduce the Python observation features, network outputs, and action selection in C++.

3. Implement the game once, with simultaneous movement and collision rules.

4. Run inference sequentially, with OpenMP threads, and with MPI processes.

5. Explore CUDA inference, including a fused kernel, as an optional GPU benchmark.

6. Display the game and inspect neural activity in a lightweight interface.

7. Measure performance honestly, including overheads and situations where parallel execution is slower.

# 2. Current project status

| Component | Current status |
| --- | --- |
| Four trained networks and exports | Available in the notebook and model folder; original exports retained |
| C++ features and forward inference | Implemented; checked against 70 supplied Python parity cases |
| Sequential game | Implemented; important rules compared with notebook-generated scenarios |
| OpenMP | Implemented and tested against sequential inference |
| MPI | Implemented and tested on four local processes; rank 0 manages the game |
| Windows graphics | Implemented for sequential and OpenMP modes; MPI runs separately |
| Online learning | Optional, experimental bias-adjustment method; not full DQN training |
| CUDA | Unfused and fused inference benchmark source prepared; not yet compiled or validated on a CUDA GPU in this project session |
| Complete four-mode performance study | Still to be completed using repeated, comparable measurements |

The ordinary CPU build does not require CUDA or an NVIDIA GPU. CUDA results and speedup must not be presented as measured until the CUDA program is actually run and validated.

# 3. Game design

## 3.1 Shared world

The board has 40 × 40 cells. Coordinates use x increasing to the right and y increasing upward. Four snakes begin at fixed positions, with separate bodies, directions, scores, and alive/dead states. Food is shared: when a surviving snake reaches it, that snake grows, its score increases, and new food is placed on an unoccupied cell.

A snake cannot immediately reverse direction. For example, a snake moving right cannot choose left on the next turn. The action order is **UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3**.

## 3.2 Simultaneous movement

“Simultaneous” is a game rule. It does not require the computer to update every snake at the same physical instant. It means every snake decides using the same starting snapshot, and all collisions are resolved before the game commits the new state.

Each turn follows this sequence:

1. Read the current game state and make one observation for each living snake.

2. Calculate and collect all valid actions.

3. Calculate prospective heads and bodies, without changing the real board.

4. Check walls, self-collisions, head-to-head collisions, head swaps, and collisions with other prospective bodies.

5. Remove snakes that died, commit survivors’ new bodies, update scores, and replace eaten food.

A tail normally leaves its old cell during the move. When the snake eats, its tail remains because the body grows. The collision check uses these prospective bodies. Even a snake that dies in the same turn has a prospective body considered during collision resolution.

# 4. Artificial intelligence

## 4.1 One network for each snake

The original notebook trains four independent Deep Q-Networks (DQNs) using TensorFlow and Keras. Each network estimates four Q-values: one for each possible direction. A higher Q-value means the network estimates that direction is more useful for future reward in the current state; it is not a guaranteed outcome.

Each network has this structure:

`27 inputs → 64 ReLU neurons → 32 ReLU neurons → 4 linear outputs`

The hidden layers use ReLU, which replaces negative values with zero. The output layer returns four Q-values. The parameters per network are:

- First layer: 27 × 64 weights + 64 biases = 1,792.

- Second layer: 64 × 32 weights + 32 biases = 2,080.

- Output layer: 32 × 4 weights + 4 biases = 132.

- **Total: 4,004 trainable parameters per network**, or 16,016 across four networks.

## 4.2 The 27 inputs

The notebook and `manifest.json` define the exact order. They describe the snake’s current direction (4 values); immediate danger in each direction (4); food position relative to the head (2); wall distances (4); free distance along each direction (4); and alive status plus relative head position for each of three opponents (9).

Distances and offsets are normalized by grid size minus one. A ray counts consecutive free cells until a wall or a currently occupied cell. Directional features follow UP, DOWN, LEFT, RIGHT. Dead opponents are represented by zeros. The input is a compact numerical summary, not an image of the entire board.

## 4.3 Choosing an action

The network produces Q-values for all four directions. The program masks the action opposite the current direction, then selects the highest remaining value. A tie is resolved using the lowest valid action index. This action comes from the exported neural-network weights; movement is not selected from a hardcoded game strategy.

For example, if a snake is moving right, LEFT is excluded even if its Q-value is highest. The best of UP, DOWN and RIGHT is chosen.

# 5. Training and model integration

## 5.1 Notebook training

The supplied notebook implements DQN training with experience replay and target networks. In simple terms, each agent stores examples of what it observed, what it did, the reward it received, and what happened next. Training samples batches of previous examples instead of learning only from the most recent move. A separate target network is periodically synchronized to make learning targets less unstable.

The notebook also uses exploration: sometimes an agent tries a valid random move rather than its currently preferred move. Its reward shaping gives +10 for eating, −10 for death, and otherwise a small step penalty with a small adjustment for moving toward or away from food. The manifest records 1,000 trained episodes. The exported training history and evaluation files are available, but a falling loss or an individual demonstration does not by itself establish a strong policy.

## 5.2 Export to C++

The project retains the original notebook, four `.keras` models, four JSON weight files, `manifest.json`, and `parity_tests.json`. The C++ program reads the manifest and the exported weights and biases; it does not need TensorFlow to run inference.

For each dense layer, the C++ code multiplies the input values by the exported weights, adds the biases, and applies the specified activation. Weight layout is `kernel[input_index][output_index]`, which must match the Python export.

## 5.3 Parity testing

The supplied parity file contains 70 examples. For each, the C++ test checks the encoded features, Q-values within floating-point tolerance, and the final reverse-masked action against Python. This is important because a program can compile and still produce incorrect decisions if feature order, weight layout, coordinate direction, or action order is wrong.

The latest CPU test run passed these parity checks. Floating-point tolerance is necessary because different processors and libraries may add or multiply values in slightly different orders.

# 6. Sequential baseline

In the sequential mode, one CPU execution path processes living snakes one after another:

`observe snake 0 → infer action 0 → observe/infer others → collect actions → update game`

In the current implementation the feature vectors are prepared before the inference loop. The game still collects all actions before calling the environment update, so the behavior respects simultaneous movement.

The sequential version is the reference for correctness and performance comparison. It is not assumed to be slow: the networks are small, so a single CPU can sometimes complete their calculations faster than the overhead of coordinating threads or processes.

The headless command uses a fixed seed and runs at most 300 turns. The graphical game uses a fresh random seed for each new game, so repeated games need not have the same food sequence.

# 7. OpenMP: shared-memory parallelism

## 7.1 What OpenMP does

OpenMP lets a C++ program use multiple CPU threads within one process. Threads share the process’s memory, so they can read the same loaded models and the same snapshot without sending copies through a network.

For one game turn, the main thread prepares the feature vectors. The OpenMP loop then assigns snake inference jobs to threads. Each job reads one snake’s inputs and its own network, and writes its result into that snake’s separate action slot.

```text
Same game snapshot
       |
       +-- thread: snake 0 network --> action 0 --+
       +-- thread: snake 1 network --> action 1 --+
       +-- thread: snake 2 network --> action 2 --+--> game update
       +-- thread: snake 3 network --> action 3 --+
```

The actual number of threads is configurable in the headless program. With fewer than four threads, some threads process more than one job. If snakes have died, fewer inference jobs remain.

## 7.2 Synchronization and race avoidance

Threads only read shared models and input features during inference. Each thread writes to a distinct action slot. The OpenMP parallel loop has an implicit barrier: the program waits for all loop iterations to finish before the single game update begins. This prevents the board from changing while another snake is still deciding.

The OpenMP parity test checks the 70 supplied observations against the sequential C++ results. This is strong evidence for those cases, not a proof for every possible state.

## 7.3 Why OpenMP may not be faster

Thread scheduling, synchronization, and starting or coordinating workers cost time. There are at most four tiny network inferences per game turn. Once some snakes die, the available parallel work becomes even smaller. The overhead can therefore equal or exceed the work saved.

# 8. MPI: distributed-memory parallelism

## 8.1 What MPI does

MPI stands for Message Passing Interface. An MPI program can run multiple separate processes. Unlike threads, processes have separate memory, so they exchange information through MPI operations. In this project, all four processes can run on one laptop; MPI does not require four physical computers.

Each process has a rank: 0, 1, 2, or 3. Rank 0 is the coordinator. It maintains the authoritative game state and also computes snake 0’s inference. Ranks 1–3 compute actions for their respective snakes. The current implementation loads the four models in each process, although each rank only uses its assigned snake’s model for its action.

## 8.2 One MPI turn

```mermaid
flowchart TD
    A[Rank 0: shared game snapshot] --> B[MPI_Scatter: observation packet for each rank]
    B --> R0[Rank 0: snake 0 inference]
    B --> R1[Rank 1: snake 1 inference]
    B --> R2[Rank 2: snake 2 inference]
    B --> R3[Rank 3: snake 3 inference]
    R0 --> G[MPI_Gather: collect four actions]
    R1 --> G
    R2 --> G
    R3 --> G
    G --> U[Rank 0: resolve simultaneous game step]
    U --> A
```

Rank 0 encodes the observations and distributes a fixed-size packet containing 27 features and a direction/status value. Each rank performs its assigned inference. `MPI_Gather` returns the actions to rank 0, which performs the game update after receiving them.

## 8.3 Preventing deadlocks

A deadlock occurs when one or more processes wait forever for communication that never arrives. A dead snake does not simply exit the communication loop. Its rank receives a special dead status and still participates in the same collective operations, returning a placeholder action that the game ignores.

At the end of the game or the turn limit, rank 0 sends a stop status to all ranks. They all leave the loop and finalize MPI. If a serious error occurs, the program aborts the MPI job rather than leaving other ranks waiting indefinitely.

## 8.4 Overhead and limitations

MPI has costs for scattering observations, gathering actions, synchronization, and managing separate processes. The reported rank-0 collective time includes waiting for other ranks; it is not a pure measurement of network transfer. With four small networks on one laptop, MPI can be slower than sequential inference.

The `--verify` mode additionally recomputes sequential actions on rank 0 for correctness checking. Its elapsed time includes this extra work and should not be treated as a clean MPI benchmark.

# 9. CUDA and kernel fusion

CUDA is NVIDIA’s platform for running parallel code on a compatible NVIDIA GPU. The project’s CUDA code is optional and is currently a separate headless inference benchmark. It is not yet integrated into the game window.

## 9.1 GPU work distribution

A GPU executes many lightweight threads. The prepared CUDA implementation assigns one block of 64 threads to each observation. Each block selects the model for its snake ID. Threads in the block calculate different output neurons. A batch can contain many observations, so many blocks can run across the GPU.

## 9.2 Unfused version

The unfused version launches three kernels:

1. Calculate the first dense layer and ReLU, then write its 64 outputs to GPU global memory.

2. Calculate the second dense layer and ReLU, then write its 32 outputs to global memory.

3. Calculate the final four Q-values.

This is straightforward but requires three kernel launches and intermediate global-memory reads and writes.

## 9.3 Fused version

The fused version combines all three layers in one kernel. The block stores the first 64 and second 32 intermediate activations in shared memory: 96 floats, or 384 bytes per block. All threads synchronize after the first hidden layer and again after the second, so the next layer does not read incomplete values. Finally, the block writes four Q-values to GPU global memory.

Fusion can reduce launch and intermediate-memory overhead. It is not guaranteed to be faster on every GPU or batch size. The GPU still needs the input observations and must return the Q-values; for small workloads, those transfers and launch costs can dominate.

## 9.4 What is and is not measured

The prepared benchmark compares the existing CPU forward pass, the unfused CUDA forward pass, and the fused CUDA forward pass. It records host-to-device transfer, kernel, device-to-host transfer, and GPU host-wall time. The CUDA benchmark checks masked actions on the CPU after Q-values return; it does not run the complete game on the GPU.

The large benchmark batch repeats the supplied observation fixtures. It tests throughput on more inputs, but those inputs are not thousands of unique game states. The model upload and observation encoding are outside the measured GPU loop.

**No GPU result is available yet.** The CUDA source must be built on an NVIDIA GPU system, checked against the Python parity fixtures, and measured before claiming correctness or speedup.

# 10. Visualization and online learning

## 10.1 Game interface

The Windows interface shows the board, four differently colored snakes, food, individual scores, alive/dead status, execution mode, and the most recent turn’s inference time. Controls allow the user to pause, restart, adjust speed, switch sequential/OpenMP inference, choose a snake for inspection, and enable experimental learning.

The neural activity panel shows selected actual input and hidden-layer activations, sampled connections from the loaded network, all four raw Q-values, and the selected action. It is a sample of the network, not a drawing of all neurons and connections. A dead snake’s last decision can remain visible.

## 10.2 Experimental learning during play

Learning is off by default. When enabled, the program uses an experimental Q-learning update to adjust four extra output-bias values for each snake. It also explores valid actions randomly 10% of the time. Rewards use food, death, and food-distance shaping. The adjustments are saved separately in `learning_progress/online_biases_v1.txt`.

This changes the Q-values used for decisions while the mode is enabled, but it **does not train all weights in the original neural networks** and is not the full replay-buffer DQN method from the notebook. The original exports remain unchanged. The network panel displays the original raw Q-values, so a learning-mode action can differ from the highest raw value because of the adjustments or exploration.

Learning is experimental: improvement is not guaranteed, and changes can make play worse. A proper improvement claim requires evaluation against the unchanged model across many games, with exploration disabled during evaluation.

# 11. Performance measurement

## 11.1 Important measurements

- **Inference time:** time spent computing neural-network outputs or decisions, depending on the measured mode. State exactly which boundary was used.

- **Total game time:** time for the selected game workload, including game-engine work and mode overhead; exclude rendering when comparing compute modes.

- **Speedup:** sequential time divided by the corresponding parallel time, using the same workload and timing boundary.

- **Parallel efficiency:** speedup divided by the number of CPU workers, commonly expressed as a percentage. For MPI, state whether the worker count is processes; for OpenMP, use threads.

- **MPI overhead:** communication and synchronization costs. Current collective timing includes waiting, so describe it as collective/wait time.

- **CUDA transfer overhead:** time moving input and output data between host and GPU. Report kernel time and end-to-end host-wall time separately.

For example, if a sequential run takes 100 ms and a parallel run takes 40 ms for the same work, the illustrative speedup is 100 / 40 = 2.5×. With four workers, the illustrative efficiency is 2.5 / 4 = 62.5%. These numbers are examples, not measurements from this project.

## 11.2 Fair comparison plan

Use identical models, observations, seeds where applicable, turn limits, and floating-point behavior. Disable graphics for performance runs. Warm up the program and run multiple repetitions. Record the CPU, GPU if any, thread/process counts, build type, input size, mean or median, and variability.

Compare two kinds of workload: a normal game with at most four active networks, and a larger batch of observations to explore throughput. Keep full-game timing separate from inference-only timing. Confirm correctness before comparing speed.

## 11.3 Results available so far

The user’s MPI verification run completed 300 turns and reported that MPI actions matched sequential actions on every turn of that run. Snakes 0 and 2 were dead; snakes 1 and 3 were alive, with scores 1, 1, 1, and 4 respectively. This demonstrates agreement for that one seeded game, including turns after snakes died.

That run was made with `--verify`, which performs extra sequential calculations. Its reported timing is not a fair MPI speedup result. The project does not yet have a completed, repeated, like-for-like four-mode benchmark or verified CUDA timing. No speedup should be invented.

# 12. Tests and evidence

| Test | Purpose | Latest known result |
| --- | --- | --- |
| Model parity | Compare features, Q-values and actions with 70 Python fixtures | Passed on CPU |
| Game rules | Compare 14 notebook-generated scenarios, including tails and collisions | Passed |
| OpenMP parity | Compare OpenMP and sequential inference on the fixture observations | Passed |
| MPI game parity | Compare MPI and sequential actions during one seeded game | Passed |
| Online learning | Check update behavior, reverse-action exclusion and progress saving | Passed |
| CUDA parity | Compare both CUDA paths against Python and CPU cases on a GPU | Implemented as a test; not yet run on a CUDA GPU |

These tests cover important behavior but are not exhaustive. In particular, the game engine has not been proved equivalent to the notebook for every possible state. The C++ and Python random-number generators differ, so the same numeric seed does not guarantee the same food sequence across languages.

# 13. Files and how they fit together

| File or folder | Purpose |
| --- | --- |
| `Four_Snake_DQN_Training.ipynb` | Original Python environment, training, evaluation and export |
| `snake_cpp_models/manifest.json` | Model structure, feature order, action order and export metadata |
| `snake_cpp_models/snake_*_weights.json` | Four exported networks’ weights and biases |
| `snake_cpp_models/parity_tests.json` | Python-generated observations and expected values |
| `src/model.cpp`, `src/model.hpp` | Feature encoding, model loading and CPU inference |
| `src/game.cpp`, `src/game.hpp` | Shared game state and simultaneous movement rules |
| `src/main.cpp` | Headless sequential and OpenMP execution |
| `src/mpi_main.cpp` | Four-process MPI execution |
| `src/cuda_benchmark.cu` | Optional unfused/fused CUDA inference benchmark |
| `src/gui.cpp` | Lightweight Windows game interface and neural activity view |
| `src/learning.cpp` | Optional experimental online bias adjustments |
| `tests/game_fixtures.json` | Game-rule examples produced from the notebook |
| `scripts/plot_cuda.py` | Plotting measured CUDA benchmark CSV files |
| `CMakeLists.txt`, `README.md` | Build configuration and practical instructions |

The CUDA comparison code should be compiled and tested on a real CUDA device before it is represented as a completed GPU implementation.

# 14. Running the project

In the VS Code terminal, use Command Prompt and initialize the installed Visual Studio build environment:

```bat
cd /d "D:\Project Neuro Snake"
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Run the graphical version or the headless CPU modes:

```bat
build\snake_gui.exe
build\snake_game.exe snake_cpp_models sequential
build\snake_game.exe snake_cpp_models openmp 4
```

MPI uses the separately configured `build-mpi` directory. After installing Microsoft MPI and opening a new terminal:

```bat
mpiexec -n 4 build-mpi\snake_mpi.exe snake_cpp_models --verify
```

See the project README for building MPI and for the optional CUDA/Google Colab workflow. A CUDA-enabled build needs the toolkit and a compatible NVIDIA GPU; the default CPU build does not.

# 15. Limitations and future work

1. **CUDA validation:** compile and run both CUDA kernels on a compatible GPU, fix any issues found, and verify the full parity suite. Only then report measured GPU numbers.

2. **CUDA and MPI visualization:** the current Windows interface supports sequential and OpenMP; MPI and CUDA are not connected to it.

3. **Fair performance study:** collect repeated, comparable CPU, OpenMP, MPI and CUDA measurements; export real CSV data and graphs. Avoid comparing MPI `--verify` timing with a normal sequential run.

4. **Larger and more varied workloads:** use batches of diverse observations rather than only repetitions of the supplied fixtures.

5. **Game equivalence:** expand the notebook-to-C++ rule tests and test more combinations of collisions and terminal states.

6. **Learning evaluation:** compare the optional learned adjustments with the unchanged baseline over many seeds. Full online DQN would need a more complete training design, replay, targets, and evaluation; it must not overwrite the original exports.

7. **Hardware and portability:** MPI can run locally, but a single laptop does not demonstrate a multi-machine cluster. The current graphical frontend uses Windows APIs.

# 16. Viva questions and short answers

**Why can the inference be parallelized?** Each snake’s network reads its own observation from the same game snapshot, and its calculation does not depend on the other snakes’ current-turn results.

**Why wait for all actions?** Collision outcomes depend on all proposed moves. Updating the board before other snakes choose would change the game rules.

**What is the difference between OpenMP and MPI here?** OpenMP uses threads sharing one process’s memory. MPI uses separate processes that exchange observation and action messages.

**What happens when a snake dies in MPI?** Its rank still participates in the collective calls with a dead status until rank 0 sends the common stop signal.

**What is kernel fusion?** Combining several GPU operations into one kernel, so intermediate values can remain in shared memory and fewer kernel launches are needed.

**Is CUDA automatically faster?** No. The models are small, and transfer, launch and synchronization overhead can outweigh parallel computation.

**Does Learning: ON retrain the whole network?** No. It updates a separate set of four output-bias adjustments per snake. The original network weights remain unchanged.

**Are the CPU and Python programs proven identical?** No. Supplied parity cases and notebook-derived game scenarios pass, but they do not cover every possible state.

**What is the main result so far?** The project has a working C++ sequential baseline, OpenMP and MPI implementations whose tested decisions agree, plus an optional CUDA benchmark awaiting real GPU validation.