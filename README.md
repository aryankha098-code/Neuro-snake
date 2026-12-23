# Neuro Snake (work in progress)

This project loads the four exported models in `snake_cpp_models` without changing or retraining them. The current prototype contains the observation encoder, dense inference, a sequential game engine, OpenMP inference, and optional MPI inference. A lightweight Windows graphical interface supports sequential and OpenMP play. CUDA and the benchmark suite are not implemented yet.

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
