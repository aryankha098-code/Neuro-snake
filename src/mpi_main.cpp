#include "game.hpp"
#include <mpi.h>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

// Every rank participates in both collectives on every turn, including dead snakes.
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, count = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &count);
    if (count != 4) {
        if (rank == 0) std::cerr << "Run with exactly four MPI processes.\n";
        MPI_Finalize();
        return 1;
    }
    try {
        const std::string directory = argc > 1 ? argv[1] : "snake_cpp_models";
        const bool verify = argc > 2 && std::string(argv[2]) == "--verify";
        std::unique_ptr<Models> models;
        int loaded = 1;
        try { models = std::make_unique<Models>(directory); }
        catch (const std::exception& e) { std::cerr << "Rank " << rank << ": " << e.what() << '\n'; loaded = 0; }
        int all_loaded = 0;
        MPI_Allreduce(&loaded, &all_loaded, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!all_loaded) { MPI_Finalize(); return 1; }

        Game game(42); // Only rank 0 reads and updates the authoritative game.
        constexpr int packet_size = 28; // 27 features and direction; -1 dead, -2 stop.
        std::array<float, 4 * packet_size> packets{};
        std::array<float, packet_size> packet{};
        std::array<int, 4> actions{};
        int turns = 0;
        double communication = 0, inference = 0;
        auto begin = std::chrono::steady_clock::now();
        while (true) {
            if (rank == 0) {
                for (int i = 0; i < 4; ++i) {
                    float* destination = packets.data() + i * packet_size;
                    if (game.over || turns >= 300) destination[27] = -2;
                    else if (!game.snakes[i].alive) destination[27] = -1;
                    else {
                        Features features = encode(game.observation(i));
                        for (int j = 0; j < 27; ++j) destination[j] = features[j];
                        destination[27] = static_cast<float>(game.snakes[i].direction);
                    }
                }
            }
            auto transfer_start = std::chrono::steady_clock::now();
            MPI_Scatter(packets.data(), packet_size, MPI_FLOAT, packet.data(), packet_size, MPI_FLOAT, 0, MPI_COMM_WORLD);
            communication += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - transfer_start).count();
            int direction = static_cast<int>(packet[27]);
            if (direction == -2) break;
            int action = 0;
            auto infer_start = std::chrono::steady_clock::now();
            if (direction >= 0) {
                Features features{};
                for (int i = 0; i < 27; ++i) features[i] = packet[i];
                action = choose_action(models->models[rank].forward(features), direction, models->reverse);
            }
            inference += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - infer_start).count();
            transfer_start = std::chrono::steady_clock::now();
            MPI_Gather(&action, 1, MPI_INT, actions.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
            communication += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - transfer_start).count();
            if (rank == 0) {
                if (verify) {
                    for (int i = 0; i < 4; ++i) if (game.snakes[i].alive) {
                        auto features = encode(game.observation(i));
                        int expected = choose_action(models->models[i].forward(features), game.snakes[i].direction, models->reverse);
                        if (actions[i] != expected) throw std::runtime_error("MPI action differs from sequential action");
                    }
                }
                game.step(actions);
                ++turns;
            }
        }
        if (rank == 0) {
            std::cout << "mpi game: " << turns << " turns\n";
            for (int i = 0; i < 4; ++i) std::cout << "Snake " << i << " score=" << game.snakes[i].score << " alive=" << game.snakes[i].alive << '\n';
            std::cout << "Rank 0 inference ms: " << inference << "\nRank 0 collective wait/communication ms: " << communication
                      << "\nElapsed ms: " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() << '\n';
            if (verify) std::cout << "MPI actions matched sequential actions on every turn\n";
        }
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
