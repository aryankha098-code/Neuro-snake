#pragma once
#include "model.hpp"
#include <array>
#include <random>
#include <string>

// Experimental semi-gradient Q-learning of a separate output-bias adjustment.
// The exported model weights are never changed.
class OnlineLearner {
public:
    std::array<std::array<float, 4>, 4> adjustment{};
    unsigned long long updates = 0;
    float epsilon = 0.10f;
    std::mt19937 rng{std::random_device{}()};
    std::array<float, 4> values(int snake, const std::array<float, 4>& q) const;
    int action(int snake, const std::array<float, 4>& q, int direction, const std::array<int, 4>& reverse);
    void update(int snake, int action, float q_before, float reward, float next_best, bool terminal);
    void load(const std::string& path);
    void save(const std::string& path) const;
};
