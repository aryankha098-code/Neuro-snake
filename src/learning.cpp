#include "learning.hpp"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

std::array<float, 4> OnlineLearner::values(int snake, const std::array<float, 4>& q) const {
    auto result = q;
    for (int i = 0; i < 4; ++i) result[i] += adjustment.at(snake)[i];
    return result;
}
int OnlineLearner::action(int snake, const std::array<float, 4>& q, int direction, const std::array<int, 4>& reverse) {
    if (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < epsilon) {
        int valid[3], count = 0;
        for (int a = 0; a < 4; ++a) if (a != reverse.at(direction)) valid[count++] = a;
        return valid[std::uniform_int_distribution<int>(0, count - 1)(rng)];
    }
    return choose_action(values(snake, q), direction, reverse);
}
void OnlineLearner::update(int snake, int action, float q_before, float reward, float next_best, bool terminal) {
    constexpr float alpha = 0.002f, gamma = 0.99f;
    float target = reward + (terminal ? 0.0f : gamma * next_best);
    float error = std::clamp(target - q_before, -10.0f, 10.0f);
    auto& bias = adjustment.at(snake).at(action);
    bias = std::clamp(bias + alpha * error, -3.0f, 3.0f);
    ++updates;
}
void OnlineLearner::load(const std::string& path) {
    if (!std::filesystem::exists(path)) return;
    std::ifstream in(path); std::string header; unsigned long long saved_updates; std::array<std::array<float,4>,4> saved{};
    if (!(in >> header >> saved_updates) || header != "NEURO_SNAKE_ONLINE_BIAS_V1") throw std::runtime_error("Invalid learning progress file: " + path);
    for (auto& row : saved) for (auto& value : row)
        if (!(in >> value) || !std::isfinite(value) || std::abs(value) > 3.0f) throw std::runtime_error("Invalid learning progress file: " + path);
    std::string extra; if (in >> extra) throw std::runtime_error("Unexpected data in learning progress file: " + path);
    adjustment = saved; updates = saved_updates;
}
void OnlineLearner::save(const std::string& path) const {
    std::filesystem::path destination(path); std::filesystem::create_directories(destination.parent_path());
    const auto temporary = destination.string() + ".tmp";
    { std::ofstream out(temporary, std::ios::trunc); if (!out) throw std::runtime_error("Cannot save learning progress");
      out << "NEURO_SNAKE_ONLINE_BIAS_V1 " << updates << '\n' << std::setprecision(9);
      for (const auto& row : adjustment) { for (float x : row) out << x << ' '; out << '\n'; }
      out.flush(); if (!out) throw std::runtime_error("Cannot save learning progress"); }
#ifdef _WIN32
    // Replace only our own progress file; model exports are never touched.
    if (!MoveFileExA(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) throw std::runtime_error("Cannot replace learning progress file");
#else
    std::filesystem::rename(temporary, destination);
#endif
}
