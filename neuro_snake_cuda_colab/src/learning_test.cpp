#include "learning.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
void check(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
int main(int argc, char** argv) {
 try {
  if (argc != 2) throw std::runtime_error("Expected test output directory");
  OnlineLearner learner; learner.rng.seed(123); learner.epsilon = 1.0f;
  const std::array<int,4> reverse{1,0,3,2}; const std::array<float,4> q{1,2,3,4};
  for (int direction = 0; direction < 4; ++direction)
   for (int i = 0; i < 100; ++i) check(learner.action(0,q,direction,reverse) != reverse[direction], "exploration chose reverse");
  learner.update(0, 3, 4.0f, 10.0f, 100.0f, true);
  check(std::abs(learner.adjustment[0][3] - 0.012f) < 0.000001f, "terminal update incorrect");
  check(learner.adjustment[1][3] == 0.0f, "updated wrong snake");
  learner.update(0, 0, 1.0f, 0.0f, 2.0f, false);
  check(std::abs(learner.adjustment[0][0] - 0.00196f) < 0.000001f, "bootstrap update incorrect");
  auto path = (std::filesystem::path(argv[1]) / "learning_test" / "progress.txt").string();
  learner.save(path); OnlineLearner loaded; loaded.load(path);
  check(loaded.updates == learner.updates && loaded.adjustment == learner.adjustment, "progress did not round-trip");
  std::filesystem::remove(path); std::filesystem::remove(std::filesystem::path(path).parent_path());
  std::cout << "Online learning checks passed\n"; return 0;
 } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
