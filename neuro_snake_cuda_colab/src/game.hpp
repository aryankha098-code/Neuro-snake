#pragma once
#include "model.hpp"
#include <array>
#include <optional>
#include <random>
#include <utility>
#include <vector>
using Cell=std::pair<int,int>;
struct Snake { std::vector<Cell> body; int direction=0,score=0; bool alive=true; };
class Game {
 std::mt19937 rng;
 void spawn_food();
public:
 std::array<Snake,4> snakes; std::optional<Cell> food; bool over=false;
 explicit Game(unsigned seed=1); void reset(unsigned seed); void step(const std::array<int,4>& actions); Json observation(int id) const;
};
