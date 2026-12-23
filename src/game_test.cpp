#include "game.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

static Cell cell(const Json& value) {
    return {value.at(0).integer(), value.at(1).integer()};
}
static void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
static void check_food(const Game& game, const Json& expected, bool respawned, const std::string& name) {
    if (!respawned || game.over) {
        check(game.food.has_value() == (expected.kind != Json::Null), name + ": food presence");
        if (game.food) check(*game.food == cell(expected), name + ": food position");
    } else {
        // Python and C++ use different random generators; both must choose an empty cell.
        check(game.food.has_value(), name + ": replacement food missing");
        check(game.food->first >= 0 && game.food->first < 40 && game.food->second >= 0 && game.food->second < 40, name + ": food outside grid");
        for (const auto& snake : game.snakes)
            check(std::find(snake.body.begin(), snake.body.end(), *game.food) == snake.body.end(), name + ": food on snake");
    }
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected fixture file path");
        auto fixtures = read_json(argv[1]);
        for (const auto& fixture : fixtures.array) {
            const auto name = fixture.at("name").string;
            const auto& initial = fixture.at("initial");
            const auto& expected = fixture.at("expected");
            Game game(1);
            game.over = initial.at("game_over").boolean;
            game.food = initial.at("food").kind == Json::Null ? std::optional<Cell>{} : cell(initial.at("food"));
            for (int i = 0; i < 4; ++i) {
                const auto& input = initial.at("snakes").at(i);
                auto& snake = game.snakes[i];
                snake.alive = input.at("alive").boolean;
                snake.direction = input.at("direction").integer();
                snake.score = input.at("score").integer();
                snake.body.clear();
                for (const auto& position : input.at("body").array) snake.body.push_back(cell(position));
            }
            std::array<int, 4> actions{};
            for (int i = 0; i < 4; ++i) actions[i] = fixture.at("actions").at(i).integer();
            game.step(actions);
            check(game.over == expected.at("game_over").boolean, name + ": game over");
            for (int i = 0; i < 4; ++i) {
                const auto& want = expected.at("snakes").at(i);
                const auto& actual = game.snakes[i];
                check(actual.alive == want.at("alive").boolean, name + ": alive snake " + std::to_string(i));
                check(actual.direction == want.at("direction").integer(), name + ": direction snake " + std::to_string(i));
                check(actual.score == want.at("score").integer(), name + ": score snake " + std::to_string(i));
                check(actual.body.size() == want.at("body").array.size(), name + ": body size snake " + std::to_string(i));
                for (size_t j = 0; j < actual.body.size(); ++j)
                    check(actual.body[j] == cell(want.at("body").at(j)), name + ": body position snake " + std::to_string(i));
            }
            check_food(game, expected.at("food"), fixture.at("food_respawned").boolean, name);
            if (game.over) {
                const auto snakes_before = game.snakes;
                game.step(actions);
                for (int i = 0; i < 4; ++i)
                    check(game.snakes[i].body == snakes_before[i].body && game.snakes[i].alive == snakes_before[i].alive, name + ": step after game over");
            }
            std::cout << "PASS " << name << '\n';
        }
        check(!fixtures.array.empty(), "No game fixtures");
        std::cout << fixtures.array.size() << " notebook game fixtures passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
