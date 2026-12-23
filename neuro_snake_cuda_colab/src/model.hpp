#pragma once
#include "json.hpp"
#include <array>
#include <string>
#include <vector>
using Features=std::array<float,27>;
struct Layer { int inputs, outputs; bool relu; std::vector<float> weights,bias; };
struct Trace { Features input{}; std::array<float,64> hidden1{}; std::array<float,32> hidden2{}; std::array<float,4> q{}; };
struct Model { std::array<Layer,3> layers; std::array<float,4> forward(const Features&) const; Trace trace(const Features&) const; };
struct Models { std::array<Model,4> models; std::array<int,4> reverse; explicit Models(const std::string& directory); };
Features encode(const Json& observation);
int choose_action(const std::array<float,4>& q,int direction,const std::array<int,4>& reverse);
