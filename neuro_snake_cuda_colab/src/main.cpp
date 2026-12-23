#include "game.hpp"
#include <chrono>
#include <iostream>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
int main(int argc,char** argv){try{std::string mode=argc>2?argv[2]:"sequential";int threads=argc>3?std::stoi(argv[3]):4;if(threads<1)throw std::runtime_error("Thread count must be positive");if(mode!="sequential"&&mode!="openmp")throw std::runtime_error("Mode must be sequential or openmp");
#ifndef _OPENMP
if(mode=="openmp")throw std::runtime_error("OpenMP not available in this build");
#endif
Models models(argc>1?argv[1]:"snake_cpp_models");Game game(42);auto begin=std::chrono::steady_clock::now();double inference=0;int turns=0;while(!game.over&&turns<300){std::array<int,4> actions{};std::array<Features,4> features{};for(int i=0;i<4;++i)if(game.snakes[i].alive)features[i]=encode(game.observation(i));auto start=std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for if(mode == "openmp") num_threads(threads) schedule(static)
#endif
for(int i=0;i<4;++i)if(game.snakes[i].alive)actions[i]=choose_action(models.models[i].forward(features[i]),game.snakes[i].direction,models.reverse);
inference+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();game.step(actions);++turns;}std::cout<<mode<<" game: "<<turns<<" turns\n";for(int i=0;i<4;++i)std::cout<<"Snake "<<i<<" score="<<game.snakes[i].score<<" alive="<<game.snakes[i].alive<<"\n";std::cout<<"Inference ms: "<<inference<<"\nElapsed ms: "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()<<"\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
