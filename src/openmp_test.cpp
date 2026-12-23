#include "model.hpp"
#include <array>
#include <iostream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
int main(int argc,char** argv){try{Models m(argv[1]);auto cases=read_json(std::string(argv[1])+"/parity_tests.json");std::vector<Features> inputs;std::vector<int> ids,dirs;for(auto& c:cases.array){inputs.push_back(encode(c.at("observation")));ids.push_back(c.at("snake_id").integer());dirs.push_back(c.at("observation").at("direction").integer());}std::vector<std::array<float,4>> sequential(inputs.size()),parallel(inputs.size());for(size_t i=0;i<inputs.size();++i)sequential[i]=m.models[ids[i]].forward(inputs[i]);
#pragma omp parallel for num_threads(4) schedule(static)
for(int i=0;i<static_cast<int>(inputs.size());++i)parallel[i]=m.models[ids[i]].forward(inputs[i]);for(size_t i=0;i<inputs.size();++i)if(sequential[i]!=parallel[i]||choose_action(sequential[i],dirs[i],m.reverse)!=choose_action(parallel[i],dirs[i],m.reverse))throw std::runtime_error("Parallel mismatch");std::cout<<"OpenMP and sequential agree for "<<inputs.size()<<" observations\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
