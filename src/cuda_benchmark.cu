#include "model.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

// A single copy of all four immutable models, in the exported input-major layout.
struct PackedModel { float w1[27*64], b1[64], w2[64*32], b2[32], w3[32*4], b3[4]; };
static void check(cudaError_t result, const char* expression) {
    if (result != cudaSuccess) throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(result));
}
#define CUDA(expr) check((expr), #expr)

// Unfused reference: each layer stores its activations to GPU global memory.
// One block owns an observation; each active thread computes one output neuron.
__global__ void dense1(const float* input, const int* ids, const PackedModel* models, float* hidden) {
    int row=blockIdx.x, j=threadIdx.x;
    if(j<64) { const auto& m=models[ids[row]]; float sum=m.b1[j];
        for(int i=0;i<27;++i) sum += input[row*27+i]*m.w1[i*64+j];
        hidden[row*64+j]=fmaxf(sum,0.0f); }
}
__global__ void dense2(const float* hidden, const int* ids, const PackedModel* models, float* output) {
    int row=blockIdx.x, j=threadIdx.x;
    if(j<32) { const auto& m=models[ids[row]]; float sum=m.b2[j];
        for(int i=0;i<64;++i) sum += hidden[row*64+i]*m.w2[i*32+j];
        output[row*32+j]=fmaxf(sum,0.0f); }
}
__global__ void dense3(const float* hidden, const int* ids, const PackedModel* models, float* output) {
    int row=blockIdx.x, j=threadIdx.x;
    if(j<4) { const auto& m=models[ids[row]]; float sum=m.b3[j];
        for(int i=0;i<32;++i) sum += hidden[row*32+i]*m.w3[i*4+j];
        output[row*4+j]=sum; }
}
// Fused: all three layers execute in one block. Shared memory avoids writing
// intermediate activations to global memory. Both barriers include all 64 threads.
__global__ void fused(const float* input, const int* ids, const PackedModel* models, float* output) {
    int row=blockIdx.x, j=threadIdx.x; const auto& m=models[ids[row]];
    __shared__ float h1[64], h2[32];
    float sum=m.b1[j]; for(int i=0;i<27;++i) sum+=input[row*27+i]*m.w1[i*64+j];
    h1[j]=fmaxf(sum,0.0f); __syncthreads();
    if(j<32){ sum=m.b2[j]; for(int i=0;i<64;++i) sum+=h1[i]*m.w2[i*32+j]; h2[j]=fmaxf(sum,0.0f); }
    __syncthreads();
    if(j<4){ sum=m.b3[j]; for(int i=0;i<32;++i) sum+=h2[i]*m.w3[i*4+j]; output[row*4+j]=sum; }
}

struct Sample { Features features; int id, direction, action; std::array<float,4> expected; };
static std::vector<Sample> load_cases(const std::string& directory) {
    auto cases=read_json(directory+"/parity_tests.json"); std::vector<Sample> out;
    for(const auto& c:cases.array){ Sample s{}; s.features=encode(c.at("observation")); s.id=c.at("snake_id").integer();
        s.direction=c.at("observation").at("direction").integer(); s.action=c.at("expected_action").integer();
        if(s.id<0||s.id>=4||s.direction<0||s.direction>=4) throw std::runtime_error("Invalid fixture ID or direction");
        for(int j=0;j<27;++j) if(std::abs(s.features[j]-float(c.at("input").at(j).number))>1e-6f) throw std::runtime_error("Feature parity failed");
        for(int j=0;j<4;++j) s.expected[j]=float(c.at("expected_q_values").at(j).number);
        out.push_back(s);
    }
    if(out.empty()) throw std::runtime_error("No parity cases"); return out;
}
static bool close(float a, float b) { return std::isfinite(a) && std::abs(a-b)<=1e-4f+1e-4f*std::abs(b); }
static PackedModel pack(const Model& m){
    PackedModel p{}; const auto& a=m.layers;
    std::copy(a[0].weights.begin(),a[0].weights.end(),p.w1); std::copy(a[0].bias.begin(),a[0].bias.end(),p.b1);
    std::copy(a[1].weights.begin(),a[1].weights.end(),p.w2); std::copy(a[1].bias.begin(),a[1].bias.end(),p.b2);
    std::copy(a[2].weights.begin(),a[2].weights.end(),p.w3); std::copy(a[2].bias.begin(),a[2].bias.end(),p.b3); return p;
}
struct Timings { double h2d=0,kernel=0,d2h=0,wall=0; };
class Runner {
    size_t capacity; float *input=nullptr,*h1=nullptr,*h2=nullptr,*output=nullptr;
    int* ids=nullptr; PackedModel* models=nullptr;
    float *host_input=nullptr,*host_output=nullptr; int* host_ids=nullptr;
    cudaEvent_t e0{},e1{},e2{},e3{};
public:
    Runner(size_t n,const Models& source):capacity(n){
        std::array<PackedModel,4> p; for(int i=0;i<4;++i)p[i]=pack(source.models[i]);
        CUDA(cudaMalloc(&input,n*27*sizeof(float))); CUDA(cudaMalloc(&ids,n*sizeof(int)));
        CUDA(cudaMalloc(&h1,n*64*sizeof(float))); CUDA(cudaMalloc(&h2,n*32*sizeof(float)));
        CUDA(cudaMalloc(&output,n*4*sizeof(float))); CUDA(cudaMalloc(&models,sizeof(p)));
        CUDA(cudaMallocHost(&host_input,n*27*sizeof(float))); CUDA(cudaMallocHost(&host_ids,n*sizeof(int)));
        CUDA(cudaMallocHost(&host_output,n*4*sizeof(float)));
        CUDA(cudaMemcpy(models,p.data(),sizeof(p),cudaMemcpyHostToDevice));
        CUDA(cudaEventCreate(&e0)); CUDA(cudaEventCreate(&e1)); CUDA(cudaEventCreate(&e2)); CUDA(cudaEventCreate(&e3));
    }
    ~Runner(){ cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
        cudaFree(input);cudaFree(ids);cudaFree(h1);cudaFree(h2);cudaFree(output);cudaFree(models);
        cudaFreeHost(host_input);cudaFreeHost(host_ids);cudaFreeHost(host_output); }
    Runner(const Runner&)=delete; Runner& operator=(const Runner&)=delete;
    Timings run(const std::vector<Sample>& rows,bool fusion) {
        size_t n=rows.size(); if(n==0||n>capacity)throw std::runtime_error("Invalid batch size");
        auto wall0=std::chrono::steady_clock::now();
        for(size_t i=0;i<n;++i){std::memcpy(host_input+i*27,rows[i].features.data(),27*sizeof(float));host_ids[i]=rows[i].id;}
        CUDA(cudaEventRecord(e0));
        CUDA(cudaMemcpyAsync(input,host_input,n*27*sizeof(float),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpyAsync(ids,host_ids,n*sizeof(int),cudaMemcpyHostToDevice));
        CUDA(cudaEventRecord(e1));
        if(fusion) fused<<<static_cast<unsigned>(n),64>>>(input,ids,models,output);
        else { dense1<<<static_cast<unsigned>(n),64>>>(input,ids,models,h1);
               dense2<<<static_cast<unsigned>(n),64>>>(h1,ids,models,h2);
               dense3<<<static_cast<unsigned>(n),64>>>(h2,ids,models,output); }
        CUDA(cudaGetLastError()); CUDA(cudaEventRecord(e2));
        CUDA(cudaMemcpyAsync(host_output,output,n*4*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA(cudaEventRecord(e3)); CUDA(cudaEventSynchronize(e3));
        auto wall1=std::chrono::steady_clock::now(); float a,b,c;
        CUDA(cudaEventElapsedTime(&a,e0,e1)); CUDA(cudaEventElapsedTime(&b,e1,e2)); CUDA(cudaEventElapsedTime(&c,e2,e3));
        return {a,b,c,std::chrono::duration<double,std::milli>(wall1-wall0).count()};
    }
    std::array<float,4> result(size_t i) const {return {host_output[4*i],host_output[4*i+1],host_output[4*i+2],host_output[4*i+3]};}
};
static void verify(const std::vector<Sample>& rows,Runner& gpu,const Models& models,bool fusion){
    gpu.run(rows,fusion);
    for(size_t i=0;i<rows.size();++i){auto q=gpu.result(i);auto cpu=models.models[rows[i].id].forward(rows[i].features);
        for(int j=0;j<4;++j) if(!close(q[j],rows[i].expected[j])||!close(q[j],cpu[j]))
            throw std::runtime_error(std::string(fusion?"Fused":"Unfused")+" Q parity failed at case "+std::to_string(i));
        if(choose_action(q,rows[i].direction,models.reverse)!=rows[i].action) throw std::runtime_error("CUDA action parity failed at case "+std::to_string(i));
    }
}
static Timings measure(Runner& gpu,const std::vector<Sample>& rows,bool fusion,int warmups,int repeats){
    for(int i=0;i<warmups;++i)gpu.run(rows,fusion);
    Timings t{};for(int i=0;i<repeats;++i){auto x=gpu.run(rows,fusion);t.h2d+=x.h2d;t.kernel+=x.kernel;t.d2h+=x.d2h;t.wall+=x.wall;}
    t.h2d/=repeats;t.kernel/=repeats;t.d2h/=repeats;t.wall/=repeats;return t;
}
int main(int argc,char** argv){try{
    if(argc<2||argc>6)throw std::runtime_error("Usage: cuda_benchmark MODEL_DIR [BATCH=4096] [REPEATS=50] [WARMUPS=5] [OUTPUT_CSV]");
    const std::string dir=argv[1]; int batch=argc>2?std::stoi(argv[2]):4096, repeats=argc>3?std::stoi(argv[3]):50, warmups=argc>4?std::stoi(argv[4]):5;
    if(batch<1||batch>1000000||repeats<1||repeats>100000||warmups<0||warmups>100000)throw std::runtime_error("Invalid batch, repeat or warmup count");
    int count=0; cudaError_t device_status=cudaGetDeviceCount(&count);
    if(device_status==cudaErrorNoDevice || device_status==cudaErrorInsufficientDriver || (device_status==cudaSuccess && count==0)){
        std::cerr<<"No usable CUDA GPU/driver; CUDA test skipped.\n"; return 77;
    }
    CUDA(device_status);
    int device=0;CUDA(cudaGetDevice(&device));cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,device));
    if(batch>prop.maxGridSize[0])throw std::runtime_error("Batch exceeds device grid limit");
    Models models(dir); auto cases=load_cases(dir); Runner runner(std::max<size_t>(batch,cases.size()),models);
    verify(cases,runner,models,false);verify(cases,runner,models,true);
    std::cout<<"PASS: "<<cases.size()<<" Python feature/Q/action fixtures, both CUDA paths\nGPU: "<<prop.name<<"\n";
    std::vector<Sample> rows;rows.reserve(batch);for(int i=0;i<batch;++i)rows.push_back(cases[i%cases.size()]);
    std::vector<std::array<float,4>> cpu(batch);
    for(int j=0;j<warmups;++j)for(int i=0;i<batch;++i)cpu[i]=models.models[rows[i].id].forward(rows[i].features);
    auto start=std::chrono::steady_clock::now();
    for(int j=0;j<repeats;++j)for(int i=0;i<batch;++i){cpu[i]=models.models[rows[i].id].forward(rows[i].features);}
    double cpu_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/repeats;
    auto normal=measure(runner,rows,false,warmups,repeats); auto fast=measure(runner,rows,true,warmups,repeats);
    std::cout<<std::fixed<<std::setprecision(4)<<"Batch: "<<batch<<"; mean CPU forward ms: "<<cpu_ms<<"\n";
    auto report=[&](const char* name,const Timings& t){std::cout<<name<<": H2D "<<t.h2d<<" ms; kernel "<<t.kernel<<" ms; D2H "<<t.d2h<<" ms; host wall "<<t.wall<<" ms; CPU/wall speedup "<<cpu_ms/t.wall<<"x\n";};
    report("unfused",normal);report("fused",fast);
    std::cout<<"Fusion speedup: kernel "<<normal.kernel/fast.kernel<<"x; host wall "<<normal.wall/fast.wall<<"x\n";
    if(argc>5){std::ofstream out(argv[5]);if(!out)throw std::runtime_error("Cannot open CSV output");
        out<<"mode,batch,repeats,warmups,cpu_forward_ms,h2d_ms,kernel_ms,d2h_ms,gpu_wall_ms,cpu_wall_speedup,unfused_kernel_speedup,unfused_wall_speedup\n";
        for(auto item:{std::make_pair("unfused",normal),std::make_pair("fused",fast)}) {const auto& t=item.second;out<<item.first<<','<<batch<<','<<repeats<<','<<warmups<<','<<std::setprecision(9)<<cpu_ms<<','<<t.h2d<<','<<t.kernel<<','<<t.d2h<<','<<t.wall<<','<<cpu_ms/t.wall<<','<<normal.kernel/t.kernel<<','<<normal.wall/t.wall<<'\n';}
        if(!out)throw std::runtime_error("Failed writing CSV output"); }
    volatile float sink = cpu.front()[0] + cpu.back()[0]; (void)sink;return 0;
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
