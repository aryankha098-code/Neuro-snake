#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
using Point=std::pair<int,int>;
static Point point(const Json& j){return {j.at(0).integer(),j.at(1).integer()};}
Models::Models(const std::string& dir){
 auto manifest=read_json(dir+"/manifest.json");
 const char* features[]={"direction_UP","direction_DOWN","direction_LEFT","direction_RIGHT","danger_UP","danger_DOWN","danger_LEFT","danger_RIGHT","food_dx","food_dy","wall_UP","wall_DOWN","wall_LEFT","wall_RIGHT","free_ray_UP","free_ray_DOWN","free_ray_LEFT","free_ray_RIGHT","opponent_0_alive","opponent_0_dx","opponent_0_dy","opponent_1_alive","opponent_1_dx","opponent_1_dy","opponent_2_alive","opponent_2_dx","opponent_2_dy"};
 if(manifest.at("feature_names").array.size()!=27) throw std::runtime_error("Unexpected feature count");
 for(int i=0;i<27;++i) if(manifest.at("feature_names").at(i).string!=features[i]) throw std::runtime_error("Unsupported feature ordering");
 const int sizes[]={27,64,32,4}; const char* acts[]={"relu","relu","linear"}; const char* actions[]={"UP","DOWN","LEFT","RIGHT"};
 if(manifest.at("format_version").integer()!=1 || manifest.at("grid_size").integer()!=40 || manifest.at("input_dim").integer()!=27 || manifest.at("weight_layout").string!="kernel[input_index][output_index], bias[output_index]" || manifest.at("agents").array.size()!=4) throw std::runtime_error("Unsupported manifest");
 for(int i=0;i<4;++i){if(manifest.at("layer_sizes").at(i).integer()!=sizes[i] || manifest.at("action_order").at(i).string!=actions[i])throw std::runtime_error("Unexpected manifest architecture or actions"); reverse[i]=manifest.at("reverse_action").at(i).integer(); if(reverse[i] != (i ^ 1)) throw std::runtime_error("Unexpected reverse actions"); }
 for(int i=0;i<3;++i)if(manifest.at("activations").at(i).string!=acts[i])throw std::runtime_error("Unexpected activation");
 std::array<bool,4> seen{};
 for(const auto& agent:manifest.at("agents").array){int id=agent.at("snake_id").integer();if(id<0||id>=4||seen[id])throw std::runtime_error("Invalid agent id");seen[id]=true;auto w=read_json(dir+"/"+agent.at("weights").string);if(w.at("snake_id").integer()!=id||w.at("layers").array.size()!=3)throw std::runtime_error("Invalid weights");
  for(int k=0;k<3;++k){auto& l=models[id].layers[k];const auto& src=w.at("layers").at(k);l.inputs=sizes[k];l.outputs=sizes[k+1];l.relu=k<2;if(src.at("activation").string!=acts[k]||src.at("kernel").array.size()!=size_t(l.inputs)||src.at("bias").array.size()!=size_t(l.outputs))throw std::runtime_error("Invalid layer");for(const auto& row:src.at("kernel").array){if(row.array.size()!=size_t(l.outputs))throw std::runtime_error("Invalid kernel row");for(const auto& x:row.array)l.weights.push_back(float(x.number));}for(const auto& b:src.at("bias").array)l.bias.push_back(float(b.number));}
 }
}
Trace Model::trace(const Features& f) const {
 Trace t; t.input=f;
 auto dense=[](const Layer& l,const float* input,float* output){ for(int j=0;j<l.outputs;++j){float sum=l.bias[j];for(int i=0;i<l.inputs;++i)sum+=input[i]*l.weights[i*l.outputs+j];output[j]=l.relu?std::max(0.0f,sum):sum;} };
 dense(layers[0],f.data(),t.hidden1.data()); dense(layers[1],t.hidden1.data(),t.hidden2.data()); dense(layers[2],t.hidden2.data(),t.q.data()); return t;
}
std::array<float,4> Model::forward(const Features& f) const { return trace(f).q; }

int choose_action(const std::array<float,4>& q,int direction,const std::array<int,4>& reverse){if(direction<0||direction>3)throw std::runtime_error("Invalid direction");int best=-1;for(int a=0;a<4;++a)if(a!=reverse[direction]&&(best<0||q[a]>q[best]))best=a;return best;}
Features encode(const Json& o){Features f{};if(!o.at("alive").boolean)return f;int n=o.at("grid_size").integer();if(n<2)throw std::runtime_error("Invalid grid");float scale=float(n-1);auto [x,y]=point(o.at("head"));int direction=o.at("direction").integer();if(direction<0||direction>3)throw std::runtime_error("Invalid direction");f[direction]=1;std::set<Point> occupied;auto& body=o.at("body").array;for(size_t i=1;i<body.size();++i)occupied.insert(point(body[i]));auto others=o.at("other_snakes").array;std::sort(others.begin(),others.end(),[](const Json&a,const Json&b){return a.at("id").integer()<b.at("id").integer();});if(others.size()!=3)throw std::runtime_error("Expected three opponents");for(auto& other:others)if(other.at("alive").boolean)for(auto& p:other.at("body").array)occupied.insert(point(p));const int dx[]={0,0,-1,1},dy[]={1,-1,0,0};for(int a=0;a<4;++a){int nx=x+dx[a],ny=y+dy[a],count=0;while(nx>=0&&nx<n&&ny>=0&&ny<n&&!occupied.count({nx,ny})){++count;nx+=dx[a];ny+=dy[a];}f[4+a]=count==0?1.f:0.f;f[14+a]=count/scale;}if(o.at("food").kind!=Json::Null){auto [fx,fy]=point(o.at("food"));f[8]=(fx-x)/scale;f[9]=(fy-y)/scale;}f[10]=(n-1-y)/scale;f[11]=y/scale;f[12]=x/scale;f[13]=(n-1-x)/scale;for(int i=0;i<3;++i)if(others[i].at("alive").boolean){auto [ox,oy]=point(others[i].at("head"));f[18+3*i]=1;f[19+3*i]=(ox-x)/scale;f[20+3*i]=(oy-y)/scale;}return f;}

