#pragma once
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
// Small JSON reader for the supplied numeric model files and fixtures.
struct Json {
 enum Kind { Null, Bool, Number, String, Array, Object } kind=Null;
 double number=0; bool boolean=false; std::string string; std::vector<Json> array; std::map<std::string,Json> object;
 const Json& at(const std::string& k) const { return object.at(k); }
 const Json& at(size_t i) const { return array.at(i); }
 int integer() const { return static_cast<int>(number); }
};
class JsonParser {
 std::string s; size_t p=0;
 void ws(){while(p<s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;}
 char take(){if(p>=s.size()) throw std::runtime_error("Unexpected end of JSON"); return s[p++];}
 std::string str(){if(take()!='"') throw std::runtime_error("Expected string"); std::string r; while(true){char c=take(); if(c=='"') return r; if(c=='\\'){c=take(); if(c=='n') c='\n'; else if(c=='r') c='\r'; else if(c=='t') c='\t'; else if(c!='"' && c!='\\' && c!='/') throw std::runtime_error("Unsupported JSON escape");} r+=c;}}
 Json value(){ws(); Json v; char c=s.at(p); if(c=='{'){++p;v.kind=Json::Object;ws();if(s.at(p)=='}'){++p;return v;} while(true){ws();auto k=str();ws();if(take()!=':')throw std::runtime_error("Expected colon"); if(!v.object.emplace(k,value()).second) throw std::runtime_error("Duplicate JSON key"); ws();char d=take();if(d=='}')break;if(d!=',')throw std::runtime_error("Expected comma");}return v;} if(c=='['){++p;v.kind=Json::Array;ws();if(s.at(p)==']'){++p;return v;}while(true){v.array.push_back(value());ws();char d=take();if(d==']')break;if(d!=',')throw std::runtime_error("Expected comma");}return v;} if(c=='"'){v.kind=Json::String;v.string=str();return v;} if(s.compare(p,4,"true")==0){p+=4;v.kind=Json::Bool;v.boolean=true;return v;} if(s.compare(p,5,"false")==0){p+=5;v.kind=Json::Bool;return v;} if(s.compare(p,4,"null")==0){p+=4;return v;} char* end=nullptr;v.number=std::strtod(s.c_str()+p,&end);if(end==s.c_str()+p)throw std::runtime_error("Invalid JSON value");p=static_cast<size_t>(end-s.c_str());v.kind=Json::Number;return v;}
public:
 explicit JsonParser(std::string text):s(std::move(text)){} Json parse(){auto v=value();ws();if(p!=s.size())throw std::runtime_error("Trailing JSON");return v;}
};
inline Json read_json(const std::string& path){std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("Cannot open "+path);return JsonParser(std::string(std::istreambuf_iterator<char>(in),{})).parse();}
