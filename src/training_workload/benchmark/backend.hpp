#pragma once
#include "json.hpp"
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace bench {
using Json = nlohmann::json;
struct Route {
    std::string pu;        
    std::string kernel;    
     
     
    std::function<void()> execute;
};
struct Ready {
     
     
    std::vector<std::string> graph_ids;
     
    bool production_graphs_resident = false;
     
     
    std::map<std::string, uint64_t> resident_tensor_bytes;
};
class Backend {
public:
    virtual ~Backend() = default;
    virtual Ready prepare(const Json& manifest) = 0;
     
     
    virtual std::vector<Route> routes(const std::string& id, const Json& spec) = 0;
     
    virtual void release_fixtures() = 0;
    virtual std::string identity() const = 0;
};
}  
 
extern "C" bench::Backend* workload_backend_v1();
