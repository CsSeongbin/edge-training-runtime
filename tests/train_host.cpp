#include "train.hpp"

#include <string_view>

int main(int argc,char** argv) {
    if(argc<2 || std::string_view(argv[1])!="train") return 2;
    return train_llama(argc-2,argv+2);
}
