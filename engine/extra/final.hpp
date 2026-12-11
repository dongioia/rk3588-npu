// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "views.hpp"
#include <vector>
namespace r05last {
using Spans=std::vector<r05partial::Span>;
using Reduce=int(*)(void*,const Spans&,bool);
bool active();
bool check_all();
using MultiReduce=int(*)(void*,const std::vector<const Spans*>&,bool);
int read_all(const std::vector<const int16_t*>&,MultiReduce,void*);
int read_first(const int16_t*,Reduce,void*);
int read(const int16_t*,Reduce,void*);
inline const int16_t* tile(const Spans& spans,size_t offset,size_t size){
    for(const auto& s:spans){
        if(offset>=s.start && offset-s.start<s.size && size<=s.size-(offset-s.start))
            return s.data+(offset-s.start);
    }
    throw std::runtime_error("R05 final tile outside synchronized output");
}
}
