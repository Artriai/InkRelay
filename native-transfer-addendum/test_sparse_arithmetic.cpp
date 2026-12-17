// Test harness for the actual upstream sample/label indexing arithmetic.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "sampling_math.hpp"
#include "projection/transfer.hpp"
extern "C" void probe_many(
   const float* rows, const float* cols, const std::uint8_t* ok,
   const std::int64_t* yy, const std::int64_t* xx, std::int64_t count,
   int ts_y,int ts_x,int s_y,int s_x,int out_y,int out_x,int label_y,int label_x,
   std::int64_t* result
){
    using namespace vcr;
    projection::RasterRequest r{};
    r.target_height=ts_y;r.target_width=ts_x;r.source_height=s_y;r.source_width=s_x;
    r.output_height=out_y;r.output_width=out_x;r.label_height=label_y;r.label_width=label_x;
    const std::int64_t shape[2]{ts_y,ts_x};
    for(std::int64_t j=0;j<count;++j){
        float q[2]{sampling::pixelCenter(yy[j],ts_y,out_y),sampling::pixelCenter(xx[j],ts_x,out_x)};
        bool all=true;
        sampling::clampedCorners<2>(shape,q,[&](std::size_t at,float){ all &= bool(ok[at]);});
        result[j]=-1;
        if(all)
            projection::label_index(sampling::clamped<2>(rows,shape,q), sampling::clamped<2>(cols,shape,q), r, result[j]);
    }
}

