/*!
 * \file bit_plane_transform_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _BITPLANETRANSFORM_TILING_DATA_H_
#define _BITPLANETRANSFORM_TILING_DATA_H_

struct BitPlaneTransformTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
