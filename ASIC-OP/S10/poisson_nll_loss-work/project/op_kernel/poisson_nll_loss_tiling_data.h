/*!
 * \file poisson_nll_loss_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _POISSONNLLLOSS_TILING_DATA_H_
#define _POISSONNLLLOSS_TILING_DATA_H_

struct PoissonNllLossTilingData {
    int64_t totalNum = 0;       // 总元素数量
    int64_t blockFactor = 1;    // 每个核处理的元素数量
    int64_t ubFactor = 0;       // 每次 UB 循环处理的元素数量
    int64_t coreNum = 1;        // AIV 核数
    int64_t reductionMode = 2;  // 0=none 1=sum 2=mean
    int64_t logInput = 1;       // 1=log_input=true（input 已取对数）
    int64_t full = 0;           // 1=full=true（加 Stirling 项）
    float eps = 1e-8f;          // log_input=false 时防 log(0) 小常数
    float meanScale = 1.0f;     // mean 时 1/totalNum
};
#endif
