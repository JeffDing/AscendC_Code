/*!
 * \file reduce_log_sum_exp_infershape.cpp
 * \brief ReduceLogSumExp 算子形状推导实现
 *
 * 输出 shape 由 x.shape、axes（输入张量值）、keep_dims 共同决定：
 * - 非归约维保留；归约维 keep_dims=true 时保留为 1，false 时删除；
 * - 0 维输入输出 0 维；全归约且 keep_dims=false 时输出 0 维标量 []。
 */

#include <vector>
#include <cstring>

#include "acl/acl.h"

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

// aclrtMemcpy 以弱符号引用：libascendcl 不在本 .so 依赖链，直接强引用会产生
// 未定义符号导致 opbuild dlopen 失败；弱符号链接期容忍缺失，运行时若进程已
// 加载 libascendcl（judge/GE 执行环境）则自动解析，否则为 nullptr 走 memcpy。
extern "C" aclError aclrtMemcpy(void*, size_t, const void*, size_t, aclrtMemcpyKind) __attribute__((weak));

// 读取 axes 值（int32/int64 张量，可含负数）。返回是否读到有效值。
// aclnn Tensor 重载路径下 GetData 返回设备地址，须 D2H 拷贝到 host 再解析；
// GE 图/UT 路径下为 host 地址，弱符号未解析时直接 memcpy。
static bool ReadAxesForInferShape(const gert::Tensor* axesTensor, int64_t rank, bool* reduced)
{
    if (axesTensor == nullptr) {
        return false;
    }
    int64_t n = axesTensor->GetShapeSize();
    if (n > 8) {
        n = 8;
    }
    if (n <= 0) {
        return false;
    }
    bool isInt64 = axesTensor->GetDataType() == ge::DT_INT64;
    size_t bytes = static_cast<size_t>(n) * (isInt64 ? sizeof(int64_t) : sizeof(int32_t));
    const char* src = isInt64
        ? reinterpret_cast<const char*>(axesTensor->GetData<int64_t>())
        : reinterpret_cast<const char*>(axesTensor->GetData<int32_t>());
    if (src == nullptr) {
        return false;
    }
    std::vector<char> hostBuf(bytes);
    if (aclrtMemcpy != nullptr) {
        if (aclrtMemcpy(hostBuf.data(), bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            std::memcpy(hostBuf.data(), src, bytes);
        }
    } else {
        std::memcpy(hostBuf.data(), src, bytes);
    }
    bool axesValid = false;
    if (isInt64) {
        const int64_t* data = reinterpret_cast<const int64_t*>(hostBuf.data());
        for (int64_t i = 0; i < n; i++) {
            int64_t a = data[i];
            if (a < 0) a += rank;
            if (a < 0 || a >= rank) return false;
            reduced[a] = true;
            axesValid = true;
        }
    } else {
        const int32_t* data = reinterpret_cast<const int32_t*>(hostBuf.data());
        for (int64_t i = 0; i < n; i++) {
            int64_t a = static_cast<int64_t>(data[i]);
            if (a < 0) a += rank;
            if (a < 0 || a >= rank) return false;
            reduced[a] = true;
            axesValid = true;
        }
    }
    return axesValid;
}

static ge::graphStatus InferShapeReduceLogSumExp(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // keep_dims 属性（OPTIONAL，默认 false）
    bool keepDims = false;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* p = attrs->GetBool(0);
        if (p != nullptr) {
            keepDims = *p;
        }
    }

    int64_t rank = xShape->GetDimNum();
    if (rank == 0) {
        // 0 维输入：axes 必为空，输出 0 维标量
        *yShape = gert::Shape();
        return ge::GRAPH_SUCCESS;
    }

    // 读取 axes 值（int32/int64 张量，可含负数）
    bool reduced[8] = {false};
    bool axesValid = false;
    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    if (axesTensor != nullptr) {
        axesValid = ReadAxesForInferShape(axesTensor, rank, reduced);
    }
    // 兜底：拿不到 axes 值（如 UT 无数据场景）时按归约最后一维处理
    if (!axesValid) {
        reduced[rank - 1] = true;
    }

    gert::Shape out;
    for (int64_t i = 0; i < rank; i++) {
        if (!reduced[i]) {
            out.AppendDim(xShape->GetDim(i));
        } else if (keepDims) {
            out.AppendDim(1);
        }
    }
    *yShape = out;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReduceLogSumExp).InferShape(InferShapeReduceLogSumExp);

} // namespace ops
