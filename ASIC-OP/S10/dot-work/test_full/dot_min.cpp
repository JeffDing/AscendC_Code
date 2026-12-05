#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_dot.h"
#include <cstdio>
#include <cstring>
int main() {
    check0: ;
    int rc = aclInit(nullptr);
    printf("aclInit rc=%d\n", rc);
    rc = aclrtSetDevice(0);
    printf("aclrtSetDevice rc=%d\n", rc);
    aclrtStream stream;
    rc = aclrtCreateStream(&stream);
    printf("aclrtCreateStream rc=%d\n", rc);
    int32_t ho[1] = {0};
    int32_t h1[4] = {5};
    int32_t h2[4] = {7};
    void *d1, *d2, *doo;
    aclrtMalloc(&d1, 16, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d2, 16, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&doo, 16, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(d1, 16, h1, 16, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d2, 16, h2, 16, ACL_MEMCPY_HOST_TO_DEVICE);
    int64_t dims[1] = {1}, strides[1] = {1};
    aclTensor* t1 = aclCreateTensor(dims, 1, ACL_INT32, strides, 0, ACL_FORMAT_ND, dims, 1, d1);
    aclTensor* t2 = aclCreateTensor(dims, 1, ACL_INT32, strides, 0, ACL_FORMAT_ND, dims, 1, d2);
    aclTensor* to = aclCreateTensor(dims, 1, ACL_INT32, strides, 0, ACL_FORMAT_ND, dims, 1, doo);
    printf("tensors created: %p %p %p\n", t1, t2, to);
    uint64_t ws_size = 0;
    aclOpExecutor* ex = nullptr;
    rc = aclnnDotGetWorkspaceSize(t1, t2, to, &ws_size, &ex);
    printf("GetWorkspaceSize rc=%d ws=%lu ex=%p\n", rc, ws_size, ex);
    if (rc) return 1;
    void* ws = nullptr;
    if (ws_size) aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST);
    printf("user ws ptr=%p size=%lu\n", ws, ws_size);
    rc = aclnnDot(ws, ws_size, ex, stream);
    printf("aclnnDot rc=%d\n", rc);
    if (rc) return 1;
    rc = aclrtSynchronizeStream(stream);
    printf("sync rc=%d\n", rc);
    aclrtMemcpy(ho, 4, doo, 4, ACL_MEMCPY_DEVICE_TO_HOST);
    printf("y = %d (expect 35)\n", ho[0]);
    if (ws) {
        float hws[48] = {0};
        // kernel 用户区 = malloc 起始 + 16MB（kfc 保留区），即 GetUserWorkspace 返回处
        char* kws = (char*)ws + 16 * 1024 * 1024;
        aclrtMemcpy(hws, 192, kws, 192, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("kernel ws floats: %.1f %.1f %.1f %.1f ... %.1f %.1f\n",
            hws[0], hws[1], hws[2], hws[3], hws[46], hws[47]);
    }
    return 0;
}
