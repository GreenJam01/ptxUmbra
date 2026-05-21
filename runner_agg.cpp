#include <cuda.h>
#include <iostream>
#include <vector>

#define CHECK_CUDA(call) \
    do { \
        CUresult res = call; \
        if (res != CUDA_SUCCESS) { \
            const char* msg; \
            cuGetErrorString(res, &msg); \
            std::cerr << "CUDA Error: " << msg << std::endl; \
            exit(1); \
        } \
    } while(0)

int main() {
    CHECK_CUDA(cuInit(0));
    CUdevice device;
    CHECK_CUDA(cuDeviceGet(&device, 0));
    CUcontext context;
    CHECK_CUDA(cuCtxCreate(&context, 0, device));

    CUmodule module;
    CHECK_CUDA(cuModuleLoad(&module, "agg.ptx"));

    CUfunction function;
    CHECK_CUDA(cuModuleGetFunction(&function, module, "agg_query"));

    int64_t num_rows = 8;
    // Data: orders table
    std::vector<int64_t> h_in_cid = {101, 102, 101, 103, 102, 101, 104, 103};
    std::vector<int64_t> h_in_amt = {50,  20,  30,  100, 40,  10,  200, 50};
    
    // hash table: 16 buckets * 2 int64_t (key, value)
    int64_t ht_size = 16 * 2;
    std::vector<int64_t> h_ht(ht_size, 0);

    CUdeviceptr d_in_cid, d_in_amt, d_ht;
    CHECK_CUDA(cuMemAlloc(&d_in_cid, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_in_amt, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_ht, ht_size * sizeof(int64_t)));

    CHECK_CUDA(cuMemsetD8(d_ht, 0, ht_size * sizeof(int64_t)));

    CHECK_CUDA(cuMemcpyHtoD(d_in_cid, h_in_cid.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_in_amt, h_in_amt.data(), num_rows * sizeof(int64_t)));

    void* args[] = { &d_in_cid, &d_in_amt, &num_rows, &d_ht };

    CHECK_CUDA(cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, args, 0));
    CHECK_CUDA(cuCtxSynchronize());

    CHECK_CUDA(cuMemcpyDtoH(h_ht.data(), d_ht, ht_size * sizeof(int64_t)));

    std::cout << "Query: SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id" << std::endl;
    std::cout << "Aggregation Results (Global Hash Table):" << std::endl;
    for (int i = 0; i < 16; ++i) {
        int64_t key = h_ht[i * 2];
        int64_t sum = h_ht[i * 2 + 1];
        if (sum > 0) {
            std::cout << "Customer " << key << " -> Total Amount: " << sum << std::endl;
        }
    }

    cuMemFree(d_in_cid); cuMemFree(d_in_amt); cuMemFree(d_ht);
    cuCtxDestroy(context);
    return 0;
}
