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
    CHECK_CUDA(cuModuleLoad(&module, "auto.ptx"));

    CUfunction function;
    CHECK_CUDA(cuModuleGetFunction(&function, module, "umbra_query"));

    int64_t num_rows = 8;
    // Data: orders table
    std::vector<int64_t> h_col0_id  = {1,   2,   3,   4,   5,   6,   7,   8};
    std::vector<int64_t> h_col1_cid = {101, 102, 101, 103, 102, 101, 104, 103};
    std::vector<int64_t> h_col2_amt = {50,  20,  30,  100, 40,  10,  200, 50};
    
    // Allocate device memory for columns
    CUdeviceptr d_col0, d_col1, d_col2;
    CHECK_CUDA(cuMemAlloc(&d_col0, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_col1, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_col2, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_col0, h_col0_id.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_col1, h_col1_cid.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_col2, h_col2_amt.data(), num_rows * sizeof(int64_t)));

    // Allocate in_cols array
    std::vector<CUdeviceptr> h_in_cols = {d_col0, d_col1, d_col2};
    CUdeviceptr d_in_cols;
    CHECK_CUDA(cuMemAlloc(&d_in_cols, 3 * sizeof(CUdeviceptr)));
    CHECK_CUDA(cuMemcpyHtoD(d_in_cols, h_in_cols.data(), 3 * sizeof(CUdeviceptr)));

    // Allocate out_cols array
    CUdeviceptr d_out_col0;
    CHECK_CUDA(cuMemAlloc(&d_out_col0, num_rows * sizeof(int64_t))); // max size
    std::vector<CUdeviceptr> h_out_cols = {d_out_col0};
    CUdeviceptr d_out_cols;
    CHECK_CUDA(cuMemAlloc(&d_out_cols, 1 * sizeof(CUdeviceptr)));
    CHECK_CUDA(cuMemcpyHtoD(d_out_cols, h_out_cols.data(), 1 * sizeof(CUdeviceptr)));

    // Allocate out_count
    CUdeviceptr d_out_count;
    CHECK_CUDA(cuMemAlloc(&d_out_count, sizeof(int64_t)));
    CHECK_CUDA(cuMemsetD8(d_out_count, 0, sizeof(int64_t)));

    void* args[] = { &d_in_cols, &d_out_cols, &num_rows, &d_out_count };

    CHECK_CUDA(cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, args, 0));
    CHECK_CUDA(cuCtxSynchronize());

    int64_t h_out_count = 0;
    CHECK_CUDA(cuMemcpyDtoH(&h_out_count, d_out_count, sizeof(int64_t)));

    std::vector<int64_t> results(h_out_count);
    if (h_out_count > 0) {
        CHECK_CUDA(cuMemcpyDtoH(results.data(), d_out_col0, h_out_count * sizeof(int64_t)));
    }

    std::cout << "Query: SELECT customer_id FROM orders WHERE amount > 50" << std::endl;
    std::cout << "Output row count: " << h_out_count << std::endl;
    for (int i = 0; i < h_out_count; ++i) {
        std::cout << "  Row " << i << ": customer_id = " << results[i] << std::endl;
    }

    cuMemFree(d_col0); cuMemFree(d_col1); cuMemFree(d_col2); cuMemFree(d_in_cols);
    cuMemFree(d_out_col0); cuMemFree(d_out_cols); cuMemFree(d_out_count);
    cuCtxDestroy(context);
    return 0;
}
