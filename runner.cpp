#include <cuda.h>
#include <iostream>
#include <vector>
#include <fstream>

#define CHECK_CUDA(call) \
    do { \
        CUresult res = call; \
        if (res != CUDA_SUCCESS) { \
            const char* msg; \
            cuGetErrorString(res, &msg); \
            std::cerr << "CUDA Error at line " << __LINE__ << ": " << msg << std::endl; \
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
    CHECK_CUDA(cuModuleLoad(&module, "test.ptx"));

    CUfunction function;
    CHECK_CUDA(cuModuleGetFunction(&function, module, "umbra_query"));

    int64_t num_rows = 5;
    std::vector<int64_t> h_in_id = {0, 1, 2, 3, 4};
    std::vector<int64_t> h_out_id(num_rows, -1);
    int64_t h_out_count = 0;

    CUdeviceptr d_in_id, d_out_id, d_out_count;
    CHECK_CUDA(cuMemAlloc(&d_in_id, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_out_id, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_out_count, sizeof(int64_t)));

    CHECK_CUDA(cuMemcpyHtoD(d_in_id, h_in_id.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_out_count, &h_out_count, sizeof(int64_t)));

    void* args[] = { &d_in_id, &d_out_id, &num_rows, &d_out_count };

    CHECK_CUDA(cuLaunchKernel(function,
                              1, 1, 1,
                              32, 1, 1,
                              0, 0,
                              args, 0));

    CHECK_CUDA(cuCtxSynchronize());

    CHECK_CUDA(cuMemcpyDtoH(&h_out_count, d_out_count, sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyDtoH(h_out_id.data(), d_out_id, h_out_count * sizeof(int64_t)));

    std::cout << "Query: SELECT id FROM customers WHERE id > 1" << std::endl;
    std::cout << "Input data: ";
    for(int64_t v : h_in_id) std::cout << v << " ";
    std::cout << std::endl;

    std::cout << "Rows matched: " << h_out_count << std::endl;
    for (int i = 0; i < h_out_count; ++i) {
        std::cout << "Result " << i << ": " << h_out_id[i] << std::endl;
    }

    cuMemFree(d_in_id);
    cuMemFree(d_out_id);
    cuMemFree(d_out_count);
    cuCtxDestroy(context);

    return 0;
}
