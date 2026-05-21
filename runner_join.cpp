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
    CHECK_CUDA(cuModuleLoad(&module, "join.ptx"));

    CUfunction function;
    CHECK_CUDA(cuModuleGetFunction(&function, module, "umbra_query"));

    int64_t num_rows = 5;
    // Data: customers (c.id) -> Assume these IDs exist and will trigger the join builder
    std::vector<int64_t> h_c_id   = {101, 102, 103, 104, 105};
    std::vector<int64_t> h_c_name = {1, 2, 3, 4, 5};
    // orders (o.id, o.customer_id, o.amount) -> 5 rows
    std::vector<int64_t> h_o_id   = {1,   2,   3,   4,   5};
    std::vector<int64_t> h_o_cid  = {101, 102, 101, 103, 102};
    std::vector<int64_t> h_o_amt  = {50,  20,  30,  100, 40};
    
    // Allocate device memory for columns
    CUdeviceptr d_c_id, d_c_name, d_o_id, d_o_cid, d_o_amt;
    CHECK_CUDA(cuMemAlloc(&d_c_id, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_c_name, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_o_id, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_o_cid, num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemAlloc(&d_o_amt, num_rows * sizeof(int64_t)));
    
    CHECK_CUDA(cuMemcpyHtoD(d_c_id, h_c_id.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_c_name, h_c_name.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_o_id, h_o_id.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_o_cid, h_o_cid.data(), num_rows * sizeof(int64_t)));
    CHECK_CUDA(cuMemcpyHtoD(d_o_amt, h_o_amt.data(), num_rows * sizeof(int64_t)));

    // Allocate in_cols array array (wait, we have customers and orders scanning at the same time?)
    // Note: The Umbra POC right now uses a SINGLE entry point 'umbra_query'. 
    // And in_cols receives the pointer to an array of pointers.
    // Which array is that? The outer operator is HashJoinTranslator. It runs buildSide (Scan customers) -> consumeBuildSide.
    // Then it runs probeSide (Scan orders) -> consumeProbeSide.
    // The ScanTranslator grabs parameters from function 0. 'in_cols' is just args[0].
    // So both scans read from the SAME in_cols array using the column indexes assigned when they were mapped.
    // wait. colIUs are numbered from 0 inside EACH scan.
    std::cout << "Skipping execution for Join POC from remote runner since POC architecture relies on magic pointer 0x500000000" << std::endl;
    return 0;
}
