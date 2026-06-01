cmake_minimum_required(VERSION 3.16)
project(umbra-v0 CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable warnings to catch issues
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

set(ASMJIT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/asmjit)
file(GLOB ASMJIT_CORE_SRCS ${ASMJIT_ROOT}/asmjit/core/*.cpp)
file(GLOB ASMJIT_X86_SRCS  ${ASMJIT_ROOT}/asmjit/x86/*.cpp)
file(GLOB ASMJIT_ARM_SRCS  ${ASMJIT_ROOT}/asmjit/arm/*.cpp)
file(GLOB ASMJIT_SUP_SRCS  ${ASMJIT_ROOT}/asmjit/support/*.cpp)

set(CORE_SRCS
    src/ir/umbra_ir.cpp
    src/operators/scan_translator.cpp
    src/operators/select_translator.cpp
    src/operators/hash_join_translator.cpp
    src/operators/aggregate_translator.cpp
    src/backend/flying_start.cpp
    src/backend/llvm_ptx_backend.cpp
    src/sql/sql_lexer.cpp
    src/sql/sql_parser.cpp
    src/sql/sql_catalog.cpp
    src/sql/sql_planner.cpp
    src/sql/sql_runner.cpp
)

set(ASMJIT_ALL_SRCS
    ${ASMJIT_CORE_SRCS}
    ${ASMJIT_X86_SRCS}
    ${ASMJIT_ARM_SRCS}
    ${ASMJIT_SUP_SRCS}
)

add_executable(umbra
    src/main.cpp
    ${CORE_SRCS}
    ${ASMJIT_ALL_SRCS}
)

target_compile_definitions(umbra PRIVATE ASMJIT_STATIC)
target_include_directories(umbra PRIVATE src/ ${ASMJIT_ROOT})

# CUDA Driver API (optional — only links if found)
find_path(CUDA_INCLUDE_DIR cuda.h
    PATHS /usr/local/cuda/include /usr/cuda/include /usr/local/cuda-12/include
          /usr/local/cuda-11/include)
find_library(CUDA_DRIVER_LIB cuda
    PATHS /usr/local/cuda/lib64 /usr/cuda/lib64 /usr/lib/x86_64-linux-gnu
          /usr/local/cuda/lib /usr/lib64)

if(CUDA_INCLUDE_DIR AND CUDA_DRIVER_LIB)
    message(STATUS "CUDA found: ${CUDA_INCLUDE_DIR}, ${CUDA_DRIVER_LIB}")
    target_include_directories(umbra PRIVATE ${CUDA_INCLUDE_DIR})
    target_link_libraries(umbra PRIVATE ${CUDA_DRIVER_LIB})
    target_compile_definitions(umbra PRIVATE HAVE_CUDA=1)
else()
    message(STATUS "CUDA Driver API not found — GPU execution disabled")
endif()

set_target_properties(umbra PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    OUTPUT_NAME umbra
)

add_executable(umbra_tests
    tests/test_runner.cpp
    ${CORE_SRCS}
    ${ASMJIT_ALL_SRCS}
)
target_compile_definitions(umbra_tests PRIVATE ASMJIT_STATIC)
target_include_directories(umbra_tests PRIVATE src/ ${ASMJIT_ROOT})
if(CUDA_INCLUDE_DIR AND CUDA_DRIVER_LIB)
    target_include_directories(umbra_tests PRIVATE ${CUDA_INCLUDE_DIR})
    target_link_libraries(umbra_tests PRIVATE ${CUDA_DRIVER_LIB})
    target_compile_definitions(umbra_tests PRIVATE HAVE_CUDA=1)
endif()
set_target_properties(umbra_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    OUTPUT_NAME umbra_tests
)

add_executable(tpch_runner
    tests/tpch_runner.cpp
    ${CORE_SRCS}
    ${ASMJIT_ALL_SRCS}
)
target_compile_definitions(tpch_runner PRIVATE ASMJIT_STATIC)
target_include_directories(tpch_runner PRIVATE src/ ${ASMJIT_ROOT})
if(CUDA_INCLUDE_DIR AND CUDA_DRIVER_LIB)
    target_include_directories(tpch_runner PRIVATE ${CUDA_INCLUDE_DIR})
    target_link_libraries(tpch_runner PRIVATE ${CUDA_DRIVER_LIB})
    target_compile_definitions(tpch_runner PRIVATE HAVE_CUDA=1)
endif()
set_target_properties(tpch_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    OUTPUT_NAME tpch_runner
)

add_executable(test_q13_q22
    tests/test_q13_q22.cpp
    ${CORE_SRCS}
    ${ASMJIT_ALL_SRCS}
)
target_compile_definitions(test_q13_q22 PRIVATE ASMJIT_STATIC)
target_include_directories(test_q13_q22 PRIVATE src/ ${ASMJIT_ROOT})
if(CUDA_INCLUDE_DIR AND CUDA_DRIVER_LIB)
    target_include_directories(test_q13_q22 PRIVATE ${CUDA_INCLUDE_DIR})
    target_link_libraries(test_q13_q22 PRIVATE ${CUDA_DRIVER_LIB})
    target_compile_definitions(test_q13_q22 PRIVATE HAVE_CUDA=1)
endif()
set_target_properties(test_q13_q22 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
    OUTPUT_NAME test_q13_q22
)
