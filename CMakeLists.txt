cmake_minimum_required(VERSION 3.18)
project(StakML VERSION 0.1.0 LANGUAGES CXX)
enable_testing()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type default
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# ── Backends ──────────────────────────────────────────────────────────────────
# CPU (default): OpenMP blocked matmul
# GPU (opt-in):  cuBLAS   - enable with: cmake .. -DSTAKML_CUDA=ON
# GPU (opt-in):  Vulkan   - enable with: cmake .. -DSTAKML_VULKAN=ON
option(STAKML_CUDA "Build with CUDA/cuBLAS matmul backend" OFF)
option(STAKML_VULKAN "Build with Vulkan compute backend" OFF)

# ── OpenMP (CPU backend) ──────────────────────────────────────────────────────
find_package(OpenMP REQUIRED)

# ── Vulkan (opt-in) ────────────────────────────────────────────────────────────
# Gated the same way as STAKML_CUDA above: consumers who only want the CPU
# backend (e.g. StakMesh's FetchContent pull) should never need the Vulkan
# SDK or glslangValidator installed just to configure.
if(STAKML_VULKAN)
    find_package(Vulkan REQUIRED)
    find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

    # ── Vulkan shader compilation ───────────────────────────────────────────
    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/shaders/vecadd.spv
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
        COMMAND ${GLSLANG_VALIDATOR} -V ${CMAKE_SOURCE_DIR}/src/backend/vulkan/shaders/vecadd.comp -o ${CMAKE_BINARY_DIR}/shaders/vecadd.spv
        DEPENDS ${CMAKE_SOURCE_DIR}/src/backend/vulkan/shaders/vecadd.comp
        COMMENT "Compiling vecadd.comp to SPIR-V"
    )
    add_custom_target(vecadd_shader DEPENDS ${CMAKE_BINARY_DIR}/shaders/vecadd.spv)

    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/shaders/matmul.spv
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
        COMMAND ${GLSLANG_VALIDATOR} -V ${CMAKE_SOURCE_DIR}/src/backend/vulkan/shaders/matmul.comp -o ${CMAKE_BINARY_DIR}/shaders/matmul.spv
        DEPENDS ${CMAKE_SOURCE_DIR}/src/backend/vulkan/shaders/matmul.comp
        COMMENT "Compiling matmul.comp to SPIR-V"
    )
    add_custom_target(matmul_shader DEPENDS ${CMAKE_BINARY_DIR}/shaders/matmul.spv)

    message(STATUS "StakML: Vulkan backend enabled")
endif()

# ── Compiler flags ────────────────────────────────────────────────────────────
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -fsanitize=address,undefined")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native -ffast-math")

# -mprefer-vector-width=512 is x86-only (AVX-512 register-width preference)
# and GCC/Clang on ARM (aarch64, Apple Silicon, ARM CI runners) reject it
# outright as an unrecognized flag, hard-failing the whole build. Test for
# support instead of assuming the target architecture.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mprefer-vector-width=512" STAKML_HAS_PREFER_VECTOR_WIDTH_512)
if(STAKML_HAS_PREFER_VECTOR_WIDTH_512)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -mprefer-vector-width=512")
endif()
# ── Library ───────────────────────────────────────────────────────────────────
add_library(stakml INTERFACE)
target_include_directories(stakml INTERFACE include)
target_link_libraries(stakml INTERFACE OpenMP::OpenMP_CXX)

# ── CUDA backend (opt-in) ─────────────────────────────────────────────────────
# All CUDA headers live under include/stakml/cuda/.
# Phase 1: delegates to cuBLAS (requires CUDA::cublas).
# Phase 2: hand-written tiled SGEMM - cuBLAS dep will be dropped then.
if(STAKML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    target_compile_definitions(stakml INTERFACE STAKML_CUDA)
    target_link_libraries(stakml INTERFACE CUDA::cublas CUDA::cudart)

    # Expose CUDA toolkit headers so .cuh files resolve when included from .cpp
    target_include_directories(stakml INTERFACE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

    # Phase 2: hand-written kernels (vecadd, relu, add_bias +backward,
    # matmul_naive, matmul_tiled) — built as a separate static lib so
    # consumers can link against either the cuBLAS path or these, or both.
    set(CMAKE_CUDA_ARCHITECTURES native)
    add_library(stakml_cuda_kernels STATIC
        src/backend/cuda/vecadd.cu
        src/backend/cuda/relu.cu
        src/backend/cuda/relu_backward.cu
        src/backend/cuda/add_bias.cu
        src/backend/cuda/add_bias_backward.cu
        src/backend/cuda/matmul_naive.cu
        src/backend/cuda/matmul_tiled.cu)
    target_include_directories(stakml_cuda_kernels PUBLIC include)
    set_target_properties(stakml_cuda_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

    target_link_libraries(stakml INTERFACE stakml_cuda_kernels)

    message(STATUS "StakML: CUDA backend enabled (Phase 1 - cuBLAS matmul, Phase 2 - hand-written kernels)")
else()
    message(STATUS "StakML: CPU backend - OpenMP blocked matmul")
endif()

if(STAKML_VULKAN)
    add_library(stakml_vulkan STATIC
        src/backend/vulkan/vulkan_context.cpp
        src/backend/vulkan/vulkan_buffer.cpp
        src/backend/vulkan/vulkan_matmul.cpp)
    target_include_directories(stakml_vulkan PUBLIC src/backend/vulkan)
    target_link_libraries(stakml_vulkan PUBLIC Vulkan::Vulkan)
    add_dependencies(stakml_vulkan vecadd_shader matmul_shader)   # ← new line

    target_compile_definitions(stakml INTERFACE STAKML_VULKAN)
    target_link_libraries(stakml INTERFACE stakml_vulkan)
endif()

# ── Tests ─────────────────────────────────────────────────────────────────────
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor stakml)

add_executable(test_graph tests/test_graph.cpp)
target_link_libraries(test_graph stakml)

add_executable(bench tests/bench.cpp)
target_link_libraries(bench stakml)

add_executable(test_opts tests/test_opts.cpp)
target_link_libraries(test_opts stakml)

add_executable(test_backward tests/test_backward.cpp)
target_link_libraries(test_backward stakml)

add_executable(test_loss tests/test_loss.cpp)
target_link_libraries(test_loss stakml)

add_executable(test_optim tests/test_optim.cpp)
target_link_libraries(test_optim stakml)

add_executable(stress_test tests/stress_test.cpp)
target_link_libraries(stress_test stakml)

add_executable(test_conv tests/test_conv.cpp)
target_link_libraries(test_conv stakml)

add_executable(test_serialize tests/test_serialize.cpp)
target_link_libraries(test_serialize stakml)

if(STAKML_VULKAN)
    add_executable(test_vulkan tests/test_vulkan.cpp
        src/backend/vulkan/vulkan_context.cpp
        src/backend/vulkan/vulkan_buffer.cpp
        src/backend/vulkan/vulkan_matmul.cpp)
    target_include_directories(test_vulkan PRIVATE src/backend/vulkan)
    target_link_libraries(test_vulkan PRIVATE stakml Vulkan::Vulkan)
    add_dependencies(test_vulkan vecadd_shader matmul_shader)
endif()

# ── CTest registration ─────────────────────────────────────────────────────────
add_test(NAME test_tensor COMMAND test_tensor)
add_test(NAME test_graph COMMAND test_graph)
add_test(NAME test_backward COMMAND test_backward)
add_test(NAME test_loss COMMAND test_loss)
add_test(NAME test_optim COMMAND test_optim)
add_test(NAME test_conv COMMAND test_conv)
add_test(NAME test_opts COMMAND test_opts)
add_test(NAME test_serialize COMMAND test_serialize)
add_test(NAME stress_test COMMAND stress_test)

if(STAKML_VULKAN)
    add_test(NAME test_vulkan COMMAND test_vulkan
             WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

# ── Examples ──────────────────────────────────────────────────────────────────
add_executable(mnist_mlp examples/mnist_mlp.cpp)
target_link_libraries(mnist_mlp stakml)

add_executable(demo_visual examples/demo_visual.cpp)
target_link_libraries(demo_visual stakml)

add_executable(world_cup examples/world_cup.cpp)
target_link_libraries(world_cup stakml)

add_executable(predict_match examples/predict_match.cpp)
target_link_libraries(predict_match stakml)

add_executable(group_stage examples/group_stage.cpp)
target_link_libraries(group_stage stakml)

add_executable(full_tournament examples/full_tournament.cpp)
target_link_libraries(full_tournament stakml)

add_executable(cifar_cnn examples/cifar_cnn.cpp)
target_link_libraries(cifar_cnn stakml)

add_executable(train_gpt examples/train_gpt.cpp)
target_link_libraries(train_gpt stakml)

# ── Convenience target ────────────────────────────────────────────────────────
add_custom_target(run_tests
    COMMAND ./test_tensor
    DEPENDS test_tensor
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running StakML tests..."
)