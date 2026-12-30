cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80-real 86)
endif()
project(Vela VERSION 0.1 LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

option(ARGO_BUILD_BINDINGS "Build optional Python ctypes binding" OFF)

add_library(vela STATIC
  src/core/attention_plan.cu
  src/kernels/forward_baseline.cu
  src/kernels/attention.cu)
add_library(Vela::vela ALIAS vela)
target_include_directories(vela PUBLIC include)
target_compile_features(vela PUBLIC cxx_std_17)
target_link_libraries(vela PUBLIC CUDA::cudart)

if(ARGO_BUILD_BINDINGS)
  # The static library is also linked into Argo; PIC is needed for the .so/.dll.
  set_target_properties(vela PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(vela_ops SHARED bindings/pytorch/bridge.cu)
  target_link_libraries(vela_ops PRIVATE Vela::vela)
  set_target_properties(vela_ops PROPERTIES
    OUTPUT_NAME "vela_ops"
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build")
  foreach(config IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(vela_ops PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY_${config} "${CMAKE_CURRENT_SOURCE_DIR}/build"
      RUNTIME_OUTPUT_DIRECTORY_${config} "${CMAKE_CURRENT_SOURCE_DIR}/build")
  endforeach()
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
  if(BUILD_TESTING)
    foreach(name IN ITEMS forward attention long)
      add_executable(vela_${name}_test tests/${name}_test.cu)
      target_link_libraries(vela_${name}_test PRIVATE Vela::vela)
      add_test(NAME vela_${name} COMMAND vela_${name}_test)
    endforeach()
  endif()
  add_executable(vela_bench benchmarks/attention_bench.cu)
  target_link_libraries(vela_bench PRIVATE Vela::vela)
endif()
