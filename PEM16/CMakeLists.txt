cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
project(PEM16 VERSION 0.1.0 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

option(ARGO_BUILD_BINDINGS "Build optional Python ctypes bindings" OFF)

add_library(pem16 STATIC src/optim.cu)
add_library(PEM16::pem16 ALIAS pem16)
target_include_directories(pem16 PUBLIC src)
target_link_libraries(pem16 PUBLIC CUDA::cudart)

if(ARGO_BUILD_BINDINGS)
  # ctypes shared object: no Python or Torch linkage, only the C ABI.
  add_library(wish_cuda_binding SHARED src/optim.cu src/torch_bridge.cu)
  target_include_directories(wish_cuda_binding PRIVATE src)
  target_link_libraries(wish_cuda_binding PRIVATE CUDA::cudart_static)
  set_target_properties(wish_cuda_binding PROPERTIES
    OUTPUT_NAME "_wish_cuda"
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
    CUDA_RUNTIME_LIBRARY Static
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/wishtrain"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/wishtrain")
  foreach(config IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(wish_cuda_binding PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY_${config} "${CMAKE_CURRENT_SOURCE_DIR}/wishtrain"
      RUNTIME_OUTPUT_DIRECTORY_${config} "${CMAKE_CURRENT_SOURCE_DIR}/wishtrain")
  endforeach()
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
  if(BUILD_TESTING)
    add_executable(check_pem16 tests/check.cpp tests/optim_test.cu)
    target_link_libraries(check_pem16 PRIVATE PEM16::pem16)
    add_test(NAME optimizer_checks COMMAND check_pem16)
  endif()
endif()
