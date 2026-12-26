cmake_minimum_required(VERSION 3.21)
project(LO LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(l0 INTERFACE)
add_library(l0::l0 ALIAS l0)

target_include_directories(l0 INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(l0 INTERFACE cxx_std_23)
target_link_libraries(l0 INTERFACE Threads::Threads)

option(L0_BUILD_DEMO "Build the L0 demo/benchmark executable" ${PROJECT_IS_TOP_LEVEL})

if(L0_BUILD_DEMO)
    add_executable(LO main.cpp)
    target_link_libraries(LO PRIVATE l0::l0)
    target_compile_options(LO PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)

    add_executable(l0_quant_examples examples/quant_examples.cpp)
    target_link_libraries(l0_quant_examples PRIVATE l0::l0)
    target_compile_options(l0_quant_examples PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)

    add_executable(l0_hft_pipelines examples/hft_pipelines.cpp)
    target_link_libraries(l0_hft_pipelines PRIVATE l0::l0)
    target_compile_options(l0_hft_pipelines PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)

    add_executable(l0_ring_bench examples/ring_bench.cpp)
    target_link_libraries(l0_ring_bench PRIVATE l0::l0)
    target_compile_options(l0_ring_bench PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)

    add_executable(l0_pure_hft examples/pure_l0_hft.cpp)
    target_link_libraries(l0_pure_hft PRIVATE l0::l0)
    target_compile_options(l0_pure_hft PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)
endif()
