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
option(L0_BUILD_EXAMPLES "Build the L0 example projects" ${PROJECT_IS_TOP_LEVEL})

if(L0_BUILD_DEMO)
    add_executable(LO main.cpp)
    target_link_libraries(LO PRIVATE l0::l0)
    target_compile_options(LO PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)
endif()

if(L0_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
