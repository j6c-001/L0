cmake_minimum_required(VERSION 3.21)
project(l0_benchmarks LANGUAGES CXX)

if(NOT TARGET l0::l0)
    add_subdirectory(../.. l0_build)
endif()

add_executable(l0_benchmarks main.cpp)
target_link_libraries(l0_benchmarks PRIVATE l0::l0)
target_compile_options(l0_benchmarks PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native>
)
