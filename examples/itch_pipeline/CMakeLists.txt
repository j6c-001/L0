cmake_minimum_required(VERSION 3.21)
project(itch_pipeline LANGUAGES CXX)

if(NOT TARGET l0::l0)
    add_subdirectory(../.. l0_build)
endif()

add_executable(itch_pipeline main.cpp)
target_link_libraries(itch_pipeline PRIVATE l0::l0)
target_compile_options(itch_pipeline PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)
