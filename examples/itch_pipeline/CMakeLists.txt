cmake_minimum_required(VERSION 3.21)
project(itch_pipeline LANGUAGES CXX)

if(NOT TARGET l01q::l0)
    add_subdirectory(../.. l01q_build)
endif()

add_executable(itch_pipeline main.cpp)
target_link_libraries(itch_pipeline PRIVATE l01q::l0)
target_compile_options(itch_pipeline PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)
