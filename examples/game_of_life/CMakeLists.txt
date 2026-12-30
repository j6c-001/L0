cmake_minimum_required(VERSION 3.21)
project(game_of_life LANGUAGES CXX)

if(NOT TARGET l0::l0)
    add_subdirectory(../.. l0_build)
endif()

add_executable(game_of_life main.cpp)
target_link_libraries(game_of_life PRIVATE l0::l0)
target_compile_options(game_of_life PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)
