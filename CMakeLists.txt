cmake_minimum_required(VERSION 3.21)
project(L01Q LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(l01q INTERFACE)
add_library(l01q::l0 ALIAS l01q)

target_include_directories(l01q INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(l01q INTERFACE cxx_std_23)
target_link_libraries(l01q INTERFACE Threads::Threads)

option(L01Q_BUILD_DEMO "Build the L01Q demo/benchmark executable" ${PROJECT_IS_TOP_LEVEL})
option(L01Q_BUILD_EXAMPLES "Build the L01Q example projects" ${PROJECT_IS_TOP_LEVEL})

if(L01Q_BUILD_DEMO)
    add_executable(L01Q main.cpp)
    target_link_libraries(L01Q PRIVATE l01q::l0)
    target_compile_options(L01Q PRIVATE -O3 -Wall -Wextra -Wpedantic -march=native)
endif()

if(L01Q_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
