cmake_minimum_required(VERSION 3.21)
project(l01q_studio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET l01q::l0)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/l0" EXCLUDE_FROM_ALL)
endif()

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE l01q::l0)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    L01Q_STUDIO_DEFAULT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall -Wextra -Wpedantic -march=native
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)
