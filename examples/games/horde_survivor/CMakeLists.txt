cmake_minimum_required(VERSION 3.21)
project(horde_survivor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET l01q::l0)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../.." "${CMAKE_CURRENT_BINARY_DIR}/l0" EXCLUDE_FROM_ALL)
endif()

find_package(OpenGL QUIET)
find_package(glfw3 QUIET)
if(OpenGL_FOUND AND glfw3_FOUND)
    add_executable(${PROJECT_NAME} main.cpp)
    target_link_libraries(${PROJECT_NAME} PRIVATE l01q::l0 OpenGL::GL glfw)
    target_compile_options(${PROJECT_NAME} PRIVATE
        -Wall -Wextra -Wpedantic -march=native
        $<$<NOT:$<CONFIG:Debug>>:-O3>
    )
endif()
