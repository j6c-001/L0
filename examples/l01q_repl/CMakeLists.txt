cmake_minimum_required(VERSION 3.21)
project(l01q_repl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET l01q::l0)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/l0" EXCLUDE_FROM_ALL)
endif()

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE l01q::l0)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    L01Q_REPL_SOURCE_KERNELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<NOT:$<CONFIG:Debug>>:-O3 -march=native>
)

# Copy example .l01q kernels next to the binary so they are always available at runtime.
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/kernels"
    COMMENT "Copying example L01Q kernels to $<TARGET_FILE_DIR:${PROJECT_NAME}>/kernels"
)
