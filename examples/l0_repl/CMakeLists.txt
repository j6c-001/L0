cmake_minimum_required(VERSION 3.21)
project(l0_repl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET l0::l0)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/l0" EXCLUDE_FROM_ALL)
endif()

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE l0::l0)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    L0_REPL_SOURCE_KERNELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<NOT:$<CONFIG:Debug>>:-O3 -march=native>
)

# Copy example .l0 kernels next to the binary so they are always available at runtime.
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/kernels"
    COMMENT "Copying example L0 kernels to $<TARGET_FILE_DIR:${PROJECT_NAME}>/kernels"
)
