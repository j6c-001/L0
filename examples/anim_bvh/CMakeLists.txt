cmake_minimum_required(VERSION 3.21)
project(anim_bvh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET l01q::l0)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/l0" EXCLUDE_FROM_ALL)
endif()

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE l01q::l0)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    L01Q_ANIM_SOURCE_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
)
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall -Wextra -Wpedantic -march=native
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)

# Copy BVH assets next to the executable so they are available at runtime.
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/assets"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/assets"
    COMMENT "Copying BVH assets to $<TARGET_FILE_DIR:${PROJECT_NAME}>/assets"
)

# Optional interactive 3D OpenGL/GLFW3 viewer (built automatically when GLFW3 + OpenGL are installed)
find_package(OpenGL QUIET)
find_package(glfw3 QUIET)
if(OpenGL_FOUND AND glfw3_FOUND)
    add_executable(anim_viewer viewer.cpp)
    target_link_libraries(anim_viewer PRIVATE l01q::l0 OpenGL::GL glfw)
    target_compile_definitions(anim_viewer PRIVATE
        L01Q_ANIM_SOURCE_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
    )
    target_compile_options(anim_viewer PRIVATE
        -Wall -Wextra -Wpedantic -march=native
        $<$<NOT:$<CONFIG:Debug>>:-O3>
    )
    add_custom_command(TARGET anim_viewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/assets"
            "$<TARGET_FILE_DIR:anim_viewer>/assets"
        COMMENT "Copying BVH assets to $<TARGET_FILE_DIR:anim_viewer>/assets"
    )
endif()
