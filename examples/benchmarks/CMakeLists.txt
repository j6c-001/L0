cmake_minimum_required(VERSION 3.21)
project(l01q_benchmarks LANGUAGES CXX)

if(NOT TARGET l01q::l0)
    add_subdirectory(../.. l01q_build)
endif()

option(L01Q_BENCH_EXTERNAL
    "Opt-in: Fetch industry-standard C++ baselines (rigtorp::SPSCQueue, ankerl::unordered_dense, GLM)"
    OFF)

add_executable(l01q_benchmarks
    main.cpp
    baseline_fastmath.cpp
)
target_link_libraries(l01q_benchmarks PRIVATE l01q::l0)
target_compile_options(l01q_benchmarks PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native>
)

# Compile the standard auto-vectorized / libmvec baseline TU with -ffast-math -fopenmp-simd
set_source_files_properties(baseline_fastmath.cpp PROPERTIES
    COMPILE_OPTIONS "-ffast-math;-fopenmp-simd;-Wno-unknown-pragmas"
)

if(UNIX AND NOT APPLE AND NOT EMSCRIPTEN)
    find_library(MVEC_LIB mvec)
    if(MVEC_LIB)
        target_link_libraries(l01q_benchmarks PRIVATE ${MVEC_LIB})
    endif()
endif()

if(L01Q_BENCH_EXTERNAL)
    include(FetchContent)
    message(STATUS "L01Q Benchmarks: L01Q_BENCH_EXTERNAL=ON — fetching rigtorp::SPSCQueue, ankerl::unordered_dense, GLM")

    FetchContent_Declare(rigtorp_spsc
        GIT_REPOSITORY https://github.com/rigtorp/SPSCQueue.git
        GIT_TAG        v1.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_Declare(ankerl_dense
        GIT_REPOSITORY https://github.com/martinus/unordered_dense.git
        GIT_TAG        v4.5.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_Declare(glm_lib
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG        1.0.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(rigtorp_spsc ankerl_dense glm_lib)

    target_include_directories(l01q_benchmarks SYSTEM PRIVATE
        ${rigtorp_spsc_SOURCE_DIR}/include
        ${ankerl_dense_SOURCE_DIR}/include
        ${glm_lib_SOURCE_DIR}
    )
    target_compile_definitions(l01q_benchmarks PRIVATE
        L01Q_BENCH_HAS_RIGTORP=1
        L01Q_BENCH_HAS_ANKERL=1
        L01Q_BENCH_HAS_GLM=1
    )
endif()
