cmake_minimum_required(VERSION 3.21)
project(daves_garage_primes LANGUAGES CXX)

if(NOT TARGET l0::l0)
    add_subdirectory(../.. l0_build)
endif()

add_executable(daves_garage_primes PrimeL0.cpp)
target_link_libraries(daves_garage_primes PRIVATE l0::l0)
target_compile_options(daves_garage_primes PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native>
)
