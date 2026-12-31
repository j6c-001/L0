cmake_minimum_required(VERSION 3.21)
project(daves_garage_primes LANGUAGES CXX)

if(NOT TARGET l01q::l0)
    add_subdirectory(../.. l01q_build)
endif()

add_executable(daves_garage_primes PrimeL01Q.cpp)
target_link_libraries(daves_garage_primes PRIVATE l01q::l0)
target_compile_options(daves_garage_primes PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native>
)
