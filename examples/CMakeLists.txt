# Each subdirectory is a standalone CMake project that consumes l0::l0.
# When built from the repository root (L0_BUILD_EXAMPLES=ON), l0::l0 is already
# defined; when opened or built standalone, each example pulls in the parent repo.

add_subdirectory(hello_l0)
add_subdirectory(benchmarks)
add_subdirectory(daves_garage_primes)
add_subdirectory(game_of_life)
add_subdirectory(itch_pipeline)
add_subdirectory(l0_repl)
add_subdirectory(l0_studio)
add_subdirectory(anim_bvh)
add_subdirectory(audio_viz)
add_subdirectory(fractal_viz)
add_subdirectory(games)
