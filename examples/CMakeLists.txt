# Each subdirectory is a standalone CMake project that consumes l01q::l0.
# When built from the repository root (L01Q_BUILD_EXAMPLES=ON), l01q::l0 is already
# defined; when opened or built standalone, each example pulls in the parent repo.

add_subdirectory(hello_l01q)
add_subdirectory(benchmarks)
add_subdirectory(daves_garage_primes)
add_subdirectory(game_of_life)
add_subdirectory(itch_pipeline)
add_subdirectory(l01q_repl)
add_subdirectory(l01q_studio)
add_subdirectory(anim_bvh)
add_subdirectory(audio_viz)
add_subdirectory(fractal_viz)
add_subdirectory(games)
