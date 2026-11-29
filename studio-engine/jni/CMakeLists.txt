cmake_minimum_required(VERSION 3.12)
project(studio_gen)

# Upstream leejet/stable-diffusion.cpp is cloned next to this file as sd.cpp/
# (see the GitHub Actions workflow). It builds as a static lib target
# 'stable-diffusion'; this file only adds the small JNI wrapper around it.
add_subdirectory(sd.cpp)

add_library(studio_gen SHARED studio_gen.cpp)
target_include_directories(studio_gen PRIVATE sd.cpp/include)
target_link_libraries(studio_gen PRIVATE stable-diffusion log android)
