cmake_minimum_required(VERSION 3.22)

# Disable C++20 module dependency scanning (fixes clang-scan-deps with Android NDK)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF CACHE BOOL "" FORCE)

project(My3DEngine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Android 15/16 16KB page-size alignment for all shared libraries (SDL3 + main)
add_link_options(-Wl,-z,max-page-size=16384)

# Build SDL3 as shared library (required by SDLActivity on Android)
set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_STATIC OFF CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${SDL3_SRC_DIR}" sdl3_build)

# Auto-discover all feature files inside action/
file(GLOB_RECURSE ACTION_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/action/*.cpp"
)

add_library(main SHARED
    main.cpp
    ${ACTION_SOURCES}
)

# Fast optimized native engine code even in Debug APK builds
target_compile_options(main PRIVATE -O2)

target_include_directories(main PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/action"
    "${FILAMENT_PREBUILT_DIR}/include"
    "${FILAMENT_PREBUILT_DIR}/include/imgui"
    "${FILAMENT_PREBUILT_DIR}/include/stb"
)

# Auto-link all collected Filament static libraries inside a linker group
file(GLOB FILAMENT_LIBS "${FILAMENT_PREBUILT_DIR}/lib/arm64-v8a/*.a")

target_link_libraries(main PRIVATE
    SDL3::SDL3
    -Wl,--start-group
    ${FILAMENT_LIBS}
    -Wl,--end-group
    android
    log
    GLESv3
    EGL
    dl
    m
    z
)
