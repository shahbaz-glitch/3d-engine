cmake_minimum_required(VERSION 3.22)
project(My3DEngine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_STATIC OFF CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
add_subdirectory("${SDL3_SRC_DIR}" "${CMAKE_BINARY_DIR}/SDL3" EXCLUDE_FROM_ALL)

file(GLOB ACTION_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/action/*.cpp")
add_library(main SHARED main.cpp ${ACTION_SOURCES})

target_include_directories(main PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/action"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${FILAMENT_PREBUILT_DIR}/include"
    "${FILAMENT_PREBUILT_DIR}/include/imgui"
    "${FILAMENT_PREBUILT_DIR}/include/stb"
)

file(GLOB FILAMENT_LIBS "${FILAMENT_PREBUILT_DIR}/lib/${ANDROID_ABI}/*.a")

target_compile_options(main PRIVATE -O2)
target_link_options(main PRIVATE "-Wl,-z,max-page-size=16384")

target_link_libraries(main PRIVATE
    SDL3::SDL3
    "-Wl,--start-group"
    ${FILAMENT_LIBS}
    "-Wl,--end-group"
    android
    log
    EGL
    GLESv3
    dl
)
