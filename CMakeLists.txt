cmake_minimum_required(VERSION 3.22)
project(My3DEngine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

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

target_include_directories(main PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/action"
    "${FILAMENT_PREBUILT_DIR}/include"
    "${FILAMENT_PREBUILT_DIR}/include/imgui"
    "${FILAMENT_PREBUILT_DIR}/include/stb"
)

# Link Filament static libraries safely in a linker group
set(FILAMENT_LIB_DIR "${FILAMENT_PREBUILT_DIR}/lib/arm64-v8a")
set(FILAMENT_LIB_NAMES
    filagui
    filagui_resources
    imgui
    filament
    shaders
    backend
    bluegl
    filabridge
    filaflat
    utils
    geometry
    camutils
    ibl
    ktxreader
    image
    smol-v
    uberarchive
    zstd
)

set(FILAMENT_LIBS "")
foreach(libname ${FILAMENT_LIB_NAMES})
    set(libpath "${FILAMENT_LIB_DIR}/lib${libname}.a")
    if(EXISTS "${libpath}")
        list(APPEND FILAMENT_LIBS "${libpath}")
    endif()
endforeach()

target_link_libraries(main PRIVATE
    SDL3::SDL3
    -Wl,--start-group
    ${FILAMENT_LIBS}
    -Wl,--end-group
    android
    log
    GLESv3
    EGL
    z
)
