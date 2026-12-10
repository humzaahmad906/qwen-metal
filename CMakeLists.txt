cmake_minimum_required(VERSION 3.25)
project(qie LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# -------------------------------------------------------------------------
# Compiler warning flags
# -------------------------------------------------------------------------
set(QIE_CXX_WARN -Wall -Wextra -Wpedantic)
# ObjC++ in .mm files: skip -Wpedantic to avoid ObjC-specific diagnostics
set(QIE_OBJCXX_WARN -Wall -Wextra)

# -------------------------------------------------------------------------
# Python + nanobind
# -------------------------------------------------------------------------
set(Python_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/bin/python")
find_package(Python 3.12 EXACT REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE NB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(nanobind REQUIRED PATHS "${NB_DIR}" NO_DEFAULT_PATH)

# -------------------------------------------------------------------------
# Metal kernel compilation → build/qie.metallib
# -------------------------------------------------------------------------
set(METAL_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/src/kernels/include")
# MLX Metal kernel headers (steel_attention structure, MIT License).
# attns_steel.metal includes these at compile time only — no runtime dep on MLX.
# To override: cmake -DMLX_INCLUDE_DIR=/path/to/mlx/include ...
if(NOT MLX_INCLUDE_DIR)
    set(MLX_INCLUDE_DIR
        "$ENV{HOME}/miniforge3/envs/vlm/lib/python3.12/site-packages/mlx/include"
    )
    if(NOT EXISTS "${MLX_INCLUDE_DIR}")
        # Try conda base env path
        set(MLX_INCLUDE_DIR
            "/opt/homebrew/Caskroom/miniconda/base/envs/vlm/lib/python3.12/site-packages/mlx/include"
        )
    endif()
endif()
set(METAL_FLAGS
    -std=metal3.1
    -fno-fast-math
    -I "${METAL_INCLUDE_DIR}"
    -I "${MLX_INCLUDE_DIR}"
)

file(GLOB METAL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/kernels/*.metal"
)
file(GLOB METAL_HEADERS CONFIGURE_DEPENDS
    "${METAL_INCLUDE_DIR}/*.h"
)

set(AIR_FILES "")
foreach(METAL_SRC ${METAL_SOURCES})
    get_filename_component(METAL_NAME "${METAL_SRC}" NAME_WE)
    set(AIR_OUT "${CMAKE_BINARY_DIR}/${METAL_NAME}.air")
    add_custom_command(
        OUTPUT "${AIR_OUT}"
        COMMAND xcrun -sdk macosx metal
            ${METAL_FLAGS}
            -c "${METAL_SRC}"
            -o "${AIR_OUT}"
        DEPENDS "${METAL_SRC}" ${METAL_HEADERS}
        COMMENT "Compiling Metal shader: ${METAL_NAME}.metal"
        VERBATIM
    )
    list(APPEND AIR_FILES "${AIR_OUT}")
endforeach()

set(METALLIB_OUT "${CMAKE_BINARY_DIR}/qie.metallib")
add_custom_command(
    OUTPUT  "${METALLIB_OUT}"
    COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o "${METALLIB_OUT}"
    DEPENDS ${AIR_FILES}
    COMMENT "Linking qie.metallib"
    VERBATIM
)
add_custom_target(qie_metallib ALL DEPENDS "${METALLIB_OUT}")

# -------------------------------------------------------------------------
# Source files
# -------------------------------------------------------------------------
set(QIE_CXX_SOURCES
    src/api.cpp
    src/model/json_parser.cpp
    src/model/safetensors.cpp
    src/model/model_descriptor.cpp
    src/model/qwen35.cpp
    src/model/quant_loader.cpp
)

set(QIE_MM_SOURCES
    src/metal/Device.mm
    src/metal/Buffer.mm
    src/metal/Stream.mm
    src/metal/KernelRegistry.mm
    src/metal/CommandBuffer.mm
)

# -------------------------------------------------------------------------
# Static library: qie
# -------------------------------------------------------------------------
add_library(qie STATIC ${QIE_CXX_SOURCES} ${QIE_MM_SOURCES})
# Any build of the library also rebuilds the kernels, so tests never run a stale metallib.
add_dependencies(qie qie_metallib)

target_include_directories(qie PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src"
)

# Apply warning flags per source type
target_compile_options(qie PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${QIE_CXX_WARN}>
    $<$<COMPILE_LANGUAGE:OBJCXX>:${QIE_OBJCXX_WARN}>
)

# Enable ARC for Objective-C++ sources
set_source_files_properties(${QIE_MM_SOURCES}
    PROPERTIES COMPILE_FLAGS "-fobjc-arc"
)

target_link_libraries(qie PUBLIC
    "-framework Metal"
    "-framework Foundation"
)

# -------------------------------------------------------------------------
# Python extension module: _qie
# -------------------------------------------------------------------------
nanobind_add_module(_qie NB_STATIC src/bindings.cpp)

target_include_directories(_qie PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src"
)

target_compile_options(_qie PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${QIE_CXX_WARN}>
)

target_link_libraries(_qie PRIVATE qie)

# Place the .so in build/ so PYTHONPATH=build works
set_target_properties(_qie PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# _qie implicitly depends on the metallib being built
add_dependencies(_qie qie_metallib)
