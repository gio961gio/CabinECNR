cmake_minimum_required(VERSION 3.16)
project(CabinECNR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(cabin_ecnr STATIC
    src/pbfdaf.cpp
    src/pbfdkf.cpp
    src/erb_gru.cpp
    src/deep_filter.cpp
    src/hybrid_pipeline.cpp
)

target_include_directories(cabin_ecnr
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(cabin_ecnr PRIVATE /O2 /W4)
else()
    target_compile_options(cabin_ecnr PRIVATE -O3 -march=native -fno-math-errno -Wall -Wextra)
endif()

add_executable(cabin_ecnr_pbfdaf
    src/cabin_ecnr_cli.cpp
)
target_link_libraries(cabin_ecnr_pbfdaf PRIVATE cabin_ecnr)
target_include_directories(cabin_ecnr_pbfdaf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(NOT MSVC)
    target_compile_options(cabin_ecnr_pbfdaf PRIVATE -O3 -Wall -Wextra)
endif()

add_executable(cabin_ecnr_hybrid
    src/cabin_ecnr_hybrid_cli.cpp
)
set_target_properties(cabin_ecnr_hybrid PROPERTIES OUTPUT_NAME cabin_ecnr)
target_link_libraries(cabin_ecnr_hybrid PRIVATE cabin_ecnr)
target_include_directories(cabin_ecnr_hybrid PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(NOT MSVC)
    target_compile_options(cabin_ecnr_hybrid PRIVATE -O3 -Wall -Wextra)
endif()

enable_testing()
add_executable(test_dsp
    tests/test_dsp.cpp
)
target_link_libraries(test_dsp PRIVATE cabin_ecnr)
if(NOT MSVC)
    target_compile_options(test_dsp PRIVATE -O3 -Wall -Wextra)
endif()
add_test(NAME test_dsp COMMAND test_dsp)

add_executable(test_hybrid
    tests/test_hybrid.cpp
)
target_link_libraries(test_hybrid PRIVATE cabin_ecnr)
if(NOT MSVC)
    target_compile_options(test_hybrid PRIVATE -O3 -Wall -Wextra)
endif()
add_test(NAME test_hybrid COMMAND test_hybrid WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
