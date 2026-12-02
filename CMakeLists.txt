cmake_minimum_required(VERSION 3.25)
project(cmprz LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(cmprz
  src/main.cpp
  src/wiki_parser.cpp
  src/predictor.cpp
  src/numeric.cpp
  src/neural.cpp
  src/nn_layers.cpp
  src/reorder.cpp
  src/split.cpp
  src/context_tree.cpp
  src/match_tree.cpp
  src/dictionary.cpp
  src/tree_predictor.cpp
  src/tree_engine.cpp)

add_executable(gradcheck tests/gradcheck.cpp src/nn_layers.cpp)

# Encoder and decoder must compute bit-identical predictions, so the predictor
# entry points are kept out of line and link-time code generation stays off.
# Every source shares the same floating-point flags: inline functions from
# headers are merged across objects at link time.
foreach(target cmprz gradcheck)
  if(MSVC)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(${target} PRIVATE /W3 /arch:AVX2 /fp:fast /utf-8 /EHsc)
  else()
    target_compile_options(${target} PRIVATE -O2 -march=native)
  endif()
endforeach()

enable_testing()
add_test(NAME delta_gradient COMMAND gradcheck)