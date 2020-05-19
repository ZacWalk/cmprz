cmake_minimum_required(VERSION 3.16)
project(cmprz LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(cmprz
  src/main.cpp
  src/dictionary.cpp
  src/context_tree.cpp
  src/match_tree.cpp
  src/predictor.cpp)

# Encoder and decoder must compute bit-identical predictions, so the predictor
# entry points are kept out of line and link-time code generation stays off.
if(MSVC)
  target_compile_definitions(cmprz PRIVATE _CRT_SECURE_NO_WARNINGS)
  target_compile_options(cmprz PRIVATE /W3 /arch:AVX2 /fp:fast /utf-8 /EHsc)
else()
  target_compile_options(cmprz PRIVATE -O2 -march=native)
endif()