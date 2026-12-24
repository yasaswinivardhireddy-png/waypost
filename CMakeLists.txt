cmake_minimum_required(VERSION 3.21)
project(waypost VERSION 1.0 LANGUAGES CXX)

option(WAYPOST_TESTS "Build the engine tests and benchmark" ON)
option(WAYPOST_AVX2 "Use AVX2 on x86-64" ON)
option(WAYPOST_SANITIZE "Build with address and undefined-behavior sanitizers" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
find_package(Threads REQUIRED)

if(MSVC)
  add_compile_options(/W4 /WX /wd4324 /utf-8 /EHsc)
else()
  # Contracted multiply-adds would make scores depend on the order of evaluation.
  add_compile_options(-Wall -Wextra -Werror -ffp-contract=off)
endif()
if(WAYPOST_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
  add_compile_options($<IF:$<BOOL:${MSVC}>,/arch:AVX2,-march=x86-64-v3>)
endif()
if(WAYPOST_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(waypost_core STATIC
  engine/src/analyzer.cpp
  engine/src/graph.cpp
  engine/src/inverted_index.cpp
  engine/src/unicode.cpp
  engine/src/vector_index.cpp
  engine/src/wordpiece.cpp)
target_include_directories(waypost_core PUBLIC engine/include)
target_link_libraries(waypost_core PUBLIC Threads::Threads)

add_library(waypost_engine SHARED engine/src/api.cpp)
target_link_libraries(waypost_engine PRIVATE waypost_core)
install(TARGETS waypost_engine COMPONENT waypost LIBRARY DESTINATION waypost RUNTIME DESTINATION waypost)

if(WAYPOST_TESTS)
  include(FetchContent)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.15.2/googletest-1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  include(GoogleTest)
  add_executable(engine_tests engine/tests/engine_tests.cpp)
  target_link_libraries(engine_tests PRIVATE waypost_core GTest::gtest_main)
  gtest_discover_tests(engine_tests DISCOVERY_TIMEOUT 60)
endif()
