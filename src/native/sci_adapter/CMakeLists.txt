cmake_minimum_required(VERSION 3.20)
project(shiyan_sci_adapter LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(SCI "${HEFSS_HOME}/sources/EzPC/SCI/src")
add_library(shiyan_sci SHARED bridge.cpp conversion.cpp optimized.cpp
    "${SCI}/Math/math-functions.cpp"
    "${SCI}/BuildingBlocks/aux-protocols.cpp"
    "${SCI}/BuildingBlocks/truncation.cpp"
    "${SCI}/BuildingBlocks/value-extension.cpp"
    "${SCI}/LinearOT/linear-ot.cpp"
    "${SCI}/GC/emp-tool.cpp"
    "${SCI}/GC/halfgate_gen.cpp"
    "${SCI}/GC/halfgate_eva.cpp")
target_include_directories(shiyan_sci BEFORE PRIVATE
    "${HEFSS_HOME}/generated/overlay" "${SCI}"
    "${HEFSS_HOME}/tools/gmp/Library/include"
    "${HEFSS_HOME}/tools/openmp/Library/include"
    "${HEFSS_HOME}/tools/eigen"
    "${HEFSS_HOME}/tools/openssl/Library/include")
target_compile_definitions(shiyan_sci PRIVATE SCI_OT=1 NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(shiyan_sci PRIVATE /O2 /utf-8 /arch:AVX2 /clang:-maes /clang:-mpclmul /clang:-fopenmp=libomp /clang:-Wno-deprecated-declarations)
target_link_libraries(shiyan_sci PRIVATE "${HEFSS_HOME}/tools/openssl/Library/lib/libcrypto.lib" "${HEFSS_HOME}/tools/openmp/Library/lib/libomp.lib" bcrypt)
