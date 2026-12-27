cmake_minimum_required(VERSION 3.28.0)
project(SuperNVAscendPass LANGUAGES CXX)

find_package(MLIR REQUIRED CONFIG)

add_library(SuperNVAscendPass SHARED NVVMToHIVMPass.cpp ExplicitBlock.cpp StraightLine.cpp DeviceFunction.cpp KernelABI.cpp)
target_compile_features(SuperNVAscendPass PRIVATE cxx_std_17)
target_compile_options(SuperNVAscendPass PRIVATE -fno-rtti)
target_include_directories(SuperNVAscendPass PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_link_options(SuperNVAscendPass PRIVATE -Wl,--allow-shlib-undefined)
set_target_properties(SuperNVAscendPass PROPERTIES PREFIX "")
