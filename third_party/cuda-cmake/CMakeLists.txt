cmake_minimum_required(VERSION 3.27)
project(CUDA_Project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(VECTOR_ADD_USE_ASCEND "Build the generated Ascend backend instead of CUDA" OFF)
option(VECTOR_ADD_ENABLE_CUDA "Enable the original CUDA backend when available" ON)
option(VECTOR_ADD_BUILD_TESTS "Build original and public API tests" ON)
set(VECTOR_ADD_ASCEND_GENERATED "" CACHE PATH "Generated nvvm_ascend.py output directory")
set(CANN "/usr/local/Ascend/cann" CACHE PATH "CANN installation directory")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/cuda ${CMAKE_CURRENT_SOURCE_DIR}/cpu)
add_executable(cc_code src/main.cc)
add_library(my_cpu_library STATIC cpu/cpu.cc)
target_include_directories(my_cpu_library PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpu)

if(VECTOR_ADD_USE_ASCEND)
    if(NOT VECTOR_ADD_ASCEND_GENERATED)
        message(FATAL_ERROR "VECTOR_ADD_ASCEND_GENERATED must name a completed nvvm_ascend.py output")
    endif()
    set(GENERATED_HOST "${VECTOR_ADD_ASCEND_GENERATED}/host")
    if(NOT EXISTS "${GENERATED_HOST}/super_launcher.cpp" OR
       NOT EXISTS "${GENERATED_HOST}/vector_add_backend.cpp" OR
       NOT EXISTS "${VECTOR_ADD_ASCEND_GENERATED}/build/kernel.o")
        message(FATAL_ERROR "Ascend output is missing generated bindings, backend, or kernel.o")
    endif()
    add_compile_definitions(CUDA_AVAILABLE)
    add_library(my_cuda_library STATIC
        "${GENERATED_HOST}/vector_add_backend.cpp"
        "${GENERATED_HOST}/super_launcher.cpp"
    )
    target_include_directories(my_cuda_library PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
    target_include_directories(my_cuda_library PRIVATE
        "${GENERATED_HOST}"
        "${CANN}/include"
        "${CANN}/include/experiment/msprof"
        "${CANN}/pkg_inc"
    )
    target_link_directories(my_cuda_library PUBLIC "${CANN}/lib64")
    target_link_libraries(my_cuda_library PUBLIC runtime ascendcl)
    configure_file("${VECTOR_ADD_ASCEND_GENERATED}/build/kernel.o"
                   "${CMAKE_BINARY_DIR}/kernel.o" COPYONLY)
    target_link_libraries(cc_code PRIVATE my_cuda_library)
elseif(VECTOR_ADD_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 14)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_ARCHITECTURES "all")
        add_compile_definitions(CUDA_AVAILABLE)
        add_library(my_cuda_library STATIC cuda/kernel.cu)
        set_target_properties(my_cuda_library PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
        target_include_directories(my_cuda_library PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(my_cuda_library PUBLIC CUDA::cudart)
        target_link_libraries(cc_code PRIVATE my_cuda_library)
    else()
        message(STATUS "CUDA not found; using the original CPU backend")
    endif()
endif()

target_link_libraries(cc_code PRIVATE my_cpu_library)

if(VECTOR_ADD_BUILD_TESTS)
    enable_testing()
    if(VECTOR_ADD_USE_ASCEND)
        set(VECTOR_ADD_TEST_LIBRARY my_cuda_library)
    else()
        set(VECTOR_ADD_TEST_LIBRARY my_cpu_library)
    endif()
    add_executable(vector_add_api_tests tests/vector_add_api.cpp)
    target_include_directories(vector_add_api_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
    target_link_libraries(vector_add_api_tests PRIVATE ${VECTOR_ADD_TEST_LIBRARY})

    add_test(NAME original_main COMMAND cc_code)
    set_tests_properties(original_main PROPERTIES
        PASS_REGULAR_EXPRESSION "C: 0 3 6 9 12 15 18 21 24 27")
    add_test(NAME public_api COMMAND vector_add_api_tests)
    set_tests_properties(original_main public_api PROPERTIES
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

install(TARGETS my_cpu_library ARCHIVE DESTINATION lib)
if(VECTOR_ADD_USE_ASCEND)
    install(TARGETS my_cuda_library ARCHIVE DESTINATION lib)
    install(FILES "${VECTOR_ADD_ASCEND_GENERATED}/build/kernel.o" DESTINATION lib)
endif()
install(FILES cuda/kernel.cuh cpu/cpu.h DESTINATION include)
