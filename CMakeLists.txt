cmake_minimum_required(VERSION 3.24)
project(gaudi2_flash_next LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)
find_package(SynapseAI REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory(tpc/flashinfer_gaudi)

add_library(g2fn_core STATIC
    src/runtime.cpp
    src/graph.cpp
    src/weights.cpp
    src/ops.cpp
    src/gdn.cpp
    src/ple_host.cpp
    src/p2p_comm.cpp
    src/flash_next.cpp
)
target_include_directories(g2fn_core PUBLIC include)
target_include_directories(g2fn_core SYSTEM PRIVATE third_party
    /usr/include/habanalabs /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi /opt/habanalabs/src/hl-thunk/include/specs)
target_link_libraries(g2fn_core PUBLIC SynapseAI::SynapseAI Threads::Threads scal hl-thunk)
target_link_directories(g2fn_core PUBLIC /usr/lib/habanalabs)
target_compile_options(g2fn_core PRIVATE -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter)
target_link_options(g2fn_core PUBLIC -fopenmp)
target_compile_definitions(g2fn_core PRIVATE
    G2E_TPC_LIB="$<TARGET_FILE:flashinfer_gaudi_kernels>"
    G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>"
    G2E_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_dependencies(g2fn_core flashinfer_gaudi_kernels)

file(GLOB G2FN_JINJA_SOURCES third_party/llama/jinja/*.cpp)
add_library(g2fn_text STATIC
    src/tokenizer.cpp
    src/qwen3_parser.cpp
    third_party/llama/unicode.cpp
    third_party/llama/unicode-data.cpp
    third_party/llama/json.cpp
    third_party/llama/common_unicode.cpp
    ${G2FN_JINJA_SOURCES}
)
target_include_directories(g2fn_text PUBLIC include third_party PRIVATE third_party/llama)

add_executable(g2fn_cli apps/g2fn_cli.cpp)
target_include_directories(g2fn_cli PRIVATE third_party)
target_link_libraries(g2fn_cli PRIVATE g2fn_core g2fn_text)

add_executable(g2fn_mtp_probe apps/g2fn_mtp_probe.cpp)
target_link_libraries(g2fn_mtp_probe PRIVATE g2fn_core)

add_executable(g2fn_server apps/g2fn_server.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2fn_server PRIVATE third_party)
target_link_libraries(g2fn_server PRIVATE g2fn_core g2fn_text)
