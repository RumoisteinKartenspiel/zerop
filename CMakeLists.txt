cmake_minimum_required(VERSION 3.16)
project(zerop_kernels LANGUAGES CXX)

include(CheckCXXSourceCompiles)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(ZEROP_ARCH "broadwell" CACHE STRING
    "Value for -march/-mtune. 'broadwell' (default, AVX2+FMA+F16C, matches the paper binaries) or 'native'.")
option(ZEROP_STATIC "Link fully static binaries (as used for the paper's portable *_bdw builds)" OFF)
option(ZEROP_ENABLE_VNNI256
       "Compile runtime-dispatched 256-bit AVX-512 VNNI kernel in sw_fast_0p_mmap on x86_64" ON)
option(ZEROP_WITH_CUDA
       "Build standalone CUDA GPU search engine sw_fast_0p_gpu (requires CUDA Toolkit and cuBLAS)" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Binaries go to <repo>/bin unless the caller overrides it.
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

set(ZEROP_CXX_FLAGS -O3 -DNDEBUG -fsigned-char
    -march=${ZEROP_ARCH} -mtune=${ZEROP_ARCH} -mavx2 -mfma -mf16c
    -include cstdint)

# 3D rescoring (--rescore3d) is always built: lDDT and TM-score are MIT code in this repository
# (cpp/zerop_tm_mit.h: Horn 1987 quaternion superposition + Zhang & Skolnick 2004/2005 TM-score).
# No external TM-align or Foldseek sources are needed.
message(STATUS "zerop: --rescore3d built in (MIT TM-score, cpp/zerop_tm_mit.h)")

# Probe the compiler (not the host CPU) for AVX-512VL+VNNI target-attribute support.
# The runtime kernel remains optional and is selected only after __builtin_cpu_supports succeeds.
if(ZEROP_ENABLE_VNNI256 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(CMAKE_REQUIRED_FLAGS "-O2")
  check_cxx_source_compiles([[#include <immintrin.h>
__attribute__((target("avx512f,avx512vl,avx512vnni,prefer-vector-width=256")))
static int probe_vnni256(unsigned x) {
    __m256i v = _mm256_set1_epi32((int)x);
    __m256i acc = _mm256_setzero_si256();
    acc = _mm256_dpbusd_epi32(acc, v, v);
    return _mm256_extract_epi32(acc, 0)
         + ((__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl")
             && __builtin_cpu_supports("avx512vnni")) ? 0 : 0);
}
int main() { return probe_vnni256(1); }
]] ZEROP_COMPILER_SUPPORTS_VNNI256)
  unset(CMAKE_REQUIRED_FLAGS)
  if(ZEROP_COMPILER_SUPPORTS_VNNI256)
    message(STATUS "zerop: runtime-dispatched VNNI-256 kernel compiler support: yes")
  else()
    message(STATUS "zerop: runtime-dispatched VNNI-256 kernel compiler support: no")
  endif()
endif()

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
set(ZEROP_KERNELS
  sw_fast_0p_mmap      # primary engine: createdb + mmap search (Stage-1 512D + Stage-2 SW)
  sw_fast_0p           # in-memory engine (speed benchmarks)
  sw_gotoh_t548_aln    # reference fp32 Gotoh SW with --dump-aln
  sw_gotoh_mm_aln      # multimer chain-vs-chain SW with alignment dump
  sw_gotoh_iter2       # multi-domain SW (iterative second-domain pass)
)

foreach(k ${ZEROP_KERNELS})
  add_executable(${k} cpp/${k}.cpp)
  target_include_directories(${k} PRIVATE ${CMAKE_SOURCE_DIR}/cpp)
  target_compile_options(${k} PRIVATE ${ZEROP_CXX_FLAGS})
  target_link_libraries(${k} PRIVATE OpenMP::OpenMP_CXX)
  if(ZEROP_STATIC)
    target_link_options(${k} PRIVATE -static -static-libgcc -static-libstdc++)
  endif()
endforeach()

if(ZEROP_ENABLE_VNNI256 AND ZEROP_COMPILER_SUPPORTS_VNNI256)
  target_compile_definitions(sw_fast_0p_mmap PRIVATE ZEROP_ENABLE_VNNI256=1)
endif()

# Complex-level LDDT rescoring (no TM-score). Same ISA flags as the kernels: FMA contraction
# changes the last digits, and the paper binary was built with them.
add_executable(cplx_lddt_rescore cpp/cplx_lddt_rescore.cpp)
target_compile_options(cplx_lddt_rescore PRIVATE ${ZEROP_CXX_FLAGS})
target_link_libraries(cplx_lddt_rescore PRIVATE OpenMP::OpenMP_CXX)
if(ZEROP_STATIC)
  target_link_options(cplx_lddt_rescore PRIVATE -static -static-libgcc -static-libstdc++)
endif()

install(TARGETS ${ZEROP_KERNELS} cplx_lddt_rescore RUNTIME DESTINATION bin)

# ---------------------------------------------------------------------------
# Optional compact gallery store (zerop_compact): needs zstd and a CBLAS (OpenBLAS recommended).
# Built only when both are found; set ZEROP_BLAS_LIBRARIES / ZSTD_LIBRARY to point at them explicitly.
# zerop_compact.cpp is compiled without FMA contraction so its features match the numpy reference;
# zerop_compact_dbw.cpp uses ZEROP_CXX_FLAGS like createdb.
# ---------------------------------------------------------------------------
option(ZEROP_WITH_COMPACT "Build zerop_compact if zstd and BLAS are available" ON)
if(ZEROP_WITH_COMPACT)
  find_path(ZSTD_INCLUDE_DIR zdict.h)
  find_library(ZSTD_LIBRARY NAMES zstd)
  if(NOT ZEROP_BLAS_LIBRARIES)
    find_package(BLAS QUIET)
    set(ZEROP_BLAS_LIBRARIES ${BLAS_LIBRARIES})
  endif()
  if(ZSTD_INCLUDE_DIR AND ZSTD_LIBRARY AND ZEROP_BLAS_LIBRARIES)
    add_executable(zerop_compact cpp/zerop_compact.cpp cpp/zerop_compact_dbw.cpp)
    target_include_directories(zerop_compact PRIVATE ${ZSTD_INCLUDE_DIR})
    set_source_files_properties(cpp/zerop_compact.cpp PROPERTIES COMPILE_OPTIONS
      "-O3;-DNDEBUG;-ffp-contract=off;-march=${ZEROP_ARCH};-mtune=${ZEROP_ARCH}")
    set_source_files_properties(cpp/zerop_compact_dbw.cpp PROPERTIES COMPILE_OPTIONS "${ZEROP_CXX_FLAGS}")
    target_link_libraries(zerop_compact PRIVATE OpenMP::OpenMP_CXX ${ZSTD_LIBRARY} ${ZEROP_BLAS_LIBRARIES})
    install(TARGETS zerop_compact RUNTIME DESTINATION bin)
    message(STATUS "zerop: zerop_compact enabled (zstd: ${ZSTD_LIBRARY}; BLAS: ${ZEROP_BLAS_LIBRARIES})")
    if(ZEROP_WITH_CUDA)   # --gpu paths: IEEE div/sqrt and no FMA contraction, like the CPU featurizer
      enable_language(CUDA)
      find_package(CUDAToolkit REQUIRED)
      target_sources(zerop_compact PRIVATE cpp/zerop_compact_gpu.cu)
      set_source_files_properties(cpp/zerop_compact_gpu.cu PROPERTIES COMPILE_OPTIONS "--fmad=false;-prec-div=true;-prec-sqrt=true")
      set_target_properties(zerop_compact PROPERTIES CUDA_STANDARD 17)
      if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(zerop_compact PROPERTIES CUDA_ARCHITECTURES "75;86;89;90")
      endif()
      target_compile_definitions(zerop_compact PRIVATE ZEROP_COMPACT_CUDA=1)
      target_link_libraries(zerop_compact PRIVATE CUDA::cublas CUDA::cudart)
    endif()
  else()
    message(STATUS "zerop: zerop_compact skipped (needs zstd headers/library and a BLAS)")
  endif()
endif()

# ---------------------------------------------------------------------------
# Optional CUDA GPU search engine (sw_fast_0p_gpu)
# ---------------------------------------------------------------------------
if(ZEROP_WITH_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(sw_fast_0p_gpu cpp/sw_fast_0p_gpu.cu)
  set_target_properties(sw_fast_0p_gpu PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set_target_properties(sw_fast_0p_gpu PROPERTIES CUDA_ARCHITECTURES "75;86;90")
  endif()
  target_link_libraries(sw_fast_0p_gpu PRIVATE CUDA::cublas CUDA::cudart)
  install(TARGETS sw_fast_0p_gpu RUNTIME DESTINATION bin)
  # frontier engine (this fork): gate, single-SW cascade, native Stage 1, --cands-tsv
  add_executable(zerop_fe_gpu cpp/zerop_fe_gpu.cu)
  set_target_properties(zerop_fe_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set_target_properties(zerop_fe_gpu PROPERTIES CUDA_ARCHITECTURES "75;86;90")
  endif()
  target_link_libraries(zerop_fe_gpu PRIVATE CUDA::cublas CUDA::cudart)
  install(TARGETS zerop_fe_gpu RUNTIME DESTINATION bin)
endif()
